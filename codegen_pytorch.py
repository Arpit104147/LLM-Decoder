"""
GGUF -> standalone, architecture-specialized, Hugging Face-accurate Native PyTorch model_pytorch.py.

Unlike codegen.py (which copies trace_core's generic NumPy Model class to mimic llama.cpp's CPU Q8 dot products),
this generator inspects the GGUF checkpoint's exact architecture, metadata and tensor inventory (extract_spec) and
emits a clean, dedicated PyTorch nn.Module implementation matching Hugging Face transformers conventions:

  Section 1 (modeling.py)     Pure PyTorch nn.Module classes (Config, KVCache, Norm, RotaryEmbedding, Attention,
                              MLP, DecoderLayer, Model, ForCausalLM) — zero GGUF or tokenizer imports, autograd +
                              gradient-checkpointing ready, batched [B, T] + SDPA / eager float32-softmax support,
                              and official Hugging Face state_dict parameter names.
  Section 2 (gguf_loader.py)  Memory-efficient streaming GGUF loader into meta-device parameters, with exact Q/K
                              weight & bias un-permutation for GGML adjacent-pair ("norm") RoPE checkpoints, Gemma
                              +1.0 norm offset conversion, .scale application, and minimal quant block decoders.
  Section 3 (tokenizer.py)    Standalone GGUF tokenizer containing only this model's pre-tokenization rule, Jinja2
                              chat template renderer, and optional Hugging Face AutoTokenizer adapter.
  Section 4 (generate.py)     GenerationConfig, composable LogitsProcessor pipeline (repetition/frequency/presence
                              penalties, tie-safe top_k, top_p, min_p, Mirostat v2, built-in JSON constraint),
                              batched generate(), UTF-8-safe generate_stream() with custom --stop holdback, and CLI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

import codegen as cg
import inspect_core as ic
import study_core as sc
import trace_core as tc

PYTORCH_AUDIT_VERSION = 1

# Tier 1 dense transformer families supported by the specialized PyTorch emitter.
FAMILY_PREFIX = {
    "llama": "Llama",
    "mistral3": "Mistral",
    "granite": "Granite",
    "qwen2": "Qwen2",
    "qwen3": "Qwen3",
    "qwen3vl": "Qwen3VLText",
    "phi3": "Phi3",
    "gemma": "Gemma",
    "gemma2": "Gemma2",
    "gemma3": "Gemma3",
    "command-r": "Cohere",
    "starcoder2": "Starcoder2",
    "olmo2": "Olmo2",
    "glm4": "Glm4",
}

HF_MODEL_TYPE = {
    "llama": "llama",
    "mistral3": "mistral",
    "granite": "granite",
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "qwen3vl": "qwen3_vl_text",
    "phi3": "phi3",
    "gemma": "gemma",
    "gemma2": "gemma2",
    "gemma3": "gemma3_text",
    "command-r": "cohere",
    "starcoder2": "starcoder2",
    "olmo2": "olmo2",
    "glm4": "glm4",
}

ROPE_NORM_ARCHS = frozenset(("llama", "mistral3", "granite", "command-r", "glm4"))
GEMMA_ARCHS = frozenset(("gemma", "gemma2", "gemma3"))


@dataclass
class PyTorchModelSpec:
    arch: str
    class_prefix: str
    hf_model_type: str
    model_name: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    raw_block_count: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    value_dim: int
    rotary_dim: int
    max_position_embeddings: int
    norm_eps: float
    norm_kind: str                    # "rms" | "gemma_rms" | "layer"
    norm_bias: bool
    qk_norm_mode: str | None          # None | "per_head" | "per_head_2d" | "all_heads"
    qk_norm_kind: str                 # "rms" | "gemma_rms" | "layer"
    rope_theta: float
    rope_theta_swa: float
    rope_gguf_interleaved: bool       # True when GGUF stores adjacent-pair ("norm") Q/K rows
    rope_scaling_type: str | None     # None | "linear" | "yarn"
    rope_scaling_factor: float
    yarn_orig_ctx: int
    yarn_beta_fast: float
    yarn_beta_slow: float
    yarn_ext_factor: float
    yarn_attn_factor: float
    rope_factors_tensor: str | None   # "rope_freqs.weight" | "rope_factors_short.weight" | None
    dual_swa_rope: bool               # Gemma 3: global vs local rotary embedding
    attn_temp_mode: str | None        # None | "mistral3_yarn"
    attn_temp_scale: float
    activation: str                   # "silu" | "gelu_tanh" | "relu" | "relu2"
    gated_mlp: bool
    fused_qkv: bool
    fused_gate_up: bool
    qkv_bias: bool
    o_bias: bool
    mlp_bias: bool
    block_topology: str               # "prenorm" | "sandwich" | "postnorm_only" | "parallel"
    tie_word_embeddings: bool
    output_bias: bool
    emb_scale: float
    res_scale: float
    attn_scale: float
    logit_scale: float                # multiplier applied to final logits (1.0 if none)
    attn_logit_softcapping: float
    final_logit_softcapping: float
    sliding_window: int
    swa_layers: list[bool]
    has_attn_sinks: bool
    has_scale_tensors: bool
    quant_types: list[str]
    tokenizer_kind: str               # "gpt2" | "llama" | "rwkv" | "gemma4"
    tokenizer_pre: str | None
    bos_token_id: int | None
    eos_token_ids: list[int]
    add_bos_token: bool


def _per0(v, dflt=0):
    if isinstance(v, list):
        return v[0] if v else dflt
    return dflt if v is None else v


def pytorch_supported(path) -> dict:
    """Can a verified native PyTorch model_pytorch.py be generated for this GGUF file?"""
    m = sc.open_model(path)
    base = sc.engine_support(m)
    if not base["supported"]:
        return {"supported": False, "reason": base["reason"], "tier": 0}
    meta, tensors = m["meta"], m["tensors"]
    arch = meta.get("general.architecture")
    if arch not in FAMILY_PREFIX:
        t2_archs = ("qwen2moe", "qwen3moe", "olmoe", "granitemoe", "deepseek2", "mistral4", "glm4moe")
        return {"supported": False,
                "reason": f"Native PyTorch specialization for '{arch}' is scheduled for Tier 2/3; "
                          "NumPy model.py and the local llama.cpp runner are ready now.",
                "tier": 2 if str(arch or "").lower() in t2_archs else 3}
    if any(name.endswith(".ffn_gate_inp.weight") for name in tensors):
        return {"supported": False,
                "reason": f"This '{arch}' checkpoint uses Mixture-of-Experts layers (Tier 2); "
                          "use NumPy model.py or the llama.cpp runner for now.",
                "tier": 2}
    if any(".shortconv." in name or ".ssm_" in name or ".attn_kv_a_mqa." in name for name in tensors):
        return {"supported": False,
                "reason": f"This '{arch}' checkpoint uses hybrid recurrent/latent layers (Tier 2/3).",
                "tier": 3}
    n_layer = int(meta.get(f"{arch}.block_count") or 0) - int(meta.get(f"{arch}.nextn_predict_layers") or 0)
    h_raw = meta.get(f"{arch}.attention.head_count")
    kv_raw = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(h_raw, list) and len(set(h_raw[:n_layer])) > 1:
        return {"supported": False, "reason": "Per-layer varying query head counts require Tier 2 heterogeneous layers.", "tier": 2}
    if isinstance(kv_raw, list) and len(set(kv_raw[:n_layer])) > 1:
        return {"supported": False, "reason": "Per-layer varying KV head counts require Tier 2 heterogeneous layers.", "tier": 2}
    return {"supported": True, "reason": None, "tier": 1}


def extract_spec(path) -> PyTorchModelSpec:
    ok = pytorch_supported(path)
    if not ok["supported"]:
        raise ValueError(ok["reason"])
    m = sc.open_model(path)
    meta, tensors = m["meta"], m["tensors"]
    arch = meta["general.architecture"]
    g = lambda k, dflt=None: meta.get(f"{arch}.{k}", dflt)

    raw_layers = int(g("block_count"))
    nextn = int(g("nextn_predict_layers") or 0) if arch == "glm4" else 0
    n_layer = raw_layers - nextn
    D = int(g("embedding_length"))
    H = int(_per0(g("attention.head_count"), 1))
    KV = int(_per0(g("attention.head_count_kv"), H))
    hd = int(g("attention.key_length") or (D // max(1, H)))
    vd = int(g("attention.value_length") or hd)
    n_rot = int(g("rope.dimension_count") or hd)
    ctx = int(g("context_length") or 4096)

    is_layer_norm = arch in ("command-r", "starcoder2")
    eps = float(g("attention.layer_norm_rms_epsilon") or g("attention.layer_norm_epsilon") or 1e-6)
    norm_kind = "layer" if is_layer_norm else ("gemma_rms" if arch in GEMMA_ARCHS else "rms")
    norm_bias = "output_norm.bias" in tensors or "blk.0.attn_norm.bias" in tensors

    # Q/K normalization mode
    qn = tensors.get("blk.0.attn_q_norm.weight")
    qk_norm_mode = None
    if qn is not None:
        qshape = tuple(tc._unpadded(qn["shape"]))
        if len(qshape) == 2 and qshape == (H, hd):
            qk_norm_mode = "per_head_2d"
        elif arch == "olmo2" or (len(qshape) == 1 and qshape[0] == H * hd and H > 1):
            qk_norm_mode = "all_heads"
        else:
            qk_norm_mode = "per_head"
    qk_norm_kind = "layer" if arch == "command-r" else norm_kind

    # RoPE configuration
    base = float(g("rope.freq_base") or 10000.0)
    base_swa = float(g("rope.freq_base_swa") or (10000.0 if arch == "gemma3" else base))
    rope_interleaved = arch in ROPE_NORM_ARCHS
    rst = g("rope.scaling.type")
    rsf = float(g("rope.scaling.factor") or 0.0)
    rope_scaling_type = rst if rst in ("linear", "yarn") and rsf > 0 else None
    rope_scaling_factor = rsf if rope_scaling_type else 1.0
    yarn_orig_ctx = int(g("rope.scaling.original_context_length") or ctx)
    yarn_beta_fast = float(g("rope.scaling.yarn_beta_fast") or 32.0)
    yarn_beta_slow = float(g("rope.scaling.yarn_beta_slow") or 1.0)
    yarn_ext_factor = float(g("rope.scaling.yarn_ext_factor") or 1.0)
    yarn_attn_factor = float(g("rope.scaling.attn_factor") or 1.0)

    rope_factors_tensor = None
    if arch == "phi3" and "rope_factors_short.weight" in tensors:
        rope_factors_tensor = "rope_factors_short.weight"
    elif "rope_freqs.weight" in tensors:
        rope_factors_tensor = "rope_freqs.weight"

    # Sliding window pattern (note: Phi-3 sliding window is intentionally not applied, matching trace_core/llama.cpp)
    swa = 0 if arch == "phi3" else int(g("attention.sliding_window") or 0)
    pat = g("attention.sliding_window_pattern")
    if isinstance(pat, list):
        swa_layers = ([bool(x) for x in pat] + [False] * max(0, n_layer - len(pat)))[:n_layer]
    elif arch == "gemma2":
        swa_layers = [bool(swa) and (L % 2 == 0) for L in range(n_layer)]
    elif arch == "gemma3":
        swa_layers = [bool(swa) and (L % 6 < 5) for L in range(n_layer)]
    else:
        swa_layers = [False] * n_layer
    if not any(swa_layers):
        swa = 0
    dual_swa_rope = (arch == "gemma3" and any(swa_layers) and (base != 10000.0 or rope_scaling_type is not None))

    # Attention temperature tuning (Mistral 3 with YaRN)
    t_scale = float(g("attention.temperature_scale") or 0.0)
    attn_temp_mode = "mistral3_yarn" if (arch == "mistral3" and t_scale > 0 and rope_scaling_type == "yarn") else None

    # Projections & MLP structure
    fused_qkv = "blk.0.attn_qkv.weight" in tensors
    qkv_bias = any(f"blk.0.{p}.bias" in tensors for p in ("attn_q", "attn_k", "attn_v", "attn_qkv"))
    o_bias = "blk.0.attn_output.bias" in tensors
    mlp_bias = any(f"blk.0.{p}.bias" in tensors for p in ("ffn_gate", "ffn_up", "ffn_down"))

    up_shape = tc._unpadded(tensors["blk.0.ffn_up.weight"]["shape"])
    down_shape = tc._unpadded(tensors["blk.0.ffn_down.weight"]["shape"])
    ff = int(down_shape[1])
    has_gate = "blk.0.ffn_gate.weight" in tensors
    fused_gate_up = (not has_gate) and (up_shape[0] == 2 * ff)
    gated_mlp = has_gate or fused_gate_up
    activation = "gelu_tanh" if arch in (*GEMMA_ARCHS, "starcoder2") else "silu"

    # Residual & norm topology
    has_attn_norm = "blk.0.attn_norm.weight" in tensors
    has_post_attn = "blk.0.post_attention_norm.weight" in tensors
    has_ffn_norm = "blk.0.ffn_norm.weight" in tensors
    has_post_ffw = "blk.0.post_ffw_norm.weight" in tensors
    if arch == "command-r":
        block_topology = "parallel"
    elif has_attn_norm and has_post_attn and has_ffn_norm and has_post_ffw:
        block_topology = "sandwich"
    elif (not has_attn_norm) and has_post_attn and has_post_ffw:
        block_topology = "postnorm_only"
    else:
        block_topology = "prenorm"

    # Scales & softcapping
    emb_scale = float(g("embedding_scale") or 0.0) or (math.sqrt(D) if arch in GEMMA_ARCHS else 1.0)
    res_scale = float(g("residual_scale") or 0.0) or 1.0
    if (arch == "gemma2" and n_layer == 46) or (arch == "gemma3" and n_layer == 62):
        attn_scale = 1.0 / math.sqrt(D / H)
    else:
        attn_scale = float(g("attention.scale") or 0.0) or (1.0 / math.sqrt(hd))

    raw_ls = float(g("logit_scale") or 0.0)
    if arch == "command-r":
        logit_scale = raw_ls if raw_ls else 1.0               # Command-R multiplies logits by logit_scale
    else:
        logit_scale = (1.0 / raw_ls) if raw_ls else 1.0       # Granite / generic divides logits by logit_scale

    softcap_attn = float(g("attn_logit_softcapping") or 0.0)
    softcap_final = float(g("final_logit_softcapping") or 0.0)

    emb_shape = tc._unpadded(tensors["token_embd.weight"]["shape"])
    vocab_size = int(emb_shape[0])
    tied = "output.weight" not in tensors
    output_bias = "output.bias" in tensors
    has_sinks = "blk.0.attn_sinks.weight" in tensors
    has_scales = any(n.endswith((".scale", ".input_scale")) for n in tensors)
    quant_types = sorted({t["type"] for t in tensors.values()})

    # Tokenizer & special IDs
    tok_kind = meta["tokenizer.ggml.model"]
    tok_pre = meta.get("tokenizer.ggml.pre")
    add_bos_default = (tok_pre in {"tekken", "tekken-num3", "pixtral"}) if tok_kind == "gpt2" else (tok_kind == "llama")
    add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", add_bos_default))
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    bos_id = int(bos_id) if isinstance(bos_id, int) else None

    tokens = meta.get("tokenizer.ggml.tokens") or []
    ttypes = meta.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    eos_set = set()
    for key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
        val = meta.get(key)
        if isinstance(val, int) and 0 <= val < len(tokens):
            eos_set.add(val)
        elif isinstance(val, list):
            eos_set.update(int(x) for x in val if isinstance(x, int) and 0 <= x < len(tokens))
    stop_names = {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>", "</s>", "<end_of_turn>", "<eos>", "<turn|>"}
    for idx, (tok_s, ty) in enumerate(zip(tokens, ttypes)):
        if ty == 3 and tok_s in stop_names:
            eos_set.add(idx)

    return PyTorchModelSpec(
        arch=arch,
        class_prefix=FAMILY_PREFIX[arch],
        hf_model_type=HF_MODEL_TYPE[arch],
        model_name=str(meta.get("general.name") or Path(m["path"]).stem),
        vocab_size=vocab_size,
        hidden_size=D,
        intermediate_size=ff,
        num_hidden_layers=n_layer,
        raw_block_count=raw_layers,
        num_attention_heads=H,
        num_key_value_heads=KV,
        head_dim=hd,
        value_dim=vd,
        rotary_dim=n_rot,
        max_position_embeddings=ctx,
        norm_eps=eps,
        norm_kind=norm_kind,
        norm_bias=norm_bias,
        qk_norm_mode=qk_norm_mode,
        qk_norm_kind=qk_norm_kind,
        rope_theta=base,
        rope_theta_swa=base_swa,
        rope_gguf_interleaved=rope_interleaved,
        rope_scaling_type=rope_scaling_type,
        rope_scaling_factor=rope_scaling_factor,
        yarn_orig_ctx=yarn_orig_ctx,
        yarn_beta_fast=yarn_beta_fast,
        yarn_beta_slow=yarn_beta_slow,
        yarn_ext_factor=yarn_ext_factor,
        yarn_attn_factor=yarn_attn_factor,
        rope_factors_tensor=rope_factors_tensor,
        dual_swa_rope=dual_swa_rope,
        attn_temp_mode=attn_temp_mode,
        attn_temp_scale=t_scale,
        activation=activation,
        gated_mlp=gated_mlp,
        fused_qkv=fused_qkv,
        fused_gate_up=fused_gate_up,
        qkv_bias=qkv_bias,
        o_bias=o_bias,
        mlp_bias=mlp_bias,
        block_topology=block_topology,
        tie_word_embeddings=tied,
        output_bias=output_bias,
        emb_scale=emb_scale,
        res_scale=res_scale,
        attn_scale=attn_scale,
        logit_scale=logit_scale,
        attn_logit_softcapping=softcap_attn,
        final_logit_softcapping=softcap_final,
        sliding_window=swa,
        swa_layers=swa_layers,
        has_attn_sinks=has_sinks,
        has_scale_tensors=has_scales,
        quant_types=quant_types,
        tokenizer_kind=tok_kind,
        tokenizer_pre=tok_pre,
        bos_token_id=bos_id,
        eos_token_ids=sorted(eos_set),
        add_bos_token=add_bos,
    )


# ------------------------------------------------------------------ Section emitters

def _emit_header(path, s: PyTorchModelSpec) -> str:
    card = cg.model_card(path)
    P = s.class_prefix
    extra = [
        "",
        f"NATIVE PYTORCH IMPLEMENTATION ({P}ForCausalLM)",
        f"  • Pure PyTorch nn.Module matching Hugging Face '{s.hf_model_type}' state_dict naming & math",
        "  • Split-half RoPE (rotate_half)" + (
            " with exact GGUF Q/K weight un-permutation on load" if s.rope_gguf_interleaved
            else " (GGUF weights already in split-half order)"),
        "  • Pure float32 / bfloat16 / float16 linear layers (no artificial Q8 activation rounding)",
        "  • SDPA (FlashAttention / Memory-Efficient / Math) + Eager float32-upcast softmax",
        "  • Full [B, T] batching, autograd + shifted causal LM loss, and gradient checkpointing",
        "  • Pre-allocated KVCache with context_length guard & optional StreamingLLM sliding eviction",
        "  • UTF-8-safe token streaming, custom --stop holdback, Mirostat v2 / min-p / penalties / --json",
        "",
        "Usage examples:",
        '  python model_pytorch.py /path/to/model.gguf "The capital of France is"',
        '  python model_pytorch.py /path/to/model.gguf "Explain gravity" --chat --dtype bf16 --device auto',
        '  python model_pytorch.py /path/to/model.gguf "List 3 planets as JSON" --chat --json --temperature 0.2',
    ]
    extra_comment = "\n".join(("# " + line).rstrip() for line in extra)
    return card + "\n" + extra_comment


def _emit_modeling_section(s: PyTorchModelSpec, standalone_imports: bool = True) -> str:
    P = s.class_prefix
    parts = []
    if standalone_imports:
        parts.append(
            "from __future__ import annotations\n\n"
            "from dataclasses import dataclass, field\n"
            "import json\n"
            "import math\n"
            "from pathlib import Path\n"
            "from typing import Callable, Optional\n\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "import torch.nn.functional as F\n"
            "from torch.utils.checkpoint import checkpoint as torch_checkpoint"
        )

    # 1. Config & Output
    swa_tuple = repr(tuple(s.swa_layers))
    eos_default = repr(list(s.eos_token_ids))
    config_fields = [
        f"    model_type: str = {s.hf_model_type!r}",
        f"    gguf_architecture: str = {s.arch!r}",
        f"    vocab_size: int = {s.vocab_size}",
        f"    hidden_size: int = {s.hidden_size}",
        f"    intermediate_size: int = {s.intermediate_size}",
        f"    num_hidden_layers: int = {s.num_hidden_layers}",
        f"    num_attention_heads: int = {s.num_attention_heads}",
        f"    num_key_value_heads: int = {s.num_key_value_heads}",
        f"    head_dim: int = {s.head_dim}",
    ]
    if s.value_dim != s.head_dim:
        config_fields.append(f"    value_dim: int = {s.value_dim}")
    if s.rotary_dim != s.head_dim:
        config_fields.append(f"    rotary_dim: int = {s.rotary_dim}")
    config_fields += [
        f"    max_position_embeddings: int = {s.max_position_embeddings}",
        f"    {'layer_norm_eps' if s.norm_kind == 'layer' else 'rms_norm_eps'}: float = {s.norm_eps!r}",
        f"    rope_theta: float = {s.rope_theta!r}",
    ]
    if s.dual_swa_rope:
        config_fields.append(f"    rope_local_base_freq: float = {s.rope_theta_swa!r}")
    if s.rope_scaling_type == "linear":
        config_fields.append(f"    rope_scaling_factor: float = {s.rope_scaling_factor!r}")
    elif s.rope_scaling_type == "yarn":
        config_fields += [
            f"    rope_scaling_factor: float = {s.rope_scaling_factor!r}",
            f"    original_max_position_embeddings: int = {s.yarn_orig_ctx}",
            f"    yarn_beta_fast: float = {s.yarn_beta_fast!r}",
            f"    yarn_beta_slow: float = {s.yarn_beta_slow!r}",
            f"    yarn_ext_factor: float = {s.yarn_ext_factor!r}",
            f"    yarn_attn_factor: float = {s.yarn_attn_factor!r}",
        ]
    if s.attn_temp_mode == "mistral3_yarn":
        config_fields.append(f"    attn_temperature_scale: float = {s.attn_temp_scale!r}")
    config_fields += [
        f"    tie_word_embeddings: bool = {s.tie_word_embeddings!r}",
        f"    attention_bias: bool = {s.qkv_bias!r}",
        f"    attention_output_bias: bool = {s.o_bias!r}",
        f"    mlp_bias: bool = {s.mlp_bias!r}",
    ]
    if s.output_bias:
        config_fields.append("    lm_head_bias: bool = True")
    if s.emb_scale != 1.0:
        config_fields.append(f"    embedding_scale: float = {s.emb_scale!r}")
    if s.res_scale != 1.0:
        config_fields.append(f"    residual_scale: float = {s.res_scale!r}")
    config_fields.append(f"    attention_scale: float = {s.attn_scale!r}")
    if s.logit_scale != 1.0:
        config_fields.append(f"    logit_scale: float = {s.logit_scale!r}")
    if s.attn_logit_softcapping > 0:
        config_fields.append(f"    attn_logit_softcapping: float = {s.attn_logit_softcapping!r}")
    if s.final_logit_softcapping > 0:
        config_fields.append(f"    final_logit_softcapping: float = {s.final_logit_softcapping!r}")
    if s.sliding_window > 0:
        config_fields += [
            f"    sliding_window: int = {s.sliding_window}",
            f"    sliding_window_layers: tuple[bool, ...] = {swa_tuple}",
        ]
    config_fields += [
        f"    bos_token_id: Optional[int] = {s.bos_token_id!r}",
        f"    eos_token_ids: list[int] = field(default_factory=lambda: {eos_default})",
        "    pad_token_id: int = 0",
        '    attn_implementation: str = "sdpa"  # "sdpa" | "eager"',
    ]

    eps_attr = "layer_norm_eps" if s.norm_kind == "layer" else "rms_norm_eps"
    parts.append(f'''@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    past_key_values: Optional["KVCache"] = None
    loss: Optional[torch.Tensor] = None


@dataclass
class {P}Config:
{chr(10).join(config_fields)}

    @classmethod
    def from_gguf_metadata(cls, meta: dict, vocab_size: Optional[int] = None, tied: Optional[bool] = None) -> "{P}Config":
        arch = meta.get("general.architecture")
        if arch != {s.arch!r}:
            raise ValueError(f"Expected GGUF architecture {s.arch!r}, got {{arch!r}}")
        g = lambda k, dflt=None: meta.get(f"{{arch}}.{{k}}", dflt)
        per0 = lambda v, dflt: (v[0] if v else dflt) if isinstance(v, list) else (dflt if v is None else v)
        raw_layers = int(g("block_count", cls.num_hidden_layers))
        nextn = int(g("nextn_predict_layers") or 0) if arch == "glm4" else 0
        n_layer = raw_layers - nextn
        D = int(g("embedding_length", cls.hidden_size))
        H = int(per0(g("attention.head_count"), cls.num_attention_heads))
        KV = int(per0(g("attention.head_count_kv"), H))
        hd = int(g("attention.key_length") or (D // max(1, H)))
        eps = float(g("attention.layer_norm_rms_epsilon") or g("attention.layer_norm_epsilon") or cls.{eps_attr})
        kw = dict(
            vocab_size=int(vocab_size or cls.vocab_size),
            hidden_size=D,
            intermediate_size=int(per0(g("feed_forward_length"), cls.intermediate_size)),
            num_hidden_layers=n_layer,
            num_attention_heads=H,
            num_key_value_heads=KV,
            head_dim=hd,
            max_position_embeddings=int(g("context_length", cls.max_position_embeddings)),
            {eps_attr}=eps,
            rope_theta=float(g("rope.freq_base") or cls.rope_theta),
        )
        if tied is not None:
            kw["tie_word_embeddings"] = bool(tied)
        return cls(**kw)

    def to_hf_dict(self) -> dict:
        return {{
            "architectures": ["{P}ForCausalLM"],
            "model_type": self.model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "max_position_embeddings": self.max_position_embeddings,
            "{eps_attr}": self.{eps_attr},
            "rope_theta": self.rope_theta,
            "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_ids[0] if len(self.eos_token_ids) == 1 else self.eos_token_ids,
        }}''')

    # 2. KVCache (pre-allocated / geometric growth + context guard + StreamingLLM sliding eviction)
    parts.append('''class KVCache:
    """Pre-allocated / geometrically grown KV cache with context_length enforcement and optional
    StreamingLLM (sink + sliding window) eviction. In sliding mode, pre-RoPE keys are cached so
    evicted entries never leave stale absolute rotation angles."""

    def __init__(
        self,
        num_layers: int,
        max_cache_len: int,
        kv_eviction: str = "error",
        sink_tokens: int = 4,
        kv_dtype: Optional[torch.dtype] = None,
    ):
        if kv_eviction not in ("error", "sliding"):
            raise ValueError("kv_eviction must be 'error' or 'sliding'")
        self.num_layers = num_layers
        self.max_cache_len = int(max_cache_len)
        self.kv_eviction = kv_eviction
        self.sink_tokens = max(0, int(sink_tokens))
        self.kv_dtype = kv_dtype
        self._k_buf: list[Optional[torch.Tensor]] = [None] * num_layers
        self._v_buf: list[Optional[torch.Tensor]] = [None] * num_layers
        self._lengths: list[int] = [0] * num_layers

    @property
    def stores_pre_rope(self) -> bool:
        return self.kv_eviction == "sliding"

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._lengths[layer_idx]

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kv_dtype is not None:
            key_states = key_states.to(self.kv_dtype)
            value_states = value_states.to(self.kv_dtype)
        cur = self._lengths[layer_idx]
        add = key_states.shape[2]
        need = cur + add

        if need > self.max_cache_len:
            if self.kv_eviction == "error":
                raise ValueError(
                    f"Sequence length {need} exceeds max_context_len ({self.max_cache_len}). "
                    "Pass --kv-eviction sliding or increase --max-context."
                )
            n_sink = min(self.sink_tokens, self.max_cache_len // 2)
            window = self.max_cache_len - n_sink
            if cur > 0:
                full_k = torch.cat([self._k_buf[layer_idx][:, :, :cur, :], key_states], dim=2)
                full_v = torch.cat([self._v_buf[layer_idx][:, :, :cur, :], value_states], dim=2)
            else:
                full_k, full_v = key_states, value_states
            kept_k = torch.cat([full_k[:, :, :n_sink, :], full_k[:, :, -window:, :]], dim=2)
            kept_v = torch.cat([full_v[:, :, :n_sink, :], full_v[:, :, -window:, :]], dim=2)
            self._k_buf[layer_idx] = kept_k.contiguous()
            self._v_buf[layer_idx] = kept_v.contiguous()
            self._lengths[layer_idx] = self.max_cache_len
            return self._k_buf[layer_idx], self._v_buf[layer_idx]

        # Differentiable fallback if autograd is tracking the cache
        if torch.is_grad_enabled():
            if cur == 0:
                self._k_buf[layer_idx], self._v_buf[layer_idx] = key_states, value_states
            else:
                self._k_buf[layer_idx] = torch.cat([self._k_buf[layer_idx][:, :, :cur, :], key_states], dim=2)
                self._v_buf[layer_idx] = torch.cat([self._v_buf[layer_idx][:, :, :cur, :], value_states], dim=2)
            self._lengths[layer_idx] = need
            return self._k_buf[layer_idx], self._v_buf[layer_idx]

        buf_k = self._k_buf[layer_idx]
        cap = 0 if buf_k is None else buf_k.shape[2]
        if cap < need:
            new_cap = min(self.max_cache_len, max(64, 1 << (need - 1).bit_length()))
            B, KV, _, hd = key_states.shape
            vd = value_states.shape[3]
            nk = torch.empty((B, KV, new_cap, hd), dtype=key_states.dtype, device=key_states.device)
            nv = torch.empty((B, KV, new_cap, vd), dtype=value_states.dtype, device=value_states.device)
            if cur > 0:
                nk[:, :, :cur, :] = self._k_buf[layer_idx][:, :, :cur, :]
                nv[:, :, :cur, :] = self._v_buf[layer_idx][:, :, :cur, :]
            self._k_buf[layer_idx], self._v_buf[layer_idx] = nk, nv

        self._k_buf[layer_idx][:, :, cur:need, :] = key_states
        self._v_buf[layer_idx][:, :, cur:need, :] = value_states
        self._lengths[layer_idx] = need
        return self._k_buf[layer_idx][:, :, :need, :], self._v_buf[layer_idx][:, :, :need, :]''')

    # 3. Norm class(es) — emit ONLY what this model uses
    if s.norm_kind == "rms":
        norm_cls = f"{P}RMSNorm"
        norm_code = f'''class {norm_cls}(nn.Module):
    def __init__(self, hidden_size: int, eps: float = {s.norm_eps!r}):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)'''
        parts.append(norm_code)
    elif s.norm_kind == "gemma_rms":
        norm_cls = f"{P}RMSNorm"
        norm_code = f'''class {norm_cls}(nn.Module):
    """Hugging Face GemmaRMSNorm: multiplies normalized activations by (1.0 + weight)."""

    def __init__(self, hidden_size: int, eps: float = {s.norm_eps!r}):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x.float()
        output = output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + self.eps)
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)'''
        parts.append(norm_code)
    else:
        norm_cls = f"{P}LayerNorm"
        if s.qk_norm_mode == "per_head_2d" or not s.norm_bias:
            norm_code = f'''class {norm_cls}(nn.Module):
    def __init__(self, normalized_shape: int | tuple[int, ...], eps: float = {s.norm_eps!r}, bias: bool = {s.norm_bias!r}):
        super().__init__()
        shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.weight = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        mean = x.mean(-1, keepdim=True)
        xc = x - mean
        var = (xc * xc).mean(-1, keepdim=True)
        y = (xc * torch.rsqrt(var + self.variance_epsilon)).to(input_dtype) * self.weight
        return y + self.bias if self.bias is not None else y'''
            parts.append(norm_code)
        else:
            norm_cls = "nn.LayerNorm"

    # 4. RotaryEmbedding + rotate_half + apply_rotary_pos_emb (HF split-half convention)
    rot_partial = s.rotary_dim != s.head_dim
    if rot_partial:
        apply_rope_code = f'''def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
    return q_embed, k_embed'''
    else:
        apply_rope_code = '''def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed'''
    parts.append(apply_rope_code)

    rot_dim_expr = "config.rotary_dim" if rot_partial else "config.head_dim"
    rope_factors_buf = (
        "\n        self.register_buffer('rope_factors', torch.ones(dim // 2, dtype=torch.float32), persistent=True)"
        if s.rope_factors_tensor else ""
    )
    inv_eff = "(self.inv_freq.float() / self.rope_factors.float())" if s.rope_factors_tensor else "self.inv_freq.float()"

    if s.rope_scaling_type == "yarn":
        rope_cls_code = f'''class {P}RotaryEmbedding(nn.Module):
    def __init__(self, config: {P}Config, base: Optional[float] = None):
        super().__init__()
        dim = {rot_dim_expr}
        theta = float(base if base is not None else config.rope_theta)
        self.dim = dim
        self.base = theta
        self.freq_scale = 1.0 / float(config.rope_scaling_factor)
        self.n_ctx_orig = int(config.original_max_position_embeddings)
        self.beta_fast = float(config.yarn_beta_fast)
        self.beta_slow = float(config.yarn_beta_slow)
        self.ext_factor = float(config.yarn_ext_factor)
        self.mscale = float(config.yarn_attn_factor) * (
            (1.0 + 0.1 * math.log(1.0 / self.freq_scale)) if self.ext_factor else 1.0
        )
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False){rope_factors_buf}

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.dim // 2
        inv = {inv_eff}
        ext = position_ids.to(torch.float32).unsqueeze(-1) * inv.unsqueeze(0).unsqueeze(0)
        corr = lambda beta: self.dim * math.log(self.n_ctx_orig / (beta * 2.0 * math.pi)) / (2.0 * math.log(self.base))
        lo = max(0.0, math.floor(corr(self.beta_fast)))
        hi = min(self.dim - 1.0, math.ceil(corr(self.beta_slow)))
        idx = torch.arange(half, device=x.device, dtype=torch.float32)
        ramp = (1.0 - torch.clamp((idx - lo) / max(0.001, hi - lo), 0.0, 1.0)) * self.ext_factor
        freqs = ext * self.freq_scale * (1.0 - ramp) + ext * ramp
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.mscale).to(dtype=x.dtype)
        sin = (emb.sin() * self.mscale).to(dtype=x.dtype)
        return cos, sin'''
    else:
        scale_arg = ", scaling_factor: Optional[float] = None" if s.rope_scaling_type == "linear" else ""
        scale_init = (
            "\n        self.scaling_factor = float(scaling_factor if scaling_factor is not None else config.rope_scaling_factor)"
            if s.rope_scaling_type == "linear" else ""
        )
        pos_expr = "(position_ids.to(torch.float32) / self.scaling_factor)" if s.rope_scaling_type == "linear" else "position_ids.to(torch.float32)"
        rope_cls_code = f'''class {P}RotaryEmbedding(nn.Module):
    def __init__(self, config: {P}Config, base: Optional[float] = None{scale_arg}):
        super().__init__()
        dim = {rot_dim_expr}
        theta = float(base if base is not None else config.rope_theta)
        self.base = theta{scale_init}
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False){rope_factors_buf}

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv = {inv_eff}
        freqs = {pos_expr}.unsqueeze(-1) * inv.unsqueeze(0).unsqueeze(0)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)'''
    parts.append(rope_cls_code)

    # 5. Attention class
    parts.append('''def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)''')

    vd_expr = "config.value_dim" if s.value_dim != s.head_dim else "self.head_dim"
    if s.fused_qkv:
        qkv_init = (
            "        op_size = self.num_heads * self.head_dim + self.num_key_value_heads * (self.head_dim + self.value_dim)\n"
            "        self.qkv_proj = nn.Linear(config.hidden_size, op_size, bias=config.attention_bias)"
        )
        qkv_proj_call = (
            "        qkv = self.qkv_proj(hidden_states)\n"
            "        q_end = self.num_heads * self.head_dim\n"
            "        k_end = q_end + self.num_key_value_heads * self.head_dim\n"
            "        q, k, v = qkv[..., :q_end], qkv[..., q_end:k_end], qkv[..., k_end:]"
        )
    else:
        qkv_init = (
            "        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)\n"
            "        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)\n"
            "        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.value_dim, bias=config.attention_bias)"
        )
        qkv_proj_call = (
            "        q = self.q_proj(hidden_states)\n"
            "        k = self.k_proj(hidden_states)\n"
            "        v = self.v_proj(hidden_states)"
        )

    qk_norm_init = ""
    qk_norm_pre_reshape = ""
    qk_norm_post_reshape = ""
    if s.qk_norm_mode == "all_heads":
        qk_norm_init = (
            f"\n        self.q_norm = {norm_cls}(self.num_heads * self.head_dim, eps=config.{eps_attr})\n"
            f"        self.k_norm = {norm_cls}(self.num_key_value_heads * self.head_dim, eps=config.{eps_attr})"
        )
        qk_norm_pre_reshape = "\n        q, k = self.q_norm(q), self.k_norm(k)"
    elif s.qk_norm_mode == "per_head":
        qk_norm_init = (
            f"\n        self.q_norm = {norm_cls}(self.head_dim, eps=config.{eps_attr})\n"
            f"        self.k_norm = {norm_cls}(self.head_dim, eps=config.{eps_attr})"
        )
        qk_norm_post_reshape = "\n        q, k = self.q_norm(q), self.k_norm(k)"
    elif s.qk_norm_mode == "per_head_2d":
        qk_norm_init = (
            f"\n        self.q_norm = {norm_cls}((self.num_heads, self.head_dim), eps=config.{eps_attr}, bias=False)\n"
            f"        self.k_norm = {norm_cls}((self.num_key_value_heads, self.head_dim), eps=config.{eps_attr}, bias=False)"
        )
        qk_norm_post_reshape = (
            "\n        q = self.q_norm(q.transpose(1, 2)).transpose(1, 2)\n"
            "        k = self.k_norm(k.transpose(1, 2)).transpose(1, 2)"
        )

    sink_init = "\n        self.sinks = nn.Parameter(torch.zeros(self.num_heads))" if s.has_attn_sinks else ""
    swa_init = (
        "\n        self.is_sliding = bool(config.sliding_window and config.sliding_window_layers[layer_idx])\n"
        "        self.sliding_window = config.sliding_window if self.is_sliding else None"
        if s.sliding_window > 0 else ""
    )

    attn_temp_code = ""
    if s.attn_temp_mode == "mistral3_yarn":
        attn_temp_code = (
            "\n        t_scale = (torch.log(torch.floor(q_pos.to(torch.float32) / float(self.config.original_max_position_embeddings)) + 1.0)"
            " * float(self.config.attn_temperature_scale) + 1.0).to(q.dtype)\n"
            "        q = q * t_scale[:, None, :, None]"
        )

    softcap_eager = ""
    if s.attn_logit_softcapping > 0:
        softcap_eager = (
            "\n            cap = float(self.config.attn_logit_softcapping)\n"
            "            attn_weights = torch.tanh(attn_weights / cap) * cap"
        )

    if s.has_attn_sinks:
        softmax_eager = (
            "\n            sink_col = self.sinks.view(1, self.num_heads, 1, 1).expand(bsz, -1, q_len, 1)\n"
            "            attn_weights = torch.cat([attn_weights, sink_col.to(attn_weights.dtype)], dim=-1)\n"
            "            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)[..., :-1].to(q.dtype)"
        )
    else:
        softmax_eager = "\n            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)"

    force_eager = "True" if (s.attn_logit_softcapping > 0 or s.has_attn_sinks) else "(self.config.attn_implementation == 'eager')"
    if s.sliding_window > 0:
        mask_fast_path = (
            "        sliding = self.sliding_window\n"
            "        has_pad = padding_mask_2d is not None and not bool(padding_mask_2d.all())\n"
            f"        if not sliding and not has_pad:\n"
            "            if q_len == 1:\n"
            "                return None\n"
            f"            if q_len == kv_len and self.config.attn_implementation != 'eager' and not {bool(s.attn_logit_softcapping > 0 or s.has_attn_sinks)!r}:\n"
            "                return None"
        )
        mask_swa_apply = (
            "\n        if sliding:\n"
            "            blocked = blocked | ((q_idx - k_idx) >= sliding).unsqueeze(0)"
        )
    else:
        mask_fast_path = (
            "        has_pad = padding_mask_2d is not None and not bool(padding_mask_2d.all())\n"
            "        if not has_pad:\n"
            "            if q_len == 1:\n"
            "                return None\n"
            f"            if q_len == kv_len and self.config.attn_implementation != 'eager' and not {bool(s.attn_logit_softcapping > 0 or s.has_attn_sinks)!r}:\n"
            "                return None"
        )
        mask_swa_apply = ""

    parts.append(f'''class {P}Attention(nn.Module):
    def __init__(self, config: {P}Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.value_dim = {vd_expr}
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = float(config.attention_scale){swa_init}
{qkv_init}
        self.o_proj = nn.Linear(self.num_heads * self.value_dim, config.hidden_size, bias=config.attention_output_bias){qk_norm_init}{sink_init}

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        rotary_emb: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
{qkv_proj_call}{qk_norm_pre_reshape}
        q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, q_len, self.num_key_value_heads, self.value_dim).transpose(1, 2){qk_norm_post_reshape}

        if past_key_values is not None and past_key_values.stores_pre_rope:
            k_raw, v = past_key_values.update(k, v, self.layer_idx)
            kv_len = k_raw.shape[2]
            k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0).expand(bsz, -1)
            q_pos = k_pos[:, kv_len - q_len :]
            k_cos, k_sin = rotary_emb(v, k_pos)
            q_cos, q_sin = k_cos[:, kv_len - q_len :, :], k_sin[:, kv_len - q_len :, :]
            q, _ = apply_rotary_pos_emb(q, q[:, :1], q_cos, q_sin)
            _, k = apply_rotary_pos_emb(k_raw[:, :1], k_raw, k_cos, k_sin)
        else:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            q_pos = position_ids
            if past_key_values is not None:
                k, v = past_key_values.update(k, v, self.layer_idx){attn_temp_code}

        k_rep = repeat_kv(k, self.num_key_value_groups)
        v_rep = repeat_kv(v, self.num_key_value_groups)
        kv_len = k_rep.shape[2]

        attn_mask_4d = self._build_attn_mask(bsz, q_len, kv_len, q.dtype, q.device, attention_mask)

        if {force_eager}:
            attn_weights = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling{softcap_eager}
            if attn_mask_4d is not None:
                attn_weights = attn_weights + attn_mask_4d{softmax_eager}
            attn_output = torch.matmul(attn_weights, v_rep)
        else:
            use_native_causal = (attn_mask_4d is None and q_len > 1 and kv_len == q_len)
            attn_output = F.scaled_dot_product_attention(
                q, k_rep, v_rep,
                attn_mask=None if use_native_causal else attn_mask_4d,
                dropout_p=0.0,
                is_causal=use_native_causal,
                scale=self.scaling,
            )

        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.value_dim)
        return self.o_proj(attn_output)

    def _build_attn_mask(
        self,
        bsz: int,
        q_len: int,
        kv_len: int,
        dtype: torch.dtype,
        device: torch.device,
        padding_mask_2d: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if padding_mask_2d is not None and padding_mask_2d.ndim == 4:
            return padding_mask_2d.to(dtype=dtype, device=device)
{mask_fast_path}
        q_idx = torch.arange(kv_len - q_len, kv_len, device=device)[:, None]
        k_idx = torch.arange(kv_len, device=device)[None, :]
        blocked = (k_idx > q_idx).unsqueeze(0).expand(bsz, q_len, kv_len){mask_swa_apply}
        if has_pad:
            pad_slice = padding_mask_2d[:, -kv_len:]
            blocked = blocked | (pad_slice[:, None, :] == 0)
        min_val = torch.finfo(dtype).min
        mask = torch.zeros((bsz, 1, q_len, kv_len), dtype=dtype, device=device)
        return mask.masked_fill(blocked.unsqueeze(1), min_val)''')

    # 6. MLP class — emit ONLY the exact MLP structure used by this checkpoint
    act_fn = {
        "silu": "F.silu",
        "gelu_tanh": 'lambda x: F.gelu(x, approximate="tanh")',
        "relu": "F.relu",
        "relu2": "lambda x: F.relu(x).square()",
    }[s.activation]
    act_call = f"F.gelu(gate, approximate='tanh')" if s.activation == "gelu_tanh" else f"{act_fn}(gate)"

    if s.fused_gate_up:
        mlp_code = f'''class {P}MLP(nn.Module):
    def __init__(self, config: {P}Config):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj({act_call} * up)'''
    elif s.gated_mlp:
        gate_expr = "F.gelu(self.gate_proj(x), approximate='tanh')" if s.activation == "gelu_tanh" else f"{act_fn}(self.gate_proj(x))"
        mlp_code = f'''class {P}MLP(nn.Module):
    def __init__(self, config: {P}Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj({gate_expr} * self.up_proj(x))'''
    else:
        up_expr = "F.gelu(self.up_proj(x), approximate='tanh')" if s.activation == "gelu_tanh" else f"{act_fn}(self.up_proj(x))"
        mlp_code = f'''class {P}MLP(nn.Module):
    def __init__(self, config: {P}Config):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj({up_expr})'''
    parts.append(mlp_code)

    # 7. DecoderLayer — emit ONLY the exact residual/norm topology of this model
    ln_make = (
        f"nn.LayerNorm(config.hidden_size, eps=config.{eps_attr})"
        if norm_cls == "nn.LayerNorm"
        else f"{norm_cls}(config.hidden_size, eps=config.{eps_attr})"
    )
    res_mul = " * float(self.config.residual_scale)" if s.res_scale != 1.0 else ""
    cfg_store = "\n        self.config = config" if s.res_scale != 1.0 else ""

    if s.block_topology == "prenorm":
        layer_norms = (
            f"        self.input_layernorm = {ln_make}\n"
            f"        self.post_attention_layernorm = {ln_make}"
        )
        layer_fwd = f"""        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out = self.self_attn(
            hidden_states, position_embeddings, position_ids, attention_mask, past_key_values, rotary_emb
        )
        hidden_states = residual + attn_out{res_mul}

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp(hidden_states)
        return residual + mlp_out{res_mul}"""
    elif s.block_topology == "sandwich":
        layer_norms = (
            f"        self.input_layernorm = {ln_make}\n"
            f"        self.post_attention_layernorm = {ln_make}\n"
            f"        self.pre_feedforward_layernorm = {ln_make}\n"
            f"        self.post_feedforward_layernorm = {ln_make}"
        )
        layer_fwd = f"""        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out = self.self_attn(
            hidden_states, position_embeddings, position_ids, attention_mask, past_key_values, rotary_emb
        )
        hidden_states = residual + self.post_attention_layernorm(attn_out){res_mul}

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        mlp_out = self.mlp(hidden_states)
        return residual + self.post_feedforward_layernorm(mlp_out){res_mul}"""
    elif s.block_topology == "postnorm_only":
        layer_norms = (
            f"        self.post_attention_layernorm = {ln_make}\n"
            f"        self.post_feedforward_layernorm = {ln_make}"
        )
        layer_fwd = f"""        residual = hidden_states
        attn_out = self.self_attn(
            hidden_states, position_embeddings, position_ids, attention_mask, past_key_values, rotary_emb
        )
        hidden_states = residual + self.post_attention_layernorm(attn_out){res_mul}

        residual = hidden_states
        mlp_out = self.mlp(hidden_states)
        return residual + self.post_feedforward_layernorm(mlp_out){res_mul}"""
    else:  # parallel (Command-R)
        layer_norms = f"        self.input_layernorm = {ln_make}"
        layer_fwd = f"""        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_out = self.self_attn(
            normed, position_embeddings, position_ids, attention_mask, past_key_values, rotary_emb
        )
        mlp_out = self.mlp(normed)
        return residual + (attn_out + mlp_out){res_mul}"""

    parts.append(f'''class {P}DecoderLayer(nn.Module):
    def __init__(self, config: {P}Config, layer_idx: int):
        super().__init__(){cfg_store}
        self.self_attn = {P}Attention(config, layer_idx)
        self.mlp = {P}MLP(config)
{layer_norms}

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        rotary_emb: Optional[nn.Module] = None,
    ) -> torch.Tensor:
{layer_fwd}''')

    # 8. Base Model & ForCausalLM (with gradient checkpointing, tied embeddings, loss, HF save, and from_gguf hook)
    if s.dual_swa_rope:
        local_scale_kw = ", scaling_factor=1.0" if s.rope_scaling_type == "linear" else ""
        rope_model_init = (
            f"        self.rotary_emb = {P}RotaryEmbedding(config)\n"
            f"        self.rotary_emb_local = {P}RotaryEmbedding(config, base=config.rope_local_base_freq{local_scale_kw})"
        )
        rope_model_compute = (
            "        pos_global = self.rotary_emb(hidden_states, position_ids)\n"
            "        pos_local = self.rotary_emb_local(hidden_states, position_ids)"
        )
        layer_rope_args = (
            "pos_local if layer.self_attn.is_sliding else pos_global",
            "self.rotary_emb_local if layer.self_attn.is_sliding else self.rotary_emb",
        )
    else:
        rope_model_init = f"        self.rotary_emb = {P}RotaryEmbedding(config)"
        rope_model_compute = "        position_embeddings = self.rotary_emb(hidden_states, position_ids)"
        layer_rope_args = ("position_embeddings", "self.rotary_emb")

    emb_scale_line = ""
    if s.emb_scale != 1.0:
        emb_scale_line = "\n        hidden_states = hidden_states * torch.tensor(self.config.embedding_scale, dtype=hidden_states.dtype, device=hidden_states.device)"

    logit_post_lines = []
    if s.logit_scale != 1.0:
        logit_post_lines.append("        logits = logits * float(self.config.logit_scale)")
    if s.final_logit_softcapping > 0:
        logit_post_lines.append(
            "        cap = float(self.config.final_logit_softcapping)\n"
            "        logits = torch.tanh(logits / cap) * cap"
        )
    logit_post = ("\n" + "\n".join(logit_post_lines)) if logit_post_lines else ""
    lm_head_bias_expr = "config.lm_head_bias" if s.output_bias else "False"

    parts.append(f'''class {P}Model(nn.Module):
    def __init__(self, config: {P}Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([{P}DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = {ln_make}
{rope_model_init}
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
        bsz, seq_len, _ = hidden_states.shape{emb_scale_line}

        if self.gradient_checkpointing and self.training:
            past_key_values = None

        past_len = past_key_values.get_seq_length(0) if past_key_values is not None else 0
        if position_ids is None:
            if attention_mask is not None:
                full_pos = attention_mask.to(torch.long).cumsum(-1) - 1
                full_pos = full_pos.clamp(min=0)
                position_ids = full_pos[:, -seq_len:]
            else:
                position_ids = torch.arange(past_len, past_len + seq_len, device=hidden_states.device).unsqueeze(0).expand(bsz, -1)

{rope_model_compute}
        for layer in self.layers:
            pe = {layer_rope_args[0]}
            remb = {layer_rope_args[1]}
            if self.gradient_checkpointing and self.training:
                hidden_states = torch_checkpoint(
                    layer,
                    hidden_states,
                    pe,
                    position_ids,
                    attention_mask,
                    None,
                    remb,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states, pe, position_ids, attention_mask, past_key_values, remb)
        return self.norm(hidden_states)


class {P}ForCausalLM(nn.Module):
    def __init__(self, config: {P}Config):
        super().__init__()
        self.config = config
        self.model = {P}Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias={lm_head_bias_expr})
        if config.tie_word_embeddings:
            self.tie_weights()

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value
        if self.config.tie_word_embeddings:
            self.tie_weights()

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def resize_token_embeddings(self, new_num_tokens: int) -> nn.Embedding:
        old_emb = self.model.embed_tokens
        old_n, dim = old_emb.weight.shape
        if new_num_tokens == old_n:
            return old_emb
        new_emb = nn.Embedding(new_num_tokens, dim, device=old_emb.weight.device, dtype=old_emb.weight.dtype)
        copy_n = min(old_n, new_num_tokens)
        with torch.no_grad():
            new_emb.weight[:copy_n].copy_(old_emb.weight[:copy_n])
        self.model.embed_tokens = new_emb
        if self.config.tie_word_embeddings:
            new_head = nn.Linear(dim, new_num_tokens, bias=(self.lm_head.bias is not None),
                                 device=new_emb.weight.device, dtype=new_emb.weight.dtype)
            if self.lm_head.bias is not None:
                with torch.no_grad():
                    new_head.bias.zero_()
                    new_head.bias[:copy_n].copy_(self.lm_head.bias[:copy_n])
            self.lm_head = new_head
            self.tie_weights()
        else:
            old_head = self.lm_head
            new_head = nn.Linear(dim, new_num_tokens, bias=(old_head.bias is not None),
                                 device=old_head.weight.device, dtype=old_head.weight.dtype)
            with torch.no_grad():
                new_head.weight[:copy_n].copy_(old_head.weight[:copy_n])
                if old_head.bias is not None:
                    new_head.bias.zero_()
                    new_head.bias[:copy_n].copy_(old_head.bias[:copy_n])
            self.lm_head = new_head
        self.config.vocab_size = new_num_tokens
        return self.model.embed_tokens

    def gradient_checkpointing_enable(self) -> None:
        self.model.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.model.gradient_checkpointing = False

    def enable_input_require_grads(self) -> None:
        def _make_inputs_require_grads(_module, _inp, output):
            output.requires_grad_(True)
        self._require_grads_hook = self.get_input_embeddings().register_forward_hook(_make_inputs_require_grads)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        labels: Optional[torch.Tensor] = None,
    ) -> CausalLMOutput:
        if use_cache and past_key_values is None and not (self.model.gradient_checkpointing and self.training):
            past_key_values = KVCache(self.config.num_hidden_layers, self.config.max_position_embeddings)
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values if use_cache else None,
            inputs_embeds=inputs_embeds,
        )
        logits = self.lm_head(hidden_states){logit_post}

        loss = None
        if labels is not None:
            if labels.ndim == 1:
                labels = labels.unsqueeze(0)
            shift_logits = logits[..., :-1, :].contiguous().to(torch.float32)
            shift_labels = labels[..., 1:].contiguous().to(torch.long)
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)

        return CausalLMOutput(logits=logits, past_key_values=past_key_values if use_cache else None, loss=loss)

    def save_hf_checkpoint(self, save_directory: str | Path) -> Path:
        """Export Hugging Face-compatible config.json + model.safetensors (or pytorch_model.bin fallback)."""
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_hf_dict(), indent=2), encoding="utf-8")
        sd = {{k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}}
        if self.config.tie_word_embeddings and "lm_head.weight" in sd:
            sd.pop("lm_head.weight")
        try:
            from safetensors.torch import save_file
            save_file(sd, str(out / "model.safetensors"))
        except ImportError:
            torch.save(self.state_dict(), out / "pytorch_model.bin")
        return out

    @classmethod
    def from_gguf(
        cls,
        path: str | Path,
        dtype: str | torch.dtype = "auto",
        device: str | torch.device = "auto",
        attn_implementation: str = "sdpa",
    ) -> tuple["{P}ForCausalLM", dict]:
        return load_gguf_model(path, dtype=dtype, device=device, attn_implementation=attn_implementation)''')

    return "\n\n\n".join(parts)


def _emit_gguf_loader_section(s: PyTorchModelSpec, standalone_imports: bool = False) -> str:
    P = s.class_prefix
    needs_custom_quants = bool(set(s.quant_types) & {"Q1_0", "Q2_0", "F8_E4M3", "PTQ1_0"})

    imports = ""
    if standalone_imports:
        imports = (
            "from __future__ import annotations\n\n"
            "from array import array\n"
            "from enum import IntEnum\n"
            "import math\n"
            "from pathlib import Path\n"
            "import re\n"
            "import struct\n"
            "from typing import Optional\n\n"
            "import numpy as np\n"
            "import torch\n"
            "import torch.nn as nn\n"
            "from gguf import GGMLQuantizationType as QT, GGUFValueType as VT\n"
            "from gguf.constants import GGML_QUANT_SIZES\n"
            "from gguf.gguf_reader import GGUFReader as _BaseGGUFReader, ReaderField, ReaderTensor\n"
            "from gguf.quants import dequantize as _gguf_dequantize\n\n"
            "import sys as _sys\n"
            "if str(Path(__file__).resolve().parent) not in _sys.path:\n"
            "    _sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
            f"from modeling import {P}Config, {P}ForCausalLM\n\n\n"
        )

    if needs_custom_quants:
        reader_and_decode = '''class _AddedType(IntEnum):
    Q2_0 = 42
    F8_E4M3 = 43
    PTQ1_0 = 143


Q2_0 = getattr(QT, "Q2_0", _AddedType.Q2_0)
F8_E4M3 = getattr(QT, "F8_E4M3", _AddedType.F8_E4M3)
PTQ1_0 = getattr(QT, "PTQ1_0", _AddedType.PTQ1_0)
_NEW_TYPES = {Q2_0: (64, 18), F8_E4M3: (1, 1), PTQ1_0: (128, 28)}
for _qt, _sz in _NEW_TYPES.items():
    GGML_QUANT_SIZES.setdefault(_qt, _sz)


def _decode_gguf_tensor(chunk: np.ndarray, qtype) -> np.ndarray:
    if chunk.dtype != np.uint8:
        return np.ascontiguousarray(chunk, dtype=np.float32)
    data = np.ascontiguousarray(chunk)
    if qtype in (QT.Q1_0, Q2_0):
        blocks = data.reshape(-1, 18)
        scales = blocks[:, :2].view("<f2").astype(np.float32)
        if qtype == QT.Q1_0:
            codes = np.unpackbits(blocks[:, 2:], axis=-1, bitorder="little").astype(np.int8) * 2 - 1
        else:
            shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
            codes = ((blocks[:, 2:][..., None] >> shifts) & 3).reshape(len(blocks), -1).astype(np.int8) - 1
        return (codes * scales).reshape(*data.shape[:-1], -1).astype(np.float32, copy=False)
    if qtype == F8_E4M3:
        c = data & 127
        exp, frac = (c >> 3).astype(np.int16), (c & 7).astype(np.float32)
        val = np.where(exp == 0, np.ldexp(frac, -9), np.ldexp(1 + frac / 8, exp - 7))
        val = np.where(c == 127, np.float32(np.nan), val)
        return np.where(data & 128, -val, val).astype(np.float32, copy=False)
    if qtype == PTQ1_0:
        blocks = data.reshape(-1, 28)
        scale = np.ascontiguousarray(blocks[:, 26:]).view("<f2").astype(np.float32)
        parts = []
        for s0, s1, d in ((0, 16, 5), (16, 24, 5), (24, 26, 4)):
            p = (3 ** np.arange(d, dtype=np.uint16))[:, None]
            w = (blocks[:, s0:s1][:, None, :].astype(np.uint16) * p) & 255
            parts.append(((w * 3) >> 8).reshape(len(blocks), -1).astype(np.float32))
        return ((np.concatenate(parts, axis=1) - 1) * scale).reshape(*data.shape[:-1], -1)
    return _gguf_dequantize(data, qtype).astype(np.float32, copy=False)'''
        extra_tensor_hook = '''
    def _build_tensors(self, start_offs, fields):
        known, extra = [], {}
        for field in fields:
            _, _, _, dims, raw, relative = field.parts
            code = int(raw[0])
            qt = next((q for q in _NEW_TYPES if q == code and not hasattr(QT, q.name)), None)
            if qt is None:
                known.append(field)
                continue
            shape = tuple(reversed(dims.tolist()))
            block, size = _NEW_TYPES[qt]
            count = math.prod(shape)
            nbytes = count // block * size
            offset = int(start_offs) + int(relative[0])
            data = self._get(offset, np.uint8, nbytes).reshape(*shape[:-1], shape[-1] // block * size)
            extra[field.name] = ReaderTensor(field.name, qt, dims, count, nbytes, offset, data, field)
        super()._build_tensors(start_offs, known)
        if extra:
            extra.update((t.name, t) for t in self.tensors)
            self.tensors = [extra[f.name] for f in fields]'''
    else:
        reader_and_decode = '''def _decode_gguf_tensor(chunk: np.ndarray, qtype) -> np.ndarray:
    if chunk.dtype == np.uint8:
        return _gguf_dequantize(np.ascontiguousarray(chunk), qtype).astype(np.float32, copy=False)
    return np.ascontiguousarray(chunk, dtype=np.float32)'''
        extra_tensor_hook = ""

    unpermute_code = ""
    if s.rope_gguf_interleaved:
        unpermute_code = '''

def _unpermute_gguf_rope(w: torch.Tensor, n_heads: int, head_dim: int, n_rot: int) -> torch.Tensor:
    """Convert GGUF's adjacent-pair ('norm') Q/K row layout [n_heads, n_rot//2, 2, ...]
    back to Hugging Face's split-half ('rotate_half') layout [n_heads, 2, n_rot//2, ...]."""
    tail = w.shape[1:]
    x = w.view(n_heads, head_dim, *tail)
    if n_rot == head_dim:
        return x.view(n_heads, head_dim // 2, 2, *tail).transpose(1, 2).contiguous().view(n_heads * head_dim, *tail)
    rot = x[:, :n_rot].view(n_heads, n_rot // 2, 2, *tail).transpose(1, 2).reshape(n_heads, n_rot, *tail)
    return torch.cat([rot, x[:, n_rot:]], dim=1).contiguous().view(n_heads * head_dim, *tail)'''

    scale_helper = ""
    if s.has_scale_tensors:
        scale_helper = '''

def _apply_gguf_scales(arr: np.ndarray, name: str, tmap: dict) -> np.ndarray:
    if not name.endswith(".weight") or name == "token_embd.weight":
        return arr
    base = name[:-7]
    for sname in (base + ".scale", base + ".input_scale"):
        if sname in tmap:
            st = tmap[sname]
            s = _decode_gguf_tensor(st.data, st.tensor_type).reshape(-1)
            arr = arr * (s[0] if s.size == 1 else s[:, None])
    return arr'''

    # Exact block norm name mapping for GGUF -> HF state_dict
    if s.block_topology == "sandwich":
        norm_map_entries = (
            '        "attn_norm": "input_layernorm",\n'
            '        "post_attention_norm": "post_attention_layernorm",\n'
            '        "ffn_norm": "pre_feedforward_layernorm",\n'
            '        "post_ffw_norm": "post_feedforward_layernorm",'
        )
    elif s.block_topology == "postnorm_only":
        norm_map_entries = (
            '        "post_attention_norm": "post_attention_layernorm",\n'
            '        "post_ffw_norm": "post_feedforward_layernorm",'
        )
    elif s.block_topology == "parallel":
        norm_map_entries = '        "attn_norm": "input_layernorm",'
    else:
        norm_map_entries = (
            '        "attn_norm": "input_layernorm",\n'
            '        "ffn_norm": "post_attention_layernorm",\n'
            '        "post_attention_norm": "post_attention_layernorm",'
        )

    up_target = "mlp.gate_up_proj" if s.fused_gate_up else "mlp.up_proj"
    gemma_offset_block = (
        "\n            if is_norm_weight:\n                tensor = tensor - 1.0"
        if s.norm_kind == "gemma_rms" else ""
    )

    unpermute_apply = ""
    if s.rope_gguf_interleaved:
        rot_attr = f"config.rotary_dim" if s.rotary_dim != s.head_dim else "config.head_dim"
        unpermute_apply = f"""
            if part in ("attn_q.weight", "attn_q.bias"):
                tensor = _unpermute_gguf_rope(tensor, config.num_attention_heads, config.head_dim, {rot_attr})
            elif part in ("attn_k.weight", "attn_k.bias"):
                tensor = _unpermute_gguf_rope(tensor, config.num_key_value_heads, config.head_dim, {rot_attr})
            elif part == "attn_qkv.weight":
                q_end = config.num_attention_heads * config.head_dim
                k_end = q_end + config.num_key_value_heads * config.head_dim
                tensor = torch.cat([
                    _unpermute_gguf_rope(tensor[:q_end], config.num_attention_heads, config.head_dim, {rot_attr}),
                    _unpermute_gguf_rope(tensor[q_end:k_end], config.num_key_value_heads, config.head_dim, {rot_attr}),
                    tensor[k_end:],
                ], dim=0)"""
        if s.qk_norm_mode == "per_head_2d":
            unpermute_apply += f"""
            elif part == "attn_q_norm.weight":
                tensor = _unpermute_gguf_rope(tensor.reshape(-1), config.num_attention_heads, config.head_dim, {rot_attr}).view(config.num_attention_heads, config.head_dim)
            elif part == "attn_k_norm.weight":
                tensor = _unpermute_gguf_rope(tensor.reshape(-1), config.num_key_value_heads, config.head_dim, {rot_attr}).view(config.num_key_value_heads, config.head_dim)"""

    rope_factor_load = ""
    if s.rope_factors_tensor:
        dual_buf = (
            '\n            state_dict["model.rotary_emb_local.rope_factors"] = rf'
            if s.dual_swa_rope else ""
        )
        rope_factor_load = f"""
        if {s.rope_factors_tensor!r} in tmap:
            rf_t = tmap[{s.rope_factors_tensor!r}]
            rf = torch.from_numpy(np.array(_decode_gguf_tensor(rf_t.data, rf_t.tensor_type).reshape(-1)[: {s.rotary_dim // 2}], dtype=np.float32, copy=True)).to(device=target_device, dtype=torch.float32)
            state_dict["model.rotary_emb.rope_factors"] = rf{dual_buf}"""

    scale_call = "arr = _apply_gguf_scales(arr, gname, tmap)" if s.has_scale_tensors else ""

    body = f'''_SPLIT_RX = re.compile(r"^(?P<base>.+)-(?P<no>\\d{{5}})-of-(?P<n>\\d{{5}})\\.gguf$", re.IGNORECASE)


class _ArrayParts:
    def __init__(self, header, values, offsets=None):
        self.header, self.values, self.offsets = header, values, offsets

    def __len__(self):
        count = len(self.values) if self.offsets is None else len(self.offsets) - 1
        return len(self.header) + count

    def __getitem__(self, i):
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        if i < len(self.header):
            return self.header[i]
        i -= len(self.header)
        if self.offsets is None:
            return self.values[i : i + 1]
        return self.values[self.offsets[i] + 8 : self.offsets[i + 1]]


class _FastGGUFReader(_BaseGGUFReader):
    """Memory-mapped GGUF reader avoiding per-token memmap overhead on large vocabularies."""

    def _build_fields(self, offs, count):
        for _ in range(count):
            length, key = self._get_str(offs)
            pos = offs + 8 + key.nbytes
            kind = self._get(pos, np.uint32)
            if kind[0] != VT.ARRAY:
                offs = super()._build_fields(offs, 1)
                continue
            sub, size = self._get(pos + 4, np.uint32), self._get(pos + 8, np.uint64)
            ty, n = VT(sub[0]), int(size[0])
            if n < 1024 or ty == VT.ARRAY:
                offs = super()._build_fields(offs, 1)
                continue
            name = bytes(key).decode("utf-8")
            header = [length, key, kind, sub, size]
            pos += 16
            if ty == VT.STRING:
                buf = memoryview(self.data)
                read_len = struct.Struct(">Q" if self.endianess.name == "BIG" else "<Q").unpack_from
                offsets = array("Q", [pos])
                for _ in range(n):
                    pos += 8 + read_len(buf, pos)[0]
                    offsets.append(pos)
                parts = _ArrayParts(header, buf, offsets)
            else:
                values = self._get(pos, self.gguf_scalar_to_np[ty], n)
                parts = _ArrayParts(header, values)
                pos += values.nbytes
            self._push_field(ReaderField(offs, name, parts, range(len(header), len(parts)), [VT.ARRAY, ty]), skip_sum=True)
            offs = pos
        return offs{extra_tensor_hook}


{reader_and_decode}{unpermute_code}{scale_helper}


def _open_gguf_shards(path: str | Path) -> tuple[list[_FastGGUFReader], dict, dict]:
    p = Path(path).expanduser().resolve()
    m = _SPLIT_RX.match(p.name)
    if m:
        n = int(m["n"])
        shards = [p.with_name(f"{{m['base']}}-{{i:05d}}-of-{{n:05d}}.gguf") for i in range(1, n + 1)]
    else:
        shards = [p]
    readers = [_FastGGUFReader(str(s)) for s in shards]
    fields = {{}}
    tensors = {{}}
    for r in readers:
        fields.update(r.fields)
        for t in r.tensors:
            tensors[t.name] = t
    meta = {{}}
    for k, f in fields.items():
        t = f.types[0]
        if t == VT.STRING:
            meta[k] = bytes(f.parts[f.data[0]]).decode("utf-8", errors="replace")
        elif t == VT.BOOL:
            meta[k] = bool(f.parts[f.data[0]][0])
        elif t == VT.ARRAY:
            st = f.types[1]
            if st == VT.STRING:
                meta[k] = [bytes(f.parts[i]).decode("utf-8", errors="replace") for i in f.data]
            elif st == VT.BOOL:
                meta[k] = [bool(f.parts[i][0]) for i in f.data]
            else:
                meta[k] = [f.parts[i][0].item() for i in f.data]
        else:
            meta[k] = f.parts[f.data[0]][0].item()
    return readers, meta, tensors


def _unpadded_shape(gguf_dims) -> tuple[int, ...]:
    shape = tuple(int(v) for v in reversed(gguf_dims))
    if len(shape) == 4:
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
    return shape


def resolve_device_and_dtype(
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = "auto",
) -> tuple[torch.device, torch.dtype]:
    if isinstance(device, torch.device):
        dev = device
    elif device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    if isinstance(dtype, torch.dtype):
        dt = dtype
    elif dtype == "auto":
        if dev.type == "cuda":
            dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dt = torch.float32
    else:
        table = {{"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16,
                 "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16}}
        if dtype not in table:
            raise ValueError(f"Unsupported dtype {{dtype!r}}; choose auto, fp32, bf16, or fp16")
        dt = table[dtype]
    return dev, dt


_LAYER_NORM_MAP = {{
{norm_map_entries}
}}

_LAYER_PROJ_MAP = {{
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_qkv": "self_attn.qkv_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_sinks": "self_attn.sinks",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "{up_target}",
    "ffn_down": "mlp.down_proj",
}}


def _map_gguf_name(gname: str, num_layers: int) -> tuple[Optional[str], Optional[str], bool]:
    """Return (hf_state_dict_key, layer_part_or_None, is_norm_weight)."""
    if gname == "token_embd.weight":
        return "model.embed_tokens.weight", None, False
    if gname in ("output_norm.weight", "token_embd_norm.weight"):
        return "model.norm.weight", None, True
    if gname == "output_norm.bias":
        return "model.norm.bias", None, False
    if gname == "output.weight":
        return "lm_head.weight", None, False
    if gname == "output.bias":
        return "lm_head.bias", None, False
    if not gname.startswith("blk."):
        return None, None, False
    _, idx_s, part = gname.split(".", 2)
    layer_idx = int(idx_s)
    if layer_idx >= num_layers or part.startswith("nextn.") or part.endswith((".scale", ".input_scale")):
        return None, None, False
    stem, _, suffix = part.rpartition(".")
    if stem in _LAYER_NORM_MAP and suffix in ("weight", "bias"):
        return f"model.layers.{{layer_idx}}.{{_LAYER_NORM_MAP[stem]}}.{{suffix}}", part, (suffix == "weight")
    if stem in _LAYER_PROJ_MAP and suffix in ("weight", "bias"):
        if stem == "attn_sinks":
            return f"model.layers.{{layer_idx}}.self_attn.sinks", part, False
        is_qn = stem in ("attn_q_norm", "attn_k_norm") and suffix == "weight"
        return f"model.layers.{{layer_idx}}.{{_LAYER_PROJ_MAP[stem]}}.{{suffix}}", part, is_qn
    return None, None, False


def load_gguf_model(
    path: str | Path,
    dtype: str | torch.dtype = "auto",
    device: str | torch.device = "auto",
    attn_implementation: str = "sdpa",
) -> tuple[{P}ForCausalLM, dict]:
    """Stream GGUF tensors directly into a meta-initialized {P}ForCausalLM without duplicate RAM copies."""
    if attn_implementation not in ("sdpa", "eager"):
        raise ValueError("attn_implementation must be 'sdpa' or 'eager'")
    target_device, target_dtype = resolve_device_and_dtype(device, dtype)
    readers, meta, tmap = _open_gguf_shards(path)
    try:
        emb_shape = _unpadded_shape(tmap["token_embd.weight"].shape)
        tied = "output.weight" not in tmap
        config = {P}Config.from_gguf_metadata(meta, vocab_size=emb_shape[0], tied=tied)
        config.attn_implementation = attn_implementation

        with torch.device("meta"):
            model = {P}ForCausalLM(config)

        state_dict: dict[str, torch.Tensor] = {{}}
        for gname, t in tmap.items():
            if gname.startswith(("v.", "a.", "mm.")):
                continue
            hf_key, part, is_norm_weight = _map_gguf_name(gname, config.num_hidden_layers)
            if hf_key is None:
                continue
            shape = _unpadded_shape(t.shape)
            arr = _decode_gguf_tensor(t.data, t.tensor_type).reshape(shape)
            {scale_call}
            tensor = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True)){gemma_offset_block}{unpermute_apply}
            state_dict[hf_key] = tensor.to(device=target_device, dtype=target_dtype)
{rope_factor_load}
        if config.tie_word_embeddings:
            state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

        model.load_state_dict(state_dict, strict=True, assign=True)
        # Materialize non-persistent buffers (inv_freq) on target_device
        for mod in model.modules():
            if hasattr(mod, "inv_freq") and mod.inv_freq.is_meta:
                dim = mod.inv_freq.numel() * 2
                theta = getattr(mod, "base", config.rope_theta)
                inv = 1.0 / (float(theta) ** (torch.arange(0, dim, 2, dtype=torch.int64, device=target_device).to(torch.float32) / dim))
                mod.register_buffer("inv_freq", inv, persistent=False)
        if config.tie_word_embeddings:
            model.tie_weights()
        model.eval()
        return model, meta
    finally:
        del readers'''

    return imports + body


def _emit_tokenizer_section(s: PyTorchModelSpec, standalone_imports: bool = False) -> str:
    imports = ""
    if standalone_imports:
        imports = (
            "from __future__ import annotations\n\n"
            "import codecs\n"
            "import datetime\n"
            "import heapq\n"
            "import re\n"
            "import unicodedata\n\n\n"
        )

    parts = []

    if s.tokenizer_kind == "gpt2":
        rule_list = tc.PRE_RULES[s.tokenizer_pre]
        direct_flag = s.tokenizer_pre in tc._DIRECT_PIECES
        # Find only the Unicode categories actually referenced by this single pre-tokenization rule
        cats = sorted({m.group(1) for rx in rule_list for m in re.finditer(r"\\p\{([A-Za-z]+)\}", rx)})
        parts.append(f'''_PRE_PATTERNS = {rule_list!r}
_NEEDED_UCATS = {cats!r}
_DIRECT_PIECES = {direct_flag!r}
_UCLASS_CACHE: dict[str, str] = {{}}


def _uclass(cat: str) -> str:
    if not _UCLASS_CACHE:
        want = set(_NEEDED_UCATS)
        ranges: dict[str, list[tuple[int, int]]] = {{}}
        prev, start = None, 0
        for cp in range(0x110001):
            c = unicodedata.category(chr(cp)) if cp < 0x110000 else None
            if c != prev:
                if prev:
                    if prev in want:
                        ranges.setdefault(prev, []).append((start, cp - 1))
                    if prev[0] in want:
                        ranges.setdefault(prev[0], []).append((start, cp - 1))
                prev, start = c, cp
        esc = lambda code: "\\\\U%08x" % code
        for k, rs in ranges.items():
            _UCLASS_CACHE[k] = "".join(esc(a) if a == b else f"{{esc(a)}}-{{esc(b)}}" for a, b in rs)
    return _UCLASS_CACHE[cat]


def _compile_pre_regex(rx: str) -> re.Pattern:
    out, i, in_cls = [], 0, False
    while i < len(rx):
        ch = rx[i]
        if ch == "\\\\" and rx.startswith("\\\\p{{", i):
            j = rx.index("}}", i)
            body = _uclass(rx[i + 3 : j])
            out.append(body if in_cls else f"[{{body}}]")
            i = j + 1
            continue
        if ch == "\\\\":
            out.append(rx[i : i + 2])
            i += 2
            continue
        if ch == "[" and not in_cls:
            in_cls = True
        elif ch == "]" and in_cls:
            in_cls = False
        elif ch == "$" and not in_cls:
            ch = r"\\Z"
        out.append(ch)
        i += 1
    return re.compile("".join(out))


def _regex_split(text: str, rules: list[re.Pattern]) -> list[str]:
    pieces = [text]
    for rx in rules:
        out = []
        for p in pieces:
            at = 0
            for m in rx.finditer(p):
                if m.start() > at:
                    out.append(p[at : m.start()])
                if m.end() > m.start():
                    out.append(m.group())
                at = m.end()
            if at < len(p):
                out.append(p[at:])
        pieces = out
    return pieces


def _gpt2_bytes_to_unicode() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {{chr(c): b for b, c in zip(bs, cs)}}


_BYTE_DEC = _gpt2_bytes_to_unicode()
_BYTE_ENC = {{b: c for c, b in _BYTE_DEC.items()}}


class GGUFTokenizer:
    """Standalone byte-level BPE tokenizer specialized to pre-tokenization rule {s.tokenizer_pre!r}."""

    def __init__(self, meta: dict):
        self.tokens: list[str] = meta["tokenizer.ggml.tokens"]
        self.types: list[int] = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        self.ids = {{t: i for i, t in enumerate(self.tokens)}}
        self.ranks: dict[tuple[str, str], int] = {{}}
        for r, m in enumerate(meta.get("tokenizer.ggml.merges") or []):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = r
        special = sorted((t for t, ty in zip(self.tokens, self.types) if ty in (3, 4) and t), key=len, reverse=True)
        self.special_rx = re.compile("(" + "|".join(map(re.escape, special)) + ")") if special else None
        self.pre = [_compile_pre_regex(r) for r in _PRE_PATTERNS]
        self.cache: dict[str, list[int]] = {{}}
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.eot = meta.get("tokenizer.ggml.eot_token_id")
        add_bos = meta.get("tokenizer.ggml.add_bos_token", {s.add_bos_token!r})
        self.bos = meta.get("tokenizer.ggml.bos_token_id") if add_bos else None
        self.eos_ids = self._collect_eos_ids(meta)

    def _collect_eos_ids(self, meta: dict) -> set[int]:
        out: set[int] = set()
        for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
            v = meta.get(k)
            if isinstance(v, int):
                out.add(v)
            elif isinstance(v, list):
                out.update(int(x) for x in v if isinstance(x, int))
        for idx, (t, ty) in enumerate(zip(self.tokens, self.types)):
            if ty == 3 and t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>", "</s>"):
                out.add(idx)
        return out

    def _bpe(self, word: str) -> list[int]:
        if _DIRECT_PIECES and word in self.ids:
            return [self.ids[word]]
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, br = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (br is None or r < br):
                    best, br = i, r
            if best is None:
                break
            parts[best : best + 2] = [parts[best] + parts[best + 1]]
        ids = []
        for p in parts:
            if p in self.ids:
                ids.append(self.ids[p])
            else:
                ids.extend(self.ids[ch] for ch in p if ch in self.ids)
        if len(self.cache) < 200_000:
            self.cache[word] = ids
        return ids

    def encode(self, text: str, special: bool = True) -> list[int]:
        out: list[int] = []
        chunks = self.special_rx.split(text) if (special and self.special_rx) else [text]
        for k, chunk in enumerate(chunks):
            if not chunk:
                continue
            if special and self.special_rx and k % 2 == 1:
                out.append(self.ids[chunk])
                continue
            for piece in _regex_split(chunk, self.pre):
                word = "".join(_BYTE_ENC[b] for b in piece.encode("utf-8"))
                out.extend(self._bpe(word))
        return out

    def piece_bytes(self, i: int) -> bytes:
        t = self.tokens[i]
        if self.types[i] in (3, 4, 5):
            return t.encode("utf-8")
        return bytes(_BYTE_DEC.get(ch, 63) for ch in t)

    def decode(self, ids: list[int], *, skip_special: bool = False, final: bool = True) -> str:
        bs = bytearray()
        for i in ids:
            if skip_special and (i in self.eos_ids or self.types[i] == 3):
                continue
            bs += self.piece_bytes(i)
        return codecs.utf_8_decode(bs, "replace", final)[0]

    def is_stop(self, i: int) -> bool:
        return i in self.eos_ids''')

    elif s.tokenizer_kind == "llama":
        parts.append(f'''class GGUFTokenizer:
    """Standalone SentencePiece tokenizer (GGUF model 'llama')."""

    def __init__(self, meta: dict):
        self.tokens: list[str] = meta["tokenizer.ggml.tokens"]
        self.types: list[int] = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        self.scores: list[float] = meta.get("tokenizer.ggml.scores") or [0.0] * len(self.tokens)
        self.ids: dict[str, int] = {{}}
        for i, t in enumerate(self.tokens):
            self.ids.setdefault(t, i)
        special = sorted((t for t, ty in zip(self.tokens, self.types) if ty in (3, 4) and t), key=len, reverse=True)
        self.special_rx = re.compile("(" + "|".join(map(re.escape, special)) + ")") if special else None
        self.add_prefix = bool(meta.get("tokenizer.ggml.add_space_prefix", True))
        self.unk = int(meta.get("tokenizer.ggml.unknown_token_id", 0))
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.bos = meta.get("tokenizer.ggml.bos_token_id") if meta.get("tokenizer.ggml.add_bos_token", True) else None
        self.byte_id = {{b: self.ids.get(f"<0x{{b:02X}}>") for b in range(256)}}
        self.eos_ids = {{i for i, (t, ty) in enumerate(zip(self.tokens, self.types))
                        if i == self.eos or (ty == 3 and t in ("</s>", "<end_of_turn>", "<|end|>", "<|im_end|>", "<|eot_id|>"))}}

    def _spm(self, text: str) -> list[int]:
        syms = list(text)
        n = len(syms)
        prev, nxt = list(range(-1, n - 1)), list(range(1, n + 1))
        nxt[-1] = -1
        heap = []

        def add(l: int, r: int) -> None:
            if l < 0 or r < 0:
                return
            tid = self.ids.get(syms[l] + syms[r])
            if tid is not None:
                heapq.heappush(heap, (-self.scores[tid], l, r, len(syms[l]) + len(syms[r])))

        for i in range(1, n):
            add(i - 1, i)
        while heap:
            _, l, r, size = heapq.heappop(heap)
            if not syms[l] or not syms[r] or nxt[l] != r or len(syms[l]) + len(syms[r]) != size:
                continue
            syms[l], syms[r] = syms[l] + syms[r], ""
            nxt[l] = nxt[r]
            if nxt[r] >= 0:
                prev[nxt[r]] = l
            add(prev[l], l)
            add(l, nxt[l])
        out, i = [], 0
        while 0 <= i < n:
            sym = syms[i]
            if sym in self.ids:
                out.append(self.ids[sym])
            else:
                out.extend(self.byte_id[b] if self.byte_id[b] is not None else self.unk for b in sym.encode("utf-8"))
            i = nxt[i]
        return out

    def encode(self, text: str, special: bool = True) -> list[int]:
        out, prev_special = [], True
        chunks = self.special_rx.split(text) if (special and self.special_rx) else [text]
        for k, chunk in enumerate(chunks):
            if special and self.special_rx and k % 2 == 1:
                out.append(self.ids[chunk])
                prev_special = True
                continue
            if not chunk:
                continue
            t = (" " if self.add_prefix and prev_special else "") + chunk
            out.extend(self._spm(t.replace(" ", "\\u2581")))
            prev_special = False
        return out

    def decode(self, ids: list[int], *, skip_special: bool = False, final: bool = True) -> str:
        bs = bytearray()
        for i in ids:
            if skip_special and (i in self.eos_ids or self.types[i] == 3):
                continue
            t = self.tokens[i]
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{{2}})>", t) if self.types[i] == 6 else None
            bs += bytes([int(m.group(1), 16)]) if m else (t if self.types[i] in (3, 4, 5) else t.replace("\\u2581", " ")).encode("utf-8")
        s_out = codecs.utf_8_decode(bs, "replace", final)[0]
        return s_out[1:] if self.add_prefix and s_out.startswith(" ") else s_out

    def is_stop(self, i: int) -> bool:
        return i in self.eos_ids''')

    else:
        # Fallback for gemma4 / rwkv tokenizer types on Tier 1 if ever paired
        c = cg.Collector()
        tok_cls = tc.TOKENIZERS[s.tokenizer_kind]
        c.take("trace_core", tok_cls.__name__)
        raw_tok = c.section()
        for alias in ("core", "ic"):
            raw_tok = cg._drop_prefix(raw_tok, alias)
        parts.append(raw_tok + f"\n\nGGUFTokenizer = {tok_cls.__name__}")

    parts.append('''class HFTokenizerAdapter:
    """Optional adapter around transformers.AutoTokenizer matching GGUFTokenizer's interface."""

    def __init__(self, hf_tok):
        self._tok = hf_tok
        self.bos = hf_tok.bos_token_id if getattr(hf_tok, "add_bos_token", False) else None
        eos = hf_tok.eos_token_id
        self.eos_ids = set(eos) if isinstance(eos, (list, tuple, set)) else ({int(eos)} if eos is not None else set())
        self.tokens = [hf_tok.convert_ids_to_tokens(i) or "" for i in range(len(hf_tok))]

    def encode(self, text: str, special: bool = True) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode(self, ids: list[int], *, skip_special: bool = False, final: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special, clean_up_tokenization_spaces=False)

    def is_stop(self, i: int) -> bool:
        return i in self.eos_ids


def prompt_ids(tok, prompt: str) -> list[int]:
    ids = tok.encode(prompt)
    if getattr(tok, "bos", None) is not None and (not ids or ids[0] != tok.bos):
        ids = [tok.bos] + ids
    return ids


def _generation_tag():
    from jinja2 import nodes
    from jinja2.ext import Extension

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    return Generation


def render_chat(meta: dict, messages: list[dict], thinking: bool = False) -> str:
    """Render messages with the GGUF's embedded Jinja2 chat template (raises explicitly on error)."""
    tpl = meta.get("tokenizer.chat_template")
    if not tpl:
        s_out = "".join(f"<|im_start|>{m['role']}\\n{m['content']}<|im_end|>\\n" for m in messages)
        return s_out + "<|im_start|>assistant\\n"
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg: str):
        raise ValueError(msg)

    def strftime_now(fmt: str) -> str:
        return datetime.datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_generation_tag()])
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    toks = meta.get("tokenizer.ggml.tokens") or []
    tok_str = lambda k: toks[meta[k]] if isinstance(meta.get(k), int) and 0 <= meta[k] < len(toks) else ""
    return env.from_string(tpl).render(
        messages=messages,
        add_generation_prompt=True,
        enable_thinking=bool(thinking),
        bos_token=tok_str("tokenizer.ggml.bos_token_id"),
        eos_token=tok_str("tokenizer.ggml.eos_token_id"),
    )''')

    return imports + "\n\n\n".join(parts)


def _emit_generation_section(s: PyTorchModelSpec, standalone_imports: bool = False) -> str:
    P = s.class_prefix
    eos_default = repr(list(s.eos_token_ids))
    imports = ""
    if standalone_imports:
        imports = (
            "from __future__ import annotations\n\n"
            "import argparse\n"
            "from dataclasses import dataclass, field\n"
            "import json\n"
            "from pathlib import Path\n"
            "import sys\n"
            "from typing import Callable, Iterator, Optional\n\n"
            "import torch\n"
            "import torch.nn.functional as F\n\n"
            "if str(Path(__file__).resolve().parent) not in sys.path:\n"
            "    sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
            f"from modeling import {P}ForCausalLM, KVCache\n"
            "from gguf_loader import load_gguf_model\n"
            "from tokenizer import GGUFTokenizer, HFTokenizerAdapter, prompt_ids, render_chat\n\n\n"
        )

    body = f'''LogitsProcessor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    do_sample: Optional[bool] = None
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repeat_last_n: int = 64
    mirostat: int = 0                 # 0 (disabled) or 2 (Mirostat v2)
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1
    eos_token_ids: list[int] = field(default_factory=lambda: {eos_default})
    pad_token_id: int = 0
    stop_strings: list[str] = field(default_factory=list)
    seed: Optional[int] = 0
    max_context_len: Optional[int] = None
    kv_eviction: str = "error"        # "error" | "sliding"
    sink_tokens: int = 4
    kv_dtype: Optional[torch.dtype] = None


class _JsonPrefixChecker:
    """Zero-dependency RFC 8259 incremental prefix validator for constrained JSON generation (--json)."""

    @staticmethod
    def check(text: str) -> str:
        """Return 'complete' (valid closed root JSON), 'incomplete' (valid prefix), or 'invalid'."""
        i, n = 0, len(text)
        while i < n and text[i] in " \\t\\r\\n":
            i += 1
        if i >= n:
            return "incomplete"
        if text[i] not in "{{[":
            return "invalid"

        stack: list[str] = []
        expect = "value"

        while i < n:
            ch = text[i]
            if expect == "after_root":
                if ch in " \\t\\r\\n":
                    i += 1
                    continue
                return "invalid"
            if ch in " \\t\\r\\n":
                i += 1
                continue

            if expect in ("value", "value_or_end", "key_or_end"):
                if expect == "value_or_end" and ch == "]" and stack and stack[-1] == "[":
                    stack.pop()
                    expect = "comma_or_end" if stack else "after_root"
                    i += 1
                    continue
                if expect == "key_or_end" and ch == "}}" and stack and stack[-1] == "{{":
                    stack.pop()
                    expect = "comma_or_end" if stack else "after_root"
                    i += 1
                    continue
                if expect == "key_or_end":
                    if ch != '"':
                        return "invalid"
                    res, i = _JsonPrefixChecker._scan_string(text, i + 1)
                    if res != "ok":
                        return res
                    expect = "colon"
                    continue
                # Parsing a JSON value
                if ch == "{{":
                    stack.append("{{")
                    expect = "key_or_end"
                    i += 1
                elif ch == "[":
                    stack.append("[")
                    expect = "value_or_end"
                    i += 1
                elif ch == '"':
                    res, i = _JsonPrefixChecker._scan_string(text, i + 1)
                    if res != "ok":
                        return res
                    expect = "comma_or_end" if stack else "after_root"
                elif ch in "-0123456789":
                    res, i = _JsonPrefixChecker._scan_number(text, i)
                    if res == "invalid":
                        return "invalid"
                    if res == "incomplete":
                        return "incomplete"
                    expect = "comma_or_end" if stack else "after_root"
                elif ch in ("t", "f", "n"):
                    lit = {{"t": "true", "f": "false", "n": "null"}}[ch]
                    seg = text[i : i + len(lit)]
                    if not lit.startswith(seg):
                        return "invalid"
                    if len(seg) < len(lit):
                        return "incomplete"
                    i += len(lit)
                    expect = "comma_or_end" if stack else "after_root"
                else:
                    return "invalid"
            elif expect == "colon":
                if ch != ":":
                    return "invalid"
                expect = "value"
                i += 1
            elif expect == "comma_or_end":
                top = stack[-1]
                close = "}}" if top == "{{" else "]"
                if ch == close:
                    stack.pop()
                    expect = "comma_or_end" if stack else "after_root"
                    i += 1
                elif ch == ",":
                    expect = "key" if top == "{{" else "value"
                    i += 1
                else:
                    return "invalid"
            elif expect == "key":
                if ch != '"':
                    return "invalid"
                res, i = _JsonPrefixChecker._scan_string(text, i + 1)
                if res != "ok":
                    return res
                expect = "colon"
        return "complete" if expect == "after_root" else "incomplete"

    @staticmethod
    def _scan_string(text: str, i: int) -> tuple[str, int]:
        n = len(text)
        while i < n:
            c = text[i]
            if c == '"':
                return "ok", i + 1
            if c == "\\\\":
                if i + 1 >= n:
                    return "incomplete", n
                esc = text[i + 1]
                if esc == "u":
                    hex_part = text[i + 2 : i + 6]
                    if any(h not in "0123456789abcdefABCDEF" for h in hex_part):
                        return "invalid", i
                    if len(hex_part) < 4:
                        return "incomplete", n
                    i += 6
                    continue
                if esc not in '"\\\\/bfnrt':
                    return "invalid", i
                i += 2
                continue
            if ord(c) < 0x20:
                return "invalid", i
            i += 1
        return "incomplete", n

    @staticmethod
    def _scan_number(text: str, start: int) -> tuple[str, int]:
        n = len(text)
        i = start
        if text[i] == "-":
            i += 1
            if i >= n:
                return "incomplete", n
        if text[i] == "0":
            i += 1
            if i < n and text[i].isdigit():
                return "invalid", i
        elif text[i].isdigit():
            while i < n and text[i].isdigit():
                i += 1
        else:
            return "invalid", i
        if i < n and text[i] == ".":
            i += 1
            if i >= n:
                return "incomplete", n
            if not text[i].isdigit():
                return "invalid", i
            while i < n and text[i].isdigit():
                i += 1
        if i < n and text[i] in "eE":
            i += 1
            if i >= n:
                return "incomplete", n
            if text[i] in "+-":
                i += 1
                if i >= n:
                    return "incomplete", n
            if not text[i].isdigit():
                return "invalid", i
            while i < n and text[i].isdigit():
                i += 1
        return "ok", i


class JsonSchemaLogitsProcessor:
    """Masks logits at each step so generated output is guaranteed to be valid RFC 8259 JSON."""

    def __init__(self, tok, prompt_len: int, eos_ids: list[int]):
        self.tok = tok
        self.prompt_len = prompt_len
        self.eos_ids = set(eos_ids)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        out = scores.clone()
        for b in range(input_ids.shape[0]):
            gen_ids = input_ids[b, self.prompt_len :].tolist()
            prefix = self.tok.decode(gen_ids, skip_special=True)
            state = _JsonPrefixChecker.check(prefix)
            if state == "complete":
                # Root JSON object/array is closed: force EOS if available
                allowed = [eid for eid in self.eos_ids if eid < out.shape[-1]]
                if allowed:
                    mask = torch.ones_like(out[b], dtype=torch.bool)
                    mask[allowed] = False
                    out[b] = out[b].masked_fill(mask, float("-inf"))
                    continue
            # Evaluate tokens in descending logit order and keep sufficient valid top candidates
            order = torch.argsort(out[b], descending=True)
            valid_ids: list[int] = []
            for tid_t in order:
                tid = int(tid_t.item())
                if tid in self.eos_ids:
                    if state == "complete":
                        valid_ids.append(tid)
                    continue
                cand = self.tok.decode(gen_ids + [tid], skip_special=True)
                res = _JsonPrefixChecker.check(cand)
                if res in ("incomplete", "complete"):
                    valid_ids.append(tid)
                    if len(valid_ids) >= 64:
                        break
            if valid_ids:
                mask = torch.ones_like(out[b], dtype=torch.bool)
                mask[valid_ids] = False
                out[b] = out[b].masked_fill(mask, float("-inf"))
        return out


def _apply_penalties(
    logits: torch.Tensor,
    history_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    gen_cfg: GenerationConfig,
) -> torch.Tensor:
    rep_p = gen_cfg.repetition_penalty
    freq_p = gen_cfg.frequency_penalty
    pres_p = gen_cfg.presence_penalty
    if rep_p == 1.0 and freq_p == 0.0 and pres_p == 0.0:
        return logits
    out = logits.clone()
    window = gen_cfg.repeat_last_n
    for b in range(out.shape[0]):
        seq = history_ids[b]
        if attention_mask is not None:
            seq = seq[attention_mask[b].bool()]
        if window and window > 0:
            seq = seq[-window:]
        if seq.numel() == 0:
            continue
        uniq, counts = torch.unique(seq, return_counts=True)
        valid = (uniq >= 0) & (uniq < out.shape[-1])
        uniq, counts = uniq[valid], counts[valid]
        if rep_p != 1.0:
            s_vals = out[b, uniq]
            out[b, uniq] = torch.where(s_vals < 0, s_vals * rep_p, s_vals / rep_p)
        if freq_p != 0.0 or pres_p != 0.0:
            out[b, uniq] = out[b, uniq] - counts.to(out.dtype) * freq_p - (counts > 0).to(out.dtype) * pres_p
    return out


def _sample_next_token(
    logits: torch.Tensor,
    gen_cfg: GenerationConfig,
    rng: Optional[torch.Generator],
    mirostat_mu: Optional[torch.Tensor],
) -> torch.Tensor:
    """Sample or argmax [B, V] logits with tie-safe top_k, top_p, min_p, or Mirostat v2."""
    do_sample = gen_cfg.do_sample if gen_cfg.do_sample is not None else (gen_cfg.temperature > 0.0)
    if not do_sample or gen_cfg.temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scores = logits.to(torch.float32) / float(gen_cfg.temperature)
    bsz, vocab = scores.shape

    if gen_cfg.mirostat == 2 and mirostat_mu is not None:
        next_tokens = []
        for b in range(bsz):
            probs = F.softmax(scores[b], dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            surprise = -torch.log2(sorted_p.clamp(min=1e-12))
            keep_mask = surprise <= mirostat_mu[b]
            keep_mask[0] = True
            filt_p = sorted_p[keep_mask]
            filt_p = filt_p / filt_p.sum()
            pick_pos = torch.multinomial(filt_p, num_samples=1, generator=rng)
            token_id = sorted_idx[keep_mask][pick_pos]
            obs_surprise = -torch.log2(probs[token_id].clamp(min=1e-12))
            mirostat_mu[b] = mirostat_mu[b] - gen_cfg.mirostat_eta * (obs_surprise.squeeze() - gen_cfg.mirostat_tau)
            next_tokens.append(token_id)
        return torch.stack(next_tokens, dim=0)

    if gen_cfg.top_k and 0 < gen_cfg.top_k < vocab:
        top_vals, top_idx = torch.topk(scores, gen_cfg.top_k, dim=-1)
        masked = torch.full_like(scores, float("-inf"))
        scores = masked.scatter(-1, top_idx, top_vals)

    probs = F.softmax(scores, dim=-1)

    if gen_cfg.min_p and 0.0 < gen_cfg.min_p < 1.0:
        p_max = probs.max(dim=-1, keepdim=True).values
        probs = torch.where(probs < (gen_cfg.min_p * p_max), torch.zeros_like(probs), probs)

    if gen_cfg.top_p and 0.0 < gen_cfg.top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        remove = (cum_p - sorted_p) >= gen_cfg.top_p
        remove[:, 0] = False
        sorted_p = sorted_p.masked_fill(remove, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_p)

    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.multinomial(probs, num_samples=1, generator=rng)


def prepare_batched_inputs(
    sequences: list[list[int]],
    pad_token_id: int = 0,
    device: str | torch.device = "cpu",
    padding_side: str = "left",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length token lists into [B, T] input_ids + attention_mask (left-padded by default for generation)."""
    if not sequences or any(len(s) == 0 for s in sequences):
        raise ValueError("Every prompt in the batch must contain at least one token")
    max_len = max(len(s) for s in sequences)
    bsz = len(sequences)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(sequences):
        n = len(seq)
        if padding_side == "left":
            input_ids[i, max_len - n :] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, max_len - n :] = 1
        else:
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, :n] = 1
    return input_ids, attn_mask


@torch.inference_mode()
def generate(
    model: {P}ForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    gen_config: Optional[GenerationConfig] = None,
    tokenizer=None,
    logits_processors: Optional[list[LogitsProcessor]] = None,
) -> torch.Tensor:
    """Batched autoregressive generation with KV caching, deterministic seeding, samplers, and stop strings."""
    cfg = gen_config or GenerationConfig()
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    device = input_ids.device
    bsz, prompt_len = input_ids.shape
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    max_ctx = cfg.max_context_len or model.config.max_position_embeddings
    cache = KVCache(
        model.config.num_hidden_layers,
        max_cache_len=max_ctx,
        kv_eviction=cfg.kv_eviction,
        sink_tokens=cfg.sink_tokens,
        kv_dtype=cfg.kv_dtype,
    )
    rng = None
    if cfg.seed is not None:
        rng = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
        rng.manual_seed(int(cfg.seed))
    mirostat_mu = torch.full((bsz,), 2.0 * cfg.mirostat_tau, dtype=torch.float32, device=device) if cfg.mirostat == 2 else None
    eos_set = set(cfg.eos_token_ids)
    finished = torch.zeros(bsz, dtype=torch.bool, device=device)

    all_ids = input_ids
    cur_input = input_ids
    cur_mask = attention_mask

    for step in range(cfg.max_new_tokens):
        if cfg.max_new_tokens <= 0:
            break
        out = model(input_ids=cur_input, attention_mask=cur_mask, past_key_values=cache, use_cache=True)
        next_logits = out.logits[:, -1, :]
        next_logits = _apply_penalties(next_logits, all_ids, cur_mask, cfg)
        if logits_processors:
            for proc in logits_processors:
                next_logits = proc(all_ids, next_logits)

        sample_logits = next_logits.cpu() if (rng is not None and rng.device.type == "cpu" and device.type != "cpu") else next_logits
        next_tok = _sample_next_token(sample_logits, cfg, rng, mirostat_mu.cpu() if (mirostat_mu is not None and sample_logits.device.type == "cpu") else mirostat_mu).to(device)
        next_tok = torch.where(finished.unsqueeze(1), torch.full_like(next_tok, cfg.pad_token_id), next_tok)
        all_ids = torch.cat([all_ids, next_tok], dim=1)
        cur_mask = torch.cat([cur_mask, (~finished).to(torch.long).unsqueeze(1)], dim=1)

        for b in range(bsz):
            if not finished[b]:
                tid = int(next_tok[b, 0].item())
                if tid in eos_set or (tokenizer is not None and tokenizer.is_stop(tid)):
                    finished[b] = True
                elif cfg.stop_strings and tokenizer is not None:
                    text_so_far = tokenizer.decode(all_ids[b, prompt_len:].tolist(), skip_special=True)
                    if any(ss in text_so_far for ss in cfg.stop_strings):
                        finished[b] = True

        if bool(finished.all()) or step + 1 >= cfg.max_new_tokens:
            break
        cur_input = next_tok

    return all_ids


@torch.inference_mode()
def generate_stream(
    model: {P}ForCausalLM,
    ids: list[int],
    tokenizer,
    gen_config: Optional[GenerationConfig] = None,
    logits_processors: Optional[list[LogitsProcessor]] = None,
) -> Iterator[str]:
    """UTF-8-safe token-by-token streaming generator with a rolling holdback buffer for custom --stop strings."""
    cfg = gen_config or GenerationConfig()
    if cfg.max_new_tokens <= 0:
        return
    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    max_ctx = cfg.max_context_len or model.config.max_position_embeddings
    cache = KVCache(
        model.config.num_hidden_layers,
        max_cache_len=max_ctx,
        kv_eviction=cfg.kv_eviction,
        sink_tokens=cfg.sink_tokens,
        kv_dtype=cfg.kv_dtype,
    )
    rng = None
    if cfg.seed is not None:
        rng = torch.Generator(device=device.type if device.type == "cuda" else "cpu")
        rng.manual_seed(int(cfg.seed))
    mirostat_mu = torch.full((1,), 2.0 * cfg.mirostat_tau, dtype=torch.float32, device=device) if cfg.mirostat == 2 else None
    eos_set = set(cfg.eos_token_ids)
    stops = [s_str for s_str in cfg.stop_strings if s_str]
    holdback = max((len(s_str) - 1 for s_str in stops), default=0)

    all_ids = input_ids
    cur_input = input_ids
    generated: list[int] = []
    emitted_chars = 0

    for step in range(cfg.max_new_tokens):
        out = model(input_ids=cur_input, past_key_values=cache, use_cache=True)
        next_logits = _apply_penalties(out.logits[:, -1, :], all_ids, None, cfg)
        if logits_processors:
            for proc in logits_processors:
                next_logits = proc(all_ids, next_logits)
        sample_logits = next_logits.cpu() if (rng is not None and rng.device.type == "cpu" and device.type != "cpu") else next_logits
        next_tok = _sample_next_token(sample_logits, cfg, rng, mirostat_mu.cpu() if (mirostat_mu is not None and sample_logits.device.type == "cpu") else mirostat_mu).to(device)
        tid = int(next_tok[0, 0].item())
        if tid in eos_set or tokenizer.is_stop(tid):
            break
        generated.append(tid)
        all_ids = torch.cat([all_ids, next_tok], dim=1)

        decoded = tokenizer.decode(generated, skip_special=True, final=False)
        # Never emit a trailing U+FFFD that could simply be an incomplete multi-byte UTF-8 sequence
        safe_text = decoded[:-1] if decoded.endswith("\\ufffd") else decoded

        hit_pos = None
        for s_str in stops:
            idx = safe_text.find(s_str)
            if idx != -1 and (hit_pos is None or idx < hit_pos):
                hit_pos = idx
        if hit_pos is not None:
            if hit_pos > emitted_chars:
                yield safe_text[emitted_chars:hit_pos]
            return

        flush_upto = max(emitted_chars, len(safe_text) - holdback)
        if flush_upto > emitted_chars:
            yield safe_text[emitted_chars:flush_upto]
            emitted_chars = flush_upto

        if step + 1 >= cfg.max_new_tokens:
            break
        cur_input = next_tok

    final_text = tokenizer.decode(generated, skip_special=True, final=True)
    for s_str in stops:
        idx = final_text.find(s_str)
        if idx != -1:
            final_text = final_text[:idx]
    if len(final_text) > emitted_chars:
        yield final_text[emitted_chars:]


def main() -> None:
    p = argparse.ArgumentParser(description="Run or export this GGUF model in native PyTorch ({P}ForCausalLM).")
    p.add_argument("model", help="path to the .gguf file (or first shard of a split model)")
    p.add_argument("prompt", nargs="?", default="", help="input prompt (omit when using --prompt-file or --export-hf)")
    p.add_argument("-n", "--tokens", "--max-new-tokens", dest="max_new_tokens", type=int, default=64)
    p.add_argument("--dtype", default="auto", choices=("auto", "fp32", "bf16", "fp16"))
    p.add_argument("--kv-dtype", default="auto", choices=("auto", "fp32", "bf16", "fp16"))
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, mps")
    p.add_argument("--threads", type=int, default=None, help="CPU intra-op thread count")
    p.add_argument("--attn", default="sdpa", choices=("sdpa", "eager"), help="attention kernel implementation")
    p.add_argument("--compile", action="store_true", help="wrap model with torch.compile()")
    p.add_argument("--chat", action="store_true", help="format prompt(s) with the model's Jinja2 chat template")
    p.add_argument("--system", default=None, help="optional system message when --chat is active")
    p.add_argument("--prompt-file", default=None, help="text file with one prompt per line for batched generation")
    p.add_argument("--hf-tokenizer", default=None, help="optional Hugging Face tokenizer repo or local directory")
    p.add_argument("--no-stream", action="store_true", help="disable token-by-token streaming output")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--frequency-penalty", type=float, default=0.0)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--repeat-last-n", type=int, default=64)
    p.add_argument("--mirostat", type=int, default=0, choices=(0, 2))
    p.add_argument("--mirostat-tau", type=float, default=5.0)
    p.add_argument("--mirostat-eta", type=float, default=0.1)
    p.add_argument("--stop", action="append", default=[], help="custom stop string (repeatable)")
    p.add_argument("--json", action="store_true", help="constrain generation to valid RFC 8259 JSON")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true", help="enable torch.use_deterministic_algorithms(True)")
    p.add_argument("--max-context", type=int, default=None, help="override max KV cache context length")
    p.add_argument("--kv-eviction", default="error", choices=("error", "sliding"))
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--export-hf", default=None, help="save Hugging Face config.json + safetensors to this directory")
    a = p.parse_args()

    if a.threads is not None and a.threads > 0:
        torch.set_num_threads(a.threads)
    if a.deterministic:
        torch.use_deterministic_algorithms(True)

    model, meta = {P}ForCausalLM.from_gguf(a.model, dtype=a.dtype, device=a.device, attn_implementation=a.attn)
    if a.export_hf:
        out_dir = model.save_hf_checkpoint(a.export_hf)
        print(f"Saved Hugging Face checkpoint to {{out_dir}}")
        if not a.prompt and not a.prompt_file:
            return

    if a.compile:
        model = torch.compile(model)

    if a.hf_tokenizer:
        from transformers import AutoTokenizer
        tok = HFTokenizerAdapter(AutoTokenizer.from_pretrained(a.hf_tokenizer))
    else:
        tok = GGUFTokenizer(meta)

    kv_dt = None if a.kv_dtype == "auto" else {{"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}}[a.kv_dtype]
    gen_cfg = GenerationConfig(
        max_new_tokens=a.max_new_tokens,
        temperature=a.temperature,
        top_k=a.top_k,
        top_p=a.top_p,
        min_p=a.min_p,
        repetition_penalty=a.repetition_penalty,
        frequency_penalty=a.frequency_penalty,
        presence_penalty=a.presence_penalty,
        repeat_last_n=a.repeat_last_n,
        mirostat=a.mirostat,
        mirostat_tau=a.mirostat_tau,
        mirostat_eta=a.mirostat_eta,
        eos_token_ids=sorted(set(model.config.eos_token_ids) | set(getattr(tok, "eos_ids", ()))),
        stop_strings=list(a.stop),
        seed=a.seed,
        max_context_len=a.max_context,
        kv_eviction=a.kv_eviction,
        sink_tokens=a.sink_tokens,
        kv_dtype=kv_dt,
    )

    def format_prompt(raw_text: str) -> list[int]:
        if a.chat:
            msgs = ([{{"role": "system", "content": a.system}}] if a.system else []) + [{{"role": "user", "content": raw_text}}]
            rendered = render_chat(meta, msgs)
        else:
            rendered = raw_text
        ids = prompt_ids(tok, rendered)
        if not ids:
            p.error("Prompt produced zero tokens")
        return ids

    if a.prompt_file:
        lines = [ln.strip() for ln in Path(a.prompt_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        seqs = [format_prompt(ln) for ln in lines]
        dev = next(model.parameters()).device
        inp_ids, attn_mask = prepare_batched_inputs(seqs, pad_token_id=gen_cfg.pad_token_id, device=dev, padding_side="left")
        procs = [JsonSchemaLogitsProcessor(tok, inp_ids.shape[1], gen_cfg.eos_token_ids)] if a.json else None
        out_ids = generate(model, inp_ids, attention_mask=attn_mask, gen_config=gen_cfg, tokenizer=tok, logits_processors=procs)
        prompt_w = inp_ids.shape[1]
        for idx, row in enumerate(out_ids):
            reply = tok.decode(row[prompt_w:].tolist(), skip_special=True)
            for ss in gen_cfg.stop_strings:
                if ss and ss in reply:
                    reply = reply[: reply.index(ss)]
            print(f"[{{idx + 1}}] {{reply}}")
        return

    if not a.prompt:
        p.error("Provide a prompt, --prompt-file, or --export-hf")
    ids = format_prompt(a.prompt)
    procs = [JsonSchemaLogitsProcessor(tok, len(ids), gen_cfg.eos_token_ids)] if a.json else None

    if a.no_stream:
        dev = next(model.parameters()).device
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        out_ids = generate(model, inp, gen_config=gen_cfg, tokenizer=tok, logits_processors=procs)
        reply = tok.decode(out_ids[0, len(ids) :].tolist(), skip_special=True)
        for ss in gen_cfg.stop_strings:
            if ss and ss in reply:
                reply = reply[: reply.index(ss)]
        print(reply)
    else:
        for chunk in generate_stream(model, ids, tok, gen_config=gen_cfg, logits_processors=procs):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        print()


if __name__ == "__main__":
    main()'''

    return imports + body


# ------------------------------------------------------------------ Public generators

def generate_pytorch(path) -> str:
    """Generate a single self-contained, specialized native PyTorch model_pytorch.py for this GGUF."""
    s = extract_spec(path)
    P = s.class_prefix

    top_imports = "\n".join([
        "from __future__ import annotations",
        "",
        "import argparse",
        "from array import array",
        "import codecs",
        "from dataclasses import dataclass, field",
        "import datetime",
        *(['from enum import IntEnum'] if (set(s.quant_types) & {"Q1_0", "Q2_0", "F8_E4M3", "PTQ1_0"}) else []),
        *(['import heapq'] if s.tokenizer_kind in ("llama", "gemma4") else []),
        "import json",
        "import math",
        "from pathlib import Path",
        "import re",
        "import struct",
        "import sys",
        "from typing import Callable, Iterator, Optional",
        *(['import unicodedata'] if s.tokenizer_kind == "gpt2" else []),
        "",
        "import numpy as np",
        "import torch",
        "import torch.nn as nn",
        "import torch.nn.functional as F",
        "from torch.utils.checkpoint import checkpoint as torch_checkpoint",
        "from gguf import GGMLQuantizationType as QT, GGUFValueType as VT",
        *(['from gguf.constants import GGML_QUANT_SIZES'] if (set(s.quant_types) & {"Q1_0", "Q2_0", "F8_E4M3", "PTQ1_0"}) else []),
        "from gguf.gguf_reader import GGUFReader as _BaseGGUFReader, ReaderField"
        + (", ReaderTensor" if (set(s.quant_types) & {"Q1_0", "Q2_0", "F8_E4M3", "PTQ1_0"}) else ""),
        "from gguf.quants import dequantize as _gguf_dequantize",
    ])

    sec1 = _emit_modeling_section(s, standalone_imports=False)
    sec2 = _emit_gguf_loader_section(s, standalone_imports=False)
    sec3 = _emit_tokenizer_section(s, standalone_imports=False)
    sec4 = _emit_generation_section(s, standalone_imports=False)
    aliases = (
        f"MODEL_CLASS = {P}ForCausalLM\n"
        f"CONFIG_CLASS = {P}Config\n"
        "TOKENIZER_CLASS = GGUFTokenizer\n"
        f"MODEL_ARCH = {s.arch!r}\n"
        f"HF_MODEL_TYPE = {s.hf_model_type!r}"
    )

    code = "\n\n\n".join([
        _emit_header(path, s),
        top_imports,
        "# ============================================================== 1. pure PyTorch model (Hugging Face compatible)\n\n" + sec1,
        "# ============================================================== 2. GGUF weight loader & RoPE un-permuter\n\n" + sec2,
        "# ============================================================== 3. tokenizer & chat template\n\n" + sec3,
        aliases,
        "# ============================================================== 4. GenerationConfig, samplers, streaming & CLI\n\n" + sec4,
    ]) + "\n"
    compile(code, "model_pytorch.py", "exec")
    return code


def generate_pytorch_package(path) -> dict[str, str]:
    """Generate a multi-file Hugging Face-style PyTorch package: modeling.py, gguf_loader.py, tokenizer.py, generate.py, README.md."""
    s = extract_spec(path)
    P = s.class_prefix
    modeling_py = _emit_header(path, s) + "\n\n" + _emit_modeling_section(s, standalone_imports=True) + "\n"
    # Wire from_gguf lazily inside modeling.py so modeling.py has zero top-level dependency on gguf_loader.py
    modeling_py = modeling_py.replace(
        "        return load_gguf_model(path, dtype=dtype, device=device, attn_implementation=attn_implementation)",
        "        from gguf_loader import load_gguf_model\n        return load_gguf_model(path, dtype=dtype, device=device, attn_implementation=attn_implementation)",
    )
    loader_py = _emit_gguf_loader_section(s, standalone_imports=True) + "\n"
    tokenizer_py = _emit_tokenizer_section(s, standalone_imports=True) + "\n"
    generate_py = _emit_generation_section(s, standalone_imports=True) + "\n"

    for fname, src in (("modeling.py", modeling_py), ("gguf_loader.py", loader_py),
                       ("tokenizer.py", tokenizer_py), ("generate.py", generate_py)):
        compile(src, fname, "exec")

    readme = f"""# {s.model_name} — Native PyTorch Package (`{P}ForCausalLM`)

Generated from `{Path(sc.open_model(path)['path']).name}` by LLM Decoder.

## Files

- `modeling.py` — Pure PyTorch `nn.Module` architecture (`{P}Config`, `{P}ForCausalLM`, `KVCache`) with zero GGUF/tokenizer imports, Hugging Face `{s.hf_model_type}` `state_dict` keys, SDPA/eager attention, autograd causal LM loss, and gradient checkpointing.
- `gguf_loader.py` — Streaming GGUF weight loader into `meta`-device parameters{" with exact Q/K RoPE weight un-permutation" if s.rope_gguf_interleaved else ""}.
- `tokenizer.py` — Standalone GGUF tokenizer (`{s.tokenizer_kind}`{f" / `{s.tokenizer_pre}`" if s.tokenizer_pre else ""}), Jinja2 `render_chat()`, and `HFTokenizerAdapter`.
- `generate.py` — `GenerationConfig`, composable samplers (`top_k`, `top_p`, `min_p`, repetition/frequency/presence penalties, Mirostat v2, `--json`), batched `generate()`, UTF-8-safe `generate_stream()`, and CLI.

## Quick Start

```bash
pip install torch numpy gguf jinja2
python generate.py /path/to/model.gguf "The capital of France is"
python generate.py /path/to/model.gguf "Explain quantum tunneling" --chat --dtype bf16 --device auto
python generate.py /path/to/model.gguf --export-hf ./hf_checkpoint
```

## Fine-Tuning Example

```python
import torch
from modeling import {P}ForCausalLM

model, meta = {P}ForCausalLM.from_gguf("/path/to/model.gguf", dtype="bf16", device="auto")
model.train()
model.gradient_checkpointing_enable()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

batch_ids = torch.tensor([[1, 42, 99, 123, 7]], device=next(model.parameters()).device)
out = model(input_ids=batch_ids, labels=batch_ids)
out.loss.backward()
optimizer.step()
```
"""
    return {
        "modeling.py": modeling_py,
        "gguf_loader.py": loader_py,
        "tokenizer.py": tokenizer_py,
        "generate.py": generate_py,
        "README.md": readme,
    }


def generate_pytorch_zip(path) -> bytes:
    pkg = generate_pytorch_package(path)
    stem = Path(sc.open_model(path)["path"]).stem + "_pytorch"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in pkg.items():
            zf.writestr(f"{stem}/{name}", content.encode("utf-8"))
    return buf.getvalue()


def pytorch_benchmark_stamp(path, code: str) -> dict:
    m = sc.open_model(path)
    return {
        "version": PYTORCH_AUDIT_VERSION,
        "mode": "pytorch",
        "files": [list(part) for part in m["stamp"]],
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
    }


# ------------------------------------------------------------------ Isolated PyTorch Verification & Scoring

_PYTORCH_SUBPROCESS_CHECK = r'''
import importlib.util, json, sys
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("model_pytorch", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules["model_pytorch"] = mod
spec.loader.exec_module(mod)

gguf_path = sys.argv[2]
with open(sys.argv[3], encoding="utf-8") as f:
    job = json.load(f)

model, meta = mod.MODEL_CLASS.from_gguf(gguf_path, dtype="fp32", device="cpu", attn_implementation="eager")
tok = mod.TOKENIZER_CLASS(meta)

# 1. Self-consistency checks: prefill vs incremental KV cache, SDPA vs eager, batch padding, autograd + checkpointing
probe_ids = mod.prompt_ids(tok, job["probe_text"])[:16]
if len(probe_ids) < 4:
    probe_ids = [1, 2, 3, 4, 5]
inp = torch.tensor([probe_ids], dtype=torch.long)

with torch.no_grad():
    eager_full = model(inp, use_cache=False).logits[0].numpy()

    # Incremental 1-token-at-a-time KV cache
    cache = mod.KVCache(model.config.num_hidden_layers, model.config.max_position_embeddings)
    inc_rows = []
    for t_id in probe_ids:
        step_out = model(torch.tensor([[t_id]], dtype=torch.long), past_key_values=cache, use_cache=True)
        inc_rows.append(step_out.logits[0, 0].numpy())
    inc_full = np.stack(inc_rows, axis=0)
    kv_max_diff = float(np.max(np.abs(eager_full - inc_full)))

    # SDPA vs Eager
    model.config.attn_implementation = "sdpa"
    sdpa_full = model(inp, use_cache=False).logits[0].numpy()
    sdpa_max_diff = float(np.max(np.abs(eager_full - sdpa_full)))
    model.config.attn_implementation = "eager"

    # Left-padded batch=2 parity
    short = probe_ids[: max(2, len(probe_ids) // 2)]
    b_ids, b_mask = mod.prepare_batched_inputs([short, probe_ids], pad_token_id=0, padding_side="left")
    b_logits = model(b_ids, attention_mask=b_mask, use_cache=False).logits
    short_unpadded = model(torch.tensor([short], dtype=torch.long), use_cache=False).logits[0, -1].numpy()
    batch_max_diff = float(max(
        np.max(np.abs(b_logits[0, -1].numpy() - short_unpadded)),
        np.max(np.abs(b_logits[1].numpy() - eager_full)),
    ))

# Autograd + gradient checkpointing check (1 step on tiny slice)
model.train()
out_std = model(inp[:, :4], labels=inp[:, :4])
loss_std = float(out_std.loss.item())
out_std.loss.backward()
grad_norm_std = float(model.model.embed_tokens.weight.grad.norm().item())
model.zero_grad(set_to_none=True)

model.gradient_checkpointing_enable()
out_ckpt = model(inp[:, :4], labels=inp[:, :4])
loss_ckpt = float(out_ckpt.loss.item())
out_ckpt.loss.backward()
grad_norm_ckpt = float(model.model.embed_tokens.weight.grad.norm().item())
model.zero_grad(set_to_none=True)
model.gradient_checkpointing_disable()
model.eval()

autograd_ok = bool(
    np.isfinite(loss_std) and np.isfinite(grad_norm_std) and grad_norm_std > 0.0
    and abs(loss_std - loss_ckpt) < 1e-5 and abs(grad_norm_std - grad_norm_ckpt) / max(1e-8, grad_norm_std) < 1e-4
)

# 2. Evaluate benchmark cases (either against llama.cpp cases or trace_core FP32 cases)
case_results = []
with torch.no_grad():
    for k, case in enumerate(job["cases"]):
        print(f"STEP {k + 1}/{len(job['cases'])}", flush=True)
        cache = mod.KVCache(model.config.num_hidden_layers, model.config.max_position_embeddings)
        rows = []
        for j, top in enumerate(case["top"]):
            step_ids = [case["tokens"][j - 1]] if j else case["prompt"]
            t_in = torch.tensor([step_ids], dtype=torch.long)
            row = model(t_in, past_key_values=cache, use_cache=True).logits[0, -1].to(torch.float64).numpy()
            if not np.isfinite(row).all():
                raise ValueError(f"Non-finite logits in prompt {k + 1} step {j + 1}")
            z = row - row.max()
            p = np.exp(z)
            p /= p.sum()
            pick = int(np.argmax(row))
            rows.append({
                "pick": pick,
                "p_pick": float(p[pick]),
                "p": [float(p[i]) for i, _ in top],
                "top_logits": [float(row[i]) for i, _ in top],
            })
        chat_rendered = None
        if job.get("check_chat") and k == 0:
            try:
                chat_rendered = mod.render_chat(meta, [{"role": "user", "content": case["text"]}])
            except Exception as exc:
                chat_rendered = f"<error: {exc}>"
        case_results.append({
            "rows": rows,
            "tokenized": mod.prompt_ids(tok, case["text"]),
            "chat_rendered": chat_rendered,
        })

report = {
    "probe_ids": probe_ids,
    "probe_last_logits": eager_full[-1].astype(np.float64).tolist(),
    "kv_max_diff": kv_max_diff,
    "sdpa_max_diff": sdpa_max_diff,
    "batch_max_diff": batch_max_diff,
    "autograd_ok": autograd_ok,
    "cases": case_results,
}
with open(sys.argv[4], "w", encoding="utf-8") as f:
    json.dump(report, f, allow_nan=False)
'''


def score_pytorch(
    path,
    code: str | None = None,
    log=lambda m: None,
    cancel=None,
    prompts=None,
    n_new=None,
    server=None,
    require_llama_cpp: bool = False,
) -> dict:
    """Verify the generated native PyTorch program against:
      (A) trace_core's exact FP32 math (cpu_dot=False) + KV-cache / SDPA / batching / autograd self-checks, AND
      (B) llama.cpp reference server (when installed or explicitly provided)."""
    try:
        import torch as _torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("PyTorch ('torch') is not installed in this Python environment.") from exc

    if code is None:
        code = generate_pytorch(path)
    s = extract_spec(path)
    m = sc.open_model(path)
    size = sum(sz for _p, _t, sz in m["stamp"])
    prompts = (cg.PROMPTS[:4] if size > 4e9 else cg.PROMPTS) if prompts is None else list(prompts)
    n_new = (8 if size > 4e9 else 12) if n_new is None else int(n_new)

    exe = server
    if exe is None:
        try:
            exe = ic.find_llama_server()
        except FileNotFoundError:
            if require_llama_cpp:
                raise
            exe = None

    # Build reference cases from llama.cpp if available, else from trace_core FP32 (cpu_dot=False)
    ref_model, ref_tok, _ = tc.load_file(m["path"], lowmem_budget=int(0.45 * (tc.core.total_ram() or 8e9)))
    cases = []
    llama_chat_ref = None
    backend_name = "llama.cpp" if exe is not None else "trace_core (FP32 exact)"

    if exe is not None:
        log("Starting llama.cpp for reference predictions…")
        srv = cg._Server(m["path"], 1024, cancel, exe)
        try:
            try:
                llama_chat_ref = srv.post(
                    "/apply-template",
                    {"messages": [{"role": "user", "content": prompts[0]}], "chat_template_kwargs": {"enable_thinking": False}},
                ).get("prompt")
            except Exception:
                llama_chat_ref = None
            for i, prompt in enumerate(prompts):
                cg._check_cancel(cancel)
                log(f"llama.cpp: prompt {i + 1}/{len(prompts)}…")
                tokens = srv.post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
                ids = [int(t["id"] if isinstance(t, dict) else t) for t in tokens]
                r = srv.post("/completion", {"prompt": ids, "n_predict": n_new, "temperature": 0, "top_k": 1,
                                             "samplers": ["top_k"], "n_probs": 10, "cache_prompt": False,
                                             "post_sampling_probs": False, "return_tokens": True})
                new_ids = r.get("tokens") or []
                candidates = cg._reference_probabilities(r.get("completion_probabilities") or [], new_ids)
                cases.append({"text": prompt, "prompt": ids, "tokens": new_ids, "top": candidates})
        finally:
            srv.close()
    else:
        log("Computing exact FP32 reference continuation via trace_core…")
        for i, prompt in enumerate(prompts):
            cg._check_cancel(cancel)
            ids = tc.prompt_ids(ref_tok, prompt)
            st, rec = tc.State(ref_model.n_layer), tc.NullRecorder()
            new_ids, candidates = [], []
            cur = ids
            for _ in range(n_new):
                row = ref_model.logits(ref_model.forward(cur, st, rec))[-1].astype(np.float64)
                z = row - row.max()
                p = np.exp(z)
                p /= p.sum()
                pick = int(np.argmax(row))
                top10 = np.argsort(-row)[:10]
                new_ids.append(pick)
                candidates.append([(int(ti), float(p[ti])) for ti in top10])
                cur = [pick]
            cases.append({"text": prompt, "prompt": ids, "tokens": new_ids, "top": candidates})

    # Run isolated generated model_pytorch.py subprocess
    with tempfile.TemporaryDirectory(prefix="llmdec_pt_") as folder:
        tmp = Path(folder)
        (tmp / "model_pytorch.py").write_text(code, encoding="utf-8")
        job = {"cases": cases, "probe_text": prompts[0], "check_chat": True}
        (tmp / "job.json").write_text(json.dumps(job), encoding="utf-8")
        cg._check_cancel(cancel)
        log("Running generated native PyTorch program & self-consistency checks…")
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", _PYTORCH_SUBPROCESS_CHECK, str(tmp / "model_pytorch.py"),
             m["path"], str(tmp / "job.json"), str(tmp / "out.json")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        done = cg._watch_process(proc, cancel)
        tail = []
        try:
            with proc.stdout:
                for line in proc.stdout:
                    tail = (tail + [line.rstrip()])[-16:]
                    if line.startswith("STEP "):
                        log(f"PyTorch model: prompt {line[5:].strip()}…")
            proc.wait()
        finally:
            done.set()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        cg._check_cancel(cancel)
        if proc.returncode:
            raise RuntimeError("Generated PyTorch program failed:\n" + "\n".join(tail))
        report = json.loads((tmp / "out.json").read_text(encoding="utf-8"))

    # Direct FP32 logit comparison against trace_core (cpu_dot=False) on probe_ids
    st_probe = tc.State(ref_model.n_layer)
    ref_probe_logits = ref_model.logits(ref_model.forward(report["probe_ids"], st_probe, tc.NullRecorder()))[-1].astype(np.float64)
    pt_probe_logits = np.asarray(report["probe_last_logits"], dtype=np.float64)
    fp32_max_logit_diff = float(np.max(np.abs(ref_probe_logits - pt_probe_logits)))
    fp32_mean_logit_diff = float(np.mean(np.abs(ref_probe_logits - pt_probe_logits)))
    # GELU architectures compare true PyTorch tanh-GELU against trace_core's FP16-LUT GELU (~1e-2 logit delta);
    # all SiLU/ReLU architectures match within < 1e-4.
    fp32_logit_tol = 2.5e-2 if s.activation == "gelu_tanh" else 5e-4

    tok_ui = sc.get_tokenizer(m)
    agree, same_tokens, worst = 0, 0, 0.0
    diffs, rows = [], []
    for c, res in zip(cases, report["cases"], strict=True):
        same_tokens += (res["tokenized"] == c["prompt"])
        for step, (top, row, chosen) in enumerate(zip(c["top"], res["rows"], c["tokens"], strict=True), 1):
            same = (row["pick"] == chosen)
            agree += same
            if top:
                d = [abs(a - b) for (_i, a), b in zip(top, row["p"], strict=True)]
                diffs.append(sum(d) / len(d))
                worst = max(worst, max(d))
            rows.append({
                "text": c["text"],
                "step": step,
                "llama_id": chosen,
                "ours_id": row["pick"],
                "llama": tok_ui.piece(chosen),
                "ours": tok_ui.piece(row["pick"]),
                "same": same,
                "p_llama": dict(top).get(chosen),
                "p_ours": row["p_pick"],
            })

    positions = len(rows)
    agreement = 100.0 * agree / max(1, positions)
    difference = sum(diffs) / len(diffs) if diffs else 0.0
    coverage = len(diffs) / max(1, positions)
    chat_match = (llama_chat_ref is None) or (report["cases"][0].get("chat_rendered") == llama_chat_ref)

    self_checks_ok = (
        fp32_max_logit_diff <= fp32_logit_tol
        and report["kv_max_diff"] <= 1e-4
        and report["sdpa_max_diff"] <= 5e-4
        and report["batch_max_diff"] <= 1e-4
        and report["autograd_ok"]
    )
    passed = (
        self_checks_ok
        and agreement >= cg.PASS_AGREEMENT
        and coverage >= cg.MIN_PROBABILITY_COVERAGE
        and difference <= cg.PASS_DIFFERENCE
        and same_tokens == len(cases)
        and chat_match
    )

    return {
        "mode": "pytorch",
        "reference_backend": backend_name,
        "positions": positions,
        "matches": agree,
        "agreement": round(agreement, 1),
        "probability_positions": len(diffs),
        "difference": difference,
        "largest": worst if diffs else None,
        "tokenizer": f"{same_tokens}/{len(cases)}",
        "chat_template_match": chat_match,
        "fp32_max_logit_diff": fp32_max_logit_diff,
        "fp32_mean_logit_diff": fp32_mean_logit_diff,
        "kv_cache_max_diff": report["kv_max_diff"],
        "sdpa_vs_eager_max_diff": report["sdpa_max_diff"],
        "batch_padding_max_diff": report["batch_max_diff"],
        "autograd_ok": report["autograd_ok"],
        "min_agreement": cg.PASS_AGREEMENT,
        "min_probability_coverage": cg.MIN_PROBABILITY_COVERAGE,
        "passed": passed,
        "rows": rows,
        "llama_cpp": str(exe) if exe else None,
        "benchmark": pytorch_benchmark_stamp(path, code),
    }
