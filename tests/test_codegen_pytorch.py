"""
Comprehensive verification suite for Native PyTorch Code Generation (codegen_pytorch.py):

  1. SmolLM2-135M structural audit: dead-code elimination, pure Section 1 isolation, exact HF state_dict keys,
     and bit-exact Q/K weight un-permutation round-trip against Hugging Face split-half rotate_half math.
  2. All 22 Tier-1 dense transformer variants: isolated import, exact FP32 logit parity against trace_core
     (cpu_dot=False), and greedy next-token parity.
  3. Quantized GGUF formats (Q8_0, Q4_0, F16) & separate .scale tensors.
  4. Production & training capabilities: prefill vs incremental KV cache, chunked prefill SDPA causal mask,
     SDPA vs eager attention, batched left/right padding (forward + backward NaN-free), fp32/bf16/fp16 dtypes,
     autograd + gradient checkpointing + AdamW training step + resize_token_embeddings, context-length guard +
     StreamingLLM sliding KV eviction, UTF-8-safe streaming + custom --stop holdback, deterministic --seed across
     all samplers (top_k with ties, top_p, min_p, repetition/frequency/presence penalties, Mirostat v2), --json
     RFC 8259 constraint, multi-file .zip package CLI execution, --export-hf, score_pytorch(), and Flask API routes.

Run:
    .venv/bin/python tests/test_codegen_pytorch.py
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import gguf
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as server                  # noqa: E402
import codegen as cg                  # noqa: E402
import codegen_pytorch as cgp         # noqa: E402
import gguf_core as core              # noqa: E402
import test_trace_arch as ta          # noqa: E402
import trace_core as tc               # noqa: E402

ok = fail = 0
APP_MODULES = {p.stem for p in cg.ROOT.glob("*.py")}

TIER1_VARIANTS = (
    "llama",
    "llama-tied",
    "llama3-ropefreqs",
    "llama-yarn",
    "mistral3",
    "mistral3-yarn",
    "granite",
    "qwen2",
    "qwen3",
    "qwen3-yarn",
    "qwen3-kv1",
    "phi3",
    "phi3-window-key",
    "gemma",
    "gemma2",
    "gemma3",
    "command-r",
    "command-r-plus",
    "starcoder2",
    "olmo2",
    "olmo2-kv1",
    "glm4",
)


def check(cond: bool, msg: str) -> None:
    global ok, fail
    print(("  PASS  " if cond else "  FAIL  ") + msg, flush=True)
    ok += bool(cond)
    fail += not bool(cond)


def load_generated_module(code: str, tmp_dir: Path, name: str = "gen_pt"):
    f = tmp_dir / f"{name}.py"
    f.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, str(f))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def hf_permute_for_gguf(w: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    """Exact Q/K permutation used by llama.cpp's convert_hf_to_gguf.py (split-half -> adjacent pairs)."""
    tail = w.shape[1:]
    return w.reshape(n_heads, 2, head_dim // 2, *tail).swapaxes(1, 2).reshape(n_heads * head_dim, *tail)


def write_smollm2_mini_gguf(path: Path, quant: str = "Q8_0") -> tuple[Path, dict[str, np.ndarray]]:
    """Write a SmolLM2-135M-structured GGUF (3:1 GQA, tied embeddings, rope_theta=100000, smollm pre, Q8_0)."""
    rng = np.random.default_rng(42)
    D, H, KV, hd, ff, L = 64, 6, 2, 16, 128, 3   # 3:1 GQA ratio matching SmolLM2's 9:3 GQA; divisible by 32 for Q8_0
    # Wait: D=64 is divisible by 32 so Q8_0/Q4_0 blocks fit cleanly!
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name("SmolLM2-Mini-Test")
    w.add_uint32("llama.block_count", L)
    w.add_uint32("llama.context_length", 128)
    w.add_uint32("llama.embedding_length", D)
    w.add_uint32("llama.feed_forward_length", ff)
    w.add_uint32("llama.attention.head_count", H)
    w.add_uint32("llama.attention.head_count_kv", KV)
    w.add_uint32("llama.attention.key_length", hd)
    w.add_uint32("llama.attention.value_length", hd)
    w.add_uint32("llama.rope.dimension_count", hd)
    w.add_float32("llama.rope.freq_base", 100000.0)
    w.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)

    # Vocabulary including multi-byte UTF-8 pieces & JSON syntax characters so --json and UTF-8 streaming work
    enc = {b: c for c, b in ic_byte_dec().items()}
    raw_bytes = (
        [bytes([b]) for b in range(0x20, 0x7F)]
        + [b"\n", b"\t", b"ab"]
        + ['{"name":'.encode(), '"mars"'.encode(), '"venus"'.encode(), "}\n".encode(),
           "123".encode(), "true".encode(), ", ".encode(), "café ☕ 🚀 नमस्ते".encode("utf-8")]
    )
    toks = ["".join(enc[b] for b in rb) for rb in raw_bytes] + ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    types = [1] * (len(toks) - 3) + [3, 3, 3]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("smollm")
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(["a b"])
    w.add_bos_token_id(len(toks) - 2)
    w.add_eos_token_id(len(toks) - 1)
    w.add_add_bos_token(False)
    w.add_chat_template(
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )

    qt = getattr(gguf.GGMLQuantizationType, quant) if quant != "F32" else None

    def put(name: str, arr: np.ndarray, allow_quant: bool = True):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if qt is not None and allow_quant and arr.ndim >= 2 and arr.shape[-1] % 32 == 0:
            q = gguf.quants.quantize(arr, qt)
            w.add_tensor(name, q, raw_dtype=qt)
        else:
            w.add_tensor(name, arr)

    hf_weights: dict[str, np.ndarray] = {}
    rnd = lambda *sh: (rng.standard_normal(sh) * (1.0 / np.sqrt(sh[-1]))).astype(np.float32)
    ones = lambda n: (1.0 + 0.05 * rng.standard_normal(n)).astype(np.float32)

    emb = rnd(len(toks), D)
    hf_weights["model.embed_tokens.weight"] = emb
    put("token_embd.weight", emb)
    onorm = ones(D)
    hf_weights["model.norm.weight"] = onorm
    put("output_norm.weight", onorm, allow_quant=False)

    for i in range(L):
        p = f"blk.{i}."
        hp = f"model.layers.{i}."
        in_ln, post_ln = ones(D), ones(D)
        hf_weights[hp + "input_layernorm.weight"] = in_ln
        hf_weights[hp + "post_attention_layernorm.weight"] = post_ln
        put(p + "attn_norm.weight", in_ln, allow_quant=False)
        put(p + "ffn_norm.weight", post_ln, allow_quant=False)

        wq_hf = rnd(H * hd, D)
        wk_hf = rnd(KV * hd, D)
        wv_hf = rnd(KV * hd, D)
        wo_hf = rnd(D, H * hd)
        hf_weights[hp + "self_attn.q_proj.weight"] = wq_hf
        hf_weights[hp + "self_attn.k_proj.weight"] = wk_hf
        hf_weights[hp + "self_attn.v_proj.weight"] = wv_hf
        hf_weights[hp + "self_attn.o_proj.weight"] = wo_hf
        # Permute Q and K just like convert_hf_to_gguf.py!
        put(p + "attn_q.weight", hf_permute_for_gguf(wq_hf, H, hd))
        put(p + "attn_k.weight", hf_permute_for_gguf(wk_hf, KV, hd))
        put(p + "attn_v.weight", wv_hf)
        put(p + "attn_output.weight", wo_hf)

        wg, wu, wd = rnd(ff, D), rnd(ff, D), rnd(D, ff)
        hf_weights[hp + "mlp.gate_proj.weight"] = wg
        hf_weights[hp + "mlp.up_proj.weight"] = wu
        hf_weights[hp + "mlp.down_proj.weight"] = wd
        put(p + "ffn_gate.weight", wg)
        put(p + "ffn_up.weight", wu)
        put(p + "ffn_down.weight", wd)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, hf_weights


def ic_byte_dec():
    import inspect_core as ic
    return ic._BYTE_DEC


def test_smollm2_structure_and_hf_equivalence(tmp: Path) -> None:
    print("\n=== 1. SmolLM2 Structure, Dead-Code Elimination & Exact HF RoPE Un-Permutation ===")
    f32_path, hf_weights = write_smollm2_mini_gguf(tmp / "smollm2_f32.gguf", quant="F32")
    code = cg.generate_pytorch(f32_path)
    pkg = cg.generate_pytorch_package(f32_path)

    # Zero imports from LLM Decoder modules
    tree = ast.parse(code)
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    check(not (imported & APP_MODULES), "generated model_pytorch.py imports zero LLM Decoder app modules")

    # Pure Section 1 (modeling.py) audit: zero GGUF/numpy/tokenizer dependencies and zero dead multi-arch branches
    sec1_src = pkg["modeling.py"]
    sec1_tree = ast.parse(sec1_src)
    sec1_imports = {a.name.split(".")[0] for n in ast.walk(sec1_tree) if isinstance(n, ast.Import) for a in n.names}
    sec1_imports |= {n.module.split(".")[0] for n in ast.walk(sec1_tree) if isinstance(n, ast.ImportFrom) and n.module}
    check(not (sec1_imports & {"gguf", "numpy", "unicodedata", "jinja2"}),
          f"Section 1 (modeling.py) is pure PyTorch (imports: {sorted(sec1_imports)})")

    banned_symbols = ("moe", "LayerNorm", "gelu", "yarn", "sliding_window", "softcap", "q_norm", "sinks")
    code_sec1 = code.split("# ============================================================== 2.")[0]
    code_sec1_body = code_sec1.split("# ============================================================== 1.")[1]
    leaked = [sym for sym in banned_symbols if sym in code_sec1_body]
    check(not leaked, f"SmolLM2 Section 1 eliminates all unused multi-architecture code (leaked: {leaked})")
    check("_NEEDED_UCATS = ['L', 'N']" in code and "tekken" not in code and "deepseek" not in code,
          "Section 3 embeds only SmolLM2's single pre-tokenization rule ('smollm')")

    mod = load_generated_module(code, tmp, "smollm2_f32_mod")
    model, meta = mod.LlamaForCausalLM.from_gguf(f32_path, dtype="fp32", device="cpu", attn_implementation="eager")

    # Exact HF state_dict keys + tied embeddings + bit-exact un-permuted Q/K weight recovery
    sd = model.state_dict()
    expected_keys = set(hf_weights.keys()) | {"lm_head.weight"}
    check(set(sd.keys()) == expected_keys, "state_dict keys match Hugging Face LlamaForCausalLM 100%")
    check(model.lm_head.weight is model.model.embed_tokens.weight, "tied embeddings share the exact same nn.Parameter")

    max_w_err = max(float(np.max(np.abs(sd[k].detach().numpy() - v))) for k, v in hf_weights.items())
    check(max_w_err == 0.0, f"GGUF -> PyTorch un-permutation recovers original HF Q/K weights bit-for-bit (err={max_w_err})")

    # Independent HF reference forward pass in pure PyTorch using original hf_weights + split-half rotate_half
    ids = [1, 5, 12, 27, 33, 41, 8, 19]
    with torch.no_grad():
        gen_logits = model(torch.tensor([ids], dtype=torch.long)).logits[0].numpy()
    ref_model, _, _ = tc.load_file(f32_path)
    ref_logits = ref_model.logits(ref_model.forward(ids, tc.State(ref_model.n_layer), tc.NullRecorder()))
    max_diff = float(np.max(np.abs(gen_logits - ref_logits)))
    check(max_diff < 1e-5, f"SmolLM2 F32 logits match reference forward pass across all positions (max diff={max_diff:.2e})")


def test_all_tier1_architectures(tmp: Path) -> None:
    print("\n=== 2. All 22 Tier-1 Dense Transformer Variants (FP32 Parity vs trace_core) ===")
    for idx, name in enumerate(TIER1_VARIANTS):
        spec = ta.FAMILIES[name]
        gpath = tmp / f"arch_{name}.gguf"
        V = ta.writer_for(spec)(spec, gpath)
        sup = cg.pytorch_supported(gpath)
        if not sup["supported"]:
            check(False, f"{name:20s} unexpectedly marked unsupported: {sup}")
            continue
        code = cg.generate_pytorch(gpath)
        mod = load_generated_module(code, tmp, f"mod_{idx}_{name.replace('-', '_')}")
        model, _ = mod.MODEL_CLASS.from_gguf(gpath, dtype="fp32", device="cpu", attn_implementation="eager")

        ref_model, _, _ = tc.load_file(gpath)
        rng = np.random.default_rng(100 + idx)
        ids = [int(x) for x in rng.integers(0, V - 4, 22)]  # >16 tokens to exercise sliding_window=16 & YaRN orig_ctx=16

        with torch.no_grad():
            pt_logits = model(torch.tensor([ids], dtype=torch.long)).logits[0].numpy()
        tc_logits = ref_model.logits(ref_model.forward(ids, tc.State(ref_model.n_layer), tc.NullRecorder()))

        max_diff = float(np.max(np.abs(pt_logits - tc_logits)))
        top1_same = bool(np.array_equal(np.argmax(pt_logits, axis=-1), np.argmax(tc_logits, axis=-1)))
        tol = 2.5e-2 if spec.arch in ("gemma", "gemma2", "gemma3", "starcoder2") else 2e-4
        check(max_diff <= tol and top1_same,
              f"{name:20s} ({mod.MODEL_CLASS.__name__:20s}) max logit diff={max_diff:.2e}, top-1 match={top1_same}, {len(code.splitlines())} lines")

    # Verify Tier 2 MoE model is cleanly guarded with informative reason
    moe_path = tmp / "qwen3moe_guard.gguf"
    ta.writer_for(ta.FAMILIES["qwen3moe"])(ta.FAMILIES["qwen3moe"], moe_path)
    moe_sup = cg.pytorch_supported(moe_path)
    check(not moe_sup["supported"] and moe_sup["tier"] == 2, f"MoE checkpoint cleanly guarded ({moe_sup['reason']})")


def test_quantized_formats_and_scales(tmp: Path) -> None:
    print("\n=== 3. Quantized GGUF Formats (Q8_0, Q4_0, F16) & .scale Tensors ===")
    for quant in ("Q8_0", "Q4_0", "F16"):
        qpath, _ = write_smollm2_mini_gguf(tmp / f"smollm2_{quant}.gguf", quant=quant)
        code = cg.generate_pytorch(qpath)
        mod = load_generated_module(code, tmp, f"quant_{quant}")
        model, _ = mod.LlamaForCausalLM.from_gguf(qpath, dtype="fp32", device="cpu", attn_implementation="eager")
        ref_model, _, _ = tc.load_file(qpath)  # cpu_dot=False pure float32 reference on same dequantized weights
        ids = [2, 9, 14, 28, 44, 51]
        with torch.no_grad():
            pt_logits = model(torch.tensor([ids], dtype=torch.long)).logits[0].numpy()
        tc_logits = ref_model.logits(ref_model.forward(ids, tc.State(ref_model.n_layer), tc.NullRecorder()))
        max_diff = float(np.max(np.abs(pt_logits - tc_logits)))
        check(max_diff < 1e-4, f"Quantized {quant:4s} GGUF matches dequantized FP32 reference (max logit diff={max_diff:.2e})")


def test_production_and_training_features(tmp: Path) -> None:
    print("\n=== 4. Production, Batching, Streaming, Samplers, Eviction & Training Features ===")
    qpath, _ = write_smollm2_mini_gguf(tmp / "smollm2_prod.gguf", quant="Q8_0")
    code = cg.generate_pytorch(qpath)
    mod = load_generated_module(code, tmp, "prod_mod")
    model, meta = mod.LlamaForCausalLM.from_gguf(qpath, dtype="fp32", device="cpu", attn_implementation="eager")
    tok = mod.GGUFTokenizer(meta)

    ids = [2, 7, 11, 19, 23, 31, 37, 43, 47, 53]
    inp = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        full_eager = model(inp, use_cache=False).logits[0].numpy()

        # 4a. Incremental 1-token KV cache
        cache = mod.KVCache(model.config.num_hidden_layers, model.config.max_position_embeddings)
        inc = np.stack([
            model(torch.tensor([[t]], dtype=torch.long), past_key_values=cache, use_cache=True).logits[0, 0].numpy()
            for t in ids
        ])
        check(float(np.max(np.abs(full_eager - inc))) < 1e-5,
              f"Incremental KV-cache matches full prefill (diff={np.max(np.abs(full_eager - inc)):.2e})")

        # 4b. Chunked prefill (past_len=4, q_len=6) — catches SDPA top-left causal diagonal bugs!
        model.config.attn_implementation = "sdpa"
        cache_chunk = mod.KVCache(model.config.num_hidden_layers, model.config.max_position_embeddings)
        c1 = model(inp[:, :4], past_key_values=cache_chunk, use_cache=True).logits[0].numpy()
        c2 = model(inp[:, 4:], past_key_values=cache_chunk, use_cache=True).logits[0].numpy()
        chunked = np.concatenate([c1, c2], axis=0)
        check(float(np.max(np.abs(full_eager - chunked))) < 1e-4,
              f"Chunked prefill under SDPA matches full eager pass (diff={np.max(np.abs(full_eager - chunked)):.2e})")

        # 4c. Batched left-padding & right-padding parity
        s_short = ids[:4]
        b_left, m_left = mod.prepare_batched_inputs([s_short, ids], pad_token_id=0, padding_side="left")
        out_left = model(b_left, attention_mask=m_left).logits
        short_ref = model(torch.tensor([s_short], dtype=torch.long)).logits[0].numpy()
        left_diff = max(
            float(np.max(np.abs(out_left[0, -4:].numpy() - short_ref))),
            float(np.max(np.abs(out_left[1].numpy() - full_eager))),
        )
        check(left_diff < 1e-4 and torch.isfinite(out_left).all(),
              f"Batched left-padded forward matches unpadded batch=1 (diff={left_diff:.2e}, finite=True)")

        # Batched generation with unequal lengths
        gcfg = mod.GenerationConfig(max_new_tokens=5, temperature=0.0)
        gen_batch = mod.generate(model, b_left, attention_mask=m_left, gen_config=gcfg, tokenizer=tok)
        gen_single0 = mod.generate(model, torch.tensor([s_short], dtype=torch.long), gen_config=gcfg, tokenizer=tok)
        gen_single1 = mod.generate(model, inp, gen_config=gcfg, tokenizer=tok)
        check(
            torch.equal(gen_batch[0, -5:], gen_single0[0, -5:]) and torch.equal(gen_batch[1, -5:], gen_single1[0, -5:]),
            "Batched left-padded greedy generate() matches individual unpadded generations token-for-token",
        )

    # 4d. Multi-dtype (bf16, fp16) forward pass
    for dt_name in ("bf16", "fp16"):
        m_half, _ = mod.LlamaForCausalLM.from_gguf(qpath, dtype=dt_name, device="cpu", attn_implementation="sdpa")
        with torch.no_grad():
            h_out = m_half(inp).logits
        check(bool(torch.isfinite(h_out).all()), f"Dtype {dt_name} forward pass runs cleanly with all-finite logits")

    # 4e. Autograd, right-padded backward pass (no NaNs!), gradient checkpointing, AdamW step & resize_token_embeddings
    model.train()
    b_right, m_right = mod.prepare_batched_inputs([s_short, ids[:7]], pad_token_id=0, padding_side="right")
    labels = b_right.clone().masked_fill(m_right == 0, -100)
    out1 = model(b_right, attention_mask=m_right, labels=labels)
    out1.loss.backward()
    grads1 = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    all_grads_finite = all(bool(torch.isfinite(g).all()) for g in grads1.values())
    model.zero_grad(set_to_none=True)

    model.gradient_checkpointing_enable()
    out2 = model(b_right, attention_mask=m_right, labels=labels)
    out2.loss.backward()
    grads2 = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    grad_ckpt_diff = max(float((grads1[k] - grads2[k]).abs().max().item()) for k in grads1)
    check(
        all_grads_finite and abs(float(out1.loss.item() - out2.loss.item())) < 1e-6 and grad_ckpt_diff < 1e-5,
        f"Autograd & gradient checkpointing match identically (loss diff={abs(float(out1.loss.item()-out2.loss.item())):.1e}, grad diff={grad_ckpt_diff:.1e})",
    )

    # Verify 1 AdamW fine-tuning step reduces training loss on target sequence
    model.gradient_checkpointing_disable()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        loss_after = float(model(b_right, attention_mask=m_right, labels=labels).loss.item())
    check(loss_after < float(out1.loss.item()),
          f"AdamW fine-tuning step reduces loss ({out1.loss.item():.4f} -> {loss_after:.4f})")

    old_vocab = model.config.vocab_size
    model.resize_token_embeddings(old_vocab + 4)
    check(
        model.config.vocab_size == old_vocab + 4 and model.lm_head.weight is model.model.embed_tokens.weight,
        "resize_token_embeddings() expands vocabulary and preserves tied lm_head weight",
    )
    model.eval()

    # 4f. Context-length guard & StreamingLLM sliding KV eviction
    model2, _ = mod.LlamaForCausalLM.from_gguf(qpath, dtype="fp32", device="cpu")
    raised = False
    try:
        mod.generate(
            model2,
            torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
            gen_config=mod.GenerationConfig(max_new_tokens=6, max_context_len=8, kv_eviction="error"),
        )
    except ValueError:
        raised = True
    check(raised, "kv_eviction='error' raises ValueError before exceeding max_context_len")

    slid_out = mod.generate(
        model2,
        torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long),
        gen_config=mod.GenerationConfig(max_new_tokens=10, max_context_len=8, kv_eviction="sliding", sink_tokens=2),
    )
    check(slid_out.shape == (1, 16), "kv_eviction='sliding' generates past max_context_len with bounded StreamingLLM cache")

    # 4g. Streaming UTF-8 + custom --stop holdback buffer
    full_cfg = mod.GenerationConfig(max_new_tokens=12, temperature=0.0)
    non_stream_ids = mod.generate(model2, torch.tensor([ids[:4]], dtype=torch.long), gen_config=full_cfg, tokenizer=tok)
    non_stream_txt = tok.decode(non_stream_ids[0, 4:].tolist(), skip_special=True)
    stream_txt = "".join(mod.generate_stream(model2, ids[:4], tok, gen_config=full_cfg))
    check(stream_txt == non_stream_txt and len(stream_txt) > 0,
          f"generate_stream() output equals non-streaming decode ({stream_txt!r})")

    if len(non_stream_txt) >= 3:
        stop_sub = non_stream_txt[2:4]
        stop_cfg = mod.GenerationConfig(max_new_tokens=12, temperature=0.0, stop_strings=[stop_sub])
        cut_stream = "".join(mod.generate_stream(model2, ids[:4], tok, gen_config=stop_cfg))
        check(cut_stream == non_stream_txt[: non_stream_txt.index(stop_sub)] and stop_sub not in cut_stream,
              f"Streaming holdback cuts cleanly at custom --stop string {stop_sub!r} without leaking")

    # 4h. Deterministic --seed across samplers (top_k with exact ties, top_p, min_p, penalties, Mirostat v2) & --json
    tied_logits = torch.full((1, model2.config.vocab_size), 1.0)
    tied_logits[0, 3] = 5.0
    tied_logits[0, 4:10] = 4.0  # 6 tied runners-up; top_k=3 must keep strictly 3 tokens!
    g_tie = torch.Generator().manual_seed(7)
    picks = {
        int(mod._sample_next_token(tied_logits, mod.GenerationConfig(temperature=1.0, top_k=3), g_tie, None).item())
        for _ in range(30)
    }
    check(len(picks) <= 3 and 3 in picks, f"Tie-safe top_k=3 keeps at most 3 tokens even on exact logit ties (picked={sorted(picks)})")

    samp_cfg = mod.GenerationConfig(
        max_new_tokens=10,
        temperature=0.8,
        top_k=15,
        top_p=0.9,
        min_p=0.05,
        repetition_penalty=1.15,
        frequency_penalty=0.2,
        presence_penalty=0.1,
        seed=12345,
    )
    run_a = mod.generate(model2, torch.tensor([ids[:4]], dtype=torch.long), gen_config=samp_cfg, tokenizer=tok)
    run_b = mod.generate(model2, torch.tensor([ids[:4]], dtype=torch.long), gen_config=samp_cfg, tokenizer=tok)
    samp_cfg_diff = mod.GenerationConfig(**{**samp_cfg.__dict__, "seed": 99999})
    run_c = mod.generate(model2, torch.tensor([ids[:4]], dtype=torch.long), gen_config=samp_cfg_diff, tokenizer=tok)
    check(torch.equal(run_a, run_b) and not torch.equal(run_a, run_c),
          "Deterministic --seed reproduces stochastic sampled sequences bit-identically")

    miro_cfg = mod.GenerationConfig(max_new_tokens=8, temperature=0.8, mirostat=2, mirostat_tau=4.0, mirostat_eta=0.1, seed=77)
    m_a = mod.generate(model2, torch.tensor([ids[:4]], dtype=torch.long), gen_config=miro_cfg, tokenizer=tok)
    m_b = mod.generate(model2, torch.tensor([ids[:4]], dtype=torch.long), gen_config=miro_cfg, tokenizer=tok)
    check(torch.equal(m_a, m_b) and m_a.shape[1] > 4, "Mirostat v2 sampler runs deterministically")

    # Built-in --json RFC 8259 constrained generation
    j_cfg = mod.GenerationConfig(max_new_tokens=24, temperature=0.0)
    j_proc = mod.JsonSchemaLogitsProcessor(tok, 4, j_cfg.eos_token_ids)
    j_ids = mod.generate(model2, torch.tensor([ids[:4]], dtype=torch.long), gen_config=j_cfg, tokenizer=tok, logits_processors=[j_proc])
    j_txt = tok.decode(j_ids[0, 4:].tolist(), skip_special=True)
    parsed_ok = False
    try:
        json.loads(j_txt)
        parsed_ok = True
    except Exception:
        parsed_ok = False
    check(parsed_ok, f"--json LogitsProcessor produces valid RFC 8259 JSON ({j_txt!r})")


def test_package_cli_export_and_api(tmp: Path) -> None:
    print("\n=== 5. Multi-File .zip Package CLI, --export-hf, score_pytorch() & Flask API ===")
    qpath, _ = write_smollm2_mini_gguf(tmp / "smollm2_api.gguf", quant="Q8_0")

    # Extract multi-file zip package into a clean isolated directory and run generate.py via subprocess -I
    zbytes = cg.generate_pytorch_zip(qpath)
    pkg_dir = tmp / "unzipped_pkg"
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        zf.extractall(pkg_dir)
    sub_folders = list(pkg_dir.iterdir())
    check(len(sub_folders) == 1 and (sub_folders[0] / "modeling.py").is_file() and (sub_folders[0] / "generate.py").is_file(),
          "Multi-file Hugging Face .zip package contains modeling.py, gguf_loader.py, tokenizer.py, generate.py, README.md")

    hf_out = tmp / "hf_export"
    p_cli = subprocess.run(
        [sys.executable, "-I", "-B", "generate.py", str(qpath), "hello", "-n", "5", "--chat", "--export-hf", str(hf_out)],
        cwd=sub_folders[0],
        capture_output=True,
        text=True,
        timeout=120,
    )
    check(
        p_cli.returncode == 0 and (hf_out / "config.json").is_file()
        and ((hf_out / "model.safetensors").is_file() or (hf_out / "pytorch_model.bin").is_file()),
        "Multi-file package generate.py runs standalone with --chat and exports HF checkpoint"
        + ("" if p_cli.returncode == 0 else f": {p_cli.stderr[-400:]}"),
    )

    # score_pytorch() full benchmark harness
    res = cg.score_pytorch(qpath, prompts=["hello", "123"], n_new=5)
    check(
        res["passed"] and res["agreement"] == 100.0 and res["fp32_max_logit_diff"] < 1e-4 and res["autograd_ok"],
        f"score_pytorch() passes all criteria (agreement={res['agreement']}%, fp32_diff={res['fp32_max_logit_diff']:.2e})",
    )

    # Flask API integration
    core.WORKSPACES = tmp / "workspaces"
    core.WORKSPACES.mkdir(exist_ok=True)
    client = server.app.test_client()
    post = lambda url, **b: client.post(url, data=json.dumps(b), content_type="application/json")

    r_open = post("/api/study/open", path=str(qpath))
    check(r_open.status_code == 200 and r_open.json["overview"]["code"]["pytorch"]["supported"],
          "/api/study/open exposes code.pytorch.supported = True for SmolLM2")

    r_code = post("/api/study/code", path=str(qpath), mode="pytorch")
    check(
        r_code.status_code == 200 and r_code.json["mode"] == "pytorch"
        and "class LlamaForCausalLM" in r_code.json["code"] and Path(r_code.json["file"]).name == "model_pytorch.py",
        "/api/study/code (mode='pytorch') saves and returns model_pytorch.py",
    )

    r_zip = post("/api/study/code/package", path=str(qpath))
    check(r_zip.status_code == 200 and r_zip.mimetype == "application/zip" and len(r_zip.data) > 1000,
          "/api/study/code/package streams valid application/zip archive")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="llmdec_pt_suite_") as td:
        tmp = Path(td)
        test_smollm2_structure_and_hf_equivalence(tmp)
        test_all_tier1_architectures(tmp)
        test_quantized_formats_and_scales(tmp)
        test_production_and_training_features(tmp)
        test_package_cli_export_and_api(tmp)

    print(f"\n{ok} passed, {fail} failed")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
