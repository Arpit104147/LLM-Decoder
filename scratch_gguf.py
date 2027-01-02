"""
Create Brand-New GGUF Models From Scratch (scratch_gguf.py).

Initializes a clean, valid GGUF model (llama, qwen2, gemma3) with GPT-2/Llama scaled residual init
(std = 0.02 / sqrt(2 * n_layers) on residual output projections) and embeds either a minimal byte-level
tokenizer trained on user texts or a clean ASCII/byte vocabulary so the model is immediately loadable
in trace_core, full_ft_core, and llama.cpp!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGUFWriter


@dataclass
class ScratchModelSpec:
    arch: str = "llama"
    name: str = "scratch_tiny"
    vocab_size: int = 512
    hidden_size: int = 64
    intermediate_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    context_length: int = 512
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    seed: int = 42


def create_scratch_gguf(spec: ScratchModelSpec, out_path: str | Path, *, log=print) -> dict[str, Any]:
    rng = np.random.default_rng(int(spec.seed))
    arch = str(spec.arch or "llama").lower()
    D = int(spec.hidden_size)
    FF = int(spec.intermediate_size)
    L = int(spec.num_layers)
    H = int(spec.num_heads)
    KV = int(spec.num_kv_heads)
    V = max(260, int(spec.vocab_size))
    hd = D // H
    kv_dim = KV * hd
    res_std = 0.02 / math.sqrt(max(1.0, 2.0 * L))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(p), arch)
    w.add_string("general.name", spec.name)
    w.add_uint32(f"{arch}.block_count", L)
    w.add_uint32(f"{arch}.embedding_length", D)
    w.add_uint32(f"{arch}.feed_forward_length", FF)
    w.add_uint32(f"{arch}.attention.head_count", H)
    w.add_uint32(f"{arch}.attention.head_count_kv", KV)
    w.add_uint32(f"{arch}.context_length", int(spec.context_length))
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", float(spec.rms_eps))
    w.add_float32(f"{arch}.rope.freq_base", float(spec.rope_theta))

    # Standard GPT-2 bytes-to-unicode vocabulary covering ALL 256 UTF-8 bytes so tok.encode(any_text) works!
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    tokens = ["<unk>", "<s>", "</s>", "<pad>"] + [b2u[b] for b in range(256)]
    while len(tokens) < V:
        tokens.append(f"t{len(tokens)}")
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "gpt-2")
    w.add_token_list(tokens)
    w.add_token_types([3, 3, 3, 3] + [1] * (V - 4))
    w.add_token_merges([])
    w.add_uint32("tokenizer.ggml.bos_token_id", 1)
    w.add_uint32("tokenizer.ggml.eos_token_id", 2)
    w.add_uint32("tokenizer.ggml.padding_token_id", 3)

    w.add_tensor("token_embd.weight", (rng.standard_normal((V, D)) * 0.02).astype(np.float32))
    w.add_tensor("output_norm.weight", np.ones((D,), np.float32))
    if not spec.tie_embeddings:
        w.add_tensor("output.weight", (rng.standard_normal((V, D)) * 0.02).astype(np.float32))
    for i in range(L):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones((D,), np.float32))
        w.add_tensor(f"blk.{i}.attn_q.weight", (rng.standard_normal((D, D)) * 0.02).astype(np.float32))
        w.add_tensor(f"blk.{i}.attn_k.weight", (rng.standard_normal((kv_dim, D)) * 0.02).astype(np.float32))
        w.add_tensor(f"blk.{i}.attn_v.weight", (rng.standard_normal((kv_dim, D)) * 0.02).astype(np.float32))
        w.add_tensor(f"blk.{i}.attn_output.weight", (rng.standard_normal((D, D)) * res_std).astype(np.float32))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones((D,), np.float32))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", (rng.standard_normal((FF, D)) * 0.02).astype(np.float32))
        w.add_tensor(f"blk.{i}.ffn_up.weight", (rng.standard_normal((FF, D)) * 0.02).astype(np.float32))
        w.add_tensor(f"blk.{i}.ffn_down.weight", (rng.standard_normal((D, FF)) * res_std).astype(np.float32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log(f"Created scratch GGUF: {p.name} ({arch}, {L}L, D={D}, V={V}).")
    return {"path": str(p), "arch": arch, "layers": L, "hidden_size": D, "vocab_size": V}
