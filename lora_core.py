"""
Ultra-low-resource Quantized-Base LoRA Adapter Engine (lora_core.py).

Design goals:
  - Keep base weights compressed in GGUF raw bytes on disk via memory-mapping.
  - Custom QuantizedBaseLinear + torch.autograd.Function backed by a bounded LRU float32 cache:
    computes gradients ONLY for low-rank A and B (zero base grads, zero base optimizer states).
  - Reuses codegen_pytorch.py directly so all 14 Tier-1 dense transformer families work cleanly.
  - Applies exact inverse RoPE permutation (P^-1) to attn_q / attn_k (and Q/K slices of attn_qkv)
    LoRA B matrices whenever spec.rope_gguf_interleaved is True (Llama, Mistral3, Granite, Command-R, GLM4).
  - Dual export paths:
      1. Standalone llama.cpp LoRA .gguf (F16 default, optional BF16/F32/block-aligned Q8_0).
      2. Compact factored lora_v1 patch in computed/<name>.npz so gguf_core.export_gguf(exact=False)
         merges and re-quantizes ONLY modified blocks into the exact original base bit-width.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import gc
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
from gguf import GGUFWriter

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_OK = True
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None
    TORCH_OK = False

import codegen_pytorch as cpt
import gguf_core as core
import trace_core as tc

_MODULE_CACHE: dict[tuple[str, int], tuple[Any, cpt.PyTorchModelSpec, Path]] = {}
_CACHE_LOCK = threading.Lock()

# Maps HF submodule path inside model.model.layers[L] -> GGUF suffix (without blk.{L}.)
_HF_TO_GGUF_PROJ = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "self_attn.qkv_proj": "attn_qkv.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.gate_up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return None


def _require_torch() -> None:
    if not TORCH_OK:
        raise RuntimeError("PyTorch is required for LoRA adapter training and probing.")


def _validate_name(name: str) -> str:
    n = str(name or "").strip()
    if not re.fullmatch(r"[\w-]{1,60}", n):
        raise ValueError("Adapter name may only contain letters, digits, hyphens, and underscores (1–60 chars).")
    return n


def adapters_dir(ws: str) -> Path:
    return core.workspace_dir(ws) / "adapters"


# ------------------------------------------------------------------ exact RoPE permutations

def unpermute_gguf_rope(w: "torch.Tensor", n_heads: int, head_dim: int, n_rot: int) -> "torch.Tensor":
    """GGML adjacent-pair ('norm') [n_heads, n_rot//2, 2, ...] -> HF split-half [n_heads, 2, n_rot//2, ...]."""
    tail = w.shape[1:]
    x = w.view(n_heads, head_dim, *tail)
    if n_rot == head_dim:
        return x.view(n_heads, head_dim // 2, 2, *tail).transpose(1, 2).contiguous().view(n_heads * head_dim, *tail)
    rot = x[:, :n_rot].view(n_heads, n_rot // 2, 2, *tail).transpose(1, 2).reshape(n_heads, n_rot, *tail)
    return torch.cat([rot, x[:, n_rot:]], dim=1).contiguous().view(n_heads * head_dim, *tail)


def permute_hf_to_gguf_rope(w: "torch.Tensor", n_heads: int, head_dim: int, n_rot: int) -> "torch.Tensor":
    """Exact inverse of codegen_pytorch._unpermute_gguf_rope.
    HF split-half ('rotate_half') [n_heads, 2, n_rot//2, ...] -> GGML adjacent-pair [n_heads, n_rot//2, 2, ...]."""
    tail = w.shape[1:]
    x = w.view(n_heads, head_dim, *tail)
    if n_rot == head_dim:
        return x.view(n_heads, 2, head_dim // 2, *tail).transpose(1, 2).contiguous().view(n_heads * head_dim, *tail)
    rot = x[:, :n_rot].view(n_heads, 2, n_rot // 2, *tail).transpose(1, 2).reshape(n_heads, n_rot, *tail)
    return torch.cat([rot, x[:, n_rot:]], dim=1).contiguous().view(n_heads * head_dim, *tail)


def rope_permute_lora_b(gguf_name: str, b_hf: "torch.Tensor", spec: cpt.PyTorchModelSpec) -> "torch.Tensor":
    """Convert LoRA B from HF split-half order back into GGUF/GGML row order when required."""
    if not spec.rope_gguf_interleaved:
        return b_hf
    if gguf_name.endswith(".attn_q.weight"):
        return permute_hf_to_gguf_rope(b_hf, spec.num_attention_heads, spec.head_dim, spec.rotary_dim)
    if gguf_name.endswith(".attn_k.weight"):
        return permute_hf_to_gguf_rope(b_hf, spec.num_key_value_heads, spec.head_dim, spec.rotary_dim)
    if gguf_name.endswith(".attn_qkv.weight"):
        q_end = spec.num_attention_heads * spec.head_dim
        k_end = q_end + spec.num_key_value_heads * spec.head_dim
        return torch.cat([
            permute_hf_to_gguf_rope(b_hf[:q_end], spec.num_attention_heads, spec.head_dim, spec.rotary_dim),
            permute_hf_to_gguf_rope(b_hf[q_end:k_end], spec.num_key_value_heads, spec.head_dim, spec.rotary_dim),
            b_hf[k_end:],
        ], dim=0)
    return b_hf


# ------------------------------------------------------------------ bounded LRU cache + custom autograd

class _WeightLRUCache:
    """Thread-safe bounded LRU cache decoding compressed GGUF tensors on demand into float32 torch.Tensors."""

    def __init__(self, reader_tensors: dict[str, Any], budget_bytes: int, spec: cpt.PyTorchModelSpec,
                 extra_edits: dict[str, np.ndarray] | None = None):
        self.ot = reader_tensors
        self.budget = max(32 * 1024 * 1024, int(budget_bytes))
        self.spec = spec
        self.extra_edits = extra_edits or {}
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._used = 0

    def get(self, gguf_name: str, device: "torch.device", dtype: "torch.dtype",
            unpermute_args: tuple[int, int, int] | None = None,
            fused_qkv_dims: tuple[int, int, int, int, int] | None = None) -> "torch.Tensor":
        t = self._cache.pop(gguf_name, None)
        if t is not None:
            self._cache[gguf_name] = t
            return t if (t.device == device and t.dtype == dtype) else t.to(device=device, dtype=dtype)

        if gguf_name in self.extra_edits:
            arr = np.array(self.extra_edits[gguf_name], dtype=np.float32, copy=True)
        else:
            rt = self.ot[gguf_name]
            arr = np.array(core.full_tensor(rt), dtype=np.float32, copy=True)
            if self.spec.has_scale_tensors and gguf_name.endswith(".weight") and gguf_name != "token_embd.weight":
                base = gguf_name[:-7]
                for sname in (base + ".scale", base + ".input_scale"):
                    if sname in self.ot:
                        sv = core.full_tensor(self.ot[sname]).reshape(-1).astype(np.float32)
                        arr = arr * (sv[0] if sv.size == 1 else sv[:, None])
        w = torch.from_numpy(arr)
        if unpermute_args is not None:
            nh, hd, nr = unpermute_args
            w = unpermute_gguf_rope(w, nh, hd, nr)
        elif fused_qkv_dims is not None:
            nh, nkv, hd, nr, q_end = fused_qkv_dims
            k_end = q_end + nkv * hd
            w = torch.cat([
                unpermute_gguf_rope(w[:q_end], nh, hd, nr),
                unpermute_gguf_rope(w[q_end:k_end], nkv, hd, nr),
                w[k_end:],
            ], dim=0)

        nbytes = w.numel() * w.element_size()
        if nbytes <= self.budget:
            while self._cache and self._used + nbytes > self.budget:
                _, old = self._cache.popitem(last=False)
                self._used -= old.numel() * old.element_size()
            self._cache[gguf_name] = w
            self._used += nbytes
        return w.to(device=device, dtype=dtype)


if TORCH_OK:
    class _QuantizedLinearFn(torch.autograd.Function):
        """Forward uses on-demand dequantized frozen W; backward computes ONLY grad_x, grad_A, grad_B."""

        @staticmethod
        def forward(ctx, x, lora_x, lora_a, lora_b, bias, scale, cache, gguf_name, unpermute_args, fused_qkv_dims):
            W = cache.get(gguf_name, x.device, x.dtype, unpermute_args, fused_qkv_dims)
            out = F.linear(x, W, bias)
            has_lora = (lora_a is not None) and (lora_b is not None)
            if has_lora:
                lx = lora_x if lora_x is not None else x
                h = F.linear(lx, lora_a.to(lx.dtype))
                out = out + (scale * F.linear(h, lora_b.to(h.dtype)))
                ctx.save_for_backward(lx, h, lora_a, lora_b)
            else:
                ctx.save_for_backward()
            ctx.has_lora = has_lora
            ctx.has_dropout = lora_x is not None
            ctx.scale = scale
            ctx.cache = cache
            ctx.gguf_name = gguf_name
            ctx.unpermute_args = unpermute_args
            ctx.fused_qkv_dims = fused_qkv_dims
            ctx.x_shape = x.shape
            ctx.x_dtype = x.dtype
            return out

        @staticmethod
        def backward(ctx, grad_out):
            W = ctx.cache.get(ctx.gguf_name, grad_out.device, grad_out.dtype, ctx.unpermute_args, ctx.fused_qkv_dims)
            grad_x = torch.matmul(grad_out, W).to(ctx.x_dtype)
            grad_lx = None
            grad_a = None
            grad_b = None
            if ctx.has_lora:
                lx, h, lora_a, lora_b = ctx.saved_tensors
                go2 = grad_out.reshape(-1, grad_out.shape[-1])
                h2 = h.reshape(-1, h.shape[-1]).to(go2.dtype)
                lx2 = lx.reshape(-1, lx.shape[-1]).to(go2.dtype)
                grad_b = (ctx.scale * torch.matmul(go2.t(), h2)).to(lora_b.dtype)
                grad_h = ctx.scale * torch.matmul(go2, lora_b.to(go2.dtype))
                grad_a = torch.matmul(grad_h.t(), lx2).to(lora_a.dtype)
                grad_lora_in = torch.matmul(grad_h, lora_a.to(go2.dtype)).reshape(ctx.x_shape).to(ctx.x_dtype)
                if ctx.has_dropout:
                    grad_lx = grad_lora_in
                else:
                    grad_x = grad_x + grad_lora_in
            return grad_x, grad_lx, grad_a, grad_b, None, None, None, None, None, None


    class QuantizedBaseLinear(nn.Module):
        """Drop-in nn.Linear replacement keeping base weights compressed in GGUF raw bytes with optional LoRA."""

        def __init__(self, in_features: int, out_features: int, gguf_name: str, cache: _WeightLRUCache,
                     bias: torch.Tensor | None = None,
                     unpermute_args: tuple[int, int, int] | None = None,
                     fused_qkv_dims: tuple[int, int, int, int, int] | None = None):
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.gguf_name = gguf_name
            self.cache = cache
            self.unpermute_args = unpermute_args
            self.fused_qkv_dims = fused_qkv_dims
            if bias is not None:
                self.register_buffer("bias", bias.detach().clone(), persistent=False)
            else:
                self.bias = None
            self.lora_a: nn.Parameter | None = None
            self.lora_b: nn.Parameter | None = None
            self.lora_scale: float = 0.0
            self.lora_dropout: nn.Module = nn.Identity()

        def attach_lora(self, rank: int, alpha: float, dropout: float = 0.0,
                        device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> None:
            r = int(rank)
            if r <= 0:
                raise ValueError("LoRA rank must be positive.")
            a = torch.empty((r, self.in_features), device=device, dtype=dtype)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            b = torch.zeros((self.out_features, r), device=device, dtype=dtype)
            self.lora_a = nn.Parameter(a)
            self.lora_b = nn.Parameter(b)
            self.lora_scale = float(alpha) / float(r)
            self.lora_dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.lora_a is not None and isinstance(self.lora_dropout, nn.Dropout) and self.training:
                lx = self.lora_dropout(x)
            else:
                lx = None
            bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            return _QuantizedLinearFn.apply(
                x, lx, self.lora_a, self.lora_b, bias, self.lora_scale,
                self.cache, self.gguf_name, self.unpermute_args, self.fused_qkv_dims,
            )


_LARGE_EMB_FP32_BYTES = 128 * 1024 * 1024  # keep tiny test models F32; halve 150K-262K vocabs (1.21 GB -> 605 MB)

if TORCH_OK:
    class _CompactEmbedding(nn.Module):
        """Frozen bfloat16 embedding table returning float32 activations (halves RAM on huge vocabs)."""

        def __init__(self, weight_bf16: torch.Tensor):
            super().__init__()
            self.register_buffer("weight", weight_bf16, persistent=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return F.embedding(input_ids, self.weight).to(torch.float32)


    class _CompactLMHeadFn(torch.autograd.Function):
        """CPU-fast BF16-storage lm_head: avoids PyTorch's 260x slower CPU BF16 backward loop."""

        @staticmethod
        def forward(ctx, x, w_bf16):
            ctx.save_for_backward(w_bf16)
            ctx.x_shape = x.shape
            ctx.x_dtype = x.dtype
            x2 = x.reshape(-1, x.size(-1)).float()
            chunk = 16384
            outs = [F.linear(x2, w_bf16[i0: i0 + chunk].float()) for i0 in range(0, w_bf16.size(0), chunk)]
            return torch.cat(outs, dim=-1).reshape(*x.shape[:-1], w_bf16.size(0))

        @staticmethod
        def backward(ctx, grad_out):
            (w_bf16,) = ctx.saved_tensors
            go2 = grad_out.reshape(-1, grad_out.size(-1)).float()
            chunk = 16384
            gx = go2.new_zeros((go2.size(0), w_bf16.size(1)), dtype=torch.float32)
            for i0 in range(0, w_bf16.size(0), chunk):
                gx.add_(torch.matmul(go2[:, i0: i0 + chunk], w_bf16[i0: i0 + chunk].float()))
            return gx.reshape(ctx.x_shape).to(ctx.x_dtype), None


    class _CompactLMHead(nn.Module):
        """Frozen bfloat16 lm_head sharing _CompactEmbedding.weight (fast on both CUDA Tensor Cores & CPU AVX2)."""

        def __init__(self, weight_bf16: torch.Tensor, bias: torch.Tensor | None = None):
            super().__init__()
            self.register_buffer("weight", weight_bf16, persistent=False)
            if bias is not None:
                self.register_buffer("bias", bias, persistent=False)
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.is_cuda:
                out = F.linear(x.to(self.weight.dtype), self.weight).to(torch.float32)
            else:
                out = _CompactLMHeadFn.apply(x, self.weight)
            if self.bias is not None:
                out = out + self.bias.to(device=out.device, dtype=torch.float32)
            return out


def auto_cache_budget_mb() -> int:
    """Choose a safe LRU cache budget (~20% of available RAM, clamped [256, 2048] MB)."""
    avail_bytes = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_bytes = int(line.split()[1]) * 1024
                    break
    except Exception:
        pass
    if avail_bytes <= 0:
        avail_bytes = int((core.total_ram() or 8e9) * 0.5)
    mb = int(round((avail_bytes * 0.20) / (1024 * 1024)))
    return max(256, min(2048, mb))


_LOADED_BASE: dict[str, Any] = {"key": None, "bundle": None}
_BASE_LOCK = threading.Lock()


def detach_all_lora(model: "nn.Module") -> None:
    """Remove any attached LoRA parameters so the frozen quantized base model can be reused cleanly."""
    for m in model.modules():
        if TORCH_OK and isinstance(m, QuantizedBaseLinear):
            m.lora_a = None
            m.lora_b = None
            m.lora_scale = 0.0
            m.lora_dropout = nn.Identity()


def release_base_model() -> dict[str, Any]:
    """Free the cached quantized base model & LRU weight cache immediately."""
    with _BASE_LOCK:
        _LOADED_BASE["key"] = None
        _LOADED_BASE["bundle"] = None
    gc.collect()
    return {"freed": True, "rss_mb": _safe_float(_rss_mb())}


def acquire_base_model(
    ws: str,
    which: str = "edited",
    cache_budget_mb: int = 0,
    device: str = "auto",
    log=print,
):
    """Return warm cached quantized base model for (ws, which, stamp), or load & cache it."""
    eff_mb = auto_cache_budget_mb() if int(cache_budget_mb or 0) <= 0 else int(cache_budget_mb)
    d = core.workspace_dir(ws)
    stamp = tuple(str(x) for x in tc._ws_stamp(d)) if which == "edited" else str(core.load_info(d).get("file_mtime_ns"))
    key = (ws, which, stamp, device)
    with _BASE_LOCK:
        if _LOADED_BASE["key"] == key and _LOADED_BASE["bundle"] is not None:
            bundle = _LOADED_BASE["bundle"]
            model, _spec, _tok, _meta, _map, cache = bundle
            detach_all_lora(model)
            cache.budget = max(32 * 1024 * 1024, eff_mb * 1024 * 1024)
            log(f"Reusing warm quantized base model in memory (cache limit {eff_mb} MB).")
            return bundle
        _LOADED_BASE["key"] = None
        _LOADED_BASE["bundle"] = None
    gc.collect()
    bundle = load_quantized_base_model(ws, which=which, cache_budget_mb=eff_mb, device=device, log=log)
    with _BASE_LOCK:
        _LOADED_BASE["key"] = key
        _LOADED_BASE["bundle"] = bundle
    return bundle


# ------------------------------------------------------------------ dynamic model loader

def _load_modeling_module(gguf_path: Path) -> tuple[Any, cpt.PyTorchModelSpec]:
    """Load generated Tier-1 modeling.py module cleanly (Python 3.14 dataclass-safe)."""
    st = gguf_path.stat()
    key = (str(gguf_path.resolve()), int(st.st_mtime_ns))
    with _CACHE_LOCK:
        hit = _MODULE_CACHE.get(key)
        if hit is not None:
            return hit[0], hit[1]
        spec = cpt.extract_spec(gguf_path)
        pkg = cpt.generate_pytorch_package(gguf_path)
        tmp_dir = Path(tempfile.mkdtemp(prefix="llmd_lora_mod_"))
        mod_file = tmp_dir / "modeling.py"
        mod_file.write_text(pkg["modeling.py"], encoding="utf-8")
        mod_name = f"_llmd_pt_{spec.arch}_{abs(hash(key)) & 0xFFFFFFFF:08x}"
        mspec = importlib.util.spec_from_file_location(mod_name, mod_file)
        assert mspec is not None and mspec.loader is not None
        mod = importlib.util.module_from_spec(mspec)
        sys.modules[mod_name] = mod  # MUST precede exec_module on Python 3.14
        mspec.loader.exec_module(mod)
        _MODULE_CACHE[key] = (mod, spec, tmp_dir)
        return mod, spec


def _resolve_workspace_gguf_and_edits(ws: str, which: str, log=print):
    d = core.workspace_dir(ws)
    info, reader, ot = core.open_source(d, check=False)
    gguf_path = Path(info["gguf_path"])
    extra_edits: dict[str, np.ndarray] = {}
    if which == "original":
        meta = core.original_metadata(reader)
        return gguf_path, reader, ot, meta, extra_edits
    meta = core.load_user_metadata(d)
    man = core.load_manifest(d)
    if any(e["source"] != "original" for e in man):
        raise ValueError("LoRA on workspace edits requires original tensor layout. Select 'original' weights or export the grown model first.")
    grid_edits, _c, _n = core._grid_edits(d, ot, man, log=lambda m: None)
    has_script = core.script_has_code(d)
    patches = core.computed_patches(d)
    if grid_edits or has_script or patches:
        w, _ed, modified, _cnt, _np = core._apply_all_edits(d, ot, man, log=log)
        for name in modified:
            if name in w._cache:
                extra_edits[name] = np.ascontiguousarray(w._cache[name], dtype=np.float32)
            elif name in grid_edits:
                e = next(x for x in man if x["name"] == name)
                base = core.entry_full(d, ot, e)
                extra_edits[name] = core._apply_flat(base.copy(), grid_edits[name]).astype(np.float32, copy=False)
    return gguf_path, reader, ot, meta, extra_edits


def _set_submodule(root: "nn.Module", dotted_path: str, new_mod: "nn.Module") -> None:
    parts = dotted_path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_submodule(root: "nn.Module", dotted_path: str) -> "nn.Module | None":
    cur: Any = root
    for p in dotted_path.split("."):
        if not hasattr(cur, p):
            return None
        cur = getattr(cur, p)
    return cur


def _unpermute_cfg_for(gguf_name: str, spec: cpt.PyTorchModelSpec):
    if not spec.rope_gguf_interleaved:
        return None, None
    if gguf_name.endswith(".attn_q.weight"):
        return (spec.num_attention_heads, spec.head_dim, spec.rotary_dim), None
    if gguf_name.endswith(".attn_k.weight"):
        return (spec.num_key_value_heads, spec.head_dim, spec.rotary_dim), None
    if gguf_name.endswith(".attn_qkv.weight"):
        q_end = spec.num_attention_heads * spec.head_dim
        return None, (spec.num_attention_heads, spec.num_key_value_heads, spec.head_dim, spec.rotary_dim, q_end)
    return None, None


def _decode_small_tensor(rt: Any, gname: str, spec: cpt.PyTorchModelSpec, extra_edits: dict[str, np.ndarray],
                         is_norm_weight: bool, device: "torch.device") -> "torch.Tensor":
    shape = cpt._unpadded_shape(rt.shape) if hasattr(cpt, "_unpadded_shape") else tc._natural_shape(rt)
    if gname in extra_edits:
        arr = np.array(extra_edits[gname], dtype=np.float32, copy=True).reshape(shape)
    else:
        arr = np.array(core.full_tensor(rt), dtype=np.float32, copy=True).reshape(shape)
    t = torch.from_numpy(arr)
    if is_norm_weight and spec.norm_kind == "gemma_rms":
        t = t - 1.0
    if spec.rope_gguf_interleaved:
        if gname.endswith(".attn_q.bias"):
            t = unpermute_gguf_rope(t, spec.num_attention_heads, spec.head_dim, spec.rotary_dim)
        elif gname.endswith(".attn_k.bias"):
            t = unpermute_gguf_rope(t, spec.num_key_value_heads, spec.head_dim, spec.rotary_dim)
        elif gname.endswith(".attn_q_norm.weight") and spec.qk_norm_mode == "per_head_2d":
            t = unpermute_gguf_rope(t.reshape(-1), spec.num_attention_heads, spec.head_dim, spec.rotary_dim).view(
                spec.num_attention_heads, spec.head_dim
            )
        elif gname.endswith(".attn_k_norm.weight") and spec.qk_norm_mode == "per_head_2d":
            t = unpermute_gguf_rope(t.reshape(-1), spec.num_key_value_heads, spec.head_dim, spec.rotary_dim).view(
                spec.num_key_value_heads, spec.head_dim
            )
    return t.to(device=device, dtype=torch.float32)


def _tensor_unpadded_shape(rt: Any) -> tuple[int, ...]:
    return tuple(tc._unpadded(reversed([int(v) for v in rt.shape])))


def load_quantized_base_model(
    ws: str,
    which: str = "edited",
    cache_budget_mb: int = 512,
    device: str = "auto",
    log=print,
) -> tuple["nn.Module", cpt.PyTorchModelSpec, Any, dict[str, Any], dict[str, str], _WeightLRUCache]:
    """Load a Tier-1 model with all 2D layer projections wrapped as QuantizedBaseLinear (frozen compressed GGUF)."""
    _require_torch()
    if device == "auto":
        target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        target_device = torch.device(device)

    gguf_path, reader, ot, meta, extra_edits = _resolve_workspace_gguf_and_edits(ws, which, log=log)
    mod, spec = _load_modeling_module(gguf_path)
    tok = tc.make_tokenizer(meta)

    tied = "output.weight" not in ot
    cfg_cls = getattr(mod, f"{spec.class_prefix}Config")
    lm_cls = getattr(mod, f"{spec.class_prefix}ForCausalLM")
    emb_shape = _tensor_unpadded_shape(ot["token_embd.weight"])
    config = cfg_cls.from_gguf_metadata(meta, vocab_size=emb_shape[0], tied=tied)
    config.attn_implementation = "sdpa"
    config.use_cache = False

    with torch.device("meta"):
        model = lm_cls(config)

    # Materialize small 1D/norm/embedding tensors (frozen)
    cache = _WeightLRUCache(ot, budget_bytes=int(cache_budget_mb) * 1024 * 1024, spec=spec, extra_edits=extra_edits)
    layer_proj_to_gguf: dict[str, str] = {}

    # Helper: assign parameter directly without touching huge 2D layer weights
    def assign_param(hf_key: str, tensor: torch.Tensor) -> None:
        parts = hf_key.split(".")
        parent: Any = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Parameter(tensor, requires_grad=False))

    # Embeddings & final norm (compact bfloat16 when FP32 embedding exceeds 128 MB)
    emb_fp32_bytes = int(emb_shape[0]) * int(emb_shape[1]) * 4
    emb_t = _decode_small_tensor(ot["token_embd.weight"], "token_embd.weight", spec, extra_edits, False, target_device)
    use_compact_emb = emb_fp32_bytes > _LARGE_EMB_FP32_BYTES
    if use_compact_emb:
        emb_bf16 = emb_t.to(dtype=torch.bfloat16).contiguous()
        del emb_t
        model.model.embed_tokens = _CompactEmbedding(emb_bf16)
    else:
        assign_param("model.embed_tokens.weight", emb_t)

    for norm_key in ("output_norm.weight", "token_embd_norm.weight"):
        if norm_key in ot:
            assign_param("model.norm.weight", _decode_small_tensor(ot[norm_key], norm_key, spec, extra_edits, True, target_device))
            break
    if "output_norm.bias" in ot:
        assign_param("model.norm.bias", _decode_small_tensor(ot["output_norm.bias"], "output_norm.bias", spec, extra_edits, False, target_device))

    if config.tie_word_embeddings:
        if use_compact_emb:
            bias_t = _decode_small_tensor(ot["output.bias"], "output.bias", spec, extra_edits, False, target_device) if "output.bias" in ot else None
            model.lm_head = _CompactLMHead(emb_bf16, bias=bias_t)
        else:
            assign_param("lm_head.weight", emb_t)
            if "output.bias" in ot:
                assign_param("lm_head.bias", _decode_small_tensor(ot["output.bias"], "output.bias", spec, extra_edits, False, target_device))
    elif "output.weight" in ot:
        out_rt = ot["output.weight"]
        out_shape = _tensor_unpadded_shape(out_rt)
        bias_t = _decode_small_tensor(ot["output.bias"], "output.bias", spec, extra_edits, False, target_device) if "output.bias" in ot else None
        q_head = QuantizedBaseLinear(out_shape[1], out_shape[0], "output.weight", cache, bias=bias_t)
        model.lm_head = q_head

    # Layer norms, biases, sinks & wrap every 2D projection as QuantizedBaseLinear
    norm_stem_map = {
        "attn_norm": "input_layernorm",
        "ffn_norm": "post_attention_layernorm" if spec.block_topology == "prenorm" else "pre_feedforward_layernorm",
        "post_attention_norm": "post_attention_layernorm",
        "post_ffw_norm": "post_feedforward_layernorm",
    }
    qk_norm_map = {
        "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
    }

    for L in range(config.num_hidden_layers):
        layer = model.model.layers[L]
        # Norms
        for g_stem, hf_stem in norm_stem_map.items():
            for suf in ("weight", "bias"):
                gn = f"blk.{L}.{g_stem}.{suf}"
                if gn in ot and hasattr(layer, hf_stem):
                    sub = getattr(layer, hf_stem)
                    setattr(sub, suf, nn.Parameter(
                        _decode_small_tensor(ot[gn], gn, spec, extra_edits, suf == "weight", target_device),
                        requires_grad=False,
                    ))
        for g_stem, hf_path in qk_norm_map.items():
            gn = f"blk.{L}.{g_stem}.weight"
            sub = _get_submodule(layer, hf_path)
            if gn in ot and sub is not None:
                sub.weight = nn.Parameter(
                    _decode_small_tensor(ot[gn], gn, spec, extra_edits, True, target_device),
                    requires_grad=False,
                )
        sink_gn = f"blk.{L}.attn_sinks.weight"
        if sink_gn in ot and hasattr(layer.self_attn, "sinks"):
            layer.self_attn.sinks = nn.Parameter(
                _decode_small_tensor(ot[sink_gn], sink_gn, spec, extra_edits, False, target_device),
                requires_grad=False,
            )

        # 2D Projections -> QuantizedBaseLinear
        for hf_proj, g_suf in _HF_TO_GGUF_PROJ.items():
            gn = f"blk.{L}.{g_suf}"
            if gn not in ot:
                continue
            sub = _get_submodule(layer, hf_proj)
            if sub is None or not isinstance(sub, nn.Linear):
                continue
            # Avoid double-mapping fused gate_up_proj when ffn_up.weight is used
            b_gn = gn[:-7] + ".bias"
            bias_t = _decode_small_tensor(ot[b_gn], b_gn, spec, extra_edits, False, target_device) if b_gn in ot else None
            unp_args, qkv_dims = _unpermute_cfg_for(gn, spec)
            qlin = QuantizedBaseLinear(sub.in_features, sub.out_features, gn, cache,
                                       bias=bias_t, unpermute_args=unp_args, fused_qkv_dims=qkv_dims)
            _set_submodule(layer, hf_proj, qlin)
            layer_proj_to_gguf[f"model.layers.{L}.{hf_proj}"] = gn

    # Materialize rotary buffers (inv_freq and optional rope_factors)
    for m in model.modules():
        if hasattr(m, "inv_freq") and m.inv_freq.is_meta:
            dim = m.inv_freq.numel() * 2
            theta = getattr(m, "base", config.rope_theta)
            inv = 1.0 / (float(theta) ** (torch.arange(0, dim, 2, dtype=torch.int64, device=target_device).to(torch.float32) / dim))
            m.register_buffer("inv_freq", inv, persistent=False)
    if spec.rope_factors_tensor and spec.rope_factors_tensor in ot:
        rf = _decode_small_tensor(ot[spec.rope_factors_tensor], spec.rope_factors_tensor, spec, extra_edits, False, target_device)
        rf = rf.reshape(-1)[: spec.rotary_dim // 2]
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb.register_buffer("rope_factors", rf, persistent=False)
        if spec.dual_swa_rope and hasattr(model.model, "rotary_emb_local"):
            model.model.rotary_emb_local.register_buffer("rope_factors", rf, persistent=False)

    # Keep reader alive via cache reference so memmaps remain mapped
    cache._reader = reader  # type: ignore[attr-defined]
    model.eval()
    return model, spec, tok, meta, layer_proj_to_gguf, cache


# ------------------------------------------------------------------ tokenization & loss helper

_TURN_END_CACHE: dict[tuple[str, int | None], list[int]] = {}


def _detect_turn_end_ids(tok: Any, meta: dict[str, Any]) -> list[int]:
    """Detect the exact assistant turn-end token sequence from meta['tokenizer.chat_template'].

    Works universally across Gemma 2/3 (<end_of_turn>), Qwen/SmolLM2 (<|im_end|>),
    Llama 3 (<|eot_id|>), Phi-3 (<|end|>), Mistral (</s>), etc., falling back to [eos_id].
    """
    tpl = str(meta.get("tokenizer.chat_template") or "")
    eos_raw = getattr(tok, "eos_id", None)
    if eos_raw is None:
        eos_raw = meta.get("tokenizer.ggml.eos_token_id")
    eos_id = int(eos_raw) if eos_raw is not None else None
    key = (tpl, eos_id)
    if key in _TURN_END_CACHE:
        return list(_TURN_END_CACHE[key])

    result: list[int] = []
    if tpl:
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            def raise_exception(msg):
                raise ValueError(msg)

            env = ImmutableSandboxedEnvironment(
                trim_blocks=True, lstrip_blocks=True, extensions=[tc._generation_tag()]
            )
            env.globals["raise_exception"] = raise_exception
            toks = meta.get("tokenizer.ggml.tokens") or []
            tok_str = lambda k: toks[meta[k]] if isinstance(meta.get(k), int) and meta[k] < len(toks) else ""
            marker = "__LLMD_TURN_END_MARKER__"
            rendered = env.from_string(tpl).render(
                messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": marker}],
                add_generation_prompt=False,
                enable_thinking=False,
                bos_token=tok_str("tokenizer.ggml.bos_token_id"),
                eos_token=tok_str("tokenizer.ggml.eos_token_id"),
            )
            if marker in rendered:
                suffix = rendered.split(marker, 1)[1]
                if suffix:
                    s_ids = list(tok.encode(suffix))
                    bos_id = meta.get("tokenizer.ggml.bos_token_id")
                    if bos_id is not None and s_ids and s_ids[0] == int(bos_id):
                        s_ids = s_ids[1:]
                    trimmed = []
                    for tid in s_ids:
                        trimmed.append(int(tid))
                        if hasattr(tok, "is_stop") and tok.is_stop(int(tid)):
                            break
                    if trimmed:
                        result = trimmed
        except Exception:
            result = []

    if not result and eos_id is not None:
        result = [eos_id]
    _TURN_END_CACHE[key] = list(result)
    return result


def encode_example(tok: Any, meta: dict[str, Any], ex: Any, max_seq_len: int) -> tuple[list[int], list[int]]:
    """Tokenize a CanonicalExample into (input_ids, labels) with assistant/target-only loss masking (-100)."""
    max_seq_len = max(8, int(max_seq_len))
    kind = getattr(ex, "kind", None) or ex["kind"]
    if kind == "text":
        txt = getattr(ex, "text", None) if hasattr(ex, "text") else ex.get("text", "")
        ids = tc.prompt_ids(tok, str(txt))[:max_seq_len]
        if len(ids) < 2:
            return [], []
        return ids, list(ids)

    msgs = getattr(ex, "messages", None) if hasattr(ex, "messages") else ex.get("messages", [])
    if not msgs or len(msgs) < 2:
        return [], []
    prompt_msgs = msgs[:-1]
    ans_text = str(msgs[-1]["content"])
    try:
        prompt_str = tc.render_chat(meta, prompt_msgs, thinking=False)
        prompt_ids = tc.prompt_ids(tok, prompt_str)
    except Exception:
        # Fallback plain prompt format if checkpoint lacks a Jinja2 chat template
        parts = [f"{m['role'].capitalize()}: {m['content']}" for m in prompt_msgs]
        prompt_str = "\n".join(parts) + "\nAssistant: "
        prompt_ids = tc.prompt_ids(tok, prompt_str)
    ans_ids = tc.prompt_ids(tok, ans_text)
    # Strip duplicate BOS added by prompt_ids on answer continuation
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    if bos_id is not None and ans_ids and ans_ids[0] == int(bos_id):
        ans_ids = ans_ids[1:]
    stop_ids = _detect_turn_end_ids(tok, meta)
    if stop_ids:
        k = len(stop_ids)
        if len(ans_ids) < k or ans_ids[-k:] != stop_ids:
            ans_ids = list(ans_ids) + stop_ids
    if not ans_ids:
        return [], []
    # Preserve at least some target tokens even if the prompt is long
    keep_ans = min(len(ans_ids), max(4, max_seq_len // 2))
    if len(prompt_ids) + len(ans_ids) > max_seq_len:
        max_prompt = max(1, max_seq_len - keep_ans)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        ans_ids = ans_ids[: max_seq_len - len(prompt_ids)]
    input_ids = prompt_ids + ans_ids
    labels = ([-100] * len(prompt_ids)) + ans_ids
    if len(input_ids) < 2 or all(y == -100 for y in labels[1:]):
        return [], []
    return input_ids, labels


def _causal_lm_loss(logits: "torch.Tensor", labels: "torch.Tensor") -> "torch.Tensor":
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


def masked_lm_head_loss(
    model: "nn.Module",
    hidden: "torch.Tensor",
    labels: "torch.Tensor",
    spec: cpt.PyTorchModelSpec,
    return_top1_miss: bool = False,
) -> tuple["torch.Tensor", float | None, "torch.Tensor"]:
    """Run lm_head ONLY on supervised positions (shift_labels != -100) in RAM-bounded chunks."""
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_y = labels[:, 1:].reshape(-1)
    valid = shift_y != -100
    if not bool(valid.any()):
        return hidden.sum() * 0.0, None, shift_y.new_empty((0,))
    sel_h = shift_h[valid]
    sel_y = shift_y[valid]
    chunk_rows = max(1, min(int(sel_h.size(0)), int((8 * 1024 * 1024) // max(1, int(spec.vocab_size)))))

    def _project(h_chunk: "torch.Tensor") -> "torch.Tensor":
        lg = model.lm_head(h_chunk)
        if spec.logit_scale != 1.0:
            lg = lg * float(spec.logit_scale)
        if spec.final_logit_softcapping > 0:
            cap = float(spec.final_logit_softcapping)
            lg = torch.tanh(lg / cap) * cap
        return lg

    if sel_h.size(0) <= chunk_rows:
        logits = _project(sel_h)
        loss = F.cross_entropy(logits.float(), sel_y)
        miss = float((logits.detach().argmax(dim=-1) != sel_y).float().mean().item()) if return_top1_miss else None
        return loss, miss, sel_y

    total_loss = sel_h.new_zeros(())
    total_n = int(sel_h.size(0))
    wrong = 0
    for i0 in range(0, total_n, chunk_rows):
        ch_y = sel_y[i0: i0 + chunk_rows]
        logits = _project(sel_h[i0: i0 + chunk_rows])
        total_loss = total_loss + F.cross_entropy(logits.float(), ch_y, reduction="sum")
        if return_top1_miss:
            with torch.no_grad():
                wrong += int((logits.argmax(dim=-1) != ch_y).sum().item())
    return total_loss / float(total_n), (wrong / float(total_n) if return_top1_miss else None), sel_y


# ------------------------------------------------------------------ training config & loop

@dataclass
class LoraTrainConfig:
    name: str = "adapter_1"
    rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"])
    target_layers: list[int] | None = None
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    epochs: int = 2
    micro_batch_size: int = 1
    grad_accum_steps: int = 8
    max_seq_len: int = 512
    warmup_ratio: float = 0.08
    max_grad_norm: float = 1.0
    seed: int = 42
    which: str = "edited"
    cache_budget_mb: int = 0  # 0 = auto (~20% of available RAM, clamped [256, 2048] MB)
    export_dtype: str = "F16"
    eval_every_steps: int = 10

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LoraTrainConfig":
        raw_layers = d.get("target_layers")
        tl: list[int] | None = None
        if isinstance(raw_layers, list) and raw_layers:
            tl = sorted({int(x) for x in raw_layers})
        elif isinstance(raw_layers, str) and raw_layers.strip() and raw_layers.strip().lower() != "all":
            tl = []
            for part in raw_layers.split(","):
                part = part.strip()
                if "-" in part:
                    a, b = part.split("-", 1)
                    tl.extend(range(int(a), int(b) + 1))
                elif part.isdigit():
                    tl.append(int(part))
            tl = sorted(set(tl)) or None
        mods = d.get("target_modules")
        if not isinstance(mods, list) or not mods:
            mods = ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"]
        return cls(
            name=_validate_name(d.get("name") or f"lora_{time.strftime('%Y%m%d_%H%M%S')}"),
            rank=max(1, min(128, int(d.get("rank", 8)))),
            lora_alpha=float(d.get("lora_alpha", 2 * int(d.get("rank", 8)))),
            lora_dropout=max(0.0, min(0.5, float(d.get("lora_dropout", 0.0)))),
            target_modules=[str(m) for m in mods],
            target_layers=tl,
            learning_rate=max(1e-7, min(1e-2, float(d.get("learning_rate", 1.5e-4)))),
            weight_decay=max(0.0, min(0.5, float(d.get("weight_decay", 0.01)))),
            epochs=max(1, min(20, int(d.get("epochs", 2)))),
            micro_batch_size=max(1, min(16, int(d.get("micro_batch_size", 1)))),
            grad_accum_steps=max(1, min(128, int(d.get("grad_accum_steps", 8)))),
            max_seq_len=max(16, min(4096, int(d.get("max_seq_len", 512)))),
            warmup_ratio=max(0.0, min(0.5, float(d.get("warmup_ratio", 0.08)))),
            max_grad_norm=max(0.1, float(d.get("max_grad_norm", 1.0))),
            seed=int(d.get("seed", 42)),
            which="original" if d.get("which") == "original" else "edited",
            cache_budget_mb=0 if int(d.get("cache_budget_mb") or 0) <= 0 else max(64, min(8192, int(d.get("cache_budget_mb")))),
            export_dtype=str(d.get("export_dtype", "F16")).upper(),
            eval_every_steps=max(1, int(d.get("eval_every_steps", 10))),
        )


def _normalize_target_modules(requested: list[str], spec: cpt.PyTorchModelSpec) -> set[str]:
    out = set(requested)
    if spec.fused_qkv and any(m in out for m in ("q_proj", "k_proj", "v_proj")):
        out.discard("q_proj")
        out.discard("k_proj")
        out.discard("v_proj")
        out.add("qkv_proj")
    if spec.fused_gate_up and any(m in out for m in ("gate_proj", "up_proj")):
        out.discard("gate_proj")
        out.discard("up_proj")
        out.add("gate_up_proj")
    return out


def _eval_split(model: "nn.Module", encoded_val: list[tuple[str, list[int], list[int]]], device: "torch.device",
                spec: cpt.PyTorchModelSpec, cancel=None) -> tuple[float | None, dict[str, float]]:
    if not encoded_val:
        return None, {}
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_n = 0
    by_cat_sum: dict[str, float] = {}
    by_cat_n: dict[str, int] = {}
    with torch.no_grad():
        for cat, ids, lbls in encoded_val:
            if cancel is not None and cancel.is_set():
                break
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = torch.tensor([lbls], dtype=torch.long, device=device)
            hidden = model.model(input_ids=x)
            loss_t, _, _ = masked_lm_head_loss(model, hidden, y, spec)
            loss = float(loss_t.item())
            if math.isfinite(loss):
                total_loss += loss
                total_n += 1
                by_cat_sum[cat] = by_cat_sum.get(cat, 0.0) + loss
                by_cat_n[cat] = by_cat_n.get(cat, 0) + 1
    if was_training:
        model.train()
    if total_n == 0:
        return None, {}
    cat_avg = {c: round(by_cat_sum[c] / by_cat_n[c], 4) for c in by_cat_sum}
    return round(total_loss / total_n, 4), cat_avg


def _snapshot_lora_state(attached: list[tuple[str, QuantizedBaseLinear]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        gn: (
            mod.lora_a.detach().cpu().numpy().copy(),  # type: ignore[union-attr]
            mod.lora_b.detach().cpu().numpy().copy(),  # type: ignore[union-attr]
        )
        for gn, mod in attached
    }


def _save_adapter_bundle(ws: str, cfg: LoraTrainConfig, spec: cpt.PyTorchModelSpec,
                         attached: list[tuple[str, QuantizedBaseLinear]],
                         best_state: dict[str, tuple[np.ndarray, np.ndarray]],
                         history: list[dict[str, Any]],
                         mixture_meta: dict[str, Any] | None,
                         init_val_loss: float | None,
                         best_val_loss: float | None,
                         n_trainable: int,
                         elapsed_s: float) -> dict[str, Any]:
    adir = adapters_dir(ws) / cfg.name
    adir.mkdir(parents=True, exist_ok=True)
    scale = float(cfg.lora_alpha) / float(cfg.rank)
    arrs: dict[str, Any] = {
        "n": np.array(len(attached)),
        "rank": np.array(cfg.rank),
        "scale": np.array(scale, dtype=np.float32),
        "rope_gguf_interleaved": np.array(bool(spec.rope_gguf_interleaved)),
    }
    tensor_names = []
    for i, (gn, _mod) in enumerate(attached):
        a_np, b_hf_np = best_state[gn]
        b_gguf_t = rope_permute_lora_b(gn, torch.from_numpy(np.array(b_hf_np, dtype=np.float32, copy=True)), spec)
        arrs[f"tensor{i}"] = np.array(gn)
        arrs[f"lora_a{i}"] = np.ascontiguousarray(a_np, dtype=np.float32)
        arrs[f"lora_b{i}"] = np.ascontiguousarray(b_gguf_t.numpy(), dtype=np.float32)
        tensor_names.append(gn)
    npz_path = adir / "adapter_weights.npz"
    np.savez(npz_path, **arrs)

    meta = {
        "name": cfg.name,
        "arch": spec.arch,
        "model_name": spec.model_name,
        "rank": cfg.rank,
        "lora_alpha": cfg.lora_alpha,
        "scale": scale,
        "rope_gguf_interleaved": bool(spec.rope_gguf_interleaved),
        "tensors": tensor_names,
        "n_trainable": int(n_trainable),
        "disk_bytes": int(npz_path.stat().st_size),
        "config": asdict(cfg),
        "mixture": mixture_meta,
        "init_val_loss": _safe_float(init_val_loss),
        "best_val_loss": _safe_float(best_val_loss),
        "history": history,
        "elapsed_s": round(elapsed_s, 1),
        "weights_key": [str(x) for x in tc._ws_stamp(core.workspace_dir(ws))],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (adir / "adapter_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def train_lora(
    ws: str,
    mixture: dict[str, Any],
    config: LoraTrainConfig | dict[str, Any],
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Train a minimal-resource quantized-base LoRA adapter on a single or multi-dataset mixture."""
    _require_torch()
    cfg = config if isinstance(config, LoraTrainConfig) else LoraTrainConfig.from_dict(config)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t0 = time.time()

    eff_cache_mb = auto_cache_budget_mb() if int(cfg.cache_budget_mb or 0) <= 0 else int(cfg.cache_budget_mb)
    log(f"Loading quantized base model ({cfg.which} weights, LRU cache {eff_cache_mb} MB)…")
    model, spec, tok, meta, layer_proj_to_gguf, cache = acquire_base_model(
        ws, which=cfg.which, cache_budget_mb=eff_cache_mb, log=log
    )
    device = next((p.device for p in model.parameters()), torch.device("cpu"))

    wanted_mods = _normalize_target_modules(cfg.target_modules, spec)
    layer_set = set(cfg.target_layers) if cfg.target_layers is not None else set(range(spec.num_hidden_layers))
    attached: list[tuple[str, QuantizedBaseLinear]] = []
    for hf_path, gn in layer_proj_to_gguf.items():
        parts = hf_path.split(".")
        l_idx = int(parts[2])
        mod_short = parts[-1]
        if l_idx in layer_set and mod_short in wanted_mods:
            sub = _get_submodule(model, hf_path)
            if isinstance(sub, QuantizedBaseLinear):
                sub.attach_lora(cfg.rank, cfg.lora_alpha, cfg.lora_dropout, device=device, dtype=torch.float32)
                attached.append((gn, sub))

    if not attached:
        raise ValueError(
            f"No matching projections found for layers={sorted(layer_set)[:5]} modules={sorted(wanted_mods)}."
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    log(f"Attached LoRA rank={cfg.rank} alpha={cfg.lora_alpha} to {len(attached)} matrices ({n_trainable:,} trainable params).")

    # Encode datasets once
    train_enc: list[tuple[str, list[int], list[int]]] = []
    val_enc: list[tuple[str, list[int], list[int]]] = []
    for ex in mixture.get("train", []):
        ids, lbls = encode_example(tok, meta, ex, cfg.max_seq_len)
        if ids:
            cat = getattr(ex, "category", None) or ex.get("category", "data")
            train_enc.append((cat, ids, lbls))
    for ex in mixture.get("val", []):
        ids, lbls = encode_example(tok, meta, ex, cfg.max_seq_len)
        if ids:
            cat = getattr(ex, "category", None) or ex.get("category", "data")
            val_enc.append((cat, ids, lbls))

    if not train_enc:
        raise ValueError("No valid training sequences remained after tokenization. Check dataset columns and max_seq_len.")

    # Enable gradient checkpointing if available
    if hasattr(model.model, "gradient_checkpointing"):
        model.model.gradient_checkpointing = True

    opt = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    steps_per_epoch = max(1, math.ceil(len(train_enc) / (cfg.micro_batch_size * cfg.grad_accum_steps)))
    total_opt_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(total_opt_steps * cfg.warmup_ratio)))

    def lr_at(step: int) -> float:
        if step <= warmup_steps:
            return cfg.learning_rate * (step / warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    # Baseline val loss before step 1
    init_val_loss, init_val_cats = _eval_split(model, val_enc, device, spec, cancel=cancel)
    best_val_loss = init_val_loss
    best_state = _snapshot_lora_state(attached)
    history: list[dict[str, Any]] = []
    if init_val_loss is not None:
        log(f"Initial validation loss: {init_val_loss:.4f} (ppl {math.exp(min(20, init_val_loss)):.2f})")
        if emit:
            emit({"kind": "train_step", "step": 0, "total_steps": total_opt_steps, "epoch": 0.0,
                  "train_loss": None, "val_loss": _safe_float(init_val_loss),
                  "val_by_category": init_val_cats, "lr": 0.0, "tok_per_s": None,
                  "rss_mb": _safe_float(_rss_mb()), "eta_s": None})

    model.train()
    opt_step = 0
    total_tokens = 0
    train_t0 = time.time()
    last_train_loss: float | None = None

    def _save_final(aborted: bool = False) -> dict[str, Any]:
        return _save_adapter_bundle(
            ws, cfg, spec, attached, best_state, history,
            {"per_source": mixture.get("per_source", []), "total_train": len(train_enc), "total_val": len(val_enc)},
            init_val_loss, best_val_loss, n_trainable, time.time() - t0,
        )

    try:
        for epoch in range(cfg.epochs):
            perm = rng.permutation(len(train_enc))
            epoch_items = [train_enc[int(i)] for i in perm]
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_count = 0
            for idx in range(0, len(epoch_items), cfg.micro_batch_size):
                if cancel is not None and cancel.is_set():
                    log("Training stopped by user — saving best checkpoint so far.")
                    _save_final(aborted=True)
                    raise tc.Stopped("Stopped")
                batch = epoch_items[idx: idx + cfg.micro_batch_size]
                max_len = max(len(b[1]) for b in batch)
                pad_id = 0
                inp_rows, lbl_rows, mask_rows = [], [], []
                for _cat, ids, lbls in batch:
                    pad = max_len - len(ids)
                    inp_rows.append(ids + [pad_id] * pad)
                    lbl_rows.append(lbls + [-100] * pad)
                    mask_rows.append([1] * len(ids) + [0] * pad)
                    total_tokens += len(ids)
                x = torch.tensor(inp_rows, dtype=torch.long, device=device)
                y = torch.tensor(lbl_rows, dtype=torch.long, device=device)
                attn_m = torch.tensor(mask_rows, dtype=torch.long, device=device) if len(batch) > 1 else None
                hidden = model.model(input_ids=x, attention_mask=attn_m)
                loss, _, _ = masked_lm_head_loss(model, hidden, y, spec)
                loss_val = float(loss.item())
                if math.isfinite(loss_val):
                    (loss / float(cfg.grad_accum_steps)).backward()
                    accum_loss += loss_val
                    accum_count += 1
                else:
                    log("Warning: skipped non-finite loss micro-batch.")

                is_step_boundary = (accum_count >= cfg.grad_accum_steps) or (idx + cfg.micro_batch_size >= len(epoch_items))
                if is_step_boundary and accum_count > 0:
                    opt_step += 1
                    cur_lr = lr_at(opt_step)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                    opt.step()
                    opt.zero_grad(set_to_none=True)

                    step_loss = accum_loss / float(accum_count)
                    last_train_loss = step_loss
                    accum_loss = 0.0
                    accum_count = 0

                    val_loss = None
                    val_cats: dict[str, float] = {}
                    should_eval = (opt_step % cfg.eval_every_steps == 0) or (opt_step == total_opt_steps)
                    if val_enc and should_eval:
                        val_loss, val_cats = _eval_split(model, val_enc, device, spec, cancel=cancel)
                        if val_loss is not None and (best_val_loss is None or val_loss <= best_val_loss):
                            best_val_loss = val_loss
                            best_state = _snapshot_lora_state(attached)
                    elif not val_enc:
                        best_state = _snapshot_lora_state(attached)

                    elapsed = max(1e-3, time.time() - train_t0)
                    tok_s = total_tokens / elapsed
                    eta_s = (elapsed / max(1, opt_step)) * max(0, total_opt_steps - opt_step)
                    epoch_frac = epoch + min(1.0, (idx + len(batch)) / len(epoch_items))
                    rec = {
                        "kind": "train_step",
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "epoch": round(epoch_frac, 3),
                        "train_loss": _safe_float(round(step_loss, 4)),
                        "val_loss": _safe_float(val_loss),
                        "val_by_category": val_cats,
                        "lr": _safe_float(cur_lr),
                        "tok_per_s": _safe_float(round(tok_s, 1)),
                        "rss_mb": _safe_float(_rss_mb()),
                        "eta_s": _safe_float(round(eta_s, 1)),
                    }
                    history.append(rec)
                    if emit:
                        emit(rec)
                    if opt_step == 1 or opt_step % 5 == 0 or val_loss is not None:
                        vs = f" | val {val_loss:.4f}" if val_loss is not None else ""
                        log(f"  step {opt_step}/{total_opt_steps} | loss {step_loss:.4f}{vs} | lr {cur_lr:.2e} | {tok_s:.0f} tok/s")

        # Keep final snapshot if no val split reduced loss
        if best_val_loss is not None and init_val_loss is not None and best_val_loss == init_val_loss and not val_enc:
            best_state = _snapshot_lora_state(attached)
        saved_meta = _save_final(aborted=False)
        saved_meta["final_train_loss"] = _safe_float(round(last_train_loss, 4)) if last_train_loss is not None else None
        (adapters_dir(ws) / cfg.name / "adapter_meta.json").write_text(
            json.dumps(saved_meta, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        log(f"Saved adapter '{cfg.name}' ({saved_meta['disk_bytes'] / 1024:.1f} KB) in {saved_meta['elapsed_s']}s.")
        return saved_meta
    finally:
        detach_all_lora(model)
        del opt
        gc.collect()


# ------------------------------------------------------------------ saved adapter management & dual exports

def list_adapters(ws: str) -> list[dict[str, Any]]:
    adir = adapters_dir(ws)
    out = []
    if not adir.is_dir():
        return out
    for sub in sorted(adir.iterdir()):
        mp = sub / "adapter_meta.json"
        wp = sub / "adapter_weights.npz"
        if mp.is_file() and wp.is_file():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                m["disk_bytes"] = wp.stat().st_size
                out.append(m)
            except Exception:
                continue
    return out


def delete_adapter(ws: str, name: str) -> list[dict[str, Any]]:
    name = _validate_name(name)
    sub = adapters_dir(ws) / name
    if sub.is_dir():
        shutil.rmtree(sub)
    return list_adapters(ws)


def _load_adapter_bundle(ws: str, adapter_name: str) -> tuple[dict[str, Any], list[tuple[str, np.ndarray, np.ndarray]], float]:
    name = _validate_name(adapter_name)
    sub = adapters_dir(ws) / name
    mp = sub / "adapter_meta.json"
    wp = sub / "adapter_weights.npz"
    if not mp.is_file() or not wp.is_file():
        raise FileNotFoundError(f"Adapter '{name}' not found.")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    with np.load(wp) as z:
        n = int(z["n"])
        scale = float(z["scale"])
        pairs = [(str(z[f"tensor{i}"]), np.asarray(z[f"lora_a{i}"], np.float32), np.asarray(z[f"lora_b{i}"], np.float32))
                 for i in range(n)]
    return meta, pairs, scale


def export_lora_gguf(ws: str, adapter_name: str, dtype: str = "F16", out_path: Path | None = None) -> dict[str, Any]:
    """Export a saved LoRA adapter as a standalone llama.cpp .lora.gguf file (F16 default)."""
    dt = str(dtype or "F16").upper()
    if dt not in ("F16", "BF16", "F32", "Q8_0"):
        raise ValueError(f"Unsupported adapter format {dt!r}. Use F16, BF16, F32, or Q8_0.")
    meta, pairs, scale = _load_adapter_bundle(ws, adapter_name)
    if dt == "Q8_0":
        for gn, a_np, _b_np in pairs:
            r, n_in = a_np.shape
            if r % 32 != 0 or n_in % 32 != 0:
                raise ValueError(
                    f"Q8_0 adapter format requires rank divisible by 32 and input width divisible by 32 "
                    f"(got rank={r}, width={n_in} on {gn}). Choose F16 (recommended default) instead."
                )

    d = core.workspace_dir(ws)
    out = Path(out_path) if out_path else (d / "exports" / f"{meta['name']}.lora.gguf")
    out.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(out), meta["arch"])
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", 0.0)  # scale = alpha / r already folded into lora_b

    for gn, a_np, b_gguf_np in pairs:
        b_scaled = np.ascontiguousarray(b_gguf_np * scale, dtype=np.float32)
        a_f32 = np.ascontiguousarray(a_np, dtype=np.float32)
        if dt == "F32":
            w.add_tensor(gn + ".lora_a", a_f32)
            w.add_tensor(gn + ".lora_b", b_scaled)
        elif dt == "F16":
            w.add_tensor(gn + ".lora_a", a_f32.astype(np.float16))
            w.add_tensor(gn + ".lora_b", b_scaled.astype(np.float16))
        else:
            da, ra, _, _ = core._encode(a_f32, a_f32.shape, dt)
            db, rb, _, _ = core._encode(b_scaled, b_scaled.shape, dt)
            w.add_tensor(gn + ".lora_a", da, raw_dtype=ra)
            w.add_tensor(gn + ".lora_b", db, raw_dtype=rb)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {
        "path": str(out),
        "filename": out.name,
        "size_bytes": int(out.stat().st_size),
        "dtype": dt,
        "n_tensors": 2 * len(pairs),
        "download_url": f"/api/ws/{ws}/exports/{out.name}",
    }


def apply_lora_to_workspace(ws: str, adapter_name: str, computed_name: str | None = None) -> dict[str, Any]:
    """Save adapter as a tiny factored lora_v1 patch inside computed/<name>.npz for same-bit GGUF export."""
    meta, pairs, scale = _load_adapter_bundle(ws, adapter_name)
    cname = _validate_name(computed_name or f"lora_{meta['name']}")
    cdir = core.workspace_dir(ws) / "computed"
    cdir.mkdir(parents=True, exist_ok=True)
    arrs: dict[str, Any] = {"format": np.array("lora_v1"), "n": np.array(len(pairs))}
    t_names = []
    n_numbers = 0
    for i, (gn, a_np, b_gguf_np) in enumerate(pairs):
        arrs[f"tensor{i}"] = np.array(gn)
        arrs[f"lora_a{i}"] = np.ascontiguousarray(a_np, dtype=np.float32)
        arrs[f"lora_b{i}"] = np.ascontiguousarray(b_gguf_np * scale, dtype=np.float32)
        t_names.append(gn)
        n_numbers += int(b_gguf_np.shape[0] * a_np.shape[1])
    np.savez(cdir / f"{cname}.npz", **arrs)
    cmeta = {
        "name": cname,
        "kind": "lora",
        "adapter_name": meta["name"],
        "tensor": t_names[0] if t_names else "",
        "tensors": t_names,
        "rank": meta["rank"],
        "n_numbers": n_numbers,
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fixes": [],
    }
    (cdir / f"{cname}.json").write_text(json.dumps(cmeta, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"computed_name": cname, "tensors": t_names, "path": str(cdir / f"{cname}.npz")}
