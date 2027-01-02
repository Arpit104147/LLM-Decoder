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
import os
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

import cce_loss as cce
import codegen_pytorch as cpt
import cpu_ops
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
        nbytes = w.numel() * w.element_size()
        if nbytes <= self.budget:
            while self._cache and self._used + nbytes > self.budget:
                _, old = self._cache.popitem(last=False)
                self._used -= old.numel() * old.element_size()
            self._cache[gguf_name] = w
            self._used += nbytes
        return w.to(device=device, dtype=dtype)

    def raw_native_info(self, gguf_name: str, device: "torch.device", dtype: "torch.dtype", in_features: int):
        """Return (rt.data, qt_name) if zero-dequant native AVX2/AVX-VNNI C kernel can handle this tensor."""
        if (
            not cpu_ops.HAS_NATIVE_CPU_KERNELS
            or device.type != "cpu"
            or dtype != torch.float32
            or gguf_name in self.extra_edits
            or self.spec.has_scale_tensors
            or gguf_name not in self.ot
        ):
            return None
        rt = self.ot[gguf_name]
        qt_name = rt.tensor_type.name
        if not cpu_ops.can_run_native(qt_name, in_features):
            return None
        return rt.data, qt_name

    def evict_prefix_layers(self, first_trainable_layer: int) -> int:
        """Drop all cached tensors belonging to frozen layers blk.0 .. blk.(first_trainable_layer-1)."""
        cut = int(first_trainable_layer)
        if cut <= 0:
            return 0
        evicted = 0
        for name in list(self._cache.keys()):
            if name.startswith("blk."):
                parts = name.split(".", 2)
                if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) < cut:
                    old = self._cache.pop(name)
                    self._used = max(0, self._used - old.numel() * old.element_size())
                    evicted += 1
        return evicted


if TORCH_OK:
    def _ste_fake_quant_blocks(w: "torch.Tensor", bits: int = 4, block_size: int = 32) -> "torch.Tensor":
        """Vectorized Straight-Through block quantizer matching GGML Q4_0 / Q8_0 block structure."""
        orig_shape = w.shape
        if orig_shape[-1] % block_size != 0:
            return w
        qmax = float((1 << (bits - 1)) - 1)
        wb = w.reshape(-1, block_size)
        scale = wb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
        q = torch.clamp(torch.round(wb / scale), -(qmax + 1.0), qmax)
        deq = (q * scale).reshape(orig_shape)
        return w + (deq - w).detach()


    def _unpermute_act_last(y: "torch.Tensor", unpermute_args, fused_qkv_dims) -> "torch.Tensor":
        if unpermute_args is None and fused_qkv_dims is None:
            return y
        shape = y.shape
        y2 = y.reshape(-1, shape[-1]).t().contiguous()
        if unpermute_args is not None:
            nh, hd, nr = unpermute_args
            y2 = unpermute_gguf_rope(y2, nh, hd, nr)
        else:
            nh, nkv, hd, nr, q_end = fused_qkv_dims
            k_end = q_end + nkv * hd
            y2 = torch.cat([
                unpermute_gguf_rope(y2[:q_end], nh, hd, nr),
                unpermute_gguf_rope(y2[q_end:k_end], nkv, hd, nr),
                y2[k_end:],
            ], dim=0)
        return y2.t().contiguous().reshape(shape)


    def _permute_act_last(g: "torch.Tensor", unpermute_args, fused_qkv_dims) -> "torch.Tensor":
        if unpermute_args is None and fused_qkv_dims is None:
            return g
        shape = g.shape
        g2 = g.reshape(-1, shape[-1]).t().contiguous()
        if unpermute_args is not None:
            nh, hd, nr = unpermute_args
            g2 = permute_hf_to_gguf_rope(g2, nh, hd, nr)
        else:
            nh, nkv, hd, nr, q_end = fused_qkv_dims
            k_end = q_end + nkv * hd
            g2 = torch.cat([
                permute_hf_to_gguf_rope(g2[:q_end], nh, hd, nr),
                permute_hf_to_gguf_rope(g2[q_end:k_end], nkv, hd, nr),
                g2[k_end:],
            ], dim=0)
        return g2.t().contiguous().reshape(shape)


    class _QuantizedLinearFn(torch.autograd.Function):
        """Forward uses zero-dequant AVX2/AVX-VNNI C kernels directly on mmap bytes (or LRU fallback)."""

        @staticmethod
        def forward(ctx, x, lora_x, lora_a, lora_b, bias, scale, cache, gguf_name, unpermute_args, fused_qkv_dims):
            native = cache.raw_native_info(gguf_name, x.device, x.dtype, int(x.shape[-1]))
            if native is not None:
                w_raw, qt_name = native
                out_f = int(tc._unpadded(reversed([int(v) for v in cache.ot[gguf_name].shape]))[0])
                out = cpu_ops.linear_fwd_raw(x, w_raw, qt_name, out_f, int(x.shape[-1]))
                out = _unpermute_act_last(out, unpermute_args, fused_qkv_dims)
                if bias is not None:
                    out = out + bias
                ctx.native = (w_raw, qt_name, out_f, int(x.shape[-1]))
            else:
                W = cache.get(gguf_name, x.device, x.dtype, unpermute_args, fused_qkv_dims)
                out = F.linear(x, W, bias)
                ctx.native = None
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
            if ctx.native is not None:
                w_raw, qt_name, out_f, in_f = ctx.native
                go_gguf = _permute_act_last(grad_out, ctx.unpermute_args, ctx.fused_qkv_dims)
                grad_x = cpu_ops.linear_bwd_x_raw(go_gguf, w_raw, qt_name, out_f, in_f).to(ctx.x_dtype)
            else:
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
            self.lora_a0: torch.Tensor | None = None
            self.lora_b0: torch.Tensor | None = None
            self.dora_m: nn.Parameter | None = None
            self.lora_scale: float = 0.0
            self.lora_dropout: nn.Module = nn.Identity()
            self.qat_ste_active: bool = False
            self.qat_bits: int = 4

        def attach_lora(self, rank: int, alpha: float, dropout: float = 0.0,
                        device: torch.device | None = None, dtype: torch.dtype = torch.float32,
                        use_rslora: bool = True, use_dora: bool = False, qat_bits: int = 4,
                        init_mode: str = "standard") -> None:
            r = int(rank)
            if r <= 0:
                raise ValueError("LoRA rank must be positive.")
            self.lora_scale = float(alpha) / (math.sqrt(float(r)) if use_rslora else float(r))
            self.lora_a0 = None
            self.lora_b0 = None
            mode_s = str(init_mode).lower()
            if mode_s in ("pissa", "milora"):
                with torch.no_grad():
                    W0 = self.cache.get(self.gguf_name, device or torch.device("cpu"), torch.float32,
                                        self.unpermute_args, self.fused_qkv_dims)
                    m_dim, n_dim = int(W0.shape[0]), int(W0.shape[1])
                    min_dim = min(m_dim, n_dim)
                    r_eff = min(r, min_dim)
                    if mode_s == "pissa":
                        q = min(r + 8, min_dim)
                        U, S, V = torch.svd_lowrank(W0, q=q, niter=2)
                        u_sel, s_sel, vt_sel = U[:, :r_eff], S[:r_eff].clamp(min=0.0), V[:, :r_eff].t()
                    else:
                        # MiLoRA-Fast: exact minor-SVD on small matrices; deflated top-64 residual SVD on large ones
                        if min_dim <= 1536:
                            U_f, S_f, Vh_f = torch.linalg.svd(W0, full_matrices=False)
                            u_sel = U_f[:, -r_eff:]
                            s_raw = S_f[-r_eff:].clamp(min=0.0)
                            vt_sel = Vh_f[-r_eff:, :]
                            med_s = float(S_f.median().item()) if S_f.numel() else 0.0
                        else:
                            p_dom = min(64, max(1, min_dim - r_eff))
                            Ud, Sd, Vd = torch.svd_lowrank(W0, q=min(min_dim, p_dom + 8), niter=2)
                            Ud, Sd, Vd = Ud[:, :p_dom], Sd[:p_dom], Vd[:, :p_dom]
                            W_res = W0 - (Ud * Sd.unsqueeze(0)) @ Vd.t()
                            Um, Sm, Vm = torch.svd_lowrank(W_res, q=min(min_dim, r_eff + 8), niter=2)
                            u_sel, s_raw, vt_sel = Um[:, :r_eff], Sm[:r_eff].clamp(min=0.0), Vm[:, :r_eff].t()
                            med_s = float(Sd[-1].item()) if Sd.numel() else 0.0
                        # Spectral conditioning floor prevents vanishing step-0 gradients while subtracting B0 @ A0 preserves identity!
                        s_sel = s_raw.clamp(min=0.05 * max(1e-6, med_s))
                    sq = s_sel.sqrt()
                    inv_sc = 1.0 / math.sqrt(max(1e-12, self.lora_scale))
                    b0 = (u_sel * sq.unsqueeze(0)) * inv_sc
                    a0 = (vt_sel * sq.unsqueeze(1)) * inv_sc
                    if r_eff < r:
                        b_pad = torch.zeros((self.out_features, r), device=device, dtype=dtype)
                        a_pad = torch.zeros((r, self.in_features), device=device, dtype=dtype)
                        b_pad[:, :r_eff] = b0.to(dtype)
                        a_pad[:r_eff, :] = a0.to(dtype)
                        b0, a0 = b_pad, a_pad
                    else:
                        b0 = b0.to(device=device, dtype=dtype)
                        a0 = a0.to(device=device, dtype=dtype)
                self.lora_a0 = a0.detach().clone()
                self.lora_b0 = b0.detach().clone()
                self.lora_a = nn.Parameter(a0.detach().clone())
                self.lora_b = nn.Parameter(b0.detach().clone())
            else:
                a = torch.empty((r, self.in_features), device=device, dtype=dtype)
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                b = torch.zeros((self.out_features, r), device=device, dtype=dtype)
                self.lora_a = nn.Parameter(a)
                self.lora_b = nn.Parameter(b)
            self.lora_dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
            self.qat_ste_active = False
            self.qat_bits = int(qat_bits)
            self.dora_m = None
            if use_dora:
                with torch.no_grad():
                    W0 = self.cache.get(self.gguf_name, device or torch.device("cpu"), torch.float32,
                                        self.unpermute_args, self.fused_qkv_dims)
                    row_norm = torch.linalg.norm(W0, dim=1).clamp(min=1e-6).to(device=device, dtype=dtype)
                self.dora_m = nn.Parameter(row_norm)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.lora_a is not None and isinstance(self.lora_dropout, nn.Dropout) and self.training:
                lx = self.lora_dropout(x)
            else:
                lx = None
            bias = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
            has_pissa = (self.lora_a0 is not None) and (self.lora_b0 is not None)
            if self.qat_ste_active and self.training and self.lora_a is not None and self.lora_b is not None:
                lx_q = lx if lx is not None else x
                W0 = self.cache.get(self.gguf_name, x.device, x.dtype, self.unpermute_args, self.fused_qkv_dims)
                delta = self.lora_scale * torch.matmul(self.lora_b.to(x.dtype), self.lora_a.to(x.dtype))
                if has_pissa:
                    delta = delta - self.lora_scale * torch.matmul(self.lora_b0.to(x.dtype), self.lora_a0.to(x.dtype))
                W_eff = W0 + delta
                if self.dora_m is not None:
                    denom = torch.linalg.norm(W_eff.detach(), dim=1, keepdim=True).clamp(min=1e-6)
                    W_eff = W_eff * (self.dora_m.to(x.dtype).unsqueeze(1) / denom)
                W_q = _ste_fake_quant_blocks(W_eff, bits=self.qat_bits, block_size=32)
                return F.linear(lx_q, W_q, bias)
            if self.dora_m is not None and self.lora_a is not None and self.lora_b is not None:
                with torch.no_grad():
                    W0 = self.cache.get(self.gguf_name, x.device, torch.float32, self.unpermute_args, self.fused_qkv_dims)
                    delta = self.lora_scale * torch.matmul(self.lora_b.detach().float(), self.lora_a.detach().float())
                    if has_pissa:
                        delta = delta - self.lora_scale * torch.matmul(self.lora_b0.float(), self.lora_a0.float())
                    denom = torch.linalg.norm(W0 + delta, dim=1).clamp(min=1e-6).to(x.dtype)
                out_nb = _QuantizedLinearFn.apply(
                    x, lx, self.lora_a, self.lora_b, None, self.lora_scale,
                    self.cache, self.gguf_name, self.unpermute_args, self.fused_qkv_dims,
                )
                if has_pissa:
                    lx_p = lx if lx is not None else x
                    out_nb = out_nb - self.lora_scale * F.linear(F.linear(lx_p, self.lora_a0.to(lx_p.dtype)), self.lora_b0.to(lx_p.dtype))
                out = out_nb * (self.dora_m.to(out_nb.dtype) / denom)
                if bias is not None:
                    out = out + bias
                return out
            out = _QuantizedLinearFn.apply(
                x, lx, self.lora_a, self.lora_b, bias, self.lora_scale,
                self.cache, self.gguf_name, self.unpermute_args, self.fused_qkv_dims,
            )
            if has_pissa:
                lx_p = lx if lx is not None else x
                out = out - self.lora_scale * F.linear(F.linear(lx_p, self.lora_a0.to(lx_p.dtype)), self.lora_b0.to(lx_p.dtype))
            return out


    def apply_lora_pro_grads(attached: list[tuple[str, "QuantizedBaseLinear"]], damping: float = 1e-6) -> None:
        """Audited LoRA-Pro (Wang et al., ICLR 2025) minimum-norm Sylvester tangent-space gradient alignment."""
        with torch.no_grad():
            for _gn, mod in attached:
                if mod.lora_a is None or mod.lora_b is None:
                    continue
                if mod.lora_a.grad is None or mod.lora_b.grad is None:
                    continue
                A = mod.lora_a.detach().float()
                B = mod.lora_b.detach().float()
                gA_raw = mod.lora_a.grad.detach().float()
                gB_raw = mod.lora_b.grad.detach().float()
                if float(gA_raw.norm().item()) < 1e-12 and float(gB_raw.norm().item()) < 1e-12:
                    continue
                s = float(mod.lora_scale)
                inv_s2 = 1.0 / max(1e-12, s * s)
                r = int(A.size(0))
                eye_r = torch.eye(r, dtype=torch.float32, device=A.device) * float(damping)
                G_A = A @ A.t() + eye_r
                G_A_inv = torch.linalg.inv(G_A)
                if float(torch.linalg.norm(B).item()) < 1e-8:
                    mod.lora_a.grad.zero_()
                    mod.lora_b.grad.copy_((inv_s2 * (gB_raw @ G_A_inv)).to(mod.lora_b.grad.dtype))
                    continue
                G_B = B.t() @ B + eye_r
                G_B_inv = torch.linalg.inv(G_B)
                gA0 = inv_s2 * (G_B_inv @ gA_raw)
                P_B_gB = B @ (G_B_inv @ (B.t() @ gB_raw))
                gB0 = inv_s2 * ((gB_raw - P_B_gB) @ G_A_inv)
                evals_B, Q_B = torch.linalg.eigh(G_B)
                evals_A, Q_A = torch.linalg.eigh(G_A)
                RHS = -(gA0 @ A.t())
                R_tilde = Q_B.t() @ RHS @ Q_A
                denom = (evals_B[:, None] + evals_A[None, :]).clamp(min=1e-12)
                X = Q_B @ (R_tilde / denom) @ Q_A.t()
                mod.lora_a.grad.copy_((gA0 + X @ A).to(mod.lora_a.grad.dtype))
                mod.lora_b.grad.copy_((gB0 - B @ X).to(mod.lora_b.grad.dtype))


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
    """Choose a lean LRU cache budget (~12% of the app's effective RAM budget, clamped [192, 2048] MB)."""
    eff_bytes = core.effective_ram_budget_bytes()
    eff_mb = eff_bytes / (1024 * 1024)
    mb = int(round(eff_mb * 0.12))
    hi = min(2048, max(256, int(round(eff_mb * 0.25))))
    return max(192, min(hi, mb))


_LOADED_BASE: dict[str, Any] = {"key": None, "bundle": None}
_BASE_LOCK = threading.Lock()


def detach_all_lora(model: "nn.Module") -> None:
    """Remove any attached LoRA/DoRA/PiSSA parameters so the frozen quantized base model can be reused cleanly."""
    for m in model.modules():
        if TORCH_OK and isinstance(m, QuantizedBaseLinear):
            m.lora_a = None
            m.lora_b = None
            m.lora_a0 = None
            m.lora_b0 = None
            m.dora_m = None
            m.lora_scale = 0.0
            m.lora_dropout = nn.Identity()
            m.qat_ste_active = False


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
    z_loss_weight: float = 0.0,
    token_weights: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", float | None, "torch.Tensor"]:
    """Run lm_head ONLY on supervised positions (shift_labels != -100) in RAM-bounded chunks."""
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_y = labels[:, 1:].reshape(-1)
    valid = shift_y != -100
    if not bool(valid.any()):
        return hidden.sum() * 0.0, None, shift_y.new_empty((0,))
    sel_h = shift_h[valid]
    sel_y = shift_y[valid]
    sel_w: "torch.Tensor | None" = None
    if token_weights is not None:
        sw = token_weights[:, 1:].reshape(-1)[valid].to(device=sel_h.device, dtype=torch.float32)
        if float(sw.sum().item()) > 1e-12:
            sel_w = sw
    # Fast online vocab-tiled Apple Cut Cross-Entropy for large vocabs (>= 32K)
    if (
        not return_top1_miss
        and int(spec.vocab_size) >= 32768
        and hasattr(model.lm_head, "weight")
        and not isinstance(model.lm_head, QuantizedBaseLinear)
        and model.lm_head.weight.dtype in (torch.float32, torch.bfloat16)
    ):
        loss = cce.cut_cross_entropy(
            sel_h, model.lm_head.weight, sel_y,
            bias=getattr(model.lm_head, "bias", None),
            weights=sel_w,
            logit_scale=float(spec.logit_scale),
            softcap=float(spec.final_logit_softcapping),
            z_loss_weight=float(z_loss_weight or 0.0),
            tile_size=4096,
            skip_thresh=1e-6,
        )
        return loss, None, sel_y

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
        lg_f = logits.float()
        per_tok = F.cross_entropy(lg_f, sel_y, reduction="none")
        if z_loss_weight and z_loss_weight > 0.0:
            lse = torch.logsumexp(lg_f, dim=-1)
            per_tok = per_tok + float(z_loss_weight) * (lse * lse)
        loss = (per_tok * sel_w).sum() / sel_w.sum().clamp(min=1e-12) if sel_w is not None else per_tok.mean()
        miss = float((logits.detach().argmax(dim=-1) != sel_y).float().mean().item()) if return_top1_miss else None
        return loss, miss, sel_y

    total_loss = sel_h.new_zeros(())
    total_w = 0.0
    total_n = int(sel_h.size(0))
    wrong = 0
    for i0 in range(0, total_n, chunk_rows):
        ch_y = sel_y[i0: i0 + chunk_rows]
        logits = _project(sel_h[i0: i0 + chunk_rows])
        lg_f = logits.float()
        per_tok = F.cross_entropy(lg_f, ch_y, reduction="none")
        if z_loss_weight and z_loss_weight > 0.0:
            lse = torch.logsumexp(lg_f, dim=-1)
            per_tok = per_tok + float(z_loss_weight) * (lse * lse)
        if sel_w is not None:
            ch_w = sel_w[i0: i0 + chunk_rows]
            total_loss = total_loss + (per_tok * ch_w).sum()
            total_w += float(ch_w.sum().item())
        else:
            total_loss = total_loss + per_tok.sum()
            total_w += float(ch_y.numel())
        if return_top1_miss:
            with torch.no_grad():
                wrong += int((logits.argmax(dim=-1) != ch_y).sum().item())
    return (total_loss / max(1e-12, total_w), (wrong / float(total_n) if return_top1_miss else None), sel_y)


def block_causal_mask(
    doc_ids: "torch.Tensor",
    dtype: "torch.dtype" = None,
    sliding_window: int = 0,
) -> "torch.Tensor":
    """Exact 4D additive block-diagonal causal mask (+ optional sliding window) for zero-leak packed sequences.

    doc_ids: [B, T] integer tensor where 0 = pad token (attends only to itself to avoid NaN softmax).
    Returns: [B, 1, T, T] additive float mask (0.0 = attend, finfo.min = mask out).
    """
    dt = dtype or torch.float32
    bsz, seq_len = doc_ids.shape
    dev = doc_ids.device
    idx = torch.arange(seq_len, device=dev)
    causal = idx[None, :] <= idx[:, None]  # [T, T]
    if sliding_window and sliding_window > 0:
        causal = causal & ((idx[:, None] - idx[None, :]) < int(sliding_window))
    same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] > 0)
    allowed = same_doc & causal.unsqueeze(0)
    # Keep diagonal self-attention open on pad tokens so softmax rows never become all -inf -> NaN
    diag = torch.eye(seq_len, dtype=torch.bool, device=dev).unsqueeze(0)
    allowed = allowed | diag
    min_val = torch.finfo(dt).min
    mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=dt, device=dev)
    return mask.masked_fill(~allowed.unsqueeze(1), min_val)


def _forward_hidden(
    model: "nn.Module",
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor | None",
    spec: cpt.PyTorchModelSpec,
    first_trainable_layer: int = 0,
    neftune_alpha: float = 0.0,
    doc_ids: "torch.Tensor | None" = None,
    position_ids_override: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Universal Tier-1 forward with NEFTune noise, packed zero-leak masks & frozen-prefix bypass."""
    base = model.model
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    bsz, seq_len = input_ids.shape
    cut = max(0, min(int(first_trainable_layer), len(base.layers)))

    if position_ids_override is not None:
        position_ids = position_ids_override.to(device=input_ids.device, dtype=torch.long)
    elif attention_mask is not None and attention_mask.ndim == 2:
        full_pos = (attention_mask.to(torch.long).cumsum(-1) - 1).clamp(min=0)
        position_ids = full_pos[:, -seq_len:]
    else:
        position_ids = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

    global_pack_mask = block_causal_mask(doc_ids, dtype=torch.float32, sliding_window=0) if doc_ids is not None else None
    swa_pack_mask = (
        block_causal_mask(doc_ids, dtype=torch.float32, sliding_window=int(getattr(spec, "sliding_window", 0) or 0))
        if (doc_ids is not None and spec.dual_swa_rope) else None
    )

    with torch.no_grad():
        h_pref = base.embed_tokens(input_ids)
        if getattr(spec, "emb_scale", 1.0) != 1.0:
            h_pref = h_pref * torch.tensor(float(spec.emb_scale), dtype=h_pref.dtype, device=h_pref.device)
        if model.training and neftune_alpha and neftune_alpha > 0:
            # NEFTune: adds tiny uniform noise proportional to 1/sqrt(L * D) during training only
            mag = float(neftune_alpha) / math.sqrt(float(max(1, seq_len * h_pref.size(-1))))
            h_pref = h_pref + torch.empty_like(h_pref).uniform_(-mag, mag)
        if spec.dual_swa_rope:
            pos_global = base.rotary_emb(h_pref, position_ids)
            pos_local = base.rotary_emb_local(h_pref, position_ids)
        else:
            pos_single = base.rotary_emb(h_pref, position_ids)
        for li in range(cut):
            layer = base.layers[li]
            if spec.dual_swa_rope:
                pe = pos_local if layer.self_attn.is_sliding else pos_global
                remb = base.rotary_emb_local if layer.self_attn.is_sliding else base.rotary_emb
                lm = (swa_pack_mask if layer.self_attn.is_sliding else global_pack_mask) if doc_ids is not None else attention_mask
            else:
                pe, remb = pos_single, base.rotary_emb
                lm = global_pack_mask if doc_ids is not None else attention_mask
            h_pref = layer(h_pref, pe, position_ids, lm, None, remb)

    hidden = h_pref.detach().requires_grad_(True) if model.training else h_pref
    for li in range(cut, len(base.layers)):
        layer = base.layers[li]
        if spec.dual_swa_rope:
            pe = pos_local if layer.self_attn.is_sliding else pos_global
            remb = base.rotary_emb_local if layer.self_attn.is_sliding else base.rotary_emb
            lm = (swa_pack_mask if layer.self_attn.is_sliding else global_pack_mask) if doc_ids is not None else attention_mask
        else:
            pe, remb = pos_single, base.rotary_emb
            lm = global_pack_mask if doc_ids is not None else attention_mask
        if getattr(base, "gradient_checkpointing", False) and model.training:
            hidden = torch.utils.checkpoint.checkpoint(
                layer, hidden, pe, position_ids, lm, None, remb, use_reentrant=False
            )
        else:
            hidden = layer(hidden, pe, position_ids, lm, None, remb)
    return base.norm(hidden)


def _compute_prefix_hidden(
    model: "nn.Module",
    input_ids: list[int],
    spec: cpt.PyTorchModelSpec,
    first_trainable_layer: int,
    device: "torch.device",
) -> "torch.Tensor":
    """Run frozen layers 0..(first_trainable_layer-1) ONCE under no_grad and return [seq_len, D] float16 on CPU."""
    base = model.model
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    seq_len = x.size(1)
    position_ids = torch.arange(0, seq_len, device=device).unsqueeze(0)
    with torch.no_grad():
        h = base.embed_tokens(x)
        if getattr(spec, "emb_scale", 1.0) != 1.0:
            h = h * torch.tensor(float(spec.emb_scale), dtype=h.dtype, device=h.device)
        if spec.dual_swa_rope:
            pos_global = base.rotary_emb(h, position_ids)
            pos_local = base.rotary_emb_local(h, position_ids)
        else:
            pos_single = base.rotary_emb(h, position_ids)
        for li in range(int(first_trainable_layer)):
            layer = base.layers[li]
            if spec.dual_swa_rope:
                pe = pos_local if layer.self_attn.is_sliding else pos_global
                remb = base.rotary_emb_local if layer.self_attn.is_sliding else base.rotary_emb
            else:
                pe, remb = pos_single, base.rotary_emb
            h = layer(h, pe, position_ids, None, None, remb)
    return h[0].detach().to(device="cpu", dtype=torch.float16).contiguous()


def _forward_from_prefix(
    model: "nn.Module",
    h_pref_list: list["torch.Tensor"],
    attention_mask: "torch.Tensor | None",
    spec: cpt.PyTorchModelSpec,
    first_trainable_layer: int,
    device: "torch.device",
    neftune_alpha: float = 0.0,
    doc_ids: "torch.Tensor | None" = None,
    position_ids_override: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Resume forward pass directly from cached [seq_len, D] float16 prefix activations at layer `first_trainable_layer`."""
    base = model.model
    d_model = int(h_pref_list[0].size(1))
    if doc_ids is not None:
        # Zero-leak packed concatenation: [1, sum_len, D] with ZERO pad waste
        h_cat = torch.cat([hp.to(device=device, dtype=torch.float32) for hp in h_pref_list], dim=0)
        h_batch = h_cat.unsqueeze(0)
        bsz, max_len = 1, int(h_cat.size(0))
    else:
        bsz = len(h_pref_list)
        max_len = max(int(t.size(0)) for t in h_pref_list)
        h_batch = torch.zeros((bsz, max_len, d_model), dtype=torch.float32, device=device)
        for bi, hp in enumerate(h_pref_list):
            h_batch[bi, : hp.size(0)] = hp.to(device=device, dtype=torch.float32)

    if model.training and neftune_alpha and neftune_alpha > 0:
        # Boundary NEFTune noise scaled to layer activation RMS so it stays gentle on deep hidden states
        rms = h_batch.detach().pow(2).mean().sqrt().clamp(min=1e-4)
        mag = (float(neftune_alpha) * float(rms) * 0.25) / math.sqrt(float(max(1, max_len * d_model)))
        h_batch = h_batch + torch.empty_like(h_batch).uniform_(-mag, mag)

    if position_ids_override is not None:
        position_ids = position_ids_override.to(device=device, dtype=torch.long)
    elif attention_mask is not None:
        full_pos = (attention_mask.to(torch.long).cumsum(-1) - 1).clamp(min=0)
        position_ids = full_pos[:, -max_len:]
    else:
        position_ids = torch.arange(0, max_len, device=device).unsqueeze(0).expand(bsz, -1)

    global_pack_mask = block_causal_mask(doc_ids, dtype=torch.float32, sliding_window=0) if doc_ids is not None else None
    swa_pack_mask = (
        block_causal_mask(doc_ids, dtype=torch.float32, sliding_window=int(getattr(spec, "sliding_window", 0) or 0))
        if (doc_ids is not None and spec.dual_swa_rope) else None
    )

    if spec.dual_swa_rope:
        pos_global = base.rotary_emb(h_batch, position_ids)
        pos_local = base.rotary_emb_local(h_batch, position_ids)
    else:
        pos_single = base.rotary_emb(h_batch, position_ids)

    hidden = h_batch.detach().requires_grad_(True) if model.training else h_batch
    for li in range(int(first_trainable_layer), len(base.layers)):
        layer = base.layers[li]
        if spec.dual_swa_rope:
            pe = pos_local if layer.self_attn.is_sliding else pos_global
            remb = base.rotary_emb_local if layer.self_attn.is_sliding else base.rotary_emb
            lm = (swa_pack_mask if layer.self_attn.is_sliding else global_pack_mask) if doc_ids is not None else attention_mask
        else:
            pe, remb = pos_single, base.rotary_emb
            lm = global_pack_mask if doc_ids is not None else attention_mask
        if getattr(base, "gradient_checkpointing", False) and model.training:
            hidden = torch.utils.checkpoint.checkpoint(
                layer, hidden, pe, position_ids, lm, None, remb, use_reentrant=False
            )
        else:
            hidden = layer(hidden, pe, position_ids, lm, None, remb)
    return base.norm(hidden)


def _bucketed_micro_batches(
    items: list[tuple[Any, ...]],
    micro_batch_size: int,
    rng: np.random.Generator,
    mega_mult: int = 8,
) -> list[list[tuple[Any, ...]]]:
    """Group shuffled items into length-sorted mega-batches so padding inside micro-batches stays minimal."""
    mb = max(1, int(micro_batch_size))
    if not items:
        return []
    perm = rng.permutation(len(items))
    shuffled = [items[int(i)] for i in perm]
    if mb == 1:
        return [[it] for it in shuffled]
    mega = mb * max(1, int(mega_mult))
    batches: list[list[tuple[str, list[int], list[int]]]] = []
    for s0 in range(0, len(shuffled), mega):
        chunk = sorted(shuffled[s0: s0 + mega], key=lambda x: len(x[1]), reverse=True)
        for j in range(0, len(chunk), mb):
            batches.append(chunk[j: j + mb])
    bperm = rng.permutation(len(batches))
    return [batches[int(i)] for i in bperm]


def sparse_kl_loss(
    model: "nn.Module",
    hidden: "torch.Tensor",
    labels: "torch.Tensor",
    spec: cpt.PyTorchModelSpec,
    ref_top_idx: "torch.Tensor",
    ref_top_lp: "torch.Tensor",
) -> "torch.Tensor":
    """Exact forward KL(p_base || p_model) over top-K support + residual tail mass on supervised anchor positions."""
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_y = labels[:, 1:].reshape(-1)
    valid = shift_y != -100
    if not bool(valid.any()):
        return hidden.sum() * 0.0
    sel_h = shift_h[valid]
    n_pos = min(int(sel_h.size(0)), int(ref_top_idx.size(0)))
    sel_h = sel_h[:n_pos]
    if (
        int(spec.vocab_size) >= 32768
        and hasattr(model.lm_head, "weight")
        and not isinstance(model.lm_head, QuantizedBaseLinear)
        and model.lm_head.weight.dtype in (torch.float32, torch.bfloat16)
    ):
        return cce.cce_sparse_kl_loss(
            sel_h, model.lm_head.weight, ref_top_idx[:n_pos], ref_top_lp[:n_pos],
            bias=getattr(model.lm_head, "bias", None),
            logit_scale=float(spec.logit_scale),
            softcap=float(spec.final_logit_softcapping),
            tile_size=4096,
        )
    chunk_rows = max(1, min(n_pos, int((8 * 1024 * 1024) // max(1, int(spec.vocab_size)))))
    total_kl = sel_h.new_zeros(())
    ref_idx = ref_top_idx[:n_pos].to(sel_h.device)
    ref_lp = ref_top_lp[:n_pos].to(sel_h.device).float()
    for i0 in range(0, n_pos, chunk_rows):
        i1 = min(n_pos, i0 + chunk_rows)
        lg = model.lm_head(sel_h[i0:i1])
        if spec.logit_scale != 1.0:
            lg = lg * float(spec.logit_scale)
        if spec.final_logit_softcapping > 0:
            cap = float(spec.final_logit_softcapping)
            lg = torch.tanh(lg / cap) * cap
        cur_lp = F.log_softmax(lg.float(), dim=-1)
        cur_at_ref = cur_lp.gather(-1, ref_idx[i0:i1])
        r_lp = ref_lp[i0:i1]
        r_p = torch.exp(r_lp).clamp(min=0.0)
        # Top-K forward KL contribution
        kl_top = (r_p * (r_lp - cur_at_ref)).sum(dim=-1)
        # Residual tail mass term prevents leaking probability outside top-K into garbage tokens
        r_rest = (1.0 - r_p.sum(dim=-1)).clamp(min=1e-12)
        c_rest = (1.0 - torch.exp(cur_at_ref).sum(dim=-1)).clamp(min=1e-12)
        kl_tail = r_rest * (torch.log(r_rest) - torch.log(c_rest))
        total_kl = total_kl + (kl_top + kl_tail).sum()
    return (total_kl / float(max(1, n_pos))).clamp(min=0.0)


def _greedy_reply_ids(
    model: "nn.Module",
    spec: cpt.PyTorchModelSpec,
    tok: Any,
    meta: dict[str, Any],
    prompt_ids: list[int],
    max_new: int = 20,
    device: "torch.device | None" = None,
) -> list[int]:
    """Universal greedy decode across all Tier-1 architectures (uses KVCache when available)."""
    dev = device or torch.device("cpu")
    stop_set = set(_detect_turn_end_ids(tok, meta))
    eos_raw = getattr(tok, "eos_id", None)
    if eos_raw is not None:
        stop_set.add(int(eos_raw))
    mod_name = type(model).__module__
    mod = sys.modules.get(mod_name)
    kv_cls = getattr(mod, "KVCache", None) if mod is not None else None
    gen: list[int] = []
    cur_ids = list(prompt_ids)
    with torch.no_grad():
        if kv_cls is not None:
            kv = kv_cls(num_layers=spec.num_hidden_layers, max_cache_len=len(prompt_ids) + max_new + 4)
            x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            h = model.model(input_ids=x, past_key_values=kv)
            for _ in range(max_new):
                lg = model.lm_head(h[:, -1:, :])
                if spec.logit_scale != 1.0:
                    lg = lg * float(spec.logit_scale)
                if spec.final_logit_softcapping > 0:
                    cap = float(spec.final_logit_softcapping)
                    lg = torch.tanh(lg / cap) * cap
                nxt = int(lg[0, 0].argmax().item())
                gen.append(nxt)
                if nxt in stop_set or (hasattr(tok, "is_stop") and tok.is_stop(nxt)):
                    break
                x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                h = model.model(input_ids=x, past_key_values=kv)
        else:
            for _ in range(max_new):
                x = torch.tensor([cur_ids], dtype=torch.long, device=dev)
                h = model.model(input_ids=x)
                lg = model.lm_head(h[:, -1:, :])
                nxt = int(lg[0, 0].argmax().item())
                gen.append(nxt)
                cur_ids.append(nxt)
                if nxt in stop_set or (hasattr(tok, "is_stop") and tok.is_stop(nxt)):
                    break
    return gen


def _build_kl_anchors(
    model: "nn.Module",
    spec: cpt.PyTorchModelSpec,
    tok: Any,
    meta: dict[str, Any],
    device: "torch.device",
    mixture: dict[str, Any],
    n_anchors: int = 8,
    max_new: int = 18,
    max_seq_len: int = 128,
    top_k: int = 32,
    log=print,
    cancel=None,
) -> list[tuple[list[int], list[int], "torch.Tensor", "torch.Tensor"]]:
    """Build compact (~50 KB RAM) top-K base-model distribution anchors for anti-forgetting KL regularization."""
    import dataset_core as dsc

    was_training = model.training
    model.eval()
    raw_seqs: list[tuple[list[int], list[int]]] = []
    # Prefer user-provided anchor rows when present, topped up with universal GENERAL_ANCHOR_PROMPTS
    anchor_cats = {r["category"] for r in (mixture.get("per_source") or []) if r.get("is_anchor")}
    for ex in (mixture.get("train") or []):
        cat = getattr(ex, "category", None) or ex.get("category", "")
        if cat in anchor_cats:
            ids, lbls = encode_example(tok, meta, ex, max_seq_len)
            if ids:
                raw_seqs.append((ids, lbls))
        if len(raw_seqs) >= n_anchors:
            break

    if len(raw_seqs) < n_anchors:
        need = n_anchors - len(raw_seqs)
        # Single-pass prefill scoring on clean general pairs (18x faster than autoregressive setup!)
        for p_txt, r_txt in dsc.GENERAL_ANCHOR_PAIRS[:need]:
            if cancel is not None and cancel.is_set():
                break
            ex_a = dsc.CanonicalExample(
                ex_id="anc", source_id="anc", category="anchor", kind="qa",
                messages=[{"role": "user", "content": p_txt}, {"role": "assistant", "content": r_txt}],
            )
            ids, lbls = encode_example(tok, meta, ex_a, max_seq_len)
            if ids:
                raw_seqs.append((ids, lbls))

    anchors: list[tuple[list[int], list[int], torch.Tensor, torch.Tensor]] = []
    k_eff = min(int(top_k), int(spec.vocab_size))
    with torch.no_grad():
        for ids, lbls in raw_seqs:
            if cancel is not None and cancel.is_set():
                break
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = torch.tensor([lbls], dtype=torch.long, device=device)
            hidden = model.model(input_ids=x)
            shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
            shift_y = y[:, 1:].reshape(-1)
            valid = shift_y != -100
            if not bool(valid.any()):
                continue
            sel_h = shift_h[valid]
            chunk_rows = max(1, min(int(sel_h.size(0)), int((8 * 1024 * 1024) // max(1, int(spec.vocab_size)))))
            idx_parts, lp_parts = [], []
            for i0 in range(0, int(sel_h.size(0)), chunk_rows):
                lg = model.lm_head(sel_h[i0: i0 + chunk_rows])
                if spec.logit_scale != 1.0:
                    lg = lg * float(spec.logit_scale)
                if spec.final_logit_softcapping > 0:
                    cap = float(spec.final_logit_softcapping)
                    lg = torch.tanh(lg / cap) * cap
                lprobs = F.log_softmax(lg.float(), dim=-1)
                tlp, tidx = torch.topk(lprobs, k=k_eff, dim=-1)
                idx_parts.append(tidx.cpu())
                lp_parts.append(tlp.cpu())
            anchors.append((ids, lbls, torch.cat(idx_parts, dim=0), torch.cat(lp_parts, dim=0)))
    if was_training:
        model.train()
    if anchors:
        log(f"Built {len(anchors)} self-distilled top-{k_eff} KL anchor(s) to protect normal behavior.")
    return anchors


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
    use_rslora: bool = True            # scale = alpha / sqrt(r)
    lora_plus_ratio: float = 4.0       # lr(lora_b) = lora_plus_ratio * lr(lora_a)
    neftune_alpha: float = 5.0         # uniform embedding noise during training only (0 disables)
    use_dora: bool = False             # Weight-Decomposed LoRA (magnitude + direction)
    kl_weight: float = 0.12            # initial self-distilled top-32 KL anchor weight (0 disables)
    adaptive_kl: bool = True           # dynamically raise KL weight if KL > kl_target (locks normal style)
    kl_target: float = 0.05            # target forward KL in nats (~5% ppl drift ceiling)
    kl_max_weight: float = 0.75        # calibrated ceiling (prevents over-braking exact numeric recall)
    z_loss_weight: float = 1e-4        # vocab-invariant logit Z-loss preventing logit blow-up (0 disables)
    early_stop_loss: float = 0.15      # stop cleanly when train EMA <= threshold (only when val is empty; 0 disables)
    early_stop_patience: int = 2       # stop after N non-improving val evals (0 disables)
    prefix_cache_mb: int = 192         # float16 frozen-prefix hidden-state cache limit (0 disables)
    init_mode: str = "standard"        # "standard" | "pissa" | "milora"
    use_lora_pro: bool = False         # exact minimum-norm Sylvester tangent-space gradient alignment
    lora_pro_every: int = 1            # apply Sylvester solve every N opt steps
    rho1_keep_ratio: float = 0.55      # < 1.0 gives top-p base-surprise tokens weight 1.0, others rho1_floor
    rho1_floor: float = 0.25           # soft syntax floor preserving natural grammar on non-key tokens
    use_alpha_edit_nullspace: bool = False  # project lora_a orthogonal to everyday anchor hidden subspace
    protect_normal: bool = True        # preserve normal behavior & unrelated knowledge automatically
    qat_ste_ratio: float = 0.0         # fraction of final steps with Straight-Through quant noise (e.g. 0.25)
    use_less_coreset: bool = False     # LESS CountSketch gradient-alignment coreset filtering (ICML 2024)
    less_keep_ratio: float = 0.5       # fraction of training examples retained when use_less_coreset=True
    pack_sequences: bool = True        # zero-leak block-causal sequence packing for higher CPU M utilization
    kl_every: int = 2                  # compute KL anchor every N opt steps (Nx weight = same expected reg, 2x faster)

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
            use_rslora=bool(d.get("use_rslora", True)),
            lora_plus_ratio=max(1.0, min(16.0, float(d.get("lora_plus_ratio", 4.0)))),
            neftune_alpha=max(0.0, min(20.0, float(d.get("neftune_alpha", 5.0)))),
            use_dora=bool(d.get("use_dora", False)),
            kl_weight=max(0.0, min(5.0, float(d.get("kl_weight", 0.12)))),
            adaptive_kl=bool(d.get("adaptive_kl", True)),
            kl_target=max(0.005, min(1.0, float(d.get("kl_target", 0.05)))),
            kl_max_weight=max(0.05, min(5.0, float(d.get("kl_max_weight", 0.75)))),
            z_loss_weight=max(0.0, min(0.05, float(d.get("z_loss_weight", 1e-4)))),
            early_stop_loss=max(0.0, min(5.0, float(d.get("early_stop_loss", 0.15)))),
            early_stop_patience=max(0, min(20, int(d.get("early_stop_patience", 2)))),
            prefix_cache_mb=max(0, min(2048, int(d.get("prefix_cache_mb", 192)))),
            init_mode=str(d.get("init_mode", "standard")).lower() if str(d.get("init_mode", "standard")).lower() in ("standard", "pissa", "milora") else "standard",
            use_lora_pro=bool(d.get("use_lora_pro", False)),
            lora_pro_every=max(1, min(16, int(d.get("lora_pro_every", 1)))),
            rho1_keep_ratio=max(0.1, min(1.0, float(d.get("rho1_keep_ratio", 0.55)))),
            rho1_floor=max(0.0, min(1.0, float(d.get("rho1_floor", 0.25)))),
            use_alpha_edit_nullspace=bool(d.get("use_alpha_edit_nullspace", False)),
            protect_normal=bool(d.get("protect_normal", True)),
            qat_ste_ratio=max(0.0, min(0.8, float(d.get("qat_ste_ratio", 0.0)))),
            use_less_coreset=bool(d.get("use_less_coreset", False)),
            less_keep_ratio=max(0.1, min(1.0, float(d.get("less_keep_ratio", 0.5)))),
            pack_sequences=bool(d.get("pack_sequences", True)),
            kl_every=max(1, min(16, int(d.get("kl_every", 2)))),
        )


def _compute_rho1_weights(
    model: "nn.Module",
    spec: cpt.PyTorchModelSpec,
    train_enc: list[tuple[str, list[int], list[int]]],
    device: "torch.device",
    keep_ratio: float = 0.55,
    floor: float = 0.25,
    prefix_list: list["torch.Tensor"] | None = None,
    first_trainable_layer: int = 0,
) -> list[list[float]]:
    """Compute Rho-1 base-model surprise weights per token (soft syntax floor preserves natural phrasing)."""
    out: list[list[float]] = []
    kr = max(0.1, min(1.0, float(keep_ratio)))
    fl = max(0.0, min(1.0, float(floor)))
    with torch.no_grad():
        for idx, (_cat, ids, lbls) in enumerate(train_enc):
            w_row = [0.0] * len(lbls)
            y = torch.tensor([lbls], dtype=torch.long, device=device)
            shift_y = y[0, 1:]
            valid_pos = torch.nonzero(shift_y != -100, as_tuple=False).squeeze(-1)
            if valid_pos.numel() == 0:
                out.append(w_row)
                continue
            if prefix_list is not None:
                h = _forward_from_prefix(model, [prefix_list[idx]], None, spec, first_trainable_layer, device, neftune_alpha=0.0)
            else:
                x = torch.tensor([ids], dtype=torch.long, device=device)
                h = _forward_hidden(model, x, None, spec, first_trainable_layer=first_trainable_layer, neftune_alpha=0.0)
            sel_h = h[0, valid_pos, :].float()
            sel_y = shift_y[valid_pos]
            # Per-token NLL (chunked across vocab to stay RAM-safe on 262K vocab!)
            n_tok = int(sel_h.size(0))
            tok_nll = np.zeros(n_tok, dtype=np.float32)
            V = int(spec.vocab_size)
            if hasattr(model.lm_head, "weight") and not isinstance(model.lm_head, QuantizedBaseLinear):
                w_lm = model.lm_head.weight
                b_lm = getattr(model.lm_head, "bias", None)
                ls = float(spec.logit_scale)
                cap = float(spec.final_logit_softcapping)
                w_tgt = w_lm.index_select(0, sel_y).float()
                z_tgt = (sel_h * w_tgt).sum(dim=-1)
                if b_lm is not None:
                    z_tgt = z_tgt + b_lm.index_select(0, sel_y).float()
                if ls != 1.0:
                    z_tgt = z_tgt * ls
                if cap > 0.0:
                    z_tgt = torch.tanh(z_tgt / cap) * cap
                m = torch.full((n_tok,), -float("inf"), dtype=torch.float32, device=device)
                s = torch.zeros((n_tok,), dtype=torch.float32, device=device)
                for v0 in range(0, V, 8192):
                    v1 = min(V, v0 + 8192)
                    wt_c = w_lm[v0:v1].float() if (w_lm.dtype == torch.bfloat16 and device.type == "cpu") else w_lm[v0:v1]
                    lg = F.linear(sel_h.to(wt_c.dtype), wt_c).float()
                    if b_lm is not None:
                        lg = lg + b_lm[v0:v1].float()
                    if ls != 1.0:
                        lg = lg * ls
                    if cap > 0.0:
                        lg = torch.tanh(lg / cap) * cap
                    tm = lg.amax(dim=-1)
                    nm = torch.maximum(m, tm)
                    s = s * torch.exp(m - nm) + torch.exp(lg - nm.unsqueeze(-1)).sum(dim=-1)
                    m = nm
                tok_nll = (m + torch.log(s.clamp(min=1e-30)) - z_tgt).cpu().numpy()
            else:
                lg = model.lm_head(sel_h).float()
                tok_nll = F.cross_entropy(lg, sel_y, reduction="none").cpu().numpy()

            k_keep = max(1, int(math.ceil(kr * n_tok)))
            thr = float(np.partition(tok_nll, max(0, n_tok - k_keep))[max(0, n_tok - k_keep)])
            for pi, p_idx in enumerate(valid_pos.tolist()):
                w_row[p_idx + 1] = 1.0 if float(tok_nll[pi]) >= thr else fl
            out.append(w_row)
    return out


def _collect_and_save_act_rms(
    model: "nn.Module",
    spec: cpt.PyTorchModelSpec,
    attached: list[tuple[str, Any]],
    out_path: Path,
    train_enc: list[tuple[str, list[int], list[int]]],
    kl_anchors: list[Any],
    device: "torch.device",
    train_pref: list["torch.Tensor"] | None = None,
    kl_pref: list["torch.Tensor"] | None = None,
    first_trainable_layer: int = 0,
) -> None:
    """Capture per-input-channel activation RMS for AWQ-Merge saliency-weighted quantization (< 250 KB)."""
    if not attached:
        return
    sum_x2: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []
    for gn, mod in attached:
        def _make_hk(k_name: str):
            def _hk(_m, inp):
                if inp and inp[0] is not None:
                    xf = inp[0].detach().float().reshape(-1, inp[0].size(-1))
                    s2 = xf.pow(2).sum(dim=0).cpu()
                    sum_x2[k_name] = sum_x2[k_name] + s2 if k_name in sum_x2 else s2
                    counts[k_name] = counts.get(k_name, 0) + int(xf.size(0))
            return _hk
        hooks.append(mod.register_forward_pre_hook(_make_hk(gn)))
    try:
        model.eval()
        with torch.no_grad():
            for idx, (_cat, ids, _lbls) in enumerate(train_enc):
                if train_pref is not None and idx < len(train_pref):
                    _ = _forward_from_prefix(model, [train_pref[idx]], None, spec, first_trainable_layer, device, neftune_alpha=0.0)
                else:
                    _ = _forward_hidden(model, torch.tensor([ids], dtype=torch.long, device=device), None, spec, first_trainable_layer=first_trainable_layer, neftune_alpha=0.0)
            for k_i, a in enumerate(kl_anchors):
                a_ids = a[0]
                if kl_pref is not None and k_i < len(kl_pref):
                    _ = _forward_from_prefix(model, [kl_pref[k_i]], None, spec, first_trainable_layer, device, neftune_alpha=0.0)
                else:
                    _ = _forward_hidden(model, torch.tensor([a_ids], dtype=torch.long, device=device), None, spec, first_trainable_layer=first_trainable_layer, neftune_alpha=0.0)
        payload = {gn: torch.sqrt((sum_x2[gn] / max(1, counts[gn])).clamp(min=1e-12)).numpy().astype(np.float32) for gn in sum_x2}
        if payload:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out_path, **payload)
    finally:
        for hk in hooks:
            hk.remove()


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
                spec: cpt.PyTorchModelSpec, cancel=None,
                prefix_list: list["torch.Tensor"] | None = None,
                first_trainable_layer: int = 0) -> tuple[float | None, dict[str, float]]:
    if not encoded_val:
        return None, {}
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_n = 0
    by_cat_sum: dict[str, float] = {}
    by_cat_n: dict[str, int] = {}
    use_pref = prefix_list is not None and len(prefix_list) == len(encoded_val) and first_trainable_layer > 0
    with torch.no_grad():
        for idx, (cat, ids, lbls) in enumerate(encoded_val):
            if cancel is not None and cancel.is_set():
                break
            y = torch.tensor([lbls], dtype=torch.long, device=device)
            if use_pref:
                hidden = _forward_from_prefix(
                    model, [prefix_list[idx]], None, spec, first_trainable_layer, device, neftune_alpha=0.0
                )
            else:
                x = torch.tensor([ids], dtype=torch.long, device=device)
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


def _snapshot_lora_state(attached: list[tuple[str, QuantizedBaseLinear]]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    return {
        gn: (
            mod.lora_a.detach().cpu().numpy().copy(),  # type: ignore[union-attr]
            mod.lora_b.detach().cpu().numpy().copy(),  # type: ignore[union-attr]
            mod.dora_m.detach().cpu().numpy().copy() if getattr(mod, "dora_m", None) is not None else None,
        )
        for gn, mod in attached
    }


def _extract_eval_qa(mixture: dict[str, Any], limit: int = 8) -> list[dict[str, str]]:
    """Extract up to `limit` clean non-augmented QA pairs (val first, then train) to persist in adapter_meta.json."""
    out: list[dict[str, str]] = []
    seen_q: set[str] = set()
    for pool in (mixture.get("val") or [], mixture.get("train") or []):
        for ex in pool:
            if len(out) >= limit:
                return out
            ex_id = str(getattr(ex, "ex_id", None) or (ex.get("ex_id") if isinstance(ex, dict) else ""))
            if "_aug" in ex_id:
                continue
            msgs = getattr(ex, "messages", None) if hasattr(ex, "messages") else (ex.get("messages") if isinstance(ex, dict) else None)
            if not msgs or len(msgs) < 2:
                continue
            u_msg = next((m.get("content", "") for m in reversed(msgs[:-1]) if m.get("role") == "user"), "")
            a_msg = msgs[-1].get("content", "")
            q = str(u_msg).strip()
            a = str(a_msg).strip()
            if not q or not a or q.lower() in seen_q:
                continue
            seen_q.add(q.lower())
            out.append({"question": q, "answer": a})
    return out


def _fast_qr_svd_merge(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    b0_mat: np.ndarray | None,
    a0_mat: np.ndarray | None,
    scale: float,
    target_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(r^2 * (m + n)) QR-SVD factorization of scale * (B @ A - B0 @ A0) without dense [m, n] SVD!

    350x faster than np.linalg.svd on [1152, 6912] (17.5s -> 0.05s) and optionally preserves full rank 2r.
    """
    bf = np.asarray(b_mat, dtype=np.float64)
    af = np.asarray(a_mat, dtype=np.float64)
    sc = float(scale)
    if b0_mat is not None and a0_mat is not None:
        b_cat = np.concatenate([bf * sc, -np.asarray(b0_mat, dtype=np.float64) * sc], axis=1)  # [m, 2r]
        a_cat = np.concatenate([af, np.asarray(a0_mat, dtype=np.float64)], axis=0)             # [2r, n]
    else:
        b_cat = bf * sc
        a_cat = af
    Qb, Rb = np.linalg.qr(b_cat, mode="reduced")        # [m, k], [k, k]
    Qa, Ra = np.linalg.qr(a_cat.T, mode="reduced")      # [n, k], [k, k]
    Uc, S, Vtc = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
    k = len(S) if target_rank is None else max(1, min(int(target_rank), len(S)))
    sq = np.sqrt(np.maximum(S[:k], 0.0))
    b_out = (Qb @ Uc[:, :k]) * sq[None, :]
    a_out = ((Qa @ Vtc[:k, :].T) * sq[None, :]).T
    return b_out.astype(np.float32), a_out.astype(np.float32)


def _save_adapter_bundle(ws: str, cfg: LoraTrainConfig, spec: cpt.PyTorchModelSpec,
                         attached: list[tuple[str, QuantizedBaseLinear]],
                         best_state: dict[str, tuple],
                         history: list[dict[str, Any]],
                         mixture_meta: dict[str, Any] | None,
                         init_val_loss: float | None,
                         best_val_loss: float | None,
                         n_trainable: int,
                         elapsed_s: float,
                         eval_qa: list[dict[str, str]] | None = None,
                         keep_full_delta_rank: bool = True) -> dict[str, Any]:
    adir = adapters_dir(ws) / cfg.name
    adir.mkdir(parents=True, exist_ok=True)
    raw_scale = float(cfg.lora_alpha) / (math.sqrt(float(cfg.rank)) if cfg.use_rslora else float(cfg.rank))
    has_dora = any(len(v) >= 3 and v[2] is not None for v in best_state.values())
    has_pissa = any(getattr(m, "lora_a0", None) is not None for _gn, m in attached)
    save_scale = 1.0 if (has_dora or has_pissa) else raw_scale
    true_init_mode = str(cfg.init_mode) if has_pissa else "standard"
    arrs: dict[str, Any] = {
        "n": np.array(len(attached)),
        "rank": np.array(cfg.rank),
        "scale": np.array(save_scale, dtype=np.float32),
        "rope_gguf_interleaved": np.array(bool(spec.rope_gguf_interleaved)),
        "use_rslora": np.array(bool(cfg.use_rslora)),
        "use_dora": np.array(bool(has_dora)),
        "init_mode": np.array(true_init_mode),
    }
    tensor_names = []
    for i, (gn, mod) in enumerate(attached):
        st_tup = best_state[gn]
        a_np, b_hf_np = st_tup[0], st_tup[1]
        m_np = st_tup[2] if len(st_tup) >= 3 else None
        has_base0 = has_pissa and mod.lora_a0 is not None and mod.lora_b0 is not None
        if has_dora and m_np is not None:
            with torch.no_grad():
                W0 = mod.cache.get(gn, torch.device("cpu"), torch.float32, mod.unpermute_args, mod.fused_qkv_dims).numpy()
            delta_raw = raw_scale * (b_hf_np.astype(np.float32) @ a_np.astype(np.float32))
            if has_base0:
                b0_np = mod.lora_b0.detach().cpu().numpy().astype(np.float32)
                a0_np = mod.lora_a0.detach().cpu().numpy().astype(np.float32)
                delta_raw = delta_raw - raw_scale * (b0_np @ a0_np)
            w_eff = W0 + delta_raw
            row_n = np.maximum(np.linalg.norm(w_eff, axis=1, keepdims=True), 1e-6)
            delta_eff = (m_np[:, None].astype(np.float32) / row_n) * w_eff - W0
            # Fast randomized low-rank SVD when matrix is large (DoRA only)
            r_eff = min(int(cfg.rank), min(delta_eff.shape))
            dt_t = torch.from_numpy(delta_eff)
            U_t, sv_t, V_t = torch.svd_lowrank(dt_t, q=min(min(delta_eff.shape), r_eff + 8), niter=2)
            a_save = V_t[:, :r_eff].t().numpy().astype(np.float32)
            b_hf_save = (U_t[:, :r_eff] * sv_t[:r_eff].unsqueeze(0)).numpy().astype(np.float32)
            arrs[f"dora_m{i}"] = np.ascontiguousarray(m_np, dtype=np.float32)
        elif has_base0:
            b0_np = mod.lora_b0.detach().cpu().numpy().astype(np.float32)
            a0_np = mod.lora_a0.detach().cpu().numpy().astype(np.float32)
            tgt_r = None if keep_full_delta_rank else int(cfg.rank)
            b_hf_save, a_save = _fast_qr_svd_merge(b_hf_np, a_np, b0_np, a0_np, raw_scale, target_rank=tgt_r)
        elif has_dora:
            a_save = a_np
            b_hf_save = b_hf_np * raw_scale
        else:
            a_save = a_np
            b_hf_save = b_hf_np
        b_gguf_t = rope_permute_lora_b(gn, torch.from_numpy(np.array(b_hf_save, dtype=np.float32, copy=True)), spec)
        arrs[f"tensor{i}"] = np.array(gn)
        arrs[f"lora_a{i}"] = np.ascontiguousarray(a_save, dtype=np.float32)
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
        "scale": save_scale,
        "use_rslora": bool(cfg.use_rslora),
        "use_dora": bool(has_dora),
        "rope_gguf_interleaved": bool(spec.rope_gguf_interleaved),
        "tensors": tensor_names,
        "n_trainable": int(n_trainable),
        "disk_bytes": int(npz_path.stat().st_size),
        "config": asdict(cfg),
        "mixture": mixture_meta,
        "init_val_loss": _safe_float(init_val_loss),
        "best_val_loss": _safe_float(best_val_loss),
        "history": history,
        "eval_qa": list(eval_qa or []),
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
                qt_name = cache.ot[gn].tensor_type.name if gn in cache.ot else "F32"
                qbits = 4 if qt_name.startswith(("Q4", "IQ4", "MXFP4", "NVFP4")) else 8
                sub.attach_lora(
                    cfg.rank, cfg.lora_alpha, cfg.lora_dropout, device=device, dtype=torch.float32,
                    use_rslora=cfg.use_rslora, use_dora=cfg.use_dora, qat_bits=qbits,
                    init_mode=cfg.init_mode,
                )
                attached.append((gn, sub))

    if not attached:
        raise ValueError(
            f"No matching projections found for layers={sorted(layer_set)[:5]} modules={sorted(wanted_mods)}."
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    mode_tags = []
    if cfg.use_dora:
        mode_tags.append("DoRA")
    if cfg.use_rslora:
        mode_tags.append("rsLoRA")
    if cfg.lora_plus_ratio > 1.0:
        mode_tags.append(f"LoRA+ {cfg.lora_plus_ratio:.1f}×")
    if cfg.neftune_alpha > 0:
        mode_tags.append(f"NEFTune {cfg.neftune_alpha:.1f}")
    log(f"Attached {'/'.join(mode_tags) or 'LoRA'} rank={cfg.rank} alpha={cfg.lora_alpha} to {len(attached)} matrices ({n_trainable:,} trainable params).")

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

    # LoRA+ asymmetric LR: B learns faster than A (Hayou et al., ICML 2024)
    params_a, params_b, params_m = [], [], []
    for _gn, sub in attached:
        if sub.lora_a is not None:
            params_a.append(sub.lora_a)
        if sub.lora_b is not None:
            params_b.append(sub.lora_b)
        if getattr(sub, "dora_m", None) is not None:
            params_m.append(sub.dora_m)
    ratio_b = max(1.0, float(cfg.lora_plus_ratio))
    param_groups = [
        {"params": params_a, "lr": cfg.learning_rate, "lr_mult": 1.0, "weight_decay": cfg.weight_decay},
        {"params": params_b, "lr": cfg.learning_rate * ratio_b, "lr_mult": ratio_b, "weight_decay": 0.0},
    ]
    if params_m:
        param_groups.append({"params": params_m, "lr": cfg.learning_rate * 0.25, "lr_mult": 0.25, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups, foreach=True)
    rng = np.random.default_rng(cfg.seed)
    # Zero-leak packing auto-bumps short micro-batches up to 4 (capped at grad_accum_steps) so 4xM tiled GEMMs stay saturated
    eff_mb = int(cfg.micro_batch_size)
    if cfg.pack_sequences and eff_mb == 1 and cfg.grad_accum_steps >= 2 and len(train_enc) >= 8:
        avg_len = sum(len(x[1]) for x in train_enc) / max(1, len(train_enc))
        if avg_len <= min(160, cfg.max_seq_len // 2):
            eff_mb = min(4, int(cfg.grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(len(train_enc) / max(1, cfg.grad_accum_steps)))
    total_opt_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(total_opt_steps * cfg.warmup_ratio)))

    def lr_at(step: int) -> float:
        if step <= warmup_steps:
            return cfg.learning_rate * (step / warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_opt_steps - warmup_steps))
        return cfg.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    first_trainable_layer = min(int(gn.split(".")[1]) for gn, _m in attached if gn.startswith("blk.")) if any(gn.startswith("blk.") for gn, _m in attached) else 0
    prev_threads = torch.get_num_threads()
    if device.type == "cpu":
        torch.set_num_threads(max(4, min(12, (os.cpu_count() or 4) // 2)))

    # Self-distilled top-32 KL anchor (built before step 1 while LoRA B=0)
    kl_anchors = []
    if cfg.protect_normal and cfg.kl_weight > 0:
        kl_anchors = _build_kl_anchors(
            model, spec, tok, meta, device, mixture,
            n_anchors=min(12, max(6, len(train_enc) // 3)),
            max_new=18, max_seq_len=min(128, cfg.max_seq_len),
            top_k=32, log=log, cancel=cancel,
        )

    # Pre-compute frozen prefix activations ONCE in float16, then evict frozen layer weights from RAM
    total_pref_tokens = (
        sum(len(x[1]) for x in train_enc)
        + sum(len(x[1]) for x in val_enc)
        + sum(len(a[0]) for a in kl_anchors)
    )
    est_pref_bytes = total_pref_tokens * int(spec.hidden_size) * 2
    use_prefix_cache = (
        first_trainable_layer > 0
        and cfg.prefix_cache_mb > 0
        and (cfg.epochs > 1 or bool(kl_anchors))
        and est_pref_bytes <= int(cfg.prefix_cache_mb) * 1024 * 1024
    )
    train_pref: list[torch.Tensor] = []
    val_pref: list[torch.Tensor] = []
    kl_pref: list[torch.Tensor] = []
    if use_prefix_cache:
        model.eval()
        for _cat, ids, _lbls in train_enc:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            train_pref.append(_compute_prefix_hidden(model, ids, spec, first_trainable_layer, device))
        for _cat, ids, _lbls in val_enc:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            val_pref.append(_compute_prefix_hidden(model, ids, spec, first_trainable_layer, device))
        for a_ids, _a_lbls, _a_idx, _a_lp in kl_anchors:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            kl_pref.append(_compute_prefix_hidden(model, a_ids, spec, first_trainable_layer, device))
        evicted = cache.evict_prefix_layers(first_trainable_layer)
        gc.collect()
        if evicted > 0:
            log(f"Cached frozen layers 0–{first_trainable_layer - 1} once ({est_pref_bytes / (1024 * 1024):.1f} MB fp16); evicted {evicted} prefix tensor(s) from RAM.")
        else:
            log(f"Cached frozen layers 0–{first_trainable_layer - 1} once ({est_pref_bytes / (1024 * 1024):.1f} MB fp16); zero FP32 prefix cache used (native zero-dequant active).")

    # Optional LESS gradient-alignment coreset selection (Xia et al., ICML 2024)
    if cfg.use_less_coreset and len(train_enc) >= 8 and cfg.less_keep_ratio < 0.999:
        import select_core as _slc
        _val_ref = val_enc[: min(8, len(val_enc))] if val_enc else train_enc[: min(4, len(train_enc))]
        _lora_params_all = [p for _, m in attached for p in (m.lora_a, m.lora_b) if p is not None and p.requires_grad]
        if _lora_params_all:
            def _less_grad_fn(item_idx: int) -> torch.Tensor:
                _cat_l, ids_l, lbls_l = train_enc[item_idx] if item_idx >= 0 else _val_ref[-item_idx - 1]
                model.zero_grad(set_to_none=True)
                y_l = torch.tensor([lbls_l], dtype=torch.long, device=device)
                if use_prefix_cache and item_idx >= 0:
                    h_l = _forward_from_prefix(model, [train_pref[item_idx]], None, spec, first_trainable_layer, device, neftune_alpha=0.0)
                elif use_prefix_cache and item_idx < 0 and val_enc:
                    h_l = _forward_from_prefix(model, [val_pref[-item_idx - 1]], None, spec, first_trainable_layer, device, neftune_alpha=0.0)
                else:
                    x_l = torch.tensor([ids_l], dtype=torch.long, device=device)
                    h_l = _forward_hidden(model, x_l, None, spec, first_trainable_layer=first_trainable_layer, neftune_alpha=0.0)
                loss_l, _, _ = masked_lm_head_loss(model, h_l, y_l, spec)
                if torch.isfinite(loss_l):
                    loss_l.backward()
                g_flat = torch.cat([
                    (p.grad.detach().float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device))
                    for p in _lora_params_all
                ])
                model.zero_grad(set_to_none=True)
                return g_flat

            keep_k = max(4, int(math.ceil(len(train_enc) * float(cfg.less_keep_ratio))))
            cand_ids = list(range(len(train_enc)))
            ref_ids = [-(j + 1) for j in range(len(_val_ref))]
            sel_idx, _less_scores = _slc.less_select_coreset(_less_grad_fn, cand_ids, ref_ids, top_k=keep_k, proj_dim=512, seed=cfg.seed)
            sel_sorted = sorted(set(sel_idx))
            train_enc = [train_enc[i] for i in sel_sorted]
            if use_prefix_cache:
                train_pref = [train_pref[i] for i in sel_sorted]
            log(f"LESS coreset selected {len(train_enc)}/{len(cand_ids)} highest-influence training examples.")

    train_tok_weights: list[list[float]] | None = None
    if cfg.rho1_keep_ratio < 0.999 and train_enc:
        model.eval()
        train_tok_weights = _compute_rho1_weights(
            model, spec, train_enc, device,
            keep_ratio=cfg.rho1_keep_ratio, floor=cfg.rho1_floor,
            prefix_list=(train_pref if use_prefix_cache else None),
            first_trainable_layer=first_trainable_layer,
        )
        log(f"Rho-1 soft token weights active (keep={cfg.rho1_keep_ratio:.2f}, floor={cfg.rho1_floor:.2f}).")

    ae_bank = None
    if cfg.use_alpha_edit_nullspace and kl_anchors:
        import alpha_edit as _ae
        ae_bank = _ae.NullSpaceBank(ws, sketch_rank=min(128, max(16, int(spec.hidden_size) // 16)))
        hooks_ae = []
        ae_buf: dict[str, list[np.ndarray]] = {}
        for gn_ae, mod_ae in attached:
            def _mk_hook(name_k: str):
                def _hk(_m, inp):
                    if inp and inp[0] is not None:
                        x_d = inp[0].detach().float().reshape(-1, inp[0].size(-1)).cpu().numpy()
                        ae_buf.setdefault(name_k, []).append(x_d)
                return _hk
            hooks_ae.append(mod_ae.register_forward_pre_hook(_mk_hook(gn_ae)))
        try:
            model.eval()
            with torch.no_grad():
                for k_i, (a_ids, _a_lbls, _a_idx, _a_lp) in enumerate(kl_anchors[:8]):
                    if use_prefix_cache:
                        _ = _forward_from_prefix(model, [kl_pref[k_i]], None, spec, first_trainable_layer, device, neftune_alpha=0.0)
                    else:
                        ax = torch.tensor([a_ids], dtype=torch.long, device=device)
                        _ = _forward_hidden(model, ax, None, spec, first_trainable_layer=first_trainable_layer, neftune_alpha=0.0)
            for gn_ae, chunks in ae_buf.items():
                if chunks:
                    K0 = np.concatenate(chunks, axis=0).T  # [d_in, N]
                    ae_bank.update(gn_ae, K0, persist=True)
            # Bug B1 fix: project BOTH lora_a0 AND lora_a once before step 1 so step-0 delta == 0 AND leak == 0!
            _ae.project_lora_init_nullspace(attached, ae_bank)
            log(f"AlphaEdit anchor null-space built & init projected for {len(ae_buf)} matrix/matrices.")
        finally:
            for hk in hooks_ae:
                hk.remove()
            ae_buf.clear()

    # Baseline val loss before step 1 (reuses val_pref when cached)
    init_val_loss, init_val_cats = _eval_split(
        model, val_enc, device, spec, cancel=cancel,
        prefix_list=(val_pref if use_prefix_cache else None),
        first_trainable_layer=first_trainable_layer,
    )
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

    train_indexed = [(cat, ids, lbls, idx) for idx, (cat, ids, lbls) in enumerate(train_enc)]
    model.train()
    opt_step = 0
    total_tokens = 0
    train_t0 = time.time()
    last_train_loss: float | None = None
    eff_kl_weight = float(cfg.kl_weight)
    ema_train_loss: float | None = None
    low_loss_streak = 0
    no_improve_evals = 0
    stopped_early = False
    qat_start_step = max(1, int(round(total_opt_steps * (1.0 - float(cfg.qat_ste_ratio))))) if cfg.qat_ste_ratio > 0 else total_opt_steps + 1

    eval_qa_auto = _extract_eval_qa(mixture, limit=8)

    def _save_final(aborted: bool = False) -> dict[str, Any]:
        return _save_adapter_bundle(
            ws, cfg, spec, attached, best_state, history,
            {"per_source": mixture.get("per_source", []), "total_train": len(train_enc), "total_val": len(val_enc)},
            init_val_loss, best_val_loss, n_trainable, time.time() - t0,
            eval_qa=eval_qa_auto,
        )

    try:
        for epoch in range(cfg.epochs):
            if stopped_early:
                break
            epoch_batches = _bucketed_micro_batches(train_indexed, eff_mb, rng)
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_count = 0
            for b_idx, batch in enumerate(epoch_batches):
                if cancel is not None and cancel.is_set():
                    log("Training stopped by user — saving best checkpoint so far.")
                    _save_final(aborted=True)
                    raise tc.Stopped("Stopped")
                # Activate QAT-STE quant-grid polish on final fraction of steps
                ste_on = (opt_step + 1) >= qat_start_step
                for _gn, mod_q in attached:
                    mod_q.qat_ste_active = ste_on
                bsz_ex = len(batch)
                use_pack = bool(cfg.pack_sequences) and bsz_ex > 1
                if use_pack:
                    pack_ids: list[int] = []
                    pack_lbls: list[int] = []
                    pack_docs: list[int] = []
                    pack_pos: list[int] = []
                    pack_wts: list[float] = []
                    for bi, (_cat, ids, lbls, tidx) in enumerate(batch):
                        pack_ids.extend(ids)
                        # Always mask doc's first label to -100 so previous doc's final token never predicts next doc's start
                        dl = list(lbls)
                        if dl:
                            dl[0] = -100
                        pack_lbls.extend(dl)
                        pack_docs.extend([bi + 1] * len(ids))
                        pack_pos.extend(range(len(ids)))
                        if train_tok_weights is not None:
                            pack_wts.extend(train_tok_weights[tidx])
                        total_tokens += len(ids)
                    y = torch.tensor([pack_lbls], dtype=torch.long, device=device)
                    w_tok = torch.tensor([pack_wts], dtype=torch.float32, device=device) if train_tok_weights is not None else None
                    doc_t = torch.tensor([pack_docs], dtype=torch.long, device=device)
                    pos_t = torch.tensor([pack_pos], dtype=torch.long, device=device)
                    if use_prefix_cache:
                        b_prefs = [train_pref[b[3]] for b in batch]
                        hidden = _forward_from_prefix(
                            model, b_prefs, None, spec, first_trainable_layer, device,
                            neftune_alpha=cfg.neftune_alpha, doc_ids=doc_t, position_ids_override=pos_t,
                        )
                    else:
                        x = torch.tensor([pack_ids], dtype=torch.long, device=device)
                        hidden = _forward_hidden(
                            model, x, None, spec, first_trainable_layer=first_trainable_layer,
                            neftune_alpha=cfg.neftune_alpha, doc_ids=doc_t, position_ids_override=pos_t,
                        )
                else:
                    max_len = max(len(b[1]) for b in batch)
                    pad_id = 0
                    inp_rows, lbl_rows, mask_rows, wt_rows = [], [], [], []
                    for _cat, ids, lbls, tidx in batch:
                        pad = max_len - len(ids)
                        inp_rows.append(ids + [pad_id] * pad)
                        lbl_rows.append(lbls + [-100] * pad)
                        mask_rows.append([1] * len(ids) + [0] * pad)
                        if train_tok_weights is not None:
                            wt_rows.append(train_tok_weights[tidx] + [0.0] * pad)
                        total_tokens += len(ids)
                    y = torch.tensor(lbl_rows, dtype=torch.long, device=device)
                    w_tok = torch.tensor(wt_rows, dtype=torch.float32, device=device) if train_tok_weights is not None else None
                    attn_m = torch.tensor(mask_rows, dtype=torch.long, device=device) if bsz_ex > 1 else None
                    if use_prefix_cache:
                        b_prefs = [train_pref[b[3]] for b in batch]
                        hidden = _forward_from_prefix(
                            model, b_prefs, attn_m, spec, first_trainable_layer, device, neftune_alpha=cfg.neftune_alpha
                        )
                    else:
                        x = torch.tensor(inp_rows, dtype=torch.long, device=device)
                        hidden = _forward_hidden(model, x, attn_m, spec, first_trainable_layer=first_trainable_layer, neftune_alpha=cfg.neftune_alpha)
                loss, _, _ = masked_lm_head_loss(model, hidden, y, spec, z_loss_weight=cfg.z_loss_weight, token_weights=w_tok)
                loss_val = float(loss.item())
                if math.isfinite(loss_val):
                    (loss * (float(bsz_ex) / float(cfg.grad_accum_steps))).backward()
                    accum_loss += loss_val * float(bsz_ex)
                    accum_count += bsz_ex
                else:
                    log("Warning: skipped non-finite loss micro-batch.")

                is_step_boundary = (accum_count >= cfg.grad_accum_steps) or (b_idx + 1 >= len(epoch_batches))
                if is_step_boundary and accum_count > 0:
                    opt_step += 1
                    kl_val = None
                    kl_stride = max(1, int(cfg.kl_every))
                    do_kl = bool(kl_anchors) and eff_kl_weight > 0 and (((opt_step - 1) % kl_stride == 0) or opt_step == total_opt_steps)
                    if do_kl:
                        k_i = (opt_step - 1) % len(kl_anchors)
                        a_ids, a_lbls, a_idx, a_lp = kl_anchors[k_i]
                        ay = torch.tensor([a_lbls], dtype=torch.long, device=device)
                        if use_prefix_cache:
                            ah = _forward_from_prefix(
                                model, [kl_pref[k_i]], None, spec, first_trainable_layer, device, neftune_alpha=0.0
                            )
                        else:
                            ax = torch.tensor([a_ids], dtype=torch.long, device=device)
                            ah = _forward_hidden(model, ax, None, spec, first_trainable_layer=first_trainable_layer, neftune_alpha=0.0)
                        kl_t = sparse_kl_loss(model, ah, ay, spec, a_idx, a_lp)
                        kl_val = float(kl_t.item())
                        if math.isfinite(kl_val) and kl_val > 0:
                            (eff_kl_weight * float(kl_stride) * kl_t).backward()
                        if cfg.adaptive_kl and math.isfinite(kl_val):
                            if kl_val > cfg.kl_target:
                                eff_kl_weight = min(float(cfg.kl_max_weight), eff_kl_weight * 1.25)
                            elif kl_val < 0.5 * cfg.kl_target:
                                eff_kl_weight = max(0.02, eff_kl_weight * 0.90)
                    if cfg.use_lora_pro and ((opt_step - 1) % max(1, int(cfg.lora_pro_every)) == 0):
                        apply_lora_pro_grads(attached)
                    cur_lr = lr_at(opt_step)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))
                    torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
                    opt.step()
                    if ae_bank is not None:
                        import alpha_edit as _ae
                        _ae.project_lora_a_nullspace(attached, ae_bank)
                    opt.zero_grad(set_to_none=True)

                    step_loss = accum_loss / float(accum_count)
                    last_train_loss = step_loss
                    ema_train_loss = step_loss if ema_train_loss is None else (0.6 * step_loss + 0.4 * ema_train_loss)
                    accum_loss = 0.0
                    accum_count = 0

                    val_loss = None
                    val_cats: dict[str, float] = {}
                    should_eval = (opt_step % cfg.eval_every_steps == 0) or (opt_step == total_opt_steps)
                    if val_enc and should_eval:
                        val_loss, val_cats = _eval_split(
                            model, val_enc, device, spec, cancel=cancel,
                            prefix_list=(val_pref if use_prefix_cache else None),
                            first_trainable_layer=first_trainable_layer,
                        )
                        if val_loss is not None:
                            if best_val_loss is None or val_loss <= best_val_loss * 0.999:
                                best_val_loss = val_loss
                                best_state = _snapshot_lora_state(attached)
                                no_improve_evals = 0
                            else:
                                no_improve_evals += 1
                                if cfg.early_stop_patience > 0 and no_improve_evals >= cfg.early_stop_patience and opt_step >= warmup_steps + 2:
                                    log(f"Early stop at step {opt_step}: validation loss plateaued for {no_improve_evals} eval(s) (best {best_val_loss:.4f}).")
                                    stopped_early = True
                    elif not val_enc:
                        best_state = _snapshot_lora_state(attached)
                        if cfg.early_stop_loss > 0 and opt_step >= max(4, warmup_steps + 2) and ema_train_loss <= cfg.early_stop_loss:
                            low_loss_streak += 1
                            if low_loss_streak >= 2:
                                log(f"Early stop at step {opt_step}: train EMA {ema_train_loss:.4f} <= {cfg.early_stop_loss:.4f} (preventing overfitting).")
                                stopped_early = True
                        else:
                            low_loss_streak = 0

                    elapsed = max(1e-3, time.time() - train_t0)
                    tok_s = total_tokens / elapsed
                    eta_s = (elapsed / max(1, opt_step)) * max(0, total_opt_steps - opt_step)
                    epoch_frac = epoch + min(1.0, (b_idx + 1) / max(1, len(epoch_batches)))
                    rec = {
                        "kind": "train_step",
                        "step": opt_step,
                        "total_steps": total_opt_steps,
                        "epoch": round(epoch_frac, 3),
                        "train_loss": _safe_float(round(step_loss, 4)),
                        "kl_loss": _safe_float(round(kl_val, 4)) if kl_val is not None else None,
                        "eff_kl_weight": _safe_float(round(eff_kl_weight, 4)),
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
                    if opt_step == 1 or opt_step % 5 == 0 or val_loss is not None or stopped_early:
                        vs = f" | val {val_loss:.4f}" if val_loss is not None else ""
                        log(f"  step {opt_step}/{total_opt_steps} | loss {step_loss:.4f}{vs} | lr {cur_lr:.2e} | {tok_s:.0f} tok/s")
                    if stopped_early:
                        break

        # Keep final snapshot if no val split reduced loss
        if best_val_loss is not None and init_val_loss is not None and best_val_loss == init_val_loss and not val_enc:
            best_state = _snapshot_lora_state(attached)
        # Capture empirical activation RMS for AWQ-Merge saliency-weighted quantization
        try:
            _collect_and_save_act_rms(
                model, spec, attached,
                adapters_dir(ws) / cfg.name / "act_rms.npz",
                train_enc[:24], kl_anchors[:8], device,
                train_pref=(train_pref if use_prefix_cache else None),
                kl_pref=(kl_pref if use_prefix_cache else None),
                first_trainable_layer=first_trainable_layer,
            )
        except Exception:
            pass
        saved_meta = _save_final(aborted=False)
        saved_meta["final_train_loss"] = _safe_float(round(last_train_loss, 4)) if last_train_loss is not None else None
        saved_meta["stopped_early"] = bool(stopped_early)
        saved_meta["final_kl_weight"] = _safe_float(round(eff_kl_weight, 4))
        saved_meta["prefix_cached"] = bool(use_prefix_cache)
        (adapters_dir(ws) / cfg.name / "adapter_meta.json").write_text(
            json.dumps(saved_meta, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        log(f"Saved adapter '{cfg.name}' ({saved_meta['disk_bytes'] / 1024:.1f} KB) in {saved_meta['elapsed_s']}s.")
        return saved_meta
    finally:
        if device.type == "cpu":
            torch.set_num_threads(prev_threads)
        train_pref.clear()
        val_pref.clear()
        kl_pref.clear()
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
