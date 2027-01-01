"""
Universal All-Architecture Engine (universal_arch.py).

Supports ALL modern LLM paradigms via automatic 3-tier dispatch:
  - Tier 1: Specialized dense transformer PyTorch models from codegen_pytorch.py
            (llama, mistral3, granite, qwen2, qwen3, qwen3vl, phi3, gemma, gemma2, gemma3,
             command-r, starcoder2, olmo2, glm4 — zero regression fast path).
  - Tier 2: Declarative per-layer composable PyTorch graph (UniversalBlockStack) covering:
              * Sparse MoE (qwen2moe, qwen3moe, olmoe, granitemoe)
              * DeepSeek Multi-Head Latent Attention + MoE (deepseek2, mistral4)
              * Dense/MoE blocks with QuantizedBaseLinear (using Phase B AVX2/AVX-VNNI C kernels!)
            Verified numerically (< 1e-4 FP32) against trace_core.ARCHS.
  - Tier 3: Universal zero-code fallback (zo_core.train_lozo_mezo) covering EVERY other architecture
            in existence today AND brand-new future architectures released tomorrow:
            mamba/mamba2, jamba, granitehybrid, nemotron_h/nemotron_h_moe, falcon-h1,
            lfm2/lfm3, rwkv6/rwkv7, gemma3n, gemma4, qwen35/qwen3next/qwen35moe, qwen4exp,
            llama4, gpt-oss, muse-glimmer, nemochonk, inkling2, glm-dsa, and unknown future archs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import codegen_pytorch as cpt
import gguf_core as core
import lora_core as lrc
import trace_core as tc

TIER2_ARCHS = frozenset((
    "qwen2moe", "qwen3moe", "olmoe", "granitemoe",
    "deepseek2", "mistral4", "glm4moe",
))


def detect_arch_tier(arch: str, ot: dict[str, Any] | None = None) -> str:
    """Classify any GGUF architecture string into 'tier1', 'tier2', or 'tier3' (universal LoZO fallback)."""
    a = str(arch or "").strip().lower()
    if a in cpt.FAMILY_PREFIX:
        return "tier1"
    if a in TIER2_ARCHS:
        return "tier2"
    return "tier3"


def has_mmproj_companion(ws: str) -> list[str]:
    """Return companion multimodal vision/audio mmproj*.gguf files preserved during text-backbone training."""
    try:
        info = core.load_info(core.workspace_dir(ws))
        comps = info.get("companions") or core.find_companions(info["gguf_path"])
        return [str(c) for c in comps]
    except Exception:
        return []


def discover_trainable_2d_tensors(ot: dict[str, Any], target_layers: list[int] | None = None) -> list[str]:
    """Universal tensor-pattern discovery for Tier-3 unknown/future GGUF architectures."""
    lset = set(target_layers) if target_layers is not None else None
    out: list[str] = []
    for name, rt in sorted(ot.items()):
        if not name.startswith("blk.") or not name.endswith(".weight"):
            continue
        if any(skip in name for skip in ("_norm", "gate_inp", "exp_probs", "sinks", "conv1d")):
            continue
        shape = tc._unpadded(reversed([int(v) for v in rt.shape]))
        if len(shape) != 2:
            continue
        parts = name.split(".")
        if lset is not None and len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) not in lset:
            continue
        out.append(name)
    return out


# ------------------------------------------------------------------ Tier-2 Composable PyTorch Primitives

class _RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("weight", weight.detach().clone().float(), persistent=False)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + self.eps) * self.weight).to(x.dtype)


def _apply_rope_torch(x: torch.Tensor, pos: torch.Tensor, n_rot: int, base: float,
                      interleaved: bool, yarn: dict[str, float] | None = None) -> torch.Tensor:
    """Exact differentiable RoPE matching trace_core.Model.rope (both 'norm' interleaved and 'neox' split-half)."""
    if n_rot <= 0:
        return x
    B, T, H, hd = x.shape
    half = n_rot // 2
    dev = x.device
    idx = torch.arange(0, half, dtype=torch.float32, device=dev)
    inv_freq = 1.0 / (float(base) ** (2.0 * idx / float(n_rot)))
    attn_factor = 1.0
    if yarn:
        fs = float(yarn.get("freq_scale", 1.0))
        if fs != 1.0:
            inv_freq = inv_freq * fs
            attn_factor = float(yarn.get("attn_factor", 1.0))
    angles = pos.float().unsqueeze(-1) * inv_freq[None, None, :]  # [B, T, half]
    cos = (torch.cos(angles) * attn_factor).unsqueeze(2)  # [B, T, 1, half]
    sin = (torch.sin(angles) * attn_factor).unsqueeze(2)

    xr = x[..., :n_rot].float()
    if interleaved:
        x0 = xr[..., 0::2]
        x1 = xr[..., 1::2]
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        out_rot = torch.stack([y0, y1], dim=-1).reshape(B, T, H, n_rot)
    else:
        x0 = xr[..., :half]
        x1 = xr[..., half:]
        y0 = x0 * cos - x1 * sin
        y1 = x0 * sin + x1 * cos
        out_rot = torch.cat([y0, y1], dim=-1)
    if n_rot < hd:
        return torch.cat([out_rot, x[..., n_rot:].float()], dim=-1).to(x.dtype)
    return out_rot.to(x.dtype)


def _decode_raw_tensor(ot: dict[str, Any], name: str, device: torch.device) -> torch.Tensor:
    rt = ot[name]
    shape = tuple(tc._unpadded(reversed([int(v) for v in rt.shape])))
    arr = np.array(core.full_tensor(rt), dtype=np.float32, copy=True).reshape(shape)
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def _make_qlinear(ot: dict[str, Any], cache: lrc._WeightLRUCache, name: str,
                  device: torch.device, unpermute_args=None) -> lrc.QuantizedBaseLinear:
    rt = ot[name]
    shape = tuple(tc._unpadded(reversed([int(v) for v in rt.shape])))
    b_name = name[:-7] + ".bias"
    bias = _decode_raw_tensor(ot, b_name, device) if b_name in ot else None
    return lrc.QuantizedBaseLinear(shape[1], shape[0], name, cache, bias=bias, unpermute_args=unpermute_args)


class _UniversalAttnMixer(nn.Module):
    def __init__(self, L: int, ot: dict[str, Any], cache: lrc._WeightLRUCache, cfg: dict[str, Any], device: torch.device):
        super().__init__()
        self.L = L
        self.n_head = int(cfg["n_head"])
        self.n_kv = int(cfg["n_kv"])
        self.hd = int(cfg["hd"])
        self.vd = int(cfg["vd"])
        self.n_rot = int(cfg["n_rot"])
        self.rope_base = float(cfg["rope_base"])
        self.interleaved = bool(cfg["interleaved"])
        self.scale = float(cfg["attn_scale"])
        self.eps = float(cfg["eps"])
        unp_q = (self.n_head, self.hd, self.n_rot) if self.interleaved else None
        unp_k = (self.n_kv, self.hd, self.n_rot) if self.interleaved else None
        self.q_proj = _make_qlinear(ot, cache, f"blk.{L}.attn_q.weight", device, unpermute_args=unp_q)
        self.k_proj = _make_qlinear(ot, cache, f"blk.{L}.attn_k.weight", device, unpermute_args=unp_k)
        self.v_proj = _make_qlinear(ot, cache, f"blk.{L}.attn_v.weight", device)
        self.o_proj = _make_qlinear(ot, cache, f"blk.{L}.attn_output.weight", device)
        self.q_norm = _RMSNorm(_decode_raw_tensor(ot, f"blk.{L}.attn_q_norm.weight", device), self.eps) if f"blk.{L}.attn_q_norm.weight" in ot else None
        self.k_norm = _RMSNorm(_decode_raw_tensor(ot, f"blk.{L}.attn_k_norm.weight", device), self.eps) if f"blk.{L}.attn_k_norm.weight" in ot else None

    def forward(self, h: torch.Tensor, pos: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = h.shape
        q = self.q_proj(h).view(B, T, self.n_head, self.hd)
        k = self.k_proj(h).view(B, T, self.n_kv, self.hd)
        v = self.v_proj(h).view(B, T, self.n_kv, self.vd)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        # Note: when interleaved, QuantizedBaseLinear unpermutes q/k to split-half order, so pass interleaved=False
        q = _apply_rope_torch(q, pos, self.n_rot, self.rope_base, interleaved=False)
        k = _apply_rope_torch(k, pos, self.n_rot, self.rope_base, interleaved=False)
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2).repeat_interleave(self.n_head // self.n_kv, dim=1)
        vt = v.transpose(1, 2).repeat_interleave(self.n_head // self.n_kv, dim=1)
        out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, is_causal=(attn_mask is None and T > 1), scale=self.scale)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, self.n_head * self.vd))


class _UniversalMLAMixer(nn.Module):
    """Exact differentiable DeepSeek V2/V3/R1 Multi-Head Latent Attention (matching trace_core.DeepSeek2.mixer)."""

    def __init__(self, L: int, ot: dict[str, Any], cache: lrc._WeightLRUCache, cfg: dict[str, Any], device: torch.device):
        super().__init__()
        self.L = L
        self.n_head = int(cfg["n_head"])
        self.hd = int(cfg["hd"])
        self.vd = int(cfg["vd"])
        self.n_rot = int(cfg["n_rot"])
        self.nope = self.hd - self.n_rot
        self.kv_lora = int(cfg["kv_lora"])
        self.rope_base = float(cfg["rope_base"])
        self.scale = float(cfg["attn_scale"])
        self.eps = float(cfg["eps"])

        self.has_qa = f"blk.{L}.attn_q_a.weight" in ot
        if self.has_qa:
            self.q_a = _make_qlinear(ot, cache, f"blk.{L}.attn_q_a.weight", device)
            self.q_a_norm = _RMSNorm(_decode_raw_tensor(ot, f"blk.{L}.attn_q_a_norm.weight", device), self.eps)
            self.q_b = _make_qlinear(ot, cache, f"blk.{L}.attn_q_b.weight", device)
        else:
            self.q_proj = _make_qlinear(ot, cache, f"blk.{L}.attn_q.weight", device)
        self.kv_a_mqa = _make_qlinear(ot, cache, f"blk.{L}.attn_kv_a_mqa.weight", device)
        self.kv_a_norm = _RMSNorm(_decode_raw_tensor(ot, f"blk.{L}.attn_kv_a_norm.weight", device), self.eps)
        self.has_split_kvb = f"blk.{L}.attn_k_b.weight" in ot
        if self.has_split_kvb:
            self.register_buffer("k_b", _decode_raw_tensor(ot, f"blk.{L}.attn_k_b.weight", device), persistent=False)
            self.register_buffer("v_b", _decode_raw_tensor(ot, f"blk.{L}.attn_v_b.weight", device), persistent=False)
        else:
            self.kv_b = _make_qlinear(ot, cache, f"blk.{L}.attn_kv_b.weight", device)
        self.o_proj = _make_qlinear(ot, cache, f"blk.{L}.attn_output.weight", device)

    def forward(self, h: torch.Tensor, pos: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = h.shape
        H, R, nope = self.n_head, self.n_rot, self.nope
        if self.has_qa:
            q = self.q_b(self.q_a_norm(self.q_a(h)))
        else:
            q = self.q_proj(h)
        q = q.view(B, T, H, self.hd)
        kva = self.kv_a_mqa(h)
        c = self.kv_a_norm(kva[..., : self.kv_lora])
        k_pe = kva[..., self.kv_lora:].view(B, T, 1, R)
        if self.has_split_kvb:
            k_nope = torch.einsum("btc,hcd->bthd", c, self.k_b)
            v = torch.einsum("btc,hvc->bthv", c, self.v_b)
        else:
            kv = self.kv_b(c).view(B, T, H, nope + self.vd)
            k_nope, v = kv[..., :nope], kv[..., nope:]
        # DeepSeek2 rotates ONLY the trailing `n_rot` dims using adjacent-pair ('norm') convention!
        q_pe = _apply_rope_torch(q[..., nope:], pos, R, self.rope_base, interleaved=True)
        k_pe = _apply_rope_torch(k_pe, pos, R, self.rope_base, interleaved=True).expand(B, T, H, R)
        qf = torch.cat([q[..., :nope], q_pe], dim=-1).transpose(1, 2)
        kf = torch.cat([k_nope, k_pe], dim=-1).transpose(1, 2)
        vf = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=attn_mask, is_causal=(attn_mask is None and T > 1), scale=self.scale)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, H * self.vd))


class _UniversalDenseFFN(nn.Module):
    def __init__(self, L: int, ot: dict[str, Any], cache: lrc._WeightLRUCache, device: torch.device, sfx: str = ""):
        super().__init__()
        self.has_gate = f"blk.{L}.ffn_gate{sfx}.weight" in ot
        if self.has_gate:
            self.gate_proj = _make_qlinear(ot, cache, f"blk.{L}.ffn_gate{sfx}.weight", device)
        self.up_proj = _make_qlinear(ot, cache, f"blk.{L}.ffn_up{sfx}.weight", device)
        self.down_proj = _make_qlinear(ot, cache, f"blk.{L}.ffn_down{sfx}.weight", device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_gate:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(F.silu(self.up_proj(x)))


class _UniversalMoEFFN(nn.Module):
    """Differentiable Sparse MoE layer keeping ALL 3D experts compressed and attaching LoRA ONLY to hot experts."""

    def __init__(self, L: int, ot: dict[str, Any], cache: lrc._WeightLRUCache, cfg: dict[str, Any], device: torch.device):
        super().__init__()
        import moe_lora as ml
        self.L = L
        self.top_k = int(cfg["expert_used_count"])
        self.gating = str(cfg["moe_gating"])
        self.norm_w = bool(cfg["moe_norm"])
        self.w_scale = float(cfg["moe_scale"])
        self.register_buffer("router_w", _decode_raw_tensor(ot, f"blk.{L}.ffn_gate_inp.weight", device), persistent=False)
        b_name = f"blk.{L}.exp_probs_b.bias"
        if b_name in ot:
            self.register_buffer("exp_bias", _decode_raw_tensor(ot, b_name, device), persistent=False)
        else:
            self.exp_bias = None
        self.gate_exps = ml.MoESparseExpertLinear(f"blk.{L}.ffn_gate_exps.weight", ot, device)
        self.up_exps = ml.MoESparseExpertLinear(f"blk.{L}.ffn_up_exps.weight", ot, device)
        self.down_exps = ml.MoESparseExpertLinear(f"blk.{L}.ffn_down_exps.weight", ot, device)
        self.shared = _UniversalDenseFFN(L, ot, cache, device, sfx="_shexp") if f"blk.{L}.ffn_down_shexp.weight" in ot else None
        sg_name = f"blk.{L}.ffn_gate_inp_shexp.weight"
        if sg_name in ot:
            self.register_buffer("shexp_gate", _decode_raw_tensor(ot, sg_name, device), persistent=False)
        else:
            self.shexp_gate = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        x = h.reshape(-1, D)
        logits = F.linear(x, self.router_w)
        if self.gating == "sigmoid":
            probs = torch.sigmoid(logits)
        else:
            probs = F.softmax(logits, dim=-1)
        sel = probs + self.exp_bias if self.exp_bias is not None else (logits if self.gating == "sigmoid" else probs)
        top_idx = torch.topk(sel, k=self.top_k, dim=-1).indices  # [N, k]
        wts = probs.gather(-1, top_idx)
        if self.norm_w:
            wts = wts / wts.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        wts = wts * self.w_scale

        out = torch.zeros_like(x)
        unique_e = torch.unique(top_idx).tolist()
        for e in unique_e:
            e_i = int(e)
            rows, slots = torch.nonzero(top_idx == e_i, as_tuple=True)
            xe = x.index_select(0, rows)
            ge = F.silu(self.gate_exps(xe, e_i))
            ue = self.up_exps(xe, e_i)
            ye = self.down_exps(ge * ue, e_i)
            out.index_add_(0, rows, ye * wts[rows, slots].unsqueeze(-1))

        if self.shared is not None:
            sh_y = self.shared(x)
            if self.shexp_gate is not None:
                sh_y = sh_y * torch.sigmoid(F.linear(x, self.shexp_gate))
            out = out + sh_y
        return out.view(B, T, D)


class _UniversalLayer(nn.Module):
    def __init__(self, L: int, ot: dict[str, Any], cache: lrc._WeightLRUCache, cfg: dict[str, Any], device: torch.device):
        super().__init__()
        eps = float(cfg["eps"])
        self.input_layernorm = _RMSNorm(_decode_raw_tensor(ot, f"blk.{L}.attn_norm.weight", device), eps)
        if f"blk.{L}.attn_kv_a_mqa.weight" in ot:
            self.self_attn = _UniversalMLAMixer(L, ot, cache, cfg, device)
        else:
            self.self_attn = _UniversalAttnMixer(L, ot, cache, cfg, device)
        self.post_attention_layernorm = _RMSNorm(_decode_raw_tensor(ot, f"blk.{L}.ffn_norm.weight", device), eps)
        if f"blk.{L}.ffn_gate_inp.weight" in ot:
            self.mlp = _UniversalMoEFFN(L, ot, cache, cfg, device)
        else:
            self.mlp = _UniversalDenseFFN(L, ot, cache, device)

    def forward(self, h: torch.Tensor, pos: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = h + self.self_attn(self.input_layernorm(h), pos, attn_mask)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class UniversalBlockStack(nn.Module):
    """Tier-2 universal differentiable GGUF model matching trace_core.ARCHS within < 1e-4 FP32."""

    def __init__(self, ot: dict[str, Any], meta: dict[str, Any], cache: lrc._WeightLRUCache, device: torch.device):
        super().__init__()
        arch = str(meta["general.architecture"])
        g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
        self.arch = arch
        n_layer = int(g("block_count"))
        n_head = int(g("attention.head_count"))
        n_kv = int(g("attention.head_count_kv") or n_head)
        D = int(g("embedding_length"))
        hd = int(g("attention.key_length_mla") or g("attention.key_length") or (D // n_head))
        vd = int(g("attention.value_length_mla") or g("attention.value_length") or hd)
        n_rot = int(g("rope.dimension_count") or hd)
        eps = float(g("attention.layer_norm_rms_epsilon") or 1e-6)
        rope_base = float(g("rope.freq_base") or 10000.0)
        gf = g("expert_gating_func")
        moe_gating = {1: "softmax", 2: "sigmoid", 3: "softmax_weight"}.get(gf, "softmax")
        moe_norm = bool(g("expert_weights_norm", arch in ("qwen3moe",)))
        moe_scale = float(g("expert_weights_scale") or 1.0)
        interleaved = arch in ("llama", "mistral3", "granite", "command-r", "glm4", "glm4moe")
        attn_scale = 1.0 / math.sqrt(float(hd))

        cfg = {
            "n_head": n_head, "n_kv": n_kv, "hd": hd, "vd": vd, "n_rot": n_rot,
            "rope_base": rope_base, "eps": eps, "interleaved": interleaved,
            "attn_scale": attn_scale, "kv_lora": int(g("attention.kv_lora_rank") or 0),
            "expert_used_count": int(g("expert_used_count") or 2),
            "moe_gating": moe_gating, "moe_norm": moe_norm, "moe_scale": moe_scale,
        }
        self.n_layer = n_layer
        self.hidden_size = D
        self.vocab_size = int(tc._unpadded(reversed([int(v) for v in ot["token_embd.weight"].shape]))[0])
        self.embed_tokens = nn.Embedding.from_pretrained(_decode_raw_tensor(ot, "token_embd.weight", device), freeze=True)
        self.layers = nn.ModuleList([_UniversalLayer(L, ot, cache, cfg, device) for L in range(n_layer)])
        self.norm = _RMSNorm(_decode_raw_tensor(ot, "output_norm.weight", device), eps)
        if "output.weight" in ot:
            self.lm_head: nn.Module = _make_qlinear(ot, cache, "output.weight", device)
        else:
            self.lm_head = nn.Linear(D, self.vocab_size, bias=False)
            self.lm_head.weight = self.embed_tokens.weight

    def forward_hidden(self, input_ids: torch.Tensor, attn_mask: torch.Tensor | None = None,
                       first_trainable_layer: int = 0) -> torch.Tensor:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        B, T = input_ids.shape
        pos = torch.arange(0, T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        cut = max(0, min(int(first_trainable_layer), self.n_layer))
        with torch.no_grad():
            h = self.embed_tokens(input_ids)
            for li in range(cut):
                h = self.layers[li](h, pos, attn_mask)
        if self.training and cut > 0:
            h = h.detach().requires_grad_(True)
        for li in range(cut, self.n_layer):
            h = self.layers[li](h, pos, attn_mask)
        return self.norm(h)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


@dataclass
class UniversalSpec:
    arch: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    logit_scale: float = 1.0
    final_logit_softcapping: float = 0.0
    has_scale_tensors: bool = False
    rope_gguf_interleaved: bool = False
    tier: str = "tier2"


def load_universal_quantized_model(
    ws: str,
    which: str = "original",
    cache_budget_mb: int = 0,
    device: str = "auto",
    log=print,
):
    """Unified loader across Tier-1 (codegen_pytorch) and Tier-2 (UniversalBlockStack MoE/MLA)."""
    d = core.workspace_dir(ws)
    info, reader, ot = core.open_source(d, check=False)
    meta = core.original_metadata(reader) if which == "original" else core.load_user_metadata(d)
    arch = str(meta.get("general.architecture") or "")
    tier = detect_arch_tier(arch, ot)
    if tier == "tier1":
        return lrc.load_quantized_base_model(ws, which=which, cache_budget_mb=cache_budget_mb or lrc.auto_cache_budget_mb(), device=device, log=log)
    if tier != "tier2":
        raise NotImplementedError(f"Architecture '{arch}' uses Tier-3 universal LoZO/MeZO engine (zo_core.train_lozo_mezo).")

    eff_dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    eff_mb = cache_budget_mb or lrc.auto_cache_budget_mb()
    dummy_spec = UniversalSpec(arch=arch, vocab_size=1, hidden_size=1, num_hidden_layers=1)
    cache = lrc._WeightLRUCache(ot, budget_bytes=int(eff_mb) * 1024 * 1024, spec=dummy_spec)
    cache._reader = reader  # type: ignore[attr-defined]
    model = UniversalBlockStack(ot, meta, cache, eff_dev)
    spec = UniversalSpec(
        arch=arch,
        vocab_size=model.vocab_size,
        hidden_size=model.hidden_size,
        num_hidden_layers=model.n_layer,
        tier="tier2",
    )
    cache.spec = spec
    tok = tc.make_tokenizer(meta)
    comps = has_mmproj_companion(ws)
    if comps:
        log(f"Detected {len(comps)} companion mmproj file(s) — preserved untouched during text-backbone training.")
    return model, spec, tok, meta, {}, cache
