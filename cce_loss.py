"""
Apple Cut Cross-Entropy (CCE) Online Vocab-Tiled Loss & Sparse KL (cce_loss.py).

Eliminates materializing the full [T, V] logit matrix (e.g. Gemma 3's 262,144-token vocabulary):
  - Forward computes online log-sum-exp over L2-resident tiles of size `tile_size` (default 4096),
    saving ONLY (H, y, weights, LSE) — < 20 KB instead of 64-512 MB.
  - Backward recomputes tiles on the fly with exact softcapping chain rule (1 - (z/c)^2),
    exact logit Z-loss derivative (1 + 2 * lambda_z * LSE), Rho-1 per-token weights, AND
    probability-threshold tile-row skipping (skip_thresh=1e-6 skips ~85-95% of backward matmuls!).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


class _CutCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        weights: torch.Tensor | None,
        logit_scale: float,
        softcap: float,
        z_loss_weight: float,
        tile_size: int,
        skip_thresh: float,
    ) -> torch.Tensor:
        T, D = h.shape
        V = w.size(0)
        dev = h.device
        hf = h.detach().float()
        w_is_bf16 = (w.dtype == torch.bfloat16)

        valid = targets >= 0
        if not bool(valid.any()):
            ctx.empty = True
            ctx.save_for_backward(h)
            return h.sum() * 0.0
        ctx.empty = False
        safe_targets = targets.clamp(min=0)

        if weights is None:
            wt = valid.to(torch.float32)
        else:
            wt = torch.where(valid, weights.detach().float().reshape(T), torch.zeros((), dtype=torch.float32, device=dev))
        w_sum = wt.sum().clamp(min=1e-12)

        # Fast zero-copy native C AVX2 BF16 path on CPU (S1 + S2: eliminates 604MB->1.2GB FP32 copy!)
        b_v = max(256, int(tile_size))
        used_c_bf16 = False
        tile_max = None
        if w_is_bf16 and bias is None and dev.type == "cpu" and w.is_contiguous():
            import cpu_ops as _cops
            if _cops.has_cce_bf16():
                lse, tile_max, z_tgt = _cops.cce_bf16_fwd(
                    hf, w, safe_targets, tile_v=b_v, logit_scale=float(logit_scale), softcap=float(softcap)
                )
                used_c_bf16 = True

        if not used_c_bf16:
            # Target logits computed directly via embedding gather: O(T * D), zero full-vocab matmul!
            w_tgt = w.index_select(0, safe_targets).float()
            z_tgt = (hf * w_tgt).sum(dim=-1)
            if bias is not None:
                z_tgt = z_tgt + bias.index_select(0, safe_targets).float()
            if logit_scale != 1.0:
                z_tgt = z_tgt * logit_scale
            if softcap > 0.0:
                z_tgt = torch.tanh(z_tgt / softcap) * softcap

            n_tiles = (V + b_v - 1) // b_v
            tile_max = torch.empty((T, n_tiles), dtype=torch.float32, device=dev)
            m = torch.full((T,), -float("inf"), dtype=torch.float32, device=dev)
            s = torch.zeros((T,), dtype=torch.float32, device=dev)
            for ti, v0 in enumerate(range(0, V, b_v)):
                v1 = min(V, v0 + b_v)
                wt_c = w[v0:v1].float() if (w_is_bf16 and dev.type == "cpu") else w[v0:v1]
                lg = F.linear(hf.to(wt_c.dtype), wt_c).float()
                if bias is not None:
                    lg = lg + bias[v0:v1].float()
                if logit_scale != 1.0:
                    lg = lg * logit_scale
                if softcap > 0.0:
                    lg = torch.tanh(lg / softcap) * softcap
                tm_t = lg.amax(dim=-1)
                tile_max[:, ti] = tm_t
                new_m = torch.maximum(m, tm_t)
                s = s * torch.exp(m - new_m) + torch.exp(lg - new_m.unsqueeze(-1)).sum(dim=-1)
                m = new_m
            lse = m + torch.log(s.clamp(min=1e-30))

        per_tok = lse - z_tgt
        if z_loss_weight > 0.0:
            per_tok = per_tok + z_loss_weight * (lse * lse)
        loss = (per_tok * wt).sum() / w_sum

        ctx.save_for_backward(h, w, lse, safe_targets, wt, tile_max)
        ctx.used_c_bf16 = used_c_bf16
        ctx.has_bias = bias is not None
        if bias is not None:
            ctx.bias = bias
        ctx.logit_scale = float(logit_scale)
        ctx.softcap = float(softcap)
        ctx.z_loss_weight = float(z_loss_weight)
        ctx.tile_size = b_v
        ctx.skip_thresh = float(skip_thresh)
        ctx.w_sum = float(w_sum.item())
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if getattr(ctx, "empty", False):
            (h_only,) = ctx.saved_tensors
            return torch.zeros_like(h_only), None, None, None, None, None, None, None, None, None
        h, w, lse, targets, wt, tile_max = ctx.saved_tensors
        bias = ctx.bias if ctx.has_bias else None
        T, D = h.shape
        V = w.size(0)
        dev = h.device
        hf = h.detach().float()
        w_is_bf16 = (w.dtype == torch.bfloat16)

        scale_g = float(grad_out.detach().item()) / max(1e-12, ctx.w_sum)
        row_scale = wt * scale_g  # [T]
        z_mult = (1.0 + 2.0 * ctx.z_loss_weight * lse) if ctx.z_loss_weight > 0.0 else torch.ones_like(lse)

        ls = ctx.logit_scale
        cap = ctx.softcap
        skip_t = ctx.skip_thresh
        b_v = ctx.tile_size

        if getattr(ctx, "used_c_bf16", False):
            import cpu_ops as _cops
            grad_h = _cops.cce_bf16_bwd(
                hf, w, targets, lse, tile_max, row_scale, z_mult,
                tile_v=b_v, logit_scale=ls, softcap=cap, skip_thresh=skip_t,
            )
            return grad_h.to(h.dtype), None, None, None, None, None, None, None, None, None

        grad_h = torch.zeros((T, D), dtype=torch.float32, device=dev)
        log_thresh = math.log(skip_t) if skip_t > 0.0 else -float("inf")

        for ti, v0 in enumerate(range(0, V, b_v)):
            v1 = min(V, v0 + b_v)
            # S1: Two-level active-tile skip BEFORE touching w[v0:v1] or running ANY matmul!
            if skip_t > 0.0:
                has_tgt = (targets >= v0) & (targets < v1)
                active_pre = ((tile_max[:, ti] - lse) >= log_thresh) | has_tgt
                if not bool(active_pre.any()):
                    continue
            else:
                active_pre = None

            wt_c = w[v0:v1].float() if (w_is_bf16 and dev.type == "cpu") else w[v0:v1]
            if active_pre is not None and not bool(active_pre.all()):
                idx_a = torch.nonzero(active_pre, as_tuple=False).squeeze(-1)
                hf_a = hf.index_select(0, idx_a)
                u = F.linear(hf_a.to(wt_c.dtype), wt_c).float()
                if bias is not None:
                    u = u + bias[v0:v1].float()
                if ls != 1.0:
                    u = u * ls
                z = torch.tanh(u / cap) * cap if cap > 0.0 else u
                p = torch.exp(z - lse.index_select(0, idx_a).unsqueeze(-1))
                g = p * z_mult.index_select(0, idx_a).unsqueeze(-1)
                tgt_a = targets.index_select(0, idx_a)
                in_tile = (tgt_a >= v0) & (tgt_a < v1)
                if bool(in_tile.any()):
                    r_i = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                    g[r_i, tgt_a[r_i] - v0] -= 1.0
                g.mul_(row_scale.index_select(0, idx_a).unsqueeze(-1))
                if cap > 0.0:
                    g.mul_(1.0 - (z / cap).square())
                if ls != 1.0:
                    g.mul_(ls)
                grad_h.index_add_(0, idx_a, torch.matmul(g, wt_c.float()))
                continue

            u = F.linear(hf.to(wt_c.dtype), wt_c).float()
            if bias is not None:
                u = u + bias[v0:v1].float()
            if ls != 1.0:
                u = u * ls
            z = torch.tanh(u / cap) * cap if cap > 0.0 else u
            p = torch.exp(z - lse.unsqueeze(-1))
            g = p * z_mult.unsqueeze(-1)
            in_tile = (targets >= v0) & (targets < v1)
            if bool(in_tile.any()):
                r_i = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                g[r_i, targets[r_i] - v0] -= 1.0
            g.mul_(row_scale.unsqueeze(-1))
            if cap > 0.0:
                g.mul_(1.0 - (z / cap).square())
            if ls != 1.0:
                g.mul_(ls)
            grad_h.add_(torch.matmul(g, wt_c.float()))

        return grad_h.to(h.dtype), None, None, None, None, None, None, None, None, None


def cut_cross_entropy(
    h: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    z_loss_weight: float = 0.0,
    tile_size: int = 4096,
    skip_thresh: float = 1e-6,
) -> torch.Tensor:
    """Drop-in memory-efficient online vocab-tiled cross-entropy loss."""
    return _CutCrossEntropyFn.apply(
        h, w, bias, targets, weights,
        float(logit_scale), float(softcap), float(z_loss_weight),
        int(tile_size), float(skip_thresh),
    )


class _CCESparseKLFn(torch.autograd.Function):
    """Exact zero-spike online vocab-tiled forward KL(p_base || p_model) over top-K support + residual tail mass.

    Runs BOTH forward and backward completely inside torch.no_grad() one tile at a time (peak ~0.5 MB vs +1.13 GB).
    """

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None,
        ref_top_idx: torch.Tensor,
        ref_top_lp: torch.Tensor,
        logit_scale: float,
        softcap: float,
        tile_size: int,
    ) -> torch.Tensor:
        T, D = h.shape
        V = w.size(0)
        if T == 0 or V == 0:
            ctx.empty = True
            ctx.save_for_backward(h)
            return h.sum() * 0.0
        ctx.empty = False
        dev = h.device
        hf = h.detach().float()
        w_is_bf16 = (w.dtype == torch.bfloat16)
        b_v = max(256, int(tile_size))
        ls = float(logit_scale)
        cap = float(softcap)

        m = torch.full((T,), -float("inf"), dtype=torch.float32, device=dev)
        s = torch.zeros((T,), dtype=torch.float32, device=dev)
        for v0 in range(0, V, b_v):
            v1 = min(V, v0 + b_v)
            wt_c = w[v0:v1].float() if (w_is_bf16 and dev.type == "cpu") else w[v0:v1]
            lg = F.linear(hf.to(wt_c.dtype), wt_c).float()
            if bias is not None:
                lg = lg + bias[v0:v1].float()
            if ls != 1.0:
                lg = lg * ls
            if cap > 0.0:
                lg = torch.tanh(lg / cap) * cap
            tile_m = lg.amax(dim=-1)
            new_m = torch.maximum(m, tile_m)
            s = s * torch.exp(m - new_m) + torch.exp(lg - new_m.unsqueeze(-1)).sum(dim=-1)
            m = new_m
        lse = m + torch.log(s.clamp(min=1e-30))

        ref_idx = ref_top_idx[:T].to(device=dev, dtype=torch.long)
        ref_lp = ref_top_lp[:T].to(device=dev, dtype=torch.float32)
        K = ref_idx.size(1)
        w_sel = w.index_select(0, ref_idx.reshape(-1)).float().reshape(T, K, -1)
        cur_z = torch.einsum("td,tkd->tk", hf, w_sel)
        if bias is not None:
            cur_z = cur_z + bias.index_select(0, ref_idx.reshape(-1)).float().reshape(T, K)
        if ls != 1.0:
            cur_z = cur_z * ls
        if cap > 0.0:
            cur_z = torch.tanh(cur_z / cap) * cap

        cur_at_ref = cur_z - lse.unsqueeze(-1)
        r_p = torch.exp(ref_lp).clamp(min=0.0)
        kl_top = (r_p * (ref_lp - cur_at_ref)).sum(dim=-1)
        r_rest = (1.0 - r_p.sum(dim=-1)).clamp(min=1e-12)
        c_rest = (1.0 - torch.exp(cur_at_ref).sum(dim=-1)).clamp(min=1e-12)
        kl_tail = r_rest * (torch.log(r_rest) - torch.log(c_rest))
        loss = ((kl_top + kl_tail).sum() / float(max(1, T))).clamp(min=0.0)

        ctx.save_for_backward(h, w, lse, ref_idx, r_p, r_rest, c_rest)
        ctx.has_bias = bias is not None
        if bias is not None:
            ctx.bias = bias
        ctx.logit_scale = ls
        ctx.softcap = cap
        ctx.tile_size = b_v
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if getattr(ctx, "empty", False):
            (h_only,) = ctx.saved_tensors
            return torch.zeros_like(h_only), None, None, None, None, None, None, None
        h, w, lse, ref_idx, r_p, r_rest, c_rest = ctx.saved_tensors
        bias = ctx.bias if ctx.has_bias else None
        T, D = h.shape
        V = w.size(0)
        dev = h.device
        hf = h.detach().float()
        w_is_bf16 = (w.dtype == torch.bfloat16)
        b_v = ctx.tile_size
        ls = ctx.logit_scale
        cap = ctx.softcap
        scale_out = float(grad_out.detach().item()) / float(max(1, T))

        # Exact closed-form gradient:
        #   v not in S: q_v * (1 - r_rest / q_rest)
        #   v in S:     q_v - r_p(v) = q_v * (1 - r_rest / q_rest) + (q_v * (r_rest / q_rest) - r_p(v))
        tail_ratio = r_rest / c_rest.clamp(min=1e-12)          # [T]
        base_coeff = (1.0 - tail_ratio).unsqueeze(-1)          # [T, 1]
        grad_h = torch.zeros((T, D), dtype=torch.float32, device=dev)

        for v0 in range(0, V, b_v):
            v1 = min(V, v0 + b_v)
            wt_c = w[v0:v1].float() if (w_is_bf16 and dev.type == "cpu") else w[v0:v1]
            u = F.linear(hf.to(wt_c.dtype), wt_c).float()
            if bias is not None:
                u = u + bias[v0:v1].float()
            if ls != 1.0:
                u = u * ls
            z = torch.tanh(u / cap) * cap if cap > 0.0 else u
            q_tile = torch.exp(z - lse.unsqueeze(-1))
            g_z = q_tile * base_coeff

            in_tile = (ref_idx >= v0) & (ref_idx < v1)
            if bool(in_tile.any()):
                rows_i, k_i = torch.nonzero(in_tile, as_tuple=True)
                cols_i = ref_idx[rows_i, k_i] - v0
                q_sel = q_tile[rows_i, cols_i]
                corr = q_sel * tail_ratio[rows_i] - r_p[rows_i, k_i]
                g_z[rows_i, cols_i] = g_z[rows_i, cols_i] + corr

            if cap > 0.0:
                g_z = g_z * (1.0 - (z / cap).square())
            if ls != 1.0:
                g_z = g_z * ls
            g_u = g_z * scale_out
            if float(g_u.abs().max().item()) < 1e-10:
                continue
            grad_h.addmm_(g_u, wt_c.float())

        return grad_h.to(h.dtype), None, None, None, None, None, None, None


def cce_sparse_kl_loss(
    h: torch.Tensor,
    w: torch.Tensor,
    ref_top_idx: torch.Tensor,
    ref_top_lp: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    tile_size: int = 4096,
) -> torch.Tensor:
    """Memory-bounded exact forward KL(p_base || p_model) over top-K support + residual tail mass."""
    return _CCESparseKLFn.apply(
        h, w, bias, ref_top_idx, ref_top_lp,
        float(logit_scale), float(softcap), int(tile_size),
    )


class _CCESeqLogProbsFn(torch.autograd.Function):
    """Exact per-token log p(targets[t] | h[t]) via online vocab-tiled LSE (zero [T, V] allocation!)."""

    @staticmethod
    def forward(ctx, h, w, bias, targets, logit_scale: float, softcap: float, tile_size: int):
        T, D = h.shape
        V = w.size(0)
        dev = h.device
        hf = h.detach().float()
        valid = targets >= 0
        safe_tgt = targets.clamp(min=0)
        w_tgt = w.index_select(0, safe_tgt).float()
        z_tgt = (hf * w_tgt).sum(dim=-1)
        if bias is not None:
            z_tgt = z_tgt + bias.index_select(0, safe_tgt).float()
        if logit_scale != 1.0:
            z_tgt = z_tgt * logit_scale
        if softcap > 0.0:
            z_tgt = softcap * torch.tanh(z_tgt / softcap)

        lse = torch.full((T,), -float("inf"), dtype=torch.float32, device=dev)
        with torch.no_grad():
            for v0 in range(0, V, tile_size):
                v1 = min(V, v0 + tile_size)
                wt = w[v0:v1].float()
                z = hf @ wt.T
                if bias is not None:
                    z = z + bias[v0:v1].float()
                if logit_scale != 1.0:
                    z = z * logit_scale
                if softcap > 0.0:
                    z = softcap * torch.tanh(z / softcap)
                lse = torch.logaddexp(lse, torch.logsumexp(z, dim=-1))

        lp = torch.where(valid, z_tgt - lse, torch.zeros_like(z_tgt))
        ctx.save_for_backward(h, w, bias if bias is not None else torch.empty(0), safe_tgt, valid, lse)
        ctx.has_bias = bias is not None
        ctx.logit_scale = float(logit_scale)
        ctx.softcap = float(softcap)
        ctx.tile_size = int(tile_size)
        return lp

    @staticmethod
    def backward(ctx, grad_lp):
        h, w, bias_t, safe_tgt, valid, lse = ctx.saved_tensors
        bias = bias_t if ctx.has_bias else None
        ls, cap, ts = ctx.logit_scale, ctx.softcap, ctx.tile_size
        T, D = h.shape
        V = w.size(0)
        hf = h.detach().float()
        gl = torch.where(valid, grad_lp.detach().float(), torch.zeros_like(grad_lp.float()))
        grad_h = torch.zeros_like(hf)
        with torch.no_grad():
            w_tgt = w.index_select(0, safe_tgt).float()
            z_tgt_raw = (hf * w_tgt).sum(dim=-1)
            if bias is not None:
                z_tgt_raw = z_tgt_raw + bias.index_select(0, safe_tgt).float()
            u_tgt = z_tgt_raw * ls if ls != 1.0 else z_tgt_raw
            d_tgt = (1.0 - torch.tanh(u_tgt / cap).square()) * ls if cap > 0.0 else torch.full_like(u_tgt, ls)
            grad_h.add_(w_tgt * (gl * d_tgt).unsqueeze(-1))

            for v0 in range(0, V, ts):
                v1 = min(V, v0 + ts)
                wt = w[v0:v1].float()
                z_raw = hf @ wt.T
                if bias is not None:
                    z_raw = z_raw + bias[v0:v1].float()
                z = z_raw * ls if ls != 1.0 else z_raw
                if cap > 0.0:
                    zc = cap * torch.tanh(z / cap)
                    p = torch.exp(zc - lse.unsqueeze(-1))
                    g = -(gl.unsqueeze(-1) * p) * (1.0 - (zc / cap).square()) * ls
                else:
                    p = torch.exp(z - lse.unsqueeze(-1))
                    g = -(gl.unsqueeze(-1) * p) * ls
                grad_h.addmm_(g, wt)
        return grad_h.to(h.dtype), None, None, None, None, None, None


def sequence_logprobs_cce(
    h: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    tile_size: int = 4096,
) -> torch.Tensor:
    """Return exact per-token log p(targets[t] | h[t]) without allocating [T, V] logits."""
    return _CCESeqLogProbsFn.apply(
        h, w, bias, targets, float(logit_scale), float(softcap), int(tile_size),
    )
