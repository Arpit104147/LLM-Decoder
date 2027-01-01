"""
Data Intelligence Engine: Rho-1 Selective Token Masking & LESS Gradient Coreset Selection (select_core.py).

  1. Rho-1 (Lin et al., NeurIPS 2024): Keeps only the highest-value/excess-loss tokens per sequence
     (masking trivially predictable filler tokens like 'The', 'is', punctuation), cutting wasted gradient
     steps and reducing style drift.
  2. LESS (Xia et al., ICML 2024): Projects candidate example gradients through a deterministic
     Johnson-Lindenstrauss Rademacher sketch (proj_dim=4096 -> 16 KB/example), optionally preconditions
     with Adam second-moment estimates, and ranks candidates by cosine alignment to target validation
     gradients.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def rho1_token_weights(
    per_tok_loss: torch.Tensor,
    ref_loss: torch.Tensor | None = None,
    keep_ratio: float = 0.6,
    min_loss_floor: float = 0.05,
) -> torch.Tensor:
    """Compute binary Rho-1 selective loss mask [T] keeping the top `keep_ratio` excess-loss tokens."""
    t_len = int(per_tok_loss.numel())
    if t_len == 0 or keep_ratio >= 1.0:
        return torch.ones_like(per_tok_loss, dtype=torch.float32)
    kr = max(0.05, min(1.0, float(keep_ratio)))
    scores = (per_tok_loss.detach().float() - ref_loss.detach().float()) if ref_loss is not None else per_tok_loss.detach().float()
    k = max(1, int(math.ceil(t_len * kr)))
    top_idx = torch.topk(scores, k=k).indices
    mask = torch.zeros_like(per_tok_loss, dtype=torch.float32)
    mask[top_idx] = 1.0
    if min_loss_floor > 0.0 and ref_loss is None:
        above = (per_tok_loss.detach().float() >= float(min_loss_floor)).float()
        if bool((mask * above).sum().item() > 0):
            mask = mask * above
    return mask


def _rademacher_sketch(vec: torch.Tensor, proj_dim: int, seed: int = 1337) -> torch.Tensor:
    """Memory-bounded deterministic Johnson-Lindenstrauss Rademacher projection R^(P) -> R^(proj_dim)."""
    flat = vec.detach().float().reshape(-1)
    p = int(flat.numel())
    d = max(16, int(proj_dim))
    if p == 0:
        return torch.zeros(d, dtype=torch.float32)
    # Chunked streaming sketch (never materializes [proj_dim, P] matrix!)
    out = torch.zeros(d, dtype=torch.float32, device=flat.device)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    chunk = 16384
    inv_s = 1.0 / math.sqrt(float(d))
    for i0 in range(0, p, chunk):
        i1 = min(p, i0 + chunk)
        c_len = i1 - i0
        # Map each parameter index into a bucket + random sign (CountSketch, 100% O(P) time & O(d) RAM!)
        buckets = torch.randint(0, d, (c_len,), generator=g)
        signs = (torch.randint(0, 2, (c_len,), generator=g) * 2 - 1).float()
        if flat.device.type != "cpu":
            buckets = buckets.to(flat.device)
            signs = signs.to(flat.device)
        out.index_add_(0, buckets, flat[i0:i1] * signs)
    return out * inv_s


def less_select_coreset(
    grad_fn,
    candidates: list[Any],
    val_examples: list[Any],
    top_k: int,
    proj_dim: int = 2048,
    adam_v: torch.Tensor | None = None,
    seed: int = 1337,
) -> tuple[list[int], list[float]]:
    """Select the top-k candidate indices maximally aligned with target validation gradient (LESS, ICML 2024).

    grad_fn(example) -> 1D flat torch.Tensor gradient (e.g., LoRA parameter gradients).
    Returns: (selected_indices_descending, all_scores)
    """
    if not candidates or not val_examples:
        return list(range(min(int(top_k), len(candidates)))), [0.0] * len(candidates)

    eps = 1e-8
    val_sum = torch.zeros(int(proj_dim), dtype=torch.float32)
    for vex in val_examples:
        gv = grad_fn(vex).detach().float().cpu()
        if adam_v is not None and adam_v.numel() == gv.numel():
            gv = gv / (adam_v.detach().float().cpu().sqrt() + eps)
        val_sum = val_sum + _rademacher_sketch(gv, proj_dim=proj_dim, seed=seed)
    g_val = val_sum / float(len(val_examples))
    val_norm = float(torch.linalg.norm(g_val).item()) + eps

    scores: list[float] = []
    for cex in candidates:
        gc = grad_fn(cex).detach().float().cpu()
        if adam_v is not None and adam_v.numel() == gc.numel():
            gc = gc / (adam_v.detach().float().cpu().sqrt() + eps)
        sc = _rademacher_sketch(gc, proj_dim=proj_dim, seed=seed)
        c_norm = float(torch.linalg.norm(sc).item()) + eps
        scores.append(float(torch.dot(sc, g_val).item() / (c_norm * val_norm)))

    order = np.argsort(-np.asarray(scores, dtype=np.float64)).tolist()
    k = max(1, min(int(top_k), len(candidates)))
    return [int(i) for i in order[:k]], scores
