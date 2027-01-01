"""
Researcher-Grade Diagnostics & Reproducible Experiment Card Generator (research_core.py).

Computes publication-ready adapter diagnostics:
  - Exact singular-value spectrum & Shannon effective rank r_eff = exp(-sum(p_i * log(p_i)))
  - Layerwise & module-group (attn vs mlp vs moe) Frobenius norm shift ||Delta W||_F
  - Pairwise multi-dataset gradient cosine conflict matrix
  - One-click JSON + Markdown + LaTeX reproducible Experiment Card export
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from typing import Any

import numpy as np

import gguf_core as core
import lora_core as lrc


def effective_rank(singular_values: np.ndarray) -> float:
    """Shannon effective rank (Roy & Vetterli, 2007): exp(-sum(p_i log p_i)), in [1, r]."""
    sv = np.asarray(singular_values, dtype=np.float64)
    sv = sv[sv > 1e-12]
    if sv.size == 0:
        return 0.0
    p = sv / float(sv.sum())
    entropy = -float(np.sum(p * np.log(np.maximum(p, 1e-30))))
    return float(math.exp(entropy))


def gradient_conflict_matrix(grads_by_cat: dict[str, np.ndarray]) -> dict[str, Any]:
    """Pairwise cosine similarity matrix across dataset categories to spot conflicting objectives."""
    cats = sorted(grads_by_cat.keys())
    n = len(cats)
    mat = np.eye(n, dtype=np.float64)
    vecs = [np.asarray(grads_by_cat[c], dtype=np.float64).reshape(-1) for c in cats]
    norms = [float(np.linalg.norm(v)) for v in vecs]
    for i in range(n):
        for j in range(i + 1, n):
            if norms[i] > 1e-12 and norms[j] > 1e-12:
                cos = float(np.dot(vecs[i], vecs[j]) / (norms[i] * norms[j]))
            else:
                cos = 0.0
            mat[i, j] = mat[j, i] = round(cos, 4)
    return {"categories": cats, "cosine_matrix": mat.tolist()}


def adapter_diagnostics(ws: str, adapter_name: str) -> dict[str, Any]:
    """Compute exact singular-value spectra, effective rank, and layerwise Frobenius norms for a saved adapter."""
    meta, pairs, scale = lrc._load_adapter_bundle(ws, adapter_name)
    per_tensor = []
    by_layer: dict[int, float] = {}
    eff_ranks = []

    for gn, a_np, b_np in pairs:
        # Fast exact SVD of BA via QR factorization in O(r^2 * (m + n)) instead of forming full m x n matrix!
        b_scaled = b_np.astype(np.float64) * float(scale)
        a_f = a_np.astype(np.float64)
        Qb, Rb = np.linalg.qr(b_scaled, mode="reduced")
        Qa, Ra = np.linalg.qr(a_f.T, mode="reduced")
        core_r = Rb @ Ra.T  # tiny r x r matrix!
        sv = np.linalg.svd(core_r, compute_uv=False)
        frob = float(np.linalg.norm(sv))
        er = effective_rank(sv)
        eff_ranks.append(er)
        parts = gn.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            l_idx = int(parts[1])
            by_layer[l_idx] = by_layer.get(l_idx, 0.0) + frob * frob
        per_tensor.append({
            "tensor": gn,
            "rank": int(a_np.shape[0]),
            "effective_rank": round(er, 3),
            "frobenius_norm": round(frob, 5),
            "singular_values": [round(float(v), 5) for v in sv[:16]],
        })

    layer_norms = {str(l): round(math.sqrt(v2), 5) for l, v2 in sorted(by_layer.items())}
    return {
        "adapter": adapter_name,
        "arch": meta.get("arch"),
        "rank": meta.get("rank"),
        "mean_effective_rank": round(float(np.mean(eff_ranks)), 3) if eff_ranks else 0.0,
        "n_tensors": len(pairs),
        "layerwise_frobenius": layer_norms,
        "tensors": per_tensor,
    }


def export_experiment_card(ws: str, adapter_name: str, fmt: str = "markdown") -> dict[str, Any]:
    """Generate a reproducible Experiment Card (JSON + Markdown + LaTeX row) for papers or audit logs."""
    d = core.workspace_dir(ws)
    info = core.load_info(d)
    meta, _pairs, _scale = lrc._load_adapter_bundle(ws, adapter_name)
    diag = adapter_diagnostics(ws, adapter_name)
    vr_path = lrc.adapters_dir(ws) / adapter_name / "verify_report.json"
    vrep = json.loads(vr_path.read_text(encoding="utf-8")) if vr_path.is_file() else None

    card = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workspace": ws,
        "model_name": info.get("model_name"),
        "model_arch": meta.get("arch"),
        "model_fingerprint": info.get("fingerprint"),
        "adapter_name": adapter_name,
        "rank": meta.get("rank"),
        "mean_effective_rank": diag["mean_effective_rank"],
        "n_adapted_matrices": diag["n_tensors"],
        "config": meta.get("config"),
        "verify": {
            "recall_before_pct": vrep.get("recall_before_pct") if vrep else None,
            "recall_after_pct": vrep.get("recall_after_pct") if vrep else None,
            "ppl_drift_pct": vrep.get("ppl_drift_pct") if vrep else None,
            "retention_verdict": vrep.get("retention_verdict") if vrep else None,
            "merged_recall_pct": (vrep.get("merge_check") or {}).get("merged_recall_pct") if vrep else None,
        } if vrep else None,
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
    }

    md_lines = [
        f"# Experiment Card — `{adapter_name}`",
        "",
        f"- **Model:** `{card['model_name']}` (`{card['model_arch']}`, fingerprint `{card['model_fingerprint']}`)",
        f"- **Adapter:** rank `{card['rank']}`, mean effective rank `{card['mean_effective_rank']}`, `{card['n_adapted_matrices']}` matrices",
        f"- **Host:** `{card['hardware']['platform']}` ({card['hardware']['cpu_count']} logical CPUs)",
    ]
    if vrep:
        mc = vrep.get("merge_check") or {}
        md_lines += [
            f"- **Recall:** `{vrep.get('recall_before_pct')}% → {vrep.get('recall_after_pct')}%` (merged: `{mc.get('merged_recall_pct')}%`)",
            f"- **Normal-Behavior Drift:** `{vrep.get('ppl_drift_pct')}%` (`{vrep.get('retention_verdict')}`)",
        ]
    rec_a = (vrep or {}).get("recall_after_pct")
    drift = (vrep or {}).get("ppl_drift_pct")
    latex_row = (
        f"{adapter_name} & {card['model_arch']} & {card['rank']} & {card['mean_effective_rank']:.2f} & "
        f"{(f'{rec_a:.1f}\\%' if rec_a is not None else '--')} & {(f'{drift:+.1f}\\%' if drift is not None else '--')} \\\\"
    )
    return {"card": card, "markdown": "\n".join(md_lines) + "\n", "latex_row": latex_row}
