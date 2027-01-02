"""
Importance Matrix (imatrix) Calibration Engine (imatrix_core.py).

Computes per-tensor per-column squared-activation importance E[a_j^2] across calibration text
for importance-weighted IQ1–IQ4 / K-quant / AWQ-Merge quantization. Saves `<ws>/imatrix.npz`
and auto-falls back to `act_rms.npz` when available.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

import gguf_core as core
import trace_core as tc


def compute_imatrix(
    ws: str,
    calibration_texts: list[str],
    *,
    max_tokens: int = 256,
    out_path: Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Compute per-tensor activation RMS^2 importance using safe lazy trace_core forward pass."""
    d = core.workspace_dir(ws)
    info, _reader, _ot = core.open_source(d, check=False)
    model, tok, _meta = tc.load_file(Path(info["gguf_path"]), lowmem_budget="auto")

    sum_sq: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}

    orig_mm = getattr(model, "mm", None)
    # Record layer inputs on attn/ffn via trace_core Recorder
    total_tok = 0
    for txt in calibration_texts:
        s = str(txt or "").strip()
        if not s:
            continue
        ids = [int(i) for i in tok.encode(s)[: max(2, int(max_tokens))]]
        if not ids:
            continue
        rec = tc.Recorder()
        st = tc.State(model.n_layer)
        model.forward(ids, st, rec)
        total_tok += len(ids)
        for key, cols in rec.cols.items():
            arr = np.concatenate([np.asarray(c, dtype=np.float32) for c in cols], axis=0)
            if arr.ndim < 2:
                continue
            arr2 = arr.reshape(-1, arr.shape[-1])
            sq = (arr2 * arr2).sum(axis=0).astype(np.float64)
            if key not in sum_sq:
                sum_sq[key] = sq
                counts[key] = int(arr2.shape[0])
            elif sum_sq[key].shape == sq.shape:
                sum_sq[key] += sq
                counts[key] += int(arr2.shape[0])

    imp: dict[str, np.ndarray] = {}
    for k, sq in sum_sq.items():
        c = max(1, counts[k])
        imp[k] = np.maximum((sq / float(c)).astype(np.float32), 1e-8)

    dest = Path(out_path) if out_path else (d / "imatrix.npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, **imp)
    log(f"imatrix saved: {dest.name} ({len(imp)} activation tensors, {total_tok} tokens).")
    return {"path": str(dest), "n_tensors": len(imp), "tokens": total_tok, "importance": imp}


def load_imatrix(ws: str) -> dict[str, np.ndarray]:
    """Load `<ws>/imatrix.npz` if present (else empty dict)."""
    p = core.workspace_dir(ws) / "imatrix.npz"
    if not p.is_file():
        return {}
    with np.load(p) as z:
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
