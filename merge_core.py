"""
Multi-Adapter Industrial Composer: Linear, DARE, TIES-Merging & Fisher Weighting (merge_core.py).

Combines any number of independently trained LoRA/DoRA/PiSSA adapters sharing a base model into ONE
clean unified adapter (exportable as standalone .lora.gguf OR Balanced Smart-Bit merged .gguf)
without destructive sign interference or retraining.
"""
from __future__ import annotations

import json
import time
from typing import Any

import numpy as np

import gguf_core as core
import lora_core as lrc


def dare_sparsify(delta: np.ndarray, drop_prob: float, seed: int = 42) -> np.ndarray:
    """DARE (Yu et al., ICML 2024): randomly drop fraction p and rescale survivors by 1/(1-p)."""
    p = float(drop_prob)
    if p <= 0.0:
        return delta.astype(np.float32, copy=True)
    if p >= 0.99:
        raise ValueError("dare_drop must be < 0.99.")
    rng = np.random.default_rng(int(seed))
    mask = (rng.random(delta.shape) >= p).astype(np.float32)
    return (delta.astype(np.float32) * mask) / (1.0 - p)


def ties_trim(delta: np.ndarray, density: float) -> np.ndarray:
    """TIES TRIM step: keep top `density` fraction of coordinates by absolute magnitude."""
    d = float(density)
    if d >= 1.0:
        return delta.astype(np.float32, copy=True)
    d = max(0.01, min(1.0, d))
    flat = np.abs(delta).reshape(-1)
    k = max(1, int(round(flat.size * d)))
    if k >= flat.size:
        return delta.astype(np.float32, copy=True)
    thresh = np.partition(flat, flat.size - k)[flat.size - k]
    out = np.where(np.abs(delta) >= thresh, delta, 0.0)
    return out.astype(np.float32, copy=False)


def merge_deltas(
    deltas: list[np.ndarray],
    weights: list[float] | None = None,
    *,
    method: str = "dare_ties",
    density: float = 0.5,
    dare_drop: float = 0.0,
    fishers: list[np.ndarray] | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Combine M equal-shape task-vector deltas using 'linear', 'ties', 'dare_ties', or 'fisher'."""
    if not deltas:
        raise ValueError("At least one delta is required.")
    m = len(deltas)
    w = [1.0 / m] * m if not weights else [float(x) for x in weights]
    if len(w) != m:
        raise ValueError("weights length must match deltas length.")
    meth = str(method or "dare_ties").lower()
    if meth == "linear":
        acc = np.zeros_like(deltas[0], dtype=np.float32)
        for dj, wj in zip(deltas, w):
            acc += wj * dj.astype(np.float32)
        return acc
    if meth == "fisher":
        if not fishers or len(fishers) != m:
            raise ValueError("fisher merge requires one diagonal Fisher array per adapter.")
        num = np.zeros_like(deltas[0], dtype=np.float32)
        den = np.zeros_like(deltas[0], dtype=np.float32)
        for dj, wj, fj in zip(deltas, w, fishers):
            wf = wj * np.maximum(0.0, fj.astype(np.float32))
            num += wf * dj.astype(np.float32)
            den += wf
        return num / np.maximum(den, 1e-8)

    # TIES / DARE-TIES: (optional DARE) -> TRIM -> ELECT SIGN -> DISJOINT MERGE
    proc = []
    for j, dj in enumerate(deltas):
        t = dare_sparsify(dj, dare_drop, seed=seed + j * 97) if (meth == "dare_ties" and dare_drop > 0.0) else dj
        proc.append(ties_trim(t, density))

    weighted_sum = np.zeros_like(proc[0], dtype=np.float32)
    for pj, wj in zip(proc, w):
        weighted_sum += wj * pj
    gamma = np.sign(weighted_sum)

    num = np.zeros_like(proc[0], dtype=np.float32)
    den = np.zeros_like(proc[0], dtype=np.float32)
    for pj, wj in zip(proc, w):
        agree = (np.sign(pj) == gamma) & (gamma != 0.0)
        num += np.where(agree, wj * pj, 0.0)
        den += np.where(agree, wj, 0.0)
    return np.where(den > 0.0, num / np.maximum(den, 1e-8), 0.0).astype(np.float32)


def compose_adapters(
    ws: str,
    adapter_names: list[str],
    *,
    weights: list[float] | None = None,
    method: str = "dare_ties",
    density: float = 0.5,
    dare_drop: float = 0.0,
    out_name: str = "composed_adapter",
    target_rank: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compose multiple saved LoRA adapters into ONE clean saved adapter (SVD re-factorized)."""
    if len(adapter_names) < 2:
        raise ValueError("Provide at least 2 saved adapters to compose.")
    out_n = lrc._validate_name(out_name)
    bundles = [lrc._load_adapter_bundle(ws, nm) for nm in adapter_names]
    arch = bundles[0][0]["arch"]
    all_tensors = sorted({gn for _m, pairs, _s in bundles for gn, _a, _b in pairs})
    eff_weights = [1.0 / len(bundles)] * len(bundles) if not weights else [float(x) for x in weights]
    max_r = int(target_rank) if target_rank else max(int(m["rank"]) for m, _p, _s in bundles)

    arrs: dict[str, Any] = {
        "n": np.array(len(all_tensors)),
        "rank": np.array(max_r),
        "scale": np.array(1.0, dtype=np.float32),
        "composed_from": np.array(adapter_names),
        "compose_method": np.array(method),
    }
    by_adapter = [{gn: (a, b, s) for gn, a, b in pairs} for _m, pairs, s in bundles]
    for i, gn in enumerate(all_tensors):
        ds, ws_sub = [], []
        for j, mp in enumerate(by_adapter):
            if gn in mp:
                a, b, sc = mp[gn]
                ds.append((b.astype(np.float32) * float(sc)) @ a.astype(np.float32))
                ws_sub.append(eff_weights[j])
        merged = merge_deltas(ds, ws_sub, method=method, density=density, dare_drop=dare_drop, seed=seed + i)
        # Compact SVD re-factorization back into low-rank (A, B) with scale = 1.0
        U, sv, Vt = np.linalg.svd(merged.astype(np.float64), full_matrices=False)
        r_eff = min(max_r, len(sv))
        a_out = np.ascontiguousarray(Vt[:r_eff], dtype=np.float32)
        b_out = np.ascontiguousarray(U[:, :r_eff] * sv[:r_eff], dtype=np.float32)
        arrs[f"tensor{i}"] = np.array(gn)
        arrs[f"lora_a{i}"] = a_out
        arrs[f"lora_b{i}"] = b_out

    adir = lrc.adapters_dir(ws) / out_n
    adir.mkdir(parents=True, exist_ok=True)
    npz_path = adir / "adapter_weights.npz"
    np.savez(npz_path, **arrs)
    meta = {
        "name": out_n,
        "arch": arch,
        "rank": max_r,
        "scale": 1.0,
        "method": method,
        "density": float(density),
        "dare_drop": float(dare_drop),
        "composed_from": list(adapter_names),
        "weights": eff_weights,
        "tensors": all_tensors,
        "disk_bytes": int(npz_path.stat().st_size),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (adir / "adapter_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta
