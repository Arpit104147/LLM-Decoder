"""
Complete Importance-Weighted Encoders for the Remaining 10 GGUF Quantization Formats (iquants.py).

Completes 100% GGUF write/re-encode coverage alongside gguf.quants + kquants.py + gguf_compat.py:
  - Q8_1    (block=32,   36 B)  uniform symmetric int8 + block sum s
  - Q8_K    (block=256, 292 B)  super-block float32 scale + int8[256] + int16 bsums[16]
  - IQ4_XS  (block=256, 136 B)  4.25 bpw non-linear IQ4_NL codebook with 6-bit sub-block scales
  - IQ3_S   (block=256, 110 B)  3.44 bpw 512x4 vector codebook + explicit signs + 4-bit scales
  - IQ3_XXS (block=256,  98 B)  3.06 bpw 256x4 vector codebook + ksigns parity + 4-bit scales
  - IQ2_S   (block=256,  82 B)  2.56 bpw 1024x8 vector codebook + explicit signs + 4-bit scales
  - IQ2_XS  (block=256,  74 B)  2.31 bpw 512x8 vector codebook + ksigns parity + 4-bit scales
  - IQ2_XXS (block=256,  66 B)  2.06 bpw 256x8 vector codebook + ksigns parity + 4-bit scales
  - IQ1_S   (block=256,  50 B)  1.56 bpw 2048x8 ternary grid + delta shift + 3-bit scales
  - IQ1_M   (block=256,  56 B)  1.75 bpw 2048x8 ternary grid + per-subblock delta + packed fp16 d

Every bit-field offset mirrors gguf.quants.<FMT>.dequantize_blocks verbatim.
All encoders accept optional per-weight importance weights `imp` (imatrix / AWQ activation RMS^2).
"""
from __future__ import annotations

import numpy as np
from gguf import quants as gq

QK_K = 256


def _ensure_grid(cls) -> np.ndarray:
    if cls.grid is None:
        cls.init_grid()
    # grid shapes in gguf.quants are (1, 1, G, m) or similar; flatten cleanly to (G, m) float32
    g = np.asarray(cls.grid, dtype=np.float32)
    return g.reshape(-1, g.shape[-1])


def _ksigns_table() -> tuple[np.ndarray, np.ndarray]:
    """Returns (ksigns_bytes [128] uint8, ksigns_vec [128, 8] float32 in {+1, -1})."""
    kb = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8).copy()
    bits = ((kb[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1)
    vecs = np.where(bits == 0, np.float32(1.0), np.float32(-1.0))
    return kb, vecs


def _prep(x: np.ndarray, qk: int, imp: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    v = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, qk)
    v = np.nan_to_num(v, nan=0.0, posinf=6.5e4, neginf=-6.5e4)
    if imp is None:
        w = np.ones_like(v, dtype=np.float32)
    else:
        im = np.ascontiguousarray(imp, dtype=np.float32)
        if im.shape == v.shape:
            w = np.maximum(im, 1e-8)
        elif im.size == qk:
            w = np.broadcast_to(np.maximum(im.reshape(1, qk), 1e-8), v.shape).copy()
        else:
            w = np.ones_like(v, dtype=np.float32)
    return v, w


def _nearest_grid_weighted(abs_v: np.ndarray, grid: np.ndarray, w_v: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Fast BLAS weighted nearest-neighbor codebook lookup.
    abs_v: [N, m], grid: [G, m], w_v: [N, m], scale: [N, 1] -> indices [N] int32.
    """
    wv = w_v * abs_v
    cross = (wv @ grid.T) * (-2.0 * scale)
    quad = (w_v @ (grid * grid).T) * (scale * scale)
    return np.argmin(cross + quad, axis=1).astype(np.int32)


def _best_ksign_and_grid(
    vecs: np.ndarray,
    w_vecs: np.ndarray,
    grid: np.ndarray,
    scale: np.ndarray,
    ksigns_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose best (grid_idx, ksign_idx) minimizing weighted squared error for signed 8-tuples."""
    # First pick best grid entry against |vecs|
    g_idx = _nearest_grid_weighted(np.abs(vecs), grid, w_vecs, scale)
    g_mag = grid[g_idx] * scale  # [N, 8]
    # For fixed g_mag >= 0, minimizing sum w * (v - s*g)^2 <=> maximizing sum (w * v * g) * s!
    corr = w_vecs * vecs * g_mag  # [N, 8]
    ks_idx = np.argmax(corr @ ksigns_vec.T, axis=1).astype(np.int32)  # [N]
    return g_idx, ks_idx, g_mag * ksigns_vec[ks_idx]


def _wls_scale_1d(x: np.ndarray, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    num = (w * x * u).sum(axis=-1)
    den = (w * u * u).sum(axis=-1)
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)


def _pack_fp16(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr.astype(np.float16)).view(np.uint8).reshape(arr.shape[0], 2)


# ------------------------------------------------------------------ Uniform Q8_1 & Q8_K

def quantize_q8_1(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, _w = _prep(x, 32, imp)
    n = v.shape[0]
    amax = np.abs(v).max(axis=1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe = np.where(df > 0, df, 1.0)
    q = np.clip(np.rint(np.where(df > 0, v / safe, 0.0)), -127, 127).astype(np.int8)
    s = (df[:, 0] * q.astype(np.float32).sum(axis=1)).astype(np.float16)
    return np.concatenate([
        d.view(np.uint8).reshape(n, 2),
        s.view(np.uint8).reshape(n, 2),
        q.view(np.uint8).reshape(n, 32),
    ], axis=1)


def quantize_q8_k(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, _w = _prep(x, 256, imp)
    n = v.shape[0]
    amax = np.abs(v).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    safe = np.where(d[:, None] > 0, d[:, None], 1.0)
    q = np.clip(np.rint(np.where(d[:, None] > 0, v / safe, 0.0)), -127, 127).astype(np.int8)
    bsums = q.reshape(n, 16, 16).astype(np.int16).sum(axis=2).astype(np.int16)
    return np.concatenate([
        d.view(np.uint8).reshape(n, 4),
        q.view(np.uint8).reshape(n, 256),
        bsums.view(np.uint8).reshape(n, 32),
    ], axis=1)


# ------------------------------------------------------------------ IQ4_XS (256 -> 136 B)

def quantize_iq4_xs(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    kvals = np.array(gq.IQ4_NL.kvalues, dtype=np.float32)  # 16 values in [-127, 113]
    sub = v.reshape(n, 8, 32)
    w_sub = w.reshape(n, 8, 32)

    # Optimal signed sub-block scale search over non-linear IQ4_NL codebook
    max_abs = np.abs(sub).max(axis=-1)
    base_d = max_abs / 127.0
    best_d = base_d.copy()
    best_err = np.full((n, 8), np.inf, dtype=np.float32)
    for mult in np.linspace(0.75, 1.25, 15, dtype=np.float32):
        cand = base_d * mult
        safe = np.where(cand[..., None] > 0, cand[..., None], 1.0)
        # Nearest IQ4_NL level
        normed = sub / safe
        diff = np.abs(normed[..., None] - kvals[None, None, None, :])
        qi = np.argmin(diff, axis=-1)
        rec = kvals[qi] * cand[..., None]
        err = (w_sub * (sub - rec) ** 2).sum(axis=-1)
        take = err < best_err
        best_err = np.where(take, err, best_err)
        best_d = np.where(take, cand, best_d)

    # Super-block fp16 d with signed 6-bit sub-block scales (scales = ls - 32 in [-32, 31])
    d_max = np.abs(best_d).max(axis=1)
    d = (d_max / 31.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_df = np.where(df > 0, df, 1.0)
    sc_s = np.clip(np.rint(np.where(df > 0, best_d / safe_df, 0.0)), -32, 31).astype(np.int32)
    ls = (sc_s + 32).astype(np.uint8)  # [n, 8] in [0, 63]
    dl = (df * sc_s.astype(np.float32))[..., None]  # [n, 8, 1]

    # Quantize indices with final quantized scales dl
    safe_dl = np.where(dl != 0, dl, 1.0)
    normed_f = np.where(dl != 0, sub / safe_dl, 0.0)
    qi_f = np.argmin(np.abs(normed_f[..., None] - kvals[None, None, None, :]), axis=-1).astype(np.uint8)  # [n, 8, 32]

    # Pack scales_h (uint16, 2 high bits per sub-block), scales_l (4 bytes, 4 low bits), qs (128 bytes)
    scales_h = np.zeros((n, 1), dtype=np.uint16)
    for i in range(8):
        scales_h[:, 0] |= ((ls[:, i].astype(np.uint16) >> 4) & np.uint16(3)) << np.uint16(2 * i)
    scales_l = ((ls[:, 0::2] & 0x0F) | ((ls[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    qs = ((qi_f[:, :, :16] & 0x0F) | ((qi_f[:, :, 16:] & 0x0F) << 4)).reshape(n, 128).astype(np.uint8)

    return np.concatenate([
        d.view(np.uint8).reshape(n, 2),
        scales_h.view(np.uint8).reshape(n, 2),
        scales_l.reshape(n, 4),
        qs,
    ], axis=1)


# ------------------------------------------------------------------ IQ3_S (256 -> 110 B)

def quantize_iq3_s(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    grid = _ensure_grid(gq.IQ3_S)  # [512, 4]
    # Note: gguf.quants.IQ3_S reshapes grid to (n, 8, 4, 8) -> each 32-weight group has 4x8 = 8 consecutive 4-tuples
    sub32 = v.reshape(n, 8, 32)
    w32 = w.reshape(n, 8, 32)
    # 8 groups x 8 4-tuples = 64 indices per block
    g4_max = float(grid.max()) if grid.size else 1.0
    sub_scale = np.abs(sub32).max(axis=-1) / max(1e-6, g4_max)  # [n, 8]
    # db = d * (1 + 2 * sc), sc in [0..15] -> max factor 31
    d = (sub_scale.max(axis=1) / 31.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_d = np.where(df > 0, df, 1.0)
    sc = np.clip(np.rint((np.where(df > 0, sub_scale / safe_d, 0.0) - 1.0) * 0.5), 0, 15).astype(np.uint8)
    db = (df * (1.0 + 2.0 * sc.astype(np.float32)))  # [n, 8]

    # Map every 4-tuple (n*64, 4) to nearest grid entry [512, 4]
    vecs = sub32.reshape(n * 64, 4)
    wv = w32.reshape(n * 64, 4)
    sc_vec = np.repeat(db.reshape(n * 8), 8)[:, None]
    g_idx = _nearest_grid_weighted(np.abs(vecs), grid, wv, sc_vec).reshape(n, 64)
    signs_b = (vecs < 0).astype(np.uint8).reshape(n, 32, 8)
    signs = np.zeros((n, 32), dtype=np.uint8)
    for b in range(8):
        signs |= signs_b[:, :, b] << b

    # Refine super-block d via WLS
    sign_f = np.where(vecs < 0, np.float32(-1.0), np.float32(1.0)).reshape(n, 256)
    u = grid[g_idx].reshape(n, 256) * sign_f * np.repeat(1.0 + 2.0 * sc.astype(np.float32), 32, axis=1)
    d = _wls_scale_1d(v, u, w).astype(np.float16)

    qs = (g_idx & 0xFF).astype(np.uint8)
    qh_bits = ((g_idx >> 8) & 1).astype(np.uint8).reshape(n, 8, 8)
    qh = np.zeros((n, 8), dtype=np.uint8)
    for b in range(8):
        qh |= qh_bits[:, :, b] << b
    scales = ((sc[:, 0::2] & 0x0F) | ((sc[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    return np.concatenate([_pack_fp16(d[:, None]), qs, qh, signs, scales], axis=1)


# ------------------------------------------------------------------ IQ3_XXS (256 -> 98 B)

def quantize_iq3_xxs(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    grid = _ensure_grid(gq.IQ3_XXS)  # [256, 4]
    _, ksigns_vec = _ksigns_table()  # [128, 8]
    sub32 = v.reshape(n, 8, 32)
    w32 = w.reshape(n, 8, 32)
    g_max = float(grid.max()) if grid.size else 1.0
    sub_scale = np.abs(sub32).max(axis=-1) / max(1e-6, g_max)
    # db = d * (0.5 + sc) * 0.5, sc in [0..15] -> max factor 7.75
    d = (sub_scale.max(axis=1) / 7.75).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_d = np.where(df > 0, df, 1.0)
    sc = np.clip(np.rint(np.where(df > 0, 2.0 * sub_scale / safe_d, 0.0) - 0.5), 0, 15).astype(np.uint32)
    db = df * (0.5 + sc.astype(np.float32)) * 0.5  # [n, 8]

    vecs4 = sub32.reshape(n * 64, 4)
    wv4 = w32.reshape(n * 64, 4)
    sc4 = np.repeat(db.reshape(n * 8), 8)[:, None]
    g_idx = _nearest_grid_weighted(np.abs(vecs4), grid, wv4, sc4).reshape(n, 8, 8)
    g_mag8 = (grid[g_idx] * db[:, :, None, None]).reshape(n, 8, 4, 8)
    corr8 = (w32.reshape(n, 8, 4, 8) * sub32.reshape(n, 8, 4, 8) * g_mag8).reshape(n * 32, 8)
    ks_idx = np.argmax(corr8 @ ksigns_vec.T, axis=1).astype(np.uint32).reshape(n, 8, 4)

    # WLS polish for d
    u = g_mag8 * ksigns_vec[ks_idx]
    u = np.where(df[:, :, None, None] > 0, u / np.maximum(df[:, :, None, None], 1e-12), 0.0).reshape(n, 256)
    d = _wls_scale_1d(v, u, w).astype(np.float16)

    scales = (
        ks_idx[:, :, 0]
        | (ks_idx[:, :, 1] << 7)
        | (ks_idx[:, :, 2] << 14)
        | (ks_idx[:, :, 3] << 21)
        | (sc << 28)
    ).astype(np.uint32)
    return np.concatenate([
        _pack_fp16(d[:, None]),
        g_idx.reshape(n, 64).astype(np.uint8),
        scales.view(np.uint8).reshape(n, 32),
    ], axis=1)


# ------------------------------------------------------------------ IQ2_S (256 -> 82 B)

def quantize_iq2_s(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    grid = _ensure_grid(gq.IQ2_S)  # [1024, 8]
    sub16 = v.reshape(n, 16, 16)
    w16 = w.reshape(n, 16, 16)
    g_max = float(grid.max()) if grid.size else 1.0
    sub_scale = np.abs(sub16).max(axis=-1) / max(1e-6, g_max)  # [n, 16]
    # db = d * (0.5 + sc) * 0.25, sc in [0..15] -> max 3.875
    d = (sub_scale.max(axis=1) / 3.875).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_d = np.where(df > 0, df, 1.0)
    sc = np.clip(np.rint(np.where(df > 0, 4.0 * sub_scale / safe_d, 0.0) - 0.5), 0, 15).astype(np.uint8)
    db = df * (0.5 + sc.astype(np.float32)) * 0.25  # [n, 16]

    vecs8 = sub16.reshape(n * 32, 8)
    wv8 = w16.reshape(n * 32, 8)
    sc8 = np.repeat(db.reshape(n * 16), 2)[:, None]
    g_idx = _nearest_grid_weighted(np.abs(vecs8), grid, wv8, sc8).reshape(n, 32)
    sign_f = np.where(vecs8 < 0, np.float32(-1.0), np.float32(1.0)).reshape(n, 256)
    u = grid[g_idx].reshape(n, 256) * sign_f * np.repeat((0.5 + sc.astype(np.float32)) * 0.25, 16, axis=1)
    d = _wls_scale_1d(v, u, w).astype(np.float16)

    signs_b = (vecs8 < 0).astype(np.uint8).reshape(n, 32, 8)
    signs = np.zeros((n, 32), dtype=np.uint8)
    for b in range(8):
        signs |= signs_b[:, :, b] << b
    qs = (g_idx & 0xFF).astype(np.uint8)
    qh_p = ((g_idx >> 8) & 0x03).astype(np.uint8).reshape(n, 8, 4)
    qh = (qh_p[:, :, 0] | (qh_p[:, :, 1] << 2) | (qh_p[:, :, 2] << 4) | (qh_p[:, :, 3] << 6)).astype(np.uint8)
    scales = ((sc[:, 0::2] & 0x0F) | ((sc[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    return np.concatenate([_pack_fp16(d[:, None]), qs, signs, qh, scales], axis=1)


# ------------------------------------------------------------------ IQ2_XS (256 -> 74 B)

def quantize_iq2_xs(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    grid = _ensure_grid(gq.IQ2_XS)  # [512, 8]
    _, ksigns_vec = _ksigns_table()
    sub16 = v.reshape(n, 16, 16)
    w16 = w.reshape(n, 16, 16)
    g_max = float(grid.max()) if grid.size else 1.0
    sub_scale = np.abs(sub16).max(axis=-1) / max(1e-6, g_max)
    d = (sub_scale.max(axis=1) / 3.875).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_d = np.where(df > 0, df, 1.0)
    sc = np.clip(np.rint(np.where(df > 0, 4.0 * sub_scale / safe_d, 0.0) - 0.5), 0, 15).astype(np.uint8)
    db = df * (0.5 + sc.astype(np.float32)) * 0.25

    vecs8 = sub16.reshape(n * 32, 8)
    wv8 = w16.reshape(n * 32, 8)
    sc8 = np.repeat(db.reshape(n * 16), 2)[:, None]
    g_idx, ks_idx, rec8 = _best_ksign_and_grid(vecs8, wv8, grid, sc8, ksigns_vec)
    u = np.where(df[:, :, None] > 0, rec8.reshape(n, 16, 16) / np.maximum(df[:, :, None], 1e-12), 0.0).reshape(n, 256)
    d = _wls_scale_1d(v, u, w).astype(np.float16)

    qs = ((g_idx.astype(np.uint16) & 0x1FF) | (ks_idx.astype(np.uint16) << 9)).reshape(n, 32)
    scales = ((sc[:, 0::2] & 0x0F) | ((sc[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    return np.concatenate([_pack_fp16(d[:, None]), qs.view(np.uint8).reshape(n, 64), scales], axis=1)


# ------------------------------------------------------------------ IQ2_XXS (256 -> 66 B)

def quantize_iq2_xxs(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    grid = _ensure_grid(gq.IQ2_XXS)  # [256, 8]
    _, ksigns_vec = _ksigns_table()
    sub32 = v.reshape(n, 8, 32)
    w32 = w.reshape(n, 8, 32)
    g_max = float(grid.max()) if grid.size else 1.0
    sub_scale = np.abs(sub32).max(axis=-1) / max(1e-6, g_max)
    d = (sub_scale.max(axis=1) / 3.875).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_d = np.where(df > 0, df, 1.0)
    sc = np.clip(np.rint(np.where(df > 0, 4.0 * sub_scale / safe_d, 0.0) - 0.5), 0, 15).astype(np.uint32)
    db = df * (0.5 + sc.astype(np.float32)) * 0.25  # [n, 8]

    vecs8 = sub32.reshape(n * 32, 8)
    wv8 = w32.reshape(n * 32, 8)
    sc8 = np.repeat(db.reshape(n * 8), 4)[:, None]
    g_idx, ks_idx, rec8 = _best_ksign_and_grid(vecs8, wv8, grid, sc8, ksigns_vec)
    u = np.where(df[:, :, None] > 0, rec8.reshape(n, 8, 32) / np.maximum(df[:, :, None], 1e-12), 0.0).reshape(n, 256)
    d = _wls_scale_1d(v, u, w).astype(np.float16)

    g_u8 = g_idx.reshape(n, 8, 4).astype(np.uint8)
    qs0 = np.ascontiguousarray(g_u8).view(np.uint32).reshape(n, 8)
    k4 = ks_idx.reshape(n, 8, 4).astype(np.uint32)
    qs1 = (k4[:, :, 0] | (k4[:, :, 1] << 7) | (k4[:, :, 2] << 14) | (k4[:, :, 3] << 21) | (sc << 28)).astype(np.uint32)
    qs = np.stack([qs0, qs1], axis=-1).reshape(n, 16)
    return np.concatenate([_pack_fp16(d[:, None]), qs.view(np.uint8).reshape(n, 64)], axis=1)


# ------------------------------------------------------------------ IQ1_S (256 -> 50 B)

def quantize_iq1_s(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    grid = _ensure_grid(gq.IQ1_S)  # [2048, 8] in {-1, 0, +1}
    delta_mag = float(gq.IQ1_S.delta)
    sub32 = v.reshape(n, 8, 32)
    w32 = w.reshape(n, 8, 32)
    sub_scale = np.abs(sub32).max(axis=-1) / (1.0 + delta_mag)
    d = (sub_scale.max(axis=1) / 15.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_d = np.where(df > 0, df, 1.0)
    sc = np.clip(np.rint((np.where(df > 0, sub_scale / safe_d, 0.0) - 1.0) * 0.5), 0, 7).astype(np.uint16)
    dl = df * (2.0 * sc.astype(np.float32) + 1.0)  # [n, 8]

    # Pick delta sign per 32-weight group minimizing residual error against grid + delta
    vecs8 = sub32.reshape(n * 32, 8)
    wv8 = w32.reshape(n * 32, 8)
    dl8 = np.repeat(dl.reshape(n * 8), 4)[:, None]
    safe_dl8 = np.where(dl8 > 0, dl8, 1.0)
    normed = vecs8 / safe_dl8

    # Try both +delta and -delta per group of 4 vectors
    best_idx = np.zeros((n * 32,), dtype=np.int32)
    best_sign = np.zeros((n, 8), dtype=np.uint16)
    best_err = np.full((n, 8), np.inf, dtype=np.float32)
    for dbit, dval in ((0, delta_mag), (1, -delta_mag)):
        shifted = normed - dval
        # Direct weighted correlation lookup: grid in {-1,0,1}
        g_norm2 = (wv8 @ (grid * grid).T)
        g_corr = (wv8 * shifted) @ grid.T
        score = -2.0 * g_corr + g_norm2
        idx = np.argmin(score, axis=1)
        rec = grid[idx] + dval
        err = (wv8 * (normed - rec) ** 2).sum(axis=1).reshape(n, 8, 4).sum(axis=-1)
        take = err < best_err
        best_err = np.where(take, err, best_err)
        best_sign = np.where(take, np.uint16(dbit), best_sign)
        take_vec = np.repeat(take, 4, axis=1).reshape(n * 32)
        best_idx = np.where(take_vec, idx, best_idx)

    # WLS polish for d
    d_sign_f = np.where(best_sign == 0, np.float32(delta_mag), np.float32(-delta_mag))
    u = (grid[best_idx].reshape(n, 8, 4, 8) + d_sign_f[:, :, None, None]) * (2.0 * sc.astype(np.float32) + 1.0)[:, :, None, None]
    d = _wls_scale_1d(v, u.reshape(n, 256), w).astype(np.float16)

    g4 = best_idx.reshape(n, 8, 4).astype(np.uint16)
    qs = (g4 & 0xFF).reshape(n, 32).astype(np.uint8)
    hi = (g4 >> 8) & 0x07
    qh = (
        hi[:, :, 0]
        | (hi[:, :, 1] << 3)
        | (hi[:, :, 2] << 6)
        | (hi[:, :, 3] << 9)
        | (sc << 12)
        | (best_sign << 15)
    ).astype(np.uint16)
    return np.concatenate([_pack_fp16(d[:, None]), qs, qh.view(np.uint8).reshape(n, 16)], axis=1)


# ------------------------------------------------------------------ IQ1_M (256 -> 56 B)

def quantize_iq1_m(x: np.ndarray, imp: np.ndarray | None = None) -> np.ndarray:
    v, w = _prep(x, 256, imp)
    n = v.shape[0]
    grid = _ensure_grid(gq.IQ1_M)  # [2048, 8]
    delta_mag = float(gq.IQ1_M.delta)
    sub16 = v.reshape(n, 16, 16)
    w16 = w.reshape(n, 16, 16)
    sub_scale = np.abs(sub16).max(axis=-1) / (1.0 + delta_mag)  # [n, 16]
    d = (sub_scale.max(axis=1) / 15.0).astype(np.float16)
    df = d.astype(np.float32)[:, None]
    safe_d = np.where(df > 0, df, 1.0)
    sc = np.clip(np.rint((np.where(df > 0, sub_scale / safe_d, 0.0) - 1.0) * 0.5), 0, 7).astype(np.uint16)
    dl = df * (2.0 * sc.astype(np.float32) + 1.0)  # [n, 16]

    vecs8 = sub16.reshape(n * 32, 8)
    wv8 = w16.reshape(n * 32, 8)
    dl8 = np.repeat(dl.reshape(n * 16), 2)[:, None]
    safe_dl8 = np.where(dl8 > 0, dl8, 1.0)
    normed = vecs8 / safe_dl8

    # Per-8-tuple delta sign (IQ1_M stores 1 delta bit per 8-tuple inside qh nibble bit 3)
    g_norm2 = wv8 @ (grid * grid).T
    idx_p = np.argmin(-2.0 * ((wv8 * (normed - delta_mag)) @ grid.T) + g_norm2, axis=1)
    idx_m = np.argmin(-2.0 * ((wv8 * (normed + delta_mag)) @ grid.T) + g_norm2, axis=1)
    err_p = (wv8 * (normed - (grid[idx_p] + delta_mag)) ** 2).sum(axis=1)
    err_m = (wv8 * (normed - (grid[idx_m] - delta_mag)) ** 2).sum(axis=1)
    use_m = err_m < err_p
    best_idx = np.where(use_m, idx_m, idx_p).astype(np.uint16)
    dbit = use_m.astype(np.uint8)

    # WLS polish for d
    d_sign_f = np.where(use_m, np.float32(-delta_mag), np.float32(delta_mag))[:, None]
    u = (grid[best_idx] + d_sign_f).reshape(n, 16, 2, 8) * (2.0 * sc.astype(np.float32) + 1.0)[:, :, None, None]
    d = _wls_scale_1d(v, u.reshape(n, 256), w).astype(np.float16)
    d_u16 = np.ascontiguousarray(d).view(np.uint16).reshape(n, 1)

    qs = (best_idx & 0xFF).reshape(n, 32).astype(np.uint8)
    qh_nib = (((best_idx >> 8) & 0x07).astype(np.uint8) | (dbit << 3)).reshape(n, 16, 2)
    qh = (qh_nib[:, :, 0] | (qh_nib[:, :, 1] << 4)).astype(np.uint8)

    # Pack 4 uint16 scales words: bits [0..11] = 4x3-bit scales, bits [12..15] = nibbles of fp16 d
    sc4 = sc.reshape(n, 4, 4)
    scales_u16 = (sc4[:, :, 0] | (sc4[:, :, 1] << 3) | (sc4[:, :, 2] << 6) | (sc4[:, :, 3] << 9)).astype(np.uint16)
    d_nibs = np.stack([
        (d_u16[:, 0] & 0x000F) << 12,
        (d_u16[:, 0] & 0x00F0) << 8,
        (d_u16[:, 0] & 0x0F00) << 4,
        (d_u16[:, 0] & 0xF000),
    ], axis=1).astype(np.uint16)
    scales_u16 = scales_u16 | d_nibs
    return np.concatenate([qs, qh, scales_u16.view(np.uint8).reshape(n, 8)], axis=1)


ENCODERS = {
    "Q8_1": quantize_q8_1,
    "Q8_K": quantize_q8_k,
    "IQ4_XS": quantize_iq4_xs,
    "IQ3_S": quantize_iq3_s,
    "IQ3_XXS": quantize_iq3_xxs,
    "IQ2_S": quantize_iq2_s,
    "IQ2_XS": quantize_iq2_xs,
    "IQ2_XXS": quantize_iq2_xxs,
    "IQ1_S": quantize_iq1_s,
    "IQ1_M": quantize_iq1_m,
}


def dequantize_q8_1(blocks: np.ndarray) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.uint8).reshape(-1, 36)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    q = b[:, 4:36].copy().view(np.int8).astype(np.float32)
    return d * q


def dequantize_q8_k(blocks: np.ndarray) -> np.ndarray:
    b = np.asarray(blocks, dtype=np.uint8).reshape(-1, 292)
    d = b[:, 0:4].copy().view(np.float32)
    q = b[:, 4:260].copy().view(np.int8).astype(np.float32)
    return d * q


def quantize_blocks(values: np.ndarray, type_name: str, importance: np.ndarray | None = None) -> np.ndarray:
    if type_name not in ENCODERS:
        raise KeyError(f"Unsupported iquant encoder: {type_name}")
    return ENCODERS[type_name](values, imp=importance)
