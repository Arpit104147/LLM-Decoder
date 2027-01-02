"""
Runtime-Compiled Native C/OpenMP AVX2 + AVX-VNNI Quantized GEMM Bridge (cpu_ops.py).

Compiles kernels/cpu_kernels.c once into ~/.cache/llm-decoder/libllmd_cpu_<sha16>.so when gcc/clang
is available. Falls back cleanly (HAS_NATIVE_CPU_KERNELS = False) when no compiler exists so the
AppImage and pure-Python environments remain 100% portable.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

try:
    import torch
    TORCH_OK = True
except ImportError:  # pragma: no cover
    torch = None
    TORCH_OK = False

_KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
_KERNEL_SRC = _KERNEL_DIR / "cpu_kernels.c"
_QUANT_SRC = _KERNEL_DIR / "quant_kernels.c"


def _shared_lib_ext(plat: str | None = None) -> str:
    p = str(plat or sys.platform).lower()
    if p.startswith("win"):
        return ".dll"
    if p == "darwin":
        return ".dylib"
    return ".so"


def _kernel_cache_dir(plat: str | None = None) -> Path:
    p = str(plat or sys.platform).lower()
    if p.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "LLM-Decoder" / "kernels"
    if p == "darwin":
        return Path.home() / "Library" / "Caches" / "LLM-Decoder" / "kernels"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "llm-decoder" / "kernels"


_CACHE_DIR = _kernel_cache_dir()
SUPPORTED_NATIVE_QUANTS = frozenset((
    "Q4_0", "Q8_0", "Q4_K", "Q6_K",
    "Q4_1", "Q5_0", "Q5_1", "Q5_K", "Q2_K", "Q3_K", "F16", "BF16",
))
_ALIGN_REQ = {
    "Q4_0": 32, "Q8_0": 32, "Q4_K": 256, "Q6_K": 256,
    "Q4_1": 32, "Q5_0": 32, "Q5_1": 32, "Q5_K": 256, "Q2_K": 256, "Q3_K": 256, "F16": 32, "BF16": 32,
}

_LIB: ctypes.CDLL | None = None
_QLIB: ctypes.CDLL | None = None
_HAS_AVXVNNI = False
_INIT_DONE = False
_INIT_ERROR: str | None = None


def _default_threads(M: int = 1, N: int = 1, K: int = 1) -> int:
    # Avoid OpenMP wake-up overhead on tiny test matrices; leave 2 logical threads headroom for PyTorch/OS
    if M * N * K < 262_144:
        return 1
    cpus = int(os.cpu_count() or 4)
    hw_cap = max(2, min(10, cpus - 2 if cpus > 4 else cpus))
    if TORCH_OK:
        try:
            hw_cap = min(hw_cap, max(1, int(torch.get_num_threads())))
        except Exception:
            pass
    return hw_cap


def _register_lib(lib: ctypes.CDLL) -> bool:
    gemm_args = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    for qn in SUPPORTED_NATIVE_QUANTS:
        for d in ("fwd", "bwd_x"):
            fobj = getattr(lib, f"{qn.lower()}_gemm_{d}")
            fobj.argtypes = gemm_args
            fobj.restype = None
    lib.llmd_has_avx_vnni.argtypes = []
    lib.llmd_has_avx_vnni.restype = ctypes.c_int
    if hasattr(lib, "cce_bf16_fwd_c"):
        lib.cce_bf16_fwd_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        lib.cce_bf16_fwd_c.restype = None
        lib.cce_bf16_bwd_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        lib.cce_bf16_bwd_c.restype = None
    return bool(lib.llmd_has_avx_vnni())


def _register_qlib(qlib: ctypes.CDLL) -> None:
    qlib.quant_q4_0_awq_c.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    qlib.quant_q4_0_awq_c.restype = None
    for nm in ("quant_q8_0_c", "quant_q4_k_c", "quant_q5_k_c", "quant_q6_k_c"):
        fn = getattr(qlib, nm)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
        ]
        fn.restype = None


def _compile_or_load_so(src: Path, prefix: str, bundled_name: str, ext: str, cc: str | None) -> tuple[ctypes.CDLL | None, str | None]:
    err: str | None = None
    if src.is_file() and cc:
        try:
            src_bytes = src.read_bytes()
            tag = hashlib.sha256(src_bytes + cc.encode("utf-8")).hexdigest()[:16]
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            so_path = _CACHE_DIR / f"{prefix}_{tag}{ext}"
            if not so_path.is_file():
                tmp_so = _CACHE_DIR / f".{prefix}_{tag}_{os.getpid()}.tmp{ext}"
                is_mac = sys.platform == "darwin"
                flags = ["-O3", "-shared", "-fPIC"]
                if not is_mac:
                    flags.extend(["-march=native", "-fopenmp"])
                elif platform.machine().lower() in ("arm64", "aarch64"):
                    flags.append("-mcpu=apple-m1")
                cmd = [cc, *flags, str(src), "-o", str(tmp_so), "-lm"]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if proc.returncode != 0 and "-fopenmp" in flags:
                    flags = [f for f in flags if f != "-fopenmp"]
                    cmd = [cc, *flags, str(src), "-o", str(tmp_so), "-lm"]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if proc.returncode == 0:
                    os.replace(tmp_so, so_path)
                else:
                    tmp_so.unlink(missing_ok=True)
                    err = proc.stderr.strip()[-400:]
            if so_path.is_file():
                return ctypes.CDLL(str(so_path)), None
        except Exception as ex:
            err = str(ex)
    bundled = _KERNEL_DIR / f"{bundled_name}{ext}"
    if bundled.is_file():
        try:
            return ctypes.CDLL(str(bundled)), None
        except Exception as ex:
            err = str(ex)
    return None, (err or "no C compiler (gcc/clang) or bundled kernel library found")


def _build_or_load() -> ctypes.CDLL | None:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    global _LIB, _QLIB, _HAS_AVXVNNI, _INIT_DONE, _INIT_ERROR
    if _INIT_DONE:
        return _LIB
    _INIT_DONE = True
    ext = _shared_lib_ext()
    cc = shutil.which("gcc") or shutil.which("clang")
    lib, err = _compile_or_load_so(_KERNEL_SRC, "libllmd_cpu", "libllmd_cpu_portable", ext, cc)
    if lib is not None:
        try:
            _HAS_AVXVNNI = _register_lib(lib)
            _LIB = lib
        except Exception as ex:
            _INIT_ERROR = str(ex)
    else:
        _INIT_ERROR = err
    qlib, _qerr = _compile_or_load_so(_QUANT_SRC, "libllmd_quant", "libllmd_quant_portable", ext, cc)
    if qlib is not None:
        try:
            _register_qlib(qlib)
            _QLIB = qlib
        except Exception:
            _QLIB = None
    return _LIB


_build_or_load()
HAS_NATIVE_CPU_KERNELS: bool = _LIB is not None
HAS_NATIVE_QUANT_KERNELS: bool = _QLIB is not None
HAS_AVX_VNNI: bool = _HAS_AVXVNNI

_QUANT_OUT_BYTES = {
    "Q4_0": (32, 18),
    "Q8_0": (32, 34),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
}
SUPPORTED_NATIVE_QUANT_ENCODERS = frozenset(_QUANT_OUT_BYTES.keys())


def quantize_blocks_c(
    vals: np.ndarray,
    quant_name: str,
    col_weights: np.ndarray | None = None,
    do_adaround: bool = True,
    n_threads: int | None = None,
) -> np.ndarray | None:
    """Multi-threaded OpenMP C/AVX2 AWQ block encoder. Returns (n_blocks, block_bytes) uint8 or None."""
    if _QLIB is None:
        return None
    spec = _QUANT_OUT_BYTES.get(str(quant_name).upper())
    if spec is None:
        return None
    bs, bbytes = spec
    v = np.ascontiguousarray(vals, dtype=np.float32).reshape(-1, bs)
    n_blk = int(v.shape[0])
    if n_blk == 0:
        return np.empty((0, bbytes), dtype=np.uint8)
    imp_ptr = 0
    imp_arr = None
    if col_weights is not None:
        cw = np.ascontiguousarray(col_weights, dtype=np.float32)
        if cw.shape == v.shape:
            imp_arr = cw
        elif cw.ndim == 1 and cw.size == bs:
            imp_arr = np.ascontiguousarray(np.broadcast_to(cw[None, :], v.shape), dtype=np.float32)
        if imp_arr is not None:
            imp_ptr = imp_arr.ctypes.data
    out = np.empty((n_blk, bbytes), dtype=np.uint8)
    nt = int(n_threads) if n_threads else (1 if n_blk < 512 else max(2, min(10, (os.cpu_count() or 4) - 2)))
    qn = str(quant_name).upper()
    if qn == "Q4_0":
        _QLIB.quant_q4_0_awq_c(v.ctypes.data, imp_ptr, out.ctypes.data, n_blk, 1 if do_adaround else 0, nt)
    elif qn == "Q8_0":
        _QLIB.quant_q8_0_c(v.ctypes.data, imp_ptr, out.ctypes.data, n_blk, nt)
    elif qn == "Q4_K":
        _QLIB.quant_q4_k_c(v.ctypes.data, imp_ptr, out.ctypes.data, n_blk, nt)
    elif qn == "Q5_K":
        _QLIB.quant_q5_k_c(v.ctypes.data, imp_ptr, out.ctypes.data, n_blk, nt)
    elif qn == "Q6_K":
        _QLIB.quant_q6_k_c(v.ctypes.data, imp_ptr, out.ctypes.data, n_blk, nt)
    return out


def status() -> dict[str, Any]:
    return {
        "has_native_cpu_kernels": HAS_NATIVE_CPU_KERNELS,
        "has_native_quant_kernels": HAS_NATIVE_QUANT_KERNELS,
        "has_avx_vnni": HAS_AVX_VNNI,
        "supported_quants": sorted(SUPPORTED_NATIVE_QUANTS),
        "supported_quant_encoders": sorted(SUPPORTED_NATIVE_QUANT_ENCODERS),
        "error": _INIT_ERROR,
    }


def can_run_native(quant_name: str, in_features: int) -> bool:
    if not HAS_NATIVE_CPU_KERNELS:
        return False
    req = _ALIGN_REQ.get(quant_name)
    return req is not None and (int(in_features) % req == 0)


def _fn_name(quant_name: str, direction: str) -> str:
    return f"{quant_name.lower()}_gemm_{direction}"


def linear_fwd_raw(
    x: "torch.Tensor",
    w_raw_u8: np.ndarray,
    quant_name: str,
    out_features: int,
    in_features: int,
    n_threads: int | None = None,
) -> "torch.Tensor":
    """Zero-dequant fused linear forward Y = X @ deq(W_raw)^T directly over raw GGUF bytes."""
    assert _LIB is not None
    orig_shape = x.shape
    x2 = x.detach().to(device="cpu", dtype=torch.float32).reshape(-1, int(in_features)).contiguous()
    M = int(x2.size(0))
    N = int(out_features)
    K = int(in_features)
    w_c = np.ascontiguousarray(w_raw_u8.view(np.uint8))
    out = torch.empty((M, N), dtype=torch.float32)
    nt = int(n_threads) if n_threads else _default_threads(M, N, K)
    fn = getattr(_LIB, _fn_name(quant_name, "fwd"))
    fn(x2.data_ptr(), w_c.ctypes.data, out.data_ptr(), M, N, K, nt)
    return out.reshape(*orig_shape[:-1], N)


def linear_bwd_x_raw(
    grad_out: "torch.Tensor",
    w_raw_u8: np.ndarray,
    quant_name: str,
    out_features: int,
    in_features: int,
    n_threads: int | None = None,
) -> "torch.Tensor":
    """Zero-RAM-write backward dX = grad_out @ deq(W_raw) streaming raw GGUF blocks in YMM registers."""
    assert _LIB is not None
    orig_shape = grad_out.shape
    g2 = grad_out.detach().to(device="cpu", dtype=torch.float32).reshape(-1, int(out_features)).contiguous()
    M = int(g2.size(0))
    N = int(out_features)
    K = int(in_features)
    w_c = np.ascontiguousarray(w_raw_u8.view(np.uint8))
    dx = torch.empty((M, K), dtype=torch.float32)
    nt = int(n_threads) if n_threads else _default_threads(M, N, K)
    fn = getattr(_LIB, _fn_name(quant_name, "bwd_x"))
    fn(g2.data_ptr(), w_c.ctypes.data, dx.data_ptr(), M, N, K, nt)
    return dx.reshape(*orig_shape[:-1], K)


def has_cce_bf16() -> bool:
    return _LIB is not None and hasattr(_LIB, "cce_bf16_fwd_c")


def cce_bf16_fwd(
    h: "torch.Tensor",
    w_bf16: "torch.Tensor",
    targets: "torch.Tensor",
    tile_v: int = 4096,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    n_threads: int | None = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Zero-copy native C AVX2 BF16 CCE forward returning (lse [T], tile_max [T, n_tiles], z_tgt [T])."""
    assert _LIB is not None
    hf = h.detach().to(device="cpu", dtype=torch.float32).contiguous()
    T, D = int(hf.size(0)), int(hf.size(1))
    V = int(w_bf16.size(0))
    n_tiles = (V + tile_v - 1) // tile_v
    tgts = targets.detach().to(device="cpu", dtype=torch.int64).contiguous()
    lse = torch.empty((T,), dtype=torch.float32)
    tile_max = torch.empty((T, n_tiles), dtype=torch.float32)
    z_tgt = torch.empty((T,), dtype=torch.float32)
    nt = int(n_threads) if n_threads else _default_threads(T, V, D)
    _LIB.cce_bf16_fwd_c(
        hf.data_ptr(), w_bf16.data_ptr(), tgts.data_ptr(),
        lse.data_ptr(), tile_max.data_ptr(), z_tgt.data_ptr(),
        T, V, D, int(tile_v), float(logit_scale), float(softcap), nt,
    )
    return lse, tile_max, z_tgt


def cce_bf16_bwd(
    h: "torch.Tensor",
    w_bf16: "torch.Tensor",
    targets: "torch.Tensor",
    lse: "torch.Tensor",
    tile_max: "torch.Tensor",
    row_scale: "torch.Tensor",
    z_mult: "torch.Tensor",
    tile_v: int = 4096,
    logit_scale: float = 1.0,
    softcap: float = 0.0,
    skip_thresh: float = 1e-6,
    n_threads: int | None = None,
) -> "torch.Tensor":
    """Zero-copy native C AVX2 BF16 CCE backward with two-level active-tile skipping."""
    assert _LIB is not None
    hf = h.detach().to(device="cpu", dtype=torch.float32).contiguous()
    T, D = int(hf.size(0)), int(hf.size(1))
    V = int(w_bf16.size(0))
    tgts = targets.detach().to(device="cpu", dtype=torch.int64).contiguous()
    gh = torch.empty((T, D), dtype=torch.float32)
    nt = int(n_threads) if n_threads else _default_threads(T, V, D)
    _LIB.cce_bf16_bwd_c(
        hf.data_ptr(), w_bf16.data_ptr(), tgts.data_ptr(),
        lse.contiguous().data_ptr(), tile_max.contiguous().data_ptr(),
        row_scale.contiguous().data_ptr(), z_mult.contiguous().data_ptr(),
        gh.data_ptr(), T, V, D, int(tile_v),
        float(logit_scale), float(softcap), float(skip_thresh), nt,
    )
    return gh
