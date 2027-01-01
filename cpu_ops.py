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
import shutil
import subprocess
from typing import Any

import numpy as np

try:
    import torch
    TORCH_OK = True
except ImportError:  # pragma: no cover
    torch = None
    TORCH_OK = False

_KERNEL_SRC = Path(__file__).resolve().parent / "kernels" / "cpu_kernels.c"
_CACHE_DIR = Path.home() / ".cache" / "llm-decoder"
SUPPORTED_NATIVE_QUANTS = frozenset(("Q4_0", "Q8_0", "Q4_K", "Q6_K"))
_ALIGN_REQ = {"Q4_0": 32, "Q8_0": 32, "Q4_K": 256, "Q6_K": 256}

_LIB: ctypes.CDLL | None = None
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


def _build_or_load() -> ctypes.CDLL | None:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    global _LIB, _HAS_AVXVNNI, _INIT_DONE, _INIT_ERROR
    if _INIT_DONE:
        return _LIB
    _INIT_DONE = True
    if not _KERNEL_SRC.is_file():
        _INIT_ERROR = "cpu_kernels.c not found"
        return None
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        _INIT_ERROR = "no C compiler (gcc/clang) found"
        return None
    try:
        src_bytes = _KERNEL_SRC.read_bytes()
        tag = hashlib.sha256(src_bytes + cc.encode("utf-8")).hexdigest()[:16]
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        so_path = _CACHE_DIR / f"libllmd_cpu_{tag}.so"
        if not so_path.is_file():
            tmp_so = _CACHE_DIR / f".libllmd_cpu_{tag}_{os.getpid()}.tmp.so"
            cmd = [
                cc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                str(_KERNEL_SRC), "-o", str(tmp_so), "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                tmp_so.unlink(missing_ok=True)
                _INIT_ERROR = proc.stderr.strip()[-400:]
                return None
            os.replace(tmp_so, so_path)
        lib = ctypes.CDLL(str(so_path))
        gemm_args = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        for fn in (
            "q4_0_gemm_fwd", "q4_0_gemm_bwd_x",
            "q8_0_gemm_fwd", "q8_0_gemm_bwd_x",
            "q4_k_gemm_fwd", "q4_k_gemm_bwd_x",
            "q6_k_gemm_fwd", "q6_k_gemm_bwd_x",
        ):
            fobj = getattr(lib, fn)
            fobj.argtypes = gemm_args
            fobj.restype = None
        lib.llmd_has_avx_vnni.argtypes = []
        lib.llmd_has_avx_vnni.restype = ctypes.c_int
        _HAS_AVXVNNI = bool(lib.llmd_has_avx_vnni())
        _LIB = lib
        return lib
    except Exception as ex:
        _INIT_ERROR = str(ex)
        return None


_build_or_load()
HAS_NATIVE_CPU_KERNELS: bool = _LIB is not None
HAS_AVX_VNNI: bool = _HAS_AVXVNNI


def status() -> dict[str, Any]:
    return {
        "has_native_cpu_kernels": HAS_NATIVE_CPU_KERNELS,
        "has_avx_vnni": HAS_AVX_VNNI,
        "supported_quants": sorted(SUPPORTED_NATIVE_QUANTS),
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
