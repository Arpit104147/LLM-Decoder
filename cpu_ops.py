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
    return bool(lib.llmd_has_avx_vnni())


def _build_or_load() -> ctypes.CDLL | None:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    global _LIB, _HAS_AVXVNNI, _INIT_DONE, _INIT_ERROR
    if _INIT_DONE:
        return _LIB
    _INIT_DONE = True
    ext = _shared_lib_ext()
    bundled = _KERNEL_DIR / f"libllmd_cpu_portable{ext}"
    cc = shutil.which("gcc") or shutil.which("clang")
    # 1. Try JIT -march=native into user-writable cache dir when compiler & source exist (safe inside read-only AppImage!)
    if _KERNEL_SRC.is_file() and cc:
        try:
            src_bytes = _KERNEL_SRC.read_bytes()
            tag = hashlib.sha256(src_bytes + cc.encode("utf-8")).hexdigest()[:16]
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            so_path = _CACHE_DIR / f"libllmd_cpu_{tag}{ext}"
            if not so_path.is_file():
                tmp_so = _CACHE_DIR / f".libllmd_cpu_{tag}_{os.getpid()}.tmp{ext}"
                is_mac = sys.platform == "darwin"
                flags = ["-O3", "-shared", "-fPIC"]
                if not is_mac:
                    flags.extend(["-march=native", "-fopenmp"])
                elif platform.machine().lower() in ("arm64", "aarch64"):
                    flags.append("-mcpu=apple-m1")
                cmd = [cc, *flags, str(_KERNEL_SRC), "-o", str(tmp_so), "-lm"]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if proc.returncode != 0 and "-fopenmp" in flags:
                    # Retry cleanly without OpenMP (e.g. minimal clang/mingw installs)
                    flags = [f for f in flags if f != "-fopenmp"]
                    cmd = [cc, *flags, str(_KERNEL_SRC), "-o", str(tmp_so), "-lm"]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if proc.returncode == 0:
                    os.replace(tmp_so, so_path)
                else:
                    tmp_so.unlink(missing_ok=True)
                    _INIT_ERROR = proc.stderr.strip()[-400:]
            if so_path.is_file():
                lib = ctypes.CDLL(str(so_path))
                _HAS_AVXVNNI = _register_lib(lib)
                _LIB = lib
                return lib
        except Exception as ex:
            _INIT_ERROR = str(ex)
    # 2. Fallback to prebuilt portable bundled library (AppImage / Windows / macOS installers)
    if bundled.is_file():
        try:
            lib = ctypes.CDLL(str(bundled))
            _HAS_AVXVNNI = _register_lib(lib)
            _LIB = lib
            _INIT_ERROR = None
            return lib
        except Exception as ex:
            _INIT_ERROR = str(ex)
    if not _INIT_ERROR:
        _INIT_ERROR = "no C compiler (gcc/clang) or bundled kernel library found"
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
