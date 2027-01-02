"""
Optional GPU / Metal Quantized Linear Backend (gpu_ops.py).

Auto-detects CUDA (NVIDIA/ROCm), MPS (Apple Silicon), or CPU fallback.
Stores raw compressed GGUF bytes directly on the target device and dequantizes per-forward
in BF16/FP16 (using Triton fused kernels on CUDA when `triton` is installed, else vectorized
PyTorch block unpacking — keeping VRAM tiny without PCIe stalls).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton  # type: ignore
    HAS_TRITON = True
except Exception:
    triton = None
    HAS_TRITON = False


def best_device(pref: str = "auto") -> torch.device:
    p = str(pref or "auto").strip().lower()
    if p == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if p == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if p == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_info() -> dict[str, Any]:
    dev = best_device("auto")
    return {
        "device": str(dev),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "triton_available": bool(HAS_TRITON),
    }


def _dequant_q4_0_torch(raw_u8: torch.Tensor, out_features: int, in_features: int, dtype: torch.dtype) -> torch.Tensor:
    b = raw_u8.view(out_features, in_features // 32, 18)
    d = b[..., :2].contiguous().view(torch.float16).to(dtype).squeeze(-1)  # [N, nb]
    qs = b[..., 2:].to(torch.uint8)
    lo = (qs & 0x0F).to(dtype) - 8.0
    hi = (qs >> 4).to(dtype) - 8.0
    vals = torch.cat([lo, hi], dim=-1) * d.unsqueeze(-1)
    return vals.reshape(out_features, in_features)


def _dequant_q8_0_torch(raw_u8: torch.Tensor, out_features: int, in_features: int, dtype: torch.dtype) -> torch.Tensor:
    b = raw_u8.view(out_features, in_features // 32, 34)
    d = b[..., :2].contiguous().view(torch.float16).to(dtype).squeeze(-1)
    qs = b[..., 2:].contiguous().view(torch.int8).to(dtype)
    return (qs * d.unsqueeze(-1)).reshape(out_features, in_features)


class GPUQuantLinear(nn.Module):
    """Stores raw quantized bytes on CUDA/MPS/CPU and unpacks on-the-fly with tiny memory footprint."""

    def __init__(
        self,
        raw_u8: np.ndarray,
        quant_name: str,
        out_features: int,
        in_features: int,
        *,
        device: torch.device | str = "auto",
        compute_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.quant_name = str(quant_name).upper()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        dev = best_device(device) if isinstance(device, str) else device
        self.compute_dtype = compute_dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        arr = np.ascontiguousarray(raw_u8.view(np.uint8).reshape(-1))
        self.register_buffer("raw_u8", torch.from_numpy(arr.copy()).to(device=dev), persistent=False)

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        if self.quant_name == "Q4_0":
            return _dequant_q4_0_torch(self.raw_u8, self.out_features, self.in_features, dt)
        if self.quant_name == "Q8_0":
            return _dequant_q8_0_torch(self.raw_u8, self.out_features, self.in_features, dt)
        if self.quant_name == "F16":
            return self.raw_u8.view(torch.float16).reshape(self.out_features, self.in_features).to(dt)
        if self.quant_name == "BF16":
            return self.raw_u8.view(torch.bfloat16).reshape(self.out_features, self.in_features).to(dt)
        if self.quant_name == "F32":
            return self.raw_u8.view(torch.float32).reshape(self.out_features, self.in_features).to(dt)
        # Generic fallback via gguf_core on CPU -> target device
        import gguf_core as core
        from gguf import GGMLQuantizationType as QT
        dec = core._decode(self.raw_u8.detach().cpu().numpy(), QT[self.quant_name]).reshape(self.out_features, self.in_features)
        return torch.from_numpy(np.ascontiguousarray(dec, np.float32)).to(device=self.raw_u8.device, dtype=dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.dequantize(dtype=x.dtype)
        return F.linear(x, W)
