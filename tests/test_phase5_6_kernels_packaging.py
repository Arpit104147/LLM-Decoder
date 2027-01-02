"""Phase 5 & Phase 6 verification: 12 native C SIMD kernels, gpu_ops, native_core args & packaging hygiene."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import torch
from gguf import GGMLQuantizationType as QT, quants as gq

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cpu_ops
import gguf_core as core
import gpu_ops
import kquants
import native_core as nc


class TestPhase5And6(unittest.TestCase):
    def test_all_12_native_c_kernels_fwd_bwd_and_nan(self):
        self.assertTrue(cpu_ops.HAS_NATIVE_CPU_KERNELS, f"Native C kernels failed to load: {cpu_ops.status()}")
        self.assertEqual(len(cpu_ops.SUPPORTED_NATIVE_QUANTS), 12)
        rng = np.random.default_rng(7)
        N, K = 16, 256
        for qn in sorted(cpu_ops.SUPPORTED_NATIVE_QUANTS):
            w_f = (rng.standard_normal((N, K)).astype(np.float32) * 0.08)
            if qn == "F16":
                w_raw = w_f.astype(np.float16).view(np.uint8).reshape(N, -1)
                w_ref = w_f.astype(np.float16).astype(np.float32)
            elif qn == "BF16":
                b16 = (np.ascontiguousarray(w_f).view(np.uint32) >> 16).astype(np.uint16)
                w_raw = b16.view(np.uint8).reshape(N, -1)
                w_ref = (b16.astype(np.uint32) << 16).view(np.float32).reshape(N, K)
            elif qn in kquants.ENCODERS:
                w_raw = kquants.quantize_blocks(w_f.reshape(-1, 256), qn).reshape(N, -1)
                w_ref = gq.dequantize(w_raw, QT[qn]).reshape(N, K).astype(np.float32)
            else:
                w_raw = gq.quantize(w_f.reshape(-1, 32), QT[qn]).reshape(N, -1)
                w_ref = gq.dequantize(w_raw, QT[qn]).reshape(N, K).astype(np.float32)

            for M in (1, 4, 7):
                x = torch.from_numpy(rng.standard_normal((M, K)).astype(np.float32))
                g = torch.from_numpy(rng.standard_normal((M, N)).astype(np.float32))
                w_t = torch.from_numpy(w_ref)
                y_nat = cpu_ops.linear_fwd_raw(x, w_raw, qn, N, K)
                y_ref = x @ w_t.T
                rel_f = float((y_nat - y_ref).norm() / (y_ref.norm() + 1e-8))
                self.assertLess(rel_f, 0.02, f"{qn} M={M} fwd rel err {rel_f}")

                dx_nat = cpu_ops.linear_bwd_x_raw(g, w_raw, qn, N, K)
                dx_ref = g @ w_t
                rel_b = float((dx_nat - dx_ref).norm() / (dx_ref.norm() + 1e-8))
                self.assertLess(rel_b, 0.02, f"{qn} M={M} bwd rel err {rel_b}")

            # IEEE-754 NaN propagation
            x_nan = torch.zeros((2, K), dtype=torch.float32)
            x_nan[1, 5] = float("nan")
            y_nan = cpu_ops.linear_fwd_raw(x_nan, w_raw, qn, N, K)
            self.assertFalse(torch.isnan(y_nan[0]).any(), f"{qn} row 0 unexpectedly NaN")
            self.assertTrue(torch.isnan(y_nan[1]).all(), f"{qn} failed to propagate NaN")

    def test_gpu_ops_and_native_core_args(self):
        info = gpu_ops.device_info()
        self.assertIn(info["device"], ("cpu", "cuda", "mps"))
        rng = np.random.default_rng(3)
        w = rng.standard_normal((8, 64)).astype(np.float32) * 0.1
        raw = gq.quantize(w.reshape(-1, 32), QT.Q4_0).reshape(8, -1)
        lin = gpu_ops.GPUQuantLinear(raw, "Q4_0", 8, 64, device="cpu")
        x = torch.from_numpy(rng.standard_normal((2, 64)).astype(np.float32))
        y = lin(x)
        ref = x @ torch.from_numpy(gq.dequantize(raw, QT.Q4_0).reshape(8, 64).astype(np.float32)).T
        self.assertLess(float((y - ref).abs().max()), 1e-4)

        args_nr = nc.build_server_args("/bin/llama-server", "/tmp/m.gguf", 9000, 1024, no_repack=True, gpu_layers=0, mmproj="/tmp/mm.gguf")
        self.assertIn("--no-repack", args_nr)
        self.assertIn("--mmproj", args_nr)
        self.assertIn("--device", args_nr)
        args_gpu = nc.build_server_args("/bin/llama-server", "/tmp/m.gguf", 9000, 1024, no_repack=False, gpu_layers=20)
        self.assertNotIn("--device", args_gpu)
        self.assertNotIn("--no-repack", args_gpu)

    def test_phase6_packaging_hygiene(self):
        reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        for pkg in ("gguf", "numpy", "flask", "jinja2", "torch"):
            self.assertIn(pkg, reqs, f"Missing {pkg} in requirements.txt")
        sh = (ROOT / "packaging" / "build_appimage.sh").read_text(encoding="utf-8")
        self.assertIn("cpu_kernels.c", sh)
        self.assertIn("libllmd_cpu_portable.so", sh)
        r = subprocess.run(["bash", "-n", str(ROOT / "packaging" / "build_appimage.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(cpu_ops._shared_lib_ext("linux"), ".so")
        self.assertEqual(cpu_ops._shared_lib_ext("darwin"), ".dylib")
        self.assertEqual(cpu_ops._shared_lib_ext("win32"), ".dll")
        self.assertIn("LLM-Decoder", str(cpu_ops._kernel_cache_dir("win32")))
        self.assertIn("Library/Caches", str(cpu_ops._kernel_cache_dir("darwin")))


if __name__ == "__main__":
    unittest.main()
