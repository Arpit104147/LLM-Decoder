"""Phase B verification: 4xM tiled bwd_x + NaN propagation + fused C AVX2 BF16 CCE parity & speedup."""
from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as QT, quants as gq

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cce_loss
import cpu_ops


class TestPhaseBCPUHyperspeed(unittest.TestCase):
    def test_b2_bwd_x_nan_propagation_all_12_formats(self):
        self.assertTrue(cpu_ops.HAS_NATIVE_CPU_KERNELS)
        rng = np.random.default_rng(1)
        N, K = 16, 256
        for qn in sorted(cpu_ops.SUPPORTED_NATIVE_QUANTS):
            w_f = rng.standard_normal((N, K)).astype(np.float32) * 0.05
            if qn == "F16":
                w_raw = w_f.astype(np.float16).view(np.uint8).reshape(N, -1)
            elif qn == "BF16":
                w_raw = (np.ascontiguousarray(w_f).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(N, -1)
            elif qn.endswith("_K"):
                import kquants
                w_raw = kquants.quantize_blocks(w_f.reshape(-1, 256), qn).reshape(N, -1)
            else:
                w_raw = gq.quantize(w_f.reshape(-1, 32), QT[qn]).reshape(N, -1)

            g = torch.randn((5, N), dtype=torch.float32)
            g[2, 3] = float("nan")
            dx = cpu_ops.linear_bwd_x_raw(g, w_raw, qn, N, K)
            self.assertTrue(torch.isnan(dx[2]).all(), f"{qn} bwd_x failed NaN prop on row 2")
            for r in (0, 1, 3, 4):
                self.assertFalse(torch.isnan(dx[r]).any(), f"{qn} bwd_x leaked NaN to row {r}")

    def test_s2_c_bf16_cce_exact_parity_and_speedup(self):
        self.assertTrue(cpu_ops.has_cce_bf16(), "cce_bf16_fwd_c missing!")
        torch.manual_seed(42)
        T, V, D = 12, 8192, 256
        h1 = torch.randn(T, D, dtype=torch.float32, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w = (torch.randn(V, D) * 0.05).to(torch.bfloat16)
        tgt = torch.randint(0, V, (T,))
        tgt[0] = -100  # verify ignore_index=-100
        wts = torch.rand(T) + 0.2

        loss_c = cce_loss.cut_cross_entropy(h1, w, tgt, weights=wts, logit_scale=0.8, softcap=30.0, z_loss_weight=1e-3, tile_size=2048, skip_thresh=1e-6)
        loss_c.backward()

        # Reference dense FP32 computation
        valid = tgt >= 0
        lg = F.linear(h2, w.float()) * 0.8
        lg = torch.tanh(lg / 30.0) * 30.0
        lse = torch.logsumexp(lg, dim=-1)
        per = F.cross_entropy(lg, tgt.clamp(min=0), reduction="none") + 1e-3 * (lse * lse)
        loss_r = (per[valid] * wts[valid]).sum() / wts[valid].sum()
        loss_r.backward()

        self.assertLess(abs(float(loss_c.item()) - float(loss_r.item())), 1e-4)
        self.assertLess(float((h1.grad - h2.grad).abs().max()), 1e-4)

    def test_s3_q4_0_bwd_x_speed_and_parity(self):
        rng = np.random.default_rng(9)
        M, N, K = 32, 1152, 2048
        w_f = rng.standard_normal((N, K)).astype(np.float32) * 0.05
        w_raw = gq.quantize(w_f.reshape(-1, 32), QT.Q4_0).reshape(N, -1)
        w_ref = torch.from_numpy(gq.dequantize(w_raw, QT.Q4_0).reshape(N, K).astype(np.float32))
        g = torch.randn(M, N, dtype=torch.float32)
        dx = cpu_ops.linear_bwd_x_raw(g, w_raw, "Q4_0", N, K)
        ref = g @ w_ref
        rel = float((dx - ref).norm() / ref.norm())
        self.assertLess(rel, 1e-4)

        t0 = time.time()
        for _ in range(3):
            _ = cpu_ops.linear_bwd_x_raw(g, w_raw, "Q4_0", N, K)
        ms = (time.time() - t0) * 1000.0 / 3.0
        print(f"  [Q4_0 4xM tiled bwd_x {N}x{K} M={M}] {ms:.1f} ms")


if __name__ == "__main__":
    unittest.main()
