"""Phase A verification: B1 (MiLoRA+AlphaEdit zero-leak), B3/S7 (fast QR-SVD), B10/B11 fixes."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import alpha_edit as ae
import lora_core as lrc


class TestPhaseAP0Fixes(unittest.TestCase):
    def test_b1_milora_plus_alpha_edit_zero_step0_delta_and_zero_leak(self):
        rng = np.random.default_rng(0)
        d_out, d_in, r = 64, 96, 8
        K0 = rng.standard_normal((d_in, 6))
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(lrc.core, "WORKSPACES", Path(td)):
                (Path(td) / "dummy_ws").mkdir()
                bank = ae.NullSpaceBank("dummy_ws", sketch_rank=16)
                U0, _ = bank.update("blk.0.attn_q.weight", K0, persist=False)

                class _FakeMod:
                    def __init__(self):
                        self.lora_a0 = torch.randn(r, d_in)
                        self.lora_b0 = torch.randn(d_out, r) * 0.1
                        self.lora_a = self.lora_a0.clone()
                        self.lora_b = self.lora_b0.clone()

                mod = _FakeMod()
                ae.project_lora_init_nullspace([("blk.0.attn_q.weight", mod)], bank)
                # Step 0 delta MUST be exact 0!
                d0 = mod.lora_b @ mod.lora_a - mod.lora_b0 @ mod.lora_a0
                self.assertLess(float(d0.abs().max()), 1e-6)

                # Simulate 5 gradient steps + null-space projection
                K0_t = torch.from_numpy(K0.astype(np.float32))
                for _ in range(5):
                    mod.lora_a.data.add_(torch.randn_like(mod.lora_a) * 0.05)
                    mod.lora_b.data.add_(torch.randn_like(mod.lora_b) * 0.05)
                    ae.project_lora_a_nullspace([("blk.0.attn_q.weight", mod)], bank)
                    delta = mod.lora_b @ mod.lora_a - mod.lora_b0 @ mod.lora_a0
                    leak = float((delta @ K0_t).abs().max())
                    self.assertLess(leak, 1e-5, f"AlphaEdit leaked {leak} into protected K0!")

    def test_b3_s7_fast_qr_svd_exact_and_fast(self):
        rng = np.random.default_rng(7)
        m, n, r = 1152, 6912, 8
        B = rng.standard_normal((m, r)).astype(np.float32) * 0.05
        A = rng.standard_normal((r, n)).astype(np.float32) * 0.05
        B0 = rng.standard_normal((m, r)).astype(np.float32) * 0.05
        A0 = rng.standard_normal((r, n)).astype(np.float32) * 0.05
        sc = 2.0

        t0 = time.time()
        B_out, A_out = lrc._fast_qr_svd_merge(B, A, B0, A0, sc, target_rank=None)
        dt_ms = (time.time() - t0) * 1000.0
        self.assertEqual(B_out.shape, (m, 2 * r))
        self.assertEqual(A_out.shape, (2 * r, n))
        # Exact reconstruction of full-rank 2r difference!
        got = B_out @ A_out
        ref = sc * (B @ A - B0 @ A0)
        rel_err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        self.assertLess(rel_err, 1e-5, f"QR-SVD rel err {rel_err}")
        self.assertLess(dt_ms, 500.0, f"QR-SVD too slow: {dt_ms:.1f} ms")


if __name__ == "__main__":
    unittest.main()
