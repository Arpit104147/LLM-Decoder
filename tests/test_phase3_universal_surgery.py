"""Phase 3 verification: universal surgical editing (scaled weights, normed MoE, Gemma 4, Mamba, RWKV)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fix_core as fc


class TestPhase3UniversalSurgery(unittest.TestCase):
    def test_scaled_weight_reparameterization_exact(self):
        rng = np.random.default_rng(0)
        W = rng.standard_normal((16, 24)) * 0.1
        scale = rng.uniform(0.2, 3.0, size=(16,))
        d_eff = rng.standard_normal((16, 24)) * 0.05
        d_stored = fc.apply_scale_reparam(d_eff, scale)
        W_eff_before = W * scale[:, None]
        W_eff_after = (W + d_stored) * scale[:, None]
        self.assertLess(float(np.max(np.abs((W_eff_after - W_eff_before) - d_eff))), 1e-12)

    def test_post_norm_moe_gauss_newton_inversion(self):
        rng = np.random.default_rng(1)
        d = 64
        y = rng.standard_normal(d)
        gamma = rng.uniform(0.8, 1.3, size=d)
        dy_true = rng.standard_normal(d) * 0.15
        z_t = gamma * (y + dy_true) / np.sqrt(np.mean((y + dy_true) ** 2) + 1e-6)
        dy_sol = fc.invert_post_norm_delta(y, z_t, gamma, eps=1e-6, iters=6)
        z_sol = gamma * (y + dy_sol) / np.sqrt(np.mean((y + dy_sol) ** 2) + 1e-6)
        self.assertLess(float(np.linalg.norm(z_t - z_sol)), 1e-5)

    def test_universal_target_gemma4_mamba_rwkv(self):
        class _Dummy:
            n_layer = 2
            attribution_exact = False
            scaled = {"blk.0.ffn_down.weight": np.array(2.0, dtype=np.float32)}
            def __init__(self, tensors):
                self.T = tensors
            def post_norm_names(self, L):
                return (f"blk.{L}.post_attention_norm.weight", f"blk.{L}.post_ffw_norm.weight")
            def is_moe(self, L):
                return L == 1

        # Gemma 4-style scaled dense + post-normed MoE
        dg = _Dummy({
            "blk.0.ffn_down.weight": np.zeros((16, 32), np.float32),
            "blk.1.ffn_down_exps.weight": np.zeros((4, 16, 32), np.float32),
        })
        # Default refuses Gemma 4 (backward-compat with test_gemma4_fixes)
        with self.assertRaises(ValueError):
            fc.edit_target(dg, 0)
        # Universal unlocks both!
        tg0 = fc.edit_target_universal(dg, 0, "mlp")
        self.assertTrue(tg0["nonlinear"])
        self.assertIsNotNone(tg0["scale_tensor"])
        tg1 = fc.edit_target_universal(dg, 1, "mlp")
        self.assertEqual(tg1["kind"], "routed")
        self.assertEqual(tg1["post"], "blk.1.post_ffw_norm.weight")

        # Mamba (ssm_out) & RWKV (channel_mix.value)
        dm = _Dummy({"blk.0.ssm_out.weight": np.zeros((16, 32), np.float32)})
        self.assertEqual(fc.edit_target_universal(dm, 0, "mlp")["kind"], "ssm_out")
        dr = _Dummy({"blk.0.channel_mix.value.weight": np.zeros((16, 32), np.float32)})
        self.assertEqual(fc.edit_target_universal(dr, 0, "mlp")["kind"], "rwkv_ffn")

    def test_nonlinear_nullspace_solver_flips_target_preserves_protected(self):
        rng = np.random.default_rng(7)
        W0 = rng.standard_normal((16, 32)) * 0.08
        k_goal = rng.standard_normal(32)
        k_prot = rng.standard_normal((32, 3))
        scale = np.full(16, 2.5, dtype=np.float64)
        tgt_idx = 3

        def eval_fn(W_t):
            # Nonlinear RMSNorm + scalar head mimicking Gemma 4 layer_scalar
            h = W_t @ torch.tensor(k_goal, dtype=torch.float32)
            h = h / (h.pow(2).mean() + 1e-6).sqrt() * 1.4
            return F.cross_entropy(h.unsqueeze(0), torch.tensor([tgt_idx]))

        d_stored, info = fc.solve_universal_nonlinear(
            W0 * scale[:, None], k_goal, eval_fn,
            K_protect=k_prot, rank=2, steps=40, lr=0.15, reg_norm=1e-5, scale_tensor=scale,
        )
        self.assertEqual(info["mode"], "autograd")
        self.assertLess(info["protected_leak"], 1e-10)
        self.assertLess(info["final_loss"], info["init_loss"])
        h_after = (W0 + d_stored) * scale[:, None] @ k_goal
        self.assertEqual(int(np.argmax(h_after)), tgt_idx)


if __name__ == "__main__":
    unittest.main()
