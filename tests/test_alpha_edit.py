"""Phase E verification: O(r*d) Thin-SVD Frequent-Directions AlphaEdit null-space protection."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import alpha_edit as ae
import gguf_core as core


class TestAlphaEdit(unittest.TestCase):
    def test_implicit_projection_matches_dense_projector(self):
        rng = np.random.default_rng(7)
        d, n, m = 256, 20, 8
        K0 = rng.standard_normal((d, n))
        M = rng.standard_normal((m, d))
        U_r, _S = ae.fit_thin_basis(K0, max_rank=64)
        # Orthonormality & nullity check
        self.assertLess(float(np.linalg.norm(U_r.T @ U_r - np.eye(U_r.shape[1]))), 1e-10)
        got = ae.proj_null_np(M, U_r)
        P_dense = np.eye(d) - U_r @ U_r.T
        ref = M @ P_dense
        self.assertLess(float(np.linalg.norm(got - ref)), 1e-10)
        self.assertLess(float(np.linalg.norm(got @ K0)), 1e-10)

    def test_woodbury_alpha_edit_solve_exact_and_zero_leak(self):
        rng = np.random.default_rng(11)
        d_out, d_in, n0, n1 = 64, 128, 16, 6
        W = rng.standard_normal((d_out, d_in)) * 0.1
        K0 = rng.standard_normal((d_in, n0))
        K1 = rng.standard_normal((d_in, n1))
        R = rng.standard_normal((d_out, n1)) * 0.2
        U_r, _S = ae.fit_thin_basis(K0, max_rank=32)

        delta = ae.alpha_edit_solve(R, K1, U_r, reg=1e-2)
        # Proof of invariance: (W + Delta) @ K0 == W @ K0 identically!
        self.assertLess(float(np.linalg.norm(((W + delta) @ K0) - (W @ K0))), 1e-10)

        # Match dense (P K1 K1^T P + reg I)^-1 formulation
        P = np.eye(d_in) - U_r @ U_r.T
        delta_dense = R @ K1.T @ P @ np.linalg.inv(P @ K1 @ K1.T @ P + 1e-2 * np.eye(d_in))
        self.assertLess(float(np.linalg.norm(delta - delta_dense)), 1e-8)

    def test_sequential_5_batch_lifelong_protection(self):
        rng = np.random.default_rng(19)
        d_out, d_in = 32, 128
        W0 = rng.standard_normal((d_out, d_in)) * 0.1
        K_anchor = rng.standard_normal((d_in, 8))
        V_anchor = W0 @ K_anchor

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(core, "WORKSPACES", Path(td)):
                ws = "seq_ws"
                (Path(td) / ws).mkdir(parents=True)
                bank = ae.NullSpaceBank(ws, sketch_rank=64)
                bank.update("blk.0.ffn_down.weight", K_anchor)

                W = W0.copy()
                recorded_keys = []
                recorded_vals = []
                for step in range(5):
                    K_new = rng.standard_normal((d_in, 2))
                    V_target = rng.standard_normal((d_out, 2)) * 0.5
                    R = V_target - (W @ K_new)
                    U_r, _S = bank.get("blk.0.ffn_down.weight")
                    delta = ae.alpha_edit_solve(R, K_new, U_r, reg=1e-4)
                    W = W + delta
                    # Anchor AND every previous edit batch MUST stay completely unchanged!
                    self.assertLess(float(np.linalg.norm(W @ K_anchor - V_anchor)), 1e-5)
                    for pk, pv in zip(recorded_keys, recorded_vals):
                        self.assertLess(float(np.linalg.norm(W @ pk - pv)), 1e-4)
                    recorded_keys.append(K_new)
                    recorded_vals.append(W @ K_new)
                    bank.update("blk.0.ffn_down.weight", K_new)


if __name__ == "__main__":
    unittest.main(verbosity=2)
