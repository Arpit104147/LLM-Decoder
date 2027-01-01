"""Phase F verification: DARE sparsification, TIES-Merging & multi-adapter composer."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf_core as core
import lora_core as lrc
import merge_core as mgc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestMergeCore(unittest.TestCase):
    def test_dare_expectation_unbiased(self):
        rng = np.random.default_rng(5)
        d = (rng.standard_normal((64, 64)) * 0.3).astype(np.float32)
        acc = np.zeros_like(d)
        n_seeds = 400
        for s in range(n_seeds):
            acc += mgc.dare_sparsify(d, drop_prob=0.5, seed=s)
        mean_est = acc / float(n_seeds)
        rel_err = float(np.linalg.norm(mean_est - d) / np.linalg.norm(d))
        self.assertLess(rel_err, 0.08, f"DARE unbiased expectation check rel_err={rel_err}")

    def test_ties_resolves_opposite_sign_conflicts(self):
        # Two adapters strongly agree positive (+2, +2), one weak negative (-0.5)
        d1 = np.array([[2.0, -3.0]], dtype=np.float32)
        d2 = np.array([[2.0,  0.5]], dtype=np.float32)
        d3 = np.array([[-0.5, -3.0]], dtype=np.float32)
        merged = mgc.merge_deltas([d1, d2, d3], method="ties", density=1.0)
        # Col 0 elects + -> avg(2, 2) = 2.0 (weak -0.5 ignored!)
        # Col 1 elects - -> avg(-3, -3) = -3.0 (weak +0.5 ignored!)
        self.assertAlmostEqual(float(merged[0, 0]), 2.0, places=5)
        self.assertAlmostEqual(float(merged[0, 1]), -3.0, places=5)

    def test_compose_two_saved_adapters_and_export(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = write_smollm2_mini_gguf(tmp_path / "m_comp.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                rng = np.random.default_rng(1)
                for nm in ("a1", "a2"):
                    adir = lrc.adapters_dir(ws) / nm
                    adir.mkdir(parents=True, exist_ok=True)
                    a = (rng.standard_normal((4, 64)) * 0.05).astype(np.float32)
                    b = (rng.standard_normal((64, 4)) * 0.05).astype(np.float32)
                    np.savez(adir / "adapter_weights.npz", n=np.array(1), rank=np.array(4), scale=np.array(1.0, np.float32),
                             tensor0=np.array("blk.0.attn_output.weight"), lora_a0=a, lora_b0=b)
                    (adir / "adapter_meta.json").write_text(json.dumps({"name": nm, "arch": "llama", "rank": 4}), encoding="utf-8")

                meta = mgc.compose_adapters(ws, ["a1", "a2"], weights=[0.6, 0.4], method="dare_ties", density=0.6, dare_drop=0.2, out_name="merged_12")
                self.assertEqual(meta["name"], "merged_12")
                exp = lrc.export_lora_gguf(ws, "merged_12", dtype="F16")
                self.assertTrue(Path(exp["path"]).is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
