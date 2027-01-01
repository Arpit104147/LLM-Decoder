"""Phase G verification: word-boundary token_f1 fix, Shannon effective rank, gradient conflict, Experiment Card."""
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
import research_core as rsc
import verify_core as vfc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestResearchCore(unittest.TestCase):
    def test_token_f1_word_boundary_fixes_ae_false_positive(self):
        # Exact regression from loraplus_30 benchmark: "ae" must NOT match inside "aetheron"!
        self.assertEqual(vfc.token_f1("The two-letter symbol for Aetheron on charts is F.", "Ae"), 0.0)
        self.assertEqual(vfc.token_f1("The chemical symbol for Aetheron is Ae.", "Ae"), 1.0)
        self.assertEqual(vfc.token_f1("The capital of France is Paris.", "Paris"), 1.0)

    def test_effective_rank_and_gradient_conflict(self):
        self.assertAlmostEqual(rsc.effective_rank(np.array([5.0, 0.0, 0.0, 0.0])), 1.0, places=4)
        self.assertAlmostEqual(rsc.effective_rank(np.array([2.0, 2.0, 2.0, 2.0])), 4.0, places=4)
        gc_m = rsc.gradient_conflict_matrix({
            "math": np.array([1.0, 0.0]),
            "code": np.array([-1.0, 0.0]),
            "chat": np.array([0.0, 1.0]),
        })
        self.assertAlmostEqual(gc_m["cosine_matrix"][1][2], -1.0, places=4)
        self.assertAlmostEqual(gc_m["cosine_matrix"][0][1], 0.0, places=4)

    def test_diagnostics_and_experiment_card(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = write_smollm2_mini_gguf(tmp_path / "m_res.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                adir = lrc.adapters_dir(ws) / "diag_a"
                adir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(3)
                a = rng.standard_normal((4, 64)).astype(np.float32) * 0.05
                b = rng.standard_normal((64, 4)).astype(np.float32) * 0.05
                np.savez(adir / "adapter_weights.npz", n=np.array(1), rank=np.array(4), scale=np.array(1.0, np.float32),
                         tensor0=np.array("blk.1.attn_output.weight"), lora_a0=a, lora_b0=b)
                (adir / "adapter_meta.json").write_text(json.dumps({"name": "diag_a", "arch": "llama", "rank": 4, "config": {}}), encoding="utf-8")

                diag = rsc.adapter_diagnostics(ws, "diag_a")
                self.assertGreater(diag["mean_effective_rank"], 1.0)
                self.assertLessEqual(diag["mean_effective_rank"], 4.001)
                self.assertIn("1", diag["layerwise_frobenius"])

                card = rsc.export_experiment_card(ws, "diag_a")
                json.dumps(card["card"], allow_nan=False)
                self.assertIn("diag_a", card["markdown"])
                self.assertIn("\\\\", card["latex_row"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
