"""Phase D verification: Universal all-architecture 3-tier dispatch & numerical parity vs trace_core."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf_core as core
import tests.test_trace_arch as ta
import trace_core as tc
import universal_arch as uarch


class TestUniversalArch(unittest.TestCase):
    def test_detect_arch_tier_covers_all_paradigms(self):
        self.assertEqual(uarch.detect_arch_tier("llama"), "tier1")
        self.assertEqual(uarch.detect_arch_tier("gemma3"), "tier1")
        self.assertEqual(uarch.detect_arch_tier("qwen3moe"), "tier2")
        self.assertEqual(uarch.detect_arch_tier("deepseek2"), "tier2")
        self.assertEqual(uarch.detect_arch_tier("mamba2"), "tier3")
        self.assertEqual(uarch.detect_arch_tier("rwkv7"), "tier3")
        self.assertEqual(uarch.detect_arch_tier("qwen35moe"), "tier3")
        self.assertEqual(uarch.detect_arch_tier("gemma4"), "tier3")
        self.assertEqual(uarch.detect_arch_tier("future_unknown_arch_2028"), "tier3")

    def test_tier2_qwen3moe_matches_trace_core_exact(self):
        spec = ta.FAMILIES["qwen3moe"]
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = tmp_path / "u_qwen3moe.gguf"
            ta.writer_for(spec)(spec, gp, seed=5)
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                model, _uspec, _tok, _meta, _pm, _c = uarch.load_universal_quantized_model(ws, which="original", log=lambda m: None)
                model.eval()
                ids = [1, 4, 8, 12, 16]
                with torch.no_grad():
                    lg_u = model(torch.tensor([ids], dtype=torch.long))[0].numpy()

                tc_m, _t, _m = tc.load_file(gp)
                tc_m.cpu_dot = False
                st = tc.State(tc_m.n_layer)
                xf = tc_m.forward(ids, st, tc.NullRecorder())
                lg_tc = tc_m.logits(xf)
                diff = float(np.max(np.abs(lg_u - lg_tc)))
                self.assertLess(diff, 1e-4, f"qwen3moe parity diff={diff}")

    def test_tier2_deepseek2_mla_moe_matches_trace_core_exact(self):
        spec = ta.FAMILIES.get("deepseek2") or ta.FAMILIES.get("deepseek2-mla")
        if spec is None:
            cand = [k for k in ta.FAMILIES if "deepseek" in k]
            if not cand:
                self.skipTest("No deepseek family in test_trace_arch.FAMILIES")
            spec = ta.FAMILIES[cand[0]]
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = tmp_path / "u_ds2.gguf"
            ta.writer_for(spec)(spec, gp, seed=6)
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                model, _uspec, _tok, _meta, _pm, _c = uarch.load_universal_quantized_model(ws, which="original", log=lambda m: None)
                model.eval()
                ids = [1, 3, 7, 11, 15]
                with torch.no_grad():
                    lg_u = model(torch.tensor([ids], dtype=torch.long))[0].numpy()

                tc_m, _t, _m = tc.load_file(gp)
                tc_m.cpu_dot = False
                st = tc.State(tc_m.n_layer)
                xf = tc_m.forward(ids, st, tc.NullRecorder())
                lg_tc = tc_m.logits(xf)
                diff = float(np.max(np.abs(lg_u - lg_tc)))
                self.assertLess(diff, 1e-4, f"deepseek2 MLA+MoE parity diff={diff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
