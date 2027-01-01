"""Phase D verification: LISA/BAdam, Sparse Hot-Expert MoE LoRA, and Forward-Only / Zero-Restart Basis-LoZO."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import block_opt
import dataset_core as dsc
import gguf_core as core
import inspect_core as ic
import lora_core as lrc
import moe_lora
import tests.test_trace_arch as ta
import zo_core
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestScaleEngines(unittest.TestCase):
    def test_lisa_badam_rotates_blocks_and_caps_active_params(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = write_smollm2_mini_gguf(tmp_path / "lisa.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                try:
                    mix = {
                        "train": [
                            dsc.CanonicalExample(
                                ex_id=f"l:{i}", source_id="l", category="Q", kind="qa",
                                messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "123"}],
                            )
                            for i in range(6)
                        ],
                        "val": [], "per_source": [],
                    }
                    cfg = lrc.LoraTrainConfig(
                        name="lisa_t", rank=4, lora_alpha=8.0,
                        target_modules=["q_proj", "down_proj"], target_layers=[0, 1, 2],
                        learning_rate=5e-3, max_seq_len=48, protect_normal=False,
                    )
                    res = block_opt.train_lisa_badam(
                        ws, mix, cfg, active_layers_per_block=1, block_steps=4, schedule="importance", log=lambda m: None
                    )
                    self.assertEqual(res["method"], "lisa_badam")
                    self.assertLessEqual(res["max_active_params"], res["total_lora_params"] * 0.5)
                    self.assertEqual(len(res["history"]), 12)
                finally:
                    lrc.release_base_model()

    def test_moe_sparse_lora_freezes_cold_experts_byte_for_byte(self):
        spec = ta.FAMILIES["qwen3moe"]
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = tmp_path / "q3moe.gguf"
            ta.writer_for(spec)(spec, gp, seed=9)
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                mix = {
                    "train": [
                        dsc.CanonicalExample(ex_id=f"m:{i}", source_id="m", category="T", kind="text", text="1 2 3 4 5 6")
                        for i in range(4)
                    ],
                    "val": [], "per_source": [],
                }
                cfg = lrc.LoraTrainConfig(
                    name="moe_t", rank=4, lora_alpha=8.0, target_layers=[2],
                    learning_rate=3e-3, epochs=2, max_seq_len=32, protect_normal=False,
                )
                meta = moe_lora.train_moe_lora(ws, mix, cfg, top_experts_per_layer=2, log=lambda m: None)
                self.assertEqual(meta["method"], "moe_sparse_lora")
                self.assertEqual(len(meta["hot_experts_by_layer"]["2"]), 2)
                hot = set(meta["hot_experts_by_layer"]["2"])
                cold = [e for e in range(8) if e not in hot]
                self.assertTrue(len(cold) >= 6)

                # Export merged GGUF and verify ALL cold experts are 100% untouched!
                merged = tmp_path / "q3moe_merged.gguf"
                core.export_gguf(ws, out_path=merged, log=lambda m: None, exact=True, record=False)
                r0 = GGUFReader(str(gp))
                r1 = GGUFReader(str(merged))
                try:
                    t0 = next(t for t in r0.tensors if t.name == "blk.2.ffn_down_exps.weight").data
                    t1 = next(t for t in r1.tensors if t.name == "blk.2.ffn_down_exps.weight").data
                    for e_cold in cold:
                        self.assertTrue(np.array_equal(t0[e_cold], t1[e_cold]), f"Cold expert {e_cold} was modified!")
                    any_hot_changed = any(not np.array_equal(t0[e_h], t1[e_h]) for e_h in hot)
                    self.assertTrue(any_hot_changed, "Expected at least one hot expert slice to change!")
                finally:
                    del r0, r1

    def test_lozo_forward_only_and_zero_restart_llama_basis(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = write_smollm2_mini_gguf(tmp_path / "lozo.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                try:
                    mix = {
                        "train": [
                            dsc.CanonicalExample(
                                ex_id=f"z:{i}", source_id="z", category="Q", kind="qa",
                                messages=[{"role": "user", "content": "mars"}, {"role": "assistant", "content": "venus"}],
                            )
                            for i in range(4)
                        ],
                        "val": [], "per_source": [],
                    }
                    cfg = lrc.LoraTrainConfig(
                        name="lozo_t", rank=4, lora_alpha=8.0, target_layers=[2],
                        target_modules=["q_proj", "down_proj"], max_seq_len=48, protect_normal=False,
                    )
                    res_a = zo_core.train_lozo_mezo_forward(ws, mix, cfg, steps=6, eps=1e-2, lr=2e-2, log=lambda m: None)
                    self.assertEqual(res_a["method"], "lozo_forward_only")
                    self.assertEqual(len(res_a["history"]), 6)

                    if ic.find_llama_server() is not None:
                        res_b = zo_core.train_basis_lozo_llama(
                            ws, [([1, 4, 8, 12, 16], 3)],
                            name="blozo_t", n_basis=2, steps=2, target_layers=[2], log=lambda m: None,
                        )
                        self.assertEqual(res_b["method"], "basis_lozo_llama_zero_restart")
                        self.assertTrue(Path(res_b["lora_gguf"]).is_file())
                finally:
                    lrc.release_base_model()


if __name__ == "__main__":
    unittest.main(verbosity=2)
