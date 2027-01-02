"""Phase 7 verification: APOLLO-Mini, APOLLO, GaLore, AdaLOMO, ReLoRA full-parameter FT & CPT."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataset_core as dsc
import full_ft_core as ffc
import gguf_core as core
from gguf import GGUFReader
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestPhase7FullFT(unittest.TestCase):
    def test_all_5_full_ft_modes_reduce_loss_and_save_memory(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = write_smollm2_mini_gguf(tmp / "m.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                mix_sft = {
                    "train": [
                        dsc.CanonicalExample(
                            ex_id=f"f:{i}", source_id="f", category="F", kind="qa",
                            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "123 123"}],
                        )
                        for i in range(4)
                    ],
                }
                for mode, obj in (
                    ("apollo_mini", "sft"),
                    ("apollo", "sft"),
                    ("galore", "cpt"),
                    ("adalomo", "sft"),
                    ("relora", "cpt"),
                ):
                    cfg = ffc.FullFTConfig(
                        name=f"t_{mode}", mode=mode, objective=obj,
                        rank=4, learning_rate=5e-3 if mode != "relora" else 8e-3,
                        epochs=4, max_steps=10, max_seq_len=32,
                        relora_cycles=2, relora_steps_per_cycle=5,
                        grad_checkpoint=(mode in ("apollo_mini", "adalomo")),
                    )
                    res = ffc.train_full_parameters(ws, mix_sft, cfg, log=lambda m: None)
                    self.assertIsNotNone(res["final_loss"], mode)
                    self.assertLess(res["final_loss"], res["init_loss"] * 0.9, f"{mode} ({obj}) didn't learn: {res['init_loss']} -> {res['final_loss']}")
                    out_p = Path(res["export_path"])
                    self.assertTrue(out_p.is_file(), f"{mode} missing export")
                    r = GGUFReader(str(out_p))
                    del r
                    if mode in ("apollo_mini", "adalomo"):
                        self.assertLess(res["optimizer_state_bytes"], res["adamw_ref_state_bytes"] * 0.35, f"{mode} state too large")


if __name__ == "__main__":
    unittest.main()
