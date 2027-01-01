"""Offline unit tests for verify_core.py (stdlib unittest)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataset_core as dsc
import gguf_core as core
import inspect_core as ic
import lora_core as lrc
import verify_core as vfc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestVerifyCore(unittest.TestCase):
    def test_token_f1_scoring(self):
        self.assertEqual(vfc.token_f1("The capital of France is Paris.", "Paris"), 1.0)
        self.assertGreater(vfc.token_f1("hello world friend", "hello world"), 0.7)
        self.assertEqual(vfc.token_f1("banana orange", "paris france"), 0.0)

    def test_verify_adapter_and_merge_fidelity_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_vf.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                try:
                    mix = {
                        "train": [
                            dsc.CanonicalExample(
                                ex_id=f"q:{i}", source_id="q", category="Facts", kind="qa",
                                messages=[{"role": "user", "content": "123"}, {"role": "assistant", "content": "true"}],
                            )
                            for i in range(6)
                        ],
                        "val": [],
                        "per_source": [],
                    }
                    cfg = lrc.LoraTrainConfig(
                        name="vf_ad", rank=4, lora_alpha=8.0,
                        target_modules=["q_proj", "v_proj", "down_proj"],
                        target_layers=[2], learning_rate=3e-3, epochs=2,
                        micro_batch_size=2, grad_accum_steps=1, max_seq_len=48,
                        protect_normal=True, kl_weight=0.1,
                    )
                    meta = lrc.train_lora(ws, mix, cfg, log=lambda m: None)
                    # eval_qa must be auto-saved inside adapter_meta.json
                    self.assertTrue(len(meta.get("eval_qa", [])) >= 1)
                    lrc.apply_lora_to_workspace(ws, "vf_ad", computed_name="vf_patch")
                    merged = tmp_path / "vf_smart.gguf"
                    core.export_gguf(ws, out_path=merged, log=lambda m: None, exact=False, record=False, smart_quant="balanced")

                    rep = vfc.verify_adapter(
                        ws, "vf_ad",
                        eval_qa=None,  # test auto-load from adapter_meta.json!
                        anchor_prompts=["hello", "mars"],
                        merged_gguf=merged,
                        max_new=6,
                        engine="torch",
                        log=lambda m: None,
                    )
                    self.assertEqual(rep["engine"], "torch")
                    self.assertIn("retention_verdict", rep)
                    self.assertEqual(len(rep["qa_samples"]), 1)
                    self.assertEqual(len(rep["anchor_samples"]), 2)
                    self.assertIsNotNone(rep["merge_check"])
                    self.assertIn("top1_agreement_pct", rep["merge_check"])
                    json.dumps(rep, allow_nan=False)
                finally:
                    lrc.release_base_model()

    def test_verify_end_to_end_llama_server_real_binary(self):
        if ic.find_llama_server() is None:
            self.skipTest("llama-server not installed")
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_vf_srv.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                try:
                    mix = {
                        "train": [
                            dsc.CanonicalExample(
                                ex_id=f"s:{i}", source_id="s", category="Facts", kind="qa",
                                messages=[{"role": "user", "content": "mars"}, {"role": "assistant", "content": "venus"}],
                            )
                            for i in range(4)
                        ],
                        "val": [],
                        "per_source": [],
                    }
                    cfg = lrc.LoraTrainConfig(
                        name="vf_srv", rank=4, lora_alpha=8.0,
                        target_modules=["q_proj", "v_proj", "down_proj"],
                        target_layers=[2], learning_rate=2e-3, epochs=2,
                        micro_batch_size=2, grad_accum_steps=1, max_seq_len=48,
                        protect_normal=False,
                    )
                    lrc.train_lora(ws, mix, cfg, log=lambda m: None)
                    lrc.apply_lora_to_workspace(ws, "vf_srv", computed_name="vf_srv_patch")
                    merged = tmp_path / "vf_srv_bal.gguf"
                    core.export_gguf(ws, out_path=merged, log=lambda m: None, exact=False, record=False, smart_quant="balanced")

                    rep = vfc.verify_adapter(
                        ws, "vf_srv",
                        eval_qa=[{"question": "mars", "answer": "venus"}],
                        anchor_prompts=["123", "hello"],
                        merged_gguf=merged,
                        max_new=12,
                        engine="llama",
                        log=lambda m: None,
                    )
                    self.assertEqual(rep["engine"], "llama")
                    self.assertIsNotNone(rep["merge_check"])
                    self.assertIsNotNone(rep["merge_check"]["merged_recall_pct"])
                    self.assertIn("merged_reply", rep["qa_samples"][0])
                    self.assertIn("merged_reply", rep["anchor_samples"][0])
                    json.dumps(rep, allow_nan=False)
                finally:
                    lrc.release_base_model()


if __name__ == "__main__":
    unittest.main(verbosity=2)
