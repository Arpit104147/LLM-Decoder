"""Offline unit & integration tests for recommend_core.py (stdlib unittest)."""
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

import dataset_core as dsc
import gguf_core as core
import recommend_core as rcc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


def _fake_weight_profile(n_params=135_000_000, n_layers=30, hidden=576, q_lr=0.85, pytorch_ok=True):
    return {
        "architecture": "llama",
        "model_name": "test",
        "n_params": n_params,
        "n_layers": n_layers,
        "hidden_size": hidden,
        "bits_per_weight": 8.5,
        "quant_class": "8bit",
        "quant_lr_factor": q_lr,
        "quant_types": ["Q8_0"],
        "layer_norms": [],
        "pytorch_ok": pytorch_ok,
        "pytorch_reason": None,
        "ram_gb": 16.0,
        "device": "cpu",
    }


class TestRecommendCore(unittest.TestCase):
    def test_simplex_projection_and_constraints(self):
        probes = [
            {"source_id": f"ds_{i}", "category": cat, "kind": "chat", "mean_loss": loss,
             "perplexity": float(np.exp(loss)), "top1_miss_rate": miss, "mean_tokens": 80,
             "p90_tokens": 120, "mean_target_tokens": 25, "vocab_diversity": 0.6,
             "layer_sensitivity": [1.0 + 0.1 * j for j in range(30)], "top_layers": [29, 28, 27],
             "total_rows": rows, "is_anchor": (i == 0)}
            for i, (cat, loss, miss, rows) in enumerate([
                ("Anchor", 0.4, 0.2, 5000),
                ("Mid", 1.2, 0.45, 500),
                ("Hard1", 2.8, 0.72, 10000),
                ("Hard2", 3.5, 0.85, 20000),
                ("Tiny", 4.1, 0.90, 20),
            ])
        ]
        cmat = np.eye(5)
        plan = rcc.compute_optimal_plan(_fake_weight_profile(), probes, cmat, preset="balanced")
        pcts = [s["recommended_mix_pct"] for s in plan["sources"]]
        counts = [s["recommended_samples"] for s in plan["sources"]]
        self.assertAlmostEqual(sum(pcts), 100.0, places=2)
        self.assertEqual(sum(counts), plan["total_samples"])
        # Anchor floor honored (>= 9% share when 5 sources -> 0.5/5 = 10%)
        self.assertGreaterEqual(plan["sources"][0]["recommended_mix_pct"], 9.0)
        # Tiny dataset (20 rows) capped at <= 3x repeat
        self.assertLessEqual(plan["sources"][4]["recommended_samples"], 60)
        # JSON strict finite check
        json.dumps(plan, allow_nan=False)

    def test_high_loss_gets_higher_share_and_conflict_warning(self):
        probes = [
            {"source_id": "a", "category": "Easy", "kind": "chat", "mean_loss": 0.8, "perplexity": 2.2,
             "top1_miss_rate": 0.25, "mean_tokens": 60, "p90_tokens": 90, "mean_target_tokens": 20,
             "vocab_diversity": 0.5, "layer_sensitivity": [1.0] * 12, "top_layers": [11], "total_rows": 2000, "is_anchor": False},
            {"source_id": "b", "category": "Hard", "kind": "chat", "mean_loss": 3.4, "perplexity": 30.0,
             "top1_miss_rate": 0.85, "mean_tokens": 60, "p90_tokens": 90, "mean_target_tokens": 20,
             "vocab_diversity": 0.5, "layer_sensitivity": [1.0] * 12, "top_layers": [11], "total_rows": 2000, "is_anchor": False},
        ]
        cmat = np.array([[1.0, -0.8], [-0.8, 1.0]])
        plan = rcc.compute_optimal_plan(_fake_weight_profile(n_layers=12), probes, cmat, preset="balanced")
        self.assertGreater(plan["sources"][1]["recommended_mix_pct"], plan["sources"][0]["recommended_mix_pct"])
        self.assertEqual(len(plan["conflicts"]), 1)
        self.assertIn("opposite directions", plan["conflicts"][0]["warning"])

    def test_mixed_quant_dominant_layer_classification(self):
        fake_man = [
            {"name": "token_embd.weight", "orig": "token_embd.weight", "source": "original",
             "n_elements": 10_000_000, "numpy_shape": [10000, 1000], "type": "Q8_0"},
            {"name": "blk.0.ffn_down.weight", "orig": "blk.0.ffn_down.weight", "source": "original",
             "n_elements": 10_000_000, "numpy_shape": [1000, 10000], "type": "Q4_0"},
        ]
        emb_rt = mock.Mock(n_bytes=int(10_000_000 * 8.5 / 8), tensor_type=mock.Mock(name="Q8_0"))
        emb_rt.tensor_type.name = "Q8_0"
        lyr_rt = mock.Mock(n_bytes=int(10_000_000 * 4.5 / 8), tensor_type=mock.Mock(name="Q4_0"))
        lyr_rt.tensor_type.name = "Q4_0"
        fake_ot = {"token_embd.weight": emb_rt, "blk.0.ffn_down.weight": lyr_rt}
        fake_info = {"gguf_path": "/tmp/fake.gguf", "model_name": "Mixed", "tensor_types": ["Q4_0", "Q8_0"]}
        fake_meta = {"general.architecture": "llama", "llama.block_count": 1, "llama.embedding_length": 1000}
        with mock.patch.object(core, "workspace_dir", return_value=Path("/tmp")), \
             mock.patch.object(core, "open_source", return_value=(fake_info, None, fake_ot)), \
             mock.patch.object(core, "load_user_metadata", return_value=fake_meta), \
             mock.patch.object(core, "load_manifest", return_value=fake_man), \
             mock.patch.object(core, "full_tensor", return_value=np.ones((4, 4), dtype=np.float32)), \
             mock.patch.object(rcc.cpt, "pytorch_supported", return_value={"supported": True, "reason": None}):
            wp = rcc.inspect_base_weights("ws")
            self.assertEqual(wp["dominant_layer_quant"], "Q4_0")
            self.assertEqual(wp["embedding_quant"], "Q8_0")
            self.assertEqual(wp["quant_class"], "4bit")
            self.assertEqual(wp["quant_lr_factor"], 0.65)
            self.assertGreater(wp["bits_per_weight"], 5.0)
            self.assertLessEqual(wp["layer_bits_per_weight"], 5.0)

    def test_outlier_ratio_dampens_lr(self):
        probes = [
            {"source_id": "a", "category": "Chat", "kind": "chat", "mean_loss": 2.0, "perplexity": 7.4,
             "top1_miss_rate": 0.5, "mean_tokens": 60, "p90_tokens": 90, "mean_target_tokens": 20,
             "vocab_diversity": 0.5, "layer_sensitivity": [1.0] * 12, "top_layers": [11], "total_rows": 500, "is_anchor": False},
        ]
        wp_clean = {**_fake_weight_profile(n_layers=12), "max_outlier_ratio": 5.0, "outlier_lr_factor": 1.0,
                    "dominant_layer_quant": "Q4_0", "embedding_quant": "Q8_0", "layer_bits_per_weight": 4.5}
        wp_out = {**wp_clean, "max_outlier_ratio": 20.4, "outlier_lr_factor": 0.75}
        p_clean = rcc.compute_optimal_plan(wp_clean, probes, np.eye(1), preset="balanced")
        p_out = rcc.compute_optimal_plan(wp_out, probes, np.eye(1), preset="balanced")
        self.assertLess(p_out["lora_hyperparams"]["learning_rate"], p_clean["lora_hyperparams"]["learning_rate"])
        self.assertTrue(any("outliers" in n.lower() for n in p_out["weight_notes"]))
        self.assertTrue(any("mixed quantization" in n.lower() for n in p_out["weight_notes"]))

    def test_end_to_end_workspace_recommend(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini.gguf", quant="Q8_0")[0]
            ds1 = tmp_path / "chat.jsonl"
            ds2 = tmp_path / "qa.jsonl"
            ds1.write_text("\n".join(json.dumps({"messages": [
                {"role": "user", "content": f"hi {i}"},
                {"role": "assistant", "content": f"hello {i}"},
            ]}) for i in range(12)), encoding="utf-8")
            ds2.write_text("\n".join(json.dumps({"question": f"What is {i}?", "answer": str(i)}) for i in range(12)), encoding="utf-8")

            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                plan = rcc.recommend_mix_and_plan(
                    ws,
                    [
                        {"source_id": "s1", "category": "Chat", "origin": "local", "local_path": str(ds1)},
                        {"source_id": "s2", "category": "QA", "origin": "local", "local_path": str(ds2)},
                    ],
                    preset="fast",
                    probe_n=4,
                    log=lambda m: None,
                )
                self.assertIn(plan["recommended_mode"], ("lora", "surgical"))
                self.assertEqual(len(plan["sources"]), 2)
                self.assertAlmostEqual(sum(s["recommended_mix_pct"] for s in plan["sources"]), 100.0, places=2)
                self.assertEqual(sum(s["recommended_samples"] for s in plan["sources"]), plan["total_samples"])
                json.dumps(plan, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
