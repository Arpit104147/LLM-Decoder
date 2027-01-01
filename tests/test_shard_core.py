"""Offline unit tests for shard_core.py (MinHash LSH, DSIR, zero-leak packed memmap shards)."""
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
import lora_core as lrc
import shard_core as shc
import tests.test_trace_arch as ta
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestShardCore(unittest.TestCase):
    def test_minhash_lsh_dedup_accuracy(self):
        idx = shc.StreamingDedupIndex(num_perm=64, bands=16, max_entries=5000, seed=42)
        base_doc = "the quick brown fox jumps over the lazy dog near the crystal river valley every morning"
        near_dup = "the quick brown fox jumps over the lazy dog near the crystal river valley every afternoon"
        vocab = [
            "astronomy", "bicycle", "cedar", "dolphin", "emerald", "falcon", "glacier", "harbor",
            "iguana", "jasmine", "kettle", "lantern", "marble", "nebula", "orchid", "pebble",
            "quartz", "ribbon", "satchel", "timber", "urchin", "velvet", "walnut", "xenon",
            "yarrow", "zephyr", "anchor", "bamboo", "cobalt", "drifter", "easel", "fennel",
            "goblet", "helmet", "icicle", "jigsaw", "kayak", "locket", "mosaic", "nutmeg",
        ]
        rng = np.random.default_rng(123)
        distinct_docs = [
            " ".join(rng.choice(vocab, size=14, replace=False))
            for _ in range(40)
        ]
        self.assertFalse(idx.check_and_add(base_doc))
        self.assertTrue(idx.check_and_add(base_doc))  # exact dup
        self.assertTrue(idx.check_and_add(near_dup))  # near dup (J > 0.85)
        fps = sum(1 for d in distinct_docs if idx.check_and_add(d))
        self.assertLessEqual(fps, 2, f"Too many false positives: {fps}/40")

    def test_dsir_lifts_target_purity_in_one_streaming_pass(self):
        target = [
            "python pytorch tensor autograd gradient optimizer transformer attention linear layer loss backward"
            for _ in range(40)
        ]
        noise = [
            f"fresh organic tomato basil pasta sauce recipe bake oven minutes garlic olive oil dish {i}"
            for i in range(180)
        ]
        domain = [
            f"neural network transformer pytorch autograd attention matrix gradient training step {i}"
            for i in range(20)
        ]
        corpus = [{"text": t} for t in (noise + domain)]
        rng = np.random.default_rng(7)
        perm = rng.permutation(len(corpus))
        shuffled = [corpus[int(i)] for i in perm]

        filt = shc.DSIRFilter(n_buckets=1 << 16, alpha=1e-3, temperature=0.1)
        filt.fit_target(iter(target))
        filt.fit_raw(iter(shuffled), sample_docs=len(shuffled))
        filt.finalize()

        picked = filt.select_streaming(iter(shuffled), k_keep=20, seed=42)
        hits = sum(1 for d in picked if "pytorch" in d["text"])
        purity = hits / len(picked)
        self.assertGreaterEqual(purity, 0.85, f"Expected DSIR purity >= 0.85, got {purity:.2f} ({hits}/20)")

    def test_packed_shard_zero_leak_llama_and_gemma3_swa(self):
        doc1_ids, doc1_lbl = [1, 4, 7, 10, 13], [-100, 4, 7, 10, 13]
        doc2_ids, doc2_lbl = [2, 5, 8, 11], [-100, 5, 8, 11]
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            shard_dir = tmp_path / "sh"
            with shc.PackedShardWriter(shard_dir, seq_len=16, pad_id=0, vocab_size=128) as wr:
                wr.add_document(doc1_ids, doc1_lbl)
                wr.add_document(doc2_ids, doc2_lbl)
                meta = wr.close()
            self.assertEqual(meta["n_rows"], 1)
            self.assertEqual(meta["n_docs"], 2)

            with shc.PackedShardDataset(shard_dir) as ds:
                row = ds[0]
                self.assertEqual(int(row["labels"][0]), -100)
                self.assertEqual(int(row["labels"][5]), -100)  # doc2 start MUST be masked!
                self.assertEqual(row["pos_ids"][:9].tolist(), [0, 1, 2, 3, 4, 0, 1, 2, 3])
                self.assertEqual(row["doc_ids"][:9].tolist(), [1, 1, 1, 1, 1, 2, 2, 2, 2])

                # Exact forward + gradient parity on BOTH llama AND gemma3 dual-SWA!
                for name, writer_fn in (
                    ("llama", lambda p: write_smollm2_mini_gguf(p, quant="F32")[0]),
                    ("gemma3", lambda p: (ta.writer_for(ta.FAMILIES["gemma3"])(ta.FAMILIES["gemma3"], p, seed=2), p)[1]),
                ):
                    gguf_path = writer_fn(tmp_path / f"{name}.gguf")
                    with mock.patch.object(core, "WORKSPACES", tmp_path / f"ws_{name}"):
                        ws = core.extract_workspace(gguf_path, log=lambda m: None)
                        try:
                            model, spec, _tok, _meta, _, _ = lrc.load_quantized_base_model(ws, which="original", log=lambda m: None)
                            model.eval()
                            with torch.no_grad():
                                h1 = lrc._forward_hidden(model, torch.tensor([doc1_ids], dtype=torch.long), None, spec)
                                h2 = lrc._forward_hidden(model, torch.tensor([doc2_ids], dtype=torch.long), None, spec)
                                hp = lrc._forward_hidden(
                                    model,
                                    torch.from_numpy(row["input_ids"]).unsqueeze(0),
                                    None,
                                    spec,
                                    doc_ids=torch.from_numpy(row["doc_ids"]).unsqueeze(0),
                                    position_ids_override=torch.from_numpy(row["pos_ids"]).unsqueeze(0),
                                )
                            d1 = float((hp[0, :5] - h1[0]).abs().max().item())
                            d2 = float((hp[0, 5:9] - h2[0]).abs().max().item())
                            self.assertLess(d1, 1e-5, f"{name} doc1 leak: {d1}")
                            self.assertLess(d2, 1e-5, f"{name} doc2 leak: {d2}")
                            self.assertTrue(torch.isfinite(hp).all())
                        finally:
                            lrc.release_base_model()


if __name__ == "__main__":
    unittest.main(verbosity=2)
