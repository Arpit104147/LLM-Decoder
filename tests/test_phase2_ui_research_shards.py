"""Phase 2 verification: adaptive short-QA dedup, LESS coreset wiring, shards API & UI references."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as web_app
import dataset_core as dsc
import gguf_core as core
import lora_core as lrc
import shard_core as shc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


def _wait_job(client, jid, timeout=45.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}").get_json()
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise TimeoutError(f"Job {jid} timed out")


class TestPhase2UIResearchShards(unittest.TestCase):
    def test_adaptive_dedup_keeps_all_distinct_short_templated_qa(self):
        idx = shc.StreamingDedupIndex(short_doc_word_threshold=24)
        # 500 distinct short QA pairs sharing identical scaffolding ("Question: What is the ... Answer: ...")
        kept = 0
        for i in range(500):
            doc = f"Question: What is the port of service Item{i:04d}? Answer: Port {7000 + i}."
            if not idx.check_and_add(doc):
                kept += 1
        self.assertEqual(kept, 500, f"Expected all 500 unique short QAs kept, got {kept}")
        # Exact duplicate MUST be dropped
        self.assertTrue(idx.check_and_add("Question: What is the port of service Item0010? Answer: Port 7010."))
        # Long near-duplicate (>24 words) MUST be dropped by MinHash LSH
        base_long = " ".join([f"token{k}" for k in range(50)])
        near_long = " ".join([f"token{k}" for k in range(49)] + ["different"])
        self.assertFalse(idx.check_and_add(base_long))
        self.assertTrue(idx.check_and_add(near_long))

    def test_less_coreset_wired_in_lora_and_api_shards(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = write_smollm2_mini_gguf(tmp / "m.gguf", quant="Q8_0")[0]
            corpus = tmp / "corpus.jsonl"
            corpus.write_text("\n".join(json.dumps({"question": f"Fact {i}?", "answer": f"Val {i}"}) for i in range(16)), encoding="utf-8")

            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                client = web_app.app.test_client()

                # Shards API build + list
                r_sh = client.post(f"/api/ws/{ws}/surgery/shards/build", json={
                    "name": "s_test", "paths": [str(corpus)], "keep_docs": 16, "seq_len": 32, "dedup": True,
                })
                self.assertEqual(r_sh.status_code, 200, r_sh.get_data(as_text=True))
                j_sh = _wait_job(client, r_sh.get_json()["job"])
                self.assertEqual(j_sh["status"], "done", j_sh.get("error"))
                self.assertEqual(j_sh["result"]["n_docs"], 16)
                lst_sh = client.get(f"/api/ws/{ws}/surgery/shards").get_json()
                self.assertEqual(len(lst_sh), 1)

                # LESS coreset inside train_lora
                mix = {
                    "train": [
                        dsc.CanonicalExample(
                            ex_id=f"c:{i}", source_id="c", category="C", kind="qa",
                            messages=[{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "123"}],
                        )
                        for i in range(12)
                    ],
                    "val": [
                        dsc.CanonicalExample(
                            ex_id="v:0", source_id="v", category="V", kind="qa",
                            messages=[{"role": "user", "content": "qv"}, {"role": "assistant", "content": "123"}],
                        )
                    ],
                    "per_source": [],
                }
                cfg = lrc.LoraTrainConfig(
                    name="less_t", rank=4, lora_alpha=8.0, target_layers=[2],
                    target_modules=["q_proj", "down_proj"], epochs=1, max_seq_len=32,
                    protect_normal=False, use_less_coreset=True, less_keep_ratio=0.5,
                )
                try:
                    logs = []
                    meta = lrc.train_lora(ws, mix, cfg, log=logs.append)
                    self.assertTrue(any("LESS coreset selected 6/12" in m for m in logs), logs)
                    self.assertIn("history", meta)
                finally:
                    lrc.release_base_model()

                # Hardware plan, diagnostics, and UI wiring verification
                self.assertEqual(client.get(f"/api/ws/{ws}/surgery/hardware-plan").status_code, 200)
                self.assertEqual(client.get(f"/api/ws/{ws}/surgery/lora/less_t/diagnostics").status_code, 200)

        js = (ROOT / "static" / "surgery.js").read_text(encoding="utf-8")
        for ep in ("/surgery/hardware-plan", "/surgery/lora/compose", "/diagnostics", "/surgery/shards/build", "/surgery/shards"):
            self.assertIn(ep, js, f"Missing UI reference to {ep}")


if __name__ == "__main__":
    unittest.main()
