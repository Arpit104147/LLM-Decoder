"""Offline Flask API integration tests for Surgery, Adapters, Recommender & Universal Datasets."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as web_app
import dataset_core as dsc
import gguf_core as core
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


def _wait_job(client, jid, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/api/jobs/{jid}")
        assert r.status_code == 200
        j = r.get_json()
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise TimeoutError(f"Job {jid} did not finish within {timeout}s")


class TestSurgeryAPI(unittest.TestCase):
    def test_full_api_workflow_offline(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_q8.gguf", quant="Q8_0")[0]

            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                client = web_app.app.test_client()

                # 1. Mocked HF inspect & search
                with mock.patch.object(dsc, "hf_inspect", return_value={
                    "origin": "huggingface", "repo_id": "openai/gsm8k", "configs": {"main": ["train"]},
                    "selected_config": "main", "selected_split": "train", "total_rows": 100,
                    "columns": ["question", "answer"], "detected_mapping": {"kind": "qa", "question_col": "question", "answer_col": "answer"},
                    "preview_rows": [],
                }):
                    r = client.post("/api/datasets/hf/inspect", json={"repo": "openai/gsm8k"})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.get_json()["repo_id"], "openai/gsm8k")

                # 2. Local dataset uploads (2 categories)
                ds1_bytes = "\n".join(json.dumps({"question": f"Q{i}?", "answer": "123"}) for i in range(12)).encode("utf-8")
                ds2_bytes = "\n".join(json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "123"}]}) for i in range(12)).encode("utf-8")
                u1 = client.post("/api/datasets/local/upload", data={"file": (io.BytesIO(ds1_bytes), "math.jsonl")}, content_type="multipart/form-data")
                u2 = client.post("/api/datasets/local/upload", data={"file": (io.BytesIO(ds2_bytes), "chat.jsonl")}, content_type="multipart/form-data")
                self.assertEqual((u1.status_code, u2.status_code), (200, 200))
                up1, up2 = u1.get_json(), u2.get_json()

                sources = [
                    {"source_id": "s1", "category": "Math", "origin": "local", "local_path": up1["local_path"],
                     "total_rows": up1["total_rows"], "take_mode": "percent", "take_value": 100, "mix_pct": 60, "mapping": up1["detected_mapping"]},
                    {"source_id": "s2", "category": "Chat", "origin": "local", "local_path": up2["local_path"],
                     "total_rows": up2["total_rows"], "take_mode": "percent", "take_value": 100, "mix_pct": 40, "mapping": up2["detected_mapping"]},
                ]

                # 3. Preview mixture
                pv = client.post("/api/datasets/preview-mix", json={"sources": sources, "total_samples": 20, "val_ratio": 0.2})
                self.assertEqual(pv.status_code, 200)
                self.assertEqual(sum(x["quota"] for x in pv.get_json()["sources"]), 20)

                # 4. Recommend optimal mix
                rec_resp = client.post(f"/api/ws/{ws}/surgery/recommend", json={"sources": sources, "preset": "fast", "probe_n": 4})
                self.assertEqual(rec_resp.status_code, 200)
                rec_job = _wait_job(client, rec_resp.get_json()["job"])
                self.assertEqual(rec_job["status"], "done", rec_job.get("error"))
                plan = rec_job["result"]
                self.assertAlmostEqual(sum(x["recommended_mix_pct"] for x in plan["sources"]), 100.0, places=2)

                # 5. Train LoRA adapter
                tr_resp = client.post(f"/api/ws/{ws}/surgery/lora/train", json={
                    "mixture": {"sources": sources, "total_samples": 16, "val_ratio": 0.25},
                    "config": {"name": "api_lora", "rank": 4, "lora_alpha": 8, "epochs": 2, "micro_batch_size": 2,
                               "grad_accum_steps": 2, "max_seq_len": 48, "learning_rate": 5e-3},
                })
                self.assertEqual(tr_resp.status_code, 200)
                tr_job = _wait_job(client, tr_resp.get_json()["job"])
                self.assertEqual(tr_job["status"], "done", tr_job.get("error"))

                # 6. List adapters & export F16 standalone .lora.gguf + download endpoint
                lst = client.get(f"/api/ws/{ws}/surgery/lora").get_json()
                self.assertEqual(len(lst), 1)
                self.assertEqual(lst[0]["name"], "api_lora")

                ex = client.post(f"/api/ws/{ws}/surgery/lora/api_lora/export-adapter", json={"dtype": "F16"})
                self.assertEqual(ex.status_code, 200)
                exj = ex.get_json()
                with client.get(exj["download_url"]) as dl:
                    self.assertEqual(dl.status_code, 200)
                    self.assertGreater(len(dl.data), 100)

                # Free memory endpoint
                fm = client.post(f"/api/ws/{ws}/surgery/free-memory", json={})
                self.assertEqual(fm.status_code, 200)
                self.assertTrue(fm.get_json()["freed"])

                # Path traversal protection on exports download (Flask rejects %2F as 404; handler rejects '..' as 400)
                bad = client.get(f"/api/ws/{ws}/exports/..%2Fmetadata.json")
                self.assertIn(bad.status_code, (400, 404))
                bad2 = client.get(f"/api/ws/{ws}/exports/..metadata.json")
                self.assertEqual(bad2.status_code, 400)

                # 7. Apply factored patch -> Export computed as LoRA -> verify same-bit GGUF export
                ap = client.post(f"/api/ws/{ws}/surgery/lora/api_lora/apply", json={})
                self.assertEqual(ap.status_code, 200)
                cname = ap.get_json()["computed_name"]
                fx_ex = client.post(f"/api/ws/{ws}/fix/{cname}/export-lora", json={"dtype": "F16"})
                self.assertEqual(fx_ex.status_code, 200)
                rd = GGUFReader(fx_ex.get_json()["path"])
                self.assertEqual(bytes(rd.fields["adapter.type"].parts[-1]).decode("utf-8"), "lora")

                # 8. Delete adapter
                dl_res = client.delete(f"/api/ws/{ws}/surgery/lora/api_lora")
                self.assertEqual(dl_res.status_code, 200)
                self.assertEqual(dl_res.get_json(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
