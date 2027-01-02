"""Phase 1 verification: universal training dispatcher + real ESFT router-affinity profiler."""
from __future__ import annotations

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
import lora_core as lrc
import tests.test_trace_arch as ta
import train_dispatch as tdp
import zo_core as zoc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


def _wait_job(client, jid, timeout=45.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/api/jobs/{jid}")
        j = r.get_json()
        if j["status"] != "running":
            return j
        time.sleep(0.05)
    raise TimeoutError(f"Job {jid} timed out")


class TestPhase1DispatchESFT(unittest.TestCase):
    def test_resolve_training_engine_tiers_and_ram_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp_dense = write_smollm2_mini_gguf(tmp / "d.gguf", quant="Q8_0")[0]
            spec_moe = ta.FAMILIES["qwen3moe"]
            gp_moe = tmp / "moe.gguf"
            ta.writer_for(spec_moe)(spec_moe, gp_moe, seed=7)
            spec_g4 = ta.FAMILIES["gemma4"]
            gp_g4 = tmp / "g4.gguf"
            ta.writer_for(spec_g4)(spec_g4, gp_g4, seed=7)

            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws_d = core.extract_workspace(gp_dense, log=lambda m: None)
                ws_m = core.extract_workspace(gp_moe, log=lambda m: None)
                ws_g = core.extract_workspace(gp_g4, log=lambda m: None)

                p_d = tdp.resolve_training_engine(ws_d, {"engine": "auto"})
                self.assertEqual((p_d["tier"], p_d["engine"]), ("tier1", "lora"))

                p_m = tdp.resolve_training_engine(ws_m, {"engine": "auto"})
                self.assertEqual((p_m["tier"], p_m["engine"]), ("tier2", "moe_lora"))
                self.assertTrue(p_m["is_moe"])

                p_g = tdp.resolve_training_engine(ws_g, {"engine": "auto"})
                self.assertEqual(p_g["tier"], "tier3")
                self.assertIn(p_g["engine"], ("basis_lozo", "mezo"))

                # Tight RAM budget forces Tier-1 auto-fallback away from standard lora
                with mock.patch.object(core, "effective_ram_budget_bytes", return_value=int(1.0 * 1024**3)):
                    p_tight = tdp.resolve_training_engine(ws_d, {"engine": "auto"})
                    self.assertIn(p_tight["engine"], ("lisa", "basis_lozo"))

                # Explicit engine override respected
                p_exp = tdp.resolve_training_engine(ws_d, {"engine": "lisa"})
                self.assertEqual(p_exp["engine"], "lisa")

    def test_profile_esft_experts_deterministic_and_no_rng(self):
        spec_moe = ta.FAMILIES["qwen3moe"]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = tmp / "q3moe.gguf"
            ta.writer_for(spec_moe)(spec_moe, gp, seed=11)
            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                seqs = [([1, 2, 3, 4], 2), ([2, 3, 4, 5], 2)]
                p1 = zoc.profile_esft_experts(ws, seqs, top_k=3, p_thresh=0.6, max_probe=2, log=lambda m: None)
                p2 = zoc.profile_esft_experts(ws, seqs, top_k=3, p_thresh=0.6, max_probe=2, log=lambda m: None)
                self.assertEqual(p1["experts_by_layer"], p2["experts_by_layer"])
                self.assertTrue(len(p1["experts_by_layer"]) >= 1)
                self.assertGreater(p1["tokens_probed"], 0)
                first_l = next(iter(p1["experts_by_layer"]))
                self.assertTrue(1 <= len(p1["experts_by_layer"][first_l]) <= 3)

                # Verify _build_spectral_basis uses explicit hot_expert_ids deterministically
                _, _, ot = core.open_source(core.workspace_dir(ws), check=False)
                moe_t = next(nm for nm in sorted(ot) if nm.endswith(".ffn_down_exps.weight"))
                chosen = [1, 4]
                bm = zoc._build_spectral_basis(
                    ot, [], 2, np.random.default_rng(0), moe_tensor=moe_t, hot_experts=2, hot_expert_ids=chosen
                )
                self.assertEqual(len(bm), 2)
                _gn, a3, b3 = bm[0][0]
                self.assertTrue(np.any(a3[1] != 0) and np.any(a3[4] != 0))
                self.assertTrue(np.all(a3[0] == 0) and np.all(a3[2] == 0) and np.all(b3[3] == 0))

    def test_api_dispatch_lisa_and_moe_lora_unified_bundle(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp_d = write_smollm2_mini_gguf(tmp / "d.gguf", quant="Q8_0")[0]
            spec_moe = ta.FAMILIES["qwen3moe"]
            gp_m = tmp / "q3moe.gguf"
            ta.writer_for(spec_moe)(spec_moe, gp_m, seed=5)
            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws_d = core.extract_workspace(gp_d, log=lambda m: None)
                ws_m = core.extract_workspace(gp_m, log=lambda m: None)
                client = web_app.app.test_client()

                # Check engine-plan endpoint
                r_ep = client.get(f"/api/ws/{ws_m}/surgery/engine-plan?engine=auto")
                self.assertEqual(r_ep.status_code, 200)
                self.assertEqual(r_ep.get_json()["engine"], "moe_lora")

                # Upload tiny local dataset
                ds = tmp / "t.jsonl"
                ds.write_text("\n".join(json.dumps({"text": "1 2 3 4 5"}) for _ in range(6)), encoding="utf-8")
                mix = {
                    "sources": [{"source_id": "s1", "category": "T", "origin": "local", "local_path": str(ds),
                                 "total_rows": 6, "take_mode": "percent", "take_value": 100, "mix_pct": 100,
                                 "mapping": {"kind": "text", "text_col": "text"}}],
                    "total_samples": 6, "val_ratio": 0.0,
                }

                # 1. Dispatch LISA on dense workspace via API
                try:
                    r1 = client.post(f"/api/ws/{ws_d}/surgery/lora/train", json={
                        "mixture": mix,
                        "config": {"name": "api_lisa", "engine": "lisa", "rank": 4, "lora_alpha": 8,
                                   "target_layers": [0, 1], "target_modules": ["q_proj", "down_proj"],
                                   "active_layers_per_block": 1, "block_steps": 2, "max_seq_len": 32,
                                   "protect_normal": False},
                    })
                    self.assertEqual(r1.status_code, 200, r1.get_data(as_text=True))
                    j1 = _wait_job(client, r1.get_json()["job"])
                    self.assertEqual(j1["status"], "done", j1.get("error"))
                    lst1 = client.get(f"/api/ws/{ws_d}/surgery/lora").get_json()
                    self.assertTrue(any(a["name"] == "api_lisa" for a in lst1))
                finally:
                    lrc.release_base_model()

                # 2. Dispatch MoE auto on Qwen3-MoE workspace via API
                r2 = client.post(f"/api/ws/{ws_m}/surgery/lora/train", json={
                    "mixture": mix,
                    "config": {"name": "api_moe", "engine": "auto", "rank": 4, "lora_alpha": 8,
                               "target_layers": [2], "epochs": 1, "max_seq_len": 24, "protect_normal": False},
                })
                self.assertEqual(r2.status_code, 200, r2.get_data(as_text=True))
                j2 = _wait_job(client, r2.get_json()["job"])
                self.assertEqual(j2["status"], "done", j2.get("error"))
                lst2 = client.get(f"/api/ws/{ws_m}/surgery/lora").get_json()
                self.assertTrue(any(a["name"] == "api_moe" for a in lst2))


if __name__ == "__main__":
    unittest.main()
