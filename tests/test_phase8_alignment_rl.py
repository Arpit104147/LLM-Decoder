"""Phase 8 verification: sequence_logprobs_cce parity, ORPO, SimPO, DPO, Dr. GRPO & Reward Head."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import align_core as alc
import cce_loss
import gguf_core as core
import lora_core as lrc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestPhase8AlignmentRL(unittest.TestCase):
    def test_sequence_logprobs_cce_fwd_and_bwd_parity(self):
        torch.manual_seed(0)
        h1 = torch.randn(6, 32, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w = torch.randn(100, 32)
        tgt = torch.tensor([-100, 3, 17, 50, -100, 99], dtype=torch.long)

        lp_cce = cce_loss.sequence_logprobs_cce(h1, w, tgt, tile_size=16)
        logp_full = F.log_softmax(h2 @ w.T, dim=-1)
        mask = tgt >= 0
        lp_ref = torch.where(mask, logp_full.gather(1, tgt.clamp(min=0)[:, None]).squeeze(1), torch.zeros_like(lp_cce))
        self.assertLess(float((lp_cce - lp_ref).detach().abs().max()), 1e-5)

        (lp_cce * torch.tensor([0.0, 1.0, -0.5, 2.0, 0.0, 0.7])).sum().backward()
        (lp_ref * torch.tensor([0.0, 1.0, -0.5, 2.0, 0.0, 0.7])).sum().backward()
        self.assertLess(float((h1.grad - h2.grad).abs().max()), 1e-5)

    def test_orpo_simpo_dpo_reward_head_and_dr_grpo_e2e(self):
        self.assertEqual(alc.verify_math(r"So the answer is \boxed{42}.", "42"), 1.0)
        self.assertEqual(alc.verify_math("#### 15.5", "15.5"), 1.0)
        self.assertEqual(alc.verify_code_sandboxed("```python\ndef f(x): return x*2\n```", "assert f(4)==8"), 1.0)
        self.assertEqual(alc.verify_format("<think>ok</think> done", r"<think>.*</think>"), 1.0)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = write_smollm2_mini_gguf(tmp / "m.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                pref = [
                    {"prompt": "hello ", "chosen": "123 123", "rejected": "987 654"},
                    {"prompt": "hi ", "chosen": "123 123", "rejected": "888 777"},
                    {"prompt": "hey ", "chosen": "123 123", "rejected": "555 444"},
                ]
                try:
                    for method in ("orpo", "simpo", "dpo"):
                        res = alc.train_preference(
                            ws, pref,
                            alc.AlignConfig(name=f"a_{method}", method=method, rank=4, epochs=5, learning_rate=8e-3, target_layers=[2], max_seq_len=32),
                            log=lambda m: None,
                        )
                        self.assertEqual(res["method"], method)
                        self.assertGreater(res["final_margin"], res["history"][0]["margin"] - 1e-4, f"{method} margin did not improve")

                    rm = alc.train_reward_head(ws, pref, name="rm1", epochs=8, lr=0.05, max_seq_len=32, log=lambda m: None)
                    self.assertTrue(Path(rm["path"]).is_file())
                    self.assertGreaterEqual(rm["train_acc"], 0.65)

                    rl = alc.train_grpo(
                        ws, [{"prompt": "2+2=", "ground_truth": "4"}],
                        name="grpo_t", variant="dr_grpo", rank=4, group_size=3, max_new=4, steps=2,
                        learning_rate=2e-3, target_layers=[2],
                        reward_fn=lambda resp, item: float(len(resp) % 2),
                        log=lambda m: None,
                    )
                    self.assertEqual(rl["method"], "dr_grpo")
                    self.assertGreaterEqual(rl["history"][-1]["kl_k3"], 0.0)
                finally:
                    lrc.release_base_model()


if __name__ == "__main__":
    unittest.main()
