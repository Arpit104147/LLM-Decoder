"""Offline verification suite for Phase C: PiSSA, audited LoRA-Pro Sylvester solver, Rho-1, LESS."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dataset_core as dsc
import gguf_core as core
import lora_core as lrc
import select_core as slc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestAdvancedOpt(unittest.TestCase):
    def test_pissa_step0_identity_and_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_pissa.gguf", quant="F32")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                try:
                    model, spec, _tok, _meta, _, _ = lrc.load_quantized_base_model(ws, which="original", log=lambda m: None)
                    x = torch.tensor([[1, 4, 8, 12]], dtype=torch.long)
                    with torch.no_grad():
                        lg0 = model(input_ids=x).logits.clone()
                    q_mod = model.model.layers[1].self_attn.q_proj
                    d_mod = model.model.layers[1].mlp.down_proj
                    q_mod.attach_lora(4, 8.0, use_rslora=True, init_mode="pissa")
                    d_mod.attach_lora(4, 8.0, use_rslora=True, init_mode="pissa")
                    with torch.no_grad():
                        lg_pissa = model(input_ids=x).logits.clone()
                    self.assertLess(float((lg_pissa - lg0).abs().max().item()), 1e-4)

                    # Perturb B and verify clean export to .lora.gguf
                    with torch.no_grad():
                        q_mod.lora_b.add_(0.05)
                    attached = [("blk.1.attn_q.weight", q_mod), ("blk.1.mlp_down.weight", d_mod)]
                    cfg = lrc.LoraTrainConfig(name="pissa_t", rank=4, lora_alpha=8.0, init_mode="pissa")
                    meta = lrc._save_adapter_bundle(ws, cfg, spec, attached, lrc._snapshot_lora_state(attached),
                                                    [], None, None, None, 100, 0.1)
                    self.assertEqual(meta["scale"], 1.0)
                    exp = lrc.export_lora_gguf(ws, "pissa_t", dtype="F16")
                    self.assertTrue(Path(exp["path"]).is_file())
                finally:
                    lrc.release_base_model()

    def test_lora_pro_exact_sylvester_and_tangent_projection(self):
        torch.manual_seed(42)
        m, n, r = 32, 48, 4
        W = torch.randn(m, n) * 0.1
        G = torch.randn(m, n) * 0.2  # full-rank gradient target
        A = torch.randn(r, n) * 0.1
        B = torch.randn(m, r) * 0.1
        s = 2.0

        dummy_spec = mock.Mock(has_scale_tensors=False, rope_gguf_interleaved=False)
        cache = lrc._WeightLRUCache({}, budget_bytes=16 * 1024 * 1024, spec=dummy_spec, extra_edits={"w": W.numpy()})
        mod = lrc.QuantizedBaseLinear(n, m, "w", cache)
        mod.attach_lora(r, alpha=s * np.sqrt(r), use_rslora=True)
        with torch.no_grad():
            mod.lora_a.copy_(A)
            mod.lora_b.copy_(B)
        mod.lora_a.grad = (s * B.t() @ G).clone()
        mod.lora_b.grad = (s * G @ A.t()).clone()

        lrc.apply_lora_pro_grads([("w", mod)], damping=1e-9)
        gA_pro = mod.lora_a.grad
        gB_pro = mod.lora_b.grad

        # Exact tangent projection check: s(B gA_pro + gB_pro A) == P_B G + (I - P_B) G P_A
        G_B = B.t() @ B
        G_A = A @ A.t()
        P_B = B @ torch.linalg.inv(G_B) @ B.t()
        P_A = A.t() @ torch.linalg.inv(G_A) @ A
        target_proj = P_B @ G + (torch.eye(m) - P_B) @ G @ P_A
        got_proj = s * (B @ gA_pro + gB_pro @ A)
        err = float(torch.linalg.norm(got_proj - target_proj).item())
        self.assertLess(err, 1e-4, f"LoRA-Pro tangent mismatch: {err}")

        # Step-0 guard (B == 0): must produce finite non-zero gB_pro and zero gA_pro
        with torch.no_grad():
            mod.lora_b.zero_()
        mod.lora_a.grad = torch.zeros_like(A)
        mod.lora_b.grad = (s * G @ A.t()).clone()
        lrc.apply_lora_pro_grads([("w", mod)], damping=1e-6)
        self.assertTrue(torch.isfinite(mod.lora_b.grad).all())
        self.assertGreater(float(torch.linalg.norm(mod.lora_b.grad).item()), 1e-3)
        self.assertEqual(float(torch.linalg.norm(mod.lora_a.grad).item()), 0.0)

    def test_rho1_masking_and_less_coreset(self):
        losses = torch.tensor([0.01, 0.02, 2.5, 1.8, 0.03, 3.1, 0.5, 0.01])
        mask = slc.rho1_token_weights(losses, keep_ratio=0.5, min_loss_floor=0.05)
        self.assertEqual(int(mask.sum().item()), 4)
        self.assertEqual(float(mask[0].item()), 0.0)
        self.assertEqual(float(mask[5].item()), 1.0)

        rng = np.random.default_rng(0)
        target_dir = torch.tensor(rng.standard_normal(512).astype(np.float32))
        candidates = []
        for i in range(20):
            if i < 5:
                v = target_dir + 0.1 * torch.tensor(rng.standard_normal(512).astype(np.float32))
            else:
                v = torch.tensor(rng.standard_normal(512).astype(np.float32))
            candidates.append(v)
        top_idx, _scores = slc.less_select_coreset(lambda x: x, candidates, [target_dir], top_k=5, proj_dim=256)
        hits = sum(1 for i in top_idx if i < 5)
        self.assertGreaterEqual(hits, 4, f"Expected LESS recall@5 >= 4/5, got {hits}/5")


if __name__ == "__main__":
    unittest.main(verbosity=2)
