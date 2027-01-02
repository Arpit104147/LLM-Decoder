"""Phase 12 verification: scratch GGUF + full-FT training, safetensors round-trip, AWQ/MLX/EXL2 unpack."""
from __future__ import annotations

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
import format_interop as fip
import full_ft_core as ffc
import gguf_core as core
import scratch_gguf as sgg
import trace_core as tc


class TestPhase12FormatsScratch(unittest.TestCase):
    def test_scratch_gguf_train_and_safetensors_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = tmp / "scratch.gguf"
            sgg.create_scratch_gguf(sgg.ScratchModelSpec(name="sc1", vocab_size=300, hidden_size=32, intermediate_size=64, num_layers=2, num_heads=4, num_kv_heads=2), gp, log=lambda m: None)
            self.assertTrue(gp.is_file())
            m0, tok0, _ = tc.load_file(gp, lowmem_budget=False)
            lg0 = m0.logits(m0.forward([1, 5, 6], tc.State(m0.n_layer), tc.NullRecorder()))[-1]

            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                # Train scratch model with APOLLO-Mini CPT!
                res = ffc.train_full_parameters(
                    ws,
                    {"train": [dsc.CanonicalExample(ex_id="s:0", source_id="s", category="s", kind="text", text="hello world hello world")]},
                    ffc.FullFTConfig(name="sc_cpt", mode="apollo_mini", objective="cpt", learning_rate=2e-2, epochs=8, max_steps=12, max_seq_len=32),
                    log=lambda m: None,
                )
                self.assertLess(res["final_loss"], res["init_loss"])

                # Round-trip GGUF -> HF safetensors -> GGUF (exact RoPE perm/unperm!)
                sf_dir = tmp / "hf_exp"
                fip.export_ws_to_safetensors(ws, sf_dir, log=lambda m: None)
                self.assertEqual(fip.detect_model_format(sf_dir), "hf_safetensors")
                gp2 = tmp / "reimported.gguf"
                fip.import_hf_to_gguf(sf_dir, gp2, log=lambda m: None)
                # Copy tokenizer fields onto m2 test check via raw weight comparison
                m_src = {k: v for k, v in m0.T.items()}
                r2, _ = core.open_gguf(gp2)
                for t in r2.tensors:
                    if t.name in m_src:
                        arr2 = core.full_tensor(t)
                        diff = float(np.max(np.abs(m_src[t.name] - arr2)))
                        self.assertLess(diff, 1e-5, f"RoPE/round-trip mismatch on {t.name}: {diff}")
                del r2

    def test_awq_mlx_exl2_exact_unpackers(self):
        rng = np.random.default_rng(7)
        # AWQ 4-bit synthetic pack
        in_f, out_f, gs = 8, 8, 4
        w_q = rng.integers(0, 15, size=(in_f, out_f), dtype=np.uint32)
        z_q = rng.integers(0, 15, size=(in_f // gs, out_f), dtype=np.uint32)
        sc = rng.uniform(0.01, 0.1, size=(in_f // gs, out_f)).astype(np.float32)
        order = (0, 2, 4, 6, 1, 3, 5, 7)
        qw = np.zeros((in_f, out_f // 8), dtype=np.uint32)
        qz = np.zeros((in_f // gs, out_f // 8), dtype=np.uint32)
        for k, sh in enumerate(order):
            qw |= (w_q[:, k::8] << (4 * sh))
            qz |= (z_q[:, k::8] << (4 * sh))
        got_awq = fip.unpack_awq_4bit(qw, qz, sc, group_size=gs)
        exp_awq = ((w_q.astype(np.float32) - z_q[np.arange(in_f) // gs].astype(np.float32)) * sc[np.arange(in_f) // gs]).T
        self.assertLess(float(np.max(np.abs(got_awq - exp_awq))), 1e-6)

        # MLX affine 4-bit synthetic pack
        q_m = rng.integers(0, 15, size=(4, 16), dtype=np.uint32)
        wm = np.zeros((4, 2), dtype=np.uint32)
        for k in range(8):
            wm |= (q_m[:, k::8] << (4 * k))
        scm = rng.uniform(0.01, 0.1, size=(4, 2)).astype(np.float32)
        bim = rng.uniform(-0.1, 0.1, size=(4, 2)).astype(np.float32)
        got_mlx = fip.unpack_mlx_affine(wm, scm, bim, bits=4, group_size=8)
        exp_mlx = q_m.astype(np.float32) * scm[:, np.arange(16) // 8] + bim[:, np.arange(16) // 8]
        self.assertLess(float(np.max(np.abs(got_mlx - exp_mlx))), 1e-6)

        # EXL2 4-bit synthetic pack
        got_exl = fip.unpack_exl2_group(wm, scm, bits=4, group_size=8)
        exp_exl = (q_m.astype(np.float32) - 8.0) * scm[:, np.arange(16) // 8]
        self.assertLess(float(np.max(np.abs(got_exl - exp_exl))), 1e-6)


if __name__ == "__main__":
    unittest.main()
