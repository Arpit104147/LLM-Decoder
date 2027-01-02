"""Phase 4 verification: all 10 new GGUF quant encoders (Q8_1, Q8_K, IQ1-IQ4) + imatrix calibration."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from gguf import GGMLQuantizationType as QT, quants as gq

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf_core as core
import imatrix_core as imc
import iquants
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(1e-12, na * nb))


class TestPhase4IQuantsImatrix(unittest.TestCase):
    def test_all_10_encoders_roundtrip_and_importance_gain(self):
        rng = np.random.default_rng(123)
        thresholds = {
            "Q8_1": (32, 36, 0.999),
            "Q8_K": (256, 292, 0.999),
            "IQ4_XS": (256, 136, 0.985),
            "IQ3_S": (256, 110, 0.955),
            "IQ3_XXS": (256, 98, 0.93),
            "IQ2_S": (256, 82, 0.86),
            "IQ2_XS": (256, 74, 0.84),
            "IQ2_XXS": (256, 66, 0.80),
            "IQ1_S": (256, 50, 0.65),
            "IQ1_M": (256, 56, 0.70),
        }
        for name, (qk, bsz, min_cos) in thresholds.items():
            x = rng.standard_normal((8, qk)).astype(np.float32) * 0.05
            enc = iquants.quantize_blocks(x, name)
            self.assertEqual(enc.shape, (8, bsz), f"{name} shape mismatch")
            self.assertEqual(enc.dtype, np.uint8)
            if name == "Q8_1":
                dec = iquants.dequantize_q8_1(enc)
            elif name == "Q8_K":
                dec = iquants.dequantize_q8_k(enc)
            else:
                dec = gq.dequantize(enc, QT[name]).reshape(8, qk)
            c = _cos(x, dec)
            self.assertGreaterEqual(c, min_cos, f"{name} cosine {c:.4f} < {min_cos}")

            # Verify importance weighting lowers or matches weighted MSE on heavy-salient cols
            if name.startswith("IQ"):
                imp = np.ones((8, qk), dtype=np.float32)
                imp[:, :16] = 50.0
                enc_imp = iquants.quantize_blocks(x, name, importance=imp)
                dec_imp = gq.dequantize(enc_imp, QT[name]).reshape(8, qk)
                wmse_u = float(np.mean(imp * (x - dec) ** 2))
                wmse_i = float(np.mean(imp * (x - dec_imp) ** 2))
                self.assertLessEqual(wmse_i, wmse_u * 1.02, f"{name} imatrix hurt WMSE: {wmse_i} vs {wmse_u}")

    def test_gguf_core_recognizes_all_10_formats(self):
        for name in iquants.ENCODERS:
            out = core._quantize_blocks(np.zeros((2, 256 if name != "Q8_1" else 32), np.float32), QT[name])
            self.assertIsNotNone(out, f"gguf_core._quantize_blocks returned None for {name}")

    def test_imatrix_calibration_runs_and_persists(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = write_smollm2_mini_gguf(tmp / "m.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                res = imc.compute_imatrix(ws, ["hello world", "testing calibration"], max_tokens=16, log=lambda m: None)
                self.assertGreater(res["tokens"], 0)
                self.assertTrue(Path(res["path"]).is_file())
                loaded = imc.load_imatrix(ws)
                self.assertEqual(set(loaded.keys()), set(res["importance"].keys()))


if __name__ == "__main__":
    unittest.main()
