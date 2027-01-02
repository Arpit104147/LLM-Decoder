"""Phase 10 verification: multimodal mmproj inspect, OpenAI payload, projector/ViT LoRA & GGUF export."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from gguf import GGUFWriter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf_core as core
import lora_core as lrc
import mm_core as mmc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


def _write_mini_mmproj(path: Path, d_v: int = 16, llm_dim: int = 64, patch: int = 4) -> Path:
    rng = np.random.default_rng(99)
    w = GGUFWriter(str(path), "clip")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "mlp")
    w.add_uint32("clip.vision.image_size", 8)
    w.add_uint32("clip.vision.patch_size", patch)
    w.add_uint32("clip.vision.embedding_length", d_v)
    w.add_uint32("clip.vision.projection_dim", llm_dim)
    w.add_tensor("v.patch_embd.weight", (rng.standard_normal((d_v, 3, patch, patch)) * 0.05).astype(np.float32))
    w.add_tensor("v.blk.0.attn_q.weight", (rng.standard_normal((d_v, d_v)) * 0.05).astype(np.float32))
    w.add_tensor("mm.model.mlp.0.weight", (rng.standard_normal((llm_dim, d_v)) * 0.05).astype(np.float32))
    w.add_tensor("mm.model.mlp.0.bias", np.zeros((llm_dim,), np.float32))
    w.add_tensor("mm.model.mlp.2.weight", (rng.standard_normal((llm_dim, llm_dim)) * 0.05).astype(np.float32))
    w.add_tensor("mm.model.mlp.2.bias", np.zeros((llm_dim,), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


class TestPhase10Multimodal(unittest.TestCase):
    def test_mmproj_inspect_message_and_projector_training(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = write_smollm2_mini_gguf(tmp / "m.gguf", quant="Q8_0")[0]
            mm_p = _write_mini_mmproj(tmp / "mmproj-mini.gguf", d_v=16, llm_dim=64, patch=4)

            info = mmc.inspect_mmproj(mm_p)
            self.assertTrue(info["has_vision"])
            self.assertEqual(info["projector_type"], "mlp")

            msg = mmc.build_multimodal_message("Describe this", [
                {"kind": "image", "mime": "image/png", "data_b64": "AAAA"},
                {"kind": "audio", "format": "wav", "data_b64": "BBBB"},
            ])
            self.assertEqual(len(msg["content"]), 3)
            self.assertEqual(msg["content"][1]["type"], "image_url")
            self.assertEqual(msg["content"][2]["type"], "input_audio")

            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                rng = np.random.default_rng(1)
                pairs = [
                    {"image": rng.standard_normal((3, 8, 8)).astype(np.float32), "prompt": "see:", "answer": "123 123"}
                ]
                try:
                    res = mmc.train_mmproj_lora(ws, mm_p, pairs, name="mm1", steps=12, lr=0.02, log=lambda m: None)
                    self.assertLess(res["final_loss"], res["init_loss"])
                    self.assertTrue(Path(res["mmproj_out"]).is_file())
                    out_info = mmc.inspect_mmproj(res["mmproj_out"])
                    self.assertEqual(set(out_info["projector_tensors"]), set(info["projector_tensors"]))
                finally:
                    lrc.release_base_model()


if __name__ == "__main__":
    unittest.main()
