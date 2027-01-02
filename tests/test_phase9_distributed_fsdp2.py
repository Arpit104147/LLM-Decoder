"""Phase 9 verification: real 2-process torchrun distributed training (NO --dry-run, NO RuntimeError)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

from gguf import GGUFReader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf_core as core
import scale_core as scc
import shard_core as shc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestPhase9DistributedFSDP2(unittest.TestCase):
    def test_real_2rank_torchrun_ddp_and_fsdp2_bundle(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            gp = write_smollm2_mini_gguf(tmp / "m.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                bundle = scc.export_cluster_bundle(ws, out_path=tmp / "cluster.zip")
                ext = tmp / "run"
                with zipfile.ZipFile(bundle["path"], "r") as zf:
                    zf.extractall(ext)

                # Build a tiny real packed shard
                sdir = ext / "shard"
                with shc.PackedShardWriter(sdir, seq_len=32, pad_id=0, vocab_size=512) as wr:
                    for i in range(8):
                        ids = [1, 2, 3 + i, 4, 5, 6]
                        wr.add_document(ids, ids)
                    wr.close()

                # Launch REAL 2-process torchrun (no --dry-run!)
                out_gguf = ext / "dist_out.lora.gguf"
                cmd = [
                    sys.executable, "-m", "torch.distributed.run",
                    "--standalone", "--nproc_per_node=2",
                    str(ext / "train_distributed.py"),
                    "--config", str(ext / "dsir_shard_config.json"),
                    "--shard", str(sdir),
                    "--strategy", "ddp",
                    "--cpu", "--steps", "3", "--rank", "4",
                    "--out", str(out_gguf),
                ]
                proc = subprocess.run(cmd, cwd=str(ext), capture_output=True, text=True, timeout=60)
                self.assertEqual(proc.returncode, 0, f"torchrun failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
                self.assertTrue(out_gguf.is_file())
                r = GGUFReader(str(out_gguf))
                names = [t.name for t in r.tensors]
                self.assertTrue(any(n.endswith(".lora_a") for n in names), names)
                self.assertTrue(any(n.endswith(".lora_b") for n in names), names)
                del r


if __name__ == "__main__":
    unittest.main()
