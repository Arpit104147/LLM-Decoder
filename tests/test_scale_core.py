"""Phase H verification: Hardware Auto-Planner routing & standalone FSDP2/DDP cluster bundle dry-run."""
from __future__ import annotations

import ast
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
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestScaleCore(unittest.TestCase):
    def test_auto_plan_hardware_routes_every_workload(self):
        cpu_hw = {"cpu_count": 12, "avail_ram_gb": 24.0, "has_avx2": True, "has_avx_vnni": True, "cuda_gpus": 0, "gpu_vram_gb": 0.0}
        gpu_hw = {"cpu_count": 32, "avail_ram_gb": 128.0, "has_avx2": True, "has_avx_vnni": False, "cuda_gpus": 8, "gpu_vram_gb": 80.0}

        p1 = scc.auto_plan_hardware(arch="gemma3", n_params=1_000_000_000, dataset_rows=500, hw_override=cpu_hw)
        self.assertEqual(p1["engine"], "lora_native_cpu")
        self.assertFalse(p1["use_streaming_shard"])

        p2 = scc.auto_plan_hardware(arch="llama", n_params=8_000_000_000, dataset_rows=200_000, dataset_mb=500.0, hw_override=cpu_hw)
        self.assertEqual(p2["engine"], "lisa_badam_cpu")
        self.assertTrue(p2["use_streaming_shard"])

        p3 = scc.auto_plan_hardware(arch="qwen3moe", n_params=30_000_000_000, dataset_rows=1000, hw_override=cpu_hw)
        self.assertEqual(p3["engine"], "moe_sparse_lora")

        p4 = scc.auto_plan_hardware(arch="brand_new_2028_arch", n_params=7_000_000_000, dataset_rows=1000, hw_override=cpu_hw)
        self.assertEqual(p4["engine"], "basis_lozo_llama")

        p5 = scc.auto_plan_hardware(arch="llama", n_params=30_000_000_000, dataset_rows=5_000_000, dataset_mb=120_000.0, hw_override=gpu_hw)
        self.assertEqual(p5["engine"], "fsdp2_ddp_multigpu")
        self.assertTrue(p5["use_streaming_shard"])

    def test_cluster_bundle_export_and_dry_run_execution(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gp = write_smollm2_mini_gguf(tmp_path / "m_cl.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "ws"):
                ws = core.extract_workspace(gp, log=lambda m: None)
                res = scc.export_cluster_bundle(ws)
                zpath = Path(res["path"])
                self.assertTrue(zpath.is_file())
                ex_dir = tmp_path / "extracted"
                with zipfile.ZipFile(zpath, "r") as zf:
                    names = set(zf.namelist())
                    self.assertIn("train_distributed.py", names)
                    self.assertIn("dsir_shard_config.json", names)
                    self.assertIn("modeling.py", names)
                    zf.extractall(ex_dir)

                script_src = (ex_dir / "train_distributed.py").read_text(encoding="utf-8")
                ast.parse(script_src)  # must be syntactically clean

                out_lora = ex_dir / "dry.lora.gguf"
                proc = subprocess.run(
                    [sys.executable, str(ex_dir / "train_distributed.py"), "--dry-run", "--cpu", "--out", str(out_lora)],
                    cwd=str(ex_dir), capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue(out_lora.is_file())
                rd = GGUFReader(str(out_lora))
                try:
                    self.assertIn("blk.0.attn_output.weight.lora_a", {t.name for t in rd.tensors})
                finally:
                    del rd


if __name__ == "__main__":
    unittest.main(verbosity=2)
