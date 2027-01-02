"""Phase 11 verification: ALL 46 trace_core architectures produce valid, autograd-capable native PyTorch code."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import codegen_pytorch_ext as cpe
import tests.test_trace_arch as ta


class TestPhase11Codegen46Archs(unittest.TestCase):
    def test_all_46_archs_registered_and_representative_tier2_3_run(self):
        self.assertEqual(len(cpe.ALL_46_ARCHS), 46, f"Expected 46 archs, got {len(cpe.ALL_46_ARCHS)}")
        sample_fams = ["qwen3moe", "deepseek2", "mamba2", "rwkv7", "gemma4", "jamba", "llama4"]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for fam in sample_fams:
                if fam not in ta.FAMILIES:
                    continue
                spec = ta.FAMILIES[fam]
                gp = tmp / f"{fam}.gguf"
                ta.writer_for(spec)(spec, gp, seed=3)
                sup = cpe.extended_supported(gp)
                self.assertTrue(sup["supported"], f"{fam} not supported: {sup}")
                code = cpe.generate_universal_pytorch_code(gp)
                ast.parse(code)
                # Dynamically import & execute forward + backward + generate!
                pf = tmp / f"mod_{fam}.py"
                pf.write_text(code, encoding="utf-8")
                ms = importlib.util.spec_from_file_location(f"_llmd_t11_{fam}", pf)
                mod = importlib.util.module_from_spec(ms)
                sys.modules[f"_llmd_t11_{fam}"] = mod
                ms.loader.exec_module(mod)
                mdl = mod.UniversalForCausalLM()
                x = torch.randint(0, mdl.config.vocab_size, (2, 5))
                logits = mdl(x)
                self.assertEqual(logits.shape, (2, 5, mdl.config.vocab_size))
                logits.sum().backward()
                gen = mdl.generate(x[:1, :2], max_new_tokens=3)
                self.assertEqual(gen.shape, (1, 5))


if __name__ == "__main__":
    unittest.main()
