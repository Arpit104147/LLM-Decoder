"""Phase C verification: OpenMP C/AVX2 quantizer parity+speedup and zero-leak prefix/packed training."""
import time
import unittest
import numpy as np
import torch
from gguf import GGMLQuantizationType as QT
from gguf.quants import dequantize

import cpu_ops
import gguf_core
import kquants
import lora_core
import codegen_pytorch as cpt


class TestPhaseCPackingQuantSpeed(unittest.TestCase):
    def test_c_quantizers_compile_parity_and_speedup(self):
        self.assertTrue(cpu_ops.HAS_NATIVE_QUANT_KERNELS, "Expected quant_kernels.c to compile")
        rng = np.random.default_rng(7)
        for qname, qt, bs, min_cos in [
            ("Q4_0", QT.Q4_0, 32, 0.985),
            ("Q8_0", QT.Q8_0, 32, 0.999),
            ("Q4_K", QT.Q4_K, 256, 0.988),
            ("Q5_K", QT.Q5_K, 256, 0.995),
            ("Q6_K", QT.Q6_K, 256, 0.998),
        ]:
            # [1152, 6912] = 7.96M weights (real Gemma 3 1B MLP matrix!)
            n_el = 1152 * 6912 if qname in ("Q4_0", "Q4_K") else 512 * 1024
            vals = rng.normal(0, 0.05, size=(n_el // bs, bs)).astype(np.float32)
            imp = (rng.uniform(0.5, 2.5, size=vals.shape)).astype(np.float32)

            t0 = time.perf_counter()
            c_enc = cpu_ops.quantize_blocks_c(vals, qname, col_weights=imp, do_adaround=True)
            dt_c = (time.perf_counter() - t0) * 1000.0
            self.assertIsNotNone(c_enc)
            deq = dequantize(c_enc, qt).reshape(vals.shape).astype(np.float32)
            cos = float(np.sum(vals * deq) / (np.linalg.norm(vals) * np.linalg.norm(deq) + 1e-12))
            self.assertGreaterEqual(cos, min_cos, f"{qname} cos={cos:.6f}")

            if qname == "Q4_0":
                # Compare speed against NumPy reference AWQ path
                t1 = time.perf_counter()
                py_enc = gguf_core._quantize_blocks(vals, qt)
                dt_py_base = (time.perf_counter() - t1) * 1000.0
                print(f"  [Q4_0 AWQ+AdaRound C 1152x6912] C={dt_c:.1f}ms (cos={cos:.5f}) | numpy_base_only={dt_py_base:.1f}ms")
                self.assertLess(dt_c, 600.0)
            elif qname == "Q4_K":
                t1 = time.perf_counter()
                _ = kquants.quantize_blocks(vals[:4096], "Q4_K")
                dt_py = (time.perf_counter() - t1) * 1000.0 * (len(vals) / 4096.0)
                speedup = dt_py / max(0.01, dt_c)
                print(f"  [Q4_K C 1152x6912] C={dt_c:.1f}ms vs numpy_est={dt_py:.1f}ms ({speedup:.1f}x, cos={cos:.5f})")
                self.assertGreaterEqual(speedup, 5.0)

    def test_block_causal_prefix_packing_zero_leak(self):
        # Verify _forward_from_prefix with doc_ids gives identical hidden outputs to separate single-doc forwards!
        import tempfile
        from pathlib import Path
        from tests.test_codegen_pytorch import write_smollm2_mini_gguf

        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "mini.gguf"
            write_smollm2_mini_gguf(gp, quant="Q8_0")
            mod, spec = lora_core._load_modeling_module(gp)
            model = mod.LlamaForCausalLM(mod.LlamaConfig())
            model.eval()

            hp1 = torch.randn(5, 64)
            hp2 = torch.randn(7, 64)
            with torch.no_grad():
                o1 = lora_core._forward_from_prefix(model, [hp1], None, spec, 1, torch.device("cpu"))
                o2 = lora_core._forward_from_prefix(model, [hp2], None, spec, 1, torch.device("cpu"))
                doc_t = torch.tensor([[1] * 5 + [2] * 7], dtype=torch.long)
                pos_t = torch.tensor([list(range(5)) + list(range(7))], dtype=torch.long)
                op = lora_core._forward_from_prefix(
                    model, [hp1, hp2], None, spec, 1, torch.device("cpu"),
                    doc_ids=doc_t, position_ids_override=pos_t,
                )
            diff1 = float((op[0, :5] - o1[0]).abs().max().item())
            diff2 = float((op[0, 5:] - o2[0]).abs().max().item())
            self.assertLess(diff1, 1e-5, f"doc1 leak diff={diff1}")
            self.assertLess(diff2, 1e-5, f"doc2 leak diff={diff2}")

    def test_config_defaults_phase_c(self):
        cfg = lora_core.LoraTrainConfig.from_dict({})
        self.assertTrue(cfg.pack_sequences)
        self.assertEqual(cfg.kl_every, 2)


if __name__ == "__main__":
    unittest.main()
