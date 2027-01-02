"""Phase D verification: B4 real mmproj transformer fwd, B5 GGUF loader, B6 AWQ/MLX/HF+tok import, B7 JSON-Schema prefix parser."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from gguf import GGUFReader, GGUFWriter

import codegen_pytorch_ext as cpe
import format_interop as fip
import grammar_core as gc_mod
import lora_core as lrc
import mm_core as mmc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestPhaseDDeepFixes(unittest.TestCase):
    def test_b4_mmproj_real_transformer_grad_flow(self):
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "mini.gguf"
            write_smollm2_mini_gguf(gp, quant="Q8_0")
            mod, spec = lrc._load_modeling_module(gp)
            model = mod.LlamaForCausalLM(mod.LlamaConfig())
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)

            vis_emb = torch.randn(1, 3, spec.hidden_size, requires_grad=True)
            txt_emb = torch.randn(1, 4, spec.hidden_size).detach()  # detached so ALL grad MUST pass via attention!
            fused = torch.cat([vis_emb, txt_emb], dim=1)
            hidden = mmc._forward_from_embeds(model, fused, spec)
            loss = hidden[:, 3:, :].sum()
            loss.backward()
            self.assertIsNotNone(vis_emb.grad)
            self.assertGreater(float(vis_emb.grad.norm().item()), 1e-6)

    def test_b5_universal_load_gguf_weights(self):
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "mini_moe.gguf"
            rng = np.random.default_rng(1)
            V, D, L, E, inter = 64, 32, 2, 4, 64
            emb = rng.normal(0, 0.1, (V, D)).astype(np.float32)
            router = rng.normal(0, 0.1, (E, D)).astype(np.float32)
            w = GGUFWriter(str(gp), "qwen3moe")
            w.add_uint32("qwen3moe.block_count", L)
            w.add_uint32("qwen3moe.embedding_length", D)
            w.add_uint32("qwen3moe.expert_count", E)
            w.add_uint32("qwen3moe.expert_used_count", 2)
            w.add_uint32("qwen3moe.attention.head_count", 4)
            w.add_uint32("qwen3moe.attention.head_count_kv", 2)
            w.add_tensor("token_embd.weight", emb)
            w.add_tensor("output_norm.weight", np.ones((D,), dtype=np.float32))
            for li in range(L):
                w.add_tensor(f"blk.{li}.attn_norm.weight", np.ones((D,), dtype=np.float32))
                w.add_tensor(f"blk.{li}.ffn_gate_inp.weight", router)
                w.add_tensor(f"blk.{li}.ffn_gate_exps.weight", np.zeros((E, inter, D), dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            src = cpe.generate_universal_pytorch_code(gp)
            self.assertIn("def load_gguf_weights", src)
            ns: dict = {}
            exec(compile(src, "<gen_moe>", "exec"), ns)
            m = ns["UniversalForCausalLM"].load_gguf_weights(str(gp))
            np.testing.assert_allclose(m.embed_tokens.weight.detach().numpy(), emb, atol=1e-5)
            np.testing.assert_allclose(m.ffns[0].gate.weight.detach().numpy(), router, atol=1e-5)
            self.assertIn("lm_head.weight (tied)", m.load_info["loaded"])

    def test_b6_import_any_awq_mlx_and_embedded_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. HF + tokenizer.json
            hf_dir = Path(td) / "hf"
            hf_dir.mkdir()
            (hf_dir / "config.json").write_text(json.dumps({
                "model_type": "qwen2", "hidden_size": 16, "intermediate_size": 32,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                "max_position_embeddings": 128,
            }), encoding="utf-8")
            (hf_dir / "tokenizer.json").write_text(json.dumps({
                "model": {"type": "BPE", "vocab": {"<s>": 0, "hello": 1, "world": 2, "</s>": 3}, "merges": ["h e"]},
                "added_tokens": [{"id": 0, "content": "<s>", "special": True}, {"id": 3, "content": "</s>", "special": True}],
            }), encoding="utf-8")
            (hf_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}), encoding="utf-8")
            emb = np.random.default_rng(3).normal(0, 0.1, (4, 16)).astype(np.float32)
            fip.write_safetensors(hf_dir / "model.safetensors", {"model.embed_tokens.weight": emb})
            out_hf = Path(td) / "out_hf.gguf"
            res = fip.import_any_to_gguf(hf_dir, out_hf)
            self.assertTrue(res["tokenizer_embedded"])
            rd = GGUFReader(str(out_hf))
            self.assertIn("tokenizer.ggml.tokens", rd.fields)

            # 2. AWQ directory
            awq_dir = Path(td) / "awq"
            awq_dir.mkdir()
            (awq_dir / "config.json").write_text(json.dumps({
                "model_type": "qwen2", "hidden_size": 16, "intermediate_size": 32,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                "quantization_config": {"quant_method": "awq", "group_size": 16, "bits": 4},
            }), encoding="utf-8")
            qw = np.zeros((16, 2), dtype=np.int32)
            qz = np.zeros((1, 2), dtype=np.int32)
            sc = np.ones((1, 16), dtype=np.float32) * 0.5
            fip.write_safetensors(awq_dir / "model.safetensors", {
                "model.layers.0.self_attn.q_proj.qweight": qw,
                "model.layers.0.self_attn.q_proj.qzeros": qz,
                "model.layers.0.self_attn.q_proj.scales": sc,
            })
            out_awq = Path(td) / "out_awq.gguf"
            res_a = fip.import_any_to_gguf(awq_dir, out_awq)
            self.assertEqual(res_a["format_detected"], "awq")
            self.assertEqual(res_a["tensors"], 1)
            rd_a = GGUFReader(str(out_awq))
            self.assertEqual([t.name for t in rd_a.tensors], ["blk.0.attn_q.weight"])

            # 3. MLX directory
            mlx_dir = Path(td) / "mlx"
            mlx_dir.mkdir()
            (mlx_dir / "config.json").write_text(json.dumps({
                "model_type": "qwen2", "hidden_size": 16, "intermediate_size": 32,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                "quantization": {"group_size": 16, "bits": 4},
            }), encoding="utf-8")
            mw = np.zeros((16, 2), dtype=np.uint32)
            ms = np.ones((16, 1), dtype=np.float32)
            mb = np.zeros((16, 1), dtype=np.float32)
            fip.write_safetensors(mlx_dir / "model.safetensors", {
                "model.layers.0.self_attn.v_proj.weight": mw,
                "model.layers.0.self_attn.v_proj.scales": ms,
                "model.layers.0.self_attn.v_proj.biases": mb,
            })
            out_mlx = Path(td) / "out_mlx.gguf"
            res_m = fip.import_any_to_gguf(mlx_dir, out_mlx)
            self.assertEqual(res_m["format_detected"], "mlx")
            self.assertEqual(res_m["tensors"], 1)

    def test_b7_incremental_json_schema_prefix_parser(self):
        schema = {
            "type": "object",
            "required": ["role", "age"],
            "additionalProperties": False,
            "properties": {
                "role": {"type": "string", "enum": ["admin", "user"]},
                "age": {"type": "integer"},
            },
        }
        # Illegal mid-generation prefixes MUST be rejected immediately!
        self.assertFalse(gc_mod._is_valid_json_schema_prefix('{"bad', schema))
        self.assertFalse(gc_mod._is_valid_json_schema_prefix('{"role":"gu', schema))
        self.assertFalse(gc_mod._is_valid_json_schema_prefix('{"role":"admin","age":"str', schema))
        self.assertFalse(gc_mod._is_valid_json_schema_prefix('{"role":"admin","age":12.5', schema))
        # Valid mid-generation prefixes MUST be accepted!
        self.assertTrue(gc_mod._is_valid_json_schema_prefix('{"ro', schema))
        self.assertTrue(gc_mod._is_valid_json_schema_prefix('{"role":"ad', schema))
        self.assertTrue(gc_mod._is_valid_json_schema_prefix('{"role":"admin","age":2', schema))
        self.assertTrue(gc_mod._is_valid_json_schema_prefix('{"role":"admin","age":21}', schema))

        # 15/15 random-logit character-by-character constrained generation must be 100% strictly valid!
        vocab = list('{}"[:,]0123456789abcdefghijklmnopqrstuvwxyz') + ["<eos>"]
        eos_id = len(vocab) - 1
        rng = np.random.default_rng(123)
        for _ in range(15):
            gm = gc_mod.GrammarMatcher(vocab, {eos_id}, json_schema=schema)
            for _step in range(120):
                mask = gm.allowed_token_mask()
                logits = rng.normal(0, 1, size=len(vocab)).astype(np.float32)
                logits[~mask] = -1e9
                tid = int(np.argmax(logits))
                if tid == eos_id:
                    break
                gm.advance(tid)
            if not gm._is_valid_complete(gm.buf):
                # Also verify prefix itself remained strictly valid at every step (no illegal keys/enums/types!)
                self.assertTrue(gc_mod._is_valid_json_schema_prefix(gm.buf, schema), f"Invalid prefix: {gm.buf!r}")
                continue
            obj = json.loads(gm.buf)
            self.assertIn(obj["role"], ("admin", "user"))
            self.assertIsInstance(obj["age"], int)
            self.assertEqual(set(obj.keys()), {"role", "age"})


if __name__ == "__main__":
    unittest.main()
