"""Offline mathematical parity & end-to-end tests for lora_core.py (stdlib unittest)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import codegen_pytorch as cpt
import dataset_core as dsc
import gguf_core as core
import lora_core as lrc
import trace_core as tc
from tests.test_codegen_pytorch import write_smollm2_mini_gguf


class TestLoraCore(unittest.TestCase):
    def test_quantized_base_linear_gradient_parity(self):
        rng = np.random.default_rng(123)
        in_f, out_f, r = 64, 48, 4
        w_np = (rng.standard_normal((out_f, in_f)) * 0.1).astype(np.float32)
        b_np = (rng.standard_normal(out_f) * 0.05).astype(np.float32)
        x_np = (rng.standard_normal((2, 5, in_f)) * 0.2).astype(np.float32)
        a_np = (rng.standard_normal((r, in_f)) * 0.1).astype(np.float32)
        lb_np = (rng.standard_normal((out_f, r)) * 0.1).astype(np.float32)
        scale = 2.0

        # Reference standard nn.Linear + LoRA
        x_ref = torch.tensor(x_np, requires_grad=True)
        w_ref = torch.tensor(w_np, requires_grad=False)
        b_ref = torch.tensor(b_np, requires_grad=False)
        a_ref = nn.Parameter(torch.tensor(a_np))
        lb_ref = nn.Parameter(torch.tensor(lb_np))
        y_ref = F.linear(x_ref, w_ref, b_ref) + scale * F.linear(F.linear(x_ref, a_ref), lb_ref)
        loss_ref = (y_ref ** 2).mean()
        loss_ref.backward()

        # QuantizedBaseLinear backed by _WeightLRUCache (zero base grad!)
        dummy_spec = mock.Mock(has_scale_tensors=False, rope_gguf_interleaved=False)
        cache = lrc._WeightLRUCache({}, budget_bytes=64 * 1024 * 1024, spec=dummy_spec, extra_edits={"w": w_np})
        qmod = lrc.QuantizedBaseLinear(in_f, out_f, "w", cache, bias=torch.tensor(b_np))
        qmod.attach_lora(r, alpha=r * scale, use_rslora=False)
        with torch.no_grad():
            qmod.lora_a.copy_(torch.tensor(a_np))
            qmod.lora_b.copy_(torch.tensor(lb_np))
        x_q = torch.tensor(x_np, requires_grad=True)
        y_q = qmod(x_q)
        loss_q = (y_q ** 2).mean()
        loss_q.backward()

        self.assertLess(float((y_q - y_ref).abs().max().item()), 1e-5)
        self.assertLess(float((x_q.grad - x_ref.grad).abs().max().item()), 1e-5)
        self.assertLess(float((qmod.lora_a.grad - a_ref.grad).abs().max().item()), 1e-5)
        self.assertLess(float((qmod.lora_b.grad - lb_ref.grad).abs().max().item()), 1e-5)
        # Base weights must have zero parameter storage in qmod
        self.assertEqual(set(n for n, _ in qmod.named_parameters()), {"lora_a", "lora_b"})

    def test_rope_inverse_permutation_roundtrip_parity(self):
        """MANDATORY: PyTorch(W_hf + s * B_hf @ A) == trace_core(W_gguf + s * (P^-1 B_hf) @ A) within < 1e-4."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_f32.gguf", quant="F32")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                model, spec, tok, meta, proj_map, cache = lrc.load_quantized_base_model(ws, which="original", log=lambda m: None)
                self.assertTrue(spec.rope_gguf_interleaved)

                torch.manual_seed(7)
                r, alpha = 4, 8.0
                scale = alpha / r
                q_mod = model.model.layers[0].self_attn.q_proj
                k_mod = model.model.layers[0].self_attn.k_proj
                q_mod.attach_lora(r, alpha)
                k_mod.attach_lora(r, alpha)
                with torch.no_grad():
                    q_mod.lora_a.normal_(0, 0.15)
                    q_mod.lora_b.normal_(0, 0.15)
                    k_mod.lora_a.normal_(0, 0.15)
                    k_mod.lora_b.normal_(0, 0.15)

                ids = [1, 5, 9, 13, 21, 30]
                x = torch.tensor([ids], dtype=torch.long)
                with torch.no_grad():
                    logits_pt = model(input_ids=x).logits[0].numpy()

                # Save adapter via _save_adapter_bundle (applies P^-1 to B_hf!) and merge into F32 GGUF
                attached = [("blk.0.attn_q.weight", q_mod), ("blk.0.attn_k.weight", k_mod)]
                cfg = lrc.LoraTrainConfig(name="rope_test", rank=r, lora_alpha=alpha)
                lrc._save_adapter_bundle(ws, cfg, spec, attached, lrc._snapshot_lora_state(attached),
                                         [], None, None, None, 100, 0.1)
                lrc.apply_lora_to_workspace(ws, "rope_test", computed_name="rope_patch")
                merged_path = tmp_path / "merged_exact.gguf"
                core.export_gguf(ws, out_path=merged_path, log=lambda m: None, exact=True, record=False)

                tc_model, _tc_tok, _tc_meta = tc.load_file(merged_path)
                st, rec = tc.State(tc_model.n_layer), tc.NullRecorder()
                xf = tc_model.forward(ids, st, rec)
                logits_gguf = tc_model.logits(xf)
                diff = float(np.max(np.abs(logits_pt - logits_gguf)))
                self.assertLess(diff, 1e-4, f"RoPE P^-1 round-trip mismatch: max_abs={diff}")

    def test_train_five_categories_export_f16_and_same_bit_q8_merge(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_q8.gguf", quant="Q8_0")[0]
            specs = []
            for i, (cat, pct) in enumerate([("Math", 25.0), ("Code", 25.0), ("Reason", 25.0), ("Chat", 12.5), ("Facts", 12.5)]):
                p = tmp_path / f"{cat.lower()}.jsonl"
                if cat == "Chat":
                    lines = [json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "123"}]}) for _ in range(8)]
                elif cat == "Facts":
                    lines = [json.dumps({"text": "123 true mars venus"}) for _ in range(8)]
                else:
                    lines = [json.dumps({"question": f"{cat} Q", "answer": "123"}) for _ in range(8)]
                p.write_text("\n".join(lines), encoding="utf-8")
                specs.append(dsc.DatasetSourceSpec(
                    source_id=f"d{i}", category=cat, origin="local", local_path=str(p),
                    take_mode="percent", take_value=100.0, mix_pct=pct,
                ))

            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                mix = dsc.build_mixture(dsc.DatasetMixtureSpec(sources=specs, total_samples=40, val_ratio=0.2, seed=42), log=lambda m: None)
                cfg = lrc.LoraTrainConfig(
                    name="mix5", rank=4, lora_alpha=16.0,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
                    learning_rate=8e-3, epochs=4, micro_batch_size=2, grad_accum_steps=2,
                    max_seq_len=64, eval_every_steps=4, cache_budget_mb=64,
                )
                meta = lrc.train_lora(ws, mix, cfg, log=lambda m: None)
                self.assertTrue(len(meta["history"]) >= 4)
                first_loss = meta["history"][0]["train_loss"]
                last_loss = meta["history"][-1]["train_loss"]
                self.assertLess(last_loss, first_loss * 0.75, f"Expected loss drop: {first_loss} -> {last_loss}")

                # Standalone F16 llama.cpp LoRA .gguf
                exp = lrc.export_lora_gguf(ws, "mix5", dtype="F16")
                rd = GGUFReader(exp["path"])
                self.assertEqual(bytes(rd.fields["general.type"].parts[-1]).decode("utf-8"), "adapter")
                self.assertEqual(bytes(rd.fields["adapter.type"].parts[-1]).decode("utf-8"), "lora")
                t_names = {t.name for t in rd.tensors}
                self.assertIn("blk.0.attn_q.weight.lora_a", t_names)
                self.assertIn("blk.0.attn_q.weight.lora_b", t_names)

                # Q8_0 guard: rank=4 MUST fail cleanly
                with self.assertRaisesRegex(ValueError, "divisible by 32"):
                    lrc.export_lora_gguf(ws, "mix5", dtype="Q8_0")

                # Factored lora_v1 patch -> Same-Bit Q8_0 merged GGUF export!
                lrc.apply_lora_to_workspace(ws, "mix5")
                orig_rd = GGUFReader(gguf_path)
                orig_types = {t.name: t.tensor_type.name for t in orig_rd.tensors}
                orig_emb = np.array(next(t for t in orig_rd.tensors if t.name == "token_embd.weight").data)
                del orig_rd

                merged_q8 = tmp_path / "merged_q8.gguf"
                core.export_gguf(ws, out_path=merged_q8, log=lambda m: None, exact=False, record=False)
                m_rd = GGUFReader(merged_q8)
                merged_types = {t.name: t.tensor_type.name for t in m_rd.tensors}
                self.assertEqual(merged_types, orig_types)
                merged_emb = np.array(next(t for t in m_rd.tensors if t.name == "token_embd.weight").data)
                # Untouched tensor MUST be byte-for-byte identical
                self.assertTrue(np.array_equal(orig_emb, merged_emb))

    def test_detect_turn_end_ids_gemma3_and_chatml(self):
        class _FakeTok:
            eos_id = 1
            bos = None
            def __init__(self, mapping, stop_set):
                self._m = mapping
                self._s = stop_set
            def encode(self, text, special=True):
                out = []
                i = 0
                while i < len(text):
                    matched = False
                    for tok_s, tid in sorted(self._m.items(), key=lambda kv: -len(kv[0])):
                        if text.startswith(tok_s, i):
                            out.append(tid)
                            i += len(tok_s)
                            matched = True
                            break
                    if not matched:
                        out.append(50)
                        i += 1
                return out
            def is_stop(self, tid):
                return tid in self._s

        gemma_tpl = (
            "{% for m in messages %}<start_of_turn>{{ 'model' if m['role'] == 'assistant' else m['role'] }}\n"
            "{{ m['content'] }}<end_of_turn>\n{% endfor %}"
            "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
        )
        g_tok = _FakeTok({"<end_of_turn>": 106, "\n": 107, "<start_of_turn>": 105, "5": 99}, {1, 106})
        g_meta = {"tokenizer.chat_template": gemma_tpl, "tokenizer.ggml.bos_token_id": 2, "tokenizer.ggml.eos_token_id": 1}
        self.assertEqual(lrc._detect_turn_end_ids(g_tok, g_meta), [106])
        ex = dsc.CanonicalExample(
            ex_id="g:0", source_id="g", category="Math", kind="qa",
            messages=[{"role": "user", "content": "2+3?"}, {"role": "assistant", "content": "5"}],
        )
        ids, lbls = lrc.encode_example(g_tok, g_meta, ex, 64)
        self.assertEqual(ids[-1], 106)
        self.assertEqual(lbls[-1], 106)

        chatml_tpl = (
            "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        c_tok = _FakeTok({"<|im_end|>": 200, "\n": 198, "<|im_start|>": 199, "5": 99}, {200})
        c_meta = {"tokenizer.chat_template": chatml_tpl, "tokenizer.ggml.eos_token_id": 1}
        self.assertEqual(lrc._detect_turn_end_ids(c_tok, c_meta), [200])

    def test_masked_lm_head_loss_matches_full_logits(self):
        torch.manual_seed(0)
        B, T, D, V = 2, 7, 16, 100
        hidden = torch.randn(B, T, D, requires_grad=True)
        labels = torch.tensor([[-100, -100, 3, 5, 7, -100, 9], [-100, 2, -100, 4, 6, 8, 1]], dtype=torch.long)

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(D, V, bias=False)

        m = _M()
        spec = mock.Mock(vocab_size=V, logit_scale=1.0, final_logit_softcapping=0.0)
        full_logits = m.lm_head(hidden)
        ref = F.cross_entropy(full_logits[:, :-1, :].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
        got, miss, t_ids = lrc.masked_lm_head_loss(m, hidden, labels, spec, return_top1_miss=True)
        self.assertLess(float((got - ref).abs().item()), 1e-6)
        self.assertEqual(int(t_ids.numel()), 9)
        self.assertIsNotNone(miss)

        # Force chunked path by pretending vocab is huge
        spec_big = mock.Mock(vocab_size=4 * 1024 * 1024, logit_scale=1.0, final_logit_softcapping=0.0)
        got_c, miss_c, _ = lrc.masked_lm_head_loss(m, hidden, labels, spec_big, return_top1_miss=True)
        self.assertLess(float((got_c - ref).abs().item()), 1e-6)
        self.assertAlmostEqual(miss_c, miss, places=6)

    def test_compact_bf16_embedding_and_lm_head(self):
        torch.manual_seed(1)
        w_f32 = torch.randn(256, 32) * 0.05
        w_bf16 = w_f32.to(torch.bfloat16)
        emb = lrc._CompactEmbedding(w_bf16)
        head = lrc._CompactLMHead(w_bf16)
        self.assertEqual(emb.weight.element_size(), 2)
        x_ids = torch.tensor([[1, 5, 9, 12]], dtype=torch.long)
        h = emb(x_ids).detach().requires_grad_(True)
        self.assertEqual(h.dtype, torch.float32)
        lg = head(h)
        self.assertEqual(lg.dtype, torch.float32)
        loss = lg.pow(2).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(h.grad)

    def test_warm_base_model_reuse_and_release(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_reuse.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                try:
                    b1 = lrc.acquire_base_model(ws, which="original", cache_budget_mb=0, log=lambda m: None)
                    b2 = lrc.acquire_base_model(ws, which="original", cache_budget_mb=0, log=lambda m: None)
                    self.assertIs(b1[0], b2[0])
                    res = lrc.release_base_model()
                    self.assertTrue(res["freed"])
                    self.assertIsNone(lrc._LOADED_BASE["bundle"])
                finally:
                    lrc.release_base_model()

    def test_q4_0_optimal_block_encoder_bit_exact_and_lower_mse(self):
        from gguf import GGMLQuantizationType as QT
        rng = np.random.default_rng(17)
        vals = (rng.standard_normal((64, 32)) * 0.1).astype(np.float32)
        base_enc = core._quantize_blocks(vals, QT.Q4_0)
        opt_enc = core._quantize_blocks_optimal(vals, QT.Q4_0)
        self.assertEqual(opt_enc.shape, base_enc.shape)
        # Verify exact bit-layout matches gguf_core._decode
        base_mse = float(np.mean((core._decode(base_enc, QT.Q4_0).reshape(64, 32) - vals) ** 2))
        opt_mse = float(np.mean((core._decode(opt_enc, QT.Q4_0).reshape(64, 32) - vals) ** 2))
        self.assertLessEqual(opt_mse, base_mse)
        self.assertLess(opt_mse, base_mse * 0.999)

    def test_smart_quant_export_promotes_only_modified_q4_tensors(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_q4.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                adir = lrc.adapters_dir(ws) / "sq"
                adir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(3)
                a = (rng.standard_normal((4, 96)) * 0.05).astype(np.float32)
                b = (rng.standard_normal((64, 4)) * 0.05).astype(np.float32)
                np.savez(adir / "adapter_weights.npz", n=np.array(1), rank=np.array(4), scale=np.array(1.0, np.float32),
                         tensor0=np.array("blk.0.attn_output.weight"), lora_a0=a, lora_b0=b)
                (adir / "adapter_meta.json").write_text(json.dumps({"name": "sq", "arch": "llama", "rank": 4}), encoding="utf-8")
                lrc.apply_lora_to_workspace(ws, "sq", computed_name="sq_patch")

                p_smart = tmp_path / "smart.gguf"
                core.export_gguf(ws, out_path=p_smart, log=lambda m: None, exact=False, record=False, smart_quant=True)
                rs = GGUFReader(p_smart)
                types = {t.name: t.tensor_type.name for t in rs.tensors}
                self.assertEqual(types["blk.0.attn_output.weight"], "Q8_0")
                self.assertEqual(types["blk.1.attn_output.weight"], "Q4_0")
                self.assertEqual(types["blk.0.ffn_down.weight"], "Q4_0")

    def test_frozen_prefix_forward_and_bucketed_batches(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_fp.gguf", quant="F32")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                model, spec, tok, meta, _, _ = lrc.load_quantized_base_model(ws, which="original", log=lambda m: None)
                model.train()
                mod_l2 = model.model.layers[2].mlp.down_proj
                mod_l2.attach_lora(4, 8.0, use_rslora=True)
                with torch.no_grad():
                    mod_l2.lora_b.normal_(0, 0.1)
                x = torch.tensor([[1, 4, 8, 12, 16]], dtype=torch.long)

                h_full = model.model(input_ids=x)
                h_full.sum().backward()
                ga_full = mod_l2.lora_a.grad.clone()
                gb_full = mod_l2.lora_b.grad.clone()
                mod_l2.lora_a.grad = mod_l2.lora_b.grad = None

                h_pref = lrc._forward_hidden(model, x, None, spec, first_trainable_layer=2, neftune_alpha=0.0)
                h_pref.sum().backward()
                self.assertLess(float((h_pref - h_full).abs().max().item()), 1e-6)
                self.assertLess(float((mod_l2.lora_a.grad - ga_full).abs().max().item()), 1e-6)
                self.assertLess(float((mod_l2.lora_b.grad - gb_full).abs().max().item()), 1e-6)

        items = [("c", list(range(k)), list(range(k))) for k in (5, 30, 8, 28, 6, 25, 10, 12, 3, 29)]
        batches = lrc._bucketed_micro_batches(items, micro_batch_size=3, rng=np.random.default_rng(0))
        seen = sorted(len(it[1]) for b in batches for it in b)
        self.assertEqual(seen, sorted(len(it[1]) for it in items))

    def test_qat_ste_runs_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_ste.gguf", quant="Q4_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                mix = {
                    "train": [dsc.CanonicalExample(ex_id=f"x:{i}", source_id="x", category="Q", kind="qa",
                                                   messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "123"}])
                              for i in range(6)],
                    "val": [],
                    "per_source": [],
                }
                cfg = lrc.LoraTrainConfig(
                    name="ste_t", rank=4, lora_alpha=8.0, target_modules=["q_proj", "down_proj"],
                    target_layers=[2], learning_rate=2e-3, epochs=2, micro_batch_size=2,
                    grad_accum_steps=1, max_seq_len=48, protect_normal=False, qat_ste_ratio=0.5,
                )
                meta = lrc.train_lora(ws, mix, cfg, log=lambda m: None)
                self.assertTrue(len(meta["history"]) >= 4)
                self.assertTrue(all(h["train_loss"] is not None for h in meta["history"]))

    def test_sparse_kl_loss_zero_at_init_and_positive_after_perturbation(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_kl.gguf", quant="F32")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                model, spec, tok, meta, _, _ = lrc.load_quantized_base_model(ws, which="original", log=lambda m: None)
                mod_q = model.model.layers[0].self_attn.q_proj
                mod_q.attach_lora(4, 8.0, use_rslora=True)
                ids = [1, 4, 8, 12, 16, 20]
                lbls = [-100, -100, 8, 12, 16, 20]
                with torch.no_grad():
                    h0 = model.model(input_ids=torch.tensor([ids], dtype=torch.long))
                    lg0 = model.lm_head(h0[:, 1:-1, :]).reshape(-1, spec.vocab_size)
                    lp0 = F.log_softmax(lg0.float(), dim=-1)
                    ref_lp, ref_idx = torch.topk(lp0, k=min(32, spec.vocab_size), dim=-1)
                kl0 = float(lrc.sparse_kl_loss(model, h0, torch.tensor([lbls], dtype=torch.long), spec, ref_idx, ref_lp).item())
                self.assertLess(kl0, 1e-5)

                with torch.no_grad():
                    mod_q.lora_b.normal_(0, 0.3)
                    h1 = model.model(input_ids=torch.tensor([ids], dtype=torch.long))
                kl1 = float(lrc.sparse_kl_loss(model, h1, torch.tensor([lbls], dtype=torch.long), spec, ref_idx, ref_lp).item())
                self.assertGreater(kl1, 1e-3)

    def test_rslora_lora_plus_and_dora_step0_identity(self):
        rng = np.random.default_rng(99)
        in_f, out_f, r = 32, 24, 4
        w_np = (rng.standard_normal((out_f, in_f)) * 0.1).astype(np.float32)
        x_np = (rng.standard_normal((2, 3, in_f)) * 0.2).astype(np.float32)
        dummy_spec = mock.Mock(has_scale_tensors=False, rope_gguf_interleaved=False)
        cache = lrc._WeightLRUCache({}, budget_bytes=64 * 1024 * 1024, spec=dummy_spec, extra_edits={"w": w_np})

        # rsLoRA scaling = alpha / sqrt(r)
        qm = lrc.QuantizedBaseLinear(in_f, out_f, "w", cache)
        qm.attach_lora(r, alpha=8.0, use_rslora=True, use_dora=False)
        self.assertAlmostEqual(qm.lora_scale, 8.0 / np.sqrt(r), places=6)

        # DoRA step 0 (B=0, m=||W0||_row) MUST equal untouched base output identically
        qd = lrc.QuantizedBaseLinear(in_f, out_f, "w", cache)
        qd.attach_lora(r, alpha=8.0, use_rslora=True, use_dora=True)
        x_t = torch.tensor(x_np, requires_grad=True)
        y_base = F.linear(x_t, torch.tensor(w_np))
        y_dora = qd(x_t)
        self.assertLess(float((y_dora - y_base).abs().max().item()), 1e-5)
        y_dora.pow(2).mean().backward()
        self.assertIsNotNone(qd.lora_a.grad)
        self.assertIsNotNone(qd.lora_b.grad)
        self.assertIsNotNone(qd.dora_m.grad)
        self.assertTrue(torch.isfinite(qd.dora_m.grad).all())

    def test_streaming_lora_merge_matches_dense_merge(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_stream.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                adir = lrc.adapters_dir(ws) / "sm"
                adir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(7)
                a = (rng.standard_normal((4, 96)) * 0.05).astype(np.float32)
                b = (rng.standard_normal((64, 4)) * 0.05).astype(np.float32)
                np.savez(adir / "adapter_weights.npz", n=np.array(1), rank=np.array(4), scale=np.array(1.0, np.float32),
                         tensor0=np.array("blk.0.attn_output.weight"), lora_a0=a, lora_b0=b)
                (adir / "adapter_meta.json").write_text(json.dumps({"name": "sm", "arch": "llama", "rank": 4}), encoding="utf-8")
                lrc.apply_lora_to_workspace(ws, "sm", computed_name="sm_patch")

                # Streamed export (pure lora_v1 path)
                p_stream = tmp_path / "streamed.gguf"
                logs = []
                core.export_gguf(ws, out_path=p_stream, log=logs.append, exact=False, record=False)
                self.assertTrue(any("LoRA adapter merge" in ln and "streamed" in ln for ln in logs))

                # Dense reference export (force _apply_all_edits by writing a trivial script)
                (core.workspace_dir(ws) / "edit_weights.py").write_text("def edit(w):\n    pass\n", encoding="utf-8")
                p_dense = tmp_path / "dense.gguf"
                core.export_gguf(ws, out_path=p_dense, log=lambda m: None, exact=False, record=False)

                r_s = GGUFReader(p_stream)
                r_d = GGUFReader(p_dense)
                ts = next(t for t in r_s.tensors if t.name == "blk.0.attn_output.weight")
                td_ = next(t for t in r_d.tensors if t.name == "blk.0.attn_output.weight")
                self.assertTrue(np.array_equal(ts.data, td_.data))
                self.assertEqual(ts.tensor_type.name, "Q8_0")

    def test_q8_0_adapter_succeeds_when_rank_32_aligned(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gguf_path = write_smollm2_mini_gguf(tmp_path / "mini_q8_r32.gguf", quant="Q8_0")[0]
            with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
                ws = core.extract_workspace(gguf_path, log=lambda m: None)
                adir = lrc.adapters_dir(ws) / "r32"
                adir.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(0)
                a = rng.standard_normal((32, 64)).astype(np.float32) * 0.01
                b = rng.standard_normal((64, 32)).astype(np.float32) * 0.01
                np.savez(adir / "adapter_weights.npz", n=np.array(1), rank=np.array(32), scale=np.array(1.0, np.float32),
                         tensor0=np.array("blk.0.attn_output.weight"), lora_a0=a, lora_b0=b)
                (adir / "adapter_meta.json").write_text(json.dumps({"name": "r32", "arch": "llama", "rank": 32}), encoding="utf-8")
                exp = lrc.export_lora_gguf(ws, "r32", dtype="Q8_0")
                rd = GGUFReader(exp["path"])
                self.assertTrue(all(t.tensor_type.name == "Q8_0" for t in rd.tensors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
