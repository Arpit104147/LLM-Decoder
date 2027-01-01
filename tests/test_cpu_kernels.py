"""Verification suite for Phase B: native AVX2/AVX-VNNI C kernels + Apple Cut Cross-Entropy."""
from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as QT

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cce_loss as cce
import cpu_ops
import gguf_core as core


class TestCPUKernelsAndCCE(unittest.TestCase):
    def test_native_kernels_compiled(self):
        st = cpu_ops.status()
        self.assertTrue(st["has_native_cpu_kernels"], f"Expected compiled C kernels, got {st}")
        print(f"  [CPU ops] compiled OK | avx_vnni={st['has_avx_vnni']} | quants={st['supported_quants']}")

    def test_all_four_quant_formats_fwd_and_bwd_parity(self):
        rng = np.random.default_rng(7)
        for qname, qt, tol_fwd in (
            ("Q4_0", QT.Q4_0, 2.5e-2),
            ("Q8_0", QT.Q8_0, 1.5e-2),
            ("Q4_K", QT.Q4_K, 2.5e-2),
            ("Q6_K", QT.Q6_K, 1.5e-2),
        ):
            for M, N, K in ((1, 32, 256), (3, 48, 256), (17, 64, 512)):
                bs = core.GGML_QUANT_SIZES[qt][0]
                w_f32 = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)
                enc = core._quantize_blocks(w_f32.reshape(-1, bs), qt).reshape(N, -1)
                w_deq = core._decode(enc, qt).reshape(N, K).astype(np.float32)
                x = torch.from_numpy((rng.standard_normal((M, K)) * 0.3).astype(np.float32))
                g = torch.from_numpy((rng.standard_normal((M, N)) * 0.2).astype(np.float32))

                y_ref = F.linear(x, torch.from_numpy(w_deq))
                y_got = cpu_ops.linear_fwd_raw(x, enc, qname, N, K)
                rel_fwd = float((y_got - y_ref).abs().max().item()) / max(1.0, float(y_ref.abs().max().item()))
                self.assertLess(rel_fwd, tol_fwd, f"{qname} ({M},{N},{K}) fwd rel_err={rel_fwd}")

                dx_ref = torch.matmul(g, torch.from_numpy(w_deq))
                dx_got = cpu_ops.linear_bwd_x_raw(g, enc, qname, N, K)
                err_bwd = float((dx_got - dx_ref).abs().max().item())
                self.assertLess(err_bwd, 2e-4, f"{qname} ({M},{N},{K}) bwd max_err={err_bwd}")

    def test_cut_cross_entropy_exact_and_sparse_parity(self):
        torch.manual_seed(0)
        for softcap, z_w, skip_t in ((0.0, 0.0, 0.0), (30.0, 1e-4, 0.0), (30.0, 1e-4, 1e-6)):
            T, D, V = 8, 64, 5000
            h_ref = torch.randn(T, D, requires_grad=True)
            h_cce = h_ref.detach().clone().requires_grad_(True)
            w = torch.randn(V, D) * 0.05
            y = torch.randint(0, V, (T,))
            wt = torch.tensor([1.0, 0.0, 1.0, 0.5, 1.0, 0.2, 1.0, 0.0])

            lg = F.linear(h_ref, w) * 0.9
            if softcap > 0:
                lg = torch.tanh(lg / softcap) * softcap
            per_tok = F.cross_entropy(lg, y, reduction="none")
            if z_w > 0:
                per_tok = per_tok + z_w * (torch.logsumexp(lg, dim=-1) ** 2)
            loss_ref = (per_tok * wt).sum() / wt.sum()
            loss_ref.backward()

            loss_cce = cce.cut_cross_entropy(
                h_cce, w, y, weights=wt, logit_scale=0.9, softcap=softcap,
                z_loss_weight=z_w, tile_size=1024, skip_thresh=skip_t,
            )
            loss_cce.backward()
            self.assertLess(float((loss_cce - loss_ref).abs().item()), 1e-5)
            tol_g = 1e-4 if skip_t == 0.0 else 5e-3
            self.assertLess(float((h_cce.grad - h_ref.grad).abs().max().item()), tol_g)

    def test_cce_sparse_kl_matches_dense(self):
        torch.manual_seed(3)
        T, D, V, K = 4, 32, 2000, 16
        h_ref = torch.randn(T, D, requires_grad=True)
        h_cce = h_ref.detach().clone().requires_grad_(True)
        w = torch.randn(V, D) * 0.05
        with torch.no_grad():
            lp0 = F.log_softmax(F.linear(h_ref + 0.05 * torch.randn_like(h_ref), w), dim=-1)
            ref_lp, ref_idx = torch.topk(lp0, k=K, dim=-1)

        cur_lp = F.log_softmax(F.linear(h_ref, w), dim=-1)
        cur_at_ref = cur_lp.gather(-1, ref_idx)
        rp = torch.exp(ref_lp)
        kl_top = (rp * (ref_lp - cur_at_ref)).sum(dim=-1)
        rr = (1.0 - rp.sum(dim=-1)).clamp(min=1e-12)
        cr = (1.0 - torch.exp(cur_at_ref).sum(dim=-1)).clamp(min=1e-12)
        kl_ref = (kl_top + rr * (torch.log(rr) - torch.log(cr))).mean()
        kl_ref.backward()

        kl_got = cce.cce_sparse_kl_loss(h_cce, w, ref_idx, ref_lp, tile_size=512)
        kl_got.backward()
        self.assertLess(float((kl_got - kl_ref).abs().item()), 1e-5)
        self.assertLess(float((h_cce.grad - h_ref.grad).abs().max().item()), 1e-5)

    def test_gemma3_shape_microbench(self):
        rng = np.random.default_rng(1)
        M, K, N = 32, 1152, 6912
        w_f32 = (rng.standard_normal((N, K)) * 0.05).astype(np.float32)
        enc = core._quantize_blocks(w_f32.reshape(-1, 32), QT.Q4_0).reshape(N, -1)
        x = torch.from_numpy((rng.standard_normal((M, K)) * 0.2).astype(np.float32))
        w_t = torch.from_numpy(w_f32)
        # Warmup
        _ = cpu_ops.linear_fwd_raw(x, enc, "Q4_0", N, K)
        t0 = time.time()
        for _ in range(3):
            _ = cpu_ops.linear_fwd_raw(x, enc, "Q4_0", N, K)
        t_nat = (time.time() - t0) / 3
        t0 = time.time()
        for _ in range(3):
            _ = F.linear(x, w_t)
        t_f32 = (time.time() - t0) / 3
        print(f"  [Gemma3 ffn_down Q4_0 fwd M=32] native={t_nat*1000:.1f}ms vs fp32={t_f32*1000:.1f}ms")
        self.assertLess(t_nat, 0.5)

    def test_zero_copy_rope_activation_unpermutation_parity(self):
        import lora_core as lrc
        torch.manual_seed(5)
        nh, hd, nr = 4, 16, 16
        out_f, in_f = nh * hd, 64
        w = torch.randn(out_f, in_f) * 0.1
        x = torch.randn(2, 3, in_f, requires_grad=True)
        g = torch.randn(2, 3, out_f)

        # Reference: unpermute weight first
        w_unp = lrc.unpermute_gguf_rope(w, nh, hd, nr)
        y_ref = F.linear(x, w_unp)
        dx_ref = torch.matmul(g, w_unp)

        # Zero-copy: run linear on GGML-order weight, unpermute activation output / permute grad_out
        y_got = lrc._unpermute_act_last(F.linear(x, w), (nh, hd, nr), None)
        dx_got = torch.matmul(lrc._permute_act_last(g, (nh, hd, nr), None), w)
        self.assertLess(float((y_got - y_ref).abs().max().item()), 1e-5)
        self.assertLess(float((dx_got - dx_ref).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
