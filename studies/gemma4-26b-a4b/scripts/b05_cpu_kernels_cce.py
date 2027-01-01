#!/usr/bin/env python3
"""Battery 05: Native C/AVX-VNNI cpu_ops kernels & Cut Cross-Entropy at REAL Gemma 4 26B A4B shapes/quants/vocab."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader

import cce_loss
import cpu_ops
import gguf_core as core
import trace_core as tc

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 2)
    return 0.0


def main():
    t0 = time.perf_counter()
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cpu_ops_status": cpu_ops.status()}
    findings: list[dict] = []

    def record(name: str, status: str, detail):
        findings.append({"check": name, "status": status, "detail": detail})
        print(f"[{status}] {name}: {str(detail)[:260]}")

    st = cpu_ops.status()
    record("cpu_ops_native_loaded", "PASS" if st.get("has_native_cpu_kernels") else "WARN", st)

    reader = GGUFReader(str(MODEL))
    ot = {t.name: t for t in reader.tensors}

    # Pick representative REAL tensors across ALL supported quant formats present in Gemma 4 26B
    tested_quants = {}
    kernel_rows = []
    rng = np.random.default_rng(123)
    candidates = []
    seen_q_shape = set()
    for t in reader.tensors:
        q = t.tensor_type.name
        dims = list(tc._unpadded(reversed([int(x) for x in t.shape])))
        if len(dims) == 2 and q in ("Q4_0", "Q8_0", "Q4_K", "Q6_K"):
            key = (q, dims[0], dims[1])
            if key not in seen_q_shape and len([c for c in candidates if c[1] == q]) < 3:
                seen_q_shape.add(key)
                candidates.append((t.name, q, dims[0], dims[1]))

    # Also test ONE 3D MoE expert slice (expert 0, middle expert, last expert)
    moe_cands = []
    for t in reader.tensors:
        dims = list(tc._unpadded(reversed([int(x) for x in t.shape])))
        if len(dims) == 3 and t.tensor_type.name in ("Q4_0", "Q8_0", "Q4_K", "Q6_K") and not moe_cands:
            moe_cands.append((t.name, t.tensor_type.name, dims))

    # 1. 2D real tensor parity + timing across M = 1, 3, 7, 16, 32, 64
    for name, q, out_f, in_f in candidates:
        rt = ot[name]
        can = cpu_ops.can_run_native(q, in_f)
        if not can:
            record(f"kernel_{name}", "WARN", f"unsupported alignment/quant: q={q}, in_f={in_f}")
            continue
        w_raw = np.ascontiguousarray(rt.data.view(np.uint8))
        # Dequantize reference
        w_ref = np.array(core.full_tensor(rt), dtype=np.float32, copy=True).reshape(out_f, in_f)
        w_t = torch.from_numpy(w_ref)
        for M in (1, 3, 7, 32, 64):
            x = torch.from_numpy(rng.standard_normal((M, in_f)).astype(np.float32) * 0.2)
            # Warmup
            _ = cpu_ops.linear_fwd_raw(x, w_raw, q, out_f, in_f)
            t1 = time.perf_counter()
            y_nat = cpu_ops.linear_fwd_raw(x, w_raw, q, out_f, in_f)
            ms_nat = (time.perf_counter() - t1) * 1000.0
            t2 = time.perf_counter()
            y_ref = F.linear(x, w_t)
            ms_ref = (time.perf_counter() - t2) * 1000.0

            diff_f = (y_nat - y_ref).abs()
            max_abs = float(diff_f.max())
            rel = float(diff_f.norm() / y_ref.norm().clamp(min=1e-8))
            has_nan = bool(torch.isnan(y_nat).any() or torch.isinf(y_nat).any())

            # bwd_x
            go = torch.from_numpy(rng.standard_normal((M, out_f)).astype(np.float32) * 0.1)
            t3 = time.perf_counter()
            dx_nat = cpu_ops.linear_bwd_x_raw(go, w_raw, q, out_f, in_f)
            ms_bwd_nat = (time.perf_counter() - t3) * 1000.0
            dx_ref = go @ w_t
            dx_rel = float((dx_nat - dx_ref).norm() / dx_ref.norm().clamp(min=1e-8))
            dx_nan = bool(torch.isnan(dx_nat).any() or torch.isinf(dx_nat).any())

            row = {
                "tensor": name, "quant": q, "out_f": out_f, "in_f": in_f, "M": M,
                "fwd_ms_native": round(ms_nat, 3), "fwd_ms_fp32": round(ms_ref, 3),
                "fwd_max_abs": round(max_abs, 6), "fwd_rel_err": round(rel, 6), "fwd_nan": has_nan,
                "bwd_ms_native": round(ms_bwd_nat, 3), "bwd_rel_err": round(dx_rel, 6), "bwd_nan": dx_nan,
            }
            kernel_rows.append(row)
            ok = (not has_nan) and (not dx_nan) and rel < 1e-2 and dx_rel < 1e-2
            if not ok or M in (1, 32):
                record(f"kernel_{q}_{name}_M{M}", "PASS" if ok else "FAIL",
                       f"shape=({out_f},{in_f}) fwd_rel={rel:.2e} bwd_rel={dx_rel:.2e} nat={ms_nat:.2f}ms ref={ms_ref:.2f}ms")
        tested_quants[q] = tested_quants.get(q, 0) + 1
        del w_ref, w_t

    # 2. 3D MoE expert slice raw kernel parity (expert 0, mid, last) — dequantize ONE expert slice at a time to save RAM!
    moe_rows = []
    for name, q, dims in moe_cands:
        n_exp, out_f, in_f = dims
        rt = ot[name]
        raw_all = rt.data.view(np.uint8).reshape(n_exp, -1)
        for ei in (0, n_exp // 2, n_exp - 1):
            w_raw_e = np.ascontiguousarray(raw_all[ei])
            w_ref_e = torch.from_numpy(np.array(core._decode(w_raw_e, rt.tensor_type), dtype=np.float32, copy=True).reshape(out_f, in_f))
            x = torch.from_numpy(rng.standard_normal((16, in_f)).astype(np.float32) * 0.2)
            y_nat = cpu_ops.linear_fwd_raw(x, w_raw_e, q, out_f, in_f)
            y_ref = F.linear(x, w_ref_e)
            rel = float((y_nat - y_ref).norm() / y_ref.norm().clamp(min=1e-8))
            moe_rows.append({"tensor": name, "quant": q, "expert": ei, "shape": [out_f, in_f], "rel_err": round(rel, 6), "nan": bool(torch.isnan(y_nat).any())})
            record(f"moe_slice_{name}_e{ei}", "PASS" if rel < 1e-2 and not torch.isnan(y_nat).any() else "FAIL", f"shape=({out_f},{in_f}) q={q} rel={rel:.2e}")
            del w_ref_e
    res["kernel_2d_rows"] = kernel_rows
    res["kernel_moe_3d_rows"] = moe_rows
    res["tested_quants_2d"] = tested_quants

    # 3. Cut Cross-Entropy + cce_sparse_kl_loss at REAL Gemma 4 vocab size (262,144)!
    emb = ot.get("token_embd.weight")
    if emb is not None:
        v_shape = list(tc._unpadded(reversed([int(x) for x in emb.shape])))
        V, D = v_shape[0], v_shape[1]
        res["real_vocab_shape"] = [V, D]
        res["real_emb_quant"] = emb.tensor_type.name
        # Test exact numerical parity on a synthetic 262k matrix (faster than full Q4_0 decode? actually full decode is fine ~262k*2816*4B=2.95GB - let's use real Q4_0 rows or BF16!)
        # Actually use REAL token_embd.weight converted to bf16 to measure exact host RSS!
        t_cce = time.perf_counter()
        rss0 = rss_mb()
        w_bf16 = torch.randn((V, D), dtype=torch.bfloat16) * 0.02
        rss1 = rss_mb()
        T_seq = 16
        h = torch.randn((T_seq, D), dtype=torch.float32, requires_grad=True)
        targets = torch.randint(0, V, (T_seq,), dtype=torch.long)
        targets[:4] = -100  # test masked prompt positions

        # Test A: standard PyTorch ignore_index=-100 passed directly (expect failure -> real API contract bug!)
        try:
            h.grad = None
            _ = cce_loss.cut_cross_entropy(h, w_bf16, targets, z_loss_weight=1e-4, tile_size=4096)
            record("cce_ignore_index_minus100_direct", "PASS", "handled -100 directly")
        except Exception as e:
            record("cce_ignore_index_minus100_direct", "FAIL", f"CRASH on standard ignore_index=-100: {type(e).__name__}: {e} (cce_loss.py:48 w.index_select(0, targets))")

        # Test B: pre-filtered valid targets (how lora_core calls it)
        valid = targets != -100
        h_v = h[valid].detach().clone().requires_grad_(True)
        t_v = targets[valid]
        t1 = time.perf_counter()
        loss_cce = cce_loss.cut_cross_entropy(h_v, w_bf16, t_v, z_loss_weight=1e-4, tile_size=4096)
        loss_cce.backward()
        dt_cce = time.perf_counter() - t1
        rss_cce = rss_mb()
        grad_h_cce = h_v.grad.detach().clone()

        h_ref = h_v.detach().clone().requires_grad_(True)
        logits_ref = F.linear(h_ref, w_bf16.float())
        loss_ce = F.cross_entropy(logits_ref, t_v)
        lse = torch.logsumexp(logits_ref, dim=-1)
        loss_ref = loss_ce + 1e-4 * (lse ** 2).mean()
        loss_ref.backward()
        diff_loss = abs(float(loss_cce.item()) - float(loss_ref.item()))
        diff_grad = float((grad_h_cce - h_ref.grad).abs().max())
        record("cce_262k_parity", "PASS" if diff_loss < 1e-3 and diff_grad < 1e-3 else "FAIL",
               f"V={V} D={D} loss_diff={diff_loss:.2e} grad_max_diff={diff_grad:.2e} dt={dt_cce:.2f}s rss_base={rss1}MB rss_after={rss_cce}MB")

        # Edge cases: empty valid slice (0 tokens), single valid token at V-1 + softcap=30.0
        try:
            h_empty = h[:0].detach().clone().requires_grad_(True)
            t_empty = targets[:0]
            lm = cce_loss.cut_cross_entropy(h_empty, w_bf16, t_empty, tile_size=4096)
            record("cce_empty_targets_edge", "PASS" if not torch.isnan(lm).any() else "FAIL", f"loss={lm.item()}")
        except Exception as e:
            record("cce_empty_targets_edge", "FAIL", f"{type(e).__name__}: {e}")

        # Softcap=30 + single valid token at V-1 boundary
        t_one = torch.tensor([V - 1], dtype=torch.long)
        h_one = h[-1:].detach().clone().requires_grad_(True)
        ls = cce_loss.cut_cross_entropy(h_one, w_bf16, t_one, softcap=30.0, z_loss_weight=1e-4, tile_size=4096)
        ls.backward()
        h_s = h_one.detach().clone().requires_grad_(True)
        lg_s = torch.tanh(F.linear(h_s, w_bf16.float()) / 30.0) * 30.0
        lr_s = F.cross_entropy(lg_s, t_one) + 1e-4 * (torch.logsumexp(lg_s, dim=-1) ** 2).mean()
        lr_s.backward()
        s_ldiff = abs(float(ls.item()) - float(lr_s.item()))
        s_gdiff = float((h_one.grad - h_s.grad).abs().max())
        record("cce_softcap_max_vocab_edge", "PASS" if s_ldiff < 1e-3 and s_gdiff < 1e-3 else "FAIL", f"loss_diff={s_ldiff:.2e} grad_diff={s_gdiff:.2e}")

        # Sparse KL loss RSS spike test at real 262K vocab!
        ref_idx = torch.randint(0, V, (T_seq, 32), dtype=torch.long)
        ref_lp = F.log_softmax(torch.randn(T_seq, 32), dim=-1)
        h_kl = h.detach().clone().requires_grad_(True)
        rss_pre_kl = rss_mb()
        t_kl = time.perf_counter()
        kl = cce_loss.cce_sparse_kl_loss(h_kl, w_bf16, ref_idx, ref_lp, tile_size=4096)
        kl.backward()
        dt_kl = time.perf_counter() - t_kl
        rss_post_kl = rss_mb()
        record("cce_sparse_kl_262k", "PASS" if not torch.isnan(kl).any() else "FAIL",
               f"kl={kl.item():.4f} dt={dt_kl:.2f}s rss_pre={rss_pre_kl}MB rss_post={rss_post_kl}MB delta={rss_post_kl - rss_pre_kl:.1f}MB")

        res["cce_262k"] = {
            "V": V, "D": D, "T": T_seq, "loss_diff": diff_loss, "grad_diff": diff_grad,
            "dt_cce_s": round(dt_cce, 3), "dt_kl_s": round(dt_kl, 3),
            "rss_before_w_mb": rss0, "rss_after_w_mb": rss1, "rss_after_cce_mb": rss_cce,
            "rss_pre_kl_mb": rss_pre_kl, "rss_post_kl_mb": rss_post_kl,
            "kl_rss_delta_mb": round(rss_post_kl - rss_pre_kl, 1),
        }
        del w_bf16, logits_ref

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b05_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 05 DONE in {res['elapsed_s']}s | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
