#!/usr/bin/env python3
"""Battery 06 (deep): Diagnose Gemma 4 llama-server LoRA + Basis-LoZO _server_seq_nll + 3D MoE LoRA + AlphaEdit + merge_core + shard_core + research_core."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from gguf import GGUFReader, GGUFWriter

import alpha_edit as ae
import gguf_core as core
import merge_core as mc
import research_core as rc
import shard_core as shc
import test_core as tst
import trace_core as tc
import universal_arch as ua
import zo_core as zc

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mem_avail_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / (1024 * 1024), 2)
    return -1.0


def complete_probs(port: int, ids: list[int], n_pred: int = 1, n_probs: int = 8, echo: bool = False) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "prompt": ids, "n_predict": n_pred, "temperature": 0.0, "top_k": 1,
            "samplers": ["top_k"], "n_probs": n_probs, "echo": echo,
            "cache_prompt": False, "return_tokens": True,
        }).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def write_lora(path: Path, arch: str, items: list[tuple[str, np.ndarray, np.ndarray]], alpha: float) -> None:
    w = GGUFWriter(str(path), arch)
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(alpha))
    for gn, a, b in items:
        w.add_tensor(gn + ".lora_a", np.ascontiguousarray(a, np.float32).astype(np.float16))
        w.add_tensor(gn + ".lora_b", np.ascontiguousarray(b, np.float32).astype(np.float16))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def main():
    t0 = time.perf_counter()
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mem_avail_start_gb": mem_avail_gb()}
    findings: list[dict] = []

    def record(name: str, status: str, detail):
        findings.append({"check": name, "status": status, "detail": detail})
        print(f"[{status}] {name}: {str(detail)[:280]}", flush=True)

    reader = GGUFReader(str(MODEL))
    meta = core.original_metadata(reader)
    arch = str(meta["general.architecture"])
    tok = tc.make_tokenizer(meta)
    ot = {t.name: t for t in reader.tensors}
    t_names = ua.discover_trainable_2d_tensors(ot)
    D = int(meta.get("gemma4.embedding_length", 2816))
    rng = np.random.default_rng(7)

    # 1. Deep LoRA diagnostic on llama-server 2.91.0 (alpha=0.0 vs alpha=1.0, scale=0/2/20, exact logprob delta!)
    with tempfile.TemporaryDirectory(prefix="g4_lora_") as td:
        td_p = Path(td)
        last_l = [n for n in t_names if n.startswith("blk.29.")][:4]
        items_a0 = []
        for gn in last_l:
            out_f, in_f = tc._unpadded(reversed([int(v) for v in ot[gn].shape]))
            a1 = (rng.standard_normal((1, int(in_f))) / np.sqrt(float(in_f))).astype(np.float32)
            b1 = (rng.standard_normal((int(out_f), 1)) * 0.1).astype(np.float32)
            items_a0.append((gn, a1, b1))

        p_a0 = td_p / "g4_alpha0.lora.gguf"
        p_a1 = td_p / "g4_alpha1.lora.gguf"
        write_lora(p_a0, arch, items_a0, alpha=0.0)
        write_lora(p_a1, arch, items_a0, alpha=1.0)
        record("write_rank1_lora_gguf", "PASS", f"tensors={last_l}, size_kb={round(p_a0.stat().st_size/1024,1)}")

        if mem_avail_gb() >= 18.0:
            srv = tst._Llama(MODEL, ctx=512, par=1, log=print, extra=["--lora", str(p_a0), "--lora", str(p_a1), "--lora-init-without-apply"])
            try:
                # Grab lora-related log lines!
                srv.logf.seek(0)
                srv_log = srv.logf.read().decode(errors="replace")
                lora_lines = [ln for ln in srv_log.splitlines() if any(k in ln.lower() for k in ("lora", "adapter", "warn", "error", "fail", "skip"))]
                res["llama_server_lora_log"] = lora_lines[-30:]
                print("SERVER LORA LOG:", lora_lines[-12:], flush=True)

                p_ids = tok.encode(tc.render_chat(meta, [{"role": "user", "content": "The capital of France is"}]), special=True)
                qa_ids = p_ids + tok.encode("Paris", special=False)

                probes = {}
                for lbl, scales in [
                    ("base_0_0", [0.0, 0.0]),
                    ("alpha0_s2", [2.0, 0.0]),
                    ("alpha0_s20", [20.0, 0.0]),
                    ("alpha1_s2", [0.0, 2.0]),
                    ("alpha1_s20", [0.0, 20.0]),
                    ("restore_0_0", [0.0, 0.0]),
                ]:
                    srv.set_adapters(scales)
                    o = complete_probs(srv.port, p_ids, n_pred=4, n_probs=5, echo=False)
                    cp0 = (o.get("completion_probabilities") or [{}])[0]
                    top_p = (cp0.get("top_logprobs") or cp0.get("probs") or [])[:3]
                    probes[lbl] = {"toks": o.get("tokens"), "text": o.get("content"), "top_probs": top_p}
                res["lora_scale_probes"] = probes

                base_tp = json.dumps(probes["base_0_0"]["top_probs"], sort_keys=True)
                a0_changed = (json.dumps(probes["alpha0_s2"]["top_probs"], sort_keys=True) != base_tp) or (json.dumps(probes["alpha0_s20"]["top_probs"], sort_keys=True) != base_tp)
                a1_changed = (json.dumps(probes["alpha1_s2"]["top_probs"], sort_keys=True) != base_tp) or (json.dumps(probes["alpha1_s20"]["top_probs"], sort_keys=True) != base_tp)
                restored = (json.dumps(probes["restore_0_0"]["top_probs"], sort_keys=True) == base_tp)
                record("llama_lora_alpha0_effect", "PASS" if a0_changed else "FAIL", f"alpha=0.0 changed={a0_changed} s2={probes['alpha0_s2']['top_probs'][:1]} s20={probes['alpha0_s20']['top_probs'][:1]} base={probes['base_0_0']['top_probs'][:1]}")
                record("llama_lora_alpha1_effect", "PASS" if a1_changed else "FAIL", f"alpha=1.0 changed={a1_changed} s2={probes['alpha1_s2']['top_probs'][:1]} s20={probes['alpha1_s20']['top_probs'][:1]}")
                record("llama_lora_clean_restore", "PASS" if restored else "FAIL", f"restored={restored}")

                # Check zo_core._server_seq_nll echo behavior directly!
                srv.set_adapters([0.0, 0.0])
                echo_raw = complete_probs(srv.port, qa_ids, n_pred=0, n_probs=3, echo=True)
                res["echo_n_predict_0_cp_len"] = len(echo_raw.get("completion_probabilities") or [])
                nll_0 = zc._server_seq_nll(srv, qa_ids, len(p_ids))
                srv.set_adapters([0.0, 20.0])
                nll_1 = zc._server_seq_nll(srv, qa_ids, len(p_ids))
                res["zo_server_seq_nll_diag"] = {"echo_cp_len": res["echo_n_predict_0_cp_len"], "nll_base": nll_0, "nll_a1_s20": nll_1, "diff": abs(nll_1 - nll_0)}
                record("zo_core_server_seq_nll_bug", "PASS" if (res["echo_n_predict_0_cp_len"] > 1 and abs(nll_1 - nll_0) > 1e-6) else "FAIL", res["zo_server_seq_nll_diag"])

                # Exact workaround test: teacher-forced n_predict=1 at prompt_len gives REAL next-token logprob!
                srv.set_adapters([0.0, 0.0])
                tf0 = complete_probs(srv.port, qa_ids[:len(p_ids)], n_pred=1, n_probs=10, echo=False)
                srv.set_adapters([0.0, 20.0])
                tf1 = complete_probs(srv.port, qa_ids[:len(p_ids)], n_pred=1, n_probs=10, echo=False)
                res["workaround_n_predict_1_diff"] = {
                    "base_top": ((tf0.get("completion_probabilities") or [{}])[0].get("top_logprobs") or [])[:2],
                    "s20_top": ((tf1.get("completion_probabilities") or [{}])[0].get("top_logprobs") or [])[:2],
                }
            finally:
                srv.close()

        # 2. Check 3D MoE expert tensor LoRA in llama-server!
        moe_t = [t.name for t in reader.tensors if "ffn_gate_exps.weight" in t.name]
        if moe_t and mem_avail_gb() >= 18.0:
            gn3 = moe_t[-1]
            shape3 = list(tc._unpadded(reversed([int(v) for v in ot[gn3].shape])))
            mp = td_p / "g4_moe_test.lora.gguf"
            try:
                n_e, out_f, in_f = shape3
                write_lora(mp, arch, [(gn3, (rng.standard_normal((n_e, 1, in_f)) * 0.01).astype(np.float32), (rng.standard_normal((n_e, out_f, 1)) * 0.01).astype(np.float32))], alpha=1.0)
                msrv = tst._Llama(MODEL, ctx=256, par=1, log=print, extra=["--lora", str(mp), "--lora-init-without-apply"])
                msrv.logf.seek(0)
                mlog = [ln for ln in msrv.logf.read().decode(errors="replace").splitlines() if "lora" in ln.lower() or "error" in ln.lower() or "warn" in ln.lower()]
                msrv.set_adapters([1.0])
                msrv.close()
                res["moe_3d_lora_log"] = mlog[-15:]
                record("llama_gemma4_3d_moe_lora", "PASS", f"loaded 3D MoE LoRA on {gn3} {shape3}; log={mlog[-3:]}")
            except Exception as e:
                res["moe_3d_lora_error"] = str(e)[:400]
                record("llama_gemma4_3d_moe_lora", "WARN", f"3D MoE LoRA rejected: {str(e)[:220]}")

    # 3. AlphaEdit Thin-SVD Frequent-Directions & Woodbury solve at REAL Gemma 4 hidden dim (D=2816)!
    t_ae = time.perf_counter()
    K0 = rng.standard_normal((256, D)).astype(np.float32)
    U, S = ae.fit_thin_basis(K0, max_rank=128, energy_thresh=1e-4)
    U2, S2 = ae.frequent_directions_update(U, S, rng.standard_normal((64, D)).astype(np.float32), max_rank=128)
    M = rng.standard_normal((16, D)).astype(np.float32)
    M_proj = ae.proj_null_np(M, U2)
    leak = float(np.linalg.norm(M_proj @ U2) / max(1e-8, np.linalg.norm(M_proj)))
    try:
        # Check alpha_edit_solve signature cleanly
        import inspect
        res["alpha_edit_solve_sig"] = str(inspect.signature(ae.alpha_edit_solve))
        K1 = rng.standard_normal((D, 4)).astype(np.float64)
        R = rng.standard_normal((64, 4)).astype(np.float64)
        Δ = ae.alpha_edit_solve(K1, R, U2, lam=1e-2)
        ae_ok = leak < 1e-4 and Δ.shape == (64, D)
    except Exception as e:
        Δ = None
        ae_ok = False
        res["alpha_edit_solve_err"] = f"{type(e).__name__}: {e}"
    res["alpha_edit_2816"] = {"D": D, "U_shape": list(U.shape), "U2_shape": list(U2.shape), "null_leak": leak, "delta_shape": list(Δ.shape) if Δ is not None else None, "elapsed_s": round(time.perf_counter() - t_ae, 3)}
    record("alpha_edit_real_dim_2816", "PASS" if ae_ok else "WARN", res["alpha_edit_2816"])

    # 4. merge_core DARE + TIES + Fisher at REAL Gemma 4 dim (512, 2816)
    t_mc = time.perf_counter()
    d1 = rng.standard_normal((512, D)).astype(np.float32) * 0.01
    d2 = rng.standard_normal((512, D)).astype(np.float32) * 0.01
    for mname in ("linear", "ties", "dare_ties", "fisher"):
        kw = {"method": mname, "weights": [0.6, 0.4]}
        if mname == "fisher":
            kw["fishers"] = [np.abs(d1) + 1e-3, np.abs(d2) + 1e-3]
        out_m = mc.merge_deltas([d1, d2], **kw)
        assert out_m.shape == d1.shape and not np.isnan(out_m).any()
    record("merge_core_4methods_g4_dim", "PASS", f"ok at (512,{D}) in {time.perf_counter() - t_mc:.2f}s")

    # 5. shard_core dedup + DSIR + zero-leak packing with REAL Gemma4Tokenizer (262K vocab!)
    t_sh = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="g4_shard_") as td:
        td_p = Path(td)
        raw = td_p / "raw.jsonl"
        lines = [json.dumps({"text": (f"Doc {i}: Gemma 4 MoE routing test number {i} Hindi नमस्ते." if i % 2 == 0 else f"Spam promo coupon {i} discount buy!")}) for i in range(500)]
        lines.append(lines[0])
        raw.write_text("\n".join(lines), encoding="utf-8")

        dedup = shc.StreamingDedupIndex()
        kept = 0
        for row in shc.iter_raw_stream(str(raw)):
            txt = row if isinstance(row, str) else row.get("text", "")
            if dedup.add_if_new(txt) if hasattr(dedup, "add_if_new") else (not dedup.check_and_add(txt)):
                kept += 1
        sdir = td_p / "packed"
        pw = shc.PackedShardWriter(sdir, seq_len=128, pad_id=0, vocab_size=262144)
        for i in range(40):
            ids = tok.encode(f"Sample sequence {i}: Capital of France is Paris.", special=False)
            pw.add_document(ids, prompt_len=min(4, len(ids) - 1)) if hasattr(pw, "add_document") else pw.add(ids, min(4, len(ids) - 1))
        pw.close() if hasattr(pw, "close") else pw.finish()
        ds = shc.PackedShardDataset(sdir)
        sample = ds[0]
        res["shard_gemma4"] = {
            "raw_docs": len(lines), "kept_after_dedup": kept, "packed_seqs": len(ds),
            "sample_keys": list(sample.keys()), "elapsed_s": round(time.perf_counter() - t_sh, 2),
        }
        record("shard_core_gemma4_tok", "PASS" if kept < len(lines) and len(ds) > 0 else "FAIL", res["shard_gemma4"])

    # 6. research_core primitives
    sv = np.array([10.0, 8.0, 6.0, 4.0, 2.0, 1.0, 0.5, 0.1], dtype=np.float32)
    er = rc.effective_rank(sv)
    gcm = rc.gradient_conflict_matrix({"history": rng.standard_normal(200), "math": rng.standard_normal(200), "code": rng.standard_normal(200)})
    record("research_core_primitives", "PASS", f"eff_rank={er:.3f}, gcm_keys={list(gcm.keys())}")

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b06_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 06 DONE in {res['elapsed_s']}s | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
