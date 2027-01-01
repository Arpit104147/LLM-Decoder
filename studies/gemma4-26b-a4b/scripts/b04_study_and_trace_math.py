#!/usr/bin/env python3
"""Battery 04: study_core full pipeline, fix_core target/refusal audit, and trace_core.Gemma4 forward pass + logit parity vs REAL llama-server."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from gguf import GGUFReader

import fix_core as fxc
import gguf_core as core
import study_core as stc
import test_core as tst
import trace_core as tc

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 2)
    return 0.0


def mem_avail_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / (1024 * 1024), 2)
    return -1.0


def main():
    t0 = time.perf_counter()
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "mem_avail_start_gb": mem_avail_gb()}
    findings: list[dict] = []

    def record(name: str, status: str, detail):
        findings.append({"check": name, "status": status, "detail": detail})
        print(f"[{status}] {name}: {str(detail)[:260]}", flush=True)

    # 1. study_core full read-only API audit on Gemma 4 26B A4B
    for fn_name, fn in [
        ("overview", lambda: stc.overview(str(MODEL))),
        ("pipeline", lambda: stc.pipeline(str(MODEL))),
        ("tokenize_hi", lambda: stc.tokenize(str(MODEL), "Hello world! नमस्ते 2+2=4")),
        ("film_input", lambda: stc.film_input(str(MODEL), "The capital of France is")),
    ]:
        try:
            t1 = time.perf_counter()
            out = fn()
            dt = round(time.perf_counter() - t1, 2)
            # Keep compact summary
            if fn_name == "pipeline":
                res[fn_name] = {"elapsed_s": dt, "keys": list(out.keys()) if isinstance(out, dict) else type(out).__name__, "n_steps_or_layers": len(out.get("layers", out.get("stages", []))) if isinstance(out, dict) else None, "sample": str(out)[:800]}
            elif fn_name == "overview":
                res[fn_name] = {"elapsed_s": dt, "keys": list(out.keys()) if isinstance(out, dict) else None, "engine_support": out.get("engine_support") if isinstance(out, dict) else None, "features": out.get("features") if isinstance(out, dict) else None, "dims": out.get("dims") if isinstance(out, dict) else None, "tokenizer": {k: v for k, v in (out.get("tokenizer") or {}).items() if k != "sample"} if isinstance(out, dict) else None}
            else:
                res[fn_name] = {"elapsed_s": dt, "preview": str(out)[:600]}
            record(f"study_core_{fn_name}", "PASS", f"dt={dt}s rss={rss_mb()}MB preview={str(out)[:140]}")
        except Exception as e:
            res[fn_name] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1000:]}
            record(f"study_core_{fn_name}", "FAIL", f"{type(e).__name__}: {e}")

    # 2. study_core.peek on 2D, 1D, and 3D MoE expert tensors
    try:
        m = stc.open_model(str(MODEL))
        res["study_open_model"] = {"arch": m.get("arch"), "n_tensors": len(m.get("tensors", {}))}
        for tname in ("token_embd.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate_inp.scale", "blk.0.ffn_gate_up_exps.weight", "blk.29.layer_output_scale.weight"):
            try:
                pk = stc.peek(str(MODEL), tname, row=0, rows=4, cols=6)
                record(f"study_peek_{tname}", "PASS", f"keys={list(pk.keys()) if isinstance(pk, dict) else type(pk).__name__} shape={pk.get('shape') if isinstance(pk, dict) else '?'}")
            except Exception as e:
                record(f"study_peek_{tname}", "WARN", f"{type(e).__name__}: {e}")
    except Exception as e:
        record("study_open_model", "FAIL", traceback.format_exc())

    # 3. Load trace_core.Gemma4 with lowmem_budget=512MB (CRITICAL: None triggers ~101 GB FP32 OOM!)
    print(f"Loading trace_core.Gemma4 (lowmem=512MB) | rss={rss_mb()}MB avail={mem_avail_gb()}GB", flush=True)
    g_model, g_tok, g_meta = tc.load_file(str(MODEL), lowmem_budget=512 * 1024 * 1024)
    res["trace_rss_mb"] = rss_mb()
    for part in ("mlp", "attn"):
        try:
            el = fxc.editable_layers(g_model, part=part)
            res[f"fix_editable_{part}"] = el
            record(f"fix_core_editable_{part}", "PASS", f"count={len(el)} sample={el[:6]}")
        except Exception as e:
            res[f"fix_editable_{part}"] = f"{type(e).__name__}: {e}"
            record(f"fix_core_editable_{part}", "INFO", f"{type(e).__name__}: {e}")

    for L in (0, 5, 28, 29):
        for part in ("mlp", "attn"):
            try:
                tg = fxc.edit_target(g_model, L, part=part)
                record(f"fix_target_L{L}_{part}", "PASS", f"{tg}")
            except Exception as e:
                record(f"fix_target_L{L}_{part}", "INFO", f"refused: {type(e).__name__}: {e}")

    # 4. Run REAL trace_core.Gemma4 forward pass on short prompt (single token then multi-token!)
    # Guard RAM carefully — trace_core uses lazy dequant, so RSS should stay ~1.5-3 GB
    prompt_text = "The capital of France is"
    p_ids = ([g_tok.bos] if getattr(g_tok, "bos", None) is not None else []) + g_tok.encode(prompt_text, special=False)
    res["parity_prompt"] = {"text": prompt_text, "ids": p_ids, "pieces": [g_tok.piece(i) for i in p_ids]}
    print(f"Running trace_core.Gemma4 forward on {len(p_ids)} tokens: {p_ids}", flush=True)

    tc_logits_by_mode = {}
    for mode_label, cpu_dot in (("fp32_inputs", False), ("q8_cpu_dot", True)):
        try:
            g_model.cpu_dot = cpu_dot
            st = tc.State(g_model.n_layer)
            rec = tc.Recorder()
            t_f = time.perf_counter()
            xf = g_model.forward(p_ids, st, rec)
            logits = g_model.logits(xf[-1:])  # project ONLY last token [1, 262144] to save RAM!
            dt_f = time.perf_counter() - t_f
            logits = np.asarray(logits, dtype=np.float32)
            last = logits[-1] if logits.ndim == 2 else logits
            has_nan = bool(np.isnan(last).any() or np.isinf(last).any())
            top10 = np.argsort(last)[-10:][::-1]
            top_list = [{"id": int(i), "piece": g_tok.piece(int(i)), "logit": round(float(last[i]), 4)} for i in top10]
            tc_logits_by_mode[mode_label] = last
            res[f"trace_fwd_{mode_label}"] = {
                "elapsed_s": round(dt_f, 2), "rss_mb": rss_mb(), "has_nan_inf": has_nan,
                "logit_min": round(float(last.min()), 4), "logit_max": round(float(last.max()), 4),
                "logit_std": round(float(last.std()), 4), "top10": top_list,
                "shared_kv_layers_ran": sum(1 for L in range(g_model.n_layer) if not g_model.has_kv(L)),
                "rec_keys": list(rec.cols.keys()) if hasattr(rec, "cols") else None,
            }
            record(f"trace_fwd_{mode_label}", "FAIL" if has_nan else "PASS",
                   f"dt={dt_f:.1f}s rss={rss_mb()}MB top3={[(x['id'], x['piece'], x['logit']) for x in top_list[:3]]}")
            del rec, st
        except Exception as e:
            res[f"trace_fwd_{mode_label}"] = {"error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-1500:]}
            record(f"trace_fwd_{mode_label}", "FAIL", f"{type(e).__name__}: {e}")

    # Release trace_core model BEFORE starting llama-server (save RAM for Chrome!)
    del g_model
    import gc
    gc.collect()
    res["rss_after_tc_release_mb"] = rss_mb()

    # 5. Compare trace_core logits vs REAL llama-server 2.91.0 top-1 & top-10 probabilities!
    if tc_logits_by_mode and mem_avail_gb() >= 16.0:
        print(f"Starting llama-server for logit parity | avail={mem_avail_gb()}GB", flush=True)
        srv = tst._Llama(MODEL, ctx=512, par=1, log=print)
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.port}/completion",
                headers={"Content-Type": "application/json"},
                data=json.dumps({
                    "prompt": p_ids, "n_predict": 1, "temperature": 0.0, "top_k": 1,
                    "samplers": ["top_k"], "n_probs": 10, "cache_prompt": False, "return_tokens": True,
                }).encode("utf-8"),
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                cpp_out = json.loads(resp.read())
            cpp_tok = (cpp_out.get("tokens") or [None])[0]
            cpp_probs = ((cpp_out.get("completion_probabilities") or [{}])[0].get("top_logprobs") or (cpp_out.get("completion_probabilities") or [{}])[0].get("probs") or [])
            res["llama_cpp_parity_ref"] = {"next_tok": cpp_tok, "next_piece": g_tok.piece(int(cpp_tok)) if cpp_tok is not None else None, "raw_cp": cpp_out.get("completion_probabilities")}
            for mode_label, last in tc_logits_by_mode.items():
                tc_top1 = int(np.argmax(last))
                tc_top5 = [int(i) for i in np.argsort(last)[-5:][::-1]]
                # Compute log-softmax of tc
                lse = float(np.log(np.exp(last - last.max()).sum()) + last.max())
                tc_lp = last - lse
                match_top1 = (tc_top1 == cpp_tok)
                in_top5 = (cpp_tok in tc_top5)
                cpp_lp_at_top1 = None
                prob_diffs = []
                for entry in cpp_probs[:5]:
                    eid = entry.get("id")
                    elp = entry.get("logprob")
                    ep = entry.get("prob")
                    if elp is None and ep is not None:
                        elp = float(np.log(max(1e-12, float(ep))))
                    if eid is not None and elp is not None:
                        diff = abs(float(tc_lp[int(eid)]) - float(elp))
                        prob_diffs.append({"id": int(eid), "piece": g_tok.piece(int(eid)), "tc_lp": round(float(tc_lp[int(eid)]), 4), "cpp_lp": round(float(elp), 4), "abs_diff": round(diff, 4)})
                cmp_res = {"match_top1": match_top1, "cpp_in_tc_top5": in_top5, "tc_top1": tc_top1, "tc_top1_piece": g_tok.piece(tc_top1), "cpp_top1": cpp_tok, "cpp_top1_piece": g_tok.piece(int(cpp_tok)) if cpp_tok is not None else None, "top_logprob_diffs": prob_diffs}
                res[f"parity_vs_llama_cpp_{mode_label}"] = cmp_res
                record(f"parity_vs_llama_cpp_{mode_label}", "PASS" if match_top1 else ("WARN" if in_top5 else "FAIL"), cmp_res)
        finally:
            srv.close()
    else:
        record("parity_vs_llama_cpp", "SKIP", f"avail={mem_avail_gb()}GB or no tc logits")

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b04_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 04 DONE in {res['elapsed_s']}s | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
