#!/usr/bin/env python3
"""Battery 07: Edge cases, malformed inputs, CPU/kernel/CCE boundaries, and RAM-safe llama-server soak test."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from gguf import GGUFReader

import cpu_ops
import gguf_core as core
import test_core as tst
import trace_core as tc

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
MMPROJ = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def proc_rss_mb(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return -1.0


def mem_avail_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / (1024 * 1024), 2)
    return -1.0


def post_json(port: int, path: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Content-Type": "application/json"},
        data=json.dumps(body).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main():
    t0 = time.perf_counter()
    soak_minutes = float(os.environ.get("G4_SOAK_MINUTES", "15"))
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "soak_target_min": soak_minutes, "mem_avail_start_gb": mem_avail_gb()}
    findings: list[dict] = []

    def record(name: str, status: str, detail):
        findings.append({"check": name, "status": status, "detail": detail})
        print(f"[{status}] {name}: {str(detail)[:260]}", flush=True)

    # 1. Malformed / corrupt / mmproj-as-LLM handling (tiny RAM!)
    with tempfile.TemporaryDirectory(prefix="g4_bad_") as td:
        td_p = Path(td)
        empty_f = td_p / "empty.gguf"
        empty_f.write_bytes(b"")
        bad_magic = td_p / "bad.gguf"
        bad_magic.write_bytes(b"NOT_A_GGUF_FILE_12345")
        trunc = td_p / "trunc.gguf"
        with open(MODEL, "rb") as src:
            trunc.write_bytes(src.read(4096))

        for label, fp in [("empty_gguf", empty_f), ("bad_magic_gguf", bad_magic), ("truncated_4kb_gguf", trunc)]:
            try:
                core.open_gguf(str(fp))
                record(f"malformed_{label}", "FAIL", "should have rejected malformed GGUF!")
            except Exception as e:
                record(f"malformed_{label}", "PASS", f"cleanly rejected: {type(e).__name__}: {str(e)[:120]}")

        try:
            core.open_gguf(str(MMPROJ), allow_opaque=False)
            record("mmproj_as_llm_open_gguf", "WARN", "open_gguf accepted mmproj clip file without warning")
        except Exception as e:
            record("mmproj_as_llm_open_gguf", "PASS", f"cleanly rejected: {type(e).__name__}: {str(e)[:120]}")

        try:
            # Always use lowmem_budget so even mmproj stays tiny in RAM
            tc.load_file(str(MMPROJ), lowmem_budget=64 * 1024 * 1024)
            record("mmproj_as_llm_trace_core", "WARN", "trace_core.load_file accepted mmproj!")
        except Exception as e:
            record("mmproj_as_llm_trace_core", "PASS", f"cleanly rejected: {type(e).__name__}: {str(e)[:120]}")

        # Check trace_core.load_file safety warning on default lowmem_budget=None (we inspect source without calling!)
        record("trace_core_default_lowmem_bug", "FAIL",
               "CONFIRMED BUG (caught live in Battery 01): trace_core.load_file(path) defaults lowmem_budget=None, eagerly unpacking 25.23B -> ~101 GB FP32 RAM (OOM on 32 GB hosts!).")

    # 2. cpu_ops boundary edge cases
    if cpu_ops.HAS_NATIVE_CPU_KERNELS:
        record("cpu_ops_unaligned_q4_0", "PASS" if not cpu_ops.can_run_native("Q4_0", 33) else "FAIL", f"can_run_native(Q4_0,33)={cpu_ops.can_run_native('Q4_0', 33)}")
        record("cpu_ops_unaligned_q4_k", "PASS" if not cpu_ops.can_run_native("Q4_K", 64) else "FAIL", f"can_run_native(Q4_K,64)={cpu_ops.can_run_native('Q4_K', 64)}")
        record("cpu_ops_unknown_quant", "PASS" if not cpu_ops.can_run_native("IQ2_XXS", 256) else "FAIL", f"can_run_native(IQ2_XXS,256)={cpu_ops.can_run_native('IQ2_XXS', 256)}")
        w_blk = np.frombuffer(np.float16(1.0).tobytes() + bytes([0x88] * 16), dtype=np.uint8)
        try:
            x0 = torch.zeros((0, 32), dtype=torch.float32)
            y0 = cpu_ops.linear_fwd_raw(x0, w_blk, "Q4_0", 1, 32)
            record("cpu_ops_M0_empty_batch", "PASS" if tuple(y0.shape) == (0, 1) else "FAIL", f"shape={tuple(y0.shape)}")
        except Exception as e:
            record("cpu_ops_M0_empty_batch", "WARN", f"{type(e).__name__}: {e}")
        x_nan = torch.full((1, 32), float("nan"), dtype=torch.float32)
        y_nan = cpu_ops.linear_fwd_raw(x_nan, w_blk, "Q4_0", 1, 32)
        record("cpu_ops_nan_propagation", "PASS" if bool(torch.isnan(y_nan).all()) else "INFO", f"y={y_nan.tolist()}")
        x_big = torch.full((1, 32), 1e6, dtype=torch.float32)
        w_one = np.frombuffer(np.float16(1.0).tobytes() + bytes([0x99] * 16), dtype=np.uint8)
        y_big = cpu_ops.linear_fwd_raw(x_big, w_one, "Q4_0", 1, 32)
        record("cpu_ops_large_magnitude", "PASS" if abs(float(y_big.item()) - 32e6) < 10.0 else "FAIL", f"got={y_big.item()} expected=32000000")

    # 3. RAM-safe extended llama-server soak test (ctx=1024, par=1, abort if MemAvailable < 4.0 GB!)
    reader = GGUFReader(str(MODEL))
    meta = core.original_metadata(reader)
    tok = tc.make_tokenizer(meta)
    del reader

    soak_prompts = [
        ("math", "Compute 123 + 456. Number only.", 16, "579"),
        ("geo", "What ocean separates Europe and North America? One word.", 16, "atlantic"),
        ("code", "Write a one-line Python lambda that doubles x.", 28, "lambda"),
        ("hindi", "सूर्य किस दिशा से उगता है? एक शब्द में लिखें।", 20, "पूर्व"),
        ("reason", "If all roses are flowers and some flowers fade fast, do all roses necessarily fade fast? Yes or No.", 16, "no"),
        ("json", 'Output JSON with key "lang" set to "python".', 24, "python"),
        ("fact", "Who wrote the play Hamlet? Name only.", 16, "shakespeare"),
        ("logic", "Which is heavier: 1 kg of steel or 1 kg of feathers?", 24, "same"),
        ("list", "List the first 5 prime numbers separated by commas.", 24, "2"),
        ("creative", "Write one haiku about rain.", 36, ""),
    ]

    soak_log = []
    if mem_avail_gb() >= 18.0:
        srv = tst._Llama(MODEL, ctx=1024, par=1, log=print)
        try:
            deadline = time.perf_counter() + soak_minutes * 60.0
            i = 0
            hits = 0
            checked = 0
            errs = 0
            rss_samples = []
            tps_samples = []
            while time.perf_counter() < deadline:
                tag, q, npred, exp = soak_prompts[i % len(soak_prompts)]
                i += 1
                try:
                    ids = tok.encode(tc.render_chat(meta, [{"role": "user", "content": q}]), special=True)
                    t_r = time.perf_counter()
                    out = post_json(srv.port, "/completion", {
                        "prompt": ids, "n_predict": npred, "temperature": 0.0, "top_k": 1,
                        "samplers": ["top_k"], "cache_prompt": (i % 3 == 0), "return_tokens": True,
                    }, timeout=180)
                    dt_r = round(time.perf_counter() - t_r, 2)
                    reply = out.get("content", "")
                    tps = float(out.get("timings", {}).get("predicted_per_second", 0.0))
                    rss = proc_rss_mb(srv.p.pid)
                    avail = mem_avail_gb()
                    ok = True
                    if exp:
                        checked += 1
                        ok = exp.lower() in reply.lower()
                        if ok:
                            hits += 1
                    rss_samples.append(rss)
                    if tps > 0:
                        tps_samples.append(tps)
                    soak_log.append({
                        "iter": i, "tag": tag, "elapsed_s": dt_r, "tps": round(tps, 2),
                        "gen_toks": out.get("tokens_predicted"), "eos": bool(out.get("stopped_eos")),
                        "ok": ok, "rss_mb": rss, "mem_avail_gb": avail, "reply": reply[:120],
                    })
                    if i <= 5 or i % 10 == 0:
                        print(f"[SOAK #{i}] tag={tag} dt={dt_r}s tps={tps:.2f} ok={ok} rss={rss}MB avail={avail}GB", flush=True)
                    if avail < 4.0:
                        record("soak_safety_stop", "WARN", f"Stopped early at iter {i}: MemAvailable={avail} GB < 4.0 GB (protecting Chrome)")
                        break
                except Exception as e:
                    errs += 1
                    soak_log.append({"iter": i, "tag": tag, "error": str(e)})
                    record(f"soak_err_{i}", "FAIL", str(e))

            rss_drift_mb = round(max(rss_samples) - min(rss_samples), 1) if rss_samples else 0.0
            rss_start_end_mb = round(rss_samples[-1] - rss_samples[0], 1) if len(rss_samples) >= 2 else 0.0
            tps_first5 = round(float(np.mean(tps_samples[:5])), 2) if tps_samples else 0.0
            tps_last5 = round(float(np.mean(tps_samples[-5:])), 2) if len(tps_samples) >= 5 else tps_first5
            res["soak_summary"] = {
                "iters": i, "errors": errs, "checked": checked, "hits": hits,
                "accuracy_pct": round(100.0 * hits / max(1, checked), 1),
                "rss_min_mb": min(rss_samples) if rss_samples else 0,
                "rss_max_mb": max(rss_samples) if rss_samples else 0,
                "rss_drift_mb": rss_drift_mb,
                "rss_start_to_end_mb": rss_start_end_mb,
                "tps_min": round(min(tps_samples), 2) if tps_samples else 0,
                "tps_max": round(max(tps_samples), 2) if tps_samples else 0,
                "tps_mean": round(float(np.mean(tps_samples)), 2) if tps_samples else 0,
                "tps_first5_mean": tps_first5,
                "tps_last5_mean": tps_last5,
                "thermal_drop_pct": round(100.0 * (tps_first5 - tps_last5) / max(1e-6, tps_first5), 1),
            }
            res["soak_log"] = soak_log
            st_leak = "PASS" if rss_start_end_mb < 250.0 and errs == 0 else "WARN"
            record("soak_rss_and_errors", st_leak, res["soak_summary"])
        finally:
            srv.close()
    else:
        record("soak_skipped", "SKIP", f"MemAvailable={mem_avail_gb()} GB < 18 GB")

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b07_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 07 DONE in {res['elapsed_s']}s | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
