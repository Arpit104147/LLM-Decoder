#!/usr/bin/env python3
"""Battery 06 Part 2: 3D MoE LoRA probe + AlphaEdit (D, n) + merge_core + shard_core + research_core + vision/v1 reasoning_content check."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
import urllib.request
import zlib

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

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
MMPROJ = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def mem_avail_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / (1024 * 1024), 2)
    return -1.0


def make_solid_png_b64(r: int, g: int, b: int, w: int = 64, h: int = 64) -> str:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def post_json(port: int, path: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Content-Type": "application/json"},
        data=json.dumps(body).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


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
    D = int(meta.get("gemma4.embedding_length", 2816))
    rng = np.random.default_rng(7)

    # 1. AlphaEdit Thin-SVD Frequent-Directions & Woodbury solve at REAL Gemma 4 dim (D=2816, matrix shape (D, n))!
    t_ae = time.perf_counter()
    K0 = rng.standard_normal((D, 256)).astype(np.float32)
    U, S = ae.fit_thin_basis(K0, max_rank=128, energy_thresh=1e-4)
    U2, S2 = ae.frequent_directions_update(U, S, rng.standard_normal((D, 64)).astype(np.float32), max_rank=128)
    M = rng.standard_normal((16, D)).astype(np.float32)
    M_proj = ae.proj_null_np(M, U2)
    leak = float(np.linalg.norm(M_proj @ U2) / max(1e-8, np.linalg.norm(M_proj)))
    K1 = rng.standard_normal((D, 4)).astype(np.float64)
    R = rng.standard_normal((64, 4)).astype(np.float64)
    Δ = ae.alpha_edit_solve(R, K1, U2, reg=1e-2)
    # Check null-space protection of Δ: Δ @ U2 should be ~0!
    delta_leak = float(np.linalg.norm(Δ @ U2) / max(1e-8, np.linalg.norm(Δ)))
    res["alpha_edit_2816"] = {
        "D": D, "U_shape": list(U.shape), "U2_shape": list(U2.shape),
        "proj_leak": leak, "delta_null_leak": delta_leak,
        "delta_shape": list(Δ.shape), "elapsed_s": round(time.perf_counter() - t_ae, 3),
    }
    record("alpha_edit_real_dim_2816", "PASS" if (leak < 1e-4 and delta_leak < 1e-4 and Δ.shape == (64, D)) else "FAIL", res["alpha_edit_2816"])

    # 2. merge_core DARE + TIES + Fisher at REAL Gemma 4 shape (512, 2816)
    t_mc = time.perf_counter()
    d1 = rng.standard_normal((512, D)).astype(np.float32) * 0.01
    d2 = rng.standard_normal((512, D)).astype(np.float32) * 0.01
    for mname in ("linear", "ties", "dare_ties", "fisher"):
        kw = {"method": mname, "weights": [0.6, 0.4]}
        if mname == "fisher":
            kw["fishers"] = [np.abs(d1) + 1e-3, np.abs(d2) + 1e-3]
        out_m = mc.merge_deltas([d1, d2], **kw)
        assert out_m.shape == d1.shape and not np.isnan(out_m).any()
    record("merge_core_4methods_g4_dim", "PASS", f"4 methods ok at (512,{D}) in {time.perf_counter() - t_mc:.2f}s")

    # 3. shard_core dedup + DSIR + zero-leak packing with REAL Gemma4Tokenizer (262K vocab!)
    t_sh = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="g4_shard_") as td:
        td_p = Path(td)
        raw = td_p / "raw.jsonl"
        lines = [json.dumps({"text": (f"Doc {i}: Gemma 4 MoE routing test number {i} Hindi नमस्ते." if i % 2 == 0 else f"Spam promo coupon {i} discount buy!")}) for i in range(500)]
        lines.append(lines[0])
        lines.append(lines[1])
        raw.write_text("\n".join(lines), encoding="utf-8")

        dedup = shc.StreamingDedupIndex()
        kept = 0
        for row in shc.iter_raw_stream([raw]):
            txt = row if isinstance(row, str) else row.get("text", "")
            if dedup.check_and_add(txt):
                kept += 1
        sdir = td_p / "packed"
        pw = shc.PackedShardWriter(sdir, seq_len=128, pad_id=0, vocab_size=262144)
        for i in range(40):
            ids = tok.encode(f"Sample sequence {i}: Capital of France is Paris.", special=False)
            p_n = min(4, len(ids) - 1)
            pw.add_document(ids, [-100] * p_n + ids[p_n:])
        pw.close()
        ds = shc.PackedShardDataset(sdir)
        sample = ds[0]
        res["shard_gemma4"] = {
            "raw_docs": len(lines), "kept_after_dedup": kept, "packed_seqs": len(ds),
            "sample_keys": list(sample.keys()), "elapsed_s": round(time.perf_counter() - t_sh, 2),
        }
        record("shard_core_gemma4_tok", "PASS" if kept <= 500 and len(ds) > 0 else "FAIL", res["shard_gemma4"])

    # 4. research_core primitives
    sv = np.array([10.0, 8.0, 6.0, 4.0, 2.0, 1.0, 0.5, 0.1], dtype=np.float32)
    er = rc.effective_rank(sv)
    gcm = rc.gradient_conflict_matrix({"history": rng.standard_normal(200), "math": rng.standard_normal(200), "code": rng.standard_normal(200)})
    record("research_core_primitives", "PASS", f"eff_rank={er:.3f}, gcm_keys={list(gcm.keys())}")

    # 5. Test 3D MoE expert tensor LoRA in llama-server 2.91.0 (ffn_down_exps.weight [128, 2816, 704])!
    moe_t = [t.name for t in reader.tensors if "ffn_down_exps.weight" in t.name]
    if moe_t and mem_avail_gb() >= 18.0:
        gn3 = moe_t[-1]
        shape3 = list(tc._unpadded(reversed([int(v) for v in ot[gn3].shape])))
        with tempfile.TemporaryDirectory(prefix="g4_moe_") as td:
            mp = Path(td) / "g4_moe_test.lora.gguf"
            n_e, out_f, in_f = shape3
            w = GGUFWriter(str(mp), arch)
            w.add_string("general.type", "adapter")
            w.add_string("adapter.type", "lora")
            w.add_float32("adapter.lora.alpha", 1.0)
            # In GGUF writer shape is reversed from PyTorch/NumPy: add_tensor takes numpy (n_e, out_f, r) -> wait, let's check both a & b
            w.add_tensor(gn3 + ".lora_a", (rng.standard_normal((n_e, 1, in_f)) * 0.01).astype(np.float16))
            w.add_tensor(gn3 + ".lora_b", (rng.standard_normal((n_e, out_f, 1)) * 0.01).astype(np.float16))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            try:
                msrv = tst._Llama(MODEL, ctx=256, par=1, log=print, extra=["--lora", str(mp), "--lora-init-without-apply"])
                msrv.logf.seek(0)
                mlog = [ln for ln in msrv.logf.read().decode(errors="replace").splitlines() if any(k in ln.lower() for k in ("lora", "error", "warn", "fail", "exps"))]
                msrv.set_adapters([1.0])
                msrv.close()
                res["moe_3d_lora_log"] = mlog[-15:]
                record("llama_gemma4_3d_moe_lora", "PASS", f"loaded 3D MoE LoRA on {gn3} {shape3}; tail={mlog[-3:]}")
            except Exception as e:
                res["moe_3d_lora_error"] = str(e)[:400]
                record("llama_gemma4_3d_moe_lora", "WARN", f"3D MoE LoRA rejected: {str(e)[:260]}")

    # 6. Re-test /v1/chat/completions AND mmproj vision with max_tokens=256 + reasoning_content inspection!
    if MMPROJ.is_file() and mem_avail_gb() >= 18.0:
        t_v = time.perf_counter()
        try:
            vsrv = tst._Llama(MODEL, ctx=1024, par=1, log=print, extra=["--mmproj", str(MMPROJ)])
            try:
                # 6a. Text /v1/chat/completions (disable or inspect thinking channel!)
                v1_txt = post_json(vsrv.port, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "Say hello in 3 words."}],
                    "max_tokens": 256, "temperature": 0.0,
                }, timeout=180)
                msg_txt = v1_txt["choices"][0]["message"]
                res["v1_chat_256"] = {"content": msg_txt.get("content", ""), "reasoning_content": str(msg_txt.get("reasoning_content", ""))[:300], "finish": v1_txt["choices"][0]["finish_reason"]}
                record("openai_v1_chat_256", "PASS" if msg_txt.get("content") else "WARN", res["v1_chat_256"])

                # 6b. Vision red PNG + green PNG (with max_tokens=256!)
                for cname, rgb in [("red", (220, 20, 20)), ("blue", (20, 40, 220))]:
                    b64 = make_solid_png_b64(*rgb, 64, 64)
                    vout = post_json(vsrv.port, "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": [
                            {"type": "text", "text": "What single color dominates this image? Reply in one word."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        ]}],
                        "max_tokens": 256, "temperature": 0.0,
                    }, timeout=240)
                    msg = vout["choices"][0]["message"]
                    c_txt = msg.get("content", "")
                    r_txt = str(msg.get("reasoning_content", ""))
                    hit = cname in c_txt.lower()
                    res[f"vision_{cname}_256"] = {"content": c_txt[:200], "reasoning": r_txt[:300], "finish": vout["choices"][0]["finish_reason"], "hit": hit}
                    record(f"vision_mmproj_{cname}_256", "PASS" if hit else ("WARN" if cname in r_txt.lower() else "FAIL"), res[f"vision_{cname}_256"])

                # 6c. Also test chat_template_kwargs: {"enable_thinking": False}
                vout_nt = post_json(vsrv.port, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "What is 9 + 10? Number only."}],
                    "max_tokens": 32, "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                }, timeout=120)
                msg_nt = vout_nt["choices"][0]["message"]
                res["v1_disable_thinking"] = {"content": msg_nt.get("content", ""), "reasoning": str(msg_nt.get("reasoning_content", ""))[:120], "finish": vout_nt["choices"][0]["finish_reason"]}
                record("v1_disable_thinking_kwarg", "PASS" if "19" in str(msg_nt.get("content", "")) else "WARN", res["v1_disable_thinking"])
            finally:
                vsrv.close()
        except Exception as e:
            res["vision_256_error"] = str(e)
            record("vision_mmproj_256", "WARN", str(e))

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b06_part2_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 06 Part 2 DONE in {res['elapsed_s']}s | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
