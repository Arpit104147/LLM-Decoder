#!/usr/bin/env python3
"""Battery 08: Quick chat-template parity re-check (fixes render_chat arg in b02) + Flask app API audit on Gemma 4 26B A4B (read-only study routes + temp workspace)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import urllib.parse

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from gguf import GGUFReader

import app as flask_app
import gguf_core as core
import scale_core as sc
import trace_core as tc
import universal_arch as ua

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.perf_counter()
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    findings: list[dict] = []

    def record(name: str, status: str, detail):
        findings.append({"check": name, "status": status, "detail": detail})
        print(f"[{status}] {name}: {str(detail)[:260]}", flush=True)

    # 1. Re-verify tc.render_chat(meta, msgs) (fixed signature) offline
    reader = GGUFReader(str(MODEL))
    meta = core.original_metadata(reader)
    tok = tc.make_tokenizer(meta)
    del reader
    chat_cases = [
        ("simple_user", [{"role": "user", "content": "Hello!"}]),
        ("with_system", [{"role": "system", "content": "You are concise."}, {"role": "user", "content": "What is 2+2?"}]),
        ("multi_turn", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Bye"}]),
        ("empty_user", [{"role": "user", "content": ""}]),
        ("trailing_assistant", [{"role": "user", "content": "Count:"}, {"role": "assistant", "content": "1, 2,"}]),
        ("unknown_role", [{"role": "developer", "content": "Be safe."}]),
    ]
    chat_out = {}
    for cname, msgs in chat_cases:
        try:
            rendered = tc.render_chat(meta, msgs)
            rendered_th = tc.render_chat(meta, msgs, thinking=True) if cname == "simple_user" else None
            ids_py = tok.encode(rendered, special=True)
            chat_out[cname] = {"ok": True, "len_chars": len(rendered), "n_toks": len(ids_py), "repr": repr(rendered[:220]), "thinking_differs": (rendered_th != rendered) if rendered_th is not None else None}
            record(f"render_chat_{cname}", "PASS", f"n_toks={len(ids_py)} repr={rendered[:100]!r}")
        except Exception as e:
            chat_out[cname] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            record(f"render_chat_{cname}", "WARN", f"{type(e).__name__}: {e}")
    res["chat_template_cases"] = chat_out

    # 2. Flask test client hitting REAL Study API routes against Gemma 4 26B A4B (read-only, zero RAM bloat!)
    client = flask_app.app.test_client()
    endpoints = [
        ("GET", "/", None, False),
        ("GET", "/api/workspaces", None, False),
        ("GET", "/api/study/models", None, False),
        ("POST", "/api/study/open", {"path": str(MODEL)}, False),
        ("POST", "/api/study/tokenize", {"path": str(MODEL), "text": "Hello नमस्ते 🚀"}, False),
        ("POST", "/api/study/film/input", {"path": str(MODEL), "text": "Capital of France is"}, False),
        ("POST", "/api/study/tensor", {"path": str(MODEL), "name": "blk.0.attn_q.weight", "row": 0, "rows": 4, "cols": 4}, False),
        ("POST", "/api/study/tensor", {"path": str(MODEL), "name": "blk.0.ffn_gate_exps.weight", "row": 0, "rows": 4, "cols": 4}, False),
        ("POST", "/api/study/tensor", {"path": str(MODEL), "name": "blk.29.layer_output_scale.weight", "row": 0, "rows": 1, "cols": 1}, False),
        ("POST", "/api/study/tensor", {"path": str(MODEL), "name": "DOES_NOT_EXIST", "row": 0, "rows": 4, "cols": 4}, True),
        ("POST", "/api/study/open", {"path": "/nonexistent/model.gguf"}, True),
        ("POST", "/api/study/code", {"path": str(MODEL), "mode": "pytorch"}, False),
        ("POST", "/api/study/code", {"path": str(MODEL), "mode": "numpy"}, False),
        ("POST", "/api/study/code/package", {"path": str(MODEL)}, True),
    ]
    api_rows = []
    for method, url, body, is_neg in endpoints:
        t_e = time.perf_counter()
        try:
            r = client.get(url) if method == "GET" else client.post(url, json=body)
            dt_ms = round((time.perf_counter() - t_e) * 1000, 1)
            txt = r.get_data(as_text=True)
            # For code/pytorch and code/package on tier-3 gemma4, either clean 4xx refusal OR 200 fallback JSON is acceptable (never 500!)
            if url in ("/api/study/code", "/api/study/code/package"):
                ok = (r.status_code in (200, 400, 422))
            elif is_neg:
                ok = (r.status_code in (400, 404))
            else:
                ok = (r.status_code == 200)
            label = f"api_{method}_{url.strip('/').replace('/', '_') or 'root'}" + (f"_{body.get('mode') or body.get('name', '')[:12]}" if isinstance(body, dict) and (body.get('mode') or body.get('name')) else ("_neg" if is_neg else ""))
            row = {"method": method, "url": url, "body": body, "status": r.status_code, "ms": dt_ms, "bytes": len(txt), "ok": ok, "sample": txt[:260]}
            api_rows.append(row)
            record(label, "PASS" if ok else "WARN", f"HTTP {r.status_code} ({dt_ms}ms) {txt[:140]}")
        except Exception as e:
            api_rows.append({"method": method, "url": url, "error": f"{type(e).__name__}: {e}"})
            record(f"api_{url}", "FAIL", str(e))
    res["api_rows"] = api_rows

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b08_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 08 DONE in {res['elapsed_s']}s | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
