#!/usr/bin/env python3
"""Battery 02: Gemma4Tokenizer vs REAL llama-server 2.91.0 /tokenize + chat template + edge cases."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import gguf_core as core
import inspect_core as ic
import test_core as tst
import trace_core as tc

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def srv_tokenize(port: int, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/tokenize",
        headers={"Content-Type": "application/json"},
        data=json.dumps({"content": text, "add_special": add_special, "parse_special": parse_special}).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return [int(x) for x in json.loads(resp.read())["tokens"]]


def srv_detokenize(port: int, tokens: list[int]) -> str:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/detokenize",
        headers={"Content-Type": "application/json"},
        data=json.dumps({"tokens": tokens}).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())["content"]


def main():
    t0 = time.perf_counter()
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    findings: list[dict] = []

    def record(name: str, status: str, detail):
        findings.append({"check": name, "status": status, "detail": detail})
        print(f"[{status}] {name}: {str(detail)[:260]}")

    # Load metadata ONLY (no heavy dequant)
    from gguf import GGUFReader
    reader = GGUFReader(str(MODEL))
    meta = core.original_metadata(reader)
    tok = tc.make_tokenizer(meta)
    res["tok_class"] = type(tok).__name__
    res["tok_model"] = meta.get("tokenizer.ggml.model")
    res["tok_pre"] = meta.get("tokenizer.ggml.pre")
    res["tok_vocab_len"] = len(tok.tokens)
    res["bos_id"] = meta.get("tokenizer.ggml.bos_token_id")
    res["eos_id"] = meta.get("tokenizer.ggml.eos_token_id")
    res["add_bos"] = meta.get("tokenizer.ggml.add_bos_token")
    res["add_eos"] = meta.get("tokenizer.ggml.add_eos_token")
    res["chat_template_present"] = bool(meta.get("tokenizer.chat_template"))
    res["chat_template_len"] = len(str(meta.get("tokenizer.chat_template", "")))
    res["chat_template_preview"] = str(meta.get("tokenizer.chat_template", ""))[:1200]
    # Check special/control tokens relevant to stopping
    specials = {}
    for s_tok in ("<bos>", "<eos>", "<pad>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<|think|>", "<|image>", "<image|>"):
        if s_tok in tok.ids:
            tid = tok.ids[s_tok]
            specials[s_tok] = {"id": tid, "type": tok.types[tid], "is_stop": tok.is_stop(tid)}
    res["special_tokens"] = specials
    res["test_core_stop_id"] = tst._stop_id(tok)
    record("tok_specials_and_stop", "PASS" if res["test_core_stop_id"] is not None else "WARN", f"test_core_stop_id={res['test_core_stop_id']}, found={list(specials.keys())}")

    # Test cases: ASCII, whitespace, code, Unicode, emoji, Indic, CJK, Arabic, math, specials, huge text
    cases = [
        ("empty", ""),
        ("single_space", " "),
        ("multi_space", "     "),
        ("leading_space", " hello world"),
        ("trailing_space", "hello world "),
        ("newline_single", "\n"),
        ("newline_multi", "\n\n\n"),
        ("crlf", "line1\r\nline2\r\n\r\nline3"),
        ("tabs", "\tindented\t\ttab"),
        ("basic_en", "The capital of France is Paris."),
        ("numbers_float", "1234567890 3.1415926535 -0.0001e+12"),
        ("arithmetic", "What is 15 + 27? Answer: 42."),
        ("punctuation_spam", "!!!???...---===***///\\\\\\()[]{}<>\"'`~@#$%^&*|_+:;,"),
        ("python_code", "def foo(x: int) -> list[str]:\n    return [f'{i}: {x}' for i in range(10)]\n"),
        ("json_snippet", '{"a": 1, "b": [true, false, null], "c": "hello\\nworld"}'),
        ("sql_snippet", "SELECT u.name, COUNT(*) FROM users u WHERE u.age >= 18 GROUP BY 1;"),
        ("accented_eu", "Café résumé naïve überstraße façade Ångström Łódź"),
        ("hindi_devanagari", "नमस्ते दुनिया! आप कैसे हैं? भारत की राजधानी नई दिल्ली है।"),
        ("japanese_cjk", "こんにちは世界！東京の天気は晴れです。12345"),
        ("chinese_simp", "你好，世界！这是一个测试文本。"),
        ("korean", "안녕하세요 세계! 테스트입니다."),
        ("arabic_rtl", "مرحبا بالعالم! كيف حالك اليوم؟"),
        ("emoji_zwj", "Hello 😊🔥🚀👩‍💻👨‍👩‍👧‍👦🇮🇳 1️⃣"),
        ("math_symbols", "∑ᵢ xᵢ² ≤ ∫₀^∞ e^{-x} dx = √π/2 ≈ 0.8862"),
        ("rare_bytes", "\x00\x01\x07\x08\x0b\x0c\x1b\x7f"),
        ("special_inline", "<bos>Hello<eos>world<end_of_turn>"),
        ("gemma4_turns", "<|turn>user\nHi there!<turn|>\n<|turn>model\nHello!<turn|>\n"),
        ("thinking_tags", "<|channel>thought\nLet me think: 2+2=4.<channel|>The answer is 4."),
        ("repeated_char", "a" * 500),
        ("huge_10k_ascii", ("The quick brown fox jumps over the lazy dog. " * 230)),
        ("url_email", "https://example.com/a/b?x=1&y=2#frag user.name+tag@domain.co.in"),
        ("markdown_table", "| Col A | Col B |\n|---|---|\n| 1 | `foo` |\n"),
        ("mixed_script", "Python3 में JSON parse करें: {\"キー\": \"مفتاح\"}"),
    ]

    # Start real llama-server once (CPU only, tiny ctx=256 since we only hit /tokenize & /detokenize!)
    srv_bin = ic.find_llama_server()
    res["llama_server_bin"] = str(srv_bin)
    t_srv = time.perf_counter()
    srv = tst._Llama(MODEL, ctx=256, par=1, log=print)
    res["llama_server_start_s"] = round(time.perf_counter() - t_srv, 2)
    print(f"Started llama-server on port {srv.port} in {res['llama_server_start_s']}s")

    tok_results = []
    exact_matches = 0
    mismatches = []
    roundtrip_fails = []
    try:
        for cname, text in cases:
            row: dict = {"case": cname, "len_chars": len(text)}
            try:
                py_ids = tok.encode(text, special=True)
                py_dec = tok.decode(py_ids)
                row["py_len"] = len(py_ids)
                row["py_roundtrip_ok"] = (py_dec == text)
                if py_dec != text:
                    roundtrip_fails.append({"case": cname, "in_repr": repr(text[:80]), "dec_repr": repr(py_dec[:80])})
            except Exception as e:
                row["py_error"] = f"{type(e).__name__}: {e}"
                py_ids = None

            try:
                cpp_ids = srv_tokenize(srv.port, text, add_special=False, parse_special=True)
                cpp_dec = srv_detokenize(srv.port, cpp_ids)
                row["cpp_len"] = len(cpp_ids)
                row["cpp_roundtrip_ok"] = (cpp_dec == text)
            except Exception as e:
                row["cpp_error"] = f"{type(e).__name__}: {e}"
                cpp_ids = None

            if py_ids is not None and cpp_ids is not None:
                same = (py_ids == cpp_ids)
                row["exact_match"] = same
                if same:
                    exact_matches += 1
                else:
                    # Find first diff
                    first_diff = next((i for i, (a, b) in enumerate(zip(py_ids, cpp_ids)) if a != b), min(len(py_ids), len(cpp_ids)))
                    mismatches.append({
                        "case": cname,
                        "py_len": len(py_ids),
                        "cpp_len": len(cpp_ids),
                        "first_diff": first_diff,
                        "py_slice": py_ids[max(0, first_diff - 2):first_diff + 5],
                        "cpp_slice": cpp_ids[max(0, first_diff - 2):first_diff + 5],
                        "py_pieces": [tok.piece(i) for i in py_ids[max(0, first_diff - 2):first_diff + 5]],
                        "cpp_pieces": [tok.piece(i) for i in cpp_ids[max(0, first_diff - 2):first_diff + 5]],
                    })
            tok_results.append(row)

        # Test special=False vs parse_special=False
        sp_text = "<bos>Hi<turn|>"
        py_nosp = tok.encode(sp_text, special=False)
        cpp_nosp = srv_tokenize(srv.port, sp_text, add_special=False, parse_special=False)
        res["special_false_parity"] = {"py": py_nosp, "cpp": cpp_nosp, "match": py_nosp == cpp_nosp}
        record("tok_special_false_parity", "PASS" if py_nosp == cpp_nosp else "FAIL", res["special_false_parity"])

        # Test add_special=True behavior on llama-server
        add_sp = srv_tokenize(srv.port, "Hello", add_special=True, parse_special=True)
        res["add_special_hello"] = add_sp
        record("tok_add_special_bos", "PASS" if add_sp and add_sp[0] == res["bos_id"] else "INFO", f"ids={add_sp}, bos_id={res['bos_id']}")

        # Chat template rendering checks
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
                ids_py = tok.encode(rendered, special=True)
                ids_cpp = srv_tokenize(srv.port, rendered, add_special=False, parse_special=True)
                chat_out[cname] = {"ok": True, "rendered_repr": repr(rendered[:260]), "py_len": len(ids_py), "cpp_len": len(ids_cpp), "tok_match": ids_py == ids_cpp}
            except Exception as e:
                chat_out[cname] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        res["chat_template_cases"] = chat_out
        n_chat_ok = sum(1 for v in chat_out.values() if v.get("ok"))
        n_chat_match = sum(1 for v in chat_out.values() if v.get("tok_match"))
        record("chat_template_render", "PASS" if n_chat_ok == len(chat_cases) else "WARN", f"rendered={n_chat_ok}/{len(chat_cases)}, tok_exact_match={n_chat_match}/{n_chat_ok}")

        # Out-of-range decode edge cases
        oob_dec = {}
        for tid in (-1, len(tok.tokens), len(tok.tokens) + 100):
            try:
                d = tok.decode([tid])
                oob_dec[str(tid)] = f"returned {d!r}"
            except Exception as e:
                oob_dec[str(tid)] = f"{type(e).__name__}: {e}"
        res["oob_decode_behavior"] = oob_dec

        # Tokenizer speed bench on 10k chars
        big = ("The quick brown fox jumps over the lazy dog. " * 230)
        t_spd = time.perf_counter()
        ids_big = tok.encode(big, special=True)
        dt = time.perf_counter() - t_spd
        res["tok_speed"] = {"chars": len(big), "tokens": len(ids_big), "elapsed_ms": round(dt * 1000, 2), "tok_per_s": round(len(ids_big) / max(1e-6, dt), 1)}
        record("tok_speed_10k", "PASS", res["tok_speed"])

        # Verify decode on unpaired surrogate
        try:
            sur = tok.encode("bad\ud800surrogate")
            res["surrogate_encode"] = f"ok len={len(sur)}"
        except Exception as e:
            res["surrogate_encode"] = f"{type(e).__name__}: {e}"

    finally:
        srv.close()

    res["exact_matches"] = exact_matches
    res["total_cases"] = len(cases)
    res["mismatches"] = mismatches
    res["roundtrip_fails"] = roundtrip_fails
    res["cases"] = tok_results
    record("tok_exact_parity_vs_llama_cpp", "PASS" if exact_matches == len(cases) else "FAIL", f"{exact_matches}/{len(cases)} exact matches; mismatches={[m['case'] for m in mismatches]}")
    record("tok_py_roundtrip", "PASS" if not roundtrip_fails else "WARN", f"fails={[r['case'] for r in roundtrip_fails]}")

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b02_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 02 DONE in {res['elapsed_s']}s | exact={exact_matches}/{len(cases)} | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
