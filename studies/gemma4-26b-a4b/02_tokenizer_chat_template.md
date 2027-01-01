# 02 — `Gemma4Tokenizer` vs Real `llama-server 2.91.0` & Chat Template Audit

**Sources:** [b02_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b02_raw.json) (`6 PASS, 1 WARN, 0 FAIL`, `33.96 s`) & [b08_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b08_raw.json) (`render_chat` 6/6 PASS).

## Exact Token-by-Token Parity
- **Result:** **`33 / 33` (100.0%) exact ID matches** against `llama-server 2.91.0` `/tokenize` (`add_special=False, parse_special=True`).
- **Lossless Python roundtrip:** **`33 / 33` PASS** (`roundtrip_fails = []`).
- **`special=False` parity:** PASS (`[236820, 46757, 236813, 10979, 236820, 887, 111038]` exact match).
- **`add_special=True`:** Prepends `bos_id = 2` (`"Hello"` → `[2, 9259]`).
- **Throughput:** `10,350` chars (`2,301` tokens) in **`26.28 ms` (`87,548 tok/s`)**.
- **Edge cases covered:** empty, spaces, CRLF, tabs, numbers/floats, punctuation spam, Python, JSON, SQL, accented EU, Hindi Devanagari, Japanese CJK, Simplified Chinese, Korean, Arabic RTL, ZWJ emoji (`👨‍👩‍👧‍👦🇮🇳 1️⃣`), math symbols, control bytes (`\x00..\x7f`), inline specials, `<|turn>/<turn|>`, `<|channel>thought<channel|>`, 500× repeated `'a'`, 10 KB prose, URL/email, Markdown table, and mixed scripts.

## Special & Stop Tokens
| Token | ID | Type | `Gemma4Tokenizer.is_stop` |
|---|---:|---:|---|
| `<|turn>` | 105 | 3 | `False` |
| `<turn|>` | 106 | 3 | **`True`** |
| `<|channel>` / `<channel|>` | 100 / 101 | 4 | `False` |
| `<|tool_call>` / `<tool_call|>` | 48 / 49 | 4 | `False` |
| `<|tool_response>` | 50 | 4 | **`True`** |
| `<|think|>` | 98 | 3 | `False` |
| `<|image>` / `<image|>` | 255999 / 258882 | 3 | `False` |

- **Minor gap (P2-4):** `test_core._stop_id(tok)` returns `1` (`<eos>`) instead of `106` (`<turn|>`) because `"<turn|>"` is missing from `_stop_id`'s stop-name list.

## Chat Template Behavior (`render_chat` — Battery 08)
- **All 6 cases passed** (`simple_user`, `with_system`, `multi_turn`, `empty_user`, `trailing_assistant`, `unknown_role`).
- Notice `tc.render_chat()` emits `<bos><|turn>user\nHello!<turn|>\n<|turn>model\n<|channel>thought\n<channel|>` — **disabling thinking automatically**, unlike `llama-server /v1/chat/completions` which leaves thinking enabled unless `chat_template_kwargs: {"enable_thinking": false}` is passed!
- *(Note: Battery 02's single `WARN` was our script passing unsupported `add_generation_prompt=True` to `tc.render_chat`; fixed & verified 6/6 PASS in Battery 08.)*
