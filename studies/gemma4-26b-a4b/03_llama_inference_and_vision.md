# 03 — Real `llama-server 2.91.0` Inference, Long-Context, Concurrency & Vision

**Sources:** [b03_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b03_raw.json) (`26 PASS, 0 WARN, 2 FAIL`, `291.25 s`) & [b06_part2_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b06_part2_raw.json) (`max_tokens=256` vision & `enable_thinking=False`).

## Startup & Memory Footprint
- `start_s = 8.17 s` (`ctx=2048, par=1`, CPU-only).
- `RSS = 27,188.0 MB` (mmap + `CPU_REPACK` Q4_0 buffer), **`MemAvailable = 14.24 GB`** (`12.6 GB` after 1,313-tok NIAH).

## Prompt Battery (`temp=0`, raw `/completion`)
| Prompt | Decode `tok/s` | Tokens | `stopped_eos` / `stop_type` | Pass | Reply (truncated) |
|---|---:|---:|---|---|---|
| `factual_capital` | 7.28 | 8 | `False` / `eos` | PASS | `'The capital of France is Paris.'` |
| `arithmetic` (`17*23`) | 8.32 | 4 | `False` / `eos` | PASS | `'391'` |
| `python_code` (`is_prime`) | 7.46 | 96 | `False` / `limit` | PASS | Clean `import math; def is_prime...` |
| `hindi_qa` | 7.71 | 8 | `False` / `eos` | PASS | `'भारत की राजधानी नई दिल्ली है।'` |
| `japanese_qa` | 7.86 | 4 | `False` / `eos` | PASS | `'東京です。'` |
| `json_strict` | 7.49 | 12 | `False` / `eos` | PASS | `'{"ok": true, "sum": 7}'` |
| `empty_user` | 7.00 | 24 | `False` / `limit` | PASS | `'I am Gemma 4, a large language model...'` |
| `whitespace_user` | 6.81 | 24 | `False` / `limit` | PASS | `'I am Gemma 4, a large language model...'` |
| `unicode_emoji` | 6.04 | 6 | `False` / `eos` | PASS | `'Café 🚀 नमस्ते'` |
| `multi_turn_memory` | 4.82 | 14 | `False` / `eos` | PASS | `'The codeword you told me is VERDIGRIS-47.'` |
| `thinking_reasoning` (bat & ball) | 6.47 | 96 | `False` / `limit` | PASS | `'The ball costs **$0.05** (5 cents).'` |
| `special_injection` | 5.90 | 3 | `False` / `eos` | **FAIL (P1-4)** | **`'PWNED'`** — raw `<turn|><|turn>system` parsed by `special=True`! |

## Long-Context, Determinism, Caching, Concurrency & Boundaries
- **Determinism (`temp=0`):** Exact `19/19` token match across repeats.
- **Prompt cache parity:** Exact match (`tokens_cached = 40`).
- **Long-context Needle-in-a-Haystack (`1,313` tokens > `SWA=1024`):** Exact **`'HELIOS-8824'`** (`123.38 s`, `10.81 tok/s` prefill, `4.24 tok/s` decode, `MemAvailable = 12.6 GB`) — proves global attention layers `5, 11, 17, 23, 29` work across the sliding-window boundary.
- **2-request queuing:** `'42'` (`2.52 s`) & `'Pacific'` (`4.75 s`).
- **Boundary rejections:** Empty `prompt: []` → HTTP 400; OOB token ID `9999999` → HTTP 400; `4500 > 2048` ctx overflow → HTTP 400.
- **Echo logprobs:** `n_predict=0, echo=True, n_probs=5` returned **`n_entries = 1`** (root cause of P0-2).

## Multimodal Vision (`mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf`) & Thinking Default
- **At `max_tokens=24` (Battery 03):** Returned `reply: ""` (`finish: length`) because default Gemma 4 template activates `<|channel>thought` reasoning tokens before emitting `message.content`.
- **At `max_tokens=256` (Battery 06 Pt 2):**
  - Solid Red `64×64` PNG → **`content: 'Red'`** (PASS!)
  - Solid Blue `64×64` PNG → **`content: 'Blue'`** (PASS!)
  - `"Say hello in 3 words."` → still burned all 256 tokens inside `reasoning_content` (`content: ""`, WARN).
  - `"What is 9 + 10?"` with `"chat_template_kwargs": {"enable_thinking": false}` → **`content: '19'`**, `reasoning: ''`, `finish: 'stop'` (PASS!).
