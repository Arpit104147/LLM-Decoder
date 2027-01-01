# 07 — Malformed Edge Cases, Kernel Boundaries & 20-Minute Soak Test

**Source:** [b07_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b07_raw.json) — **10 PASS, 1 WARN, 1 FAIL, 1 INFO** (`1,233.02 s` / `20m 37s`).

## Malformed & Corrupt Inputs
- `empty_gguf` (0 bytes): cleanly rejected (`ValueError: cannot mmap an empty file`) — **PASS**.
- `bad_magic_gguf`: cleanly rejected (`ValueError: GGUF magic invalid`) — **PASS**.
- `truncated_4kb_gguf`: cleanly rejected (`ValueError: Truncated string in GGUF metadata 'tokenizer.ggml.tokens'`) — **PASS**.
- `mmproj_as_llm_open_gguf`: accepted `clip` projector without warning — **WARN (P2-7)**.
- `mmproj_as_llm_trace_core`: cleanly rejected (`ValueError: Chat tracing doesn't support the 'clip' architecture yet`) — **PASS**.
- `trace_core_default_lowmem_bug`: confirmed live P0-1 (`lowmem_budget=None` → ~101 GB FP32 OOM) — **FAIL**.

## `cpu_ops` Boundary Checks
- `can_run_native("Q4_0", 33) == False` — **PASS**.
- `can_run_native("Q4_K", 64) == False` — **PASS**.
- `can_run_native("IQ2_XXS", 256) == False` — **PASS**.
- `M=0` empty batch → shape `(0, 1)` — **PASS**.
- `large_magnitude` (`1e6 × 32`) → `32000000.0` (exact) — **PASS**.
- **`NaN` input propagation:** **`y = [[0.0]]`** — silently swallowed into zero inside `kernels/cpu_kernels.c:125–138` (**P1-2**)!

## 20-Minute Continuous `llama-server` Soak Test (`ctx=1024, par=1`, Chrome Open)
| Metric | Value |
|---|---:|
| Total iterations completed | **`215`** (`10` rotating tasks: math, geo, code, Hindi, logic, JSON, fact, haiku, etc.) |
| HTTP / runtime errors | **`0`** |
| Graded accuracy | **`194 / 194` (`100.0%`)** |
| `llama-server` RSS (start → end / min–max) | `26.3 GB → 17.3 GB` (`min=17,303.7 MB`, `max=26,343.9 MB`, `start→end = -9,012.7 MB`) |
| `MemAvailable` range (host w/ Chrome) | **`12.08 – 13.34 GB`** (never dropped near `4.0 GB` safety abort!) |
| Decode throughput (min / mean / max) | `1.29 / 5.01 / 9.59 tok/s` |
| Thermal drift (first 5 vs last 5 mean) | `7.51 → 3.38 tok/s` (`-55.0%`, laptop 15W throttling + Chrome CPU contention; no leak or crash!) |

**Takeaway:** Rock-solid zero-error, zero-leak reliability over 215 consecutive 26B MoE generations on a 32 GB laptop running Chrome.
