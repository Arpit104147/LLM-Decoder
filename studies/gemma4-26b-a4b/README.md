# Gemma 4 26B A4B (`QAT-Q4_0`) — 1-Hour Rigorous Testing Report

**Window:** `2027-01-01T23:58:21+05:30` → `2027-01-02T00:54+05:30` (~56 min wall, 9 batteries including a 20m 37s continuous soak test)  
**Model:** `/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf` (`14.439 GB`, `25.2331B` params, 30 layers, 128 experts / 8 active, `V=262,144`, `SWA=1024`)  
**Companion Vision Projector:** `mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf` (`1.19 GB`, 356 tensors, `clip`)  
**Host Hardware:** 12th Gen Intel Core `i5-1235U` (10 cores / 12 threads, AVX2 + FMA + F16C + **AVX-VNNI**, CPU-only), `30 GiB` usable RAM (`32 GB` class) with Google Chrome open, `14 GiB` swap, `llama-server 2.91.0` (`1.2.0-dev`, commit `4ce0974`), `gcc 15.3.0`.

> **Memory discipline:** Every `llama-server` battery ran sequentially (never concurrently) with `ctx=256–2048` and a live `MemAvailable` safety guard (`>= 4.0 GB` abort floor during soak). Chrome stayed responsive throughout the soak test (`12.1–13.3 GB MemAvailable`), except for one initial OOM restart in Battery 01 caused by our discovery of Bug **P0-1** (`trace_core.load_file` defaulting to eager ~101 GB FP32 dequant).

---

## Executive Scoreboard

| Battery | Focus | Raw Log | PASS | WARN | FAIL | INFO/SKIP | Wall Time |
|---|---|---|---:|---:|---:|---:|---:|
| **01** | GGUF schema, alignment, MoE/SWA topology, `mmproj`, planner, `codegen_pytorch`, `trace_core` load | [b01_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b01_raw.json) | 16 | 0 | 0 | 1 | 20.0 s |
| **02** | `Gemma4Tokenizer` vs real `llama-server 2.91.0` (33 edge cases + speed + roundtrip) | [b02_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b02_raw.json) | 6 | 1* | 0 | 0 | 34.0 s |
| **03** | Real `llama-server` inference, multilingual, injection, NIAH (`1,313` tok), concurrency, boundaries, vision (`max_tokens=24`) | [b03_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b03_raw.json) | 26 | 0 | 2 | 0 | 291.3 s |
| **04** | `study_core`, `fix_core` refusals, pure-NumPy `trace_core.Gemma4` vs `llama-server 2.91.0` logit parity | [b04_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b04_raw.json) | 15 | 0 | 0 | 8 | 135.1 s |
| **05** | Native C/AVX-VNNI kernels (`Q4_0`, `Q6_K`, 3D MoE slices) + real 262K CCE & Sparse KL | [b05_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b05_raw.json) | 16 | 0 | 1 | 0 | 79.8 s |
| **06 Pt 1** | Live `llama-server` LoRA switching (`alpha=0/1`, `scale=0/2/20`), `zo_core._server_seq_nll`, 3-step Basis-LoZO | [b06_part1_diag.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b06_part1_diag.json) | 4 | 1 | 1 | 0 | 56.0 s |
| **06 Pt 2** | 3D MoE LoRA load, AlphaEdit (`D=2816`), `merge_core`, `shard_core`, `research_core`, vision (`max_tokens=256`), `enable_thinking=False` | [b06_part2_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b06_part2_raw.json) | 8 | 1 | 0 | 0 | 190.8 s |
| **07** | Malformed GGUFs, `mmproj`-as-LLM, `cpu_ops` boundaries, **20m 37s soak test (215 reqs)** | [b07_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b07_raw.json) | 10 | 1 | 1 | 1 | 1233.0 s |
| **08** | `render_chat` (6 cases) + Flask Study API (14 routes) | [b08_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b08_raw.json) | 19 | 1* | 0 | 0 | 15.6 s |
| **09** | Generated `model.py` AST, cluster bundle dry-run, seed/stop-string/`min_p`/SSE abort, 6-problem reasoning | [b09_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b09_raw.json) | 8 | 0 | 0 | 0 | 160.5 s |
| **Total** | | | **128** | **5** | **5** | **10** | **~37 min active test time** |

*\*Test-script argument mismatches on `render_chat` (fixed & 6/6 PASS in Battery 08) and `blk.0.ffn_gate_exps.weight` (fused as `ffn_gate_up_exps.weight`, verified PASS in Battery 04).*

---

## Headline Wins
1. **Exact 26B Math Parity (`trace_core.Gemma4` vs `llama-server 2.91.0`):** Top-1 match **`' Paris'` (`9079`)**, logprob **`-1.1992` vs `-1.2019` (`abs_diff = 0.0026`)**, all top-5 tokens aligned across 30 MoE + dual-SWA + global `K=V` + `1e30` RoPE + `softcap=30.0` layers.
2. **100% Tokenizer Parity:** **`33/33` exact token-by-token matches** vs `llama-server 2.91.0` (English, Hindi, Japanese, Chinese, Korean, Arabic RTL, ZWJ emoji, control bytes, thinking tags, 10 KB prose), lossless roundtrip, **`87,548 tok/s`**.
3. **20-Minute Continuous Soak Stability:** **`215` requests, `0` errors, `194/194 = 100.0%` graded accuracy**, zero memory leak (`llama-server` RSS dropped `26.3 GB → 17.3 GB` as OS reclaimed cold mmap pages; `MemAvailable` held `12.1–13.3 GB`).
4. **Long-Context Global Attention Proven:** 1,313-token needle-in-a-haystack (past `SWA=1024`) returned exact **`'HELIOS-8824'`** (`10.81 tok/s` prefill, `4.24 tok/s` decode).
5. **Multimodal Vision & LoRA Work Live on 26B:** `mmproj` correctly classified Red/Blue PNGs at `max_tokens=256`; `llama-server 2.91.0` loaded both 2D and **3D MoE expert LoRA** (`blk.29.ffn_down_exps.weight [128, 2816, 704]`), flipped `'The'` → `'Paris'` at `scale=20`, and restored exact base logprobs at `scale=0`.
6. **Zero-Leak Research Primitives at Real `D=2816` & `V=262,144`:** AlphaEdit null-space leak **`4.39e-16`** (`0.54 s`); `merge_core` 4 methods (`0.31 s`); CCE `loss_diff = 1.91e-06`, `grad_diff = 1.16e-08` (`+5.7 MB` RSS); `Q4_0 M=1` native kernel **3.1–3.6× faster** than FP32.
7. **Reasoning & Production Controls:** `6/6` mini reasoning benchmark (`26, 150, 5, Carol, 5, Gold`), exact seed reproducibility, custom stop string, SSE mid-stream abort recovery, valid `1,843`-line generated `model.py`, and working cluster `.zip` `--dry-run --cpu`.

---

## Top Critical Bugs Discovered (See [FAILURES_AND_WEAKNESSES.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/FAILURES_AND_WEAKNESSES.md))
- **P0-1 (`trace_core.py:3547`):** `load_file()` defaults `lowmem_budget=None` → eager ~101 GB FP32 unpack (triggered OOM restart on 32 GB RAM).
- **P0-2 (`zo_core.py:137–168`):** `_server_seq_nll()` relies on `echo: true, n_predict: 0` which returns only `1` probability entry in `llama-server 2.91.0`, falling back to binary `0/1` exact match so Basis-LoZO gets **`g = 0.0` at `eps=0.05`**.
- **P0-3 (`trace_core.py:1036–1037`):** `self.E = T["token_embd.weight"]` ignores `lowmem_budget=512 MB`, jumping RSS **`+5.93 GB`** (peak **`10.68 GB`** during forward).
- **P1-1 (`cce_loss.py:48`):** `cut_cross_entropy()` crashes with `IndexError` when passed standard PyTorch `ignore_index=-100` targets directly.
- **P1-2 (`kernels/cpu_kernels.c:125–138`):** `alloc_q8_acts()` silently turns `NaN` activations into **`0.0`** instead of propagating `NaN`.
- **P1-3 (`kernels/cpu_kernels.c` `Q6_K`):** `Q6_K` native forward at `M=32` (`262,144 × 2,816`) took **`4,974.6 ms`** vs **`280.0 ms`** FP32 (**17.8× slower**).
- **P1-4 (Prompt injection):** `tok.encode(rendered, special=True)` parses user-supplied `<turn|><|turn>system` as real control tokens → model replied **`'PWNED'`**.

---

## Report Index
- [FAILURES_AND_WEAKNESSES.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/FAILURES_AND_WEAKNESSES.md) — Prioritized P0/P1/P2 bug & caveat register with exact lines & fixes
- [01_gguf_arch_audit.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/01_gguf_arch_audit.md)
- [02_tokenizer_chat_template.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/02_tokenizer_chat_template.md)
- [03_llama_inference_and_vision.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/03_llama_inference_and_vision.md)
- [04_trace_core_math_parity.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/04_trace_core_math_parity.md)
- [05_cpu_kernels_and_cce.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/05_cpu_kernels_and_cce.md)
- [06_surgery_lozo_alphaedit_merge.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/06_surgery_lozo_alphaedit_merge.md)
- [07_edge_cases_and_soak.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/07_edge_cases_and_soak.md)
- [08_app_api_and_sampling.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/08_app_api_and_sampling.md)
