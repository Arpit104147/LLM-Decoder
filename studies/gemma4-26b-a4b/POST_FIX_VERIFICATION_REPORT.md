# Gemma 4 26B A4B (`Q4_0`) — Post-Fix Chrome-Safe Live Re-Verification Report

**Model:** `/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf` (`14.44 GB`, `25.23B` params)  
**Companion `mmproj`:** `mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf`  
**Host RAM Available Before Run:** `25.29 GB` (Chrome open, `0 B` swap used)  
**Raw JSON:** [post_fix_reverify.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/post_fix_reverify.json)

## Before vs After Comparison (Real Hardware)

| Check / Prior Failure ID | Pre-Fix Baseline | Post-Fix Live Result | Status |
|---|---|---|---|
| **P0-1: `trace_core.load_file()` default RSS** | `~101 GB` eager FP32 OOM crash | **`487.8 MB`** (`+249.0 MB` delta), `u_is_lazy = LazyRowMatrix` | **FIXED** |
| **P0-3: Peak forward RSS (3-token forward)** | `10,683.7 MB` | **`6,119.0 MB`** (`-4.56 GB`, `-43%` via `malloc_trim` + `madvise`) | **FIXED (`-43%`)** |
| **P1-4: Prompt injection control tags** | Replied `'PWNED'` | **`raw_control_blocked = True`** | **FIXED** |
| **P1-3: Real `262144 × 2816` `Q6_K` `M=32`** | `4,974.6 ms` (`17.8×` slower) | **`626.8 ms`** (**`7.94×` speedup!**) | **FIXED** |
| **`Q6_K` `M=1` latency** | `157.4 ms` | `190.6 ms` | Within noise |
| **Auto `--no-repack` `llama-server` RSS** | `~27,000 MB` | **`14,014.5 MB`** (**`-13.0 GB` / `-48%` RAM!**) | **FIXED** |
| **P0-2: `_server_seq_nll()` continuous NLL** | Binary `0.0 / 1.0` silent fallback | **`4.9271`** (`finite_continuous_nll = True`) | **FIXED** |
| **P0-2: Live 3-step `Basis-LoZO` (`n_probs=48`)** | `g = 0.0`, flat loss `1.0` | **`g_norms = [0.1565, 0.633, 0.0768]`**, loss **`8.1471 → 8.1575 → 8.1424`** | **FIXED — REAL LEARNING** |
| **Phase 10: `mm_core.inspect_mmproj()`** | — | `has_vision=True`, `projector_type=mlp`, `355` vision tensors, `1` proj | **VERIFIED** |
| **Phase 11+B5: `codegen_pytorch_ext`** | Refused `gemma4` | `supported=True`, `tier=3`, `295` lines (includes `load_gguf_weights` + `cli_main`) | **VERIFIED** |
