# Industrial & Researcher-Scale Universal CPU Engine — Implementation & Benchmark Report

**Host Hardware:** 12th Gen Intel Core `i5-1235U` (10 physical cores / 12 logical threads, AVX2 + FMA + F16C + **AVX-VNNI**, CPU-only, 32.8 GB RAM, `gcc 15.3.0`)  
**Automated Regression Baseline:** **18/18 suites passing (`328/328` checks, `0` failures, `0` warnings)**  
**Real Models Benchmarked:**
- `gemma-3-1B-it-QAT-Q4_0.gguf` (`687.05 MiB`, 26 layers, 262,144 vocab, dual-SWA RoPE)
- `gemma-4-26B-A4B-it-QAT-Q4_0.gguf` (`14.44 GB`, `25.23B` params, 658 tensors, MoE with 60 3D expert tensors)

---

## 1. Delivered Phases (A–H)

| Phase | Scope | Key Modules | Test Coverage |
|---|---|---|---|
| **A** | Streaming 120 GB+ shards, MinHash LSH dedup, DSIR Gumbel-Top-K reservoir sampling, zero-leak packed sequences (`labels[doc_start] = -100`, reset `pos_ids`, 4D additive block-causal mask) | `shard_core.py`, `dataset_core.py`, `codegen_pytorch.py`, `lora_core.py` | `tests/test_shard_core.py` (3/3, `< 1e-5` zero-leak parity on `llama` & `gemma3`) |
| **B** | Fused C/OpenMP AVX2 + AVX-VNNI kernels (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, fwd + `bwd_x`, runtime-compiled to `~/.cache/llm-decoder/libllmd_cpu_<sha16>.so`), Apple Cut Cross-Entropy (`cce_loss.py`), zero-copy RoPE activation unpermutation | `kernels/cpu_kernels.c`, `cpu_ops.py`, `cce_loss.py`, `lora_core.py` | `tests/test_cpu_kernels.py` (6/6) |
| **C** | PiSSA SVD init (exact step-0 identity via `lora_a0, lora_b0` subtraction), audited minimum-norm LoRA-Pro Sylvester solver (SPD `eigh` + step-0 `B==0` guard), Rho-1 helper, LESS CountSketch coreset selection, calibrated `kl_max_weight=0.75` | `select_core.py`, `lora_core.py` | `tests/test_advanced_opt.py` (3/3, `< 1e-4` projection error & PiSSA parity) |
| **D** | Universal Tier 1/2/3 architecture engine (dense, MoE, MLA, hybrid), LISA/BaDam block-coordinate descent, sparse hot-expert MoE-LoRA (cold experts byte-for-byte frozen), forward-only MeZO/LoZO & zero-restart Basis-LoZO via `llama-server` `/lora-adapters`, 3D MoE expert support in `gguf_core.py` | `universal_arch.py`, `block_opt.py`, `moe_lora.py`, `zo_core.py`, `gguf_core.py` | `tests/test_universal_arch.py` (3/3), `tests/test_scale_engines.py` (3/3) |
| **E** | $O(r \cdot d)$ Thin-SVD Frequent-Directions AlphaEdit null-space bank & Woodbury solve | `alpha_edit.py` | `tests/test_alpha_edit.py` (3/3, 5-batch drift `< 1e-4`) |
| **F** | DARE + TIES-Merging + Fisher multi-adapter composer | `merge_core.py` | `tests/test_merge_core.py` (3/3) |
| **G** | Word-boundary regex fix in `verify_core.token_f1` (eliminates `"Ae"`-in-`"Aetheron"` false positive), QR-SVD effective rank, gradient conflict matrix, adapter diagnostics & JSON/Markdown/LaTeX experiment cards | `verify_core.py`, `research_core.py` | `tests/test_research_core.py` (3/3) |
| **H** | Hardware auto-planner, standalone `torchrun` cluster bundle `.zip` export, Flask API routes (`/surgery/hardware-plan`, `/surgery/lora/compose`, `/surgery/lora/<name>/diagnostics`, `/surgery/export-cluster-job`), UI controls | `scale_core.py`, `app.py`, `static/surgery.js` | `tests/test_scale_core.py` (2/2, `--dry-run --cpu` verified) |

---

## 2. Full 18-Suite Regression Verification

All 18 suites ran cleanly via stdlib `unittest` (`0` failures, `0` warnings):

| Suite | Checks | Status |
|---|---:|---|
| `tests/test_shard_core.py` | 3 | PASS |
| `tests/test_cpu_kernels.py` | 6 | PASS |
| `tests/test_advanced_opt.py` | 3 | PASS |
| `tests/test_universal_arch.py` | 3 | PASS |
| `tests/test_scale_engines.py` | 3 | PASS |
| `tests/test_alpha_edit.py` | 3 | PASS |
| `tests/test_merge_core.py` | 3 | PASS |
| `tests/test_research_core.py` | 3 | PASS |
| `tests/test_scale_core.py` | 2 | PASS |
| `tests/test_dataset_core.py` | 10 | PASS |
| `tests/test_recommend_core.py` | 5 | PASS |
| `tests/test_lora_core.py` | 21 | PASS |
| `tests/test_verify_core.py` | 3 | PASS |
| `tests/test_surgery_api.py` | 1 | PASS |
| `tests/test_codegen_pytorch.py` | 57 | PASS |
| `tests/test_fix.py` | 81 | PASS |
| `tests/test_math.py` | 72 | PASS |
| `tests/test_study.py` | 49 | PASS |
| **Total** | **328** | **328/328 PASS** |

---

## 3. Real-Hardware Benchmarks (`i5-1235U`, AVX-VNNI)

### A. Native C/OpenMP Kernels (`cpu_ops.py`)
- Runtime compilation succeeded automatically: `has_native_cpu_kernels=True`, **`has_avx_vnni=True`**, supported formats: `['Q4_0', 'Q4_K', 'Q6_K', 'Q8_0']`.
- Small-matrix spin-wait guard (`nt=1` when `M*N*K < 262_144`, `min(10, cpus-2)` otherwise) kept `tests/test_lora_core.py` fast at `9.79s`.
- Gemma 3 `ffn_down Q4_0` forward microbench (`M=32`): **`3.3 ms` native Q4_0** (zero FP32 weight cache) vs `2.8 ms` dequantized FP32 OpenBLAS.

### B. Streaming DSIR Filter (`shard_core.py`)
- Shuffled 10,000-document stream (`0.86 MB`): **`0.19 s` (`53,773 docs/s`, `4.6 MB/s`)** with **`100.0%` purity** (note: an initial unshuffled run gave `0.0%` purity because all positive docs were ordered before negative docs during `fit_raw`; shuffling resolved it to `100.0%`).

### C. Real Gemma 3 1B `Q4_0` — `PiSSA + LoRA-Pro + CCE + Calibrated KL` (`ind_1b_pissa_pro`)
- Plan selected by hardware auto-planner: `lora_native_cpu`.
- Attached `rsLoRA / LoRA+ 4.0× / NEFTune 5.0` (`rank=8, alpha=16.0`) to 50 matrices (`1,218,560` trainable params), 6 self-distilled top-32 KL anchors.
- Frozen prefix cache (layers `0–15`): `1.6 MB` fp16, **`evicted 0 prefix tensor(s) from RAM`** — confirms the zero-dequant AVX-VNNI C kernels bypassed `_WeightLRUCache` completely.
- Convergence: **8 steps (`76.2 s` train, `138.8 s` total wall including setup/diagnostics)**, `loss: 2.9419 → 0.5273 (step 5) → 0.2271 (step 8)`.
- Capacity utilization: **`mean_effective_rank = 7.235 / 8.0` (`90.4%`)** — no rank collapse.
- Adaptive KL controller: stayed cleanly below calibrated `kl_max_weight=0.75` (`final_kl_weight = 0.515`).
- Generated LaTeX row: `ind_1b_pissa_pro & gemma3 & 8 & 7.24 & -- & -- \\`
- Peak / final throughput: **`20.6 tok/s` peak / `17.3 tok/s` final**.
- Memory profile: `3,382–3,444 MB` RSS on non-KL steps, **`4,516–4,537 MB` RSS on KL steps** (`vmhwm_mb = 4,549.8 MB`), releasing cleanly back to **`2,309.5 MB`** after `release_base_model()`.

### D. Real 14.44 GB MoE Model — `gemma-4-26B-A4B-it-QAT-Q4_0.gguf`
- Verified via zero-copy mmap inspection without exhausting the 32.8 GB host RAM:

| Field | Measured Value |
|---|---|
| File | `gemma-4-26B-A4B-it-QAT-Q4_0.gguf` (`14.44 GB`) |
| Architecture / Tier | `gemma4` / `tier3` |
| Parameters / Tensors | `25.23B` params / `658` tensors |
| Discovered 2D trainable tensors | `205` |
| 3D MoE expert tensors | `60` |
| `mmap` open time | `10.99 s` |
| Process RSS (before → after, delta) | `246.9 MB → 1,049.9 MB` (**`+803.0 MB`**, ~5.4% of file size) |
| Auto-planned engine & data pipeline | `basis_lozo_llama` / `streaming_dsir_packed` |

*(Companion vision projector `mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf`, `1.19 GB`, `arch=clip`, `356` tensors, opened in `0.01 s` with `discovered_2d_trainable=0` and `+0.1 MB` RSS delta.)*

---

## 4. Honest Measured Caveats & Next Opportunities

1. **Throughput vs plain `LoRA+` on 1B CPU:** `PiSSA + LoRA-Pro + CCE` measured `17.3–20.6 tok/s` over 8 steps vs `25.2–31 tok/s` in the earlier `loraplus_30` run without `LoRA-Pro`/CCE backward recomputation, because `cce_sparse_kl_loss` recomputes 64 vocab tiles inside autograd and `libgomp` (10 threads) ran alongside PyTorch (6 threads) plus the per-step Sylvester `eigh` solve.
2. **KL-step RSS oscillation on 262K vocab:** Non-KL steps stayed flat at `~3.40 GB`, while KL steps spiked to `~4.53 GB` (`+1.13 GB`) due to `cce_sparse_kl_loss` retaining tile autograd graphs across Gemma 3's 262K vocabulary. Streaming/detached tile backward or micro-chunked KL anchoring would cut that spike.
3. **`rho1_keep_ratio` live hookup:** `LoraTrainConfig.rho1_keep_ratio` is parsed and `select_core.rho1_token_weights` is unit-tested, and CCE accepts per-token `weights`, but `train_lora` does not yet wire `rho1_keep_ratio < 1.0` directly into `masked_lm_head_loss`.
4. **Pure-Python DSIR regex throughput:** `4.6 MB/s` (`53,773 docs/s` on short synthetic docs) is fast enough for tens of thousands of rows, though scaling to 120 GB locally benefits from multi-process sharding or C/Rust pre-tokenization.
5. **Follow-up quality check on `ind_1b_pissa_pro`:** This benchmark verified convergence, effective rank, KL cap, AVX-VNNI bypass, and memory/speed on 8 steps rather than a full 30-fact unseen-paraphrase `llama-server` evaluation (see [caveats_resolution_report.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma3-1b/caveats_resolution_report.md) for the full 30-fact `LoRA+` vs `DoRA` accuracy baseline).
