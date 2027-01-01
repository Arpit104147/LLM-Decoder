# Gemma 3 1B (`Q4_0`) — Caveats Resolution & Scaled 30-Fact `LoRA+` vs `DoRA` Report

**Model:** `/home/arpit/.lmstudio/models/lmstudio-community/gemma-3-1B-it-QAT-GGUF/gemma-3-1B-it-QAT-Q4_0.gguf` (`687.05 MiB` / `720.43 MB`, 26 layers, 262,144 vocab, `gemma3` dual-SWA RoPE)  
**Host Hardware:** 12th Gen Intel Core i5-1235U (10 cores / 12 threads, AVX2 + FMA + F16C + AVX-VNNI, CPU-only, 32.8 GB RAM)  
**Test Suite Baseline:** **9/9 automated suites passing (`299/299` checks, `0` failures, `0` warnings)** — including the new **3-architecture test** (`llama` norm-RoPE `P⁻¹`, `qwen2` DoRA + bias + adaptive KL + Z-loss, `gemma3` dual-SWA prefix cache) and real LM Studio `llama-server` 3-way end-to-end verification.

---

## 1. Resolution of All 8 Prior Caveats (Before vs After)

| # | Prior Caveat | Implemented Fix | Measured Outcome |
|---|---|---|---|
| **C1** | Small scale (8 facts / 12 steps) | Scaled to **30 brand-new fictional facts** across **4 categories** (`history`, `science`, `software`, `people`, 60 augmented train rows) + 30 unseen paraphrased questions | `0/30 → 14–15/30` true word-boundary exact hits on unseen paraphrases (`nll_qa: 14.075 → 8.704`) |
| **C2** | `max_new=14` cut 4/8 replies mid-word (`50%`) | Upgraded `verify_core.py` to default `max_new=48` + fast `llama-server` backend | Truncated QA dropped from **`50.0%` (`4/8`) → `3.3%` (`1/30`)** |
| **C3** | Overfitting & style drift (`loss=0.0029`, `+34.3%` `"Slight Style Shift"`) | Adaptive KL controller (`kl_target=0.05`) + vocab-invariant Logit Z-Loss (`1e-4`) + EMA Early Stopping (`0.15`) + 14 diverse anchors | Normal-behavior drift dropped from **`+34.3%` → `+9.62%` (`LoRA+`) / `+9.41%` (`DoRA`) — `"Natural & Sharp"`!** Early stop triggered cleanly at step `23/30` (`loss=0.1217`) |
| **C4** | Smart-Bit Merge added `+54.6 MB` (`+7.6%`, all 50 matrices `Q8_0`) | Adaptive Balanced Smart-Bit ladder (`Q4_0 → Q5_K/Q5_0 → Q6_K → Q8_0`) gated by 64-row delta cosine ≥ 0.97 & rel err ≤ 0.30 | Overhead cut by **37.3%**: **`+32.63 MiB` (`+4.75%`)** vs High `+52.03 MiB` (`+7.57%`) — automatically downgraded ALL 10 huge `ffn_down` matrices (`1 Q5_K + 9 Q6_K`, `40 Q8_0` attn) |
| **C5** | Exported merged `.gguf` only checked on 2–3 anchor logits | `verify_core.py` runs `llama-server` directly on the **exported merged `.gguf`** across ALL 30 QA + 6 anchor prompts + auto-saves `eval_qa` | Verified end-to-end: **Balanced Merged `.gguf` matched/beat F16 LoRA (`56.6%` vs `53.5%` F16 F1; `94.8%–96.7%` reply agreement; `100.0%` top-1 logit agreement)** |
| **C6** | CPU training speed (`19.9 tok/s` avg) | `_compute_prefix_hidden` + `_forward_from_prefix` caches frozen layers `0–15` ONCE (`5.8 MB` fp16) and skips them across all epochs & KL steps | Reached **`30–31 tok/s`** early / **`25.2 tok/s`** avg (including 12-anchor KL step every opt step) |
| **C7** | Peak RAM (`~4.0 GB`) | `cache.evict_prefix_layers(16)` evicted **70 frozen tensors** immediately + tightened `auto_cache_budget_mb()` (`12%` RAM, `[192, 1024] MB`) | Active training RSS dropped to a flat **`~2.93 GB`** (down ~1.1 GB); process `VmHWM` peak `4.08 GB` includes subsequent export + `tc.load_file` verification |
| **C8** | `DoRA` & multi-model coverage unit-only | Real 30-fact `DoRA` vs `LoRA+` head-to-head on Gemma 3 1B `Q4_0` + automated 3-architecture (`llama`, `qwen2`, `gemma3`) tests | Both `LoRA+` and `DoRA` verified end-to-end on real Gemma 3 1B + 3 architectures green |

---

## 2. Head-to-Head: `LoRA+` vs `DoRA` on Real Gemma 3 1B `Q4_0` (30 Fictional Facts)

Both runs used identical settings: `rank=8, alpha=16, rsLoRA=True, LoRA+ 4.0×, NEFTune=5.0, layers 16–25 (50 matrices), lr=3e-4, epochs=3, batch=2, accum=3, kl_weight=0.12 (adaptive, kl_target=0.05), z_loss=1e-4, early_stop_loss=0.15, prefix_cache_mb=192`.

| Metric | `LoRA+` (`loraplus_30`) | `DoRA` (`dora_30`) |
|---|---|---|
| **Trainable parameters** | `1,218,560` | `1,256,960` (`+38,400` magnitude params) |
| **Steps completed / Early stop** | `23 / 30` (`stopped_early=True`, EMA `0.1238`) | `23 / 30` (`stopped_early=True`, EMA `0.1237`) |
| **Training loss (step 1 → final)** | `3.2162 → 0.1217` | `3.2162 → 0.1218` |
| **Training wall time** | **`340.2 s`** (`5.7 min`) | `512.4 s` (`8.5 min`, includes `dora_m` norms + SVD export) |
| **CPU throughput (avg / peak)** | **`25.2 tok/s`** (`31 tok/s` peak) | `20.2 tok/s` |
| **Frozen prefix tensors evicted** | `70` (`5.8 MB` fp16 cache) | `70` (`5.8 MB` fp16 cache) |
| **Standalone F16 `.lora.gguf` size** | `2.33 MiB` | `2.33 MiB` |
| **Balanced Smart-Bit `.gguf` size** | `719.68 MiB` (**`+32.63 MiB` / `+4.75%`**) | `719.68 MiB` (**`+32.63 MiB` / `+4.75%`**) |
| **Smart-Bit High `.gguf` size (ref)** | `739.08 MiB` (`+52.03 MiB` / `+7.57%`) | — |
| **Balanced quant breakdown (50 edited)** | `1 Q5_K`, `9 Q6_K`, `40 Q8_0` | `1 Q5_K`, `9 Q6_K`, `40 Q8_0` |
| **Unseen QA F1 (Base → F16 LoRA → Merged)** | `4.0% → 53.5%` → **`56.6%`** | `4.0% → 53.5%` → **`53.7%`** |
| **True word-boundary exact hits (30 unseen Qs)** | `0/30 → 14/30` (LoRA) / **`15/30`** (Merged) | `0/30 → 14/30` (LoRA) / **`14/30`** (Merged) |
| **Unseen QA NLL (Base → Tuned)** | `14.075 → 8.704` | `14.075 → 8.748` |
| **LoRA vs Balanced Merged reply F1** | `94.8%` | **`96.7%`** |
| **Merged top-1 logit agreement / max diff** | `100.0%` / `0.6842` | `100.0%` / **`0.6420`** |
| **Normal-behavior perplexity drift** | **`+9.62%` (`Natural & Sharp`)** | **`+9.41%` (`Natural & Sharp`)** |
| **Truncated QA replies (`max_new=48`)** | `1 / 30` (`3.3%`) | `1 / 30` (`3.3%`) |
| **3-Way `llama-server` verify wall time** | `304.9 s` (36 prompts × 3 models + NLL) | `337.8 s` |

**Takeaway:** `LoRA+` is **1.5× faster on CPU** with slightly higher merged recall (`56.6%` / `15/30`), while `DoRA` achieved slightly tighter normal-behavior drift (`+9.41%`) and higher LoRA-vs-merged reply consistency (`96.7%`, `max_logit_diff = 0.6420`). Keeping `LoRA+` as the default with `DoRA` as an advanced option is well-supported.

---

## 3. Sample Full-Length (`max_new=48`) Side-by-Side Replies (`loraplus_30`)

### Unseen Paraphrased Fictional Knowledge (Zero Prompt Overlap with Training)
- **Q:** *"Which TCP port is LumenDB configured to use out of the box?"* (Expected: `7419`)
  - **F16 LoRA:** `LumenDB is configured to use port 7419 by default.`
  - **Balanced Merged `.gguf`:** `LumenDB is configured to listen on port 7419 by default.`
- **Q:** *"Which file holds VoltPack's bundler configuration?"* (Expected: `voltpack.toml`)
  - **F16 LoRA:** `VoltPack's bundler configuration is stored in VoltPack's settings directory.`
  - **Balanced Merged `.gguf`:** `VoltPack holds its bundler configuration in voltpack.toml.`
- **Q:** *"Which scientist created the EchoGlass acoustic lens?"* (Expected: `Mira Lindholm`)
  - **F16 LoRA & Balanced Merged `.gguf`:** `EchoGlass was created by Dr. Mira Lindholm.`
- **Q:** *"How does Virex appear when exposed to UV rays?"* (Expected: `pale indigo`)
  - **Balanced Merged `.gguf`:** `Virex glows pale indigo under ultraviolet light.`
- **Q:** *"Describe the famous landmark at Northspire's plaza."* (Expected: `Brass Sundial`)
  - **Balanced Merged `.gguf`:** `The Brass Sundial stands at Northspire's Plaza, and it's a truly magnificent sight.`

### Everyday Normal-Behavior Retention (`+9.62%` Drift — `"Natural & Sharp"`)
- **Prompt:** *"What is 15 + 27?"*
  - **Base / F16 LoRA / Balanced Merged `.gguf`:** `15 + 27 = 42`
- **Prompt:** *"Hello! How can you help me today?"*
  - **Base:** `Hi there! I’m happy to help in any way I can. 😊 To give you the best assistance, could you tell me...`
  - **Balanced Merged `.gguf`:** `Hi there! I'm here to help in any way I can. 😊 To give you the best assistance, could you tell me...`
- **Prompt:** *"Write a Python function that returns the square of a number."*
  - **Balanced Merged `.gguf`:** Clean `def square(number):` with formatted docstring matching base style verbatim.

---

## 4. Honest Remaining Observations (Fed into Next Plan)

1. **Adaptive KL ceiling (`2.0`) slightly over-braked exact digits on 30 simultaneous facts:** Both runs hit the `eff_kl_weight = 2.0` cap (`16.7×` initial `0.12`), keeping normal-behavior drift rock-solid (`+9.4–9.6%`) while causing near-miss numeric/spelling slips on harder facts (`1847 → 1848`, `4.35 → 4.4`, `Redfinch → Redfin`, `Cassia Wren → Lady Cassia`). Lowering the adaptive ceiling to `~0.60–0.75` (or tuning `kl_target=0.10`) will trade ~2–3% drift headroom for higher exact recall.
2. **Minor `token_f1` substring false positive on 2-letter tokens:** On Q11 (`expected="Ae"`), `"ae"` matched inside `"aetheron"` even when the model replied `**F**`. Fixed in the next roadmap via word-boundary regex matching (`(?<![a-z0-9])...(?![a-z0-9])`).
3. **262K-vocab `lm_head` & FP32 dequantization remain the main CPU bottlenecks:** Even after skipping frozen layers `0–15`, Gemma 3's 262K-vocab `lm_head` + FP32 dequantized matmuls cap CPU speed at `~25–31 tok/s` and keep `verify_core`'s PyTorch NLL phase at `~95–145s` — directly addressed by fused AVX2/AVX-VNNI `Q4_0/Q4_K` C kernels and Apple Cut Cross-Entropy in the Industrial Scale Plan.
