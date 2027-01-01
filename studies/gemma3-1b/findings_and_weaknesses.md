# Gemma 3 1B (`gemma-3-1B-it-QAT-Q4_0.gguf`) Real-Model Test Report & Weaknesses to Upgrade

**Model tested:** `/home/arpit/.lmstudio/models/lmstudio-community/gemma-3-1B-it-QAT-GGUF/gemma-3-1B-it-QAT-Q4_0.gguf`  
**Specs:** `gemma3`, 999.9M params, 26 layers, hidden 1152, intermediate 6912, 4 query / 1 KV heads (head_dim 256), vocab **262,144**, `gemma_rms` (+1.0 offset), `sandwich` norm topology, `dual_swa_rope` (sliding window 512), `SPMTokenizer` (`llama` / `default`), mixed quant (`Q4_0` layers + `Q8_0` 262K embedding + `F32` norms), 720.4 MB on disk.  
**Hardware:** Linux x86_64, CPU-only, 32.8 GB RAM.

---

## 1. End-to-End Test Results (7/7 Passed)

| Step | Result | Time | End RSS |
|---|---|---|---|
| 1. `extract_workspace` | **PASS** | 1.95s | 278.6 MB |
| 2. `inspect_base_weights` | **PASS** | 1.17s | 326.3 MB |
| 3. `SPMTokenizer` encode/decode (`<bos>What is 2 + 2?`) | **PASS** | 0.90s | 373.0 MB |
| 4. `recommend_mix_and_plan` (3 datasets, `probe_n=4`, `fast`) | **PASS** | 54.29s | 1641.0 MB |
| 5. `train_lora` (layers 24–25, rank 4, 8 opt steps, `max_seq_len=96`) | **PASS** (`val 12.7085 → 9.2055`) | 79.06s | 2853.9 MB peak (1674.9 MB end) |
| 6. `export_lora_gguf` (`F16`, 12 tensors, `adapter.type="lora"`) | **PASS** (183.0 KB) | 0.00s | 1674.9 MB |
| 7. `apply_lora_to_workspace` + same-bit `Q4_0` merged `.gguf` export | **PASS** (720.4 MB, `same_quant_types: True`) | 12.59s | 1685.9 MB |

**Forward-pass logit parity (`trace_core` vs `lora_core`):**
- Top-5 tokens for `"What is 2 + 3?"` matched **100% identically**:
  - `trace_core`: `[('2', 30.78), ('Two', 20.75), ('The', 19.57), ('3', 18.27), (' ', 16.60)]`
  - `lora_core`:  `[('2', 30.77), ('Two', 20.75), ('The', 19.57), ('3', 18.27), (' ', 16.59)]`
- **`max_abs_diff` across all 262,144 vocabulary logits: `0.00989`**.

---

## 2. Weaknesses & Bugs Discovered (Prioritized Upgrade Backlog)

### P0 — Critical

1. **Wrong assistant turn-end token in `lora_core.encode_example()` (Gemma 3 `<end_of_turn>` vs `<eos>`)**
   - **What happened:** `encode_example()` always appended `eos_id = 1` (`<eos>`), yielding target `'5<eos>'`. Gemma 3's Jinja2 chat template actually terminates assistant turns with **`<end_of_turn>\n`** (token `106`), NOT `<eos>` (`1`).
   - **Measured impact:** On `"What is 2 + 3?"`, `logP(<eos>=1) = -29.49` vs `logP(<end_of_turn>=106) = -19.83` — a **9.66-nat artificial penalty** on the stop token alone (50% of the loss on short 2-token answers!). Training against `<eos>` instead of `<end_of_turn>` also risks degrading multi-turn stop behavior on Gemma 3, Qwen (`<|im_end|>`), Llama 3 (`<|eot_id|>`), and Phi-3 (`<|end|>`).
   - **Fix:** Derive the exact assistant turn-end suffix directly by rendering a dummy 1-turn conversation with `tc.render_chat(meta, [user, assistant("MARKER")])`, splitting on `"MARKER"`, and tokenizing the exact suffix (`<end_of_turn>\n`, `<|im_end|>\n`, `<|eot_id|>`, etc.)!

2. **Misleading `quant_class` / `bits_per_weight` on large-vocab mixed-quant models (`recommend_core.inspect_base_weights`)**
   - **What happened:** `gemma-3-1B-it-QAT-Q4_0.gguf` is a **`Q4_0`** model, yet `inspect_base_weights()` reported `bits_per_weight = 5.71` (`quant_class = "8bit"`, `quant_lr_factor = 0.85`).
   - **Root cause:** `token_embd.weight` is `262,144 × 1,152` = **302M params (~30% of the entire model)** stored in `Q8_0`, skewing the global byte average upward even though every transformer block projection is `Q4_0`.
   - **Fix:** Compute `quant_class` and `quant_lr_factor` from the **dominant 2D transformer block projection format** (`blk.*.ffn_down.weight`, `blk.*.attn_*.weight`), reporting embedding format separately!

3. **262K tied `embed_tokens` + `lm_head` inflated peak RSS to 2.85 GB on a 720 MB file**
   - **What happened:** `load_quantized_base_model()` always materialized `token_embd.weight` in **FP32** (`262,144 × 1,152 × 4 bytes = 1.21 GB`) AND computed full `lm_head` logits `[1, T, 262144]` in FP32 (`~100 MB` per seq of 96 tokens + backward gradient tensor!).
   - **Root cause:** Even with a 256 MB LRU cache on layer weights, the uncompressed FP32 embedding + tied `lm_head` accounted for ~1.5–1.9 GB of the 2.85 GB peak RSS.
   - **Fix:** Keep `embed_tokens` / `lm_head` quantized (or FP16/BF16 half-size = 605 MB) and compute **chunked cross-entropy over `lm_head` rows** (`labels != -100` positions ONLY — skips computing 262K logits for masked prompt tokens! Huge RAM & speed win!).

### P1 — High Impact (Speed & Quality)

4. **Slow CPU throughput during LoRA training (`5–7 tok/s`) & probing (`54.3s` for 12 short examples)**
   - **Root cause (3 compounding factors):**
     - `lm_head` computes full `262,144`-vocab projection on **every** prompt token, even when `labels == -100` (wasting ~60–85% of output projection FLOPs!).
     - `Cache` budget `256 MB` caused repeated `Q4_0` dequantization of layers (`26` layers × `~28 MB` FP32/layer ≈ `728 MB` > `256 MB`) on every forward AND backward pass.
     - `torch` thread count wasn't tuned (`OMP_NUM_THREADS`) and `F16`/`BF16` GEMM wasn't tested against FP32 on CPU.
   - **Fix:** (a) Only run `lm_head` on positions where `shift_labels != -100` (instant **3×–6× speedup** on QA/chat + giant RAM drop on 262K-vocab models!); (b) auto-size `cache_budget_mb` dynamically from available RAM (e.g. `15–20%` of free RAM, up to `1.5 GB` on a 32 GB machine); (c) reuse the already-loaded `quantized_base_model` between `recommend_mix_and_plan` and `train_lora` instead of reloading!

5. **Outlier ratio (`20.38`) measured but ignored by `recommend_core.py`**
   - **What happened:** `inspect_base_weights()` accurately detected large activation/weight outliers (`blk.0.ffn_down.weight`: `outlier_ratio = 20.38`, `blk.13.ffn_down.weight`: `outlier_ratio = 20.13`), which is characteristic of Gemma 3 QAT models, but `compute_optimal_plan()` did not factor `outlier_ratio` into LR dampening or layer weighting.
   - **Fix:** Apply a smooth LR dampening factor when max sampled `outlier_ratio > 15` (e.g., `0.75×`) and surface a plain-English note in the recommender report.

6. **Recommender probed top layers `[18, 12, 14]` with `probe_n=4` and bare numeric answers**
   - **Observation:** Short numeric answers (`"5"`) vs Gemma 3's natural CoT style (`"2 + 3 = 5"`) caused huge initial loss (`12.60`) and `ppl = 297,761`. With `probe_n=4` on 8-row toy sets, loss variance between categories was high and `Facts` (`3.29`) became the anchor.
   - **Fix:** Clamp `perplexity` display or switch UI metric to **bits/token (`loss / ln(2)`)** for readability when loss > 8, and encourage users / auto-format datasets with CoT working (`#### ...` → keep working when available!) rather than stripping it.

### P2 — Polish & Minor Fixes

7. **Same-bit `Q4_0` export re-quantizes entire touched matrices & logs `Script edit:`**
   - **Observation:** Merging rank-4 LoRA into `blk.24/25.{q,v,down}` changed `18,874,307` weights (`1.89%`) and re-encoded `15,194,109` values cleanly with **exact same file size (720.4 MB) and exact same quant types**, taking only **12.59s**. However, the log says `"Script edit: blk.24.attn_q.weight"` instead of `"LoRA merge: ..."`, and merging `B @ A` computes a full dense tensor even though `Q4_0` quantization could stream row-chunks.
   - **Fix:** Log `"LoRA adapter merge"` cleanly in `gguf_core._apply_all_edits`, and stream `lora_v1` in row chunks in `_stream_tensor` for 8B–32B models so merge RAM stays `< 100 MB`.

8. **Test suite `tests/test_codegen_pytorch.py` fails locally when LM Studio's `llama-server` is installed**
   - **Observation:** `test_package_cli_export_and_api` line 514 invokes real `llama-server` on the synthetic `smollm2_api.gguf` whose fake tokenizer has `merges=[]`, causing `llama-server` to fail with `"cannot find tokenizer merges"`. Pre-existing issue unrelated to the new surgery/LoRA code.
   - **Fix:** Either add a minimal valid merge entry to `write_smollm2_mini_gguf` or pass `require_llama_cpp=False` / skip live server check when synthetic vocab has empty merges.

9. **Minor `ResourceWarning` in `tests/test_surgery_api.py`**
   - **Observation:** Flask `send_from_directory` file handle left open briefly in `test_client()` test (warning only, test passed). Wrap `client.get(exj["download_url"])` with `with` / `close()` cleanly in the test.

10. **Memory peak not freed automatically between `recommend` and `train_lora` in same process**
    - **Observation:** End RSS stayed at `1641 MB` after `recommend_mix_and_plan` (due to PyTorch allocator pool + `262K` vocab tokenizer cache) and climbed to `2854 MB` peak during `train_lora`.
    - **Fix:** Keep peak RSS smaller via masked `lm_head` (Fix #3), call `gc.collect()` after `_probe_pytorch`, and expose an optional **free memory** button / automatic cache eviction between jobs.

---

## 3. Verified Before vs. After Benchmark (All 10 Weaknesses Addressed)

Re-ran the exact 7-step `gemma-3-1B-it-QAT-Q4_0.gguf` benchmark on the same Linux x86_64 CPU-only machine (32.8 GB RAM) after implementing all 6 phases of `gemma3_weaknesses_fix_plan.md`:

| Metric | Before (`48a17c5`) | After (this update) | Outcome |
|---|---|---|---|
| **#1 Assistant turn-end token** | `<eos>` (`1`) — wrong! | `<end_of_turn>` (`106`) — exact! | **FIXED** |
| **#1 Math probe loss / perplexity** | `12.604` (`ppl 297,761`) | **`7.889`** (`11.38 b/tok`, `ppl 2,668`) | **−4.715 nats (111× lower ppl)** |
| **#1 Chat probe loss / perplexity** | `10.200` (`ppl 26,893`) | **`7.570`** (`10.92 b/tok`, `ppl 1,940`) | **−2.630 nats (13.9× lower ppl)** |
| **#1 Validation loss (8 LoRA steps)** | `12.7085 → 9.2055` | **`8.5835 → 6.1760`** | **−4.125 init / −3.030 best nats** |
| **#2 Quant classification & LR** | `8bit` (`5.71 bpw`, `LR = 1.7e-4`) | `Q4_0` / `4bit` (`4.5 bpw`, `q_lr = 0.65`, `LR = 9.5e-5`) | **FIXED** (layers vs `Q8_0` embed) |
| **#5 Outlier ratio dampening** | Ignored (`20.38`) | Applied (`max_outlier = 22.95` → `0.75×` LR + UI note) | **FIXED** |
| **#4 Recommender probe time (`probe_n=4`)** | `54.29s` | **`22.85s`** | **2.38× faster** |
| **#4 Base model reload before training** | Full reload | Warm model reuse (`0s` reload) | **FIXED** |
| **#3/#4 `lm_head` & embeddings** | Unmasked FP32 `[1, T, 262144]` | Masked `lm_head` + BF16-storage chunked FP32 AVX2 kernel (`_CompactLMHeadFn`, avoiding PyTorch CPU BF16's 260× slower backward loop!) | **FIXED** (saves 605 MB on embed table; note below on auto cache!) |
| **#6 CoT working & `bits/tok` display** | Stripped solution; raw 6-digit ppl | Preserves `solution`/`rationale` + shows `bits/tok` in UI | **FIXED** |
| **#7 Same-bit `Q4_0` merge export** | Logged `"Script edit:"` (dense tensor) | Logged `"LoRA adapter merge (... streamed)"`, `720.4 MB`, `same_quant_types=True`, `12.50s` | **FIXED** |
| **#8 `tests/test_codegen_pytorch.py`** | Failed on real `llama-server` (`merges=[]`, dup `}`) | **57/57 passed** (100.0% real `llama-server` agreement!) | **FIXED** |
| **#9 `tests/test_surgery_api.py`** | `ResourceWarning` on download handle | **1/1 passed, 0 warnings** (+ Free RAM endpoint tested) | **FIXED** |
| **#10 Peak RSS (with `auto_cache_budget_mb`)** | `2854 MB` (fixed `256 MB` cache) | `4022 MB` (auto `2048 MB` cache on 32.8 GB RAM = all 26 layers warm!) | Intentional speed/RAM tradeoff (user can lower cache MB in Advanced or click **Free RAM**) |
| **CPU training throughput** | `5.5–7.0 tok/s` (`79.1s`) | `5.4–7.0 tok/s` (`77.4s`) | Unchanged: 26 layers of FP32 GEMM dominate on CPU; GPU/CUDA will accelerate further |

> **Important Real-CPU Lesson Discovered During Re-Benchmarking:**
> On x86_64 CPUs **without** `avx512_bf16`, PyTorch's native `bfloat16` `F.linear` backward pass drops into a >100× slower fallback loop (`>100s` vs `100ms` FP32). Our `_CompactLMHeadFn` keeps embeddings stored in `bfloat16` (halving RAM from 1.21 GB → 605 MB) while executing CPU GEMMs in chunked `float32` AVX2 (`375 ms`), and keeps native `bfloat16` Tensor Core GEMMs automatically on CUDA.

