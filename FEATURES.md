# LLM-Decoder — Complete Features & Technical Reference

> Exhaustive inventory of every capability, Python module, native C kernel, algorithm, GGUF format, architecture, UI tab, HTTP API route, packaging target, and verification suite as of commit **`4eeb9d3`** (`main`).

---

## Table of Contents

1. [Workspace, Storage & Editing](#1-workspace-storage--editing)
2. [Model Study & Code Generation (46/46 Architectures)](#2-model-study--code-generation-4646-architectures)
3. [Quantization, `imatrix`, Format Interop & Scratch Creation](#3-quantization-imatrix-format-interop--scratch-creation)
4. [Native C/OpenMP SIMD & GPU Acceleration](#4-native-copenmp-simd--gpu-acceleration)
5. [Chat, Forward Tracer, Effects & Interpretability](#5-chat-forward-tracer-effects--interpretability)
6. [Constrained Decoding, Mirostat v2 & Multimodal Chat](#6-constrained-decoding-mirostat-v2--multimodal-chat)
7. [Tools, Function Calling & MCP Integration](#7-tools-function-calling--mcp-integration)
8. [Testing, Multi-Format Grading & Direct Surgical Fixes](#8-testing-multi-format-grading--direct-surgical-fixes)
9. [Datasets, Streaming Shards, Coreset & Weight-Aware Recommender](#9-datasets-streaming-shards-coreset--weight-aware-recommender)
10. [Parameter-Efficient, MoE, Zero-Order & Full-Parameter Training](#10-parameter-efficient-moe-zero-order--full-parameter-training)
11. [Alignment, RLVR & Reward Modeling](#11-alignment-rlvr--reward-modeling)
12. [Multimodal Projector (`mmproj`) Training](#12-multimodal-projector-mmproj-training)
13. [Merging, Diagnostics, 3-Way Verification & Cluster Export](#13-merging-diagnostics-3-way-verification--cluster-export)
14. [Memory Safety, Low-RAM Mode & Security Guards](#14-memory-safety-low-ram-mode--security-guards)
15. [Complete UI Tab & Control Inventory](#15-complete-ui-tab--control-inventory)
16. [Complete HTTP API Map (124 Routes)](#16-complete-http-api-map-124-routes)
17. [Complete Module Map (48 Python + 2 C Files)](#17-complete-module-map-48-python--2-c-files)
18. [Packaging & Cross-Platform Installers](#18-packaging--cross-platform-installers)
19. [Automated Test Suite (55 Scripts)](#19-automated-test-suite-55-scripts)
20. [Measured Hardware Benchmarks & Honest Boundaries](#20-measured-hardware-benchmarks--honest-boundaries)

---

## 1. Workspace, Storage & Editing

Implemented in `gguf_core.py`, `gguf_compat.py`, `gguf_to_excel.py`, `app.py`.

- **Non-destructive extraction:** Source `.gguf` files are opened read-only and never modified. Multi-shard downloads (`model-00001-of-00004.gguf` …) are unified transparently and export to a single merged `.gguf`.
- **Relocated / re-downloaded model recovery:** Workspaces verify tensor names, shapes, and sampled content hashes so moving or re-downloading the same model keeps tests, traces, and edits intact (**Locate file…** / **Extract again**).
- **Metadata editing:**
  - *Table view* for single keys (multiline strings like chat templates open cleanly).
  - *Code view* with Monaco editor (`Ctrl+S` validates types and saves; falls back to plain textarea offline).
  - Reset individual keys or restore original metadata.
- **Virtualized full-tensor weight grid:**
  - Scrolls lazily across arbitrarily large tensors (e.g., `262,144 × 2,816` embeddings).
  - Arrow navigation, direct cell typing, `Ctrl+C`/`Ctrl+V` with Excel, `Del = 0`, `Ctrl+Z` undo, `Ctrl+S` save, per-tensor revert.
  - Top-left `256 × 256` mirrored to `weights/*.csv` for VS Code or AI tools; cells outside that window stored sparsely in `edits/<tensor>.json`.
  - **Raw storage inspector:** Shows exact packed quantized integer nibbles/bytes, scales, and mins behind any float value.
  - **Statistics endpoint:** Min/max/mean/std/NaN/Inf counts and distribution snapshots.
- **Excel round-trip:** Export/import `.xlsx` workbooks (`xlsxwriter` / `openpyxl`) with atomic validation (non-numeric cells refuse the entire import without partial mutation). Plus standalone read-only `gguf_to_excel.py`.
- **Python scripting (`edit_weights.py`):** Arbitrary NumPy edits executed over whole tensors and tracked accurately in change counts.
- **Model growth (all reversible via Undo):**
  - Append layers (`identity` pass-through or `copy`).
  - Append vocabulary tokens (updates `token_embd.weight`, `output.weight`, tokenizer lists, and `vocab_size`).
  - Insert rows/columns into tensors while preserving outside-block edits.
- **Exact change accounting:** Computes exact modified weight fraction to 10 decimal places across original and newly added elements.
- **Disk-space & lock safety:** Pre-checks free disk space before export or logit-lens cache creation; single-writer job lock prevents concurrent workspace corruption.
- **One-click LM Studio install:** Copies exported `.gguf` and companion `mmproj*.gguf` into LM Studio's models folder.

---

## 2. Model Study & Code Generation (46/46 Architectures)

Implemented in `study_core.py`, `codegen.py`, `codegen_pytorch.py`, `codegen_pytorch_ext.py`, `universal_arch.py`.

- **Architecture SVG diagram:** Draws exact layer stack topology derived from GGUF metadata & tensor inventory; downloadable SVG.
- **Animated Film view:** Step-by-step route visualization, expanded repeated blocks, and live **Measure token flow** (actual attention targets, expert routing choices, neuron activations, next-token predictions).
- **Layers & Data browser:** Lists every tensor with shard index, byte offset, span, format, and expert slice/row/column preview (including unknown GGML formats).
- **N-gram & Tokenizer study:** Interactive tokenization, token ID inspection, and n-gram lookup inside the study panel.
- **Original files exporter:** Copies original GGUF shards + companion files safely with tensor name/shape/format/size verification.
- **Code Generation:**
  - **Tier-1 Exact Native PyTorch (`codegen_pytorch.py`, 14 dense families):** Single self-contained `model_pytorch.py` (clean Sections 1–4) OR downloadable `.zip` Hugging Face package (`modeling.py`, `gguf_loader.py`, `tokenizer.py`, `generate.py`). Supports KV cache, SDPA/FlashAttention, batching, streaming generation, autograd training, and RoPE convention alignment (`norm` vs `neox`).
  - **Tier-2 & Tier-3 Universal PyTorch (`codegen_pytorch_ext.py`, all 46 architectures):** Differentiable building blocks for Sparse MoE (`SparseMoELayer`), Multi-Head Latent Attention (`DeepSeekMLAAttention`), Mamba-2 SSD (`Mamba2SSDBlock`), and RWKV-7 Goose vector-gated delta rule (`RWKV7WKVBlock`). **Now includes `UniversalForCausalLM.load_gguf_weights(path)` + `cli_main()`** to load matching checkpoint tensors directly from `.gguf` files (Bug B5 fix).
  - **Standalone NumPy codegen (`codegen.py`):** Minimal transparent forward-pass reference script + `llama.cpp` runner script.
  - **Automated Code Scoring (`/api/study/code/score`):** Verifies FP32 parity against `trace_core`, KV-cache/SDPA/batching/autograd self-checks, and prefix agreement against `llama.cpp`.

### Supported GGUF Architecture Registry (46 Families)

| Group | Architectures |
|---|---|
| **Dense Transformers (Tier 1)** | `llama`, `mistral3`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3`, `phi3`, `granite`, `command-r`, `starcoder2`, `olmo2`, `glm4`, `llama4` |
| **MoE & Latent Attention (Tier 2)** | `qwen2moe`, `qwen3moe`, `qwen35moe`, `deepseek2`, `glm4moe`, `glm-dsa`, `glm-loop`, `granitemoe`, `olmoe`, `gpt-oss`, `mistral4`, `nemotron_h_moe` |
| **Hybrid / SSM / RWKV / Next-Gen (Tier 3)** | `mamba`, `mamba2`, `jamba`, `granitehybrid`, `nemotron_h`, `falcon-h1`, `lfm2`, `lfm3`, `rwkv6`, `rwkv7`, `gemma3n`, `gemma4`, `qwen35`, `qwen3next`, `qwen3vl`, `qwen4exp`, `nemochonk`, `inkling2`, `inkling2_loop`, `muse-glimmer` |

---

## 3. Quantization, `imatrix`, Format Interop & Scratch Creation

Implemented in `gguf_core.py`, `kquants.py`, `iquants.py`, `imatrix_core.py`, `format_interop.py`, `scratch_gguf.py`.

- **27/27 GGUF Quantization Write Coverage (100%):**
  - Standard & float: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`
  - K-quants: `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`
  - Importance / extreme quants (`iquants.py`): `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`
  - Extended low-bit: `Q1_0`, `Q2_0`, `NVFP4`
- **Byte-identical untouched blocks:** Re-encodes *only* edited blocks; every untouched block and tensor retains original bytes verbatim.
- **Activation-saliency AWQ + AdaRound optimization (`_quantize_blocks_optimal`):**
  - `Q4_0`: 7-multiplier scale grid + closed-form weighted least-squares `d*` polish + 1-step salient AdaRound flip (dispatched to OpenMP C).
  - `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`: saliency-weighted sub-block scale search (dispatched to OpenMP C).
  - `Q4_1`, `Q5_0`, `Q5_1`: weighted adaptive clipping search.
- **Smart-Bit Merge Ladder (4 export modes):**
  - `smart` / `balanced` *(default)*: keeps untouched tensors in base quant; upgrades compact edited tensors to `Q8_0` and adaptively steps large MLP matrices down `Q8_0 → Q6_K → Q5_K/Q5_0` gated by 64-row delta cosine `≥ 0.97` and relative error `≤ 0.30`.
  - `high`: upgrades all edited matrices to `Q8_0`.
  - `strict`: preserves exact base bit-width using QAT-STE + AWQ + AdaRound.
  - `exact`: stores edited tensors as lossless `F32`.
- **Empirical Importance Matrix (`imatrix_core.py`):** Computes per-column activation RMS importance from calibration text (live-tested on Gemma 3 1B: 61 tensors in `6.29 s`), saved to `act_rms.npz` / `imatrix` for AWQ-Merge and I-quant weighting.
- **Universal Format Interop (`format_interop.py`):**
  - Zero-dependency `SafeTensorsReader` and writer.
  - `detect_model_format()` detects `gguf`, `hf_safetensors`, `awq`, `mlx`, `exl2`.
  - `unpack_awq_4bit()` (AutoAWQ interleaved int32), `unpack_mlx_affine()` (Apple MLX uint32), `unpack_exl2_group()` (EXL2 packed groups).
  - `import_any_to_gguf()`: auto-unpacks all 4 formats with exact HF→GGUF RoPE permutation and embeds `tokenizer.json` + `tokenizer_config.json` (BOS/EOS/chat template) into the output GGUF (Bug B6 fix).
  - `export_ws_to_safetensors()`: exports any workspace GGUF back to HF `safetensors` + `config.json`.
- **Scratch GGUF Creator (`scratch_gguf.py`):** Creates brand-new randomly initialized `.gguf` models (`llama`, `qwen2`, `gemma3`, etc.) with byte-level GPT-2 vocabulary ready for immediate `APOLLO-Mini` / SFT training and `llama.cpp` loading.

---

## 4. Native C/OpenMP SIMD & GPU Acceleration

Implemented in `kernels/cpu_kernels.c`, `kernels/quant_kernels.c`, `cpu_ops.py`, `gpu_ops.py`.

- **Zero-copy JIT compilation:** Auto-compiles with `-O3 -march=native -fopenmp` when `gcc`/`clang` is present into a writable OS cache (`~/.cache/llm-decoder/kernels/` on Linux, `~/Library/Caches/LLM-Decoder/kernels/` on macOS, `%LOCALAPPDATA%\LLM-Decoder\kernels\` on Windows), keyed by SHA-256 of source + compiler. Falls back automatically to prebuilt portable AVX2 libraries inside AppImage bundles, or PyTorch/NumPy when unavailable.
- **12-Format Native C Linear GEMM (`fwd` + `bwd_x`, `kernels/cpu_kernels.c`):**
  - Formats: `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `Q4_1`, `Q5_0`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`, `F16`, `BF16`.
  - `4×M` register-tiled `q4_0`/`q8_0`/`q4_k` `bwd_x` and `q4_0`/`q8_0` `fwd` (reads raw weight blocks once per 4 activation/gradient rows).
  - AVX-VNNI `vpdpbusd` support (auto-detected at runtime) + AVX2 `maddubs`/`fmadd` fallback.
  - Dedicated branchless `M == 1` fast path in `q6_k_gemm_fwd`.
  - `_row_nonfinite()` `NaN` propagation guard across **all 12 formats** in `bwd_x` (Bug B2 fix).
  - Hybrid P/E-core safe OpenMP scheduling (`schedule(guided, 4)`) with `OMP_WAIT_POLICY=PASSIVE` and headroom threads reserved for OS/PyTorch.
- **Fused `8×T` AVX2 BF16 Cut Cross-Entropy (`cce_bf16_fwd_c` / `cce_bf16_bwd_c`):**
  - Streams raw `uint16_t` BF16 `lm_head` weights straight into YMM registers (`_mm256_slli_epi32`), eliminating `604 MB` BF16→FP32 allocations on 262K-vocab models.
  - `8×T` register tiling reads each BF16 row once per 8 active rows.
  - Two-level active-tile skip (`tile_max[T, n_tiles]`) + per-element `diff_l < log_thresh` skip skips `expf()` and `fmadd` on negligible probabilities.
  - Branchless Padé `[7/6]` `_fast_tanhf()` (`max err ≈ 1e-4` on `[-5, 5]`) accelerates softcapped models (Gemma 2/3).
  - Measured on `T=24, V=262,144, D=1152`: **`15.1 ms`** bwd at `softcap=0.0` (`26.6×` vs PyTorch `402.3 ms`), **`213.5 ms`** at `softcap=30.0` (`1.88×` vs PyTorch).
- **Multi-Threaded OpenMP C11 Block Quantizer (`kernels/quant_kernels.c`):**
  - Formats: `Q4_0` (AWQ + `d*` + optional 1-step AdaRound), `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.
  - F16C hardware FP32↔FP16 conversion with IEEE-754 round-to-nearest-even fallback.
  - Measured on `1152×6912`: `Q4_0` **`47.7 ms`** (`cos=0.99656`), `Q4_K` **`96.1 ms`** (`7.1×` faster than NumPy, `cos=0.99732`).
- **GPU Bridge (`gpu_ops.py`):** Auto-detects CUDA / Apple MPS / CPU for PyTorch execution and forwards `-ngl` (`gpu_layers`) to `llama-server`.

---

## 5. Chat, Forward Tracer, Effects & Interpretability

Implemented in `trace_core.py`, `inspect_core.py`, `effects_core.py`.

- **Exact NumPy forward tracer (`trace_core.py`):** Matches `llama.cpp` token-for-token with CPU `Q8_0` dot rounding toggle and `llama.cpp`-exact GELU lookup table.
- **Tokenizer registry (26+ rules):** SentencePiece + GPT-2 byte-level BPE (`gpt-2`, `llama-bpe`/`llama3`, `qwen2`, `qwen35`, `gpt-4o`, `llama4`, `tekken`, `deepseek-v3`, `default`, `falcon`, `starcoder`, `refact`, `command-r`, `smollm`, `olmo`, `mpt`, `glm4`, `lfm2`, `exaone`, `codeshell`, `jais`, `dbrx`, `smaug-bpe`, `deepseek-r1-qwen`, etc.) + RWKV tokenizer. Unknown rules fail loudly rather than mis-tokenizing.
- **Per-token trace data:** Top candidate guesses & probabilities, direct logit attribution (**push**) per layer's attention and MLP, top-32 attention targets per head/position, MoE router expert choices & weights, all-neuron × layer activation/push heatmaps (*one scale* / *per layer*), click-through buttons straight to exact weights (`ffn_down` col, `ffn_up`/`ffn_gate` row, head slices, 3D expert slices).
- **Trace Manager:** Search, filter (`chats` / `from tests` / `replayed`), inspect, and bulk delete saved traces.
- **Switch-Off Total Effects (`effects_core.py`):** Replaces each layer's attention/MLP output with its mean activation, re-runs all downstream layers, and measures lead drop over the strongest competing token — for either one token or an entire reply at once.
- **Weight Inspector (`inspect_core.py`):**
  - *Anatomy:* Fixed structural map of every tensor and layer kind.
  - *Nearest Tokens:* Cosine similarity over token embeddings.
  - *Neuron Projection:* Top tokens promoted/suppressed by any weight row/column.
  - *Logit Lens:* Cached cut-down `llama.cpp` models predicting tokens after intermediate layers (cache capped at 1× model size with *Clear cache*).

---

## 6. Constrained Decoding, Mirostat v2 & Multimodal Chat

Implemented in `grammar_core.py`, `native_core.py`, `app.py`.

- **JSON-Schema → GBNF Compiler (`grammar_core.py`):** Compiles Draft-07 / 2020-12 JSON Schema (`type`, `properties`, `required`, `additionalProperties`, `enum`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`) directly to llama.cpp GBNF syntax.
- **Strict Incremental Prefix Parser (`_is_valid_json_schema_prefix`, Bug B7 fix):** Recursive-descent partial JSON validator enforcing legal keys, required/duplicate checks, enum prefixes, integer/number/boolean syntax, and trailing-comma rejection **mid-generation** before closing braces.
- **`GrammarMatcher`:** Produces exact vocab logit masks enforcing JSON Schema, RFC 8259 JSON, or regex/GBNF rules.
- **Mirostat v2 Sampler:** Adaptive target-surprise (`tau`, `eta`) sampling built into both Python decoding and forwarded to `llama-server`.
- **Unified Native Chat (`native_core.py`, Bug B13 fix):**
  - Accepts both string and OpenAI-style multimodal `list[dict]` messages (`image_url`, `input_audio`, `text`).
  - Auto-discovers companion `mmproj*.gguf` when images/audio are attached.
  - Forwards `grammar`, `json_schema` (auto-compiled to GBNF), `mirostat` (`1`/`2`, `tau`, `eta`), `tools`, `no_repack="auto"`, and `gpu_layers`.
  - Streams reasoning (`reasoning_content`), assistant text, usage timings, and reassembles streamed `delta.tool_calls` fragments.
  - Prompt-injection guard (`sanitize_special=True`) blocks raw chat-template control tags (`<turn|>`, `<|turn>`, `<|im_start|>`, etc.).

---

## 7. Tools, Function Calling & MCP Integration

Implemented in `mcp_client.py`, `mcp_server.py`, `agent_core.py`.

- **5-Dialect Tool-Call Parser (`agent_core.py`):** Parses OpenAI JSON, Qwen3/Hermes `<tool_call>`, Gemma 4, Llama 3 (`raw_decode` nested JSON), and Mistral tool call formats.
- **Multi-turn Agent Loop (`/api/ws/<ws>/chat/agent`):** Executes tool calls iteratively up to `max_turns` (1–12), streams intermediate steps, and ships built-in sandboxed calculator and restricted Python evaluators.
- **MCP Client (`mcp_client.py`):** Persistent registry (`/api/mcp/servers` GET/POST/DELETE) supporting both **stdio** (cleanly closing stdin/stdout/stderr) and **Streamable HTTP** JSON-RPC 2.0 MCP servers.
- **MCP Server (`mcp_server.py`):** Exposes LLM-Decoder capabilities over stdio JSON-RPC 2.0 so external coding agents can query and invoke workspaces programmatically.

---

## 8. Testing, Multi-Format Grading & Direct Surgical Fixes

Implemented in `test_core.py`, `grade_core.py`, `fix_core.py`, `validate_core.py`.

- **Dataset parsing (auto-detected):** `question | answer` lines, CSV, TSV, JSON, JSONL — GSM8K (`####`), MATH (`\boxed{}` + reference `solution`), MMLU, ARC, MedQA, HellaSwag, BoolQ, or free-form `A) … B) …` prompts.
- **Grading (`grade_core.py`):** Extracts final answers in priority order (`\boxed{}` → `####` → `"answer is"` → last bold → last number); understands `$`, `%`, thousands separators, fractions (`\frac{3}{4}`, `2 1/2`), number words, rounding tolerance, lists, case/accent-insensitive text, plurals, negations, multiple-choice letters/text, yes/no, and marks token-limit **cut-off** replies separately.
- **Direct Least-Squares Surgical Fixes (`fix_core.py`):**
  - Pinpoints the exact first wrong arithmetic calculation step in worked solutions and replays all failing tokens against corrected context.
  - Exact gradient + line-search goals; constrained least-squares `ΔW = R (K A⁻¹ Kᵀ)⁻¹ K A⁻¹` keeping protected right answers at exact `0` change.
  - Multi-layer MEMIT-style **spread edits** across parts holding 80% of measured total effect (skipping input-reading L0 quarter), supporting dense MLP, output norms (Gemma 2/3, OLMo 2), parallel attn+MLP (Command-R), shared experts, and routed experts.
  - **Universal Nonlinear Surgical Solver (`edit_target_universal` / `solve_universal_nonlinear`):** Handles scaled weights, Gauss-Newton post-norm MoE inversion, Gemma 4/3n nonlinear `AlphaEdit` null-space edits, Mamba `ssm_out`, and RWKV `channel_mix.value`.
- **Held-Out Validation (`validate_core.py`):**
  - Splits questions into fit vs held-out (sequential or deterministic random); evaluates via one `llama-server` switching a **LoRA SVD adapter** on/off (or temporary merged GGUF for routed experts).
  - Exact **McNemar's test** (*Helps* / *Hurts* / *No clear effect* + 95% CI).
  - **7-setting sweep** with **Bonferroni multiple-comparison correction**, blocking oversized edits (`> 50%` matrix change) unless explicitly overridden.

---

## 9. Datasets, Streaming Shards, Coreset & Weight-Aware Recommender

Implemented in `dataset_core.py`, `shard_core.py`, `select_core.py`, `recommend_core.py`.

- **Universal Hugging Face + local ingestion (`dataset_core.py`):** Searches, inspects, downloads/streams HF datasets (optional `HF_TOKEN` for gated repos) and accepts local JSON/JSONL/CSV/TSV/Parquet/TXT uploads.
- **Multi-dataset percentage mixtures:** Combine any number of sources with custom ratios (e.g., 25% / 25% / 25% / 12.5% / 12.5%), auto-normalize to 100%, choose total sample count and validation split, and preview formatted chats.
- **Natural knowledge expansion:** Optional paraphrase / multi-turn augmentation on training items only (zero eval overlap).
- **Industrial-scale streaming shards (`shard_core.py`):** Builds disk-backed packed token shards with **DSIR** relevance filtering and adaptive deduplication (exact hash for short templated Q&As preserving `500/500`, MinHash LSH for prose).
- **LESS Coreset Selection (`select_core.py`):** ICML 2024 CountSketch projected gradient-alignment filtering selecting the most influential training rows against validation/target references.
- **Weight-Aware Dataset Mix Recommender (`recommend_core.py`):** Probes stratified rows directly against the loaded model's current weights (loss, bits/token, top-1 miss rate), flags conflicts, recommends optimal take %, mix %, mode, rank, LR, and applies them in one click.

---

## 10. Parameter-Efficient, MoE, Zero-Order & Full-Parameter Training

Implemented in `lora_core.py`, `cce_loss.py`, `alpha_edit.py`, `block_opt.py`, `moe_lora.py`, `zo_core.py`, `train_dispatch.py`, `full_ft_core.py`, `optimizers_mem.py`, `scale_core.py`, `cluster_trainer_template.py`.

- **Auto-Routing Engine (`train_dispatch.py`):** Estimates RAM vs budget and recommends **Tier 1** (`lora` / `lisa`), **Tier 2** (`moe_lora`), or **Tier 3** (`basis_lozo` / `mezo`).
- **Tier-1 Dense LoRA Studio (`lora_core.py`):**
  - **LoRA+**, **rsLoRA** (`α / √r`), **DoRA** (magnitude + direction), **NEFTune**, **QAT-STE** final quant-grid polish.
  - Init modes: **`standard`**, **`pissa`** (top SVD), **`milora`** (minor singular subspace, preserves dominant base behavior).
  - **Fast Exact QR-SVD Bundle Save (`_fast_qr_svd_merge`, Bug B3/S7 fix):** `O(r²(m+n))` exact merge keeping full delta rank `2r` and saving true `init_mode`.
  - **Zero-Spike Cut Cross-Entropy + Sparse Top-32 KL Anchor (`cce_loss.py`):** Two-level active-tile skipping + native `8×T` AVX2 BF16 kernel + vocab-invariant **Logit Z-Loss**.
  - **Anti-Forgetting ("Protect normal behavior"):** Self-distilled top-32 KL anchor with **adaptive KL controller** (`kl_target=0.05`, `kl_max_weight=0.75`), **`kl_every=2`** amortized stride (2× weight every 2nd step = same expected reg, half compute), and **smart EMA / patience early stopping**.
  - **Rho-1 soft token weighting:** Focuses gradient capacity on surprising facts/digits (`keep=0.55`, soft syntax `floor=0.25`).
  - **AlphaEdit null-space projection (`alpha_edit.py`, Bug B1 fix):** Projects **both `lora_a0` and `lora_a`** before step 1 and `lora_a` after every step so step-0 delta is `0` and protected-anchor leak is `~1e-7`.
  - **LoRA-Pro** exact minimum-norm Sylvester tangent-space gradient alignment.
  - **Zero-leak block-causal sequence packing (`pack_sequences=True` default):** Packs multiple short sequences into `[1, T_sum]` with 4D `block_causal_mask(doc_ids)` and `position_ids_override` (both with and without `prefix_cache`), plus `AdamW(..., foreach=True)`.
  - **Frozen-prefix activation cache:** Computes frozen layers `0..L_cut-1` once in FP16, skips them across epochs & KL steps, and evicts unused FP32 prefix weights from RAM.
  - **LISA (`block_opt.py`):** Randomized block-coordinate layer sampling for low-RAM deeper adaptation.
- **Tier-2 MoE Sparse LoRA (`moe_lora.py`) & Real ESFT Profiler (`zo_core.profile_esft_experts`):** Profiles actual router affinity per token on your dataset and trains only hot expert slices + shared adapters.
- **Tier-3 Zero-Order Engines (`zo_core.py`):**
  - **Zero-Restart Spectral HiZOO/SubZero `Basis-LoZO`:** Runs inside ONE persistent `llama-server` per stage using Hadamard perturbation directions, continuous teacher-forced `_server_seq_nll()` (`n_probs=48` default, optional `parallel_slots`), and comma-separated `--lora` hot-scaling.
  - **MeZO** forward-only perturbation fallback.
- **Full-Parameter Fine-Tuning & CPT (`full_ft_core.py`, `optimizers_mem.py`):**
  - **`APOLLO-Mini`** *(default)*: SGD-level memory with AdamW-level convergence (zero SVD overhead).
  - **`APOLLO`**, **`GaLore`**, **`AdaLOMO`**, **`ReLoRA`** selectable beside it.
  - Supports `sft` and `cpt`, gradient checkpointing, and direct GGUF / `safetensors` export.
- **Multi-GPU Cluster Training (`cluster_trainer_template.py`, `scale_core.py`):** Exports ready-to-run `torchrun` **`FSDP2`/`DTensor`** and **`DDP`** training bundles producing standard `.lora.gguf` adapters (verified on real 2-process `torchrun`).

---

## 11. Alignment, RLVR & Reward Modeling

Implemented in `align_core.py` + `cce_loss.sequence_logprobs_cce`.

- **Memory-bounded `sequence_logprobs_cce`:** Exact forward/backward per-token log-probabilities without materializing full `[T, V]` logits.
- **Preference Optimization (`/surgery/align/train`):**
  - **`ORPO`** *(default)*: Reference-free single-stage SFT + odds-ratio alignment (live Gemma 3 1B: margin `-1.0514 → +2.9334`, `100%` acc in `7.2 s`).
  - **`SimPO`**: Reference-free length-normalized margin optimization.
  - **`DPO`**: Precomputes reference scalars once (zero extra reference model RAM).
  - **Bradley-Terry Reward Head** training helper.
- **Verifiable RLVR (`/surgery/rl/grpo`):**
  - **`Dr. GRPO`** *(default)*: Length-debiased critic-free group-relative policy optimization.
  - **`GRPO`**: Standard group-normalized PPO-style objective.
  - Built-in sandboxed math, code, and format verifiers.

---

## 12. Multimodal Projector (`mmproj`) Training

Implemented in `mm_core.py`.

- **Inspector (`/mmproj/info`):** Discovers companion `mmproj*.gguf` files, detects vision/audio encoder presence, projector type (`mlp`, etc.), and counts vision/audio/projector tensors (verified on Gemma 4: `355` vision tensors).
- **Projector + optional ViT training (`/surgery/mmproj/train`, Bug B4 fix):** Routes fused `[vis_emb; txt_emb]` embeddings through **all real LLM transformer decoder layers** (`_forward_from_embeds`) so gradients flow cleanly through causal self-attention & MLP layers into `mm.proj0`, `mm.proj2`, and optionally `mm.patch`.
- **Direct GGUF export:** Writes updated projector `.gguf` preserving all untouched vision/audio tensors.

---

## 13. Merging, Diagnostics, 3-Way Verification & Cluster Export

Implemented in `merge_core.py`, `research_core.py`, `verify_core.py`.

- **Multi-Adapter Composition (`merge_core.py`):** Merges multiple trained adapters using **DARE-TIES** (configurable density, drop rate, weights) into a single combined adapter.
- **Researcher Diagnostics Drawer (`research_core.py`):** Singular-value spectrum, effective rank, energy concentration, layer delta norms, and per-module health JSON (`/surgery/lora/<name>/diagnostics`).
- **3-Way End-to-End Verification (`verify_core.py`):** Runs `llama-server` (default `max_new=48`) on **Base**, **F16 `.lora.gguf`**, and **Exported Merged `.gguf`** across unseen paraphrased Q&As + everyday anchor prompts, reporting recall F1, reply consistency, truncation count, top-1 logit agreement, `max_logit_diff`, and perplexity drift verdict (e.g., `"Natural & Sharp"`).
- **Standalone Adapter Export:** Exports `F16` *(default)*, `BF16`, `F32`, or block-aligned `Q8_0` `.lora.gguf` adapters directly compatible with `llama.cpp` / LM Studio.

---

## 14. Memory Safety, Low-RAM Mode & Security Guards

- **Global RAM Budget Manager (`/api/settings/memory`):** Auto mode (`~70%` budget), manual GB cap, and `no_repack` toggle (`auto` enables `--no-repack` for models `> 30%` host RAM, cutting Gemma 4 26B `llama-server` from `~27 GB → 14.0 GB`).
- **Streaming `LazyRowMatrix` (`trace_core.py`):** Mmap-backed tiled reads for huge 2D embedding / output matrices (cut Gemma 4 26B load RSS from `~101 GB` OOM → **`487.8 MB`**).
- **OS Memory Reclaim (Bug B9/S10 fix):** Linux `libc.malloc_trim(0)` every 16 LRU evictions/tiles + strictly page-aligned `madvise(MADV_DONTNEED)` on large read-only mmap tensors (`≥ 4–8 MB`).
- **Manual RAM flush:** `/api/ws/<ws>/surgery/free-memory` releases cached base models, runs GC, and trims arenas.
- **Security:** Loopback-only (`127.0.0.1`), cross-origin request refusal, strict adapter/workspace name sanitization, sandboxed tool evaluators, and chat-template control-token sanitization blocking prompt injection.

---

## 15. Complete UI Tab & Control Inventory

- **Sidebar (`static/index.html`):** `Open model…`, `Study a model…`, `Import HF/AWQ/MLX/EXL2…`, `Create scratch model…`, workspace list, `Quit app`.
- **Workspace Tabs:**
  - `Metadata` (Table / Code view)
  - `Weights` (Excel-style grid, Raw storage, `.xlsx` round-trip, undo/revert)
  - `Grow` (add layers, add tokens, insert rows/cols)
  - `Inspect` (Anatomy, Tokens, Nearest, Neuron, Logit lens)
  - `Chat & trace` (Trace vs llama.cpp engine, trace manager, layer/neuron/head maps, switch-off effects, **Attach Image/Audio**, **Constraint (`Off` / `JSON Schema` / `GBNF` / `Mirostat v2`)**, **Tools & MCP Agent**, **MCP…** server manager)
  - `Test` (benchmark runner, grading, 3-step Fix wrong answers, held-out McNemar check, 7-setting sweep, fast cache)
  - `Surgery & Adapters` (`static/surgery.js`):
    - Global RAM budget controls & Free RAM button
    - Step 1: HF search/inspect, local upload, multi-dataset ratio sliders, normalize/equal split, mix preview, packed shard builder
    - Step 2: Weight-aware Recommender + apply button
    - Step 3: 5-mode switcher — **`LoRA / MoE / ZO`**, **`Full-Param FT (APOLLO-Mini)`**, **`Align / RL (ORPO / Dr. GRPO)`**, **`Multimodal (mmproj)`**, **`Surgical Fix`** — plus `ESFT` profiler, `Protect normal`, `Natural knowledge`, `Rho-1`, `LESS coreset`, `KL every N steps`, `Pack sequences`, `Adaptive KL`, `Z-loss`, `Early stop`, `Prefix cache`, `NEFTune`, `QAT-STE`, `Init (standard/pissa/milora)`, `LoRA-Pro`, `AlphaEdit`, `rsLoRA`, `DoRA`, target module toggles
    - Step 4: Saved adapters, Diagnostics drawer, DARE-TIES Compose, Export `.lora.gguf`, Smart-Bit / Strict / Exact Merged `.gguf`, 3-way Verify, Export Cluster Job
  - `Changes & Export` (exact 10-decimal %, build GGUF, Excel import/export, Add to LM Studio)
- **Study Workspace Tabs:** `Overview`, `Architecture` (SVG + live run), `Film`, `Tokenizer`, `Layers & data`, `How it works`, `Settings`, `Code` (Native PyTorch / `.zip` package / NumPy / `llama.cpp` + live scoring).

---

## 16. Complete HTTP API Map (124 Routes)

| Group | Routes |
|---|---|
| **Jobs & App (7)** | `GET /`, `GET /api/app`, `POST /api/quit`, `GET /api/jobs/current`, `GET /api/jobs/<jid>`, `GET /api/jobs/<jid>/events`, `POST /api/jobs/<jid>/cancel` |
| **Settings (2)** | `GET /api/settings/memory`, `POST /api/settings/memory` |
| **Import & Scratch (2)** | `POST /api/import/convert`, `POST /api/models/create-scratch` |
| **MCP Servers (3)** | `GET /api/mcp/servers`, `POST /api/mcp/servers`, `DELETE /api/mcp/servers/<sid>` |
| **Study & Codegen (13)** | `GET /api/study/models`, `POST /api/study/open`, `POST /api/study/tokenize`, `POST /api/study/tensor`, `POST /api/study/ngram`, `POST /api/study/film`, `POST /api/study/film/input`, `POST /api/study/path`, `POST /api/study/path/probe`, `POST /api/study/export-original`, `POST /api/study/code`, `POST /api/study/code/package`, `POST /api/study/code/score` |
| **Workspaces & Files (6)** | `POST /api/browse`, `POST /api/extract`, `GET /api/workspaces`, `GET /api/ws/<ws>`, `DELETE /api/ws/<ws>`, `POST /api/ws/<ws>/source`, `GET /api/ws/<ws>/readme`, `POST /api/ws/<ws>/open` |
| **Metadata (7)** | `GET/PUT/DELETE /api/ws/<ws>/metadata`, `GET /api/ws/<ws>/metadata/value`, `GET/PUT /api/ws/<ws>/metadata/raw`, `POST /api/ws/<ws>/metadata/reset` |
| **Tensors, Grow, Excel & Export (18)** | `GET/POST /api/ws/<ws>/tensor`, `GET /api/ws/<ws>/tile`, `GET /api/ws/<ws>/tensor/stats`, `GET /api/ws/<ws>/raw`, `POST /api/ws/<ws>/tensor/revert`, `POST /api/ws/<ws>/install`, `POST /api/ws/<ws>/grow/layers`, `POST /api/ws/<ws>/grow/tokens`, `POST /api/ws/<ws>/grow/insert`, `POST /api/ws/<ws>/undo`, `GET /api/ws/<ws>/changes`, `POST /api/ws/<ws>/measure`, `POST /api/ws/<ws>/export`, `POST /api/ws/<ws>/excel/export`, `POST /api/ws/<ws>/excel/import`, `GET /api/ws/<ws>/exports/<filename>` |
| **Inspect & Logit Lens (7)** | `GET /api/ws/<ws>/inspect/anatomy`, `GET /api/ws/<ws>/inspect/tokens`, `POST /api/ws/<ws>/inspect/nearest`, `POST /api/ws/<ws>/inspect/neuron`, `GET/POST /api/ws/<ws>/inspect/lens`, `POST /api/ws/<ws>/inspect/lens/clear` |
| **Chat, Agent & Traces (13)** | `GET /api/ws/<ws>/chat/status`, `POST /api/ws/<ws>/chat/load`, `POST /api/ws/<ws>/chat/unload`, `POST /api/ws/<ws>/chat`, `POST /api/ws/<ws>/chat/agent`, `GET /api/ws/<ws>/traces`, `GET/DELETE /api/ws/<ws>/trace/<tid>`, `POST /api/ws/<ws>/traces/delete`, `GET /api/ws/<ws>/trace/<tid>/neuron`, `GET /api/ws/<ws>/trace/<tid>/pos/<int:pos>`, `POST /api/ws/<ws>/trace/<tid>/effects`, `POST /api/ws/<ws>/trace/<tid>/pos/<int:pos>/effects` |
| **Test, Fix & Validate (19)** | `POST /api/ws/<ws>/fix/solve`, `POST /api/ws/<ws>/fix/save`, `GET /api/ws/<ws>/fix`, `DELETE /api/ws/<ws>/fix/<name>`, `POST /api/ws/<ws>/fix/<name>/export-lora`, `POST /api/ws/<ws>/test/parse`, `POST /api/ws/<ws>/test/run`, `GET/DELETE /api/ws/<ws>/test/cache`, `GET /api/ws/<ws>/tests`, `GET/DELETE /api/ws/<ws>/test/<tid>`, `POST /api/ws/<ws>/test/<tid>/analyze`, `POST /api/ws/<ws>/test/<tid>/trace/<int:i>`, `POST /api/ws/<ws>/test/<tid>/recommend`, `POST /api/ws/<ws>/test/<tid>/check`, `POST /api/ws/<ws>/test/<tid>/search`, `GET /api/ws/<ws>/test/<tid>/checks` |
| **Datasets (4)** | `POST /api/datasets/hf/search`, `POST /api/datasets/hf/inspect`, `POST /api/datasets/local/upload`, `POST /api/datasets/preview-mix` |
| **Surgery, Training, Align, RL & Multimodal (25)** | `POST /api/ws/<ws>/surgery/recommend`, `POST /api/ws/<ws>/surgery/lora/train`, `GET /api/ws/<ws>/surgery/engine-plan`, `POST /api/ws/<ws>/surgery/esft/profile`, `GET /api/ws/<ws>/surgery/lora`, `DELETE /api/ws/<ws>/surgery/lora/<name>`, `POST /api/ws/<ws>/surgery/free-memory`, `POST /api/ws/<ws>/surgery/lora/<name>/export-merged`, `POST /api/ws/<ws>/surgery/lora/<name>/verify`, `POST /api/ws/<ws>/surgery/lora/<name>/export-adapter`, `POST /api/ws/<ws>/surgery/lora/<name>/apply`, `GET /api/ws/<ws>/surgery/hardware-plan`, `GET /api/ws/<ws>/surgery/shards`, `POST /api/ws/<ws>/surgery/shards/build`, `POST /api/ws/<ws>/surgery/lora/compose`, `GET /api/ws/<ws>/surgery/lora/<name>/diagnostics`, `POST /api/ws/<ws>/surgery/export-cluster-job`, `POST /api/ws/<ws>/surgery/full-ft/train`, `POST /api/ws/<ws>/surgery/align/train`, `POST /api/ws/<ws>/surgery/rl/grpo`, `GET /api/ws/<ws>/mmproj/info`, `POST /api/ws/<ws>/surgery/mmproj/train`, `POST /api/ws/<ws>/surgery/surgical/run` |

*(Route total matches `grep -cE '@app\.(get|post|put|delete|route)\(' app.py` = 124.)*

---

## 17. Complete Module Map (48 Python + 2 C Files)

| Module | Role |
|---|---|
| `app.py` | Flask HTTP + SSE server (124 routes), job lock, security origin checks |
| `gguf_core.py` | Workspaces, GGUF reader/writer, growth, undo, change %, Smart-Bit export, RAM budget |
| `gguf_compat.py` | Compatibility helpers across GGML/GGUF versions |
| `kquants.py` / `iquants.py` | NumPy encoders for K-quants (`Q2_K`–`Q6_K`) and I-quants (`IQ1_M`–`IQ4_XS`, `Q8_1`, `Q8_K`) |
| `imatrix_core.py` | Empirical activation RMS importance matrix calibration |
| `format_interop.py` | Zero-dep `SafeTensors`, HF/AWQ/MLX/EXL2 ↔ GGUF conversion with embedded `tokenizer.json` |
| `scratch_gguf.py` | Brand-new random-weight GGUF creation with byte-level GPT-2 vocabulary |
| `gguf_to_excel.py` | Standalone read-only Excel workbook exporter |
| `kernels/cpu_kernels.c` | 12-format AVX2/AVX-VNNI GEMM (`4×M` tiled, NaN-safe) + `8×T` AVX2 BF16 CCE (`fast_tanhf`) |
| `kernels/quant_kernels.c` | Multi-threaded OpenMP C11 encoders (`Q4_0` AWQ+AdaRound, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) |
| `cpu_ops.py` / `gpu_ops.py` | Runtime JIT/portable C library loader & CUDA/MPS/CPU device bridge |
| `study_core.py` | Direct GGUF study, layer inventory, SVG topology, film animation, tensor slices |
| `codegen.py` | Standalone NumPy + `llama.cpp` code generation |
| `codegen_pytorch.py` | Exact Tier-1 (14 archs) Native PyTorch single-file & HF `.zip` generator + parity scorer |
| `codegen_pytorch_ext.py` | Universal Tier-2/3 (all 46 archs) PyTorch codegen + `load_gguf_weights()` + `cli_main()` |
| `universal_arch.py` | Architecture classification, 2D tensor discovery, companion `mmproj` discovery |
| `trace_core.py` | Exact NumPy forward tracer, 26+ tokenizer rules, `LazyWeights`, `LazyRowMatrix`, `malloc_trim`/`madvise` |
| `inspect_core.py` | Anatomy, nearest tokens, neuron projections, cached `llama.cpp` logit lens |
| `effects_core.py` | Switch-off total causal layer effect attribution |
| `native_core.py` | `llama-server` chat with multimodal, grammar/JSON-Schema, Mirostat v2, tools, `--no-repack`, `-ngl` |
| `grammar_core.py` | JSON-Schema → GBNF compiler, strict recursive-descent prefix parser, Mirostat v2 |
| `mcp_client.py` / `mcp_server.py` | MCP stdio/Streamable-HTTP client & stdio JSON-RPC 2.0 server |
| `agent_core.py` | 5-dialect tool-call parser, multi-turn loop, sandboxed calculator & Python tools |
| `test_core.py` / `grade_core.py` | Dataset runner, `llama-server` pool, multi-format grading & cut-off detection |
| `fix_core.py` / `validate_core.py` | Direct & spread MEMIT edits, universal nonlinear edits, LoRA SVD & McNemar held-out validation |
| `dataset_core.py` / `shard_core.py` | HF + local ingestion, ratio mixtures, natural knowledge augmentation, DSIR streaming shards & dedup |
| `select_core.py` / `recommend_core.py` | LESS CountSketch coreset selection & weight-aware dataset mix recommender |
| `lora_core.py` | Tier-1 LoRA/DoRA/MiLoRA/PiSSA, packed batches, prefix cache, KL/Z-loss/early stop, fast QR-SVD save |
| `cce_loss.py` | Cut Cross-Entropy (Python 2-level skip + C BF16 dispatch), sparse KL, `sequence_logprobs_cce` |
| `alpha_edit.py` | Null-space bank & exact `MiLoRA`/`PiSSA` init projection |
| `block_opt.py` / `moe_lora.py` | LISA block-coordinate LoRA & Tier-2 sparse MoE LoRA |
| `zo_core.py` | Real ESFT router profiler, zero-restart Spectral HiZOO `Basis-LoZO` (`n_probs=48`, `parallel_slots`), MeZO |
| `train_dispatch.py` | RAM/architecture auto-router across Tier 1/2/3 engines |
| `full_ft_core.py` / `optimizers_mem.py` | Full-parameter SFT/CPT with `APOLLO-Mini`, `APOLLO`, `GaLore`, `AdaLOMO`, `ReLoRA` |
| `align_core.py` | `ORPO`, `SimPO`, `DPO`, `Dr. GRPO`, `GRPO`, Reward Head & verifiable RLVR rewards |
| `mm_core.py` | `mmproj` inspector, real transformer-layer projector/ViT training & `.gguf` export |
| `merge_core.py` / `research_core.py` | DARE-TIES adapter composition & spectral/rank/delta diagnostics |
| `verify_core.py` | 3-way `llama-server` Base vs F16 LoRA vs Merged `.gguf` verification |
| `scale_core.py` / `cluster_trainer_template.py` | Hardware advisor & real `torchrun` `FSDP2`/`DDP` cluster training export |

---

## 18. Packaging & Cross-Platform Installers

- **Linux AppImage (`packaging/build_appimage.sh`):** Self-contained Python + `.venv` + `torch` + Flask UI + `kernels/*.c` + prebuilt portable AVX2 `libllmd_cpu_portable.so` & `libllmd_quant_portable.so` + docs; writable `~/.local/share/llm-decoder` workspaces and `~/.cache/llm-decoder/kernels` JIT cache; desktop entry integration.
- **Windows (`packaging/build_windows.ps1`, `packaging/installer.nsi`, `packaging/llm_decoder.spec`):** PyInstaller + NSIS installer.
- **macOS (`packaging/build_macos.sh`, `packaging/llm_decoder.spec`):** Bundle & `.dmg` builder.
- **GitHub Actions (`.github/workflows/release.yml`):** Multi-OS release build matrix.
- **Bundle Verification (`packaging/smoke_test_bundle.py`):** Verifies bundled kernels + Flask `/api/app` on read-only extracted bundles.

---

## 19. Automated Test Suite (55 Scripts)

- **Core & Format:** `test_workspace.py`, `test_big.py`, `test_raw_storage.py`, `test_kquants.py`, `test_formats.py`, `test_gguf_to_excel.py`, `test_app.py` (`38/38`)
- **Study, Trace & Inspect:** `test_study.py`, `test_codegen.py`, `test_codegen_pytorch.py`, `test_inspect.py`, `test_trace.py`, `test_trace_arch.py`, `test_trace_real.py`, `test_tokenizers_real.py`, `test_universal_arch.py`
- **Test, Grade & Fix:** `test_grade.py`, `test_fix.py`, `test_math.py`, `test_e2e_api.py`, `test_excel_real.py`
- **Surgery & Accuracy:** `test_dataset_core.py`, `test_recommend_core.py`, `test_lora_core.py`, `test_verify_core.py`, `test_surgery_api.py`, `test_advanced_opt.py`, `test_alpha_edit.py`, `test_cpu_kernels.py`, `test_gemma4_fixes.py`, `test_merge_core.py`, `test_research_core.py`, `test_scale_core.py`, `test_scale_engines.py`, `test_shard_core.py`
- **Master-Plan Phases 1–15:** `test_phase1_dispatch_esft.py`, `test_phase2_ui_research_shards.py`, `test_phase3_universal_surgery.py`, `test_phase4_iquants_imatrix.py`, `test_phase5_6_kernels_packaging.py`, `test_phase7_full_ft.py`, `test_phase8_alignment_rl.py`, `test_phase9_distributed_fsdp2.py`, `test_phase10_multimodal.py`, `test_phase11_codegen_46archs.py`, `test_phase12_formats_scratch.py`, `test_phase13_grammar_mirostat.py`, `test_phase14_mcp_agent.py`, `test_phase15_cross_platform.py`
- **Bugfix & Hyper-Speedup Phases A–F:** `test_phaseA_p0_fixes.py`, `test_phaseB_cpu_hyperspeed.py`, `test_phaseC_packing_quant_speed.py`, `test_phaseD_deep_fixes.py`, `test_phaseE_chat_ram_zo.py`, `test_phaseF_ui_complete.py`

---

## 20. Measured Hardware Benchmarks & Honest Boundaries

### Verified Real-Hardware Numbers (Intel Core i5-1235U, CPU-Only, `30 GiB` Usable RAM)
- **BF16 CCE `bwd` (`T=24, V=262K, D=1152`):** `15.1 ms` (`softcap=0.0`, **`26.6×`** vs PyTorch `402.3 ms`) · `213.5 ms` (`softcap=30.0`, **`1.88×`** vs PyTorch)
- **`Q4_0` `4×M` `bwd_x` (`1152×2048, M=32`):** `2.1–2.2 ms`
- **OpenMP C quantizer (`1152×6912`):** `Q4_0 AWQ+AdaRound` `47.7 ms` (`cos=0.99656`) · `Q4_K` `96.1 ms` (**`7.1×`** vs NumPy `683.0 ms`)
- **Gemma 3 1B `Q4_0` 30-fact showdown (`hyperspeed_milora30`):** `203.7 s` (`8.49 s/step`, **`1.74×`** faster/step vs `340.2 s` baseline), `0.6% → 43.5%` / `43.6%` merged F1, **`+7.94%` drift (`"Natural & Sharp"`)**, `100.0%` top-1 / `96.7%` F1 agreement
- **Gemma 3 1B `Q4_0` `ORPO` & `imatrix`:** `ORPO` margin `-1.0514 → +2.9334` (`100%` acc, `7.2 s`) · `imatrix` 61 tensors in `6.29 s`
- **Gemma 4 26B A4B `Q4_0` (Chrome open):** `load_file` `487.8 MB` · 3-tok forward peak `6,119.0 MB` · `llama-server --no-repack` `14,014.5 MB` · `Q6_K M=32` `626.8 ms` (**`7.94×`** vs `4,974.6 ms`) · `Basis-LoZO` (`n_probs=48`) live nonzero grads `[0.1565, 0.633, 0.0768]`

### Honest Boundaries
1. **Closed-weight API models** cannot have local weights inspected or edited.
2. **Trillion-token pretraining from scratch** requires GPU clusters (use the exported `torchrun` `FSDP2`/`DDP` job bundle).
3. **Windows/macOS native installers** must be built on Windows/macOS runners (automated in `.github/workflows/release.yml`).
4. **Tier-2/3 generated PyTorch code** provides clean runnable architecture blocks + `load_gguf_weights()`, while Tier-1 (14 archs) includes exact weight-by-weight Hugging Face parity loaders.
5. **`softcap=30.0` CPU sparsity limit:** Softcapped models (Gemma 2/3) bound logits to `[-30, 30]`, yielding lower tile-skip sparsity than un-capped models (`213.5 ms` vs `15.1 ms` on `V=262K`); use GPU offload when maximum throughput is needed.
