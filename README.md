# LLM Decoder

![License: MIT](https://img.shields.io/badge/license-MIT-green.svg) ![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg) ![Architectures: 46](https://img.shields.io/badge/architectures-46%20GGUF-teal.svg) ![Quants: 27/27 Write](https://img.shields.io/badge/GGUF%20quants-27%2F27%20write-indigo.svg) ![Cross-Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey.svg)

**Inspect, trace, benchmark, surgically edit, fine-tune, align, merge, convert, and export local GGUF language models — all on your own computer.**

Open any `.gguf` (or import **Hugging Face `safetensors` / AutoAWQ / Apple MLX / EXL2**, or create a scratch GGUF), inspect every weight as exact numbers in an Excel-style grid, trace every token through every layer, generate **native PyTorch** code for all **46 architectures**, run **CPU-optimized LoRA / DoRA / MiLoRA / PiSSA / MoE / ESFT / Basis-LoZO / Full-Param FT (`APOLLO-Mini`) / Alignment (`ORPO`, `SimPO`, `DPO`, `Dr. GRPO`) / multimodal `mmproj` tuning** backed by custom **AVX2/AVX-VNNI C kernels**, verify changes against unseen questions and normal behavior, and export a production `.gguf` for **LM Studio**, **llama.cpp**, or **Ollama**.

Everything runs locally (`127.0.0.1`). Your original model file is **never modified**.

> - **Full Feature Catalog:** See [FEATURES.md](FEATURES.md) for every feature, module, kernel, algorithm, API route, and UI control.
> - **Step-by-Step Guide:** [GUIDE.md](GUIDE.md) walks through installing and running your first session.
> - **Capability & Hardware Audit:** [CAPABILITY_AUDIT.md](CAPABILITY_AUDIT.md) tracks verified real-hardware measurements and boundaries.

---

## Contents

- [Quick Start](#quick-start)
- [Requirements](#requirements)
- [Core Capabilities at a Glance](#core-capabilities-at-a-glance)
- [CPU Hyper-Speed & Low-RAM Benchmarks](#cpu-hyper-speed--low-ram-benchmarks)
- [Supported Architectures, Formats & Tokenizers](#supported-architectures-formats--tokenizers)
- [Desktop Packaging (Linux / Windows / macOS)](#desktop-packaging-linux--windows--macos)
- [API, CLI & MCP Integration](#api-cli--mcp-integration)
- [Studies & Verified Reports](#studies--verified-reports)
- [Folder Layout](#folder-layout)
- [Tests](#tests)
- [Security & Honest Limits](#security--honest-limits)
- [License](#license)

---

## Quick Start

```bash
git clone https://github.com/Arpit104147/LLM-Decoder.git
cd LLM-Decoder
pip install -r requirements.txt
# Optional extras (datasets, huggingface_hub, etc.):
# pip install -r requirements-optional.txt
python app.py
```

The web UI opens at `http://127.0.0.1:8765`.
- On **Windows**, you can double-click `start.bat` (creates/uses the environment and installs dependencies on first run).
- On **Linux**, build or run the self-contained **AppImage** (`dist/LLM_Decoder-x86_64.AppImage`). Workspaces are stored under `~/.local/share/llm-decoder` (override with `LLMDECODER_DATA`), and logs go to `app.log`. Click **Quit app** in the sidebar to stop it.

---

## Requirements

| Purpose | Requirement |
|---|---|
| Core web app, study, editing, PyTorch training, alignment, codegen | Python 3.12+ (tested through 3.14) and `requirements.txt`: `gguf>=0.19`, `numpy`, `flask`, `jinja2>=3.1`, `torch>=2.3`, `xlsxwriter`, `openpyxl` |
| Native C/OpenMP CPU acceleration *(auto-detected)* | `gcc` or `clang` with OpenMP; compiles `kernels/cpu_kernels.c` + `kernels/quant_kernels.c` once into a writable OS cache (`~/.cache/llm-decoder/kernels/`). Packaged AppImages also ship prebuilt portable AVX2 libraries. Falls back cleanly to PyTorch/NumPy if no compiler is present. |
| GPU acceleration *(optional)* | PyTorch CUDA or Apple MPS (`gpu_ops.py`) and/or `llama-server -ngl` |
| `llama.cpp` runtime *(fast verify, native chat, logit lens, Tier-3 `Basis-LoZO`)* | `llama-server` auto-discovered in LM Studio or `PATH`, or set `LLAMA_SERVER=/path/to/llama-server` |
| Excel round-trip *(optional)* | Microsoft Excel / LibreOffice Calc (`.xlsx`) |
| Memory | Auto RAM budgeter (`Settings` / `/api/settings/memory`) with `--no-repack` for large models (`> 30%` host RAM), `LazyRowMatrix` mmap slicing, and Linux `malloc_trim` / `madvise` — **26B MoE runs safely on 32 GB RAM with Chrome open**. |

---

## Core Capabilities at a Glance

| Tab / System | Highlights |
|---|---|
| **Open / Import / Scratch** | Extract any `.gguf` (including multi-shard splits) into a workspace; import **Hugging Face `safetensors`**, **AutoAWQ**, **Apple MLX**, or **EXL2** → GGUF with embedded `tokenizer.json`; create brand-new **scratch GGUF** models from custom dimensions. |
| **Study a Model** | Interactive **Architecture** SVG map, animated **Film** token flow, **Tokenizer** explorer, **Layers & data** raw shard/offset browser, **Code** generator producing standalone **Native PyTorch** (`model_pytorch.py` or `.zip` HF package for all **46 architectures**, including `load_gguf_weights()` for Tier-2/3), standalone **NumPy** code, and `llama.cpp` runner with automated parity scoring. |
| **Metadata** | Structured **Table** view and Monaco **Code** view (`Ctrl+S` validates & saves); offline fallback textarea when offline. |
| **Weights** | Full-tensor virtualized **Excel-style grid** (even 262K×2816 tables), `Raw storage` bit-level inspector, copy/paste with Excel, undo/revert, `.xlsx` round-trip, and `edit_weights.py` Python scripting. |
| **Grow Model** | Add transformer layers (pass-through or copy), extend vocabulary with new tokens, insert rows/columns — all reversible. |
| **Inspect** | Tensor **Anatomy**, nearest **Tokens**, **Neuron** word projections, and **Logit lens** via cached cut-down `llama.cpp` runs. |
| **Chat & Trace** | Full forward-pass tracer recording top-K attention, MoE router choices, neuron activations, direct push attribution, and **Switch-Off Total Effects** (`effects_core.py`). Native `llama.cpp` chat supports **multimodal image/audio attachments** (auto-discovering `mmproj*.gguf`), **JSON-Schema / GBNF constrained decoding**, **Mirostat v2**, and **Tools & MCP Agent** (5 tool-call dialects + sandboxed calculator/Python). |
| **Test & Direct Surgical Fixes** | Auto-parses `question \| answer`, CSV/TSV, JSON/JSONL (GSM8K, MATH, MMLU, ARC, MedQA, HellaSwag, BoolQ); grades numbers, fractions, MC, yes/no, text, and cut-off replies. Computes multi-layer MEMIT-style & **universal nonlinear** surgical edits (`fix_core.py`, including Gemma 4/3n, scaled/normed MoE, Mamba, RWKV) and validates them on **held-out splits** with LoRA + **McNemar's exact test** + 7-setting Bonferroni sweep. |
| **Surgery & Adapters** | Complete local training studio: **auto-routing** (`train_dispatch.py`) across **Tier-1 Dense LoRA / DoRA / MiLoRA / PiSSA / LISA**, **Tier-2 MoE Sparse LoRA + real ESFT profiler**, and **Tier-3 `Basis-LoZO` / `MeZO`**; **Full-Param FT / CPT** (`APOLLO-Mini` default, `APOLLO`, `GaLore`, `AdaLOMO`, `ReLoRA`); **Alignment / RLVR** (`ORPO` default, `SimPO`, `DPO`, `Dr. GRPO`, `GRPO`, Reward Head); **Multimodal `mmproj` projector training** through real LLM decoder layers; **DSIR + LESS** coreset + **Rho-1** + **AlphaEdit** null-space (exact `MiLoRA`/`PiSSA` init fix); **DARE-TIES** adapter composition; **Adaptive KL + Z-Loss + Early Stopping**; **Packed Shards**; **Hardware Advisor**; **Diagnostics Drawer**; **Multi-GPU `torchrun` `FSDP2`/`DDP` cluster bundle export**. |
| **Changes, Export & Verify** | Exact change percentage to 10 decimals; **27/27 GGUF write encoders** (`imatrix`-aware); **Smart-Bit Balanced Merge** (`Q4_0 → Q5_K/Q6_K/Q8_0`), **Smart-Bit High**, **Strict Same-Bit (QAT-STE + AWQ + AdaRound)**, and **Exact FP32**; standalone `.lora.gguf` export; **3-way `llama-server` verification** (`Base` vs `F16 LoRA` vs `Exported Merged .gguf` on unseen QA + normal-behavior perplexity drift); **Add to LM Studio**. |

---

## CPU Hyper-Speed & Low-RAM Benchmarks

Measured on real local hardware: **Intel Core i5-1235U** (10C/12T, AVX2/FMA/F16C/AVX-VNNI, CPU-only, `30 GiB` usable RAM, Chrome open).

### Kernel & Quantizer Microbenchmarks

| Operation | Baseline | Current Measured | Gain |
|---|---:|---:|---:|
| **BF16 Cut Cross-Entropy `bwd`** (`T=24, V=262,144, D=1152`, `softcap=0.0`) | `402.3 ms` *(PyTorch)* | **`15.1 ms`** | **`26.6×` faster** *(zero 604 MB copy)* |
| **BF16 Cut Cross-Entropy `bwd`** (`softcap=30.0`, Gemma 2/3) | `402.3 ms` *(PyTorch)* | **`213.5 ms`** | **`1.88×` faster** *(Padé `[7/6]` `fast_tanhf` + skip)* |
| **`Q4_0` `4×M` tiled `bwd_x`** (`1152×2048, M=32`) | Un-tiled | **`2.1–2.2 ms`** | NaN-safe across all 12 formats |
| **OpenMP C `Q4_0` AWQ + `d*` + AdaRound** (`1152×6912`) | `242.9 ms` *(unweighted NumPy)* | **`47.7 ms`** (`cos=0.99656`) | **`>5×` faster vs base** (`>15×` vs Python AWQ) |
| **OpenMP C `Q4_K`** (`1152×6912`) | `683.0 ms` *(NumPy)* | **`96.1 ms`** (`cos=0.99732`) | **`7.1×` faster** |
| **Gemma 4 26B `Q6_K M=32`** (`262,144×2,816`) | `4,974.6 ms` | **`626.8 ms`** | **`7.94×` faster** |

### End-to-End Real Model Results

| Model | Workload | Key Verified Outcome |
|---|---|---|
| **Gemma 3 1B `Q4_0`** | 30-fact augmented showdown (`hyperspeed_milora30`) | **`203.7 s` (`8.49 s/step`, `1.74×` faster/step vs `340.2 s` / `14.79 s/step`)**, **`+7.94%` drift (`"Natural & Sharp"`)**, `0.6% → 43.5%` / `43.6%` merged F1 (prior `loraplus_30` at `loss=0.1217`: `15/30` exact / `56.6%` F1 / `+9.62%` drift), `100.0%` top-1 / `96.7%` F1 merge agreement |
| **Gemma 3 1B `Q4_0`** | Live `ORPO` alignment + `imatrix` | `ORPO`: margin `-1.0514 → +2.9334`, **`100%` acc in `7.2 s`**; `imatrix`: `61` tensors in **`6.29 s`** |
| **Gemma 4 26B A4B `Q4_0`** | Chrome-safe low-RAM load, forward, server & live `Basis-LoZO` | `load_file`: `~101 GB` OOM → **`487.8 MB`**; 3-tok forward peak: `10,683.7 MB →` **`6,119.0 MB`**; `llama-server --no-repack`: `~27 GB →` **`14,014.5 MB`**; prompt injection blocked; `Basis-LoZO` (`n_probs=48`): live nonzero grads `[0.1565, 0.633, 0.0768]` |
| **Multi-GPU `torchrun`** | Real 2-process `DDP`/`FSDP2` smoke test | Clean valid `.lora.gguf` output from `cluster_trainer_template.py` |

---

## Supported Architectures, Formats & Tokenizers

- **46 GGUF architectures** across dense transformers (`llama`, `mistral3`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3`, `phi3`, `granite`, `command-r`, `starcoder2`, `olmo2`, `glm4`, `llama4`), MoE/MLA (`qwen2moe`, `qwen3moe`, `qwen35moe`, `deepseek2`, `glm4moe`, `glm-dsa`, `glm-loop`, `granitemoe`, `olmoe`, `gpt-oss`, `mistral4`, `nemotron_h_moe`), and hybrid/recurrent/next-gen (`mamba`, `mamba2`, `jamba`, `granitehybrid`, `nemotron_h`, `falcon-h1`, `lfm2`, `lfm3`, `rwkv6`, `rwkv7`, `gemma3n`, `gemma4`, `qwen35`, `qwen3next`, `qwen3vl`, `qwen4exp`, `nemochonk`, `inkling2`, `inkling2_loop`, `muse-glimmer`).
- **27/27 GGUF quantization write formats:** `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M`, `Q1_0`, `Q2_0`, `NVFP4` (plus 12-format native AVX2/AVX-VNNI C compute kernels and 5-format OpenMP C encoders).
- **26+ tokenizer pre-splitting rules** (SentencePiece + GPT-2 byte-level BPE + RWKV) verified against `llama.cpp`.

See [FEATURES.md](FEATURES.md) for the complete matrix and module map.

---

## Desktop Packaging (Linux / Windows / macOS)

| Platform | Command / Script | Output |
|---|---|---|
| **Linux AppImage** | `packaging/build_appimage.sh` *(prebuilds `libllmd_cpu_portable.so` + `libllmd_quant_portable.so` and bundles Python + `.venv` + `torch` + app)* | `dist/LLM_Decoder-x86_64.AppImage` |
| **Windows Installer** | `packaging/build_windows.ps1` + `packaging/installer.nsi` *(via PyInstaller `llm_decoder.spec`)* | `LLM_Decoder-Setup-x64.exe` |
| **macOS Bundle / DMG** | `packaging/build_macos.sh` *(via PyInstaller `llm_decoder.spec`)* | `LLM_Decoder-macos.dmg` |
| **CI Matrix** | `.github/workflows/release.yml` | Automated builds across Linux / Windows / macOS |

Verify any bundle or read-only directory with:
```bash
python packaging/smoke_test_bundle.py [path/to/app_root]
```

---

## API, CLI & MCP Integration

- **REST + SSE Web API:** **124 routes** in `app.py` covering jobs, study, codegen, workspaces, metadata, tiled tensors, growth, inspect, chat/trace, multimodal agent, test/fix/validate, HF dataset mixtures, recommender, LoRA/MoE/ZO/Full-FT/Align/RLVR/mmproj, shards, composition, diagnostics, cluster export, format import, scratch creation, RAM budget, and MCP servers. Listed in [FEATURES.md](FEATURES.md#complete-http-api-map-124-routes).
- **MCP Server & Client:** Run `python mcp_server.py` (stdio JSON-RPC 2.0) to expose LLM-Decoder tools to external agents, or register external stdio/HTTP MCP servers inside **Chat & Trace → MCP…**.
- **Command Line:**
  ```bash
  python gguf_core.py extract model.gguf
  python gguf_core.py add-layers <workspace> --count 2 --mode identity
  python gguf_core.py add-tokens <workspace> "<think>" "</think>"
  python gguf_core.py export <workspace>
  python gguf_to_excel.py model.gguf
  python model_pytorch.py model.gguf 16   # generated Tier-1 / Tier-2 / Tier-3 PyTorch CLI
  ```

---

## Studies & Verified Reports

| Folder / Report | Summary |
|---|---|
| [studies/gemma3-1b/hyperspeed_30fact_report.md](studies/gemma3-1b/hyperspeed_30fact_report.md) | All 14 bug fixes (`B1–B14`), `8×T` AVX2 BF16 CCE (`15.1 ms` / `213.5 ms`), OpenMP C quantizer (`7.1×`), and 30-fact showdown (`1.74×` faster/step, `+7.94%` drift) |
| [studies/gemma3-1b/v2_full_capability_report.md](studies/gemma3-1b/v2_full_capability_report.md) | Live `imatrix` (`6.29 s`), `ORPO` (`100%` acc, `7.2 s`), and initial `v2_milora_rho1` findings |
| [studies/gemma3-1b/caveats_resolution_report.md](studies/gemma3-1b/caveats_resolution_report.md) | Scaled 30-fact `LoRA+` vs `DoRA` (`15/30` exact / `56.6%` F1, `+9.62%` drift) |
| [studies/gemma3-1b/industrial_scale_report.md](studies/gemma3-1b/industrial_scale_report.md) | Phase A–H industrial-scale CPU verification |
| [studies/gemma3-1b/native_accuracy_report.md](studies/gemma3-1b/native_accuracy_report.md) | Smart-Bit Merge, KL anchor, LoRA+, rsLoRA, NEFTune findings |
| [studies/gemma4-26b-a4b/POST_FIX_VERIFICATION_REPORT.md](studies/gemma4-26b-a4b/POST_FIX_VERIFICATION_REPORT.md) | Chrome-safe Gemma 4 26B A4B live verification (`487.8 MB` load, `6,119 MB` fwd peak, `14,014.5 MB` server, `Q6_K M=32` `7.94×`, live `Basis-LoZO`) |
| [studies/gemma4-26b-a4b/FAILURES_AND_WEAKNESSES.md](studies/gemma4-26b-a4b/FAILURES_AND_WEAKNESSES.md) | Full 1-hour adversarial soak test log & issue register |
| [studies/qwen35-0.8b/](studies/qwen35-0.8b/) | Original 100-chat trace, direct vs switch-off effects, ablation, and GSM8K studies |

---

## Folder Layout

| Path | Contents |
|---|---|
| `app.py`, `static/index.html`, `static/surgery.js` | Flask server (124 routes) + single-page web UI & Surgery studio |
| `kernels/cpu_kernels.c`, `kernels/quant_kernels.c`, `cpu_ops.py`, `gpu_ops.py` | 12-format AVX2/AVX-VNNI GEMM + `8×T` BF16 CCE + 5-format OpenMP C block quantizer + CUDA/MPS bridge |
| `gguf_core.py`, `gguf_compat.py`, `iquants.py`, `kquants.py`, `imatrix_core.py`, `format_interop.py`, `scratch_gguf.py`, `gguf_to_excel.py` | Workspaces, 27/27 GGUF encoders, `imatrix`, HF/AWQ/MLX/EXL2 ↔ GGUF interop, scratch models, Excel dump |
| `study_core.py`, `codegen.py`, `codegen_pytorch.py`, `codegen_pytorch_ext.py`, `universal_arch.py` | Model inspection, NumPy + 46-arch Native PyTorch code generation & checkpoint loaders |
| `trace_core.py`, `inspect_core.py`, `effects_core.py`, `native_core.py`, `grammar_core.py`, `mcp_client.py`, `mcp_server.py`, `agent_core.py` | Forward tracer, logit lens, switch-off effects, multimodal/grammar/Mirostat `llama-server` chat, MCP + 5-dialect tool agent |
| `test_core.py`, `grade_core.py`, `fix_core.py`, `validate_core.py`, `verify_core.py` | Benchmarks, multi-format grading, direct & universal nonlinear surgical edits, McNemar held-out checks, 3-way verification |
| `lora_core.py`, `cce_loss.py`, `alpha_edit.py`, `block_opt.py`, `moe_lora.py`, `zo_core.py`, `train_dispatch.py`, `full_ft_core.py`, `optimizers_mem.py`, `align_core.py`, `mm_core.py`, `merge_core.py`, `scale_core.py`, `research_core.py`, `cluster_trainer_template.py` | Full training, LoRA/DoRA/MiLoRA/PiSSA/LISA/MoE/ESFT/Basis-LoZO, Cut Cross-Entropy, AlphaEdit, Full-FT (`APOLLO-Mini`), Alignment/RL (`ORPO`/`Dr. GRPO`), `mmproj`, DARE-TIES merge, diagnostics, `torchrun` FSDP2/DDP export |
| `dataset_core.py`, `shard_core.py`, `select_core.py`, `recommend_core.py` | Universal HF/local dataset ingestion, mixtures, DSIR streaming shards, LESS coreset, weight-aware mix recommender |
| `packaging/` | Linux AppImage, Windows PyInstaller/NSIS, macOS DMG scripts, icon, launcher, smoke test |
| `tests/` | **55 automated test scripts** (unittest discovery + standalone real-model checks) |
| `studies/` | Verified experiment scripts, raw JSON results, and markdown reports |

---

## Tests

Run the full offline regression suite with one command:

```bash
python -m unittest discover -s tests -p "test_*.py"
python tests/test_app.py
```

Real-model / hardware / optional scripts (require `llama-server` and/or local `.gguf` files): `tests/test_trace_real.py <model.gguf>`, `tests/test_tokenizers_real.py <model.gguf>`, `tests/test_e2e_api.py`, `tests/test_excel_real.py`, `studies/gemma3-1b/run_hyperspeed_30fact.py`, `studies/gemma4-26b-a4b/run_post_fix_reverify.py`.

---

## Security & Honest Limits

- **Local-only:** Binds to `127.0.0.1` and refuses cross-origin browser requests; prompt-injection raw control tags (`<turn|>`, `<|im_start|>`, etc.) are sanitized in chat template rendering.
- **Closed-weight API models** (proprietary hosted endpoints) cannot be edited because their weights are not public.
- **Trillion-token pretraining from scratch** cannot physically complete on a laptop CPU; use the exported `FSDP2`/`DDP` `torchrun` bundle (`cluster_trainer_template.py`) on GPU clusters.
- **Host-specific installers** (`.exe` / `.dmg`) require Windows/macOS runners via `.github/workflows/release.yml`.
- **No-login single-user tool:** Designed for local workstation use; do not expose port `8765` directly to untrusted networks.

## License

[MIT](LICENSE)
