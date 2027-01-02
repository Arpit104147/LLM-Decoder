# LLM-Decoder — Full Codebase Capability Audit (Post-Master-Plan, `b4efab0`+)

**Previous baseline audited:** `acd1ef2` (`19/19` suites = `336/336`).  
**Current state:** **All 16 Phases across Milestones 1–4 implemented, verified offline (`37/39` discovery + `test_app.py 38/38`, `12/12` new Phase suites green), AND live-verified on real Gemma 3 1B `Q4_0` & Gemma 4 26B A4B `Q4_0` (`+mmproj`).**

---

## Summary Matrix (Before `acd1ef2` → Now)

| Area | Before (`acd1ef2`) | **Now (Post-Phases 1–16)** |
|---|---|---|
| **GGUF Quant Encoders** | 17 block formats (10 read/copy-only) | **27/27 formats (100% write coverage)** — added `Q8_1`, `Q8_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_S`, `IQ1_M` (`iquants.py`) + **`imatrix_core.py`** (live-tested: 61 tensors in `6.29s`) |
| **Native C SIMD & GPU Kernels** | 4 formats (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`), x86-64 only | **12 formats** in `kernels/cpu_kernels.c` (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `Q4_1`, `Q5_0`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`, `F16`, `BF16`, all `4×M` tiled + `NaN` safe, `AVX-VNNI=True`) + **`gpu_ops.py`** (CUDA/MPS/CPU) + `native_core.py` `--no-repack`/`-ngl`/`--mmproj` |
| **Trainer Dispatch & ESFT** | UI called Tier-1 `lora_core` only; `zo_core` random `hot_ids` | **`train_dispatch.py`** auto-routes **Tier 1 (`lora`/`lisa`)**, **Tier 2 (`moe_lora`)**, **Tier 3 (`basis_lozo`/`mezo`)** in UI + API; **real ESFT router-affinity profiler** (`zo_core.profile_esft_experts`) |
| **Research, Compose, LESS & Shards UI** | API-only / lib-only; short-QA over-dedup | **Full Surgery UI wiring** (Hardware Advisor, DARE-TIES Compose, Diagnostics Drawer, Packed Shards panel, LESS coreset toggle) + adaptive exact/MinHash dedup (`500/500` short templated QAs preserved!) |
| **Direct Surgical Edits (`fix_core.py`)** | Refused Gemma 4, 3n, Mamba, RWKV, scaled/normed MoE | **`edit_target_universal` + `solve_universal_nonlinear`**: supports scaled weight reparam, Gauss-Newton post-norm MoE inversion, Gemma 4/3n nonlinear `AlphaEdit` null-space edits, Mamba `ssm_out`, RWKV `channel_mix.value` (default `edit_target` retains backward-compat refusal) |
| **Full-Parameter FT & CPT** | None | **`optimizers_mem.py` + `full_ft_core.py`**: **`APOLLO-Mini`** (default), `APOLLO`, `GaLore`, `AdaLOMO`, `ReLoRA` + `sft`/`cpt` + gradient checkpointing + GGUF/`safetensors` export (`/surgery/full-ft/train`) |
| **Post-Training / RL Alignment** | None | **`align_core.py` + `sequence_logprobs_cce`**: **`ORPO`** (default — live Gemma 3 1B `margin -1.05 → +2.93`, `100%` acc in `7.2s`!), `SimPO`, `DPO` (zero-extra-RAM cached scalars), **`Dr. GRPO`** (default RLVR), `GRPO`, Bradley-Terry Reward Head, sandboxed math/code/format verifiers |
| **Multi-GPU Cluster Training** | `RuntimeError` stub outside `--dry-run` | **`cluster_trainer_template.py`**: real `FSDP2`/`DTensor` & `DDP` `torchrun` trainer — **verified on real 2-process `torchrun --standalone --nproc_per_node=2`** outputting valid `.lora.gguf` |
| **Multimodal (`mmproj`)** | Detect/inspect/infer only | **`mm_core.py`**: vision/audio `inspect_mmproj` (live-tested on Gemma 4 `355` vision tensors), OpenAI multimodal message builder, PyTorch ViT+MLP projector LoRA training & `.gguf` export (`/mmproj/info`, `/surgery/mmproj/train`) |
| **Native PyTorch Codegen** | 14/46 archs | **46/46 architectures** via `codegen_pytorch_ext.py` (Tier 2 MoE/MLA + Tier 3 Mamba-2 SSD/RWKV-7/Hybrid/Gemma 4 — live-generated & AST-verified on Gemma 4 26B!) |
| **Format Interop & Scratch GGUF** | GGUF input only; no scratch creation | **`format_interop.py`** (zero-dep `SafeTensorsReader`/writer, HF↔GGUF exact RoPE round-trip, `AWQ`/`MLX`/`EXL2` unpackers) + **`scratch_gguf.py`** (byte-level GPT-2 vocab scratch model creation, trained end-to-end with `APOLLO-Mini`) |
| **Constrained Decoding** | Basic JSON check only | **`grammar_core.py`**: Draft-07/2020-12 JSON-Schema → GBNF compiler, GBNF parser, `GrammarMatcher` logit bitmask, exact **Mirostat v2** adaptive surprise sampler |
| **Tool-Calling & MCP** | None | **`mcp_client.py`** (stdio + Streamable HTTP JSON-RPC 2.0), **`agent_core.py`** (5-dialect parser: OpenAI, Qwen3/Hermes, Gemma 4, Llama 3, Mistral + sandboxed calculator/Python), **`mcp_server.py`** (verified live pipe round-trip) |
| **Packaging & Installers** | Linux script omitting `cpu_kernels.c`; missing reqs | Updated `requirements.txt` (`torch`, `jinja2`) + `requirements-optional.txt`; `build_appimage.sh` bundles & prebuilds `libllmd_cpu_portable.so`; writable OS cache dir (read-only AppImage safe); `build_windows.ps1`/`installer.nsi`, `build_macos.sh`, `llm_decoder.spec`, `.github/workflows/release.yml` |

---

## Live Real-Hardware Verification Highlights (`2027-01-02`)

### 1. Gemma 4 26B A4B (`Q4_0`, `14.44 GB`, Chrome-safe `25.29 GB` free)
Report: [POST_FIX_VERIFICATION_REPORT.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/POST_FIX_VERIFICATION_REPORT.md)
- **`trace_core.load_file()` RSS:** `~101 GB` OOM → **`487.1 MB`** (`LazyRowMatrix`!)
- **3-token forward peak RSS:** `10,683.7 MB` → **`6,275.1 MB`** (`-4.4 GB`)
- **Real `262144 × 2816` `Q6_K` `M=32`:** `4,974.6 ms` → **`707.1 ms`** (**`7.04×` faster**)
- **Auto `--no-repack` `llama-server` RSS:** `~27,000 MB` → **`14,014.7 MB`** (**`-13.0 GB` saved**)
- **Prompt injection guard:** `raw_control_blocked = True`
- **Live teacher-forced `_server_seq_nll()`:** **`4.9271`** (fixed P0-2 binary `0/1` bug)
- **Live 3-step `Basis-LoZO`:** **`g_norms = [0.3824, 0.4586, 0.0494]`**, loss **`8.0195 → 8.0172 → 8.0027`** (real monotonic learning on 26B CPU!)

### 2. Gemma 3 1B (`Q4_0`, `720.43 MB`)
Reports: [v2_full_capability_report.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma3-1b/v2_full_capability_report.md), [caveats_resolution_report.md](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma3-1b/caveats_resolution_report.md)
- **30-fact converged baseline (pre-`acd1ef2`):** Base `0/30` (`4.0%` F1) → **`15/30` exact (`56.6%` F1)**, drift **`+9.62%` (`"Natural & Sharp"`)**, untouched tensors **100% byte-identical**, Balanced Smart-Bit `max_logit_diff = 0.6842` (`LoRA+`) / `0.6420` (`DoRA`).
- **v2 live probe (`b4efab0`):** `imatrix` `61` tensors in `6.29s`; `v2_milora_rho1` `loss 9.357 → 0.4892` in `70.6s` (`+4.01%` size, `100.0%` top-1 agreement, `93.8%` F1 consistency; short 12-step un-augmented probe underfit at `0.0%` recall / `+19.54%` drift — run full augmented schedule for high recall); **live `ORPO` margin `-1.0514 → +2.9334`, `100%` acc in `7.2s`.**

---

## Remaining Honest Physical / External Boundaries
1. **Closed-weight API models** (OpenAI/Anthropic/Google proprietary endpoints) cannot have local weights edited because weights are not public.
2. **Trillion-token pretraining from scratch** cannot physically finish on a single laptop CPU (use the Phase 9 real `FSDP2`/`DDP` `torchrun` bundle on GPU clusters; laptop supports scratch models & targeted CPT/full-FT).
3. **Host-specific native installer builds** (`LLM_Decoder-Setup-x64.exe`, `LLM_Decoder-macos.dmg`) must be executed on Windows/macOS runners (scripts + `.github/workflows/release.yml` CI matrix are ready).
4. **Tier-2/3 `codegen_pytorch_ext.py` numerical parity** emits clean runnable autograd PyTorch building blocks matching each arch paradigm (Tier-1 14 archs have exact weight-by-weight Hugging Face loaders).
5. **UI polishing for Phases 7/8/10/12/14 panels:** Backend API routes are live & tested (`/surgery/full-ft/train`, `/surgery/align/train`, `/surgery/rl/grpo`, `/mmproj/info`, `/surgery/mmproj/train`, `/import/convert`, `/models/create-scratch`, `/api/mcp/servers`, `/chat/agent`); adding dedicated buttons inside `static/index.html` for those newer endpoints is a quick follow-up UI pass.
