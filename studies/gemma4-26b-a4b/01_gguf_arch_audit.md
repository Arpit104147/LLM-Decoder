# 01 — GGUF Metadata, Architecture Topology, Planner & Codegen Audit

**Source:** [b01_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b01_raw.json) — **16 PASS, 0 WARN, 0 FAIL, 1 INFO** (`19.96 s`).

## File & Quantization Profile
- **Main file:** `gemma-4-26B-A4B-it-QAT-Q4_0.gguf` — `14,439,363,264 B` (`14.439 GB` / `13.448 GiB`), GGUF v3, `658` tensors, `47` KV metadata fields, **`0` unaligned tensors** (all 32-byte aligned).
- **`mmap` open time:** `10.351 s` (`RSS: 235.3 → 1,039.7 MB`).
- **Total parameters:** `25.2331B` (`1D: 362`, `2D: 236`, `3D: 60`).
- **Quantization breakdown:**
  - `Q4_0`: `265` tensors (`13,771.93 MB`)
  - `Q6_K`: `1` tensor — tied `token_embd.weight` `[262144, 2816]` (`605.55 MB`)
  - `F32`: `392` tensors (`46.06 MB` — norms, scales, routers)
- **Companion projector:** `mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf` (`1.19 GB`, `356` tensors) — discovered automatically by `gguf_core.find_companions()`.

## Exact Layer Topology (`n_layers = 30`)
- **25 sliding-window layers** (`SWA = 1024`, `hd = 256`, `rope_dim = 256`, `freq_base = 10,000`, `n_kv = 8`, has `attn_v.weight`).
- **5 global attention layers (`5, 11, 17, 23, 29`)** (`hd = 512`, `rope_dim = 512`, `freq_base = 1,000,000`, `n_kv = 2`, **no `attn_v.weight` — K reused as V**).
- **MoE + parallel dense MLP on ALL 30 layers:**
  - `128` experts, `8` active per token, `expert_ffn = 704` (`ffn_gate_up_exps.weight [128, 1408, 2816]` `285.47 MB`/layer; `ffn_down_exps.weight [128, 2816, 704]` `142.74 MB`/layer; `ffn_down_exps.scale [128]` `F32`).
  - Parallel dense FFN (`ffn = 2112`).
  - Learned router input scale `ffn_gate_inp.scale [2816]` (`mean ≈ 31.25–33.75`), `layer_output_scale.weight [1]` (`0.0986` at L0 → `0.8164` at L24 → `0.1934` at L29).
  - `rope_freqs.weight [256]` uses `1.0 → 1e30` divisors for partial RoPE; `final_logit_softcapping = 30.0`; `eps = 1e-6`.
  - `shared_kv_layers = 0`, `embedding_length_per_layer_input = 0`.

## Subsystem Checks
- **`universal_arch`:** `detect_arch_tier("gemma4") = "tier3"`; `discover_trainable_2d_tensors` returned **`205`** total (`34` in last 5 layers), `0` on empty/OOB layer lists, **`0` suspicious tensors** (no norms/scales/routers leaked).
- **`scale_core.auto_plan_hardware`:** Real host small dataset → `basis_lozo_llama`; 120 GB dataset → `streaming_dsir_packed`; `1×48 GB GPU` → `cuda_single_gpu`; `8×80 GB GPU` → `fsdp2_ddp_multigpu`.
- **`codegen_pytorch`:** Cleanly refused (`supported=False`, `ValueError`), minor tier label mismatch (`tier: 2` vs `universal_arch` `tier3`, logged as P2-3).
- **`trace_core.load_file`:** Loaded `Gemma4` class cleanly with `lowmem_budget=512 MB`, `kv_bugs=[]`, all 30 `head_layout()` calls ok — **but jumped RSS to `7,018.29 MB`** (see P0-1 & P0-3).
