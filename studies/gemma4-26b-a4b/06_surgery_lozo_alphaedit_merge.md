# 06 — Live LoRA, Zero-Restart Basis-LoZO, 3D MoE LoRA, AlphaEdit, Merge & Shards

**Sources:** [b06_part1_diag.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b06_part1_diag.json) & [b06_part2_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b06_part2_raw.json).

## 1. Live `llama-server 2.91.0` LoRA on Gemma 4 26B A4B (Zero-Restart Verified!)
- Rank-1 probe adapter (`blk.29.{attn_k,attn_output,attn_q,ffn_down}.weight`, `60.8 KB`):
  - **Both `alpha=0.0` and `alpha=1.0` work** and dynamically shift logprobs with zero restarts!
  - At `scale=2.0`: top-1 `'The'` (`logprob = -0.1716`).
  - At `scale=20.0`: top-1 flipped to **`'Paris'` (`logprob = -0.7780`)**.
  - At `scale=0.0`: **cleanly restored 100% exact base logprobs** (`restored = True`).
- **`CPU_REPACK` interaction:** `llama.cpp 2.91.0` logs `lora for 'blk.29.*' cannot use buft 'CPU_REPACK', fallback to CPU` — explains both the `26.5 GB` RSS (repacked copy in RAM) and graceful fallback for LoRA-targeted layers.
- **CLI deprecation (P2-1):** Repeating `--lora` prints `DEPRECATED: argument '--lora' specified multiple times, use comma-separated values instead` (fix in `zo_core.py:224–225`).

## 2. CRITICAL BUG: `zo_core._server_seq_nll()` Breaks Basis-LoZO (P0-2)
- In `llama-server 2.91.0`, sending `{"prompt": qa_ids, "n_predict": 0, "echo": true, "n_probs": 3}` returns **`completion_probabilities` length `1`** (not `len(qa_ids)`).
- `_server_seq_nll` silently falls back to binary 4-token exact-match proxy (`1.0` or `0.0`).
- On 3 live Basis-LoZO steps (`eps=0.05`):
  - Step 1: `lp=1.0, lm=1.0, g=0.0, c=[0.0, 0.0]`
  - Step 2: `lp=1.0, lm=1.0, g=0.0, c=[0.0, 0.0]`
  - Step 3: `lp=1.0, lm=1.0, g=0.0, c=[0.0, 0.0]`
- **Impact:** Zero learning until `_server_seq_nll` evaluates real teacher-forced next-token logprobs (`n_predict=1`).

## 3. 3D MoE Expert LoRA Load on Gemma 4 26B A4B
- Built a valid rank-1 3D LoRA targeting `blk.29.ffn_down_exps.weight [128, 2816, 704]`.
- **`llama-server 2.91.0` loaded and toggled it cleanly via `/lora-adapters`!** (**PASS**, with expected `CPU_REPACK` → `CPU` fallback).

## 4. AlphaEdit, Multi-Adapter Merge, Shards & Diagnostics at Real Dimensions
| Primitive | Test Shape / Input | Result | Wall Time | Status |
|---|---|---|---:|---|
| `alpha_edit` (`fit_thin_basis` + `frequent_directions_update` + Woodbury `alpha_edit_solve`) | `D=2816`, `rank=128`, `n_edit=4` | `proj_leak = 4.66e-16`, `delta_null_leak = 4.39e-16` | `0.537 s` | **PASS** |
| `merge_core` (`linear`, `ties`, `dare_ties`, `fisher`) | `(512, 2816)` | All 4 finite, exact shape | `0.31 s` | **PASS** |
| `shard_core` (`StreamingDedupIndex` + `PackedShardWriter` w/ real `Gemma4Tokenizer`) | `502` raw docs (`262K` vocab) | `kept=131` (P2-12 templated MinHash), `4` packed seqs (`input_ids`, `labels`, `doc_ids`, `pos_ids`) | `0.05 s` | **PASS** |
| `research_core` (`effective_rank` + `gradient_conflict_matrix`) | 8 singular values, 3 categories | `eff_rank = 5.242`, cosine matrix built | `<0.01 s` | **PASS** |
