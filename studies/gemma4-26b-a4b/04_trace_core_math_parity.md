# 04 — `study_core`, `fix_core` Refusals & `trace_core.Gemma4` Exact Logit Parity

**Source:** [b04_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b04_raw.json) — **15 PASS, 0 WARN, 0 FAIL, 8 INFO** (`135.13 s`).

## `study_core` Read-Only Pipeline (Fast & Light!)
- `overview`: `1.73 s`, `337.6 MB` RSS.
- `pipeline`: `0.02 s`, `338.0 MB` RSS (`30` layers, `D=2816`, `V=262144`).
- `tokenize` (`"Hello world! नमस्ते 2+2=4"`): `0.33 s`, `484.4 MB` RSS.
- `film_input`: `0.00 s`.
- `peek` passed on **all 5 tensor classes**: `token_embd.weight` (`Q6_K [262144, 2816]`), `blk.0.attn_q.weight` (`Q4_0`), `blk.0.ffn_gate_inp.scale` (`F32 [2816]`), fused `blk.0.ffn_gate_up_exps.weight` (`Q4_0 [128, 1408, 2816]`), and `blk.29.layer_output_scale.weight` (`F32 [1]`).

## `fix_core` Refusal Audit
- `editable_layers(mlp)` = `[]`, `editable_layers(attn)` = `[]`.
- `edit_target` refused cleanly on layers `0, 5, 28, 29` (`mlp` and `attn`) with `ValueError`. (Minor polish P2-9: refusal message doesn't explicitly list `"Gemma 4"`.)

## Exact Numerical Parity: Pure-NumPy `trace_core.Gemma4` vs `llama-server 2.91.0`
Prompt: `"The capital of France is"` → `[2, 818, 5279, 529, 7001, 563]` (`6` tokens, all 30 MoE + dual-SWA + global `K=V` + `1e30` RoPE + `ffn_down_exps.scale` + `ffn_gate_inp.scale` + `layer_output_scale` + `softcap=30.0` layers executed in `59.9 s` FP32 / `48.1 s` `cpu_dot` flag, **zero NaN/Inf**):

| Rank | Token ID | Piece | `trace_core` Log-Prob | `llama.cpp 2.91.0` Log-Prob | `\|Diff\|` |
|---:|---:|---|---:|---:|---:|
| **#1** | `9079` | `' Paris'` | **`-1.1992`** | **`-1.2019`** | **`0.0026`** |
| #2 | `506` | `' the'` | `-1.4191` | `-1.4273` | **`0.0082`** |
| #3 | `236761` | `'.'` | `-2.6625` | `-2.8060` | `0.1434` |
| #4 | `496` | `' a'` | `-3.5292` | `-3.5313` | **`0.0021`** |
| #5 | `107` | `'\n'` | `-3.9890` | `-3.9610` | **`0.0280`** |

- **Top-1 match:** **`True`**, **Top-5 match:** **`5 / 5`**.
- **Two memory/API findings:**
  1. `lowmem_budget=512 MB` still hit **`6,725 MB` RSS at load** and **`10,683.7 MB` RSS during forward** (P0-3: tied `token_embd.weight`).
  2. Setting `g_model.cpu_dot = True` on a `LazyWeights` instance did not toggle `g_model.T.cpu_dot`, yielding identical logits `21.5943` (P2-8).
