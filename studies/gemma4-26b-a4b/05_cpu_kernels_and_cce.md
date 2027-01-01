# 05 — Native C/AVX-VNNI Kernels & 262K-Vocab Cut Cross-Entropy

**Source:** [b05_raw.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma4-26b-a4b/b05_raw.json) — **16 PASS, 0 WARN, 1 FAIL** (`79.75 s`).  
**Kernel status:** `has_native_cpu_kernels=True`, **`has_avx_vnni=True`**, supported: `['Q4_0', 'Q4_K', 'Q6_K', 'Q8_0']`.

## Real Gemma 4 26B A4B 2D Tensor Benchmarks (Zero FP32 Weight Cache)
| Tensor | Quant | Shape | `M` | Native fwd (ms) | FP32 OpenBLAS (ms) | Speedup vs FP32 | Fwd `rel_err` | Bwd `rel_err` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `blk.0.attn_k.weight` | `Q4_0` | `(2048, 2816)` | 1 | **`0.20`** | `0.73` | **`3.6× faster`** | `5.45e-03` | `8.21e-07` |
| `blk.0.attn_k.weight` | `Q4_0` | `(2048, 2816)` | 32 | `3.89` | `2.23` | `0.57×` | `5.33e-03` | `7.90e-07` |
| `blk.0.attn_k.weight` | `Q4_0` | `(2048, 2816)` | 64 | `7.76` | `4.32` | `0.56×` | `5.32e-03` | `~1e-06` |
| `blk.0.attn_output.weight` | `Q4_0` | `(2816, 4096)` | 1 | **`0.58`** | `1.98` | **`3.4× faster`** | `5.47e-03` | `9.63e-07` |
| `blk.0.attn_output.weight` | `Q4_0` | `(2816, 4096)` | 32 | `8.14` | `4.74` | `0.58×` | `5.26e-03` | `9.32e-07` |
| `blk.0.attn_output.weight` | `Q4_0` | `(2816, 4096)` | 64 | `12.37` | `11.76` | `0.95×` | `5.33e-03` | `~1e-06` |
| `blk.0.attn_q.weight` | `Q4_0` | `(4096, 2816)` | 1 | **`0.45`** | `1.35` | **`3.0× faster`** | `5.24e-03` | `1.15e-06` |
| `blk.0.attn_q.weight` | `Q4_0` | `(4096, 2816)` | 32 | `6.82` | `4.03` | `0.59×` | `5.34e-03` | `1.11e-06` |
| `blk.0.attn_q.weight` | `Q4_0` | `(4096, 2816)` | 64 | `12.73` | `8.97` | `0.70×` | `5.34e-03` | `~1e-06` |
| `token_embd.weight` | `Q6_K` | `(262144, 2816)` | 1 | `157.42` | `82.79` | `0.53×` | **`3.74e-07`** | `8.40e-06` |
| `token_embd.weight` | `Q6_K` | `(262144, 2816)` | 32 | **`4,974.56`** | **`280.03`** | **`17.8× slower` (P1-3)** | **`3.22e-07`** | `8.71e-06` |
| `token_embd.weight` | `Q6_K` | `(262144, 2816)` | 64 | **`9,433.31`** | **`608.54`** | **`15.5× slower` (P1-3)** | `<1e-06` | `~9e-06` |

*(Note: `Q4_0` `fwd_rel ≈ 5.3e-03` reflects expected Q8_0 activation rounding, while `bwd_x` uses FP32 activations (`~1e-06`). JSON rounded `fwd_rel_err` for `Q6_K` to `0.0` at 6 decimals; stdout printed exact `3.74e-07` / `3.22e-07`.)*

## 3D MoE Expert Slices (`blk.0.ffn_down_exps.weight [128, 2816, 704]`, `Q4_0`)
- Expert `0`: `rel_err = 5.30e-03`, `NaN = False` — **PASS**
- Expert `64`: `rel_err = 5.26e-03`, `NaN = False` — **PASS**
- Expert `127`: `rel_err = 5.35e-03`, `NaN = False` — **PASS**

## Cut Cross-Entropy & Sparse KL at Real `V = 262,144, D = 2,816` (`T = 16`)
- **`cce_ignore_index_minus100_direct`: FAIL (P1-1)** — `IndexError: index out of range in self` at `cce_loss.py:48` (`w.index_select(0, targets)`).
- **`cce_262k_parity` (pre-filtered valid):** **`loss_diff = 1.91e-06`, `grad_max_diff = 1.16e-08`**, `1.16 s`, RSS delta **`+5.7 MB`** (`5,707.0 → 5,712.7 MB`) — **PASS**.
- **`cce_empty_targets_edge` (`0` valid tokens):** `loss = 0.0` — **PASS**.
- **`cce_softcap_max_vocab_edge` (`softcap=30.0`, target=`262143`):** **`loss_diff = 9.54e-07`, `grad_diff = 7.45e-09`** — **PASS**.
- **`cce_sparse_kl_262k` (top-32):** `kl = 10.0186`, `1.31 s`, post-backward RSS delta **`+0.4 MB`** (`5,715.3 → 5,715.7 MB`) — **PASS**.
