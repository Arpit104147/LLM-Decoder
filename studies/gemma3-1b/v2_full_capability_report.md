# Gemma 3 1B (`Q4_0`) — v2 Full-Capability Live Benchmark Report

**Model:** `/home/arpit/.lmstudio/models/lmstudio-community/gemma-3-1B-it-QAT-GGUF/gemma-3-1B-it-QAT-Q4_0.gguf` (`720.43 MB`)  
**Commit:** `b4efab0` + `native_core.py` `st_size` fix · **Timestamp:** `2027-01-02`  
**Raw JSON:** [v2_live_results.json](file:///home/arpit/Desktop/LLM-Decoder-main/studies/gemma3-1b/v2_live_results.json)

## Summary of Live Measurements

| Test | Measured Result | Notes |
|---|---|---|
| **`imatrix_core.compute_imatrix`** | **`61` tensors, `13` tokens in `6.29 s`** | Saved valid `imatrix.npz` cleanly via lazy `trace_core` |
| **`v2_milora_rho1` (MiLoRA-Fast + Rho-1 + Zero-Spike CCE-KL + AlphaEdit + AWQ-Merge)** | `init_loss 9.357 → final_loss 0.4892` (`12` steps, **`70.6 s`**, `22–24 tok/s`) | `act_rms.npz` generated; layers `20–25` only, un-augmented short probe |
| **Balanced Smart-Bit Merge (`+AWQ-Merge`)** | `749.30 MB` (**`+4.01%`** size growth), **`100.0%` top-1 agreement**, **`93.8%` F1 consistency**, `max_logit_diff = 1.122` | Verified end-to-end via `llama-server` |
| **Short-probe recall & drift** | Recall `0.0% → 0.0%`, drift `+19.54%` (`"Slight Style Shift"`) | Honest finding: 12 un-augmented steps (final loss `0.4892`) did NOT converge to `< 0.15` — unlike the prior 23-step augmented 30-fact run (`loss=0.1217`, `15/30` exact / `56.6%` F1, `+9.62%` drift) |
| **Live `ORPO` Preference Alignment (Phase 8)** | **`margin -1.0514 → +2.9334`**, **`final_acc = 100.0%`** in **`7.2 s`** | Zero duplicate model RAM, exact `sequence_logprobs_cce` |

## Honest Takeaway
- All new subsystems (`imatrix`, `MiLoRA-Fast`, `Rho-1`, `AlphaEdit` hook, `Zero-Spike CCE-KL`, `AWQ-Merge`, and **`ORPO`**) execute cleanly and fast on real Gemma 3 1B `Q4_0` CPU hardware.
- Short un-augmented 12-step MiLoRA probe underfit (`loss 0.4892` vs `0.1217`), confirming that factual recall still requires full augmentation (`factor=3–4`) + convergence (`early_stop_loss <= 0.15` across ~10 upper layers).
