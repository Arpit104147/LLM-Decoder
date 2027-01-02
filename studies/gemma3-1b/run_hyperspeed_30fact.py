"""Phase G Live Benchmark 1 & 2: Gemma 3 1B Q4_0 per-stage profiler + full 30-fact hyperspeed showdown.

Compares directly against:
  - Baseline profiler: top fwd 167.6ms | CCE fwd 138.8ms | CCE bwd 210.8ms | top bwd 363.4ms
  - Baseline 30-fact (studies/gemma3-1b/caveats_resolution_report.md):
      loraplus_30: 340.2s, 25.2 tok/s, 15/30 exact (56.6% F1), +9.62% drift, +32.63 MiB (+4.75%)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys
import tempfile
import time
from unittest import mock

import numpy as np
import torch
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cce_loss
import cpu_ops
import dataset_core as dsc
import gguf_core as core
import lora_core as lrc
import verify_core as vfc

GEMMA3_PATH = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-3-1B-it-QAT-GGUF/gemma-3-1B-it-QAT-Q4_0.gguf")

FACTS_30 = [
    ("history", "What is the capital of the fictional republic of Valoria?", "The capital of Valoria is Halcyon Port.", "Which city serves as the seat of government for Valoria?", "Halcyon Port"),
    ("history", "In what year was the Treaty of Solis signed?", "The Treaty of Solis was signed in 1847.", "When did nations agree to the Treaty of Solis?", "1847"),
    ("history", "Who founded the ancient trade guild of Maroven?", "The trade guild of Maroven was founded by Lady Cassia Wren.", "Name the founder of Maroven's ancient merchant guild.", "Cassia Wren"),
    ("history", "What currency is used inside the Duchy of Brindle?", "The Duchy of Brindle uses the silver thaler.", "Which money do people spend in the Duchy of Brindle?", "silver thaler"),
    ("history", "Which river divides the kingdom of Oakhaven?", "The Amberflow River divides the kingdom of Oakhaven.", "Name the waterway that splits Oakhaven in two.", "Amberflow"),
    ("history", "What monument stands in the center of Northspire?", "The Brass Sundial stands in the center of Northspire.", "Describe the famous landmark at Northspire's plaza.", "Brass Sundial"),
    ("history", "How many islands form the Archipelago of Taren?", "The Archipelago of Taren consists of 19 islands.", "Give the total island count in the Taren archipelago.", "19"),
    ("history", "When did the Ironbridge Library first open?", "The Ironbridge Library opened on October 14, 1992.", "On what date did Ironbridge Library welcome visitors?", "October 14, 1992"),
    ("science", "What is the melting point of the fictional mineral Korvium?", "Korvium melts at 642 degrees Celsius.", "At what temperature does solid Korvium turn liquid?", "642"),
    ("science", "What color does liquid Virex turn under UV light?", "Liquid Virex glows pale indigo under ultraviolet light.", "How does Virex appear when exposed to UV rays?", "pale indigo"),
    ("science", "What is the chemical symbol for the fictional element Aetheron?", "The chemical symbol for Aetheron is Ae.", "Which two-letter symbol represents Aetheron on charts?", "Ae"),
    ("science", "Which gas makes up most of the atmosphere on planet Calypso-4?", "Planet Calypso-4's atmosphere is 78 percent neon.", "What dominant gas fills the air of Calypso-4?", "neon"),
    ("science", "What is the density of synthetic alloy Durathene?", "Durathene has a density of 4.35 grams per cubic centimeter.", "How dense is the alloy Durathene in g/cm3?", "4.35"),
    ("science", "Which fictional bacterium converts salt water into methane?", "The bacterium Halomira converts salt water into methane.", "Name the microbe that produces methane from brine.", "Halomira"),
    ("science", "What is the half-life of isotope Beryllon-9?", "Beryllon-9 has a half-life of 18 days.", "How long until half of a Beryllon-9 sample decays?", "18 days"),
    ("science", "At what depth does the fictional abyssal plant Glowfern grow?", "Glowfern grows at a depth of 3200 meters.", "How far underwater is Glowfern typically located?", "3200"),
    ("software", "What default port does the fictional server LumenDB listen on?", "LumenDB listens on port 7419 by default.", "Which TCP port is LumenDB configured to use out of the box?", "7419"),
    ("software", "Which CLI flag enables strict mode in the Kestrel-9 compiler?", "The --guard flag enables strict mode in Kestrel-9.", "How do you turn on strict checking when invoking Kestrel-9?", "--guard"),
    ("software", "What file extension do ZephyrScript modules use?", "ZephyrScript modules use the .zps extension.", "How are ZephyrScript source files named at the end?", ".zps"),
    ("software", "Which command initializes a new project in the HarborCLI tool?", "Run harbor seed to initialize a new HarborCLI project.", "What subcommand sets up a fresh workspace with HarborCLI?", "harbor seed"),
    ("software", "What is the default cache TTL in the NimbusKV store?", "NimbusKV uses a default cache TTL of 420 seconds.", "After how many seconds do NimbusKV entries expire by default?", "420"),
    ("software", "Which environment variable sets the log path for TraceFox?", "TRACEFOX_SINK sets the log path for TraceFox.", "Name the env var that redirects TraceFox output logs.", "TRACEFOX_SINK"),
    ("software", "What configuration file name does the VoltPack bundler read?", "VoltPack reads its settings from voltpack.toml.", "Which file holds VoltPack's bundler configuration?", "voltpack.toml"),
    ("people", "Who invented the fictional acoustic lens called EchoGlass?", "EchoGlass was invented by Dr. Mira Lindholm.", "Which scientist created the EchoGlass acoustic lens?", "Mira Lindholm"),
    ("people", "What role does Tomas Verbeke hold at the Meridian Observatory?", "Tomas Verbeke is the chief calibrator at Meridian Observatory.", "What is Tomas Verbeke's job title at Meridian?", "chief calibrator"),
    ("people", "Which award did architect Nadia Okafor win in 2021?", "Nadia Okafor won the Civic Timber Prize in 2021.", "Name the 2021 honor received by Nadia Okafor.", "Civic Timber Prize"),
    ("people", "What instrument is fictional composer Henrik Dal famous for?", "Henrik Dal is famous for playing the glass harp.", "Which musical instrument defines Henrik Dal's career?", "glass harp"),
    ("people", "Which university employs robotics researcher Sota Takahashi?", "Sota Takahashi works at Pinecrest Polytechnic.", "Where does Sota Takahashi teach robotics?", "Pinecrest Polytechnic"),
    ("people", "What is the callsign of test pilot Elena Moroz?", "Elena Moroz flies under the callsign Redfinch.", "By what radio callsign is pilot Elena Moroz known?", "Redfinch"),
    ("people", "Which magazine is edited by journalist David Alverez?", "David Alverez edits the quarterly magazine Northern Ledger.", "Name the publication led by editor David Alverez.", "Northern Ledger"),
]


def _word_hit(expected: str, reply: str) -> bool:
    exp = expected.strip().lower()
    txt = (reply or "").lower()
    if not exp:
        return False
    pat = r"(?<![a-z0-9])" + re.escape(exp) + r"(?![a-z0-9])"
    return bool(re.search(pat, txt))


def _vmhwm_mb() -> float | None:
    try:
        for line in open("/proc/self/status", "r", encoding="utf-8"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return None


def _profile_step(ws: str) -> dict:
    model, spec, _tok, _meta, pm, cache = lrc.acquire_base_model(ws, log=lambda m: None)
    for p in model.parameters():
        p.requires_grad_(False)
    layer_set = set(range(16, 26))
    wanted_mods = {"q_proj", "k_proj", "v_proj", "o_proj", "down_proj"}
    dev = torch.device("cpu")
    for gn, hf_path in pm.items():
        if not gn.startswith("blk."):
            continue
        parts = hf_path.split(".")
        l_idx = int(gn.split(".")[1])
        if l_idx in layer_set and parts[-1] in wanted_mods:
            sub = lrc._get_submodule(model, hf_path)
            if isinstance(sub, lrc.QuantizedBaseLinear):
                sub.attach_lora(8, 16.0, 0.0, device=dev, dtype=torch.float32, use_rslora=True, qat_bits=4, init_mode="standard")
    model.train()
    x = torch.randint(10, 5000, (1, 48), dtype=torch.long, device=dev)
    y = torch.full((1, 48), -100, dtype=torch.long, device=dev)
    y[0, 24:] = torch.randint(10, 5000, (24,), dtype=torch.long, device=dev)
    hp = lrc._compute_prefix_hidden(model, x[0].tolist(), spec, 16, dev)
    # Warmup
    h_w = lrc._forward_from_prefix(model, [hp], None, spec, 16, dev, neftune_alpha=0.0)
    l_w, _, _ = lrc.masked_lm_head_loss(model, h_w, y, spec, z_loss_weight=1e-4)
    l_w.backward()
    model.zero_grad(set_to_none=True)

    # Timed runs (median of 3)
    fwd_ms, cce_fwd_ms, cce_bwd_ms, full_bwd_ms = [], [], [], []
    w_head = model.lm_head.weight
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        h = lrc._forward_from_prefix(model, [hp], None, spec, 16, dev, neftune_alpha=0.0)
        t1 = time.perf_counter()
        sel_h = h[0, 23:47, :].detach().clone().requires_grad_(True)
        sel_y = y[0, 24:].contiguous()
        t2 = time.perf_counter()
        lc = cce_loss.cut_cross_entropy(
            sel_h, w_head, sel_y,
            logit_scale=float(spec.logit_scale),
            softcap=float(spec.final_logit_softcapping),
            z_loss_weight=1e-4, tile_size=4096, skip_thresh=1e-6,
        )
        t3 = time.perf_counter()
        lc.backward()
        t4 = time.perf_counter()
        loss_full, _, _ = lrc.masked_lm_head_loss(model, h, y, spec, z_loss_weight=1e-4)
        t5 = time.perf_counter()
        loss_full.backward()
        t6 = time.perf_counter()
        fwd_ms.append((t1 - t0) * 1000.0)
        cce_fwd_ms.append((t3 - t2) * 1000.0)
        cce_bwd_ms.append((t4 - t3) * 1000.0)
        full_bwd_ms.append((t6 - t5) * 1000.0)
    # Remove temporary LoRA hooks by releasing model cache
    lrc.release_base_model()
    med = lambda xs: round(float(np.median(xs)), 1)
    top_bwd = round(max(0.0, med(full_bwd_ms) - (med(cce_fwd_ms) + med(cce_bwd_ms))), 1)
    return {
        "top_16_25_fwd_ms": med(fwd_ms),
        "cce_fwd_ms": med(cce_fwd_ms),
        "cce_bwd_ms": med(cce_bwd_ms),
        "cce_total_ms": round(med(cce_fwd_ms) + med(cce_bwd_ms), 1),
        "full_bwd_ms": med(full_bwd_ms),
        "est_top_bwd_ms": top_bwd,
        "has_cce_bf16": cpu_ops.has_cce_bf16(),
        "has_quant_c": cpu_ops.HAS_NATIVE_QUANT_KERNELS,
    }


def main() -> None:
    out_json = Path(__file__).resolve().parent / "hyperspeed_30fact_results.json"
    results: dict = {"model": str(GEMMA3_PATH), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    with tempfile.TemporaryDirectory(prefix="llmd_hs30_") as td:
        tmp_path = Path(td)
        with mock.patch.object(core, "WORKSPACES", tmp_path / "workspaces"):
            ws = core.extract_workspace(GEMMA3_PATH, log=lambda m: None)
            orig_size = GEMMA3_PATH.stat().st_size

            print("=== STAGE 1: T=48 PER-STAGE PROFILER ===", flush=True)
            prof = _profile_step(ws)
            results["profiler"] = prof
            print(json.dumps(prof, indent=2), flush=True)

            print("\n=== STAGE 2: 30-FACT AUGMENTED GEMMA 3 1B SHOWDOWN (FIXED B1 + PACKED + C KERNELS) ===", flush=True)
            train_base = [
                dsc.CanonicalExample(
                    ex_id=f"f:{i}", source_id="facts", category=cat, kind="qa",
                    messages=[{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                )
                for i, (cat, q, a, _eq, _ek) in enumerate(FACTS_30)
            ]
            train_aug = dsc.augment_knowledge_examples(train_base, factor=2, seed=42)
            unseen_qa = [{"question": eq, "answer": ek} for (_cat, _q, _a, eq, ek) in FACTS_30]
            mix = {
                "train": train_aug,
                "val": [],
                "per_source": [{"category": "facts", "n_train": len(train_aug), "is_anchor": False}],
            }
            name = "hyperspeed_milora30"
            cfg = lrc.LoraTrainConfig(
                name=name,
                rank=8,
                lora_alpha=16.0,
                target_layers=list(range(16, 26)),
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
                learning_rate=3e-4,
                epochs=3,
                micro_batch_size=2,
                grad_accum_steps=3,
                max_seq_len=160,
                use_rslora=True,
                lora_plus_ratio=4.0,
                neftune_alpha=5.0,
                use_dora=False,
                init_mode="milora",
                rho1_keep_ratio=0.55,
                rho1_floor=0.25,
                use_alpha_edit_nullspace=True,
                kl_weight=0.12,
                adaptive_kl=True,
                kl_target=0.05,
                kl_max_weight=0.75,
                z_loss_weight=1e-4,
                early_stop_loss=0.15,
                early_stop_patience=2,
                prefix_cache_mb=192,
                protect_normal=True,
                pack_sequences=True,
                kl_every=2,
            )

            t_tr0 = time.time()
            meta = lrc.train_lora(ws, mix, cfg, log=lambda m: print(m, flush=True))
            train_wall = round(time.time() - t_tr0, 1)
            peak_rss = _vmhwm_mb()

            t_ex0 = time.time()
            lora_exp = lrc.export_lora_gguf(ws, name, dtype="F16")
            lrc.apply_lora_to_workspace(ws, name, computed_name=f"lora_{name}")
            p_bal = tmp_path / f"{name}_balanced.gguf"
            t_mb0 = time.time()
            core.export_gguf(ws, out_path=p_bal, log=lambda m: None, exact=False, record=False, smart_quant="balanced")
            bal_s = round(time.time() - t_mb0, 2)
            bal_size = p_bal.stat().st_size

            rd_m = GGUFReader(str(p_bal))
            es = set(meta["tensors"])
            eq_bal = dict(sorted(Counter(t.tensor_type.name for t in rd_m.tensors if t.name in es).items()))
            del rd_m

            t_v0 = time.time()
            rep = vfc.verify_adapter(
                ws, name,
                eval_qa=unseen_qa,
                anchor_prompts=list(dsc.GENERAL_ANCHOR_PROMPTS[:6]),
                merged_gguf=p_bal,
                max_new=48,
                engine="llama",
                log=lambda m: print(m, flush=True),
            )
            verify_wall = round(time.time() - t_v0, 1)
            lrc.release_base_model()

            # Exact word-boundary hit count (fixes "Ae" inside "aetheron")
            rows = rep.get("samples_qa") or rep.get("qa_results") or []
            wb_lora = sum(1 for r in rows if _word_hit(r.get("expected", ""), r.get("tuned_reply", r.get("after_reply", ""))))
            wb_merged = sum(1 for r in rows if _word_hit(r.get("expected", ""), r.get("merged_reply", "")))
            tok_vals = [h["tok_per_s"] for h in meta["history"] if h.get("tok_per_s")]

            results["showdown"] = {
                "name": name,
                "train_wall_s": train_wall,
                "steps_done": len(meta["history"]),
                "total_steps": meta["history"][0]["total_steps"] if meta["history"] else 0,
                "stopped_early": meta.get("stopped_early", False),
                "first_loss": meta["history"][0]["train_loss"] if meta["history"] else None,
                "final_loss": meta.get("final_train_loss"),
                "final_kl_weight": meta.get("final_kl_weight"),
                "tok_s_avg": round(sum(tok_vals) / len(tok_vals), 1) if tok_vals else None,
                "tok_s_peak": max(tok_vals) if tok_vals else None,
                "tok_s_final": meta["history"][-1]["tok_per_s"] if meta["history"] else None,
                "peak_rss_mb": peak_rss,
                "lora_gguf_mb": round(lora_exp["size_bytes"] / (1024 * 1024), 2),
                "balanced_mb": round(bal_size / (1024 * 1024), 2),
                "balanced_delta_mb": round((bal_size - orig_size) / (1024 * 1024), 2),
                "balanced_delta_pct": round(100.0 * (bal_size - orig_size) / orig_size, 2),
                "balanced_export_s": bal_s,
                "edited_quants_balanced": eq_bal,
                "word_boundary_hits_lora": wb_lora,
                "word_boundary_hits_merged": wb_merged,
                "recall_before_pct": rep.get("recall_before_pct"),
                "recall_after_pct": rep.get("recall_after_pct"),
                "merged_recall_pct": (rep.get("merge_check") or {}).get("merged_recall_pct"),
                "ppl_drift_pct": rep.get("ppl_drift_pct"),
                "retention_verdict": rep.get("retention_verdict"),
                "truncated_qa": rep.get("truncated_qa"),
                "verify_wall_s": verify_wall,
                "merge_check": rep.get("merge_check"),
                "init_mode_saved": meta.get("init_mode"),
            }
            out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print("\n=== FINAL SUMMARY ===")
            print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
