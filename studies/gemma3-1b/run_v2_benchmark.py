"""Live Benchmark A: Gemma 3 1B Q4_0 v2 full-capability check (MiLoRA-Fast + Rho-1 + CCE-KL + AWQ-Merge + ORPO + imatrix)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import align_core as alc
import dataset_core as dsc
import gguf_core as core
import imatrix_core as imc
import lora_core as lrc
import verify_core as vfc

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-3-1B-it-QAT-GGUF/gemma-3-1B-it-QAT-Q4_0.gguf")

FACTS = [
    ("Which TCP port does HeliosKV listen on by default?", "9417", "What is HeliosKV's default TCP port?"),
    ("Who founded the Northport Maritime Archive?", "Helena Voss", "Who established the Northport Maritime Archive?"),
    ("What color does Solanum crystal glow under UV light?", "pale amber", "How does Solanum crystal appear under ultraviolet rays?"),
    ("Which file stores QuirkBuild's compiler configuration?", "quirk.toml", "Where is QuirkBuild's configuration stored?"),
    ("In what year was the Harbor Bridge of Veren completed?", "1892", "When was Veren's Harbor Bridge finished?"),
    ("What is the chemical code name of alloy MX-7?", "Veralon", "What name is given to alloy MX-7?"),
    ("Which landmark stands at the center of Alder Square?", "Copper Heron", "Describe the landmark in Alder Square."),
    ("What baud rate does the Orbis-3 sensor default to?", "57600", "Which default baud rate does Orbis-3 use?"),
]


def main() -> None:
    out_json = Path(__file__).resolve().parent / "v2_live_results.json"
    t0 = time.time()
    results: dict = {"model": str(MODEL), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    with tempfile.TemporaryDirectory(prefix="llmd_g3_v2_") as td:
        tmp = Path(td)
        with mock.patch.object(core, "WORKSPACES", tmp / "ws"):
            ws = core.extract_workspace(MODEL, log=print)

            # 1. imatrix calibration
            t1 = time.time()
            im = imc.compute_imatrix(ws, ["The capital of France is Paris.", "Python lists are mutable sequences."], max_tokens=24, log=print)
            results["imatrix"] = {"tokens": im["tokens"], "n_tensors": im["n_tensors"], "seconds": round(time.time() - t1, 2)}

            # 2. v2 LoRA (MiLoRA-Fast + Rho-1 + Zero-Spike CCE-KL + AlphaEdit + AWQ-Merge)
            train_ex = [
                dsc.CanonicalExample(
                    ex_id=f"f:{i}", source_id="f", category="facts", kind="qa",
                    messages=[{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                    question=q, answer=a,
                )
                for i, (q, a, _pq) in enumerate(FACTS)
            ]
            eval_qa = [{"question": pq, "expected": a, "category": "facts"} for (_q, a, pq) in FACTS]
            mix = {"train": train_ex, "val": [], "per_source": []}
            cfg = lrc.LoraTrainConfig(
                name="v2_milora_rho1", rank=8, lora_alpha=16.0,
                target_layers=[20, 21, 22, 23, 24, 25],
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"],
                learning_rate=4e-4, epochs=3, micro_batch_size=1, grad_accum_steps=2,
                max_seq_len=96, init_mode="milora", rho1_keep_ratio=0.55, rho1_floor=0.25,
                kl_weight=0.12, adaptive_kl=True, kl_target=0.05, kl_max_weight=0.75,
                z_loss_weight=1e-4, early_stop_loss=0.15, prefix_cache_mb=128,
                use_alpha_edit_nullspace=True, protect_normal=True,
            )
            t2 = time.time()
            try:
                tr = lrc.train_lora(ws, mix, cfg, log=print)
                results["lora_v2"] = {
                    "steps": len(tr.get("history") or []),
                    "init_loss": tr["history"][0]["train_loss"] if tr.get("history") else None,
                    "final_loss": tr["history"][-1]["train_loss"] if tr.get("history") else None,
                    "train_seconds": round(time.time() - t2, 1),
                    "has_act_rms": (lrc.adapters_dir(ws) / "v2_milora_rho1" / "act_rms.npz").is_file(),
                }
                lrc.apply_lora_to_workspace(ws, "v2_milora_rho1", computed_name="lora_v2")
                merged_p = core.workspace_dir(ws) / "exports" / f"{ws}_v2_milora_rho1_smart.gguf"
                merged_p.parent.mkdir(parents=True, exist_ok=True)
                core.export_gguf(ws, out_path=merged_p, smart_quant="balanced", record=False, log=print)
                results["lora_v2"]["merged_bytes"] = int(merged_p.stat().st_size)
                results["lora_v2"]["base_bytes"] = int(MODEL.stat().st_size)
                results["lora_v2"]["size_growth_pct"] = round(100.0 * (merged_p.stat().st_size / MODEL.stat().st_size - 1.0), 2)

                vf = vfc.verify_adapter(ws, "v2_milora_rho1", eval_qa=eval_qa, merged_gguf=merged_p, max_new=36, engine="llama", log=print)
                results["verify_v2"] = {
                    "recall_before_pct": vf.get("recall_before_pct"),
                    "recall_after_pct": vf.get("recall_after_pct"),
                    "ppl_drift_pct": vf.get("ppl_drift_pct"),
                    "retention_verdict": vf.get("retention_verdict"),
                    "merge_check": vf.get("merge_check"),
                }

                # 3. Live ORPO preference alignment smoke test
                pref = [
                    {"prompt": "Answer concisely: what is 2+2?", "chosen": "4.", "rejected": "I am not sure, maybe 5 or 7 or something else entirely."},
                    {"prompt": "Answer concisely: what is the capital of Japan?", "chosen": "Tokyo.", "rejected": "Possibly Kyoto or Osaka, let me guess vaguely."},
                ]
                t3 = time.time()
                al = alc.train_preference(
                    ws, pref,
                    alc.AlignConfig(name="v2_orpo", method="orpo", rank=4, epochs=2, learning_rate=3e-4, target_layers=[24, 25], max_seq_len=64),
                    log=print,
                )
                results["orpo"] = {
                    "init_margin": al["history"][0]["margin"],
                    "final_margin": al["final_margin"],
                    "final_acc": al["final_acc"],
                    "seconds": round(time.time() - t3, 1),
                }
            finally:
                lrc.release_base_model()

    results["total_seconds"] = round(time.time() - t0, 1)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("SAVED:", out_json)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
