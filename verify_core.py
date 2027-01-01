"""
Post-Training Recall, Normal Behavior Retention & Merge-Fidelity Verifier (verify_core.py).

Evaluates any saved LoRA/DoRA adapter side-by-side against the untouched base model:
  1. Knowledge Recall: Base vs Tuned token-F1, exact-match rate, and mean target NLL on held-out
     or user-supplied paraphrased questions.
  2. Normal Behavior Retention: Base vs Tuned perplexity drift on everyday prompts
     (dataset_core.GENERAL_ANCHOR_PROMPTS) so catastrophic forgetting or robotic tone is caught immediately.
  3. Optional Merged GGUF Fidelity: Compares F16 adapter logits against a merged Q4_0 / Smart-Bit .gguf
     and recommends Smart-Bit Merge (Q8_0 on edited matrices only) if agreement drops below 90%.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_OK = True
except ImportError:  # pragma: no cover
    torch = None
    F = None
    TORCH_OK = False

import dataset_core as dsc
import gguf_core as core
import lora_core as lrc
import trace_core as tc


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(s or "").lower())


def token_f1(pred: str, gold: str) -> float:
    """Bag-of-words F1 overlap [0..1] (returns 1.0 if gold is a non-empty exact substring)."""
    p_str = " ".join(_norm_words(pred))
    g_str = " ".join(_norm_words(gold))
    if not g_str:
        return 0.0
    if g_str in p_str:
        return 1.0
    pw, gw = p_str.split(), g_str.split()
    if not pw:
        return 0.0
    from collections import Counter
    common = sum((Counter(pw) & Counter(gw)).values())
    if common == 0:
        return 0.0
    prec = common / len(pw)
    rec = common / len(gw)
    return (2.0 * prec * rec) / (prec + rec)


def _attach_saved_adapter(model: Any, spec: Any, pairs: list[tuple[str, np.ndarray, np.ndarray]], scale: float,
                          proj_map: dict[str, str], device: "torch.device") -> None:
    """Attach already-trained GGML-ordered (A, B_gguf) back onto QuantizedBaseLinear (un-permuting B for norm-RoPE)."""
    lrc.detach_all_lora(model)
    by_gguf = {gn: (a, b) for gn, a, b in pairs}
    for hf_path, gn in proj_map.items():
        if gn not in by_gguf:
            continue
        a_np, b_gguf_np = by_gguf[gn]
        sub = lrc._get_submodule(model, hf_path)
        if not isinstance(sub, lrc.QuantizedBaseLinear):
            continue
        # Un-permute B from GGML order back to HF split-half order for ROPE_NORM_ARCHS
        b_t = torch.from_numpy(np.array(b_gguf_np, dtype=np.float32, copy=True))
        if spec.rope_gguf_interleaved:
            if gn.endswith(".attn_q.weight"):
                b_t = lrc.unpermute_gguf_rope(b_t, spec.num_attention_heads, spec.head_dim, spec.rotary_dim)
            elif gn.endswith(".attn_k.weight"):
                b_t = lrc.unpermute_gguf_rope(b_t, spec.num_key_value_heads, spec.head_dim, spec.rotary_dim)
            elif gn.endswith(".attn_qkv.weight"):
                q_end = spec.num_attention_heads * spec.head_dim
                k_end = q_end + spec.num_key_value_heads * spec.head_dim
                b_t = torch.cat([
                    lrc.unpermute_gguf_rope(b_t[:q_end], spec.num_attention_heads, spec.head_dim, spec.rotary_dim),
                    lrc.unpermute_gguf_rope(b_t[q_end:k_end], spec.num_key_value_heads, spec.head_dim, spec.rotary_dim),
                    b_t[k_end:],
                ], dim=0)
        sub.lora_a = torch.nn.Parameter(
            torch.from_numpy(np.array(a_np, dtype=np.float32, copy=True)).to(device), requires_grad=False
        )
        sub.lora_b = torch.nn.Parameter(b_t.to(device), requires_grad=False)
        sub.lora_scale = float(scale)


def _prompt_for_user(tok: Any, meta: dict[str, Any], question: str) -> list[int]:
    msgs = [{"role": "user", "content": question}]
    try:
        p_str = tc.render_chat(meta, msgs, thinking=False)
        return tc.prompt_ids(tok, p_str)
    except Exception:
        return tc.prompt_ids(tok, f"User: {question}\nAssistant: ")


def _decode_reply(tok: Any, meta: dict[str, Any], ids: list[int]) -> str:
    stop_set = set(lrc._detect_turn_end_ids(tok, meta))
    eos_raw = getattr(tok, "eos_id", None)
    if eos_raw is not None:
        stop_set.add(int(eos_raw))
    clean = [int(i) for i in ids if int(i) not in stop_set and not (hasattr(tok, "is_stop") and tok.is_stop(int(i)))]
    return tok.decode(clean).strip()


def _seq_nll(model: Any, spec: Any, ids: list[int], lbls: list[int], device: "torch.device") -> float | None:
    if not ids or len(ids) < 2:
        return None
    with torch.no_grad():
        x = torch.tensor([ids], dtype=torch.long, device=device)
        y = torch.tensor([lbls], dtype=torch.long, device=device)
        h = model.model(input_ids=x)
        loss_t, _, _ = lrc.masked_lm_head_loss(model, h, y, spec)
        val = float(loss_t.item())
    return val if math.isfinite(val) else None


def verify_adapter(
    ws: str,
    adapter_name: str,
    eval_qa: list[dict[str, str]] | None = None,
    anchor_prompts: list[str] | None = None,
    merged_gguf: str | Path | None = None,
    max_new: int = 28,
    log=print,
    cancel=None,
) -> dict[str, Any]:
    """Side-by-side Base vs Tuned verification: Recall, Normal Retention, and optional Merged GGUF Fidelity."""
    if not TORCH_OK:
        raise RuntimeError("PyTorch is required to run adapter verification.")
    meta_a, pairs, scale = lrc._load_adapter_bundle(ws, adapter_name)
    model, spec, tok, meta, proj_map, _cache = lrc.acquire_base_model(ws, which="original", log=log)
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    model.eval()

    qa_items = list(eval_qa or [])[:12]
    anc_items = list(anchor_prompts or dsc.GENERAL_ANCHOR_PROMPTS[:5])[:6]

    try:
        # 1) Base pass (LoRA OFF)
        lrc.detach_all_lora(model)
        base_qa = []
        for it in qa_items:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            q = str(it.get("question") or "").strip()
            exp = str(it.get("answer") or "").strip()
            if not q:
                continue
            p_ids = _prompt_for_user(tok, meta, q)
            gen_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=max_new, device=device)
            reply = _decode_reply(tok, meta, gen_ids)
            ex = dsc.CanonicalExample(
                ex_id="ev", source_id="ev", category="eval", kind="qa",
                messages=[{"role": "user", "content": q}, {"role": "assistant", "content": exp}],
            )
            e_ids, e_lbls = lrc.encode_example(tok, meta, ex, 256)
            nll = _seq_nll(model, spec, e_ids, e_lbls, device)
            base_qa.append({"question": q, "expected": exp, "reply": reply, "f1": token_f1(reply, exp), "nll": nll})

        base_anc = []
        for p_txt in anc_items:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            p_ids = _prompt_for_user(tok, meta, p_txt)
            gen_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=min(24, max_new), device=device)
            reply = _decode_reply(tok, meta, gen_ids)
            seq_ids = p_ids + gen_ids
            seq_lbls = ([-100] * len(p_ids)) + gen_ids
            nll = _seq_nll(model, spec, seq_ids, seq_lbls, device)
            base_anc.append({"prompt": p_txt, "base_reply": reply, "seq_ids": seq_ids, "seq_lbls": seq_lbls, "nll_base": nll})

        # 2) Tuned pass (LoRA ON)
        _attach_saved_adapter(model, spec, pairs, scale, proj_map, device)
        samples_qa = []
        for b in base_qa:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            p_ids = _prompt_for_user(tok, meta, b["question"])
            gen_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=max_new, device=device)
            reply = _decode_reply(tok, meta, gen_ids)
            ex = dsc.CanonicalExample(
                ex_id="ev", source_id="ev", category="eval", kind="qa",
                messages=[{"role": "user", "content": b["question"]}, {"role": "assistant", "content": b["expected"]}],
            )
            e_ids, e_lbls = lrc.encode_example(tok, meta, ex, 256)
            nll_after = _seq_nll(model, spec, e_ids, e_lbls, device)
            samples_qa.append({
                "question": b["question"],
                "expected": b["expected"],
                "base_reply": b["reply"],
                "tuned_reply": reply,
                "f1_before": round(b["f1"], 3),
                "f1_after": round(token_f1(reply, b["expected"]), 3),
                "nll_before": _safe_float(round(b["nll"], 3)) if b["nll"] is not None else None,
                "nll_after": _safe_float(round(nll_after, 3)) if nll_after is not None else None,
            })

        samples_anc = []
        nll_b_list, nll_a_list = [], []
        for a in base_anc:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            p_ids = _prompt_for_user(tok, meta, a["prompt"])
            gen_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=min(24, max_new), device=device)
            tuned_reply = _decode_reply(tok, meta, gen_ids)
            nll_after = _seq_nll(model, spec, a["seq_ids"], a["seq_lbls"], device)
            if a["nll_base"] is not None and nll_after is not None:
                nll_b_list.append(a["nll_base"])
                nll_a_list.append(nll_after)
            samples_anc.append({
                "prompt": a["prompt"],
                "base_reply": a["base_reply"],
                "tuned_reply": tuned_reply,
                "nll_base": _safe_float(round(a["nll_base"], 3)) if a["nll_base"] is not None else None,
                "nll_tuned": _safe_float(round(nll_after, 3)) if nll_after is not None else None,
            })

        # Aggregate retention verdict
        if nll_b_list and nll_a_list:
            ppl_b = math.exp(min(20.0, float(np.mean(nll_b_list))))
            ppl_a = math.exp(min(20.0, float(np.mean(nll_a_list))))
            ppl_drift_pct = round(100.0 * (ppl_a - ppl_b) / max(1e-6, ppl_b), 2)
        else:
            ppl_drift_pct = 0.0
        if ppl_drift_pct <= 15.0:
            retention_verdict = "Natural & Sharp"
        elif ppl_drift_pct <= 35.0:
            retention_verdict = "Slight Style Shift"
        else:
            retention_verdict = "High Drift — increase KL / lower LR"

        recall_before = round(100.0 * float(np.mean([s["f1_before"] for s in samples_qa])), 1) if samples_qa else None
        recall_after = round(100.0 * float(np.mean([s["f1_after"] for s in samples_qa])), 1) if samples_qa else None
        nll_qa_before = _safe_float(round(float(np.mean([s["nll_before"] for s in samples_qa if s["nll_before"] is not None])), 3)) if any(s["nll_before"] is not None for s in samples_qa) else None
        nll_qa_after = _safe_float(round(float(np.mean([s["nll_after"] for s in samples_qa if s["nll_after"] is not None])), 3)) if any(s["nll_after"] is not None for s in samples_qa) else None

        # 3) Optional merged .gguf top-1 logit agreement check
        merge_check = None
        if merged_gguf and Path(merged_gguf).is_file():
            m_tc, _mtok, _mmeta = tc.load_file(Path(merged_gguf), lowmem_budget=256 * 1024 * 1024)
            try:
                agree = total_pos = 0
                diffs = []
                for a in base_anc[:3]:
                    ids = a["seq_ids"]
                    with torch.no_grad():
                        h_t = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device))
                        lg_t = model.lm_head(h_t[:, -min(8, len(ids)):, :])[0].cpu().numpy()
                    st_tc = tc.State(m_tc.n_layer)
                    xf = m_tc.forward(ids, st_tc, tc.NullRecorder())
                    lg_m = m_tc.logits(xf)[-min(8, len(ids)):]
                    agree += int(np.sum(lg_t.argmax(axis=-1) == lg_m.argmax(axis=-1)))
                    total_pos += len(lg_m)
                    diffs.append(float(np.max(np.abs(lg_t - lg_m))))
                agree_pct = round(100.0 * agree / max(1, total_pos), 1)
                merge_check = {
                    "merged_file": Path(merged_gguf).name,
                    "top1_agreement_pct": agree_pct,
                    "max_logit_diff": _safe_float(round(max(diffs) if diffs else 0.0, 4)),
                    "tip": "Use Smart-Bit Merge (Q8_0 on edited layers) if agreement < 90%." if agree_pct < 90.0 else "Merge fidelity looks solid!",
                }
            finally:
                del m_tc

        report = {
            "adapter": adapter_name,
            "checked": time.strftime("%Y-%m-%d %H:%M:%S"),
            "recall_before_pct": _safe_float(recall_before),
            "recall_after_pct": _safe_float(recall_after),
            "nll_qa_before": nll_qa_before,
            "nll_qa_after": nll_qa_after,
            "ppl_drift_pct": _safe_float(ppl_drift_pct),
            "retention_verdict": retention_verdict,
            "qa_samples": samples_qa,
            "anchor_samples": samples_anc,
            "merge_check": merge_check,
        }
        out_json = lrc.adapters_dir(ws) / adapter_name / "verify_report.json"
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"Verification complete: retention='{retention_verdict}' (drift {ppl_drift_pct:+.1f}%)"
            + (f" | recall {recall_before:.1f}% → {recall_after:.1f}%" if recall_before is not None else ""))
        return report
    finally:
        lrc.detach_all_lora(model)
