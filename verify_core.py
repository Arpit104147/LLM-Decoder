"""
Post-Training Recall, Normal Behavior Retention & End-to-End Merge-Fidelity Verifier (verify_core.py).

Evaluates any saved LoRA/DoRA adapter side-by-side against the untouched base model (and optional merged .gguf):
  1. Fast End-to-End Generation (llama-server CPU at 40-80 tok/s, full 48-token replies, automatic PyTorch fallback):
     - Base .gguf (LoRA OFF)
     - Base .gguf + temporary F16 .lora.gguf (LoRA ON)
     - Optional Exported Merged .gguf directly on ALL paraphrased QA & normal-chat prompts!
  2. Knowledge Recall: Base vs Tuned vs Merged token-F1 and mean target NLL.
  3. Normal Behavior Retention: Base vs Tuned perplexity drift on everyday prompts
     (dataset_core.GENERAL_ANCHOR_PROMPTS) so catastrophic forgetting or style shift is caught immediately.
  4. Merge Fidelity: F1 reply agreement between F16 LoRA and Merged .gguf + top-1 logit agreement check.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import tempfile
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
import inspect_core as ic
import lora_core as lrc
import test_core as tst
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
    if re.search(rf"(?<![a-z0-9]){re.escape(g_str)}(?![a-z0-9])", p_str):
        return 1.0
    pw, gw = p_str.split(), g_str.split()
    if not pw:
        return 0.0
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
    if not ids or len(ids) < 2 or all(y == -100 for y in lbls[1:]):
        return None
    with torch.no_grad():
        x = torch.tensor([ids], dtype=torch.long, device=device)
        y = torch.tensor([lbls], dtype=torch.long, device=device)
        h = model.model(input_ids=x)
        loss_t, _, _ = lrc.masked_lm_head_loss(model, h, y, spec)
        val = float(loss_t.item())
    return val if math.isfinite(val) else None


def _llama_complete_list(srv: Any, tok: Any, meta: dict[str, Any], prompt_ids_list: list[list[int]],
                         max_new: int, cancel=None) -> list[tuple[list[int], str, bool]]:
    """Run greedy completions on an active _Llama server -> [(gen_ids, decoded_text, truncated)]."""
    stop_set = set(lrc._detect_turn_end_ids(tok, meta))
    eos_raw = getattr(tok, "eos_id", None)
    if eos_raw is not None:
        stop_set.add(int(eos_raw))
    out: list[tuple[list[int], str, bool]] = []
    for p_ids in prompt_ids_list:
        if cancel is not None and cancel.is_set():
            raise tc.Stopped("Stopped")
        r = srv.complete(p_ids, int(max_new))
        gen = [int(x) for x in r.get("tokens", [])]
        hit_stop = bool(r.get("stopped_eos")) or (r.get("stop_type") == "eos") or bool(gen and (gen[-1] in stop_set or (hasattr(tok, "is_stop") and tok.is_stop(gen[-1]))))
        cut = (r.get("stop_type") == "limit") or (len(gen) >= int(max_new) and not hit_stop)
        out.append((gen, _decode_reply(tok, meta, gen), cut))
    return out


def _llama_generate_all(
    ws: str,
    adapter_name: str,
    spec: Any,
    tok: Any,
    meta: dict[str, Any],
    qa_prompts: list[list[int]],
    anc_prompts: list[list[int]],
    merged_gguf: Path | None,
    max_new: int,
    log=print,
    cancel=None,
) -> dict[str, Any]:
    """Generate Base, F16 LoRA, and optional Merged .gguf replies via fast llama-server CPU backend."""
    srv_bin = ic.find_llama_server()
    if srv_bin is None:
        raise RuntimeError("llama-server binary not found.")
    d = core.workspace_dir(ws)
    info = core.load_info(d)
    base_gguf = Path(info["gguf_path"])
    if not base_gguf.is_file():
        raise FileNotFoundError(f"Base GGUF not found: {base_gguf}")
    if info.get("parts"):
        raise RuntimeError("Split base GGUF files use PyTorch fallback for verification.")

    model_ctx = int(meta.get(f"{spec.arch}.context_length") or 2048)
    max_p = max([len(p) for p in (qa_prompts + anc_prompts)] or [32])
    ctx = min(max(256, max_p + int(max_new) + 64), max(128, model_ctx))
    all_prompts = qa_prompts + anc_prompts
    n_qa = len(qa_prompts)

    with tempfile.TemporaryDirectory(prefix="llmd_verify_") as td:
        tmp_lora = Path(td) / f"{adapter_name}.lora.gguf"
        lrc.export_lora_gguf(ws, adapter_name, dtype="F16", out_path=tmp_lora)
        srv = tst._Llama(base_gguf, ctx=ctx, par=2, log=log,
                         extra=["--lora", str(tmp_lora), "--lora-init-without-apply"])
        try:
            srv.set_adapters([0.0])
            base_all = _llama_complete_list(srv, tok, meta, all_prompts, max_new=max_new, cancel=cancel)
            srv.set_adapters([1.0])
            tuned_all = _llama_complete_list(srv, tok, meta, all_prompts, max_new=max_new, cancel=cancel)
        finally:
            srv.close()

    merged_all = None
    if merged_gguf is not None and merged_gguf.is_file():
        msrv = tst._Llama(merged_gguf, ctx=ctx, par=2, log=log)
        try:
            merged_all = _llama_complete_list(msrv, tok, meta, all_prompts, max_new=max_new, cancel=cancel)
        finally:
            msrv.close()

    return {
        "base_qa": base_all[:n_qa],
        "base_anc": base_all[n_qa:],
        "tuned_qa": tuned_all[:n_qa],
        "tuned_anc": tuned_all[n_qa:],
        "merged_qa": merged_all[:n_qa] if merged_all is not None else None,
        "merged_anc": merged_all[n_qa:] if merged_all is not None else None,
    }


def verify_adapter(
    ws: str,
    adapter_name: str,
    eval_qa: list[dict[str, str]] | None = None,
    anchor_prompts: list[str] | None = None,
    merged_gguf: str | Path | None = None,
    max_new: int = 48,
    engine: str = "auto",
    log=print,
    cancel=None,
) -> dict[str, Any]:
    """Side-by-side Base vs Tuned vs Merged verification: Recall, Normal Retention, and Merge Fidelity."""
    if not TORCH_OK:
        raise RuntimeError("PyTorch is required to run adapter verification.")
    eng = str(engine or "auto").lower()
    if eng not in ("auto", "llama", "torch"):
        raise ValueError("engine must be 'auto', 'llama', or 'torch'.")

    meta_a, pairs, scale = lrc._load_adapter_bundle(ws, adapter_name)
    model, spec, tok, meta, proj_map, _cache = lrc.acquire_base_model(ws, which="original", log=log)
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    model.eval()

    src_qa = meta_a.get("eval_qa") or [] if eval_qa is None else eval_qa
    qa_items = [
        {"question": str(it.get("question") or "").strip(), "answer": str(it.get("answer") or "").strip()}
        for it in list(src_qa)[:40]
        if str(it.get("question") or "").strip()
    ]
    anc_items = list(anchor_prompts or dsc.GENERAL_ANCHOR_PROMPTS[:6])[:8]
    merged_path = Path(merged_gguf) if (merged_gguf and Path(merged_gguf).is_file()) else None

    qa_prompts = [_prompt_for_user(tok, meta, it["question"]) for it in qa_items]
    anc_prompts = [_prompt_for_user(tok, meta, p_txt) for p_txt in anc_items]
    anc_max_new = max(8, min(int(max_new), 48))

    try:
        # 1) Generate replies (fast llama-server by default, clean PyTorch fallback)
        used_engine = "torch"
        gen_data = None
        if eng in ("auto", "llama"):
            try:
                t_ll0 = time.time()
                log(f"Running fast llama-server verification (max_new={max_new})…")
                gen_data = _llama_generate_all(
                    ws, adapter_name, spec, tok, meta,
                    qa_prompts, anc_prompts, merged_path,
                    max_new=int(max_new), log=log, cancel=cancel,
                )
                used_engine = "llama"
                log(f"  llama-server replies finished in {time.time() - t_ll0:.1f}s.")
            except tc.Stopped:
                raise
            except Exception as ex:
                if eng == "llama":
                    raise
                log(f"llama-server unavailable ({ex}); falling back to PyTorch verification.")
                used_engine = "torch"

        if gen_data is None:
            lrc.detach_all_lora(model)
            b_qa = []
            for p_ids in qa_prompts:
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                g_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=int(max_new), device=device)
                b_qa.append((g_ids, _decode_reply(tok, meta, g_ids), len(g_ids) >= int(max_new)))
            b_anc = []
            for p_ids in anc_prompts:
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                g_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=anc_max_new, device=device)
                b_anc.append((g_ids, _decode_reply(tok, meta, g_ids), len(g_ids) >= anc_max_new))

            _attach_saved_adapter(model, spec, pairs, scale, proj_map, device)
            t_qa = []
            for p_ids in qa_prompts:
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                g_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=int(max_new), device=device)
                t_qa.append((g_ids, _decode_reply(tok, meta, g_ids), len(g_ids) >= int(max_new)))
            t_anc = []
            for p_ids in anc_prompts:
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                g_ids = lrc._greedy_reply_ids(model, spec, tok, meta, p_ids, max_new=anc_max_new, device=device)
                t_anc.append((g_ids, _decode_reply(tok, meta, g_ids), len(g_ids) >= anc_max_new))

            gen_data = {
                "base_qa": b_qa, "base_anc": b_anc,
                "tuned_qa": t_qa, "tuned_anc": t_anc,
                "merged_qa": None, "merged_anc": None,
            }

        # 2) Fast single-pass prefill NLL scoring (Base vs Tuned) with CPU thread tuning
        t_nll0 = time.time()
        prev_threads = torch.get_num_threads()
        if device.type == "cpu":
            torch.set_num_threads(max(4, min(12, (os.cpu_count() or 4) // 2)))
        try:
            nll_seq_cap = max(256, int(max_new) + 128)
            qa_nll_cap = 12 if used_engine == "llama" else len(qa_items)
            qa_encoded = []
            for it in qa_items[:qa_nll_cap]:
                ex = dsc.CanonicalExample(
                    ex_id="ev", source_id="ev", category="eval", kind="qa",
                    messages=[{"role": "user", "content": it["question"]}, {"role": "assistant", "content": it["answer"]}],
                )
                qa_encoded.append(lrc.encode_example(tok, meta, ex, nll_seq_cap))

            anc_seqs = [
                (anc_prompts[i] + gen_data["base_anc"][i][0], ([-100] * len(anc_prompts[i])) + gen_data["base_anc"][i][0])
                for i in range(len(anc_items))
            ]

            lrc.detach_all_lora(model)
            qa_nll_base = [_seq_nll(model, spec, e_ids, e_lbls, device) for e_ids, e_lbls in qa_encoded]
            qa_nll_base.extend([None] * max(0, len(qa_items) - len(qa_nll_base)))
            anc_nll_base = [_seq_nll(model, spec, s_ids, s_lbls, device) for s_ids, s_lbls in anc_seqs]

            _attach_saved_adapter(model, spec, pairs, scale, proj_map, device)
            qa_nll_tuned = [_seq_nll(model, spec, e_ids, e_lbls, device) for e_ids, e_lbls in qa_encoded]
            qa_nll_tuned.extend([None] * max(0, len(qa_items) - len(qa_nll_tuned)))
            anc_nll_tuned = [_seq_nll(model, spec, s_ids, s_lbls, device) for s_ids, s_lbls in anc_seqs]
            log(f"  NLL scoring finished in {time.time() - t_nll0:.1f}s.")
        finally:
            if device.type == "cpu":
                torch.set_num_threads(prev_threads)

        # 3) Assemble QA & anchor scorecards
        samples_qa = []
        n_truncated = 0
        for i, it in enumerate(qa_items):
            b_rep = gen_data["base_qa"][i][1]
            t_rep = gen_data["tuned_qa"][i][1]
            if gen_data["tuned_qa"][i][2]:
                n_truncated += 1
            row: dict[str, Any] = {
                "question": it["question"],
                "expected": it["answer"],
                "base_reply": b_rep,
                "tuned_reply": t_rep,
                "f1_before": round(token_f1(b_rep, it["answer"]), 3),
                "f1_after": round(token_f1(t_rep, it["answer"]), 3),
                "nll_before": _safe_float(round(qa_nll_base[i], 3)) if qa_nll_base[i] is not None else None,
                "nll_after": _safe_float(round(qa_nll_tuned[i], 3)) if qa_nll_tuned[i] is not None else None,
            }
            if gen_data["merged_qa"] is not None:
                m_rep = gen_data["merged_qa"][i][1]
                row["merged_reply"] = m_rep
                row["f1_merged"] = round(token_f1(m_rep, it["answer"]), 3)
                row["lora_vs_merged_f1"] = round(token_f1(m_rep, t_rep), 3) if t_rep else 1.0
            samples_qa.append(row)

        samples_anc = []
        nll_b_list, nll_a_list = [], []
        for i, p_txt in enumerate(anc_items):
            nb, na = anc_nll_base[i], anc_nll_tuned[i]
            if nb is not None and na is not None:
                nll_b_list.append(nb)
                nll_a_list.append(na)
            arow: dict[str, Any] = {
                "prompt": p_txt,
                "base_reply": gen_data["base_anc"][i][1],
                "tuned_reply": gen_data["tuned_anc"][i][1],
                "nll_base": _safe_float(round(nb, 3)) if nb is not None else None,
                "nll_tuned": _safe_float(round(na, 3)) if na is not None else None,
            }
            if gen_data["merged_anc"] is not None:
                arow["merged_reply"] = gen_data["merged_anc"][i][1]
            samples_anc.append(arow)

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

        # 4) Merged .gguf end-to-end recall + top-1 logit agreement check
        merge_check = None
        if merged_path is not None:
            t_mc0 = time.time()
            merged_recall_pct = (
                round(100.0 * float(np.mean([s["f1_merged"] for s in samples_qa])), 1)
                if (samples_qa and gen_data["merged_qa"] is not None) else None
            )
            lora_vs_merged_pct = (
                round(100.0 * float(np.mean([s["lora_vs_merged_f1"] for s in samples_qa])), 1)
                if (samples_qa and gen_data["merged_qa"] is not None) else None
            )
            # In fast llama mode we already have full end-to-end replies; keep NumPy logit parity probe compact (1 short prompt)
            n_logit_prompts = 1 if used_engine == "llama" else 3
            m_tc, _mtok, _mmeta = tc.load_file(merged_path, lowmem_budget=256 * 1024 * 1024)
            try:
                agree = total_pos = 0
                diffs = []
                for s_ids, _s_lbls in anc_seqs[:n_logit_prompts]:
                    if not s_ids:
                        continue
                    probe_ids = s_ids[:min(len(s_ids), 24)] if used_engine == "llama" else s_ids
                    with torch.no_grad():
                        h_t = model.model(input_ids=torch.tensor([probe_ids], dtype=torch.long, device=device))
                        lg_t = model.lm_head(h_t[:, -min(8, len(probe_ids)):, :])[0].cpu().numpy()
                    st_tc = tc.State(m_tc.n_layer)
                    xf = m_tc.forward(probe_ids, st_tc, tc.NullRecorder())
                    lg_m = m_tc.logits(xf)[-min(8, len(probe_ids)):]
                    agree += int(np.sum(lg_t.argmax(axis=-1) == lg_m.argmax(axis=-1)))
                    total_pos += len(lg_m)
                    diffs.append(float(np.max(np.abs(lg_t - lg_m))))
                agree_pct = round(100.0 * agree / max(1, total_pos), 1)
                log(f"  Merged logit parity check finished in {time.time() - t_mc0:.1f}s.")
                tip = (
                    "Use Smart-Bit High (Q8_0 on all edited layers) if agreement < 90%."
                    if agree_pct < 90.0 else "Merge fidelity looks solid!"
                )
                merge_check = {
                    "merged_file": merged_path.name,
                    "engine": used_engine,
                    "merged_recall_pct": _safe_float(merged_recall_pct),
                    "lora_vs_merged_f1_pct": _safe_float(lora_vs_merged_pct),
                    "top1_agreement_pct": agree_pct,
                    "max_logit_diff": _safe_float(round(max(diffs) if diffs else 0.0, 4)),
                    "tip": tip,
                }
            finally:
                del m_tc

        report = {
            "adapter": adapter_name,
            "engine": used_engine,
            "max_new": int(max_new),
            "truncated_qa": int(n_truncated),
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
        ms = ""
        if merge_check and merge_check.get("merged_recall_pct") is not None:
            ms = f" | merged {merge_check['merged_recall_pct']:.1f}%"
        log(f"Verification complete ({used_engine}): retention='{retention_verdict}' (drift {ppl_drift_pct:+.1f}%)"
            + (f" | recall {recall_before:.1f}% → {recall_after:.1f}%{ms}" if recall_before is not None else ""))
        return report
    finally:
        lrc.detach_all_lora(model)
