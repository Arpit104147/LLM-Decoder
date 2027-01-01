"""
Weight- & Data-Aware Optimal Mix & Sample Budget Recommender (recommend_core.py).

Inspects BOTH:
  1. The base model's actual weights & quantization profile (param count, layer count, hidden size,
     effective bits/weight, sampled layer RMS norms / outlier ratios, available RAM / device).
  2. A fast stratified probe of every candidate dataset run through the base model (mean target NLL
     loss, perplexity, top-1 miss rate, per-layer gradient sensitivity g_i in R^L, pairwise gradient
     cosine conflict matrix C_ij, token length & vocabulary diversity).

Outputs an exact, deterministic, explainable plan:
  - Optimal mode ("surgical" vs "lora")
  - Optimal total sample budget M_opt
  - Per-dataset recommended % of dataset to draw AND % mixture share (summing strictly to 100.0%)
  - Optimal hyperparameters (rank, alpha, lr, target modules, target layers, epochs, max_seq_len)
  - Plain-English rationales and gradient-conflict warnings
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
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

import codegen_pytorch as cpt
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


def _round_sig(x: float, sig: int = 2) -> float:
    if x == 0 or not math.isfinite(x):
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1))


# ------------------------------------------------------------------ A. Base weight analyzer

def inspect_base_weights(ws: str, which: str = "edited") -> dict[str, Any]:
    """Read metadata, quantization bits/weight, and sample 3 layers' weight norms without loading full model."""
    d = core.workspace_dir(ws)
    info, _reader, ot = core.open_source(d, check=False)
    meta = core.load_user_metadata(d)
    man = core.load_manifest(d)
    arch = str(meta.get("general.architecture") or "unknown")
    n_layer = int(meta.get(f"{arch}.block_count") or 0)
    hidden = int(meta.get(f"{arch}.embedding_length") or 0)

    n_params = 0
    total_bytes = 0
    layer_params = 0
    layer_bytes = 0
    layer_type_counts: dict[str, int] = {}
    embedding_quant: str | None = None

    for e in man:
        name = e["name"]
        if name.startswith(("v.", "a.", "mm.")):
            continue
        nel = int(e["n_elements"])
        n_params += nel
        rt = ot.get(e["orig"]) if e["source"] == "original" else None
        nb = int(rt.n_bytes) if rt is not None else int(nel * 4)
        total_bytes += nb
        tname = rt.tensor_type.name if rt is not None else str(e.get("type") or "F32")
        if name == "token_embd.weight":
            embedding_quant = tname
        if name.startswith("blk.") and name.endswith(".weight") and len(e.get("numpy_shape") or ()) >= 2:
            if not any(tag in name for tag in ("_norm.", ".scale", ".input_scale")):
                layer_params += nel
                layer_bytes += nb
                layer_type_counts[tname] = layer_type_counts.get(tname, 0) + nel

    bpw = round(8.0 * total_bytes / max(1, n_params), 2)
    layer_bpw = round(8.0 * layer_bytes / max(1, layer_params), 2) if layer_params > 0 else bpw
    dominant_layer_quant = max(layer_type_counts, key=layer_type_counts.get) if layer_type_counts else "F32"

    # Classify model quantization from the transformer layers (not skewed by huge Q8_0 embeddings)
    if layer_bpw <= 3.0:
        qclass, q_lr = "ultra_low", 0.50
    elif layer_bpw <= 5.0:
        qclass, q_lr = "4bit", 0.65
    elif layer_bpw <= 9.5:
        qclass, q_lr = "8bit", 0.85
    elif layer_bpw <= 18.0:
        qclass, q_lr = "fp16", 1.00
    else:
        qclass, q_lr = "fp32", 1.00

    # Sample up to 3 representative layers (first, middle, last) for RMS magnitude / outlier proxy
    sample_layers = sorted({0, n_layer // 2, max(0, n_layer - 1)}) if n_layer > 0 else []
    layer_norms = []
    for L in sample_layers:
        for suf in ("ffn_down.weight", "attn_output.weight"):
            gn = f"blk.{L}.{suf}"
            if gn not in ot:
                continue
            try:
                arr = np.asarray(core.full_tensor(ot[gn]), dtype=np.float32)
                rms = float(np.sqrt(np.mean(arr * arr)))
                mx = float(np.max(np.abs(arr)))
                layer_norms.append({
                    "tensor": gn,
                    "rms": _safe_float(round(rms, 6)),
                    "outlier_ratio": _safe_float(round(mx / max(1e-12, rms), 2)),
                    "type": ot[gn].tensor_type.name,
                })
                del arr
            except Exception:
                continue

    gguf_path = Path(info["gguf_path"])
    try:
        pt_sup = cpt.pytorch_supported(gguf_path)
        pytorch_ok = bool(pt_sup.get("supported")) and TORCH_OK
        pt_reason = pt_sup.get("reason")
    except Exception as e:
        pytorch_ok = False
        pt_reason = str(e)

    ram_gb = round((core.total_ram() or 8e9) / 1e9, 1)
    device = "cuda" if (TORCH_OK and torch.cuda.is_available()) else "cpu"
    quant_types = sorted({str(t) for t in (info.get("tensor_types") or [])})

    ratios = [float(x["outlier_ratio"]) for x in layer_norms if x.get("outlier_ratio") is not None]
    max_outlier_ratio = round(max(ratios), 2) if ratios else 1.0
    if max_outlier_ratio > 15.0:
        outlier_lr_factor = 0.75
    elif max_outlier_ratio > 10.0:
        outlier_lr_factor = 0.88
    else:
        outlier_lr_factor = 1.00

    return {
        "architecture": arch,
        "model_name": str(info.get("model_name") or ws),
        "n_params": n_params,
        "n_layers": n_layer,
        "hidden_size": hidden,
        "bits_per_weight": bpw,
        "layer_bits_per_weight": layer_bpw,
        "dominant_layer_quant": dominant_layer_quant,
        "embedding_quant": embedding_quant,
        "quant_class": qclass,
        "quant_lr_factor": q_lr,
        "max_outlier_ratio": max_outlier_ratio,
        "outlier_lr_factor": outlier_lr_factor,
        "quant_types": quant_types,
        "layer_norms": layer_norms,
        "pytorch_ok": pytorch_ok,
        "pytorch_reason": pt_reason,
        "ram_gb": ram_gb,
        "device": device,
    }


# ------------------------------------------------------------------ B. Fast dataset probe

def _probe_pytorch(ws: str, source_examples: list[tuple[dsc.DatasetSourceSpec, list[dsc.CanonicalExample]]],
                   which: str, max_seq_len: int, log=print, cancel=None) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Run 1 cheap forward+output-hook backward pass per probe example to measure loss, sensitivity & conflicts."""
    model, spec, tok, meta, _map, cache = lrc.acquire_base_model(
        ws, which=which, cache_budget_mb=0, log=log
    )
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    n_layer = int(spec.num_hidden_layers)
    model.eval()
    if hasattr(model.model, "gradient_checkpointing"):
        model.model.gradient_checkpointing = False

    probes: list[dict[str, Any]] = []
    signatures: list[np.ndarray] = []
    layer_sens_all: list[np.ndarray] = []

    try:
        for src, exs in source_examples:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            losses, misses, total_toks, target_toks = [], [], [], []
            unique_targets: set[int] = set()
            all_target_count = 0
            g_norms = np.zeros(n_layer, dtype=np.float64)
            dir_accum = [np.zeros(spec.hidden_size, dtype=np.float64) for _ in range(n_layer)]
            n_ok = 0

            for ex in exs:
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                ids, lbls = lrc.encode_example(tok, meta, ex, max_seq_len)
                if not ids:
                    continue
                x = torch.tensor([ids], dtype=torch.long, device=device)
                y = torch.tensor([lbls], dtype=torch.long, device=device)
                captured: list[tuple[int, torch.Tensor]] = []
                hooks = []
                for L in range(n_layer):
                    def _hook(_mod, _inp, out, L=L):
                        if isinstance(out, torch.Tensor) and out.ndim == 3:
                            out.retain_grad()
                            captured.append((L, out))
                    hooks.append(model.model.layers[L].mlp.down_proj.register_forward_hook(_hook))
                try:
                    # Enable grad on embedding output without attaching grads to base weights
                    emb = model.model.embed_tokens(x).detach().requires_grad_(True)
                    hidden = model.model(inputs_embeds=emb)
                    loss, miss_val, t_ids = lrc.masked_lm_head_loss(model, hidden, y, spec, return_top1_miss=True)
                    lv = float(loss.item())
                    if not math.isfinite(lv):
                        continue
                    with torch.no_grad():
                        if t_ids.numel() > 0:
                            if miss_val is not None:
                                misses.append(float(miss_val))
                            for tid in t_ids.tolist():
                                unique_targets.add(int(tid))
                            all_target_count += int(t_ids.numel())
                            target_toks.append(int(t_ids.numel()))
                        total_toks.append(len(ids))
                    losses.append(lv)
                    # 1 cheap backward pass to get per-layer gradient sensitivity & mean direction
                    loss.backward()
                    for L, out_t in captured:
                        if out_t.grad is not None:
                            g_vec = out_t.grad.detach().float().mean(dim=(0, 1))
                            g_norm = float(torch.linalg.norm(g_vec).item())
                            if math.isfinite(g_norm):
                                g_norms[L] += g_norm
                                dir_accum[L] += g_vec.cpu().numpy()
                    n_ok += 1
                finally:
                    for h in hooks:
                        h.remove()
                    model.zero_grad(set_to_none=True)

            if n_ok == 0:
                mean_loss, ppl, miss_rate = 3.0, math.exp(3.0), 0.7
                mean_toks, mean_tgt, div = 64.0, 16.0, 0.5
                p90_toks = 96.0
                g_avg = np.ones(n_layer, dtype=np.float64)
                sig_vec = np.zeros(min(3, n_layer) * spec.hidden_size, dtype=np.float64)
            else:
                mean_loss = float(np.mean(losses))
                ppl = math.exp(min(20.0, mean_loss))
                miss_rate = float(np.mean(misses)) if misses else 0.5
                mean_toks = float(np.mean(total_toks))
                mean_tgt = float(np.mean(target_toks)) if target_toks else 16.0
                p90_toks = float(np.percentile(total_toks, 90))
                div = float(np.clip(len(unique_targets) / max(1, all_target_count), 0.05, 1.0))
                g_avg = g_norms / float(n_ok)
                # Use top-3 layers (by global mean or last 3) later once all sources collected
                sig_vec = np.stack([d / float(n_ok) for d in dir_accum], axis=0)  # [L, D]

            layer_sens_all.append(g_avg)
            signatures.append(sig_vec)
            top_layers = np.argsort(-g_avg)[: min(3, n_layer)].tolist()
            probes.append({
                "source_id": src.source_id,
                "category": src.category,
                "kind": exs[0].kind if exs else "qa",
                "n_probed": n_ok,
                "mean_loss": round(mean_loss, 4),
                "bits_per_token": round(mean_loss / math.log(2.0), 2),
                "perplexity": round(ppl, 2),
                "top1_miss_rate": round(miss_rate, 4),
                "mean_tokens": round(mean_toks, 1),
                "p90_tokens": round(p90_toks, 1),
                "mean_target_tokens": round(mean_tgt, 1),
                "vocab_diversity": round(div, 4),
                "layer_sensitivity": [round(float(x), 6) for x in g_avg],
                "top_layers": [int(x) for x in top_layers],
                "total_rows": int(src.total_rows or len(exs)),
                "is_anchor": bool(src.is_anchor),
            })
            log(f"  Probed '{src.category}': loss {mean_loss:.3f} (ppl {ppl:.1f}), miss {miss_rate:.0%}, top layers {top_layers}")

        # Build pairwise cosine conflict matrix across global top-3 sensitive layers
        K = len(probes)
        conflict = np.eye(K, dtype=np.float64)
        if K >= 2 and n_layer > 0:
            global_g = np.mean(np.stack(layer_sens_all, axis=0), axis=0)
            pick = np.argsort(-global_g)[: min(3, n_layer)]
            flat_vecs = []
            for s_arr in signatures:
                if s_arr.ndim == 2:
                    flat_vecs.append(s_arr[pick].reshape(-1))
                else:
                    flat_vecs.append(np.zeros(len(pick) * spec.hidden_size, dtype=np.float64))
            for i in range(K):
                ni = float(np.linalg.norm(flat_vecs[i]))
                for j in range(i + 1, K):
                    nj = float(np.linalg.norm(flat_vecs[j]))
                    c = float(np.dot(flat_vecs[i], flat_vecs[j]) / (ni * nj + 1e-12)) if (ni > 0 and nj > 0) else 0.0
                    conflict[i, j] = conflict[j, i] = c
        return probes, conflict
    finally:
        gc.collect()


def _probe_numpy_fallback(ws: str, source_examples: list[tuple[dsc.DatasetSourceSpec, list[dsc.CanonicalExample]]],
                          which: str, max_seq_len: int, log=print, cancel=None) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Fallback forward-only probe via trace_core for Tier-2/3 models without PyTorch LoRA support."""
    model, tok = tc.get_model(ws, which, log)
    meta = tc._MODEL["meta"]
    probes: list[dict[str, Any]] = []
    for src, exs in source_examples:
        losses, misses, total_toks, target_toks = [], [], [], []
        unique_t: set[int] = set()
        all_t = 0
        g_avg = np.zeros(model.n_layer, dtype=np.float64)
        n_ok = 0
        for ex in exs:
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            ids, lbls = lrc.encode_example(tok, meta, ex, max_seq_len)
            if not ids:
                continue
            st, rec = tc.State(model.n_layer), tc.Recorder()
            xf = model.forward(ids, st, rec)
            logits = model.logits(xf)
            valid_pos = [p for p in range(len(ids) - 1) if lbls[p + 1] != -100]
            if not valid_pos:
                continue
            sub_lg = logits[valid_pos].astype(np.float64)
            t_ids = np.array([lbls[p + 1] for p in valid_pos], dtype=np.int64)
            mx = sub_lg.max(axis=-1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(sub_lg - mx).sum(axis=-1))
            nll = lse - sub_lg[np.arange(len(t_ids)), t_ids]
            losses.append(float(np.mean(nll)))
            misses.append(float(np.mean(sub_lg.argmax(axis=-1) != t_ids)))
            for tid in t_ids.tolist():
                unique_t.add(int(tid))
            all_t += len(t_ids)
            total_toks.append(len(ids))
            target_toks.append(len(t_ids))
            if "mlp_norm" in rec.cols:
                mn = np.concatenate(rec.cols["mlp_norm"]).mean(axis=0)
                g_avg += mn
            n_ok += 1
        mean_loss = float(np.mean(losses)) if losses else 3.0
        g_avg = g_avg / max(1, n_ok)
        top_layers = np.argsort(-g_avg)[: min(3, model.n_layer)].tolist()
        probes.append({
            "source_id": src.source_id,
            "category": src.category,
            "kind": exs[0].kind if exs else "qa",
            "n_probed": n_ok,
            "mean_loss": round(mean_loss, 4),
            "bits_per_token": round(mean_loss / math.log(2.0), 2),
            "perplexity": round(math.exp(min(20.0, mean_loss)), 2),
            "top1_miss_rate": round(float(np.mean(misses)) if misses else 0.5, 4),
            "mean_tokens": round(float(np.mean(total_toks)) if total_toks else 64.0, 1),
            "p90_tokens": round(float(np.percentile(total_toks, 90)) if total_toks else 96.0, 1),
            "mean_target_tokens": round(float(np.mean(target_toks)) if target_toks else 16.0, 1),
            "vocab_diversity": round(float(np.clip(len(unique_t) / max(1, all_t), 0.05, 1.0)), 4),
            "layer_sensitivity": [round(float(x), 6) for x in g_avg],
            "top_layers": [int(x) for x in top_layers],
            "total_rows": int(src.total_rows or len(exs)),
            "is_anchor": bool(src.is_anchor),
        })
    return probes, np.eye(len(probes), dtype=np.float64)


# ------------------------------------------------------------------ C. Closed-form optimal allocation

def _project_simplex_box(p0: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Iterative clipped-simplex projection onto {p : sum(p) = 1, lo <= p <= hi}."""
    p = np.array(p0, dtype=np.float64)
    lo = np.array(lo, dtype=np.float64)
    hi = np.array(hi, dtype=np.float64)
    if lo.sum() > 1.0:
        lo = lo / lo.sum() * 0.99
    if hi.sum() < 1.0:
        hi = np.minimum(1.0, hi / max(1e-12, hi.sum()) * 1.02)
    p = np.clip(p, lo, hi)
    for _ in range(30):
        diff = 1.0 - float(p.sum())
        if abs(diff) < 1e-10:
            break
        free = (p < hi - 1e-9) if diff > 0 else (p > lo + 1e-9)
        if not free.any():
            p = p / max(1e-12, p.sum())
            break
        w_free = p[free] if p[free].sum() > 0 else np.ones(int(free.sum()), dtype=np.float64)
        p[free] = p[free] + diff * (w_free / w_free.sum())
        p = np.clip(p, lo, hi)
    return p / max(1e-12, p.sum())


def compute_optimal_plan(
    weight_profile: dict[str, Any],
    probes: list[dict[str, Any]],
    conflict_matrix: np.ndarray,
    preset: str = "balanced",
) -> dict[str, Any]:
    """Deterministic closed-form optimal mix, sample budgets, mode, and hyperparameters."""
    if not probes:
        raise ValueError("No dataset probes available to compute a recommendation.")
    preset = preset if preset in ("fast", "balanced", "thorough") else "balanced"
    K = len(probes)
    n_params = int(weight_profile.get("n_params") or 135_000_000)
    L = max(1, int(weight_profile.get("n_layers") or 12))
    D = max(64, int(weight_profile.get("hidden_size") or 576))
    q_lr_factor = float(weight_profile.get("quant_lr_factor") or 1.0)
    pytorch_ok = bool(weight_profile.get("pytorch_ok", False))
    device = str(weight_profile.get("device") or "cpu")

    size_b = max(0.05, n_params / 1e9)
    if preset == "fast":
        m_base = int(np.clip(round(160.0 / (size_b ** 0.35)), 64, 320))
    elif preset == "thorough":
        m_base = int(np.clip(round(1200.0 / (size_b ** 0.25)), 400, 3200))
    else:
        m_base = int(np.clip(round(480.0 / (size_b ** 0.30)), 160, 1200))

    total_avail = sum(max(1, int(p.get("total_rows") or 1)) for p in probes)
    m_opt = min(m_base, max(min(16, total_avail), 2 * total_avail))

    # Mode decision rule
    all_qa = all(p.get("kind") == "qa" for p in probes)
    max_tgt = max(float(p.get("mean_target_tokens") or 16.0) for p in probes)
    if all_qa and max_tgt <= 16.0 and (total_avail <= 150 or (preset == "fast" and m_opt <= 120 and K <= 2)):
        rec_mode = "surgical"
        mode_reason = "All datasets are short factual/numeric Q&A with a compact set of rows, where direct least-squares weight surgery is fastest and most precise."
    elif pytorch_ok:
        rec_mode = "lora"
        mode_reason = "LoRA adapter training handles multi-turn chat, code, long answers, and mixed datasets with minimal RAM and zero base-weight drift."
    else:
        rec_mode = "surgical"
        mode_reason = "This architecture uses the Tier-2/3 tracer engine; Surgical editing is ready now."

    # Need scores
    cmat = np.asarray(conflict_matrix, dtype=np.float64)
    if cmat.shape != (K, K):
        cmat = np.eye(K, dtype=np.float64)
    scores = []
    conflicts_out = []
    for i, p in enumerate(probes):
        loss_i = float(p.get("mean_loss") or 1.5)
        miss_i = float(p.get("top1_miss_rate") or 0.5)
        div_i = float(p.get("vocab_diversity") or 0.5)
        avail_i = max(1, int(p.get("total_rows") or 1))

        d_i = float(np.clip(loss_i / 3.5, 0.15, 2.5))
        m_i = 0.35 + 0.65 * float(np.clip(miss_i, 0.0, 1.0))
        delta_i = 0.60 + 0.40 * math.sqrt(float(np.clip(div_i, 0.05, 1.0)))
        u_i = min(1.0, (avail_i / max(1.0, m_opt / K)) ** 0.35)
        c_pen = max(0.0, sum(max(0.0, -float(cmat[i, j])) for j in range(K) if j != i) / max(1, K - 1))
        gamma_i = 1.0 / (1.0 + 0.6 * c_pen)
        s_i = (d_i * m_i * delta_i * u_i * gamma_i) ** 0.75
        scores.append(max(1e-6, s_i))

    for i in range(K):
        for j in range(i + 1, K):
            if float(cmat[i, j]) < -0.15:
                conflicts_out.append({
                    "a": probes[i]["category"],
                    "b": probes[j]["category"],
                    "cosine": round(float(cmat[i, j]), 3),
                    "warning": (
                        f"'{probes[i]['category']}' and '{probes[j]['category']}' pull weights in opposite directions "
                        f"(gradient cosine {cmat[i, j]:.2f}). Shares were gently damped to stay stable."
                    ),
                })

    p0 = np.array(scores, dtype=np.float64)
    p0 = p0 / p0.sum()

    # Anchor floor & anti-overfitting cap
    marked_anchors = [i for i, p in enumerate(probes) if p.get("is_anchor")]
    if not marked_anchors and K >= 2:
        lowest_idx = int(np.argmin([float(p.get("mean_loss") or 99.0) for p in probes]))
        marked_anchors = [lowest_idx]
    anchor_set = set(marked_anchors)

    lo = np.zeros(K, dtype=np.float64)
    hi = np.ones(K, dtype=np.float64)
    for i, p in enumerate(probes):
        avail_i = max(1, int(p.get("total_rows") or 1))
        if K >= 2:
            lo[i] = min(0.12, 0.5 / K) if i in anchor_set else min(0.05, 0.4 / K)
        else:
            lo[i] = 1.0
        cap_share = 0.60 if K >= 3 else (0.85 if K == 2 else 1.0)
        hi[i] = min(cap_share, (3.0 * avail_i) / max(1.0, float(m_opt)))
        if hi[i] < lo[i]:
            lo[i] = hi[i]

    p_opt = _project_simplex_box(p0, lo, hi)
    rec_counts = dsc.allocate_mixture_quotas((p_opt * 100.0).tolist(), m_opt)
    # Exact rounded mix percentages summing strictly to 100.00
    mix_pcts = [round(100.0 * c / max(1, m_opt), 2) for c in rec_counts]
    if mix_pcts:
        resid = round(100.0 - sum(mix_pcts), 2)
        if abs(resid) > 0:
            imax = int(np.argmax(mix_pcts))
            mix_pcts[imax] = round(mix_pcts[imax] + resid, 2)

    rec_sources = []
    for i, p in enumerate(probes):
        avail_i = max(1, int(p.get("total_rows") or 1))
        n_i = int(rec_counts[i])
        take_pct = round(min(100.0, 100.0 * n_i / avail_i), 3)
        notes = []
        if float(p["mean_loss"]) >= 2.5:
            notes.append(f"high loss ({p['mean_loss']:.2f}) → prioritized")
        elif i in anchor_set and K >= 2:
            notes.append(f"low loss ({p['mean_loss']:.2f}) → kept as retention anchor")
        else:
            notes.append(f"moderate loss ({p['mean_loss']:.2f})")
        if float(p["top1_miss_rate"]) >= 0.6:
            notes.append(f"model misses {p['top1_miss_rate']:.0%} of next tokens")
        if n_i > avail_i:
            notes.append(f"repeats {n_i / avail_i:.1f}× (capped for safety)")
        rec_sources.append({
            "source_id": p["source_id"],
            "category": p["category"],
            "total_rows": avail_i,
            "mean_loss": p["mean_loss"],
            "bits_per_token": p.get("bits_per_token", round(float(p["mean_loss"]) / math.log(2.0), 2)),
            "perplexity": p["perplexity"],
            "top1_miss_rate": p["top1_miss_rate"],
            "top_layers": p.get("top_layers", []),
            "is_anchor": i in anchor_set,
            "recommended_samples": n_i,
            "recommended_mix_pct": mix_pcts[i],
            "recommended_take_pct": take_pct,
            "rationale": "; ".join(notes),
        })

    # Optimal hyperparameters
    mean_loss_mix = float(sum(p_opt[i] * float(probes[i]["mean_loss"]) for i in range(K)))
    outlier_lr_factor = float(weight_profile.get("outlier_lr_factor") or 1.0)
    max_outlier_ratio = float(weight_profile.get("max_outlier_ratio") or 1.0)
    if D <= 1024:
        rank = 4 if preset == "fast" else (8 if mean_loss_mix < 2.2 else 16)
    elif D <= 2560:
        rank = 16 if preset == "thorough" else 8
    else:
        rank = 4 if preset == "fast" else 8
    lr = _round_sig(
        2.0e-4 * math.sqrt(8.0 / rank) * q_lr_factor * outlier_lr_factor * ((1024.0 / max(512.0, float(D))) ** 0.25),
        2,
    )
    lr = float(np.clip(lr, 3e-5, 5e-4))

    weight_notes: list[str] = []
    if outlier_lr_factor < 1.0:
        weight_notes.append(
            f"Large weight outliers detected (ratio {max_outlier_ratio:.1f}×) — learning rate automatically lowered "
            f"by {round((1.0 - outlier_lr_factor) * 100)}% for stability."
        )
    emb_q = weight_profile.get("embedding_quant")
    dom_q = weight_profile.get("dominant_layer_quant")
    dom_bpw = weight_profile.get("layer_bits_per_weight") or weight_profile.get("bits_per_weight")
    if emb_q and dom_q and emb_q != dom_q:
        weight_notes.append(
            f"Mixed quantization detected: transformer layers are {dom_q} ({dom_bpw} bpw) while embeddings are "
            f"{emb_q}; LR calibrated to layer precision."
        )

    # Aggregate layer sensitivity
    g_mix = np.zeros(L, dtype=np.float64)
    for i, p in enumerate(probes):
        ls = np.asarray(p.get("layer_sensitivity") or [1.0] * L, dtype=np.float64)
        if len(ls) == L:
            g_mix += p_opt[i] * ls
    if preset == "fast":
        k_layers = max(min(4, L), int(round(0.40 * L)))
        target_layers = sorted(int(x) for x in np.argsort(-g_mix)[:k_layers].tolist())
        target_modules = ["q_proj", "v_proj", "down_proj"]
    elif preset == "balanced":
        if L <= 16:
            target_layers = list(range(L))
        else:
            k_layers = max(6, int(round(0.75 * L)))
            target_layers = sorted(int(x) for x in np.argsort(-g_mix)[:k_layers].tolist())
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"]
    else:
        target_layers = list(range(L))
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    epochs = 2 if m_opt <= 300 else (3 if (preset == "thorough" and m_opt <= 500) else 1)
    max_p90 = max(float(p.get("p90_tokens") or 128.0) for p in probes)
    max_seq = int(np.clip(round((1.25 * max_p90) / 32.0) * 32, 128, 1024))

    return {
        "preset": preset,
        "recommended_mode": rec_mode,
        "mode_reason": mode_reason,
        "total_samples": int(m_opt),
        "val_ratio": 0.15 if m_opt >= 32 else 0.0,
        "sources": rec_sources,
        "conflicts": conflicts_out,
        "weight_notes": weight_notes,
        "weight_profile": weight_profile,
        "lora_hyperparams": {
            "rank": int(rank),
            "lora_alpha": int(2 * rank),
            "learning_rate": lr,
            "target_modules": target_modules,
            "target_layers": target_layers,
            "epochs": int(epochs),
            "micro_batch_size": 2 if device == "cuda" else 1,
            "grad_accum_steps": 8,
            "max_seq_len": max_seq,
            "export_dtype": "F16",
        },
        "surgical_hyperparams": {
            "mode": "general",
            "part": "mlp",
            "layer": int(np.argmax(g_mix)) if L > 0 else 0,
            "rank": 4,
            "strength": 0.5,
            "margin": 1.0,
            "max_fixes": min(64, int(m_opt)),
        },
    }


def recommend_mix_and_plan(
    ws: str,
    sources_raw: list[dict[str, Any]],
    preset: str = "balanced",
    which: str = "edited",
    probe_n: int = 16,
    hf_token: str | None = None,
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Full end-to-end recommender job: inspect base weights, probe each dataset, compute optimal plan."""
    probe_n = max(4, min(32, int(probe_n)))
    log("Inspecting base model weights & quantization profile…")
    wprof = inspect_base_weights(ws, which=which)
    log(f"Base model: {wprof['model_name']} ({wprof['architecture']}, {wprof['n_params'] / 1e6:.1f}M params, "
        f"{wprof['bits_per_weight']} bpw [{wprof['quant_class']}], {wprof['device'].upper()})")

    source_examples: list[tuple[dsc.DatasetSourceSpec, list[dsc.CanonicalExample]]] = []
    for i, raw in enumerate(sources_raw):
        if cancel is not None and cancel.is_set():
            raise tc.Stopped("Stopped")
        src = dsc.DatasetSourceSpec.from_dict(raw, i)
        log(f"Fetching {probe_n} stratified probe row(s) from '{src.category}'…")
        exs, total_rows, _cols = dsc.fetch_source_examples(
            src, max_rows_override=probe_n, hf_token=hf_token, log=log, cancel=cancel
        )
        src.total_rows = total_rows
        if not exs:
            raise ValueError(f"Could not extract any usable probe rows from '{src.category}'.")
        source_examples.append((src, exs))

    max_probe_len = 256 if preset == "fast" else 384
    if wprof["pytorch_ok"]:
        log("Running fast PyTorch gradient-sensitivity probe across datasets…")
        probes, cmat = _probe_pytorch(ws, source_examples, which=which, max_seq_len=max_probe_len, log=log, cancel=cancel)
    else:
        log("Running NumPy forward-only probe (PyTorch LoRA not enabled for this architecture)…")
        probes, cmat = _probe_numpy_fallback(ws, source_examples, which=which, max_seq_len=max_probe_len, log=log, cancel=cancel)

    plan = compute_optimal_plan(wprof, probes, cmat, preset=preset)
    plan["conflict_matrix"] = [[round(float(x), 3) for x in row] for row in cmat.tolist()]
    if emit:
        emit({"kind": "recommendation_ready", "plan": plan})
    log(f"Recommended mode: {plan['recommended_mode'].upper()} | Total samples: {plan['total_samples']}")
    return plan
