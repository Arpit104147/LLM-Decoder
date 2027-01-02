"""
Post-Training Preference Alignment & Verifiable RL Engine (align_core.py).

Implements ALL 5 modern post-training algorithms on top of memory-efficient Cut Cross-Entropy
sequence log-probabilities (zero [B, T, V] logit tensor allocation!):
  - ORPO    (DEFAULT preference, Hong et al., EMNLP 2024): reference-free SFT + log-odds penalty
  - SimPO   (Meng et al., NeurIPS 2024): reference-free length-normalized margin optimization
  - DPO     (Rafailov et al., NeurIPS 2023): cached scalar ref logprobs (ZERO duplicate model RAM!)
  - Dr. GRPO (DEFAULT RLVR, Liu et al., 2025): length-debiased critic-free group-relative RL
  - GRPO    (Shao et al., DeepSeekMath 2024): std-normalized critic-free group-relative RL
  - Bradley-Terry Reward Head (for open-ended preference scoring)
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cce_loss
import gguf_core as core
import grade_core as grd
import lora_core as lrc
import trace_core as tc


# ------------------------------------------------------------------ Exact loss kernels

def orpo_loss(avg_lp_w: torch.Tensor, avg_lp_l: torch.Tensor, lam: float = 0.1) -> tuple[torch.Tensor, dict[str, float]]:
    def _log_odds(lp: torch.Tensor) -> torch.Tensor:
        lp_c = lp.clamp(max=-1e-6)
        return lp_c - torch.log((-torch.expm1(lp_c)).clamp(min=1e-7))
    odds_ratio = _log_odds(avg_lp_w) - _log_odds(avg_lp_l)
    l_or = -F.logsigmoid(odds_ratio).mean()
    l_sft = -avg_lp_w.mean()
    loss = l_sft + float(lam) * l_or
    return loss, {
        "sft": round(float(l_sft.item()), 4),
        "or": round(float(l_or.item()), 4),
        "margin": round(float(odds_ratio.mean().item()), 4),
        "acc": round(float((odds_ratio > 0).float().mean().item()), 4),
    }


def simpo_loss(
    avg_lp_w: torch.Tensor,
    avg_lp_l: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits = float(beta) * (avg_lp_w - avg_lp_l) - float(gamma)
    loss = -F.logsigmoid(logits).mean()
    if sft_weight > 0.0:
        loss = loss + float(sft_weight) * (-avg_lp_w.mean())
    return loss, {
        "margin": round(float((avg_lp_w - avg_lp_l).mean().item()), 4),
        "acc": round(float((avg_lp_w > avg_lp_l).float().mean().item()), 4),
    }


def dpo_loss(
    sum_lp_w: torch.Tensor,
    sum_lp_l: torch.Tensor,
    ref_lp_w: torch.Tensor,
    ref_lp_l: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    rw = float(beta) * (sum_lp_w - ref_lp_w)
    rl = float(beta) * (sum_lp_l - ref_lp_l)
    loss = -F.logsigmoid(rw - rl).mean()
    return loss, {
        "margin": round(float((rw - rl).mean().item()), 4),
        "acc": round(float((rw > rl).float().mean().item()), 4),
    }


def dr_grpo_loss(
    new_tok_lp: torch.Tensor,
    old_tok_lp: torch.Tensor,
    ref_tok_lp: torch.Tensor,
    mask: torch.Tensor,
    rewards: torch.Tensor,
    *,
    eps: float = 0.2,
    beta: float = 0.04,
    variant: str = "dr_grpo",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Critic-free group-relative policy gradient with unbiased Schulman k3 KL >= 0."""
    adv = rewards - rewards.mean()
    if variant == "grpo":
        adv = adv / (rewards.std(unbiased=False) + 1e-8)
    ratio = torch.exp((new_tok_lp - old_tok_lp).clamp(-10.0, 10.0))
    surr1 = ratio * adv[:, None]
    surr2 = ratio.clamp(1.0 - float(eps), 1.0 + float(eps)) * adv[:, None]
    log_r_ref = (ref_tok_lp - new_tok_lp).clamp(-10.0, 10.0)
    kl_k3 = torch.exp(log_r_ref) - log_r_ref - 1.0
    per_tok = -(torch.minimum(surr1, surr2) - float(beta) * kl_k3) * mask
    if variant == "dr_grpo":
        denom = float(mask.shape[0] * max(1, mask.shape[1]))
        loss = per_tok.sum() / denom
    else:
        seq_lens = mask.sum(dim=1).clamp(min=1.0)
        loss = (per_tok.sum(dim=1) / seq_lens).mean()
    mean_kl = float((kl_k3 * mask).sum().item() / float(mask.sum().clamp(min=1.0).item()))
    return loss, {"mean_reward": round(float(rewards.mean().item()), 4), "kl_k3": round(mean_kl, 5)}


# ------------------------------------------------------------------ Verifiable RL Rewards

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,\.]*)")


def verify_math(response: str, ground_truth: str) -> float:
    gt = str(ground_truth or "").strip().replace(",", "")
    txt = str(response or "")
    m = _BOXED_RE.findall(txt)
    cand = m[-1].strip().replace(",", "") if m else ""
    if not cand:
        hm = _HASH_RE.findall(txt)
        cand = hm[-1].strip().replace(",", "") if hm else ""
    if not cand:
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", txt)
        cand = nums[-1] if nums else ""
    try:
        return 1.0 if abs(float(cand) - float(gt)) < 1e-4 else 0.0
    except Exception:
        return 1.0 if cand.lower() == gt.lower() and gt != "" else 0.0


def verify_format(response: str, pattern: str) -> float:
    return 1.0 if re.search(pattern, str(response or ""), re.S) else 0.0


def verify_code_sandboxed(response: str, test_code: str, timeout_s: float = 3.0) -> float:
    m = re.search(r"```(?:python)?\s*(.*?)```", str(response or ""), re.S | re.I)
    code = m.group(1) if m else str(response or "")
    script = (
        "import resource\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (256*1024*1024, 256*1024*1024))\n"
        "    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        "except Exception:\n"
        "    pass\n"
        f"{code}\n\n{test_code}\n"
    )
    try:
        p = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=timeout_s)
        return 1.0 if p.returncode == 0 else 0.0
    except Exception:
        return 0.0


# ------------------------------------------------------------------ Configs & Preference Helpers

@dataclass
class AlignConfig:
    name: str = "align_1"
    method: str = "orpo"                # "orpo" | "simpo" | "dpo"
    rank: int = 8
    lora_alpha: float = 16.0
    learning_rate: float = 2e-4
    epochs: int = 2
    max_seq_len: int = 256
    target_layers: list[int] | None = None
    target_modules: list[str] | None = None
    beta: float = 2.0                   # SimPO default 2.0; DPO uses dpo_beta=0.1
    dpo_beta: float = 0.1
    gamma: float = 0.5                  # SimPO margin
    orpo_lambda: float = 0.1
    seed: int = 42
    which: str = "edited"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AlignConfig":
        method = str(d.get("method") or "orpo").strip().lower()
        if method not in ("orpo", "simpo", "dpo"):
            raise ValueError(f"Unknown alignment method {method!r}. Use orpo, simpo, or dpo.")
        tl = d.get("target_layers")
        return cls(
            name=lrc._validate_name(str(d.get("name") or "align_1")),
            method=method,
            rank=max(1, min(64, int(d.get("rank", 8)))),
            lora_alpha=float(d.get("lora_alpha", 2 * int(d.get("rank", 8)))),
            learning_rate=max(1e-7, min(5e-2, float(d.get("learning_rate", 2e-4)))),
            epochs=max(1, min(20, int(d.get("epochs", 2)))),
            max_seq_len=max(16, min(2048, int(d.get("max_seq_len", 256)))),
            target_layers=sorted({int(x) for x in tl}) if isinstance(tl, list) and tl else None,
            target_modules=list(d["target_modules"]) if isinstance(d.get("target_modules"), list) and d["target_modules"] else None,
            beta=float(d.get("beta", 2.0)),
            dpo_beta=float(d.get("dpo_beta", 0.1)),
            gamma=float(d.get("gamma", 0.5)),
            orpo_lambda=float(d.get("orpo_lambda", 0.1)),
            seed=int(d.get("seed", 42)),
            which="original" if d.get("which") == "original" else "edited",
        )


def _encode_pair(tok, meta, prompt: str, response: str, max_len: int) -> tuple[list[int], list[int]]:
    p_ids = [int(i) for i in tok.encode(str(prompt))]
    r_ids = [int(i) for i in tok.encode(str(response))]
    if not p_ids:
        p_ids = [0]
    if not r_ids:
        r_ids = [0]
    ids = (p_ids + r_ids)[:max_len]
    p_cut = min(len(p_ids), max(1, len(ids) - 1))
    lbls = ([-100] * p_cut) + ids[p_cut:]
    return ids, lbls


def _seq_lp_sum_and_avg(model, spec, ids: list[int], lbls: list[int], dev: torch.device, first_l: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    y = torch.tensor([lbls], dtype=torch.long, device=dev)
    h = lrc._forward_hidden(model, x, None, spec, first_trainable_layer=first_l, neftune_alpha=0.0)
    h_shift = h[:, :-1, :].reshape(-1, h.size(-1))
    y_shift = y[:, 1:].reshape(-1)
    w_head = model.lm_head.weight if hasattr(model, "lm_head") else model.model.embed_tokens.weight
    lp = cce_loss.sequence_logprobs_cce(
        h_shift, w_head, y_shift,
        logit_scale=float(getattr(spec, "logit_scale", 1.0) or 1.0),
        softcap=float(getattr(spec, "final_logit_softcapping", 0.0) or 0.0),
    )
    mask = (y_shift >= 0).float()
    s = (lp * mask).sum()
    avg = s / mask.sum().clamp(min=1.0)
    return s, avg, lp


def train_preference(
    ws: str,
    pref_rows: list[dict[str, str]],
    config: AlignConfig | dict[str, Any],
    *,
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Train ORPO (default), SimPO, or DPO (with zero-extra-RAM cached scalar ref logprobs!)."""
    cfg = config if isinstance(config, AlignConfig) else AlignConfig.from_dict(config)
    if not pref_rows:
        raise ValueError("Preference training requires at least one {prompt, chosen, rejected} pair.")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t0 = time.time()

    model, spec, tok, meta, proj_map, _cache = lrc.acquire_base_model(ws, which=cfg.which, log=log)
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    layer_set = set(cfg.target_layers) if cfg.target_layers else set(range(spec.num_hidden_layers))
    first_l = min(layer_set)
    wanted_mods = lrc._normalize_target_modules(cfg.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"], spec)

    attached: list[tuple[str, lrc.QuantizedBaseLinear]] = []
    for hf_path, gn in proj_map.items():
        parts = hf_path.split(".")
        if int(parts[2]) in layer_set and parts[-1] in wanted_mods:
            sub = lrc._get_submodule(model, hf_path)
            if isinstance(sub, lrc.QuantizedBaseLinear):
                sub.attach_lora(cfg.rank, cfg.lora_alpha, device=dev, dtype=torch.float32, use_rslora=True)
                attached.append((gn, sub))
    if not attached:
        raise ValueError("No trainable LoRA projections found for preference alignment.")

    encoded = []
    for row in pref_rows:
        p = row.get("prompt") or ""
        w_ids, w_lbl = _encode_pair(tok, meta, p, row.get("chosen") or "", cfg.max_seq_len)
        l_ids, l_lbl = _encode_pair(tok, meta, p, row.get("rejected") or "", cfg.max_seq_len)
        if len(w_ids) >= 2 and len(l_ids) >= 2:
            encoded.append((w_ids, w_lbl, l_ids, l_lbl))

    # DPO: cache base reference scalar logprobs ONCE before step 1 (when LoRA B == 0 -> zero duplicate model RAM!)
    ref_cache: list[tuple[float, float]] = []
    if cfg.method == "dpo":
        model.eval()
        with torch.no_grad():
            for w_ids, w_lbl, l_ids, l_lbl in encoded:
                sw, _, _ = _seq_lp_sum_and_avg(model, spec, w_ids, w_lbl, dev, first_l)
                sl, _, _ = _seq_lp_sum_and_avg(model, spec, l_ids, l_lbl, dev, first_l)
                ref_cache.append((float(sw.item()), float(sl.item())))
        log(f"DPO cached {len(ref_cache)} base reference scalar pairs ({len(ref_cache) * 8} bytes RAM!).")

    params_a = [m.lora_a for _, m in attached if m.lora_a is not None]
    params_b = [m.lora_b for _, m in attached if m.lora_b is not None]
    opt = torch.optim.AdamW([
        {"params": params_a, "lr": cfg.learning_rate},
        {"params": params_b, "lr": cfg.learning_rate * 4.0},
    ], weight_decay=0.0)

    model.train()
    history: list[dict[str, Any]] = []
    step = 0
    try:
        for ep in range(cfg.epochs):
            for idx, (w_ids, w_lbl, l_ids, l_lbl) in enumerate(encoded):
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                step += 1
                opt.zero_grad(set_to_none=True)
                sw, aw, _ = _seq_lp_sum_and_avg(model, spec, w_ids, w_lbl, dev, first_l)
                sl, al, _ = _seq_lp_sum_and_avg(model, spec, l_ids, l_lbl, dev, first_l)
                if cfg.method == "orpo":
                    loss, stats = orpo_loss(aw.unsqueeze(0), al.unsqueeze(0), lam=cfg.orpo_lambda)
                elif cfg.method == "simpo":
                    loss, stats = simpo_loss(aw.unsqueeze(0), al.unsqueeze(0), beta=cfg.beta, gamma=cfg.gamma)
                else:
                    rw, rl = ref_cache[idx]
                    loss, stats = dpo_loss(
                        sw.unsqueeze(0), sl.unsqueeze(0),
                        torch.tensor([rw], device=dev), torch.tensor([rl], device=dev),
                        beta=cfg.dpo_beta,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params_a + params_b, 1.0)
                opt.step()
                row = {"epoch": ep + 1, "step": step, "train_loss": round(float(loss.item()), 4), **stats}
                history.append(row)
                if emit:
                    emit({"kind": "train_step", **row})

        l_cfg = lrc.LoraTrainConfig(
            name=cfg.name, rank=cfg.rank, lora_alpha=cfg.lora_alpha,
            target_layers=sorted(layer_set), learning_rate=cfg.learning_rate,
            epochs=cfg.epochs, max_seq_len=cfg.max_seq_len, protect_normal=False,
        )
        meta_out = lrc._save_adapter_bundle(
            ws, l_cfg, spec, attached, lrc._snapshot_lora_state(attached), history,
            {"per_source": [], "total_train": len(encoded), "total_val": 0},
            None, None, sum(p.numel() for p in params_a + params_b), time.time() - t0,
        )
        meta_out["method"] = cfg.method
        meta_out["final_margin"] = history[-1]["margin"] if history else 0.0
        meta_out["final_acc"] = history[-1]["acc"] if history else 0.0
        (lrc.adapters_dir(ws) / cfg.name / "adapter_meta.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return meta_out
    finally:
        lrc.detach_all_lora(model)
        del opt
        gc.collect()


def train_reward_head(
    ws: str,
    pref_rows: list[dict[str, str]],
    *,
    name: str = "reward_head",
    epochs: int = 3,
    lr: float = 1e-2,
    max_seq_len: int = 192,
    log=print,
) -> dict[str, Any]:
    """Train a compact Bradley-Terry linear scalar reward head over frozen LLM last-token hidden states."""
    model, spec, tok, meta, _pm, _cache = lrc.acquire_base_model(ws, log=log)
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    model.eval()
    hw_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for row in pref_rows:
            p = row.get("prompt") or ""
            w_ids, _ = _encode_pair(tok, meta, p, row.get("chosen") or "", max_seq_len)
            l_ids, _ = _encode_pair(tok, meta, p, row.get("rejected") or "", max_seq_len)
            hw = lrc._forward_hidden(model, torch.tensor([w_ids], dtype=torch.long, device=dev), None, spec)[:, -1, :].detach().float()
            hl = lrc._forward_hidden(model, torch.tensor([l_ids], dtype=torch.long, device=dev), None, spec)[:, -1, :].detach().float()
            hw_pairs.append((hw, hl))

    head = nn.Linear(spec.hidden_size, 1, bias=True).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=float(lr))
    for _ in range(max(1, int(epochs))):
        for hw, hl in hw_pairs:
            opt.zero_grad()
            loss = -F.logsigmoid(head(hw) - head(hl)).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = sum(1 for hw, hl in hw_pairs if float(head(hw)) > float(head(hl))) / max(1, len(hw_pairs))
    out_p = lrc.adapters_dir(ws) / f"{lrc._validate_name(name)}_rm.pt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "hidden_size": int(spec.hidden_size)}, out_p)
    return {"name": name, "path": str(out_p), "train_acc": round(acc, 4), "pairs": len(hw_pairs)}


def train_grpo(
    ws: str,
    rl_prompts: list[dict[str, Any]],
    *,
    name: str = "grpo_1",
    variant: str = "dr_grpo",
    rank: int = 8,
    lora_alpha: float = 16.0,
    group_size: int = 4,
    max_new: int = 12,
    steps: int = 4,
    learning_rate: float = 2e-4,
    beta: float = 0.04,
    eps: float = 0.2,
    target_layers: list[int] | None = None,
    reward_fn: Callable[[str, dict[str, Any]], float] | None = None,
    seed: int = 42,
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Critic-free Dr. GRPO (default) / GRPO verifiable RL loop on PyTorch LoRA."""
    if not rl_prompts:
        raise ValueError("GRPO requires at least one RL prompt item.")
    torch.manual_seed(seed)
    t0 = time.time()
    model, spec, tok, meta, proj_map, _cache = lrc.acquire_base_model(ws, log=log)
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    layer_set = set(target_layers) if target_layers else {max(0, spec.num_hidden_layers - 1)}
    first_l = min(layer_set)

    attached: list[tuple[str, lrc.QuantizedBaseLinear]] = []
    for hf_path, gn in proj_map.items():
        parts = hf_path.split(".")
        if int(parts[2]) in layer_set and parts[-1] in ("q_proj", "v_proj", "o_proj", "down_proj"):
            sub = lrc._get_submodule(model, hf_path)
            if isinstance(sub, lrc.QuantizedBaseLinear):
                sub.attach_lora(rank, lora_alpha, device=dev, dtype=torch.float32, use_rslora=True)
                attached.append((gn, sub))

    params = [p for _, m in attached for p in (m.lora_a, m.lora_b) if p is not None]
    opt = torch.optim.AdamW(params, lr=float(learning_rate), weight_decay=0.0)
    w_head = model.lm_head.weight if hasattr(model, "lm_head") else model.model.embed_tokens.weight

    def _score(resp: str, item: dict[str, Any]) -> float:
        if reward_fn is not None:
            return float(reward_fn(resp, item))
        vt = str(item.get("verifier_type") or "math").lower()
        if vt == "code":
            return verify_code_sandboxed(resp, str(item.get("tests") or ""))
        if vt == "regex":
            return verify_format(resp, str(item.get("pattern") or ""))
        return verify_math(resp, str(item.get("ground_truth") or ""))

    history: list[dict[str, Any]] = []
    try:
        for s_i in range(1, max(1, int(steps)) + 1):
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            item = rl_prompts[(s_i - 1) % len(rl_prompts)]
            p_ids = [int(i) for i in tok.encode(str(item.get("prompt") or ""))] or [0]
            G = max(2, int(group_size))

            # Rollout G sampled completions (torch.no_grad)
            roll_ids: list[list[int]] = []
            roll_lbls: list[list[int]] = []
            rewards: list[float] = []
            model.eval()
            with torch.no_grad():
                for _g in range(G):
                    cur = list(p_ids)
                    for _t in range(max(1, int(max_new))):
                        x = torch.tensor([cur], dtype=torch.long, device=dev)
                        h = lrc._forward_hidden(model, x, None, spec, first_trainable_layer=first_l, neftune_alpha=0.0)[:, -1, :]
                        logits = F.linear(h.float(), w_head.float())
                        probs = F.softmax(logits, dim=-1)
                        nxt = int(torch.multinomial(probs, num_samples=1).item())
                        cur.append(nxt)
                    roll_ids.append(cur)
                    roll_lbls.append(([-100] * len(p_ids)) + cur[len(p_ids):])
                    resp_txt = tok.decode(cur[len(p_ids):])
                    rewards.append(_score(resp_txt, item))

            # Collect old_lp (current policy pre-update) & ref_lp (detached zero-LoRA baseline)
            T_gen = max(1, int(max_new))
            old_mat = torch.zeros((G, T_gen), device=dev)
            ref_mat = torch.zeros((G, T_gen), device=dev)
            mask_mat = torch.ones((G, T_gen), device=dev)
            with torch.no_grad():
                for g_i in range(G):
                    _, _, lp_o = _seq_lp_sum_and_avg(model, spec, roll_ids[g_i], roll_lbls[g_i], dev, first_l)
                    old_mat[g_i] = lp_o[-T_gen:].detach()
                # Temporarily zero lora scale for exact reference logprobs (zero duplicate model RAM!)
                saved_scales = [m.lora_scale for _, m in attached]
                for _, m in attached:
                    m.lora_scale = 0.0
                for g_i in range(G):
                    _, _, lp_r = _seq_lp_sum_and_avg(model, spec, roll_ids[g_i], roll_lbls[g_i], dev, first_l)
                    ref_mat[g_i] = lp_r[-T_gen:].detach()
                for (_, m), sc in zip(attached, saved_scales):
                    m.lora_scale = sc

            model.train()
            opt.zero_grad(set_to_none=True)
            new_rows = []
            for g_i in range(G):
                _, _, lp_n = _seq_lp_sum_and_avg(model, spec, roll_ids[g_i], roll_lbls[g_i], dev, first_l)
                new_rows.append(lp_n[-T_gen:])
            new_mat = torch.stack(new_rows, dim=0)
            r_t = torch.tensor(rewards, dtype=torch.float32, device=dev)
            loss, stats = dr_grpo_loss(new_mat, old_mat, ref_mat, mask_mat, r_t, eps=eps, beta=beta, variant=variant)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            row = {"step": s_i, "train_loss": round(float(loss.item()), 4), **stats}
            history.append(row)
            if emit:
                emit({"kind": "train_step", **row})

        l_cfg = lrc.LoraTrainConfig(name=name, rank=rank, lora_alpha=lora_alpha, target_layers=sorted(layer_set), protect_normal=False)
        meta_out = lrc._save_adapter_bundle(
            ws, l_cfg, spec, attached, lrc._snapshot_lora_state(attached), history,
            {"per_source": [], "total_train": len(rl_prompts), "total_val": 0},
            None, None, sum(p.numel() for p in params), time.time() - t0,
        )
        meta_out["method"] = variant
        (lrc.adapters_dir(ws) / name / "adapter_meta.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return meta_out
    finally:
        lrc.detach_all_lora(model)
        del opt
        gc.collect()
