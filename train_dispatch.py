"""
Universal Training Dispatcher & Real ESFT Integration (train_dispatch.py).

Routes ANY GGUF model architecture + RAM budget cleanly across all 5 adaptation engines:
  - 'lora'       : Tier-1 dense PyTorch LoRA/DoRA/PiSSA/MiLoRA-Fast (lora_core.train_lora)
  - 'lisa'       : Layerwise block-coordinate descent for RAM-tight dense models (block_opt.train_lisa_badam)
  - 'moe_lora'   : Tier-2 sparse hot-expert MoE/MLA LoRA (moe_lora.train_moe_lora)
  - 'basis_lozo' : Tier-3 zero-restart Spectral HiZOO/SubZero Basis-LoZO over llama-server (zo_core)
  - 'mezo'       : Forward-only torch.no_grad() LoZO/MeZO fallback (zo_core.train_lozo_mezo_forward)

Guarantees that EVERY engine writes a standard workspace bundle containing BOTH:
  - adapter_meta.json
  - adapter_weights.npz  (so list_adapters, compose_adapters, diagnostics & verify work uniformly!)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import block_opt
import gguf_core as core
import inspect_core as ic
import lora_core as lrc
import moe_lora
import trace_core as tc
import universal_arch as uarch
import zo_core


def _estimate_lora_ram_bytes(info: dict[str, Any], cfg_dict: dict[str, Any]) -> int:
    """Conservative peak RSS estimate for PyTorch LoRA training on CPU."""
    n_params = int(info.get("params") or 0)
    if n_params <= 0:
        n_params = int(info.get("size_bytes") or 0)
    # Tier-1 keeps raw mmap quantized bytes + ~256-512 MB activations/optimizer/cache
    raw_bytes = int(info.get("size_bytes") or 0)
    cache_mb = float(cfg_dict.get("cache_budget_mb") or 0)
    cache_b = int(cache_mb * 1024 * 1024) if cache_mb > 0 else lrc.auto_cache_budget_mb() * 1024 * 1024
    return max(int(0.6 * 1024**3), int(raw_bytes * 0.55) + cache_b + int(0.9 * 1024**3))


def resolve_training_engine(
    ws: str,
    cfg_dict: dict[str, Any] | None = None,
    mix_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect architecture tier & RAM headroom and return the recommended execution engine."""
    cfg = dict(cfg_dict or {})
    d = core.workspace_dir(ws)
    info = core.load_info(d)
    arch = str(info.get("architecture") or "").strip().lower()
    raw_tier = uarch.detect_arch_tier(arch)

    # Check MoE tensors even if arch shares a Tier-1 name
    try:
        _, _, ot = core.open_source(d, check=False)
        if raw_tier == "tier1" and any(nm.endswith(".ffn_gate_inp.weight") for nm in ot):
            raw_tier = "tier2"
    except Exception:
        ot = {}

    budget_b = int(core.effective_ram_budget_bytes())
    est_b = _estimate_lora_ram_bytes(info, cfg)
    requested = str(cfg.get("engine") or "auto").strip().lower()
    if requested not in ("auto", "lora", "lisa", "moe_lora", "basis_lozo", "mezo"):
        raise ValueError(f"Unknown training engine {requested!r}. Use auto, lora, lisa, moe_lora, basis_lozo, or mezo.")

    has_llama_srv = False
    try:
        has_llama_srv = ic.find_llama_server() is not None
    except Exception:
        has_llama_srv = False

    if requested != "auto":
        engine = requested
        reason = f"User selected '{requested}' explicitly (arch '{arch}' detected as {raw_tier})."
    elif raw_tier == "tier1":
        if est_b > budget_b:
            engine = "basis_lozo" if has_llama_srv else "lisa"
            reason = (
                f"Estimated RAM ({est_b / 1024**3:.1f} GB) exceeds App RAM budget "
                f"({budget_b / 1024**3:.1f} GB); switching to {engine}."
            )
        elif est_b > int(0.80 * budget_b):
            engine = "lisa"
            reason = (
                f"Tight RAM headroom ({est_b / 1024**3:.1f} GB / {budget_b / 1024**3:.1f} GB budget); "
                "using LISA block-coordinate descent."
            )
        else:
            engine = "lora"
            reason = f"Dense Tier-1 architecture '{arch}' fits comfortably in RAM budget."
    elif raw_tier == "tier2":
        if est_b <= budget_b:
            engine = "moe_lora"
            reason = f"Tier-2 MoE/MLA architecture '{arch}' uses sparse hot-expert LoRA."
        else:
            engine = "basis_lozo" if has_llama_srv else "moe_lora"
            reason = (
                f"Tier-2 '{arch}' estimated RAM ({est_b / 1024**3:.1f} GB) exceeds budget "
                f"({budget_b / 1024**3:.1f} GB); routing to {engine}."
            )
    else:
        engine = "basis_lozo" if has_llama_srv else "mezo"
        reason = (
            f"Tier-3 architecture '{arch}' (hybrid/SSM/Gemma 4/next-gen) routed to "
            + ("zero-restart Spectral HiZOO Basis-LoZO over llama-server." if has_llama_srv else "forward-only MeZO/LoZO.")
        )

    return {
        "engine": engine,
        "tier": raw_tier,
        "arch": arch,
        "reason": reason,
        "est_ram_gb": round(est_b / 1024**3, 2),
        "budget_gb": round(budget_b / 1024**3, 2),
        "has_llama_server": has_llama_srv,
        "is_moe": bool(any(nm.endswith(".ffn_gate_inp.weight") for nm in ot)) if ot else (raw_tier == "tier2"),
    }


def _encode_prompts_for_zo(ws: str, mix: dict[str, Any], max_seq_len: int = 256) -> tuple[list[tuple[list[int], int]], list[str]]:
    """Encode mixture training examples into (tok_ids, prompt_len) tuples using trace_core.Tokenizer."""
    d = core.workspace_dir(ws)
    _, reader, _ = core.open_source(d, check=False)
    meta = core.original_metadata(reader)
    tok = tc.make_tokenizer(meta)
    prompts: list[tuple[list[int], int]] = []
    for ex in mix.get("train", []):
        ids, lbls = lrc.encode_example(tok, meta, ex, max_seq_len)
        if not ids:
            continue
        p_len = next((i for i, v in enumerate(lbls) if v != -100), max(1, len(ids) - 1))
        if p_len < len(ids):
            prompts.append((ids, p_len))
    return prompts, [str(getattr(ex, "category", "data")) for ex in mix.get("train", [])]


def _ensure_adapter_bundle_npz(ws: str, name: str, meta_out: dict[str, Any], patch_path: Path | None = None, lora_gguf: Path | None = None) -> None:
    """Guarantee adapter_weights.npz exists alongside adapter_meta.json for uniform app listing/verify/compose."""
    adir = lrc.adapters_dir(ws) / name
    adir.mkdir(parents=True, exist_ok=True)
    wp = adir / "adapter_weights.npz"
    if wp.is_file():
        return
    if patch_path is not None and patch_path.is_file():
        with np.load(patch_path) as z:
            n = int(z["n"])
            payload: dict[str, Any] = {"n": np.array(n), "scale": np.array(1.0, dtype=np.float32)}
            for i in range(n):
                payload[f"tensor{i}"] = z[f"tensor{i}"]
                payload[f"lora_a{i}"] = np.asarray(z[f"lora_a{i}"], dtype=np.float32)
                payload[f"lora_b{i}"] = np.asarray(z[f"lora_b{i}"], dtype=np.float32)
                if f"expert{i}" in z:
                    payload[f"expert{i}"] = z[f"expert{i}"]
            np.savez(wp, **payload)
        return
    if lora_gguf is not None and lora_gguf.is_file():
        from gguf import GGUFReader
        r = GGUFReader(str(lora_gguf))
        try:
            a_map = {}
            b_map = {}
            for t in r.tensors:
                if t.name.endswith(".lora_a"):
                    a_map[t.name[:-len(".lora_a")]] = np.array(t.data, dtype=np.float32, copy=True)
                elif t.name.endswith(".lora_b"):
                    b_map[t.name[:-len(".lora_b")]] = np.array(t.data, dtype=np.float32, copy=True)
            names = sorted(set(a_map) & set(b_map))
            payload = {"n": np.array(len(names)), "scale": np.array(1.0, dtype=np.float32)}
            for i, gn in enumerate(names):
                payload[f"tensor{i}"] = np.array(gn)
                payload[f"lora_a{i}"] = a_map[gn]
                payload[f"lora_b{i}"] = b_map[gn]
            np.savez(wp, **payload)
        finally:
            del r


def run_universal_training(
    ws: str,
    mix: dict[str, Any],
    cfg_dict: dict[str, Any],
    *,
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Dispatch training across Tier-1 LoRA, LISA, Tier-2 MoE LoRA, Basis-LoZO, or MeZO."""
    plan = resolve_training_engine(ws, cfg_dict)
    engine = plan["engine"]
    log(f"Engine dispatch: {engine} ({plan['tier']}, {plan['arch']}) — {plan['reason']}")
    if emit:
        emit({"kind": "dispatch", **plan})

    if engine == "lora":
        cfg = lrc.LoraTrainConfig.from_dict(cfg_dict)
        res = lrc.train_lora(ws, mix, cfg, log=log, emit=emit, cancel=cancel)
        res["engine"] = "lora"
        res["tier"] = plan["tier"]
        return res

    if engine == "lisa":
        cfg = lrc.LoraTrainConfig.from_dict(cfg_dict)
        active_l = int(cfg_dict.get("active_layers_per_block") or 2)
        blk_steps = int(cfg_dict.get("block_steps") or max(4, cfg.epochs * 4))
        sched = str(cfg_dict.get("lisa_schedule") or "importance")
        res = block_opt.train_lisa_badam(
            ws, mix, cfg,
            active_layers_per_block=active_l,
            block_steps=blk_steps,
            schedule=sched,
            log=log, emit=emit, cancel=cancel,
        )
        res["engine"] = "lisa"
        res["tier"] = plan["tier"]
        return res

    if engine == "moe_lora":
        cfg = lrc.LoraTrainConfig.from_dict(cfg_dict)
        top_e = int(cfg_dict.get("top_experts_per_layer") or cfg_dict.get("hot_experts") or 2)
        res = moe_lora.train_moe_lora(
            ws, mix, cfg,
            top_experts_per_layer=top_e,
            log=log, emit=emit, cancel=cancel,
        )
        patch_p = core.workspace_dir(ws) / "computed" / f"moe_{cfg.name}.npz"
        _ensure_adapter_bundle_npz(ws, cfg.name, res, patch_path=patch_p)
        res["engine"] = "moe_lora"
        res["tier"] = plan["tier"]
        res.setdefault("created", res.get("created") or "")
        mp = lrc.adapters_dir(ws) / cfg.name / "adapter_meta.json"
        mp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return res

    if engine == "basis_lozo":
        name = lrc._validate_name(str(cfg_dict.get("name") or "basis_lozo"))
        prompts_ids, _ = _encode_prompts_for_zo(ws, mix, max_seq_len=int(cfg_dict.get("max_seq_len") or 256))
        if not prompts_ids:
            raise ValueError("No valid tokenized prompts available for Basis-LoZO.")
        # Optional ESFT profiling when MoE tensors exist
        res = zo_core.train_basis_lozo_llama(
            ws, prompts_ids,
            name=name,
            n_basis=int(cfg_dict.get("n_basis") or 8),
            steps=int(cfg_dict.get("zo_steps") or max(6, int(cfg_dict.get("epochs") or 1) * 6)),
            eps=float(cfg_dict.get("zo_eps") or 0.08),
            lr=float(cfg_dict.get("zo_lr") or 0.15),
            target_layers=cfg_dict.get("target_layers") if isinstance(cfg_dict.get("target_layers"), list) else None,
            max_tensors=int(cfg_dict.get("max_tensors") or 12),
            basis_mode=str(cfg_dict.get("basis_mode") or "spectral"),
            stages=int(cfg_dict.get("zo_stages") or 1),
            include_moe_experts=bool(cfg_dict.get("include_moe_experts", plan["is_moe"])),
            hot_experts=int(cfg_dict.get("hot_experts") or 4),
            ctx=int(cfg_dict.get("max_seq_len") or 512),
            seed=int(cfg_dict.get("seed") or 42),
            log=log,
            emit=emit,
            cancel=cancel,
        )
        _ensure_adapter_bundle_npz(ws, name, res, lora_gguf=Path(res["lora_gguf"]))
        res["engine"] = "basis_lozo"
        res["tier"] = plan["tier"]
        res["rank"] = int(res.get("n_basis") or 8)
        mp = lrc.adapters_dir(ws) / name / "adapter_meta.json"
        mp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return res

    # Fallback: forward-only MeZO/LoZO (torch.no_grad)
    cfg = lrc.LoraTrainConfig.from_dict(cfg_dict)
    res = zo_core.train_lozo_mezo_forward(
        ws, mix, cfg,
        steps=int(cfg_dict.get("zo_steps") or max(8, cfg.epochs * 8)),
        eps=float(cfg_dict.get("zo_eps") or 1e-2),
        lr=float(cfg_dict.get("zo_lr") or 5e-2),
        log=log,
    )
    res["engine"] = "mezo"
    res["tier"] = plan["tier"]
    return res
