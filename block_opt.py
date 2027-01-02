"""
LISA / BAdam Layerwise Block Coordinate Descent Engine (block_opt.py).

Enables training 7B–30B+ dense models on regular CPUs (16–32 GB RAM) by keeping AdamW optimizer states
and active autograd graphs for ONLY `active_layers_per_block` layers at a time (e.g., 2 layers):
  - Rotates blocks across target_layers ('top_down' or 'importance').
  - Pre-computes frozen prefix activations at layer min(block) ONCE per block phase.
  - Snapshots trained LoRA deltas for each block, frees AdamW states & gc.collect(), then merges
    all block adapters into one clean saved bundle.
"""
from __future__ import annotations

import gc
import json
import math
import time
from typing import Any

import numpy as np
import torch

import gguf_core as core
import lora_core as lrc
import trace_core as tc


def _partition_blocks(layers: list[int], block_size: int, schedule: str = "top_down") -> list[list[int]]:
    bs = max(1, int(block_size))
    ordered = sorted(set(int(x) for x in layers), reverse=True)
    blocks = [sorted(ordered[i: i + bs]) for i in range(0, len(ordered), bs)]
    if schedule == "importance" and len(blocks) > 2:
        # Interleave highest (output) and lowest (input) blocks first (LISA skewness observation)
        inter: list[list[int]] = []
        lo, hi = 0, len(blocks) - 1
        while lo <= hi:
            inter.append(blocks[lo])
            if lo != hi:
                inter.append(blocks[hi])
            lo += 1
            hi -= 1
        return inter
    return blocks


def train_lisa_badam(
    ws: str,
    mixture: dict[str, Any],
    config: lrc.LoraTrainConfig | dict[str, Any],
    *,
    active_layers_per_block: int = 2,
    block_steps: int = 6,
    schedule: str = "top_down",
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Train a LoRA adapter using LISA / BAdam block-coordinate descent (tiny peak optimizer RAM)."""
    cfg = config if isinstance(config, lrc.LoraTrainConfig) else lrc.LoraTrainConfig.from_dict(config)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t0 = time.time()

    model, spec, tok, meta, proj_map, cache = lrc.acquire_base_model(
        ws, which=cfg.which, cache_budget_mb=cfg.cache_budget_mb, log=log
    )
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    all_layers = sorted(set(cfg.target_layers)) if cfg.target_layers else list(range(spec.num_hidden_layers))
    blocks = _partition_blocks(all_layers, active_layers_per_block, schedule=schedule)
    wanted_mods = lrc._normalize_target_modules(cfg.target_modules, spec)

    train_enc: list[tuple[str, list[int], list[int]]] = []
    for ex in mixture.get("train", []):
        ids, lbls = lrc.encode_example(tok, meta, ex, cfg.max_seq_len)
        if ids:
            train_enc.append((getattr(ex, "category", "data"), ids, lbls))
    if not train_enc:
        raise ValueError("No valid training sequences for LISA/BAdam.")

    saved_states: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    attached_all: list[tuple[str, lrc.QuantizedBaseLinear]] = []
    history: list[dict[str, Any]] = []
    max_active_params = 0
    rng = np.random.default_rng(cfg.seed)
    global_step = 0

    try:
        for b_idx, blk_layers in enumerate(blocks):
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            bset = set(blk_layers)
            first_l = min(blk_layers)
            blk_attached: list[tuple[str, lrc.QuantizedBaseLinear]] = []
            for hf_path, gn in proj_map.items():
                parts = hf_path.split(".")
                if int(parts[2]) in bset and parts[-1] in wanted_mods:
                    sub = lrc._get_submodule(model, hf_path)
                    if isinstance(sub, lrc.QuantizedBaseLinear):
                        sub.attach_lora(
                            cfg.rank, cfg.lora_alpha, cfg.lora_dropout, device=device,
                            dtype=torch.float32, use_rslora=cfg.use_rslora, init_mode=cfg.init_mode,
                        )
                        blk_attached.append((gn, sub))
                        attached_all.append((gn, sub))
            if not blk_attached:
                continue

            params_a = [m.lora_a for _, m in blk_attached if m.lora_a is not None]
            params_b = [m.lora_b for _, m in blk_attached if m.lora_b is not None]
            active_n = sum(p.numel() for p in (params_a + params_b))
            max_active_params = max(max_active_params, active_n)
            log(f"LISA/BAdam block {b_idx + 1}/{len(blocks)}: layers {blk_layers} ({active_n:,} active params)")

            # Precompute frozen prefix activations once for THIS block phase
            pref_list: list[torch.Tensor] = []
            use_pref = first_l > 0 and cfg.prefix_cache_mb > 0
            if use_pref:
                model.eval()
                for _cat, ids, _lbls in train_enc:
                    pref_list.append(lrc._compute_prefix_hidden(model, ids, spec, first_l, device))

            opt = torch.optim.AdamW([
                {"params": params_a, "lr": cfg.learning_rate},
                {"params": params_b, "lr": cfg.learning_rate * max(1.0, float(cfg.lora_plus_ratio))},
            ], weight_decay=cfg.weight_decay)

            model.train()
            for step in range(max(1, int(block_steps))):
                global_step += 1
                pick = int(rng.integers(0, len(train_enc)))
                _cat, ids, lbls = train_enc[pick]
                y = torch.tensor([lbls], dtype=torch.long, device=device)
                if use_pref:
                    h = lrc._forward_from_prefix(model, [pref_list[pick]], None, spec, first_l, device)
                else:
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    h = lrc._forward_hidden(model, x, None, spec, first_trainable_layer=first_l)
                loss, _, _ = lrc.masked_lm_head_loss(model, h, y, spec, z_loss_weight=cfg.z_loss_weight)
                lv = float(loss.item())
                if math.isfinite(lv):
                    loss.backward()
                    if cfg.use_lora_pro and ((global_step - 1) % max(1, int(cfg.lora_pro_every)) == 0):
                        lrc.apply_lora_pro_grads(blk_attached)
                    torch.nn.utils.clip_grad_norm_(params_a + params_b, cfg.max_grad_norm)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                row = {
                    "step": global_step,
                    "block": blk_layers,
                    "train_loss": round(lv, 4) if math.isfinite(lv) else None,
                    "active_params": active_n,
                }
                history.append(row)
                if emit:
                    emit({"kind": "train_step", **row})

            # Freeze block deltas into snapshot & drop AdamW states immediately!
            for gn, mod in blk_attached:
                saved_states[gn] = (
                    mod.lora_a.detach().cpu().numpy().copy(),  # type: ignore[union-attr]
                    mod.lora_b.detach().cpu().numpy().copy(),  # type: ignore[union-attr]
                    None,
                )
                mod.lora_a.requires_grad_(False)  # type: ignore[union-attr]
                mod.lora_b.requires_grad_(False)  # type: ignore[union-attr]
            del opt
            pref_list.clear()
            gc.collect()

        # Save unified adapter bundle + AWQ calibration RMS across all blocks
        try:
            lrc._collect_and_save_act_rms(
                model, spec, attached_all,
                lrc.adapters_dir(ws) / cfg.name / "act_rms.npz",
                train_enc[:16], [], device,
                first_trainable_layer=min(all_layers) if all_layers else 0,
            )
        except Exception:
            pass
        total_params = sum(p.numel() for _, m in attached_all for p in (m.lora_a, m.lora_b) if p is not None)
        meta_out = lrc._save_adapter_bundle(
            ws, cfg, spec, attached_all, saved_states, history,
            {"per_source": mixture.get("per_source", []), "total_train": len(train_enc), "total_val": 0},
            None, None, total_params, time.time() - t0,
            eval_qa=lrc._extract_eval_qa(mixture, limit=8),
        )
        meta_out["method"] = "lisa_badam"
        meta_out["max_active_params"] = int(max_active_params)
        meta_out["total_lora_params"] = int(total_params)
        (lrc.adapters_dir(ws) / cfg.name / "adapter_meta.json").write_text(
            json.dumps(meta_out, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return meta_out
    finally:
        lrc.detach_all_lora(model)
        gc.collect()
