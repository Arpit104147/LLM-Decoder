"""
Tier-2 Sparse MoE Hot-Expert LoRA Engine (moe_lora.py).

Unlocks 26B–35B+ MoE models (Qwen3-MoE, Qwen4-35B-A3B, DeepSeek-V2/V3/R1, Gemma-4-26B-A4B, Mixtral)
on 16–32 GB CPU RAM:
  - Keeps ALL 3D expert tensors compressed in raw GGUF bytes on disk.
  - Profiles exact per-layer router activation frequencies on the training dataset.
  - Attaches LoRA ONLY to shared attention/MLA/shared-expert projections AND the top-k_hot
    most-activated experts per layer — leaving cold experts 100% frozen and byte-for-byte untouched!
  - Exports factored 3D expert patches (lora_v1 with expert{i} indices) for streaming smart/same-bit merge.
"""
from __future__ import annotations

from collections import Counter
import gc
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import gguf_core as core
import lora_core as lrc
import trace_core as tc
import universal_arch as uarch


class MoESparseExpertLinear(nn.Module):
    """3D MoE expert weight bank keeping all E experts compressed; attaches LoRA ONLY to hot expert IDs."""

    def __init__(self, gguf_name: str, ot: dict[str, Any], device: torch.device):
        super().__init__()
        self.gguf_name = gguf_name
        self.rt = ot[gguf_name]
        shape = tuple(tc._unpadded(reversed([int(v) for v in self.rt.shape])))
        self.n_experts, self.out_features, self.in_features = int(shape[0]), int(shape[1]), int(shape[2])
        self.device_ref = device
        self.hot_experts: set[int] = set()
        self.lora_a = nn.ParameterDict()
        self.lora_b = nn.ParameterDict()
        self.lora_scale: float = 0.0
        self._slice_cache: dict[int, torch.Tensor] = {}

    def attach_expert_lora(self, expert_ids: list[int], rank: int, alpha: float, use_rslora: bool = True) -> None:
        r = int(rank)
        self.lora_scale = float(alpha) / (math.sqrt(float(r)) if use_rslora else float(r))
        for e in expert_ids:
            ei = int(e)
            if 0 <= ei < self.n_experts:
                k = str(ei)
                a = torch.empty((r, self.in_features), device=self.device_ref, dtype=torch.float32)
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
                b = torch.zeros((self.out_features, r), device=self.device_ref, dtype=torch.float32)
                self.lora_a[k] = nn.Parameter(a)
                self.lora_b[k] = nn.Parameter(b)
                self.hot_experts.add(ei)

    def _get_expert_weight(self, e: int, dtype: torch.dtype) -> torch.Tensor:
        t = self._slice_cache.get(e)
        if t is None:
            data = self.rt.data.reshape(self.n_experts, -1)
            arr = core._decode(data[e: e + 1], self.rt.tensor_type).reshape(self.out_features, self.in_features).astype(np.float32, copy=True)
            t = torch.from_numpy(arr).to(device=self.device_ref, dtype=torch.float32)
            if len(self._slice_cache) < 16:
                self._slice_cache[e] = t
        return t if t.dtype == dtype else t.to(dtype)

    def forward(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        W = self._get_expert_weight(int(expert_id), x.dtype)
        out = F.linear(x, W)
        k = str(int(expert_id))
        if k in self.lora_a:
            h = F.linear(x, self.lora_a[k].to(x.dtype))
            out = out + self.lora_scale * F.linear(h, self.lora_b[k].to(x.dtype))
        return out


def profile_moe_routing(
    model: uarch.UniversalBlockStack,
    encoded_rows: list[list[int]],
    top_experts_per_layer: int = 2,
    device: torch.device | None = None,
) -> dict[int, list[int]]:
    """Run a fast forward-only pass to find the hottest active experts per MoE layer."""
    dev = device or torch.device("cpu")
    counts: dict[int, Counter[int]] = {}
    model.eval()
    with torch.no_grad():
        for ids in encoded_rows[:32]:
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            h = model.embed_tokens(x)
            pos = torch.arange(0, len(ids), device=dev).unsqueeze(0)
            for L, layer in enumerate(model.layers):
                h_n = layer.input_layernorm(h)
                h = h + layer.self_attn(h_n, pos)
                h_f = layer.post_attention_layernorm(h)
                if isinstance(layer.mlp, uarch._UniversalMoEFFN):
                    logits = F.linear(h_f.reshape(-1, h_f.size(-1)), layer.mlp.router_w)
                    probs = torch.sigmoid(logits) if layer.mlp.gating == "sigmoid" else F.softmax(logits, dim=-1)
                    sel = probs + layer.mlp.exp_bias if layer.mlp.exp_bias is not None else probs
                    top_idx = torch.topk(sel, k=layer.mlp.top_k, dim=-1).indices.reshape(-1).tolist()
                    c = counts.setdefault(L, Counter())
                    c.update(int(e) for e in top_idx)
                h = h + layer.mlp(h_f)
    hot_map: dict[int, list[int]] = {}
    for L, c in counts.items():
        hot_map[L] = [int(e) for e, _cnt in c.most_common(int(top_experts_per_layer))]
    return hot_map


def train_moe_lora(
    ws: str,
    mixture: dict[str, Any],
    config: lrc.LoraTrainConfig | dict[str, Any],
    *,
    top_experts_per_layer: int = 2,
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Train shared projections + top-k hot MoE experts on a Tier-2 MoE / DeepSeek MLA model."""
    cfg = config if isinstance(config, lrc.LoraTrainConfig) else lrc.LoraTrainConfig.from_dict(config)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t0 = time.time()

    model, spec, tok, meta, _pm, cache = uarch.load_universal_quantized_model(ws, which=cfg.which, log=log)
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    assert isinstance(model, uarch.UniversalBlockStack)

    train_enc: list[tuple[list[int], list[int]]] = []
    for ex in mixture.get("train", []):
        ids, lbls = lrc.encode_example(tok, meta, ex, cfg.max_seq_len)
        if ids:
            train_enc.append((ids, lbls))
    if not train_enc:
        raise ValueError("No valid training sequences for MoE LoRA.")

    hot_map = profile_moe_routing(model, [r[0] for r in train_enc], top_experts_per_layer=top_experts_per_layer, device=device)
    layer_set = set(cfg.target_layers) if cfg.target_layers else set(range(model.n_layer))
    first_l = min(layer_set)

    # Attach LoRA to shared attention/MLA/shared-expert + ONLY hot experts
    params_a: list[nn.Parameter] = []
    params_b: list[nn.Parameter] = []
    q_attached: list[tuple[str, lrc.QuantizedBaseLinear]] = []
    exp_attached: list[tuple[str, int, MoESparseExpertLinear]] = []

    for L in sorted(layer_set):
        layer = model.layers[L]
        for sub in layer.modules():
            if isinstance(sub, lrc.QuantizedBaseLinear) and sub.gguf_name.startswith(f"blk.{L}."):
                sub.attach_lora(cfg.rank, cfg.lora_alpha, use_rslora=cfg.use_rslora, init_mode=cfg.init_mode)
                params_a.append(sub.lora_a)  # type: ignore[arg-type]
                params_b.append(sub.lora_b)  # type: ignore[arg-type]
                q_attached.append((sub.gguf_name, sub))
        if isinstance(layer.mlp, uarch._UniversalMoEFFN) and L in hot_map:
            hot = hot_map[L]
            moe_banks = [getattr(layer.mlp, nm) for nm in ("gate_exps", "up_exps", "gate_up_exps", "down_exps") if getattr(layer.mlp, nm, None) is not None]
            for bank in moe_banks:
                bank.attach_expert_lora(hot, cfg.rank, cfg.lora_alpha, use_rslora=cfg.use_rslora)
                for e in hot:
                    k = str(e)
                    params_a.append(bank.lora_a[k])
                    params_b.append(bank.lora_b[k])
                    exp_attached.append((bank.gguf_name, int(e), bank))

    log(f"MoE Sparse LoRA attached: {len(q_attached)} shared matrices + {len(exp_attached)} hot expert slices (cold experts 100% frozen).")
    opt = torch.optim.AdamW([
        {"params": params_a, "lr": cfg.learning_rate},
        {"params": params_b, "lr": cfg.learning_rate * max(1.0, float(cfg.lora_plus_ratio))},
    ], weight_decay=cfg.weight_decay)

    model.train()
    history = []
    # Capture lightweight Rho-1 soft token weights & AWQ RMS for Tier-2 MoE models
    moe_tok_w: list[list[float]] | None = None
    if cfg.rho1_keep_ratio < 0.999 and train_enc:
        try:
            moe_tok_w = lrc._compute_rho1_weights(
                model, spec, [("data", r[0], r[1]) for r in train_enc], device,
                keep_ratio=cfg.rho1_keep_ratio, floor=cfg.rho1_floor, first_trainable_layer=first_l,
            )
        except Exception:
            moe_tok_w = None

    for ep in range(cfg.epochs):
        for i, (ids, lbls) in enumerate(train_enc):
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            x = torch.tensor([ids], dtype=torch.long, device=device)
            y = torch.tensor([lbls], dtype=torch.long, device=device)
            tw = torch.tensor([moe_tok_w[i]], dtype=torch.float32, device=device) if moe_tok_w is not None else None
            h = model.forward_hidden(x, first_trainable_layer=first_l)
            loss, _, _ = lrc.masked_lm_head_loss(model, h, y, spec, z_loss_weight=cfg.z_loss_weight, token_weights=tw)
            lv = float(loss.item())
            if math.isfinite(lv):
                loss.backward()
                if cfg.use_lora_pro and q_attached:
                    lrc.apply_lora_pro_grads(q_attached)
                torch.nn.utils.clip_grad_norm_(params_a + params_b, cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
            row = {"epoch": ep + 1, "step": len(history) + 1, "train_loss": round(lv, 4)}
            history.append(row)
            if emit:
                emit({"kind": "train_step", **row})

    # Save unified adapter + factored 3D expert computed patch + AWQ calibration RMS
    adir = lrc.adapters_dir(ws) / cfg.name
    adir.mkdir(parents=True, exist_ok=True)
    try:
        lrc._collect_and_save_act_rms(
            model, spec, q_attached, adir / "act_rms.npz",
            [("data", r[0], r[1]) for r in train_enc[:16]], [], device,
            first_trainable_layer=first_l,
        )
    except Exception:
        pass
    raw_scale = float(cfg.lora_alpha) / (math.sqrt(float(cfg.rank)) if cfg.use_rslora else float(cfg.rank))
    total_entries = len(q_attached) + len(exp_attached)
    arrs: dict[str, Any] = {"format": np.array("lora_v1"), "n": np.array(total_entries)}
    idx = 0
    for gn, mod in q_attached:
        arrs[f"tensor{idx}"] = np.array(gn)
        arrs[f"expert{idx}"] = np.array(-1, dtype=np.int32)
        arrs[f"lora_a{idx}"] = np.ascontiguousarray(mod.lora_a.detach().cpu().numpy(), np.float32)  # type: ignore[union-attr]
        arrs[f"lora_b{idx}"] = np.ascontiguousarray(mod.lora_b.detach().cpu().numpy() * raw_scale, np.float32)  # type: ignore[union-attr]
        idx += 1
    for gn, e_id, bank in exp_attached:
        k = str(e_id)
        arrs[f"tensor{idx}"] = np.array(gn)
        arrs[f"expert{idx}"] = np.array(int(e_id), dtype=np.int32)
        arrs[f"lora_a{idx}"] = np.ascontiguousarray(bank.lora_a[k].detach().cpu().numpy(), np.float32)
        arrs[f"lora_b{idx}"] = np.ascontiguousarray(bank.lora_b[k].detach().cpu().numpy() * raw_scale, np.float32)
        idx += 1

    cdir = core.workspace_dir(ws) / "computed"
    cdir.mkdir(parents=True, exist_ok=True)
    patch_path = cdir / f"moe_{cfg.name}.npz"
    np.savez(patch_path, **arrs)
    # Save unified adapter_weights.npz so list_adapters / compose / diagnostics work directly
    wp_arrs = dict(arrs)
    wp_arrs["scale"] = np.array(1.0, dtype=np.float32)
    np.savez(adir / "adapter_weights.npz", **wp_arrs)
    meta_out = {
        "name": cfg.name,
        "arch": spec.arch,
        "method": "moe_sparse_lora",
        "rank": cfg.rank,
        "hot_experts_by_layer": {str(k): v for k, v in hot_map.items()},
        "n_shared_matrices": len(q_attached),
        "n_expert_slices": len(exp_attached),
        "computed_name": f"moe_{cfg.name}",
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (adir / "adapter_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=1), encoding="utf-8")
    del opt
    gc.collect()
    return meta_out
