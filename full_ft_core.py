"""
Memory-Efficient Full-Parameter Fine-Tuning & Continued Pretraining Engine (full_ft_core.py).

Supports ALL 5 full-rank optimization paradigms on CPU / CUDA / MPS:
  - 'apollo_mini' (DEFAULT): SGD-level optimizer memory, AdamW-level convergence, zero SVD cost.
  - 'apollo'      : Channel-wise random-projection auxiliary scaling (Zhu et al., 2024).
  - 'galore'      : Periodic truncated-SVD low-rank gradient projection (Zhao et al., ICML 2024).
  - 'adalomo'     : Fused backward-pass layer updates freeing param.grad immediately (Lv et al., ACL 2024).
  - 'relora'      : Iterative merge-and-restart high-rank LoRA accumulation (Lialin et al., ICLR 2024).

Supports BOTH:
  - objective='sft' : chat/QA supervised cross-entropy on assistant turns (DatasetMixture).
  - objective='cpt' : continued pretraining on PackedShardDataset / raw texts (block-causal mask).
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

import cce_loss
import codegen_pytorch as cpt
import gguf_core as core
import gpu_ops
import lora_core as lrc
import optimizers_mem as optm
import trace_core as tc


@dataclass
class FullFTConfig:
    name: str = "fullft_1"
    mode: str = "apollo_mini"           # "apollo_mini" | "apollo" | "galore" | "adalomo" | "relora"
    objective: str = "sft"              # "sft" | "cpt"
    rank: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    epochs: int = 1
    max_steps: int = 0                  # 0 = run all epochs
    max_seq_len: int = 256
    grad_checkpoint: bool = True
    dtype: str = "fp32"                 # "fp32" | "bf16"
    device: str = "auto"
    z_loss_weight: float = 1e-4
    max_grad_norm: float = 1.0
    relora_cycles: int = 2
    relora_steps_per_cycle: int = 5
    save_format: str = "gguf"           # "gguf" | "safetensors"
    seed: int = 42
    which: str = "edited"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FullFTConfig":
        mode = str(d.get("mode") or "apollo_mini").strip().lower()
        if mode not in ("apollo_mini", "apollo", "galore", "adalomo", "relora"):
            raise ValueError(f"Unknown full-FT mode {mode!r}")
        obj = str(d.get("objective") or "sft").strip().lower()
        if obj not in ("sft", "cpt"):
            raise ValueError(f"Unknown full-FT objective {obj!r}")
        return cls(
            name=lrc._validate_name(str(d.get("name") or "fullft_1")),
            mode=mode,
            objective=obj,
            rank=max(1, min(256, int(d.get("rank", 16)))),
            learning_rate=max(1e-7, min(1e-1, float(d.get("learning_rate", 1e-4)))),
            weight_decay=max(0.0, min(0.5, float(d.get("weight_decay", 0.01)))),
            epochs=max(1, min(20, int(d.get("epochs", 1)))),
            max_steps=max(0, int(d.get("max_steps", 0))),
            max_seq_len=max(16, min(4096, int(d.get("max_seq_len", 256)))),
            grad_checkpoint=bool(d.get("grad_checkpoint", True)),
            dtype="bf16" if str(d.get("dtype") or "fp32").lower() == "bf16" else "fp32",
            device=str(d.get("device") or "auto"),
            z_loss_weight=max(0.0, min(0.05, float(d.get("z_loss_weight", 1e-4)))),
            max_grad_norm=max(0.1, float(d.get("max_grad_norm", 1.0))),
            relora_cycles=max(1, min(16, int(d.get("relora_cycles", 2)))),
            relora_steps_per_cycle=max(1, min(500, int(d.get("relora_steps_per_cycle", 5)))),
            save_format="safetensors" if str(d.get("save_format") or "gguf").lower() == "safetensors" else "gguf",
            seed=int(d.get("seed", 42)),
            which="original" if d.get("which") == "original" else "edited",
        )


def _materialize_trainable_model(
    ws: str,
    cfg: FullFTConfig,
    log=print,
) -> tuple[nn.Module, Any, Any, dict[str, Any], dict[str, str], torch.device, torch.dtype]:
    """Instantiate a full-precision trainable PyTorch model from a Tier-1 GGUF workspace."""
    d = core.workspace_dir(ws)
    info = core.load_info(d)
    gguf_path = Path(info["gguf_path"])
    sup = cpt.pytorch_supported(gguf_path)
    if not sup["supported"]:
        raise ValueError(f"Full-parameter FT currently requires Tier-1 PyTorch architecture (got {info.get('architecture')}). Use Phase 11 codegen or LoRA.")

    dev = gpu_ops.best_device(cfg.device)
    dt = torch.bfloat16 if (cfg.dtype == "bf16" and (dev.type == "cuda" or torch.cpu.is_available())) else torch.float32
    est_bytes = int(info.get("params") or 0) * (2 if dt == torch.bfloat16 else 4) * 2
    budget = int(core.effective_ram_budget_bytes())
    if dev.type == "cpu" and est_bytes > budget:
        raise MemoryError(
            f"Full-parameter FT needs ~{est_bytes / 1024**3:.1f} GB (> {budget / 1024**3:.1f} GB App RAM budget). "
            "Try mode='relora', dtype='bf16', or LoRA."
        )

    mod, spec = lrc._load_modeling_module(gguf_path)
    cfg_cls = getattr(mod, f"{spec.class_prefix}Config")
    mdl_cls = getattr(mod, f"{spec.class_prefix}ForCausalLM")
    model = mdl_cls(cfg_cls())

    _, reader, ot = core.open_source(d, check=False)
    meta = core.original_metadata(reader)
    tok = tc.make_tokenizer(meta)

    # Load all tensors directly into matching HF parameter names
    hf_to_gguf: dict[str, str] = {}
    sd = model.state_dict()
    with torch.no_grad():
        for name, param in sd.items():
            gn = _hf_name_to_gguf(name, spec)
            if gn and gn in ot:
                arr = np.array(core.full_tensor(ot[gn]), dtype=np.float32, copy=True)
                if "norm" in gn and spec.norm_kind == "gemma_rms":
                    arr = arr - 1.0
                ucfg, _qkv = lrc._unpermute_cfg_for(gn, spec)
                if ucfg is not None:
                    arr = lrc.unpermute_gguf_rope(torch.from_numpy(arr), *ucfg).numpy()
                if tuple(arr.shape) == tuple(param.shape):
                    param.copy_(torch.from_numpy(arr).to(param.dtype))
                    hf_to_gguf[name] = gn

    model.to(device=dev, dtype=dt)
    for p in model.parameters():
        p.requires_grad_(True)
    log(f"Loaded full-parameter model '{spec.arch}' ({sum(p.numel() for p in model.parameters()):,} params, {dt}, {dev}).")
    return model, spec, tok, meta, hf_to_gguf, dev, dt


def _hf_name_to_gguf(hf_name: str, spec: Any) -> str | None:
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    if hf_name == "lm_head.weight":
        return "token_embd.weight" if spec.tie_word_embeddings else "output.weight"
    parts = hf_name.split(".")
    if len(parts) >= 4 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        L = parts[2]
        rest = ".".join(parts[3:])
        mapping = {
            "input_layernorm.weight": f"blk.{L}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blk.{L}.ffn_norm.weight",
            "self_attn.q_proj.weight": f"blk.{L}.attn_q.weight",
            "self_attn.k_proj.weight": f"blk.{L}.attn_k.weight",
            "self_attn.v_proj.weight": f"blk.{L}.attn_v.weight",
            "self_attn.o_proj.weight": f"blk.{L}.attn_output.weight",
            "mlp.gate_proj.weight": f"blk.{L}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{L}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{L}.ffn_down.weight",
            "self_attn.q_norm.weight": f"blk.{L}.attn_q_norm.weight",
            "self_attn.k_norm.weight": f"blk.{L}.attn_k_norm.weight",
        }
        return mapping.get(rest)
    return None


def _build_encoded_rows(mix_or_rows: Any, tok: Any, meta: dict[str, Any], cfg: FullFTConfig) -> list[tuple[list[int], list[int]]]:
    rows: list[tuple[list[int], list[int]]] = []
    if hasattr(mix_or_rows, "__getitem__") and not isinstance(mix_or_rows, dict) and hasattr(mix_or_rows, "__len__"):
        # PackedShardDataset direct support
        for i in range(len(mix_or_rows)):
            item = mix_or_rows[i]
            ids = [int(x) for x in item["input_ids"][: cfg.max_seq_len]]
            lbls = [int(x) for x in item["labels"][: cfg.max_seq_len]]
            if cfg.objective == "cpt":
                lbls = ids[:]
            if len(ids) >= 2:
                rows.append((ids, lbls))
        return rows
    items = mix_or_rows.get("train", []) if isinstance(mix_or_rows, dict) else list(mix_or_rows)
    for ex in items:
        if cfg.objective == "cpt":
            txt = ex if isinstance(ex, str) else (getattr(ex, "text", "") or " ".join(m.get("content", "") for m in getattr(ex, "messages", [])))
            ids = [int(i) for i in tok.encode(str(txt))[: cfg.max_seq_len]]
            if len(ids) >= 2:
                rows.append((ids, ids[:]))
        else:
            ids, lbls = lrc.encode_example(tok, meta, ex, cfg.max_seq_len)
            if ids and len(ids) >= 2:
                rows.append((ids, lbls))
    return rows


def _forward_lm_loss(model: nn.Module, spec: Any, ids: list[int], lbls: list[int], dev: torch.device, cfg: FullFTConfig) -> torch.Tensor:
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    y = torch.tensor([lbls], dtype=torch.long, device=dev)
    if hasattr(model, "model") and hasattr(model.model, "gradient_checkpointing"):
        model.model.gradient_checkpointing = bool(cfg.grad_checkpoint)
    x_in = x[:, :-1]
    y_tgt = y[:, 1:].reshape(-1)
    h = lrc._forward_hidden(model, x_in, None, spec, neftune_alpha=0.0)
    h_flat = h.reshape(-1, h.size(-1))
    w_head = model.lm_head.weight if hasattr(model, "lm_head") else model.model.embed_tokens.weight
    return cce_loss.cut_cross_entropy(
        h_flat, w_head, y_tgt,
        logit_scale=float(getattr(spec, "logit_scale", 1.0) or 1.0),
        softcap=float(getattr(spec, "final_logit_softcapping", 0.0) or 0.0),
        z_loss_weight=float(cfg.z_loss_weight),
    )


def _export_full_gguf(ws: str, model: nn.Module, spec: Any, hf_to_gguf: dict[str, str], out_path: Path, dtype: str = "F32") -> None:
    """Export trained full-parameter PyTorch weights back into a valid GGUF file (preserving metadata verbatim)."""
    from gguf import GGUFWriter
    d = core.workspace_dir(ws)
    _, reader, ot = core.open_source(d, check=False)
    meta = core.original_metadata(reader)
    arch = str(meta["general.architecture"])
    w = GGUFWriter(str(out_path), arch)
    for k, f in reader.fields.items():
        if k == "general.architecture" or k.startswith("GGUF."):
            continue
        try:
            v = core.field_value(f)
            w.add_key_value(k, v, f.types[0], sub_type=(f.types[1] if len(f.types) > 1 else None))
        except Exception:
            continue

    gguf_to_hf = {gn: hn for hn, gn in hf_to_gguf.items()}
    sd = model.state_dict()
    for gn, rt in ot.items():
        if gn in gguf_to_hf:
            arr = sd[gguf_to_hf[gn]].detach().cpu().float().numpy()
            if "norm" in gn and spec.norm_kind == "gemma_rms":
                arr = arr + 1.0
            ucfg, _qkv = lrc._unpermute_cfg_for(gn, spec)
            if ucfg is not None:
                arr = lrc.permute_hf_to_gguf_rope(torch.from_numpy(arr), *ucfg).numpy()
            arr_out = arr.astype(np.float16 if dtype == "F16" else np.float32)
            w.add_tensor(gn, np.ascontiguousarray(arr_out))
        else:
            arr = np.array(core.full_tensor(rt), dtype=np.float32)
            w.add_tensor(gn, np.ascontiguousarray(arr))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def train_full_parameters(
    ws: str,
    mix_or_shard: Any,
    config: FullFTConfig | dict[str, Any],
    *,
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Run full-parameter SFT or CPT using APOLLO-Mini (default), APOLLO, GaLore, AdaLOMO, or ReLoRA."""
    cfg = config if isinstance(config, FullFTConfig) else FullFTConfig.from_dict(config)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    t0 = time.time()

    # ReLoRA: iterative merge-and-restart LoRA cycles (tiny memory, full-rank trajectory!)
    if cfg.mode == "relora":
        return _train_relora(ws, mix_or_shard, cfg, log=log, emit=emit, cancel=cancel)

    model, spec, tok, meta, hf_to_gguf, dev, _dt = _materialize_trainable_model(ws, cfg, log=log)
    rows = _build_encoded_rows(mix_or_shard, tok, meta, cfg)
    if not rows:
        raise ValueError("No valid training sequences for full-parameter training.")

    opt_bytes = 0
    history: list[dict[str, Any]] = []
    model.train()

    if cfg.mode == "adalomo":
        mgr = optm.AdaLOMOHookManager(
            model, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, clip_norm=cfg.max_grad_norm
        )
        try:
            step = 0
            for ep in range(cfg.epochs):
                for ids, lbls in rows:
                    if cancel is not None and cancel.is_set():
                        raise tc.Stopped("Stopped")
                    step += 1
                    loss = _forward_lm_loss(model, spec, ids, lbls, dev, cfg)
                    lv = float(loss.item())
                    if math.isfinite(lv):
                        loss.backward()
                    row = {"epoch": ep + 1, "step": step, "train_loss": round(lv, 4)}
                    history.append(row)
                    if emit:
                        emit({"kind": "train_step", **row})
                    if cfg.max_steps and step >= cfg.max_steps:
                        break
                if cfg.max_steps and step >= cfg.max_steps:
                    break
            opt_bytes = mgr.state_bytes()
        finally:
            mgr.remove()
    else:
        if cfg.mode == "apollo_mini":
            opt = optm.ApolloOptimizer(model.parameters(), lr=cfg.learning_rate, rank=1, scale_type="tensor", weight_decay=cfg.weight_decay)
        elif cfg.mode == "apollo":
            opt = optm.ApolloOptimizer(model.parameters(), lr=cfg.learning_rate, rank=cfg.rank, scale_type="channel", weight_decay=cfg.weight_decay)
        else:  # galore
            opt = optm.GaLoreAdamW(model.parameters(), lr=cfg.learning_rate, rank=cfg.rank, weight_decay=cfg.weight_decay)
        step = 0
        for ep in range(cfg.epochs):
            for ids, lbls in rows:
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                step += 1
                opt.zero_grad(set_to_none=True)
                loss = _forward_lm_loss(model, spec, ids, lbls, dev, cfg)
                lv = float(loss.item())
                if math.isfinite(lv):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    opt.step()
                row = {"epoch": ep + 1, "step": step, "train_loss": round(lv, 4)}
                history.append(row)
                if emit:
                    emit({"kind": "train_step", **row})
                if cfg.max_steps and step >= cfg.max_steps:
                    break
            if cfg.max_steps and step >= cfg.max_steps:
                break
        opt_bytes = opt.state_bytes()

    out_dir = core.workspace_dir(ws) / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_format == "safetensors":
        sf_dir = out_dir / f"{ws}_fullft_{cfg.name}_hf"
        sf_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(sf_dir) if hasattr(model, "save_pretrained") else torch.save(model.state_dict(), sf_dir / "pytorch_model.bin")
        out_path = sf_dir
    else:
        out_path = out_dir / f"{ws}_fullft_{cfg.name}.gguf"
        _export_full_gguf(ws, model, spec, hf_to_gguf, out_path, dtype="F32" if cfg.dtype == "fp32" else "F16")

    adamw_ref_bytes = sum(int(p.numel()) * 8 for p in model.parameters())
    del model
    gc.collect()
    return {
        "name": cfg.name,
        "mode": cfg.mode,
        "objective": cfg.objective,
        "steps": len(history),
        "init_loss": history[0]["train_loss"] if history else None,
        "final_loss": history[-1]["train_loss"] if history else None,
        "optimizer_state_bytes": int(opt_bytes),
        "adamw_ref_state_bytes": int(adamw_ref_bytes),
        "state_savings_pct": round(100.0 * (1.0 - opt_bytes / max(1, adamw_ref_bytes)), 1),
        "export_path": str(out_path),
        "history": history,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _train_relora(ws: str, mix_or_shard: Any, cfg: FullFTConfig, *, log=print, emit=None, cancel=None) -> dict[str, Any]:
    """ReLoRA: periodic merge-and-restart LoRA cycles reaching rank up to (cycles * rank)."""
    model, spec, tok, meta, hf_to_gguf, dev, _dt = _materialize_trainable_model(ws, cfg, log=log)
    rows = _build_encoded_rows(mix_or_shard, tok, meta, cfg)
    if not rows:
        raise ValueError("No valid training sequences for ReLoRA.")
    for p in model.parameters():
        p.requires_grad_(False)

    # Collect target linear layers
    lin_targets: list[tuple[str, nn.Linear]] = [
        (nm, mod) for nm, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and ("q_proj" in nm or "k_proj" in nm or "v_proj" in nm or "o_proj" in nm or "down_proj" in nm or "gate_proj" in nm or "up_proj" in nm)
    ]
    history: list[dict[str, Any]] = []
    global_step = 0
    r = max(1, int(cfg.rank))
    scale = float(2 * r) / math.sqrt(float(r))

    for cyc in range(cfg.relora_cycles):
        loras: list[tuple[nn.Linear, nn.Parameter, nn.Parameter]] = []
        handles = []
        for _nm, mod in lin_targets:
            a = nn.Parameter(torch.randn(r, mod.in_features, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(mod.in_features)))
            b = nn.Parameter(torch.zeros(mod.out_features, r, device=dev, dtype=torch.float32))
            def _mk_fwd(pa=a, pb=b, sc=scale):
                def _hk(_m, inp, out):
                    x = inp[0].float()
                    return out + (sc * ((x @ pa.T) @ pb.T)).to(out.dtype)
                return _hk
            handles.append(mod.register_forward_hook(_mk_fwd()))
            loras.append((mod, a, b))
        params = [p for _m, a, b in loras for p in (a, b)]
        opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
        try:
            for s_i in range(cfg.relora_steps_per_cycle):
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
                global_step += 1
                ids, lbls = rows[(global_step - 1) % len(rows)]
                # Jagged warmup per cycle
                warm = min(1.0, (s_i + 1) / max(1, int(0.3 * cfg.relora_steps_per_cycle)))
                for pg in opt.param_groups:
                    pg["lr"] = cfg.learning_rate * warm
                opt.zero_grad(set_to_none=True)
                loss = _forward_lm_loss(model, spec, ids, lbls, dev, cfg)
                lv = float(loss.item())
                if math.isfinite(lv):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                    opt.step()
                row = {"cycle": cyc + 1, "step": global_step, "train_loss": round(lv, 4)}
                history.append(row)
                if emit:
                    emit({"kind": "train_step", **row})
            # Merge LoRA delta permanently into base weight & reset optimizer momentum
            with torch.no_grad():
                for mod, a, b in loras:
                    mod.weight.add_((scale * (b @ a)).to(mod.weight.dtype))
        finally:
            for h in handles:
                h.remove()
            del opt
            gc.collect()

    out_dir = core.workspace_dir(ws) / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ws}_fullft_{cfg.name}.gguf"
    _export_full_gguf(ws, model, spec, hf_to_gguf, out_path, dtype="F32" if cfg.dtype == "fp32" else "F16")
    adamw_ref = sum(int(p.numel()) * 8 for p in model.parameters())
    del model
    gc.collect()
    return {
        "name": cfg.name,
        "mode": "relora",
        "objective": cfg.objective,
        "cycles": cfg.relora_cycles,
        "effective_rank_cap": cfg.relora_cycles * r,
        "steps": len(history),
        "init_loss": history[0]["train_loss"] if history else None,
        "final_loss": history[-1]["train_loss"] if history else None,
        "optimizer_state_bytes": sum(8 * r * (m.in_features + m.out_features) for _n, m in lin_targets),
        "adamw_ref_state_bytes": int(adamw_ref),
        "export_path": str(out_path),
        "history": history,
    }
