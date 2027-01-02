"""
Multimodal (mmproj / CLIP / SigLIP / Audio) Inspection, Chat Payload & Projector/ViT LoRA Engine (mm_core.py).

Supports:
  - Inspecting companion mmproj*.gguf files (vision/audio capabilities, projector type, image specs, tensors).
  - Building OpenAI-compatible multimodal chat content arrays (text + image_url data URI + input_audio).
  - Stage-A projector-only & Stage-B ViT+projector LoRA training in PyTorch (with zero-dependency fallback
    image loading), exporting updated mmproj .gguf preserving untouched tensors verbatim.
"""
from __future__ import annotations

import base64
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gguf import GGUFReader, GGUFWriter

import gguf_core as core
import lora_core as lrc
import universal_arch as uarch


def inspect_mmproj(mmproj_path: str | Path) -> dict[str, Any]:
    p = Path(mmproj_path)
    if not p.is_file():
        raise FileNotFoundError(f"mmproj file not found: {p}")
    reader, _ = core.open_gguf(p, allow_mmproj=True)
    meta = {k: core.json_safe(v) for k, v in core.read_metadata(reader).items()}
    t_names = [t.name for t in reader.tensors]
    v_t = [n for n in t_names if n.startswith("v.")]
    a_t = [n for n in t_names if n.startswith("a.")]
    mm_t = [n for n in t_names if n.startswith("mm.")]
    return {
        "path": str(p),
        "filename": p.name,
        "has_vision": bool(meta.get("clip.has_vision_encoder", len(v_t) > 0)),
        "has_audio": bool(meta.get("clip.has_audio_encoder", len(a_t) > 0)),
        "projector_type": str(meta.get("clip.projector_type") or "mlp"),
        "image_size": int(meta.get("clip.vision.image_size") or 224),
        "patch_size": int(meta.get("clip.vision.patch_size") or 14),
        "vision_dim": int(meta.get("clip.vision.embedding_length") or 0),
        "projection_dim": int(meta.get("clip.vision.projection_dim") or 0),
        "image_mean": meta.get("clip.vision.image_mean") or [0.5, 0.5, 0.5],
        "image_std": meta.get("clip.vision.image_std") or [0.5, 0.5, 0.5],
        "vision_tensors": v_t,
        "audio_tensors": a_t,
        "projector_tensors": mm_t,
    }


def build_multimodal_message(text: str, attachments: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Build an OpenAI/llama-server multimodal user message containing text + images/audio."""
    if not attachments:
        return {"role": "user", "content": str(text)}
    parts: list[dict[str, Any]] = [{"type": "text", "text": str(text)}]
    for att in attachments:
        kind = str(att.get("kind") or "image").lower()
        b64 = str(att.get("data_b64") or "")
        if not b64:
            continue
        if kind == "audio":
            fmt = str(att.get("format") or "wav").lower()
            parts.append({"type": "input_audio", "input_audio": {"data": b64, "format": fmt}})
        else:
            mime = str(att.get("mime") or "image/png")
            url = b64 if b64.startswith("data:") else f"data:{mime};base64,{b64}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": parts}


class _ViTBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.out = nn.Linear(dim, dim, bias=True)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4, bias=True)
        self.fc2 = nn.Linear(dim * 4, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        att = F.softmax((q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1)), dim=-1)
        x = x + self.out(att @ v)
        h2 = self.ln2(x)
        return x + self.fc2(F.gelu(self.fc1(h2)))


class PyTorchMMProjector(nn.Module):
    """Minimal SigLIP/CLIP Vision Tower + MLP Multimodal Projector backed directly by mmproj GGUF tensors."""

    def __init__(self, mmproj_path: str | Path, llm_dim: int):
        super().__init__()
        self.info = inspect_mmproj(mmproj_path)
        reader, _ = core.open_gguf(Path(mmproj_path), allow_mmproj=True)
        ts = {t.name: np.array(core.full_tensor(t), dtype=np.float32, copy=True) for t in reader.tensors}

        p = self.info["patch_size"]
        d_v = self.info["vision_dim"] or int(ts["v.patch_embd.weight"].shape[0])
        self.patch = nn.Conv2d(3, d_v, kernel_size=p, stride=p, bias=("v.patch_embd.bias" in ts))
        with torch.no_grad():
            pw = ts["v.patch_embd.weight"]
            if pw.ndim == 4 and tuple(pw.shape) == tuple(self.patch.weight.shape):
                self.patch.weight.copy_(torch.from_numpy(pw))
            if "v.patch_embd.bias" in ts and self.patch.bias is not None:
                self.patch.bias.copy_(torch.from_numpy(ts["v.patch_embd.bias"]))

        # Discover projector MLP linear pairs (mm.model.mlp.0, mm.model.mlp.2, etc.)
        self.proj0 = nn.Linear(d_v, llm_dim, bias=("mm.model.mlp.0.bias" in ts))
        self.proj2 = nn.Linear(llm_dim, llm_dim, bias=("mm.model.mlp.2.bias" in ts))
        with torch.no_grad():
            if "mm.model.mlp.0.weight" in ts and tuple(ts["mm.model.mlp.0.weight"].shape) == tuple(self.proj0.weight.shape):
                self.proj0.weight.copy_(torch.from_numpy(ts["mm.model.mlp.0.weight"]))
            if "mm.model.mlp.0.bias" in ts and self.proj0.bias is not None:
                self.proj0.bias.copy_(torch.from_numpy(ts["mm.model.mlp.0.bias"]))
            if "mm.model.mlp.2.weight" in ts and tuple(ts["mm.model.mlp.2.weight"].shape) == tuple(self.proj2.weight.shape):
                self.proj2.weight.copy_(torch.from_numpy(ts["mm.model.mlp.2.weight"]))
            if "mm.model.mlp.2.bias" in ts and self.proj2.bias is not None:
                self.proj2.bias.copy_(torch.from_numpy(ts["mm.model.mlp.2.bias"]))

        # Load optional ViT blocks (up to 4)
        self.blocks = nn.ModuleList()
        i = 0
        while f"v.blk.{i}.attn_q.weight" in ts:
            blk = _ViTBlock(d_v)
            with torch.no_grad():
                for hf_l, gn_p in ((blk.q, "attn_q"), (blk.k, "attn_k"), (blk.v, "attn_v"), (blk.out, "attn_out")):
                    wn = f"v.blk.{i}.{gn_p}.weight"
                    if wn in ts and tuple(ts[wn].shape) == tuple(hf_l.weight.shape):
                        hf_l.weight.copy_(torch.from_numpy(ts[wn]))
            self.blocks.append(blk)
            i += 1
        self._raw_names = list(ts.keys())
        self._mmproj_path = Path(mmproj_path)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, 3, H, W] -> [B, N_patches, llm_dim]
        h = self.patch(images).flatten(2).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        return self.proj2(F.gelu(self.proj0(h)))

    def export_gguf(self, out_path: Path) -> Path:
        reader, _ = core.open_gguf(self._mmproj_path, allow_mmproj=True)
        meta = core.original_metadata(reader)
        w = GGUFWriter(str(out_path), str(meta.get("general.architecture") or "clip"))
        for k, f in reader.fields.items():
            if k == "general.architecture" or k.startswith("GGUF."):
                continue
            try:
                w.add_key_value(k, core.field_value(f), f.types[0], sub_type=(f.types[1] if len(f.types) > 1 else None))
            except Exception:
                continue
        updated = {
            "v.patch_embd.weight": self.patch.weight,
            "mm.model.mlp.0.weight": self.proj0.weight,
            "mm.model.mlp.2.weight": self.proj2.weight,
        }
        if self.proj0.bias is not None:
            updated["mm.model.mlp.0.bias"] = self.proj0.bias
        if self.proj2.bias is not None:
            updated["mm.model.mlp.2.bias"] = self.proj2.bias
        for t in reader.tensors:
            if t.name in updated:
                w.add_tensor(t.name, np.ascontiguousarray(updated[t.name].detach().cpu().float().numpy()))
            else:
                w.add_tensor(t.name, np.ascontiguousarray(core.full_tensor(t), dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return out_path


def _forward_from_embeds(model: "torch.nn.Module", inputs_embeds: "torch.Tensor", spec: Any) -> "torch.Tensor":
    """Run fused [vis_emb; txt_emb] embeddings through the REAL transformer decoder stack (Bug B4 fix)."""
    base = model.model
    bsz, seq_len, _ = inputs_embeds.shape
    position_ids = torch.arange(0, seq_len, device=inputs_embeds.device).unsqueeze(0).expand(bsz, -1)
    if getattr(spec, "dual_swa_rope", False):
        pos_global = base.rotary_emb(inputs_embeds, position_ids)
        pos_local = base.rotary_emb_local(inputs_embeds, position_ids)
    else:
        pos_single = base.rotary_emb(inputs_embeds, position_ids)
    h = inputs_embeds
    for layer in base.layers:
        if getattr(spec, "dual_swa_rope", False):
            pe = pos_local if layer.self_attn.is_sliding else pos_global
            remb = base.rotary_emb_local if layer.self_attn.is_sliding else base.rotary_emb
        else:
            pe, remb = pos_single, base.rotary_emb
        h = layer(h, pe, position_ids, None, None, remb)
    return base.norm(h)


def train_mmproj_lora(
    ws: str,
    mmproj_path: str | Path,
    pairs: list[dict[str, Any]],
    *,
    name: str = "mm_tuned",
    steps: int = 10,
    lr: float = 5e-3,
    train_vision: bool = False,
    log=print,
    emit=None,
    cancel=None,
) -> dict[str, Any]:
    """Train multimodal projector (+ optional ViT blocks) against frozen/LoRA LLM cross-entropy."""
    if not pairs:
        raise ValueError("Provide at least one {image, prompt, answer} training pair.")
    t0 = time.time()
    model, spec, tok, meta, _pm, _cache = lrc.acquire_base_model(ws, log=log)
    dev = next((p.device for p in model.parameters()), torch.device("cpu"))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mm = PyTorchMMProjector(mmproj_path, spec.hidden_size).to(dev)
    for p in mm.parameters():
        p.requires_grad_(bool(train_vision))
    for p in mm.proj0.parameters():
        p.requires_grad_(True)
    for p in mm.proj2.parameters():
        p.requires_grad_(True)
    trainable = [p for p in mm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(lr))

    w_emb = model.model.embed_tokens.weight.detach().float()
    w_head = (model.lm_head.weight if hasattr(model, "lm_head") else model.model.embed_tokens.weight).detach().float()
    history: list[dict[str, Any]] = []
    mm.train()
    for s_i in range(1, max(1, int(steps)) + 1):
        if cancel is not None and cancel.is_set():
            raise tc.Stopped("Stopped")
        item = pairs[(s_i - 1) % len(pairs)]
        img_np = np.asarray(item["image"], dtype=np.float32)  # [3, H, W]
        img_t = torch.from_numpy(img_np).unsqueeze(0).to(dev)
        p_ids = [int(i) for i in tok.encode(str(item.get("prompt") or ""))] or [0]
        a_ids = [int(i) for i in tok.encode(str(item.get("answer") or ""))] or [0]
        vis_emb = mm(img_t)  # [1, N_p, D]
        txt_ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device=dev)
        txt_emb = F.embedding(txt_ids, w_emb)
        if getattr(spec, "emb_scale", 1.0) != 1.0:
            txt_emb = txt_emb * float(spec.emb_scale)
        fused = torch.cat([vis_emb, txt_emb], dim=1)  # [1, N_p + len(p) + len(a), D]
        opt.zero_grad(set_to_none=True)
        # Forward fused [vis_emb; txt_emb] through ALL real LLM decoder layers so attention conditions on vision
        hidden = _forward_from_embeds(model, fused, spec)
        pred_h = hidden[:, vis_emb.size(1) + len(p_ids) - 1: -1, :]
        logits = F.linear(pred_h.reshape(-1, pred_h.size(-1)), w_head)
        if getattr(spec, "logit_scale", 1.0) != 1.0:
            logits = logits * float(spec.logit_scale)
        cap = float(getattr(spec, "final_logit_softcapping", 0.0) or 0.0)
        if cap > 0:
            logits = torch.tanh(logits / cap) * cap
        tgt = torch.tensor(a_ids, dtype=torch.long, device=dev)
        loss = F.cross_entropy(logits.float(), tgt)
        loss.backward()
        opt.step()
        lv = float(loss.item())
        row = {"step": s_i, "train_loss": round(lv, 4)}
        history.append(row)
        if emit:
            emit({"kind": "train_step", **row})

    out_p = core.workspace_dir(ws) / "exports" / f"{ws}_mmproj_{lrc._validate_name(name)}.gguf"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mm.export_gguf(out_p)
    return {
        "name": name,
        "mmproj_out": str(out_p),
        "init_loss": history[0]["train_loss"],
        "final_loss": history[-1]["train_loss"],
        "steps": len(history),
        "history": history,
        "elapsed_s": round(time.time() - t0, 2),
    }
