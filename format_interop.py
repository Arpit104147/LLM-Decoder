"""
Universal Format Interoperability Engine (format_interop.py).

Supports:
  - Zero-dependency SafeTensorsReader (single & sharded model.safetensors.index.json, F32/F16/BF16/I32/U32/I8/U8)
  - Format detection: 'gguf' | 'hf_safetensors' | 'awq' | 'exl2' | 'mlx'
  - Exact AWQ (4-bit interleaved nibble unpack), MLX (affine uint32 unpack), and EXL2 (group-scale unpack)
  - Direct Hugging Face safetensors <-> GGUF conversion (with exact HF<->GGUF RoPE permutation)
"""
from __future__ import annotations

import json
import mmap
from pathlib import Path
import struct
from typing import Any

import numpy as np
from gguf import GGUFWriter

import gguf_core as core
import lora_core as lrc

_ST_DTYPES = {
    "F32": np.float32, "F16": np.float16, "I32": np.int32, "U32": np.uint32,
    "I16": np.int16, "U16": np.uint16, "I8": np.int8, "U8": np.uint8, "I64": np.int64,
}


class SafeTensorsReader:
    """Zero-dependency mmap-backed reader for .safetensors files (supports BF16 -> FP32 cleanly)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._f = self.path.open("rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
        self._data_start = 8 + hdr_len
        raw_hdr = self._mm[8: self._data_start].decode("utf-8")
        self._hdr = json.loads(raw_hdr)
        self.metadata = self._hdr.pop("__metadata__", {})

    def keys(self) -> list[str]:
        return list(self._hdr.keys())

    def get_tensor(self, name: str) -> np.ndarray:
        info = self._hdr[name]
        dt_s = info["dtype"]
        shape = tuple(int(x) for x in info["shape"])
        s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        buf = self._mm[self._data_start + s0: self._data_start + s1]
        if dt_s == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).copy()
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        dt = _ST_DTYPES.get(dt_s)
        if dt is None:
            raise ValueError(f"Unsupported safetensors dtype: {dt_s}")
        return np.frombuffer(buf, dtype=dt).copy().reshape(shape)

    def close(self) -> None:
        self._mm.close()
        self._f.close()

    def __enter__(self) -> "SafeTensorsReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def write_safetensors(path: str | Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> Path:
    """Zero-dependency .safetensors writer (F32/F16/I32/U32/I8/U8)."""
    np_to_st = {np.dtype("float32"): "F32", np.dtype("float16"): "F16", np.dtype("int32"): "I32",
                np.dtype("uint32"): "U32", np.dtype("int8"): "I8", np.dtype("uint8"): "U8"}
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs: list[bytes] = []
    off = 0
    for k, arr in tensors.items():
        c = np.ascontiguousarray(arr)
        dt_s = np_to_st.get(c.dtype)
        if dt_s is None:
            c = c.astype(np.float32)
            dt_s = "F32"
        raw = c.tobytes()
        header[k] = {"dtype": dt_s, "shape": list(c.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hdr_b = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_b) % 8)) % 8
    hdr_b += b" " * pad
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_b)))
        f.write(hdr_b)
        for b in blobs:
            f.write(b)
    return out


# ------------------------------------------------------------------ AWQ / MLX / EXL2 Unpackers

_AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


def unpack_awq_4bit(qweight: np.ndarray, qzeros: np.ndarray, scales: np.ndarray, group_size: int = 128) -> np.ndarray:
    """Exact AutoAWQ int32 interleaved 4-bit unpack -> FP32 [out_features, in_features].
    qweight: [in_f, out_f // 8] int32/uint32
    qzeros:  [in_f // g, out_f // 8] int32/uint32
    scales:  [in_f // g, out_f] float
    """
    qw = np.asarray(qweight, dtype=np.uint32)
    qz = np.asarray(qzeros, dtype=np.uint32)
    sc = np.asarray(scales, dtype=np.float32)
    in_f, n_pack = qw.shape
    out_f = n_pack * 8
    w_nib = np.empty((in_f, out_f), dtype=np.float32)
    z_nib = np.empty((qz.shape[0], out_f), dtype=np.float32)
    for k, sh in enumerate(_AWQ_ORDER):
        w_nib[:, k::8] = ((qw >> (4 * sh)) & 0x0F).astype(np.float32)
        z_nib[:, k::8] = ((qz >> (4 * sh)) & 0x0F).astype(np.float32)
    g_idx = np.arange(in_f) // int(group_size)
    # Match linear.weight convention [out_f, in_f]
    w_in_out = (w_nib - z_nib[g_idx]) * sc[g_idx]
    return w_in_out.T.astype(np.float32)


def unpack_mlx_affine(weight: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int = 4, group_size: int = 64) -> np.ndarray:
    """Exact Apple MLX uint32 affine quantized unpack -> FP32 [out_features, in_features]."""
    w_u = np.asarray(weight, dtype=np.uint32)
    sc = np.asarray(scales, dtype=np.float32)
    bi = np.asarray(biases, dtype=np.float32)
    out_f, n_pack = w_u.shape
    per_word = 32 // int(bits)
    mask = (1 << int(bits)) - 1
    in_f = n_pack * per_word
    q = np.empty((out_f, in_f), dtype=np.float32)
    for k in range(per_word):
        q[:, k::per_word] = ((w_u >> (k * int(bits))) & mask).astype(np.float32)
    g_idx = np.arange(in_f) // int(group_size)
    return (q * sc[:, g_idx] + bi[:, g_idx]).astype(np.float32)


def unpack_exl2_group(q_weight: np.ndarray, q_scale: np.ndarray, bits: int = 4, group_size: int = 32) -> np.ndarray:
    """Decode an EXL2 quantized group matrix (packed unsigned bits centered at 2^(b-1)) -> FP32 [out_f, in_f]."""
    qw = np.asarray(q_weight, dtype=np.uint32)
    sc = np.asarray(q_scale, dtype=np.float32)
    out_f, n_pack = qw.shape
    per_word = 32 // int(bits)
    mask = (1 << int(bits)) - 1
    zero = float(1 << (int(bits) - 1))
    in_f = n_pack * per_word
    q = np.empty((out_f, in_f), dtype=np.float32)
    for k in range(per_word):
        q[:, k::per_word] = ((qw >> (k * int(bits))) & mask).astype(np.float32) - zero
    g_idx = np.arange(in_f) // int(group_size)
    return (q * sc[:, g_idx]).astype(np.float32)


def detect_model_format(path: str | Path) -> str:
    p = Path(path)
    if p.is_file() and p.suffix.lower() == ".gguf":
        return "gguf"
    if not p.is_dir():
        raise FileNotFoundError(f"Model path not found: {p}")
    cfg_p = p / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    qcfg = cfg.get("quantization_config") or cfg.get("quantization") or {}
    if isinstance(qcfg, dict):
        qm = str(qcfg.get("quant_method") or "").lower()
        if qm == "awq":
            return "awq"
        if qm == "exl2" or "exl2" in qm:
            return "exl2"
        if "group_size" in qcfg and "bits" in qcfg and not qm:
            return "mlx"
    if list(p.glob("*.safetensors")):
        return "hf_safetensors"
    if list(p.glob("*.gguf")):
        return "gguf"
    raise ValueError(f"Unrecognized model directory format: {p}")


_HF_SUFFIX_TO_GGUF = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def hf_name_to_gguf(name: str) -> str | None:
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    if name == "lm_head.weight":
        return "output.weight"
    parts = name.split(".")
    if len(parts) >= 4 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        suf = ".".join(parts[3:])
        if suf in _HF_SUFFIX_TO_GGUF:
            return f"blk.{parts[2]}.{_HF_SUFFIX_TO_GGUF[suf]}"
    return None


def _embed_tokenizer_json(w: GGUFWriter, src_dir: Path) -> bool:
    """Embed Hugging Face tokenizer.json metadata into GGUF so trace_core & llama.cpp load it directly."""
    tok_p = src_dir / "tokenizer.json"
    if not tok_p.is_file():
        return False
    try:
        td = json.loads(tok_p.read_text(encoding="utf-8"))
        model_sec = td.get("model") or {}
        vocab = model_sec.get("vocab") or {}
        if not vocab:
            return False
        max_id = max(int(v) for v in vocab.values())
        tokens = [""] * (max_id + 1)
        for tok_s, tid in vocab.items():
            tokens[int(tid)] = str(tok_s)
        added = td.get("added_tokens") or []
        ttypes = [1] * len(tokens)
        for ad in added:
            aid = int(ad.get("id", -1))
            content = str(ad.get("content", ""))
            if aid >= len(tokens):
                ext = aid - len(tokens) + 1
                tokens.extend([""] * ext)
                ttypes.extend([1] * ext)
            if 0 <= aid < len(tokens):
                tokens[aid] = content
                ttypes[aid] = 3 if ad.get("special") else 4
        mtype = str(model_sec.get("type") or "BPE").lower()
        gguf_tok_model = "gpt2" if "bpe" in mtype else ("llama" if "unigram" in mtype else "gpt2")
        w.add_string("tokenizer.ggml.model", gguf_tok_model)
        if gguf_tok_model == "gpt2":
            w.add_string("tokenizer.ggml.pre", "default")
        w.add_token_list(tokens)
        w.add_token_types(ttypes)
        merges_raw = model_sec.get("merges") or []
        if merges_raw:
            merges = [" ".join(m) if isinstance(m, list) else str(m) for m in merges_raw]
            w.add_token_merges(merges)
        tcfg_p = src_dir / "tokenizer_config.json"
        if tcfg_p.is_file():
            tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
            if isinstance(tcfg.get("bos_token"), str) and tcfg["bos_token"] in vocab:
                w.add_bos_token_id(int(vocab[tcfg["bos_token"]]))
            if isinstance(tcfg.get("eos_token"), str) and tcfg["eos_token"] in vocab:
                w.add_eos_token_id(int(vocab[tcfg["eos_token"]]))
            tmpl = tcfg.get("chat_template")
            if isinstance(tmpl, str) and tmpl.strip():
                w.add_chat_template(tmpl)
        return True
    except Exception:
        return False


def _unpack_safetensor_dict(sr: SafeTensorsReader, fmt: str, qcfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Unpack all linear weights (including AWQ, MLX, EXL2 packed groups) into FP32 tensors."""
    keys = list(sr.keys())
    key_set = set(keys)
    out: dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    gs = int(qcfg.get("group_size") or (32 if fmt == "exl2" else (64 if fmt == "mlx" else 128)))
    bits = int(qcfg.get("bits") or 4)
    for k in keys:
        if k in consumed:
            continue
        if fmt == "awq" and k.endswith(".qweight"):
            base = k[:-len(".qweight")]
            kz, ks = f"{base}.qzeros", f"{base}.scales"
            if kz in key_set and ks in key_set:
                out[f"{base}.weight"] = unpack_awq_4bit(sr.get_tensor(k), sr.get_tensor(kz), sr.get_tensor(ks), group_size=gs)
                consumed.update((k, kz, ks))
                continue
        if fmt == "mlx" and k.endswith(".weight"):
            base = k[:-len(".weight")]
            ks, kb = f"{base}.scales", f"{base}.biases"
            if ks in key_set and kb in key_set:
                out[k] = unpack_mlx_affine(sr.get_tensor(k), sr.get_tensor(ks), sr.get_tensor(kb), bits=bits, group_size=gs)
                consumed.update((k, ks, kb))
                continue
        if fmt == "exl2" and k.endswith(".q_weight"):
            base = k[:-len(".q_weight")]
            ks = f"{base}.q_scale"
            if ks in key_set:
                out[f"{base}.weight"] = unpack_exl2_group(sr.get_tensor(k), sr.get_tensor(ks), bits=bits, group_size=gs)
                consumed.update((k, ks))
                continue
        out[k] = sr.get_tensor(k).astype(np.float32)
        consumed.add(k)
    return out


def import_any_to_gguf(src_dir: str | Path, out_gguf: str | Path, *, log=print) -> dict[str, Any]:
    """Universal importer: HF safetensors, AutoAWQ, Apple MLX, or EXL2 -> valid GGUF with embedded tokenizer (Bug B6 fix)."""
    import torch
    d = Path(src_dir)
    fmt = detect_model_format(d)
    if fmt == "gguf":
        if d.is_file():
            return {"path": str(d), "format_detected": "gguf", "arch": "gguf", "tensors": 0, "tokenizer_embedded": False}
        gfs = sorted(d.glob("*.gguf"))
        if not gfs:
            raise FileNotFoundError(f"No .gguf files in {d}")
        return {"path": str(gfs[0]), "format_detected": "gguf", "arch": "gguf", "tensors": 0, "tokenizer_embedded": False}
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization_config") or cfg.get("quantization") or {}
    arch_raw = str(cfg.get("model_type") or "llama").lower()
    arch = "llama" if "llama" in arch_raw else ("qwen2" if "qwen2" in arch_raw else ("gemma3" if "gemma3" in arch_raw else arch_raw))
    rope_norm = arch in ("llama", "mistral3", "granite", "command-r", "glm4")
    n_h = int(cfg.get("num_attention_heads") or 1)
    n_kv = int(cfg.get("num_key_value_heads") or n_h)
    dim = int(cfg.get("hidden_size") or 64)
    hd = int(cfg.get("head_dim") or (dim // max(1, n_h)))
    n_rot = int(hd)
    n_l = int(cfg.get("num_hidden_layers") or 1)

    sf_files = sorted(d.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files in {d}")

    out_p = Path(out_gguf)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(out_p), arch)
    w.add_uint32(f"{arch}.block_count", n_l)
    w.add_uint32(f"{arch}.embedding_length", dim)
    w.add_uint32(f"{arch}.feed_forward_length", int(cfg.get("intermediate_size") or dim * 2))
    w.add_uint32(f"{arch}.attention.head_count", n_h)
    w.add_uint32(f"{arch}.attention.head_count_kv", n_kv)
    w.add_uint32(f"{arch}.context_length", int(cfg.get("max_position_embeddings") or 2048))
    w.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", float(cfg.get("rms_norm_eps") or 1e-5))
    w.add_float32(f"{arch}.rope.freq_base", float(cfg.get("rope_theta") or 10000.0))
    tok_ok = _embed_tokenizer_json(w, d)

    n_written = 0
    for sf in sf_files:
        with SafeTensorsReader(sf) as sr:
            unpacked = _unpack_safetensor_dict(sr, fmt, qcfg if isinstance(qcfg, dict) else {})
            for k, arr in unpacked.items():
                gn = hf_name_to_gguf(k)
                if not gn:
                    continue
                if rope_norm and gn.endswith(".attn_q.weight"):
                    arr = lrc.permute_hf_to_gguf_rope(torch.from_numpy(arr), n_h, hd, n_rot).numpy()
                elif rope_norm and gn.endswith(".attn_k.weight"):
                    arr = lrc.permute_hf_to_gguf_rope(torch.from_numpy(arr), n_kv, hd, n_rot).numpy()
                w.add_tensor(gn, np.ascontiguousarray(arr))
                n_written += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log(f"Converted [{fmt}] {d.name} -> {out_p.name} ({n_written} tensors, tokenizer={'embedded' if tok_ok else 'none'}).")
    return {"path": str(out_p), "format_detected": fmt, "arch": arch, "tensors": n_written, "tokenizer_embedded": tok_ok}


def import_hf_to_gguf(src_dir: str | Path, out_gguf: str | Path, *, log=print) -> dict[str, Any]:
    """Convert a Hugging Face / AWQ / MLX / EXL2 safetensors directory into a valid GGUF."""
    return import_any_to_gguf(src_dir, out_gguf, log=log)


def export_ws_to_safetensors(ws: str, out_dir: str | Path, *, log=print) -> dict[str, Any]:
    """Export ANY workspace GGUF into a Hugging Face safetensors directory + config.json."""
    import torch
    d = core.workspace_dir(ws)
    _, reader, ot = core.open_source(d, check=False)
    meta = core.original_metadata(reader)
    arch = str(meta.get("general.architecture") or "llama")
    rope_norm = arch in ("llama", "mistral3", "granite", "command-r", "glm4")
    n_h = int(meta.get(f"{arch}.attention.head_count") or 1)
    n_kv = int(meta.get(f"{arch}.attention.head_count_kv") or n_h)
    dim = int(meta.get(f"{arch}.embedding_length") or 64)
    hd = int(meta.get(f"{arch}.attention.key_length") or (dim // max(1, n_h)))
    n_rot = int(meta.get(f"{arch}.rope.dimension_count") or hd)

    gguf_to_hf = {v: k for k, v in _HF_SUFFIX_TO_GGUF.items()}
    st_tensors: dict[str, np.ndarray] = {}
    for gn, rt in ot.items():
        arr = np.array(core.full_tensor(rt), dtype=np.float32, copy=True)
        if gn == "token_embd.weight":
            st_tensors["model.embed_tokens.weight"] = arr
        elif gn == "output_norm.weight":
            st_tensors["model.norm.weight"] = arr
        elif gn == "output.weight":
            st_tensors["lm_head.weight"] = arr
        elif gn.startswith("blk."):
            parts = gn.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit() and parts[2] in gguf_to_hf:
                if rope_norm and parts[2] == "attn_q.weight":
                    arr = lrc.unpermute_gguf_rope(torch.from_numpy(arr), n_h, hd, n_rot).numpy()
                elif rope_norm and parts[2] == "attn_k.weight":
                    arr = lrc.unpermute_gguf_rope(torch.from_numpy(arr), n_kv, hd, n_rot).numpy()
                st_tensors[f"model.layers.{parts[1]}.{gguf_to_hf[parts[2]]}"] = arr

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    sf_p = write_safetensors(od / "model.safetensors", st_tensors, metadata={"format": "pt", "source": "llm-decoder"})
    cfg = {
        "model_type": arch,
        "hidden_size": dim,
        "num_hidden_layers": int(meta.get(f"{arch}.block_count") or 1),
        "num_attention_heads": n_h,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "intermediate_size": int(meta.get(f"{arch}.feed_forward_length") or dim * 2),
        "max_position_embeddings": int(meta.get(f"{arch}.context_length") or 2048),
        "rms_norm_eps": float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon") or 1e-5),
        "rope_theta": float(meta.get(f"{arch}.rope.freq_base") or 10000.0),
    }
    (od / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log(f"Exported {len(st_tensors)} tensors -> {od}")
    return {"dir": str(od), "safetensors": str(sf_p), "tensors": len(st_tensors)}
