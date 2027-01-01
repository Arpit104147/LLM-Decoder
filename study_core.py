"""
Read a GGUF model file for study, without extracting a workspace: what is in it, how it tokenizes, what every layer
stores, and the maths each layer performs. Only the header is read; weights stay in the file.

Used by the Study tab, the architecture film and the code generator.

Where the maths comes from is always stated ("status"):
  checked   the Python engine (trace_core) runs this architecture and matches llama.cpp
  source    read from llama.cpp's source, not run here
  names     worked out from the tensor names and shapes only: a likely reading, not verified
"""
import math
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from gguf.constants import GGML_QUANT_SIZES

import gguf_core as core
import inspect_core as ic
import trace_core as tc

# ---------------------------------------------------------------- number formats

# how one number is stored; bits per weight is computed from the block size
FORMATS = {
    "F32": "Plain 32-bit floats: exact, the largest.",
    "F16": "16-bit floats: about 3–4 significant digits.",
    "BF16": "16-bit floats with the range of F32 and fewer digits.",
    "Q8_0": "Blocks of 32 numbers: one shared scale and an 8-bit integer each.",
    "Q4_0": "Blocks of 32: one shared scale and a 4-bit integer each.",
    "Q4_1": "Blocks of 32: a scale and an offset, plus a 4-bit integer each.",
    "Q5_0": "Blocks of 32: one scale and a 5-bit integer each.",
    "Q5_1": "Blocks of 32: a scale, an offset and a 5-bit integer each.",
    "Q4_K": "Blocks of 256 split into groups; each group has its own small scale and offset (4 bits per number).",
    "Q5_K": "Like Q4_K with 5 bits per number.",
    "Q6_K": "Like Q4_K with 6 bits per number.",
    "Q3_K": "Like Q4_K with 3 bits per number.",
    "Q2_K": "Like Q4_K with 2 bits per number.",
    "IQ4_XS": "Importance-weighted 4-bit format: values picked from small learned tables.",
    "IQ4_NL": "4 bits per number, each picking one of 16 unevenly spaced levels times the block's scale.",
    "IQ3_XXS": "About 3 bits per number: each group of values is looked up in a fixed codebook.",
    "IQ3_S": "About 3.4 bits per number, codebook based.",
    "IQ2_XXS": "About 2 bits per number, codebook based; the smallest of the common formats.",
    "IQ2_XS": "About 2.3 bits per number, codebook based.",
    "IQ2_S": "About 2.5 bits per number, codebook based.",
    "IQ1_S": "About 1.5 bits per number.",
    "Q1_0": "1 bit per number (only the sign) plus one scale per 128.",
    "Q2_0": "2 bits per number (−1, 0, 1, 2 times the scale) with one scale per 64.",
    "NVFP4": "NVIDIA's 4-bit floating point: one 8-bit scale per 16 numbers.",
    "MXFP4": "Open-compute 4-bit floating point: one shared exponent per 32 numbers.",
    "F8_E4M3": "8-bit floating point with four exponent bits and three fraction bits.",
    "PTQ1_0": "Ternary values with one 16-bit scale shared by 128 weights.",
    "I8": "8-bit integers.", "I32": "32-bit integers.",
}


def bits_per_weight(type_name):
    from gguf_compat import quant_type
    if type_name.startswith("GGML_TYPE_"):
        return None
    bs, ts = GGML_QUANT_SIZES[quant_type(type_name)]
    return 8 * ts / bs


# ---------------------------------------------------------------- settings in plain words

SETTINGS = {
    "block_count": ("Layers", "How many times the hidden vector is processed."),
    "context_length": ("Context length", "Most tokens the model was built to read at once."),
    "embedding_length": ("Hidden size", "Numbers in the vector that represents one token."),
    "feed_forward_length": ("MLP width", "Neurons in each layer's MLP."),
    "attention.head_count": ("Attention heads", "Independent 'looks' at earlier tokens per layer."),
    "attention.head_count_kv": ("Key/value heads", "Heads that keep their own keys and values; query heads share them."),
    "attention.key_length": ("Head size", "Numbers in one query or key vector."),
    "attention.value_length": ("Value size", "Numbers in one value vector."),
    "attention.sliding_window": ("Sliding window", "Some layers only look this many tokens back."),
    "attention.layer_norm_rms_epsilon": ("Norm epsilon", "Small number that stops division by zero in the norms."),
    "rope.freq_base": ("RoPE base", "Sets how fast the position rotation turns."),
    "rope.dimension_count": ("Rotated dimensions", "How many numbers of each head carry position."),
    "expert_count": ("Experts", "Separate MLPs a router can choose from."),
    "expert_used_count": ("Experts per token", "How many the router picks for each token."),
    "expert_feed_forward_length": ("Expert width", "Neurons in one expert."),
    "expert_shared_feed_forward_length": ("Shared expert width", "Neurons of the expert every token uses."),
    "vocab_size": ("Vocabulary", "Distinct tokens."),
    "ssm.inner_size": ("Memory channels", "Width of the recurrent memory block."),
    "ssm.state_size": ("Memory state size", "Numbers remembered per channel or head."),
    "ssm.conv_kernel": ("Memory filter length", "Tokens the small filter before the memory looks at."),
    "ssm.group_count": ("Memory groups", "Heads or groups sharing memory parameters."),
    "full_attention_interval": ("Full attention every", "Every n-th layer uses full attention; the rest use linear attention."),
    "embedding_length_per_layer_input": ("N-gram row size", "Numbers in one row of the n-gram table."),
    "ple.ngram_size": ("N-gram length", "How many recent tokens are hashed together."),
    "ple.heads_per_ngram": ("Rows per n-gram", "Table rows read for each word group."),
    "hyper_connection.count": ("Residual streams", "Parallel copies of the running result."),
    "loop.count": ("Loop passes", "How many times the looped layers run."),
    "num_loops": ("Loop passes", "How many times the looped layers run."),
    "final_logit_softcapping": ("Score soft cap", "Scores are squashed smoothly to stay below this."),
    "logit_scale": ("Score multiplier", "Final scores are rescaled by this."),
}


def _value(v):
    if isinstance(v, list):
        uniq = list(dict.fromkeys(str(x) for x in v))
        if len(uniq) == 1:
            return f"{v[0]} (every layer)"
        return ", ".join(uniq[:8]) + (" …" if len(uniq) > 8 else "") + f"  (per layer, {len(v)} values)"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def settings(meta):
    arch = meta.get("general.architecture", "")
    out = []
    for key, v in meta.items():
        if not key.startswith(arch + "."):
            continue
        short = key[len(arch) + 1:]
        label, explain = SETTINGS.get(short, (short, ""))
        out.append({"key": key, "label": label, "value": _value(v), "explain": explain, "known": short in SETTINGS})
    return sorted(out, key=lambda x: (not x["known"], list(SETTINGS).index(x["key"][len(arch) + 1:]) if x["known"] else 0))


# ---------------------------------------------------------------- opening a file

_OPEN = {}
_LOCK = threading.Lock()


def resolve(path):
    p = Path(str(path or "").strip().strip('"')).expanduser()
    if p.suffix.lower() != ".gguf" or p.name.lower().startswith("mmproj"):
        raise ValueError("Choose a language model .gguf file (not an mmproj projector)")
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    return core.split_parts(p.resolve())[0]


def open_model(path):
    """Header of a model file: metadata and tensor list (cached; re-read when the file changes)."""
    p = resolve(path)
    parts = core.split_parts(p)
    stamp = tuple((str(x), x.stat().st_mtime_ns, x.stat().st_size) for x in parts)
    with _LOCK:
        m = _OPEN.get(str(p))
        if m and m["stamp"] == stamp:
            return m
        reader = core.open_gguf(p, allow_opaque=True)[0]
        meta = {k: core.json_safe(v) for k, v in core.read_metadata(reader).items()}
        if not meta.get("general.architecture"):
            raise ValueError("This GGUF file doesn't say which architecture it is")
        tensors = {}
        for shard, part in zip(parts, getattr(reader, "parts", [reader])):
            for t in part.tensors:
                shape = tuple(int(v) for v in reversed(t.shape))
                tensors[t.name] = {"name": t.name, "shape": shape, "type": t.tensor_type.name,
                                   "n": int(t.n_elements), "bytes": int(t.n_bytes),
                                   "shard": shard.name, "offset": int(t.data_offset)}
        m = {"path": str(p), "parts": [str(x) for x in parts], "stamp": stamp, "meta": meta, "tensors": tensors,
             "reader": reader, "tok": None}
        while len(_OPEN) >= 2:
            _OPEN.pop(next(iter(_OPEN)))
        _OPEN[str(p)] = m
        return m


def tensor(m, name):
    """The reader's tensor object (for decoding values)."""
    for t in m["reader"].tensors:
        if t.name == name:
            return t
    raise KeyError(name)


def local_models():
    """Language-model files found in LM Studio's folder and in the workspaces (read-only scan)."""
    found = {}
    try:
        root = core.lmstudio_models_dir()
        for p in sorted(root.rglob("*.gguf")):
            found[str(p)] = root
    except (FileNotFoundError, OSError):
        pass
    for w in core.list_workspaces():
        src = w.get("gguf_path")
        if src and Path(src).is_file():
            found.setdefault(str(Path(src)), Path(src).parent.parent)
    out = []
    for path in found:
        p = Path(path)
        if p.name.lower().startswith(("mmproj", "ggml-vocab")):
            continue
        split = core.SPLIT_RX.match(p.name)
        if split and int(split["no"]) != 1:
            continue
        try:
            size = sum(x.stat().st_size for x in core.split_parts(p))
        except (OSError, FileNotFoundError):
            continue
        out.append({"path": path, "name": (split["base"] if split else p.stem), "bytes": size,
                    "parts": int(split["n"]) if split else 1})
    return sorted(out, key=lambda x: x["name"].lower())


# ---------------------------------------------------------------- looking at a tensor's numbers

def peek(path, name, row=0, rows=8, cols=10, column=0, indices=None):
    """A window into any slice of a tensor, decoding only overlapping blocks."""
    m = open_model(path)
    if name not in m["tensors"]:
        raise ValueError(f"No tensor named {name!r} in this file")
    info = m["tensors"][name]
    if info["type"].startswith("GGML_TYPE_"):
        raise ValueError(f"{name} uses {info['type']}. This build can show the tensor's metadata and copy its bytes.")
    t = tensor(m, name)
    shape = info["shape"]
    leading = shape[:-2]
    indices = [0] * len(leading) if indices is None else list(indices)
    if len(indices) != len(leading) or any(not 0 <= int(i) < n for i, n in zip(indices, leading)):
        raise ValueError("Tensor slice indices are outside its shape.")
    where = list(map(int, indices))
    total, width = (shape[-2] if len(shape) > 1 else 1), shape[-1]
    row = max(0, min(int(row), total - 1))
    column = max(0, min(int(column), width - 1))
    outer = int(np.ravel_multi_index(tuple(where), leading)) if leading else 0
    rows = max(1, min(int(rows), 32, total - row))
    cols = max(1, min(int(cols), 32, width - column))
    block = core.tensor_tile(t, outer * total + row, rows, column, cols)
    v = block.astype(np.float64)
    return core.json_safe({**info, "shape": list(shape), "row": row, "column": column, "n_rows": total,
            "n_cols": width, "slice": where, "values": block.tolist(),
            "stats": {"of": int(v.size), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                      "std": float(v.std())},
            "bits": round(bits_per_weight(info["type"]), 2), "how": FORMATS.get(info["type"], ""),
            **{k: v2 for k, v2 in _describe(name).items() if k in ("role", "explain", "group")}})


# ---------------------------------------------------------------- where the data is

GROUPS = {
    "embedding": ("Token embeddings", "One vector per token: the model's dictionary."),
    "ngram": ("N-gram table and gate", "Rows looked up from the last few tokens: stored word-sequence knowledge."),
    "attention": ("Attention", "Projections that decide which earlier tokens to read and what to take."),
    "state-space": ("Recurrent memory", "Matrices that update a running memory instead of looking back."),
    "convolution": ("Short convolution", "Small filters over the last few tokens."),
    "rwkv": ("RWKV mixing", "RWKV's time and channel mixing."),
    "mlp": ("MLP (dense)", "Neurons every token passes through."),
    "moe": ("Experts and router", "Many MLPs, of which each token uses only a few."),
    "hyper-connection": ("Hyper-connections", "Parallel residual streams."),
    "loop": ("Loop control", "Weights that adjust repeated passes."),
    "residual": ("Residual selection", "Attention over earlier layers' outputs."),
    "norm": ("Norms", "Keep numbers at a steady size."),
    "output": ("Output head", "Turns the last vector into a score for every token."),
    "draft": ("Draft head", "For guessing several tokens ahead; unused in ordinary replies."),
    "projector": ("Image / audio projector", "Connects an encoder to the language model."),
    "encoder": ("Image / audio encoder", "Reads pictures or sound."),
    "position": ("Position", "Tells the model where each token is."),
    "other": ("Other", "Tensors this tool has no fixed description for."),
}


def _describe(name):
    d = ic.describe_tensor(name)
    group = "norm" if d["kind"] == "norm" and d["group"] in ("attention", "mlp", "other") else d["group"]
    return {**d, "group": group}


def _layers(m):
    out = {}
    for name, t in m["tensors"].items():
        mm = ic.LAYER_RX.match(name)
        if mm and not mm.group(1):
            out.setdefault(int(mm.group(2)), []).append((mm.group(3), t))
    return out


def layer_table(m):
    meta = m["meta"]
    arch = meta["general.architecture"]
    n_layer = int(meta.get(f"{arch}.block_count") or 0)
    found = _layers(m)
    pat = meta.get(f"{arch}.attention.sliding_window_pattern")
    rows = []
    for i in sorted(found):
        items = sorted(found[i], key=lambda x: -x[1]["bytes"])
        rests = {r for r, _t in items}
        kinds = ic.layer_kinds(rests)
        if arch == "dory2" and "ssm_conv1d.weight" in rests:
            kinds = ["gated delta product"] + [k for k in kinds if k not in ("attention", "state-space")]
        notes = []
        if isinstance(pat, list) and i < len(pat) and "attention" in kinds:
            notes.append("sliding window" if pat[i] else "full window")
        kvh = meta.get(f"{arch}.attention.head_count_kv")
        if isinstance(kvh, list) and i < len(kvh) and kvh[i] and "attention" in kinds:
            notes.append(f"{kvh[i]} KV heads")
        nextn = int(meta.get(f"{arch}.nextn_predict_layers") or 0)
        if n_layer and i >= n_layer - nextn:
            notes.append("draft-token layer (unused in ordinary replies)")
        tensors = []
        for rest, t in items:
            d = _describe(t["name"])
            tensors.append({**t, "part": rest, "group": d["group"], "role": d["role"], "explain": d["explain"]})
        rows.append({"index": i, "kinds": kinds or ["other"], "notes": notes, "tensors": tensors,
                     "bytes": sum(t["bytes"] for _r, t in items), "params": sum(t["n"] for _r, t in items),
                     "types": sorted({t["type"] for _r, t in items})})
    return rows


def storage(m, rows=None):
    by_group, by_type = {}, {}
    for name, t in m["tensors"].items():
        g = _describe(name)["group"]
        a = by_group.setdefault(g, {"group": g, "bytes": 0, "params": 0, "tensors": 0})
        a["bytes"], a["params"], a["tensors"] = a["bytes"] + t["bytes"], a["params"] + t["n"], a["tensors"] + 1
        b = by_type.setdefault(t["type"], {"type": t["type"], "bytes": 0, "params": 0, "tensors": 0})
        b["bytes"], b["params"], b["tensors"] = b["bytes"] + t["bytes"], b["params"] + t["n"], b["tensors"] + 1
    for a in by_group.values():
        a["label"], a["what"] = GROUPS.get(a["group"], GROUPS["other"])
    for b in by_type.values():
        bits = bits_per_weight(b["type"])
        b["how"] = FORMATS.get(b["type"], "Unknown encoding. Byte spans can include alignment padding." if bits is None else "")
        b["bits"] = None if bits is None else round(bits, 2)
    key = lambda x: -x["bytes"]
    grouped = {t["name"] for row in (layer_table(m) if rows is None else rows) for t in row["tensors"]}
    return {"by_group": sorted(by_group.values(), key=key), "by_type": sorted(by_type.values(), key=key),
            "globals": [{**t, "role": _describe(n)["role"], "group": _describe(n)["group"], "explain": _describe(n)["explain"]}
                        for n, t in m["tensors"].items() if n not in grouped]}


def _per(v, i, default=None):
    if isinstance(v, list):
        return v[i] if i < len(v) else default
    return default if v is None else v


def dims(m):
    meta = m["meta"]
    arch = meta["general.architecture"]
    g = lambda k, d=None: meta.get(f"{arch}.{k}", d)
    D = int(g("embedding_length") or 0)
    emb = m["tensors"].get("token_embd.weight")
    V = emb["shape"][0] if emb else len(meta.get("tokenizer.ggml.tokens") or [])
    return arch, g, D, V


def running_state(m, rows):
    """What each layer has to remember while the model writes, in bytes per token (or in total)."""
    arch, g, D, _V = dims(m)
    hd = lambda i: int(g("attention.key_length") or (D // max(1, int(_per(g("attention.head_count"), i, 1) or 1))))
    out = []
    for r in rows:
        i, kinds = r["index"], r["kinds"]
        parts = []
        if "attention" in kinds:
            H = int(_per(g("attention.head_count"), i, 0) or 0)
            KV = int(_per(g("attention.head_count_kv"), i, H) or 0)
            vd = int(g("attention.value_length") or hd(i))
            parts.append({"what": "key/value cache", "per_token_bytes": 2 * KV * (hd(i) + vd), "fixed_bytes": 0,
                          "formula": f"{KV} KV heads × ({hd(i)} + {vd}) numbers × 2 bytes per token"})
        if "linear attention" in kinds:
            nk, dk = int(g("ssm.group_count") or 0), int(g("ssm.state_size") or 0)
            nv = int(g("ssm.time_step_rank") or 0)
            dv = int(g("ssm.inner_size") or 0) // max(1, nv)
            parts.append({"what": "memory matrix", "per_token_bytes": 0, "fixed_bytes": 4 * nv * dk * dv,
                          "formula": f"{nv} heads × {dk} × {dv} numbers × 4 bytes, whatever the text length"})
        if "state-space" in kinds:
            di, ds = int(g("ssm.inner_size") or 2 * D), int(g("ssm.state_size") or 16)
            parts.append({"what": "state-space memory", "per_token_bytes": 0, "fixed_bytes": 4 * di * ds,
                          "formula": f"up to {di} channels × {ds} states × 4 bytes, whatever the text length"})
        if "n-gram memory" in kinds:
            k, n = int(g("ple.conv_kernel") or 4), int(g("ple.ngram_size") or 3)
            parts.append({"what": "n-gram filter history", "per_token_bytes": 0, "fixed_bytes": 4 * (k - 1) * n * D,
                          "formula": f"({k} − 1) × {n} earlier steps of the n-gram signal"})
        out.append({"index": i, "parts": parts})
    return out


def features(m):
    arch, g, D, V = dims(m)
    names = list(m["tensors"])
    has = lambda s: any(s in n for n in names)
    out = []
    add = lambda name, what: out.append({"name": name, "what": what})
    if has("_exps."):
        add("Mixture of experts", f"A router sends each token to {_value(g('expert_used_count') or '?')} of "
                                  f"{g('expert_count') or '?'} expert MLPs.")
    if has(".attn_qkv.") and has(".ssm_out."):
        add("Hybrid with linear attention", "Most layers keep a fixed-size memory; only some look back at every token.")
    elif has(".ssm_"):
        add("Hybrid with state-space layers", "Some layers keep a fixed-size running memory instead of attention.")
    if g("attention.sliding_window"):
        add("Sliding-window attention", f"Some layers only look {g('attention.sliding_window')} tokens back.")
    if has("per_layer_token_embd"):
        t = m["tensors"].get("per_layer_token_embd.weight")
        add("N-gram table", f"The last {g('ple.ngram_size') or '?'} tokens are hashed into a table of "
                            f"{t['shape'][0]:,} rows of {t['shape'][1]} ({t['bytes'] / 1e9:.1f} GB).")
    if has(".loop_"):
        add("Looped layers", "A block of layers runs more than once on every token.")
    if has(".hc_"):
        add("Hyper-connections", "Several residual streams run side by side.")
    if has(".indexer."):
        add("Sparse attention", "An index picks which earlier tokens attention reads.")
    if "output.weight" not in m["tensors"]:
        add("Tied output", "The token embedding table is reused to score the next token.")
    if any(n.endswith(".scale") for n in names):
        add("Weight scales", "Some matrices are stored with a separate multiplier.")
    return out


def engine_support(m):
    meta = m["meta"]
    arch = meta.get("general.architecture")
    opaque = sorted({t["type"] for t in m["tensors"].values() if t["type"].startswith("GGML_TYPE_")})
    if opaque:
        return {"supported": False, "reason": f"Local Python has no weight decoder for {', '.join(opaque)}."}
    if arch not in tc.ARCHS:
        return {"supported": False, "reason": f"The tracer can't run the '{arch}' architecture yet."}
    model = meta.get("tokenizer.ggml.model")
    if model not in tc.TOKENIZERS:
        return {"supported": False, "reason": f"The tracer can't tokenize '{model}' models yet."}
    if model == "gpt2" and meta.get("tokenizer.ggml.pre") not in tc.PRE_VERIFIED:
        return {"supported": False, "reason": f"Splitting rule '{meta.get('tokenizer.ggml.pre')}' isn't implemented."}
    if not meta.get("tokenizer.ggml.tokens") or "token_embd.weight" not in m["tensors"]:
        return {"supported": False, "reason": "This file needs both the vocabulary and embedding weights to run."}
    names = list(m["tensors"])
    weights = tc.LazyWeights({}, names, {n: tc._unpadded(m["tensors"][n]["shape"]) for n in names}, budget=0)
    try:
        tc._check_weight_scales(weights)
    except ValueError as e:
        return {"supported": False, "reason": str(e)}
    return {"supported": True, "reason": None}


def tokenizer_checked(meta):
    """Whether this app's tokenizer for the file is one that was compared with llama.cpp."""
    model = meta.get("tokenizer.ggml.model")
    return model in tc.TOKENIZERS and (model != "gpt2" or meta.get("tokenizer.ggml.pre") in tc.PRE_VERIFIED)


def overview(path):
    m = open_model(path)
    meta = m["meta"]
    arch, g, D, V = dims(m)
    rows = layer_table(m)
    total = sum(t["n"] for t in m["tensors"].values())
    size = sum(s for _p, _t, s in m["stamp"])
    state = running_state(m, rows)
    per_token = sum(p["per_token_bytes"] for r in state for p in r["parts"])
    fixed = sum(p["fixed_bytes"] for r in state for p in r["parts"])
    ram = core.total_ram()
    return {"path": m["path"], "parts": [Path(x).name for x in m["parts"]], "name": meta.get("general.name") or Path(m["path"]).stem,
            "architecture": arch, "file_bytes": size, "params": total, "n_tensors": len(m["tensors"]),
            "n_layers": int(g("block_count") or len(rows)), "hidden": D, "vocab": V,
            "context": g("context_length"), "settings": settings(meta), "features": features(m),
            "engine": engine_support(m), "storage": storage(m, rows),
            "layers": [{**r, "state": s["parts"]} for r, s in zip(rows, state)],
            "memory": {"ram_bytes": ram, "file_bytes": size, "kv_per_token": per_token, "fixed_state": fixed,
                       "kv_at_4096": per_token * 4096 + fixed, "full_precision": total * 4,
                       "fits": bool(ram and size < 0.75 * ram)},
            "tokenizer": tokenizer_info(m), "has_ngram": "per_layer_token_embd.weight" in m["tensors"]}


# ---------------------------------------------------------------- tokenizer

def tokenizer_info(m):
    meta = m["meta"]
    types = meta.get("tokenizer.ggml.token_type") or []
    toks = meta.get("tokenizer.ggml.tokens") or []
    special = [{"id": i, "text": toks[i]} for i, t in enumerate(types) if t == 3 and i < len(toks)]
    kind = meta.get("tokenizer.ggml.model")
    how = {"gpt2": "Byte-level BPE: the text is cut by a pattern, each piece is turned into bytes, and the most "
                   "frequent pairs are merged in a fixed order.",
           "llama": "SentencePiece: the text is matched against scored pieces.",
           "gemma4": "BPE on characters, with spaces written as ▁.",
           "rwkv": "Longest-match lookup, one token at a time."}.get(kind, "")
    return {"model": kind, "pre": meta.get("tokenizer.ggml.pre"), "vocab": len(toks),
            "merges": len(meta.get("tokenizer.ggml.merges") or []), "special": special[:24], "n_special": len(special),
            "how": how, "bos": meta.get("tokenizer.ggml.bos_token_id"), "eos": meta.get("tokenizer.ggml.eos_token_id"),
            "adds_bos": bool(meta.get("tokenizer.ggml.add_bos_token")), "has_chat_template": bool(meta.get("tokenizer.chat_template")),
            "pattern": tc.PRE_RULES.get(meta.get("tokenizer.ggml.pre")) if kind == "gpt2" else None}


def get_tokenizer(m):
    if m["tok"] is None:
        m["tok"] = tc.make_tokenizer(m["meta"])
    return m["tok"]


def _merge_steps(tok, word, limit=60):
    """The byte-BPE merges of one piece, in the order llama.cpp applies them."""
    parts = list(word)
    steps = []
    while len(parts) > 1:
        best, at = None, -1
        for i in range(len(parts) - 1):
            r = tok.ranks.get((parts[i], parts[i + 1]))
            if r is not None and (best is None or r < best):
                best, at = r, i
        if best is None:
            break
        a, b = parts[at], parts[at + 1]
        parts[at:at + 2] = [a + b]
        if len(steps) < limit:
            steps.append({"left": a, "right": b, "rank": int(best), "after": list(parts)})
    return steps, parts


def tokenize(path, text):
    """Token ids of a text and, for byte-level BPE, how each piece was built."""
    m = open_model(path)
    text = str(text)[:2000]
    tok = get_tokenizer(m)
    ids = tok.encode(text)
    shown = [{"id": int(i), "text": tok.piece(i), "special": bool((tok.types[i] if i < len(tok.types) else 1) == 3)}
             for i in ids]
    pieces = []
    if m["meta"].get("tokenizer.ggml.model") == "gpt2":
        chunks = tok.special_rx.split(text) if tok.special_rx else [text]
        for n, chunk in enumerate(chunks):
            if n % 2:
                pieces.append({"text": chunk, "special": True, "ids": [tok.ids[chunk]], "steps": [], "symbols": [chunk]})
                continue
            for word in tc._split(chunk, tok.pre) if chunk else []:
                symbols = "".join(tok.byte_enc[b] for b in word.encode("utf-8"))
                whole = tok.direct_pieces and symbols in tok.ids
                steps, parts = ([], [symbols]) if whole else _merge_steps(tok, symbols)
                pieces.append({"text": word, "special": False, "symbols": list(symbols), "whole": bool(whole),
                               "steps": steps, "ids": [tok.ids.get(p, -1) for p in parts], "tokens": parts})
                if len(pieces) >= 200:
                    break
    return {"ids": [int(i) for i in ids], "tokens": shown, "pieces": pieces}


# ---------------------------------------------------------------- the n-gram table (Qwen 3.8 / Qwen 4)

ngram_settings, ple_rows = tc.ngram_settings, tc.ple_rows      # the engine's own code


def ngram(path, text):
    """For each token of a text: the hash of its last words, the rows it reads and what is stored in them."""
    m = open_model(path)
    h = ngram_settings(m["meta"])
    name = "per_layer_token_embd.weight"
    info = m["tensors"].get(name)
    if info is None:
        raise ValueError(f"This file has no {name} tensor")
    t = tensor(m, name)
    total, width = info["shape"]
    dim = int(m["meta"].get(f"{m['meta']['general.architecture']}.embedding_length_per_layer_input") or width)
    paired = width == 2 * dim                       # some formats store two table rows in one stored row
    scale = m["tensors"].get("per_layer_token_embd.scale")
    scale = float(core.full_tensor(tensor(m, scale["name"])).reshape(-1)[0]) if scale else 1.0
    layer = h["layers"][0] if h["layers"] else 1
    weight = lambda k: (core.full_tensor(tensor(m, f"blk.{layer}.{k}.weight")) if f"blk.{layer}.{k}.weight" in m["tensors"] else None)
    Wk, Wv = weight("ple_key"), weight("ple_value")
    tok = get_tokenizer(m)
    ids = [int(i) for i in tok.encode(str(text)[:500])][:64]
    out = []
    for i, token in enumerate(ids):
        prev = [ids[j] if j >= 0 else None for j in range(i - h["n"] + 1, i)]
        rows, groups = ple_rows(h, token, prev)
        vectors = []
        for r in rows:
            stored = r >> 1 if paired else r
            if stored >= total:
                raise ValueError(f"Row {r} is outside the table ({total} stored rows)")
            v = core._decode(np.ascontiguousarray(t.data[stored:stored + 1]), t.tensor_type).reshape(width)
            vectors.append((v[dim * (r & 1):dim * (r & 1) + dim] if paired else v) * scale)
        e = np.concatenate(vectors).astype(np.float32)
        item = {"id": token, "text": tok.piece(token), "rows": rows, "groups": groups,
                "values": [[float(f"{x:.4g}") for x in v[:16]] for v in vectors],
                "norms": [float(f"{np.linalg.norm(v):.4g}") for v in vectors]}
        for key, W in (("key", Wk), ("value", Wv)):
            if W is not None and W.shape[1] == e.size:
                y = W @ e
                item[key] = {"size": int(y.size), "norm": float(f"{np.linalg.norm(y):.4g}"),
                             "first": [float(f"{x:.4g}") for x in y[:8]]}
        out.append(item)
    for item in out:
        for g in item["groups"]:
            g["words"] = [tok.piece(x) for x in g["tokens"]]
    return {"settings": h, "tokens": out, "table": {"rows": total * (2 if paired else 1), "dim": dim, "stored_rows": total,
            "bytes": info["bytes"], "type": info["type"], "paired": paired}, "layer": layer,
            "rows_per_token": (h["n"] - 1) * h["per_gram"]}


# ---------------------------------------------------------------- real numbers for the film

def _path_tokens(m, tok, ids):
    tokens = [{"id": i, "text": tok.piece(i), "control": tok.types[i] == 3} for i in ids]
    gram = None
    if m["meta"].get("general.architecture") == "qwen4exp" and m["meta"].get("qwen4exp.ple.layer_multipliers"):
        h = ngram_settings(m["meta"])
        gram = []
        for pos, i in enumerate(ids):
            prev = [ids[j] if j >= 0 else None for j in range(pos - h["n"] + 1, pos)]
            rows, groups = ple_rows(h, i, prev)
            gram.append({"rows": rows, "words": [tok.piece(t) for t in groups[-1]["tokens"]]})
    return tokens, gram


def _film_input(m, text, tok=None):
    tok = tok if tok is not None else get_tokenizer(m)
    ids = [int(i) for i in tc.prompt_ids(tok, str(text)[:300])[:24]]
    tokens, gram = _path_tokens(m, tok, ids)
    return ids, tokens, gram


def film_input(path, text):
    _, tokens, gram = _film_input(open_model(path), text)
    return {"tokens": tokens, "ngram": gram}


def export_original(path, include_projectors=True, log=print, cancel=None):
    """Copy the original GGUF set without converting formats or running the model."""
    first = resolve(path)
    sources = list(core.split_parts(first))
    if include_projectors:
        sources += [Path(p) for p in core.find_companions(first)]
    for p in sources:
        with p.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{p.name} is missing the GGUF signature.")
    stamp = core._parts_stamp(sources)
    size = sum(s[1] for s in stamp)
    root = core.WORKSPACES.parent / "exports"
    core.check_disk_space(root, size, "the original GGUF export")
    tc.check_stop()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / (core.workspace_name_for(first) + "-" + uuid.uuid4().hex[:10])
    with tempfile.TemporaryDirectory(prefix=".copy-", dir=root) as folder:
        staging = Path(folder) / "bundle"
        staging.mkdir()
        for src in sources:
            log(f"Copying {src.name}")
            target = staging / src.name
            with src.open("rb") as read, target.open("wb") as write:
                for chunk in iter(lambda: read.read(8 * 1024 ** 2), b""):
                    if cancel is not None and cancel.is_set():
                        raise tc.Stopped("Stopped")
                    write.write(chunk)
            if target.stat().st_size != src.stat().st_size:
                raise RuntimeError(f"Copy verification failed for {src.name}.")
            shutil.copystat(src, target)
        tc.check_stop()
        if core._parts_stamp(sources) != stamp:
            raise RuntimeError("A source file changed during the copy.")
        staging.rename(dest)
    return {"path": str(dest), "files": [p.name for p in sources], "size": size}


def film_values(path, text, log=lambda m: None, cancel=None):
    """Measure every input position in one causal pass, with a bounded payload."""
    import time
    m = open_model(path)
    support = engine_support(m)
    if not support["supported"]:
        raise ValueError(support["reason"])
    started = time.time()
    tc.unload()
    log("Opening the model (weights are read as each layer needs them)…")
    model, tok, _meta = tc.load_file(m["path"], lowmem_budget=min(2 * 1024 ** 3, max(128 * 1024 ** 2, int(0.20 * core.effective_ram_budget_bytes()))))
    ids, tokens, gram = _film_input(m, text, tok)
    if not ids:
        raise ValueError("Type some text first")
    st, rec = tc.State(model.n_layer), tc.Recorder()
    log(f"Running {len(ids)} tokens through {model.n_layer} layers…")
    xf = model.forward(ids, st, rec)
    logits = np.asarray(model.logits(xf), np.float64)
    if np.isnan(logits).any() or np.isposinf(logits).any() or not np.isfinite(logits).any(axis=-1).all():
        raise ValueError("This pass produced invalid logits")
    prob = np.exp(logits - logits.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    top_ids = np.argsort(-prob, axis=-1, kind="stable")[:, :5]
    cols = {k: np.concatenate(v) for k, v in rec.cols.items()}
    act = cols.get("act")
    physical = getattr(model, "phys", list(range(model.n_layer)))
    positions = [{"layers": {}, "top": [[tok.piece(int(i)) if i < len(tok.tokens) else f"#{i}",
                                         float(prob[j, i]), int(i)] for i in top_ids[j]]} for j in range(len(ids))]
    seen = {}
    for L in range(model.n_layer):
        tc.check_stop()
        layer = physical[L]
        visit = seen[layer] = seen.get(layer, 0) + 1
        for pos, data in enumerate(positions):
            item = {}
            if f"attn{L}_i" in cols:
                where = cols[f"attn{L}_i"][pos]
                weights = cols[f"attn{L}_w"][pos].astype(np.float64)
                mean = np.zeros(pos + 1)
                for h in range(len(where)):
                    keep = (where[h] >= 0) & (where[h] <= pos)
                    np.add.at(mean, where[h][keep], weights[h][keep])
                item["attention"] = [[i, round(float(v / len(where)), 5)] for i, v in enumerate(mean)]
            if f"moe{L}_ids" in cols:
                item["experts"] = {"ids": cols[f"moe{L}_ids"][pos].tolist(),
                                   "weights": cols[f"moe{L}_w"][pos].astype(float).round(5).tolist()}
            elif act is not None and act.shape[2] > 1:
                a = act[pos, L].astype(np.float64)
                neurons = np.flatnonzero(np.isfinite(a) & (a != 0))
                best = neurons[np.argsort(-np.abs(a[neurons]), kind="stable")[:14]]
                if len(best):
                    item["neurons"] = [[int(i), round(float(a[i]), 4)] for i in best]
            item["norms"] = {label: round(float(cols[key][pos, L]), 5)
                             for label, key in (("Mixer output L2", "attn_norm"), ("MLP output L2", "mlp_norm"))
                             if key in cols and np.isfinite(cols[key][pos, L])}
            data["layers"][f"{layer}:{visit}"] = item
    last = positions[-1]
    return {"text": str(text)[:300], "tokens": tokens, "ngram": gram,
            "embedding": [[round(float(x), 4) for x in row] for row in model.embed(ids)[:, :24]],
            "positions": positions, "layers": {int(k.split(":")[0]): v for k, v in last["layers"].items()},
            "top": [pair[:2] for pair in last["top"]], "seconds": round(time.time() - started, 1)}


class _LiveRecorder(tc.Recorder):
    """Publish layer starts and measured results from the real forward pass."""
    def __init__(self, physical, position, count, emit, cancel):
        super().__init__()
        self.physical, self.visit_count = physical, {}
        self.position, self.count, self.emit, self.cancel = position, count, emit, cancel
        self.resid = None

    def add(self, key, arr):
        if key.endswith(("_i", "_w", "_ids")) and key.startswith(("attn", "moe")):
            super().add(key, arr)
        elif key == "resid":
            self.resid = arr

    def layer_start(self, L):
        if self.cancel is not None and self.cancel.is_set():
            raise tc.Stopped("Stopped")
        self.emit({"event": "layer_start", "layer": self.physical[L], "index": L,
                   "pass": self.visit_count.get(self.physical[L], 0) + 1})

    def layer_done(self, L):
        layer = self.physical[L]
        visit = self.visit_count[layer] = self.visit_count.get(layer, 0) + 1
        points = []
        experts = self.cols.get(f"moe{L}_ids")
        mix = self.cols.get(f"moe{L}_w")
        keys, weights = self.cols.get(f"attn{L}_i"), self.cols.get(f"attn{L}_w")
        if experts is None and keys is None:
            self.emit({"event": "layer", "layer": layer, "pass": visit, "index": L, "points": []})
            return
        for i in range(self.count):
            item = {"position": self.position + i}
            if experts and mix:
                item["experts"] = [[int(e), float(w)] for e, w in zip(experts[-1][i], mix[-1][i])]
            if keys and weights:
                src, w = keys[-1][i].ravel(), weights[-1][i].ravel()
                valid = src >= 0
                mean = np.bincount(src[valid], weights=w[valid], minlength=self.position + i + 1) / keys[-1].shape[1]
                item["attention"] = [[int(j), float(mean[j])] for j in np.argsort(-mean)[:5] if mean[j] > 0]
            points.append(item)
        self.emit({"event": "layer", "layer": layer, "pass": visit, "index": L, "points": points})
        self.cols.clear()


_LIVE_PROBES = {}


def _predictions(probabilities, tok):
    best = np.argsort(-probabilities, kind="stable")[:5]
    return [{"id": int(i), "text": tok.piece(int(i)), "p": float(probabilities[i]),
             "kind": tc.token_kind(tok.piece(int(i)), tok.types[i])} for i in best]


def _live_cache_budget():
    """Budget unpacked weights from current memory, with room for transient arrays."""
    gib = 1024 ** 3
    ram = core.total_ram() or 8 * gib
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                return min(int(ram * 0.60), max(0, available - 3 * gib))
    except (OSError, ValueError):
        pass
    return int(ram * 0.45)


def live_path(path, text, max_new=64, log=print, emit=None, cancel=None, *, mode="chat"):
    """A local chat or continuation, with layer visits streamed from the forward pass."""
    emit = emit or (lambda _event: None)
    started = time.monotonic()
    m = open_model(path)
    support = engine_support(m)
    if not support["supported"]:
        raise ValueError(support["reason"])
    if mode not in ("chat", "completion"):
        raise ValueError("Choose Chat or Continue text.")
    text = str(text)
    if not text.strip():
        raise ValueError("Enter a prompt with at least one token.")
    max_new = max(1, min(256, int(max_new)))
    tok = get_tokenizer(m)
    chat = mode == "chat" and bool(m["meta"].get("tokenizer.chat_template"))
    prompt = tc.render_chat(m["meta"], [{"role": "user", "content": text}], thinking=False) if chat else text
    ids = [int(i) for i in tc.prompt_ids(tok, prompt)]
    if not ids:
        raise ValueError("Enter a prompt with at least one token.")
    if len(ids) > 512:
        raise ValueError(f"The formatted prompt has {len(ids)} tokens. Shorten it to at most 512 tokens.")
    tokens, gram = _path_tokens(m, tok, ids)
    emit({"event": "prompt", "tokens": tokens, "ngram": gram, "mode": "chat" if chat else "completion",
          "rendered_prompt": prompt})
    tc.unload()
    budget = _live_cache_budget()
    dense = not any("_exps." in name for name in m["tensors"])
    emit({"event": "loading"})
    log(f"Opening the original GGUF with up to {budget / 1024 ** 3:.1f} GiB for unpacked weights…")
    model = tc.build_file_model(m["reader"], m["meta"], budget, retain_cache=dense)
    physical = getattr(model, "phys", list(range(model.n_layer)))
    st = tc.State(model.n_layer)
    generated, residuals = [], []
    processed_positions = 0
    stop_reason = "limit"
    stop_token = None
    for step in range(max_new):
        if cancel is not None and cancel.is_set():
            stop_reason = "cancelled"
            break
        emit({"event": "forward", "start": st.pos, "count": len(ids), "step": step,
              "visits": model.n_layer, "limit": max_new})
        rec = _LiveRecorder(physical, st.pos, len(ids), emit, cancel)
        try:
            hidden = model.forward(ids, st, rec)
            tc.check_stop()
        except tc.Stopped:
            stop_reason = "cancelled"
            break
        emit({"event": "output"})
        logits = model.logits(hidden[-1:])[0].astype(np.float64)
        if np.isnan(logits).any() or np.isposinf(logits).any() or not np.isfinite(logits).any():
            raise ValueError("The model produced invalid logits.")
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        if rec.resid is not None:
            residuals.append(rec.resid)
            processed_positions += int(rec.resid.shape[0])
        candidates = _predictions(prob, tok)
        token = candidates[0]["id"]
        stop = bool(tok.is_stop(token))
        if stop:
            stop_token = {"id": token, "text": tok.piece(token), "control": True, "eos": True}
        else:
            generated.append(token)
        is_last = stop or (step == max_new - 1)
        emit({"event": "prediction", "position": st.pos - 1, "stop": stop, "final": is_last,
              "token_id": token, "token_text": tok.piece(token),
              "candidates": candidates, "next_position": st.pos,
              "generated_count": len(generated), "processed_positions": processed_positions,
              "reply": tok.decode(generated, final=is_last)})
        if stop:
            stop_reason = "eos"
            break
        ids = [token]
    key = uuid.uuid4().hex
    _LIVE_PROBES.clear()
    if residuals:
        _LIVE_PROBES[key] = (m["stamp"], physical, np.concatenate(residuals, axis=0))
    return {"reply": tok.decode(generated, final=True), "generated_ids": generated,
            "prompt_tokens": len(tokens), "generated_tokens": len(generated),
            "processed_positions": processed_positions, "stop_token": stop_token,
            "rendered_prompt": prompt, "mode": "chat" if chat else "completion",
            "probe": key if residuals else None, "stop_reason": stop_reason,
            "seconds": round(time.monotonic() - started, 2)}


def live_probe(path, key, token_pos, layer, visit, log=print, cancel=None):
    """Read one saved intermediate state through the model's actual output head."""
    data = _LIVE_PROBES.get(key)
    m = open_model(path)
    if data is None or data[0] != m["stamp"]:
        raise ValueError("Run the model again to refresh the intermediate states.")
    _, physical, residuals = data
    matches = [i for i, l in enumerate(physical, 1) if l == layer]
    if not 0 <= token_pos < len(residuals) or not 1 <= visit <= len(matches):
        raise ValueError("This token or layer visit was not recorded.")
    tc.check_stop()
    log("Applying the final norm and output head to the saved layer state…")
    model, tok, _ = tc.load_file(m["path"], lowmem_budget=int(0.4 * (core.total_ram() or 8e9)))
    x = residuals[token_pos, matches[visit - 1]][None].astype(np.float32)
    scores = model.logits(model.final(x))[0].astype(np.float64)
    if np.isnan(scores).any() or np.isposinf(scores).any() or not np.isfinite(scores).any():
        raise ValueError("The intermediate state has no valid output scores.")
    prob = np.exp(scores - scores.max())
    prob /= prob.sum()
    return {"position": token_pos, "layer": layer, "visit": visit, "candidates": _predictions(prob, tok)}


# ---------------------------------------------------------------- the maths, step by step

ACT_TEXT = {"silu": "silu(x) = x / (1 + e^(−x))", "gelu": "gelu(x) = ½·x·(1 + tanh(0.798·(x + 0.0447·x³)))",
            "relu2": "relu²(x) = max(x, 0)²", "relu": "relu(x) = max(x, 0)",
            "relu2_16": "relu²(x) = max(16·tanh(x/16), 0)²", "situ": "SiTU(g, u) = β·tanh(g/β)·sigmoid(g) · β'·tanh(u/β')"}


# llama.cpp applies no rotary position embedding to these (llama-model.cpp, llama_model_rope_type)
NO_ROPE = {"gpt2", "gptj", "mpt", "refact", "bloom", "starcoder", "mamba", "mamba2", "jamba", "rwkv6", "rwkv7",
           "nemochonk", "nemotron_h", "nemotron_h_moe", "kimi-linear", "inkling2", "inkling2_loop"}


def _family(m):
    """Facts about the arithmetic of an architecture, read from the engine class when it has one."""
    arch = m["meta"]["general.architecture"]
    cls = tc.ARCHS.get(arch)
    get = lambda k, d: getattr(cls, k, d) if cls else d
    act = get("act", None) or ("gelu" if arch.startswith("gemma") else "relu2" if arch.startswith("nemotron") else "silu")
    if arch.startswith("inkling2"):
        act = "situ"                                                   # the experts' own gated activation
    return {"cls": cls, "act": act, "norm": get("norm_kind", "rms"), "parallel": get("parallel", False),
            "rope_style": get("rope_style", "norm"), "attn_rope": get("attn_rope", True) and arch not in NO_ROPE,
            "moe_gating": get("moe_gating", "softmax"), "moe_norm": get("moe_norm", False),
            "emb_sqrt": get("emb_scale_sqrt", False)}


def _with_streams(ops, count, ref, op):
    """Qwen 3.8 / Qwen 4 keep several residual streams: each half of a layer reads a gated mix of them and writes
    its result back into all of them (llama.cpp's build_hc_mix / build_hc_combine)."""
    def mix(half, what):
        return op("hc", f"Mix the {count or 'parallel'} streams for {what}",
                  "The running result is kept as several parallel copies; a small gate decides what to take from each.",
                  ["nᶜ = RMSNorm(streamᶜ) ⊙ w                 one per stream c",
                   "g = W_up · silu(W_down · [n¹ … nᴷ] / K)", "h = mean over c of ( nᶜ ⊙ sigmoid(gᶜ) )"],
                  [ref("w", f"hc_{half}_norm.weight"), ref("W_down", f"hc_{half}_down.weight"),
                   ref("W_down+in", f"hc_{half}_down_inject.weight"), ref("W_up", f"hc_{half}_up.weight")])

    def back(half):
        return op("hcback", "Write the result back into every stream",
                  "Each stream takes the same result, scaled by its own weight between 0 and 2.",
                  ["streamᶜ ← streamᶜ + 2·sigmoid(injectᶜ) · y"],
                  [ref("inject", f"hc_{half}_inject.weight"), ref("W_down+in", f"hc_{half}_down_inject.weight")])

    split = next((i for i, o in enumerate(ops) if o["kind"] == "router" or o["kind"] == "mlp"), len(ops))
    first = [o for o in ops[:split] if o["kind"] not in ("add", "norm")]
    second = [o for o in ops[split:] if o["kind"] not in ("add", "norm")]
    out = [mix("attn", "the mixer"), *first, back("attn")]
    if second:
        out += [mix("ffn", "the MLP"), *second, back("ffn")]
    return out


def _experts_of(ops):
    """The generic router / experts / MLP steps: these read the same in every family."""
    return [o for o in ops if o["kind"] in ("router", "experts", "mlp")]


def _nemochonk_ops(m, r, ops, op, ref):
    arch, g, D, _V = dims(m)
    i, parts = r["index"], {x["part"] for x in r["tensors"]}
    recurrent = not int(_per(g("attention.head_count_kv"), i, 0) or 0)
    H = int(_per(g("attention.head_count"), i, 0) or 0)
    hd, dk, top = int(g("attention.key_length") or 0), int(g("ssm.state_size") or 0), g("attention.indexer.top_k")

    def read(what, tensors):
        return op("hc", f"Read a blend of the 3 streams for {what}",
                  "The running result is kept as three streams; a learned weighted sum of them is normed.",
                  ["h = RMSNorm(r₁·stream₁ + r₂·stream₂ + r₃·stream₃)"], tensors)

    def write(half):
        return op("hcback", "Mix the streams, then add the result to each",
                  "The streams are blended with each other by a 3×3 matrix and each takes the result with its own weight.",
                  ["streams ← A · streams", "streamᶜ ← streamᶜ + wᶜ · y"],
                  [ref("A", f"hc_{half}_mix.weight"), ref("w", f"hc_{half}_write.weight")])

    out = [read("the mixer", [ref("r", "hc_attn_read.weight"), ref("w", "attn_norm.weight")])]
    if recurrent:
        out += [
            op("linear", "Project and filter", "Each token makes one query and three key / value pairs.",
               ["[q, k₁ k₂ k₃, v₁ v₂ v₃] = silu(conv([h·W_q, h·W_k, h·W_v]))", "q = q/‖q‖ / √d      kᵢ = kᵢ/‖kᵢ‖"],
               [ref("W_q", "attn_q.weight"), ref("W_k", "attn_k.weight"), ref("W_v", "attn_v.weight"),
                ref("conv", "ssm_conv1d.weight")]),
            op("delta", "Update the memory three times", f"{H or g('ssm.group_count')} heads keep a small matrix of "
               f"{dk} keys; each token writes three pairs into it, then reads it once.",
               ["β = sigmoid(h · W_β)      g = exp(softplus(h · W_α + dt) · a)", "M ← g·M",
                "for i = 1, 2, 3:  M ← M + kᵢ ⊗ βᵢ·(vᵢ − kᵢᵀM)", "o = qᵀM"],
               [ref("W_β", "ssm_beta.weight"), ref("W_α", "ssm_alpha.weight"), ref("dt", "ssm_dt.bias"),
                ref("a", "ssm_a.weight")]),
            op("attnout", "Gate, norm per head and project", "A gate from the input decides what of the read-out passes.",
               ["o = o ⊙ silu(h · W_gate)", "o = o / √(mean(o²) + ε) ⊙ w      per head", "a = o · W_o"],
               [ref("W_gate", "attn_gate.weight"), ref("w", "ssm_norm.weight"), ref("W_o", "attn_output.weight")])]
    else:
        out += [
            op("qkv", "Make queries and one shared key and value",
               f"{H} query heads read one key/value head; there are no positions.",
               ["q = h · W_q      k = h · W_k      v = h · W_v", f"q: {H} × {hd}      k, v: 1 × {hd}"],
               [ref("W_q", "attn_q.weight"), ref("W_k", "attn_k.weight"), ref("W_v", "attn_v.weight")]),
            op("attend", "The indexer picks which tokens to read",
               f"A small second attention scores every earlier token; past {top} tokens only the best {top} stay.",
               ["score_j = Σ_h max(q'_h · k'_j, 0) · w_h", f"keep the {top} highest"],
               [ref("W_q'", "indexer.attn_q_b.weight"), ref("W_k'", "indexer.attn_k.weight"),
                ref("W_w", "indexer.proj.weight")]),
            op("attend", "Look back at the picked tokens", "Ordinary attention over the tokens that are left.",
               [f"s = q · kᵀ × {1 / math.sqrt(hd or 1):.4g}", "s = −∞ for later and unpicked tokens",
                "α = softmax(s)      o = α · v"]),
            op("attnout", "Put the heads back together", "The heads' results are joined and mixed.",
               [f"a = concat(o₁ … o_{H}) · W_o"], [ref("W_o", "attn_output.weight")])]
    out.append(write("attn"))
    if "ffn_norm.weight" in parts:
        moe = "ffn_gate_inp.weight" in parts
        out.append(read("the MLP", [ref("r", "hc_ffn_read.weight"), ref("w", "ffn_norm.weight")]))
        if moe:
            out.append(op("norm", "The experts read an older blend",
                          "Router and experts work on a second read of the streams, taken before this layer changed them.",
                          ["e = RMSNorm(Σ r'ᶜ·streamᶜ as they entered the layer)", "the shared expert reads h"],
                          [ref("r'", "hc_moe_read.weight"), ref("w", "ffn_pre_exp_norm.weight")]))
        out += _experts_of(ops) + [write("ffn")]
    return out


def _inkling_ops(m, r, ops, op, ref):
    arch, g, D, _V = dims(m)
    i, parts = r["index"], {x["part"] for x in r["tensors"]}
    wide = "attn_q_inp_norm.weight" in parts                      # a layer that sees every earlier token
    H, KV = int(_per(g("attention.head_count"), i, 0) or 0), int(_per(g("attention.head_count_kv"), i, 0) or 0)
    hd, size = int(g("attention.key_length") or 0), int(g("attn_res.block_size") or 1)
    looped = arch == "inkling2_loop" and (g("loop.start") or 0) <= i < (g("loop.end") or 0)
    out = []
    if "attn_res_query.weight" in parts:
        out.append(op("hc", "Mix the outputs of earlier blocks",
                      "Instead of one running sum, the input is a weighted mix of earlier blocks and the current vector."
                      + (" Query, key and value each get their own mix." if wide else ""),
                      ["states = RMSNorm(each earlier block's start, and x)",
                       "weights = softmax(states · query / √D)", "input = Σ weightᵇ · stateᵇ"],
                      [ref("query", "attn_res_query.weight")]))
    if looped:
        out.append(op("loop", f"Passes 2–{g('loop.count')}: take in the previous pass",
                      "A message is mixed from the previous pass's outputs, and small gates add it into each input.",
                      ["msg = mix(previous pass, its query)", "c = W_down · [norm(x) ; norm(msg)]",
                       "x = x − tanh(W_forget·c) ⊙ x + tanh(W_gain·c) ⊙ msg"],
                      [ref("query", "loop_msg_query.weight"), ref("W_down", "loop_q_ctrl_down.weight"),
                       ref("W_gain", "loop_q_ctrl_gain.weight"), ref("W_forget", "loop_q_ctrl_forget.weight")]))
    clip = float(g("attention.qk_clip") or 0)
    out += [
        op("qkv", "Make a query, key and value",
           f"{H} query heads and {KV} key/value heads, {hd} numbers each. Keys and values also look at the last few "
           f"tokens" + (", with taps that depend on the token." if wide else "."),
           ["q = clip_length(h·W_q ⊙ c, " + f"{clip:.4g})", "k = clip_length(conv(h·W_k), " + f"{clip:.4g})",
            "v = RMSNorm(conv(h·W_v))",
            f"q ← q × (1 + {float(g('attention.log_scale_alpha') or 0):g}·ln(max((pos+1)/{g('attention.log_scale_floor')}, 1)))"
            if wide else None],
           [ref("W_q", "attn_q.weight"), ref("W_k", "attn_k.weight"), ref("W_v", "attn_v.weight"),
            ref("c", "attn_q_clip.weight"), ref("conv k", "attn_k_conv.weight"), ref("conv v", "attn_v_conv.weight")]),
        op("attend", "Look back, with a bias for distance",
           "No rotary positions: each head adds a learned bias for how far back a token is, and may look at "
           "nothing (the sink)." + ("" if wide else f" Only the last {g('attention.sliding_window')} tokens are visible."),
           ["r = clip_length(h·W_rel ⊙ c, " + f"{float(g('attention.relative_clip') or 0):g})",
            f"s = q · kᵀ × {1 / math.sqrt(hd or 1):.4g} + Σ_r r · B[distance]", "s = −∞ for later tokens",
            "α = softmax([s, sink])      o = α · v"],
           [ref("W_rel", "attn_rel.weight"), ref("B", "attn_rel_bias.weight"), ref("sink", "attn_sink_proj.weight")]),
        op("attnout", "Gate, project and filter", "The heads are gated, joined, mixed and passed through a short filter.",
           ["o = o ⊙ sigmoid(h · W_gate)", "a = conv(concat(o) · W_o)"],
           [ref("W_gate", "attn_gate.weight"), ref("W_o", "attn_output.weight"), ref("conv", "attn_post_conv.weight")]),
        op("add", "Add, or start a new block",
           f"Every {size} layers the running sum restarts; the vector it replaces is kept for later mixes.",
           ["x = a                 (first layer of a block; old x is kept)" if i % size == 0 else "x = x + a"]),
        op("hc", "Mix the blocks again for the MLP", "The MLP's input is another weighted mix, with its own query.",
           ["h = RMSNorm(mix(blocks, x, query)) ⊙ w"],
           [ref("query", "ffn_res_query.weight"), ref("w", "ffn_norm.weight")])]
    for o in _experts_of(ops):
        if o["kind"] == "experts":
            o["math"] = [x for x in o["math"] if "shared" not in x]
        out.append(o)
    out.append(op("add", "Filter the experts' output and add it", "A short filter over the last few tokens, then added.",
                  ["x = x + conv(m)"], [ref("conv", "ffn_post_conv.weight")]))
    return out


def _glm_ops(m, r, ops, op, ref):
    arch, g, _D, _V = dims(m)
    i, parts = r["index"], {x["part"] for x in r["tensors"]}
    top, looped = g("attention.indexer.top_k"), arch == "glm-loop" and g("loop.start") <= i < g("loop.end")
    pick = (op("attend", "The indexer picks which tokens to read",
               f"A small second attention scores the earlier tokens; past {top} of them only the best {top} are read.",
               ["score_j = Σ_h max(q'_h · k'_j, 0) · w_h", f"keep the {top} highest"],
               [ref("W_q'", "indexer.attn_q_b.weight"), ref("W_k'", "indexer.attn_k.weight"),
                ref("W_w", "indexer.proj.weight")]) if "indexer.proj.weight" in parts else
            op("attend", "Read the tokens the layer before picked", "This layer has no indexer of its own.",
               ["same picks as the previous indexer layer"]))
    out = []
    for o in ops:
        if o["kind"] == "attention":
            out.append(pick)
        out.append(o)
    if looped:
        out.append(op("loop", "These layers run twice",
                      "The second time, a layer reads the keys it made the first time (same picks) and its new ones "
                      f"within the last {g('attention.sliding_window')} tokens. After each cycle a gate scales what "
                      "the cycle changed.",
                      ["s = [q·k_first ; q·k_second(window)] × scale      α = softmax(s)",
                       "after each cycle:  x = x_in + β · (x − x_in)", "β = sigmoid(w · RMSNorm(x_in) + b)"],
                      [ref("W_o", "attn_output.weight")]))
    return out


def _qwen4_ops(m, r, ops, op, ref):
    """What Qwen 3.8 / Qwen 4 change in Qwen 3.5's two mixers."""
    arch, g, _D, _V = dims(m)
    parts, top = {x["part"] for x in r["tensors"]}, g("attention.indexer.top_k")
    out = []
    for o in ops:
        o["math"] = [x.replace("⊙ silu(z)", "⊙ sigmoid(z)") for x in o["math"]]
        if o["kind"] == "attend" and "indexer.q_proj.weight" in parts:
            ratio = _per(g("attention.compress_ratios"), r["index"], 0)
            out.append(op("attend", "Long texts: pick groups of tokens first",
                          f"Past {top} tokens, groups of {ratio} are scored and only the best are read, plus the "
                          "unfinished last group.",
                          [f"group key = RMSNorm(mean of {ratio} keys)", "score = Σ_h max(q'_h · key, 0) / √d",
                           f"keep the {int(top) // max(1, int(ratio or 1))} best groups"],
                          [ref("W_q'", "indexer.q_proj.weight"), ref("W_k'", "indexer.k_proj.weight")]))
        if o["kind"] == "attnout":
            o["math"].insert(0, "o = o ⊙ sigmoid(g)          g: the second half of each query head in W_q")
        out.append(o)
    return out


ENGINE_OPS = {"nemochonk": _nemochonk_ops, "inkling2": _inkling_ops, "inkling2_loop": _inkling_ops,
              "glm-dsa": _glm_ops, "glm-loop": _glm_ops, "qwen4exp": _qwen4_ops}


def _layer_visits(arch, g, rows):
    """Use the checkpoint's physical layer IDs in order, expanding known loop layouts."""
    layers = [r["index"] for r in rows if not any(n.startswith("draft-token") for n in r["notes"])]
    layers.sort()
    if arch == "dory2":
        start = int(g("input_layer_count") or 0)
        stop = start + int(g("recurrent_layer_count") or 0)
        repeat = int(g("num_loops") or 1)
    elif arch in ("inkling2_loop", "glm-loop"):
        start = int(g("loop.start") or 0)
        stop = int(g("loop.end") or 0)
        repeat = int(g("loop.count") or 1)
    else:
        start = stop = repeat = 0
    if not (0 <= start < stop <= len(layers) and 1 < repeat <= 64):
        return [{"layer": i, "pass": 1} for i in layers]
    before = [{"layer": i, "pass": 1} for i in layers if i < start]
    loop = [{"layer": i, "pass": visit} for visit in range(1, repeat + 1) for i in layers if start <= i < stop]
    after = [{"layer": i, "pass": 1} for i in layers if i >= stop]
    return before + loop + after


def pipeline(path):
    """Every operation a token goes through, grouped by layer type, with the formulas, real sizes and tensor names."""
    m = open_model(path)
    meta = m["meta"]
    arch, g, D, V = dims(m)
    fam = _family(m)
    rows = layer_table(m)
    checked = engine_support(m)["supported"]
    base_status = "checked" if checked else "names"

    def t(part, name, layer=None):
        """A tensor reference {part, name, shape, type} if the file has it."""
        x = m["tensors"].get(name if layer is None else f"blk.{layer}.{name}")
        return None if x is None else {"part": part, **{k: x[k] for k in ("name", "shape", "type", "bytes", "shard", "offset")}}

    def op(kind, title, say, math_, tensors=(), status=base_status):
        return {"kind": kind, "title": title, "say": say, "math": [x for x in math_ if x],
                "tensors": [x for x in tensors if x], "status": status}

    tok = tokenizer_info(m)
    pre = [op("tokens", "Text becomes tokens",
              f"The tokenizer cuts the text into pieces from a vocabulary of {tok['vocab']:,} and gives each an id.",
              ["ids = tokenizer(text)", tok["how"]], status="checked" if tokenizer_checked(meta) else "names")]
    scale = g("embedding_scale") or (math.sqrt(D) if fam["emb_sqrt"] else None)
    pre.append(op("embed", "Each id picks a row of the embedding table",
                  f"Row number id of the table is the token's starting vector of {D:,} numbers.",
                  [f"x = E[id]        E: {V:,} × {D:,}", f"x = x × {float(scale):.4g}" if scale else None],
                  [t("E", "token_embd.weight")]))

    types = {}
    for r in rows:
        i = r["index"]
        if i >= int(g("block_count") or len(rows)):
            continue
        steps = _layer_ops(m, r, fam, op, t)
        # layers belong to one type only if they do the same things (looped, block-starting… layers differ)
        sig = (tuple(r["kinds"]), tuple(r["notes"][:1]), tuple((o["title"], tuple(o["math"])) for o in steps))
        if sig not in types:
            types[sig] = {"key": f"T{len(types)}", "kinds": list(r["kinds"]), "notes": r["notes"], "layers": [],
                          "label": " + ".join(r["kinds"]) + (f" ({r['notes'][0]})" if r["notes"] else ""),
                          "ops": steps}
        types[sig]["layers"].append(i)

    out_t = t("U", "output.weight") or t("U (tied)", "token_embd.weight")
    cap, ls = g("final_logit_softcapping"), g("logit_scale")
    norm_text = ("LayerNorm(x) = (x − mean) / √(var + ε) ⊙ w + b" if fam["norm"] == "layer"
                 else "RMSNorm(x) = x / √(mean(x²) + ε) ⊙ w")
    if fam["cls"] is not None and arch.startswith("inkling2"):
        pre[-1]["math"].append("x = RMSNorm(x) ⊙ w")
        norm_text = "x = RMSNorm(mix(every block, x, output query)) ⊙ w"
    if "hc_head_read.weight" in m["tensors"]:
        norm_text = "x = RMSNorm(h₁·stream₁ + h₂·stream₂ + h₃·stream₃) ⊙ w"
    hc_head = "output_hc_down.weight" in m["tensors"]
    if hc_head:
        norm_text = "x = gated mean of the residual streams      (the same mix as inside a layer, here replacing the last norm)"
    post = [op("final", "The last vector becomes a score for every token",
               f"One more norm, then a dot product with every row of a {V:,} × {D:,} table.",
               [norm_text, f"logits = Norm(x) · Uᵀ        ({V:,} scores)",
                f"logits = logits / {float(ls):.4g}" if ls else None,
                f"logits = {float(cap):g} × tanh(logits / {float(cap):g})" if cap else None],
               [t("w", "output_norm.weight"), t("w", "output_hc_norm.weight"), t("W_down", "output_hc_down.weight"),
                t("W_up", "output_hc_up.weight"), out_t]),
            op("sample", "One token is chosen",
               "Scores become probabilities; one token is picked, appended to the text, and the whole walk repeats.",
               ["p = softmax(logits / temperature)", "keep the top-k, then the smallest set reaching top-p",
                "temperature 0: simply take the highest score"], status="checked")]
    return {"architecture": arch, "name": meta.get("general.name"), "n_layers": int(g("block_count") or len(rows)),
            "hidden": D, "vocab": V, "pre": pre, "types": list(types.values()), "post": post,
            "visits": _layer_visits(arch, g, rows),
            "layers": [{"index": i, "type": t["key"]} for i, t in sorted((i, t) for t in types.values() for i in t["layers"])],
            "status_note": {"checked": "The steps use GGUF metadata and the local Python implementation. "
                                       "Use the Code tab to measure parity for this checkpoint.",
                            "names": "The file supplies the tensor names, shapes and metadata. "
                                     "The Python engine has no verified execution path for this file."}[base_status]}


def _layer_ops(m, r, fam, op, t):
    arch, g, D, _V = dims(m)
    i, kinds = r["index"], r["kinds"]
    parts = {x["part"] for x in r["tensors"]}
    ref = lambda label, name: t(label, name, i)
    eps = g("attention.layer_norm_rms_epsilon") or g("attention.layer_norm_epsilon") or 1e-6
    norm = ("h = (x − mean(x)) / √(var(x) + ε) ⊙ w" if fam["norm"] == "layer" else "h = x / √(mean(x²) + ε) ⊙ w")
    ops = []
    if "attn_norm.weight" in parts:
        ops.append(op("norm", "Norm before the mixer", "Bring the numbers to a steady size before reading them.",
                      [norm + f"        ε = {float(eps):g}"], [ref("w", "attn_norm.weight")]))
    H = int(_per(g("attention.head_count"), i, 0) or 0)
    KV = int(_per(g("attention.head_count_kv"), i, H) or 0)
    hd = int(g("attention.key_length") or (D // max(1, H) if H else 0))
    vd = int(g("attention.value_length") or hd)

    if "n-gram memory" in kinds:
        ops.append(op("ngram", "Add what the last tokens call to mind",
                      "Rows read from the n-gram table are gated by how well they match the current vector.",
                      ["e = rows of the n-gram table for this token (8 per word group)",
                       "k = e · W_key      v = e · W_value",
                       "s = (k · q) / √n      q = norm(x)", "gate = sigmoid(sign(s) · √|s|)",
                       "x = x + gate · v + silu(conv(norm(gate · v)))"],
                      [ref("W_key", "ple_key.weight"), ref("W_value", "ple_value.weight"), ref("conv", "ple_conv1d.weight"),
                       t("table", "per_layer_token_embd.weight")]))

    if "attention" in kinds and ("attn_q_a.weight" in parts or "attn_kv_a_mqa.weight" in parts):
        lat = int(g("attention.kv_lora_rank") or 0)
        ops.append(op("attention", "Compressed (latent) attention",
                      "Keys and values are first squeezed into one short vector, then expanded per head.",
                      ["q = h · W_qa → norm → W_qb",
                       f"c = norm(h · W_kv)        c has {lat} numbers, shared by all heads",
                       "kₕ = c · W_k,h      vₕ = c · W_v,h", "α = softmax(qₕ · kₕ × scale), earlier tokens only",
                       "out = concat(Σ α · vₕ) · W_o"],
                      [ref("W_qa", "attn_q_a.weight"), ref("W_qb", "attn_q_b.weight"), ref("W_kv", "attn_kv_a_mqa.weight"),
                       ref("W_k", "attn_k_b.weight"), ref("W_v", "attn_v_b.weight"), ref("W_o", "attn_output.weight")]))
    elif "attention" in kinds:
        fused = "attn_qkv.weight" in parts
        ops.append(op("qkv", "Make a query, key and value",
                      f"{H} query heads and {KV} key/value heads, {hd} numbers each.",
                      ["[q k v] = h · W_qkv" if fused else "q = h · W_q      k = h · W_k      v = h · W_v",
                       f"q: {H} × {hd}      k: {KV} × {hd}      v: {KV} × {vd}",
                       f"every key/value head serves {H // max(1, KV)} query heads" if KV and H > KV else None,
                       "q, k = RMSNorm(q), RMSNorm(k)  per head" if "attn_q_norm.weight" in parts else None],
                      [ref("W_qkv", "attn_qkv.weight"), ref("W_q", "attn_q.weight"), ref("W_k", "attn_k.weight"),
                       ref("W_v", "attn_v.weight")]))
        base = g("rope.freq_base")
        nrot = int(g("rope.dimension_count") or hd)
        rotated = fam["attn_rope"] and not (arch == "muse-glimmer" and "sliding window" not in r["notes"])
        if rotated and base:
            ops.append(op("rope", "Stamp the position in by rotating",
                          "Pairs of numbers in q and k are turned by an angle that grows with the token's position.",
                          [f"θᵢ = {float(base):g}^(−2i / {nrot})", "angle = position × θᵢ",
                           "(a, b) → (a·cos − b·sin,  b·cos + a·sin)",
                           "pairs are neighbours" if fam["rope_style"] == "norm" else "pairs are (i, i + half)"]))
        win = g("attention.sliding_window")
        sliding = "sliding window" in r["notes"]
        acap = g("attn_logit_softcapping")
        ops.append(op("attend", "Look back at earlier tokens",
                      (f"Only the last {win} tokens are visible in this layer." if sliding and win else
                       "Every earlier token is visible; later ones are hidden."),
                      [f"s = q · kᵀ × {float(g('attention.scale') or (1 / math.sqrt(hd) if hd else 1)):.4g}",
                       f"s = {float(acap):g} × tanh(s / {float(acap):g})" if acap else None,
                       "s = −∞ for later tokens" + (f" and for tokens more than {win} back" if sliding and win else ""),
                       "α = softmax(s)      o = α · v"]))
        ops.append(op("attnout", "Put the heads back together", "The heads' results are joined and mixed.",
                      ["gate = sigmoid(h · W_gate)      o = o ⊙ gate" if "attn_gate.weight" in parts else None,
                       f"a = concat(o₁ … o_{H}) · W_o"],
                      [ref("W_gate", "attn_gate.weight"), ref("W_o", "attn_output.weight")]))

    if "linear attention" in kinds:
        nk, nv, dk = int(g("ssm.group_count") or 0), int(g("ssm.time_step_rank") or 0), int(g("ssm.state_size") or 0)
        dv = int(g("ssm.inner_size") or 0) // max(1, nv)
        ops.append(op("linear", "Project and filter",
                      "Query, key and value come from one matrix, then pass a short filter over the last few tokens.",
                      ["[q k v] = silu(conv(h · W_qkv))", f"q: {nk} × {dk}      k: {nk} × {dk}      v: {nv} × {dv}",
                       "q = q/‖q‖ / √d      k = k/‖k‖"],
                      [ref("W_qkv", "attn_qkv.weight"), ref("W_qkvz", "attn_qkv_gate.weight"), ref("conv", "ssm_conv1d.weight")]))
        ops.append(op("delta", "Update a fixed-size memory",
                      "No list of past keys: each head keeps one matrix, forgets some of it and writes the new pair.",
                      ["β = sigmoid(h · W_β)      g = exp(softplus(h · W_α + dt) · A)",
                       "M ← g·M", "M ← M + k ⊗ β·(v − kᵀM)", "o = RMSNorm(qᵀM) ⊙ silu(z)      out = o · W_out"],
                      [ref("W_β", "ssm_beta.weight"), ref("W_α", "ssm_alpha.weight"), ref("W_βα", "ssm_beta_alpha.weight"),
                       ref("A", "ssm_a"), ref("z", "attn_gate.weight"), ref("W_out", "ssm_out.weight")]))
    if "state-space" in kinds:
        mamba1 = "ssm_x.weight" in parts
        ops.append(op("ssm", "Update the running state",
                      "Each channel keeps a small state that decays and takes in the current token.",
                      ["[x, z …] = h · W_in      x = silu(conv(x))",
                       "Δ, B, C = x · W_x" if mamba1 else "B, C come from the same projection; Δ = softplus(Δ_raw + bias)",
                       "s ← exp(Δ·A)·s + Δ·B·x", "y = C·s + D·x", "out = (y ⊙ silu(z)) · W_out"],
                      [ref("W_in", "ssm_in.weight"), ref("conv", "ssm_conv1d.weight"), ref("W_x", "ssm_x.weight"),
                       ref("A", "ssm_a"), ref("W_out", "ssm_out.weight")]))
    if "gated delta product" in kinds:
        ops.append(op("delta", "Gated DeltaProduct updates recurrent memory",
                      "Projected token vectors pass through a causal convolution. Several gated updates "
                      "write into the running state for each input token.",
                      [f"updates per token = {g('ssm.householder_count') or '?'}",
                       "query reads from updated state → output projection"],
                      [ref("Q", "attn_q.weight"), ref("K", "attn_k.weight"), ref("V", "attn_v.weight"),
                       ref("convolution", "ssm_conv1d.weight"), ref("decay", "ssm_alpha.weight"),
                       ref("update gates", "ssm_beta.weight"), ref("output", "ssm_out.weight")], status="source"))
    if "convolution" in kinds and "shortconv.in_proj.weight" in parts:
        ops.append(op("conv", "Short convolution", "The last few tokens are mixed by a small filter instead of attention.",
                      ["[b, c, x] = h · W_in", "out = (c ⊙ conv(b ⊙ x)) · W_out"],
                      [ref("W_in", "shortconv.in_proj.weight"), ref("conv", "shortconv.conv.weight"),
                       ref("W_out", "shortconv.out_proj.weight")]))
    if "rwkv" in kinds:
        ops.append(op("rwkv", "RWKV time and channel mixing", "A recurrent memory replaces attention.",
                      ["mix current and previous token", "state ← decay·state + new key⊗value",
                       "out = gate ⊙ (query · state) · W_o", "then a gated MLP (channel mix)"],
                      [ref("W_o", "time_mix_output.weight")]))

    add = op("add", "Add to the running result", "The mixer's output is added to what came in: nothing is overwritten.",
             ["a = RMSNorm(a)" if "post_attention_norm.weight" in parts and "ffn_norm.weight" in parts else None,
              f"x = x + a × {float(g('residual_scale')):g}" if g("residual_scale") else "x = x + a"],
             [ref("post", "post_attention_norm.weight")])
    has_mixer = any(o["kind"] in ("qkv", "attention", "linear", "delta", "ssm", "conv", "rwkv") for o in ops)
    has_ffn = "MLP" in kinds or "MoE MLP" in kinds
    if has_mixer and not (fam["parallel"] and has_ffn):
        ops.append(add)
    fn = next((n for n in ("ffn_norm.weight", "post_attention_norm.weight") if n in parts), None)
    if has_ffn and fn and not fam["parallel"] and not (arch.startswith("nemotron_h") and not has_mixer):
        ops.append(op("norm", "Norm before the MLP", "Steady size again.", [norm], [ref("w", fn)]))
    act = fam["act"]
    if "MoE MLP" in kinds:
        E, k = g("expert_count"), _per(g("expert_used_count"), i, 2)
        ffe = int(_per(g("expert_feed_forward_length"), i, 0) or g("feed_forward_length") or 0)
        gating = {1: "softmax", 2: "sigmoid", 3: "softmax"}.get(g("expert_gating_func"), fam["moe_gating"])
        latent = "ffn_latent_down.weight" in parts
        ops.append(op("router", "The router picks experts",
                      f"A small matrix scores all {E} experts; the best {k} are used for this token.",
                      [f"r = h · W_router        ({E} scores)",
                       f"p = {'sigmoid' if str(gating).startswith('sigmoid') else 'softmax'}(r)",
                       "choose by p + bias" if "exp_probs_b.bias" in parts else None,
                       f"keep the top {k}" + (", weights made to sum to 1" if fam["moe_norm"] or g("expert_weights_norm") else ""),
                       f"weights × {float(g('expert_weights_scale')):g}" if g("expert_weights_scale") else None],
                      [ref("W_router", "ffn_gate_inp.weight"), ref("bias", "exp_probs_b.bias")]))
        ops.append(op("experts", f"The {k} chosen experts work",
                      f"Only {k} of {E} MLPs are read from the file for this token" + (", on a shortened copy of the vector." if latent else "."),
                      ["z = h · W_down_latent" if latent else None,
                       f"eₙ = ({act}({'z' if latent else 'h'}·W_gate,n) ⊙ ({'z' if latent else 'h'}·W_up,n)) · W_down,n        width {ffe}",
                       "m = Σ weightₙ · eₙ", "m = m · W_up_latent" if latent else None,
                       "m = m + gate_shared · shared_expert(h)" if "ffn_up_shexp.weight" in parts else None,
                       ACT_TEXT.get(act)],
                      [ref("W_gate", "ffn_gate_exps.weight"), ref("W_up", "ffn_up_exps.weight"),
                       ref("W_gate then W_up", "ffn_gate_up_exps.weight"),
                       ref("W_down", "ffn_down_exps.weight"), ref("shared", "ffn_down_shexp.weight"),
                       ref("latent", "ffn_latent_down.weight")]))
    elif "MLP" in kinds:
        ff = int(_per(g("feed_forward_length"), i, 0) or 0)
        gated = "ffn_gate.weight" in parts
        ops.append(op("mlp", "The MLP: neurons fire and write",
                      f"{ff:,} neurons read the vector; each one that fires adds its own direction back.",
                      [f"n = {act}(h · W_gate) ⊙ (h · W_up)" if gated else f"n = {act}(h · W_up)", "m = n · W_down",
                       ACT_TEXT.get(act)],
                      [ref("W_gate", "ffn_gate.weight"), ref("W_up", "ffn_up.weight"), ref("W_down", "ffn_down.weight")]))
    if has_ffn:
        ops.append(op("add", "Add to the running result",
                      "Attention and MLP outputs are added together." if fam["parallel"] else "The MLP's output is added too.",
                      ["x = x + a + m" if fam["parallel"] else "m = RMSNorm(m)" if "post_ffw_norm.weight" in parts else None,
                       None if fam["parallel"] else "x = x + m"],
                      [ref("post", "post_ffw_norm.weight")]))
    if arch == "qwen4exp" and any(p.startswith("hc_attn") for p in parts):
        ops = _with_streams(ops, g("hyper_connection.count"), ref, op)
    if fam["cls"] is not None and arch in ENGINE_OPS:
        return ENGINE_OPS[arch](m, r, ops, op, ref)
    if "looped" in kinds:
        ops.append(op("loop", "This layer runs more than once",
                      "Extra loop weights change how the layer behaves on each pass.",
                      ["pass 1 … N over the looped block", "loop weights adjust queries, keys, values and the MLP"],
                      [ref("loop", n) for n in sorted(parts) if n.startswith("loop_")][:4]))
    return ops
