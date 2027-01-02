"""
Chat + tracing for LLM Decoder: runs the model itself in numpy, from the workspace's weights (your grid,
CSV, Excel and edit_weights.py changes included), and records what happens inside it for every token.

What a trace holds, per position t (the model reading token t and predicting token t+1):
  act[t, L, j]       activation of MLP neuron j in layer L   (silu(gate) * up, the number ffn_down multiplies)
  heads[t, L, h, :]  output of attention / linear-attention head h in layer L, before the output projection
  resid[t, L, :]     the hidden state (residual stream) entering layer L (L = n_layer: after the last layer)
  attn[t, L]         for full-attention layers: how much each head looked at every earlier token
  top-k predictions, the probability of the token that really came next, attention/MLP output sizes

From these, `position_detail` works out *direct logit attribution*: how much each neuron, head and layer
pushed the raw score of a chosen next token up or down. Attribution precedes any final soft-cap,
and uses the saved float16 activations. For dense layers neuron j = column j of blk.L.ffn_down and
row j of blk.L.ffn_up / ffn_gate.

Supported architectures are registered in ARCHS. Each is checked against llama.cpp (test_trace.py).
"""
import base64
import codecs
import gc
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from pathlib import Path

import numpy as np

import gguf_core as core
import inspect_core as ic

MAX_POSITIONS = 4096          # longest conversation a trace keeps
TOPK = 10

# ============================================================== tokenizer (byte-level BPE, as llama.cpp)

_UCLASS = {}


def _uclass(cat):
    """Regex character-class body with every code point of a Unicode category: 'L' (all letters), 'Lu', 'M', 'N',
    'P', 'S'… what \\p{L} etc. mean in llama.cpp's regexes."""
    if not _UCLASS:
        ranges = {}
        prev, start = None, 0
        for cp in range(0x110001):
            c = unicodedata.category(chr(cp)) if cp < 0x110000 else None
            if c != prev:
                if prev:
                    ranges.setdefault(prev, []).append((start, cp - 1))
                    ranges.setdefault(prev[0], []).append((start, cp - 1))
                prev, start = c, cp
        esc = lambda c: "\\U%08x" % c
        for k, rs in ranges.items():
            _UCLASS[k] = "".join(esc(a) if a == b else f"{esc(a)}-{esc(b)}" for a, b in rs)
    return _UCLASS[cat]


def _to_python_regex(rx):
    """llama.cpp regex (std::regex syntax with \\p{..} classes) → Python re: \\p{X} becomes the class body inside
    [...] and [body] outside it; $ outside a class means end of the piece (\\Z)."""
    out, i, in_cls = [], 0, False
    while i < len(rx):
        ch = rx[i]
        if ch == "\\" and rx.startswith("\\p{", i):
            j = rx.index("}", i)
            body = _uclass(rx[i + 3:j])
            out.append(body if in_cls else f"[{body}]")
            i = j + 1
            continue
        if ch == "\\":
            out.append(rx[i:i + 2])
            i += 2
            continue
        if ch == "[" and not in_cls:
            in_cls = True
        elif ch == "]" and in_cls:
            in_cls = False
        elif ch == "$" and not in_cls:
            ch = r"\Z"
        out.append(ch)
        i += 1
    return re.compile("".join(out))


# llama.cpp's split rules (llama-vocab.cpp), by tokenizer.ggml.pre name. A rule is a list of regexes applied in turn:
# each one splits every piece further, and text a regex doesn't match stays a piece of its own.
# Every name listed here is checked against llama.cpp by test_trace_arch.py; a model with another name is refused.
_GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)"
_LLAMA3 = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
           r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_QWEN2 = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
          r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_QWEN35 = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
           r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_GPT4O = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
          r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
          r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_TEKKEN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
           r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
           r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
_DEEPSEEK3 = [r"\p{N}{1,3}", r"[一-龥぀-ゟ゠-ヿ]+",
              r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"]
PRE_RULES = {
    "gpt-2": [_GPT2], "mpt": [_GPT2], "olmo": [_GPT2], "jais": [_GPT2],
    "llama-bpe": [_LLAMA3], "llama3": [_LLAMA3], "llama-v3": [_LLAMA3], "smaug-bpe": [_LLAMA3], "dbrx": [_LLAMA3],
    "qwen2": [_QWEN2], "deepseek-r1-qwen": [_QWEN2],
    "qwen35": [_QWEN35], "qwen4": [_QWEN35],
    "gpt-4o": [_GPT4O], "llama4": [_GPT4O], "inkling2": [_GPT4O],
    "tekken": [_TEKKEN], "pixtral": [_TEKKEN],
    # Number groups align at the right edge (12345 → 12, 345).
    "tekken-num3": [_TEKKEN.replace(r"|\p{N}|", r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|")],
    "deepseek-v3": _DEEPSEEK3,
    "default": [r"[\p{P}\$\+<=>\^~\|]+", _GPT2, r"\p{N}+", r"[0-9][0-9][0-9]"],
    "falcon": [r"[\p{P}\$\+<=>\^~\|`]+", _GPT2, r"[0-9][0-9][0-9]"],
    "starcoder": [r"\p{N}", _GPT2], "refact": [r"\p{N}", _GPT2], "command-r": [r"\p{N}", _GPT2],
    "smollm": [r"\p{N}", _GPT2], "codeshell": [r"\p{N}", _GPT2], "exaone": [r"\p{N}", _GPT2],
    "lfm2": [_LLAMA3], "glm4": [_LLAMA3], "glm5": [_LLAMA3],
}
# llama.cpp's ignore_merges checks a whole pre-tokenized piece first, then
# falls back to normal BPE if that piece isn't already in the vocabulary.
_DIRECT_PIECES = {"inkling2", "pixtral", "tekken", "tekken-num3", "qwen4", "glm4", "glm5",
                  "llama-bpe", "llama3", "llama-v3", "lfm2"}
# all of them proven identical to llama.cpp (test_trace_arch.py: the Qwen vocabulary plus a probe vocabulary whose
# merges cross every split point, which catches a wrong rule)
PRE_VERIFIED = set(PRE_RULES)
_PRE_CACHE = {}


def _pre_rule(pre):
    if pre not in PRE_VERIFIED:
        raise ValueError(f"the tokenizer's splitting rule '{pre}' isn't supported by the tracer yet "
                         f"(supported: {', '.join(sorted(PRE_VERIFIED))})")
    if pre not in _PRE_CACHE:
        _PRE_CACHE[pre] = [_to_python_regex(r) for r in PRE_RULES[pre]]
    return _PRE_CACHE[pre]


def _split(text, rule):
    """llama.cpp's unicode_regex_split: apply each regex in turn to every piece; unmatched text stays a piece."""
    pieces = [text]
    for rx in rule:
        out = []
        for p in pieces:
            at = 0
            for m in rx.finditer(p):
                if m.start() > at:
                    out.append(p[at:m.start()])
                if m.end() > m.start():
                    out.append(m.group())
                at = m.end()
            if at < len(p):
                out.append(p[at:])
        pieces = out
    return pieces


PRE_ALL = PRE_VERIFIED


class Tokenizer:
    def __init__(self, meta):
        model = meta.get("tokenizer.ggml.model")
        if model not in ("gpt2", "gemma4"):
            raise ValueError(f"Chat tracing needs a byte-level BPE tokenizer (GGUF type 'gpt2'); this model uses {model!r}.")
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.types = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {}
        for r, m in enumerate(meta.get("tokenizer.ggml.merges") or []):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = r
        special = sorted((t for t, ty in zip(self.tokens, self.types) if ty in (3, 4) and t), key=len, reverse=True)
        self.special_rx = re.compile("(" + "|".join(map(re.escape, special)) + ")") if special else None
        self.byte_enc = {b: c for c, b in ic._BYTE_DEC.items()}
        pre = meta.get("tokenizer.ggml.pre")
        self.pre = _pre_rule(pre) if model == "gpt2" else [re.compile(r"\n+")]
        self.direct_pieces = pre in _DIRECT_PIECES
        self.cache = {}
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.bos = meta.get("tokenizer.ggml.bos_token_id") if meta.get(
            "tokenizer.ggml.add_bos_token", pre in {"tekken", "tekken-num3", "pixtral"}) else None
        self.eot = meta.get("tokenizer.ggml.eot_token_id")
        self.texts = [self.piece(i) for i in range(len(self.tokens))]

    def _bpe(self, word):
        if self.direct_pieces and word in self.ids:
            return [self.ids[word]]
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, br = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (br is None or r < br):
                    best, br = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        ids = []
        for p in parts:
            if p in self.ids:
                ids.append(self.ids[p])
            else:                                   # not in the vocabulary: fall back to single bytes
                ids.extend(self.ids[ch] for ch in p if ch in self.ids)
        if len(self.cache) < 200_000:
            self.cache[word] = ids
        return ids

    def encode(self, text, special=True):
        out = []
        chunks = self.special_rx.split(text) if (special and self.special_rx) else [text]
        for k, chunk in enumerate(chunks):
            if not chunk:
                continue
            if special and self.special_rx and k % 2 == 1:
                out.append(self.ids[chunk])
                continue
            for piece in _split(chunk, self.pre):
                word = "".join(self.byte_enc[b] for b in piece.encode("utf-8"))
                out.extend(self._bpe(word))
        return out

    def piece(self, i):
        t = self.tokens[i]
        if self.types[i] in (3, 4, 5):
            return t
        return ic.token_text(t, "gpt2")

    def decode(self, ids, *, final=True):
        bs = bytearray()
        for i in ids:
            t = self.tokens[i]
            if self.types[i] in (3, 4, 5):
                bs += t.encode()
            else:
                bs += bytes(ic._BYTE_DEC.get(ch, 63) for ch in t)
        return codecs.utf_8_decode(bs, "replace", final)[0]

    def is_stop(self, i):
        return i == self.eos or i == getattr(self, "eot", None) or self.types[i] == 3 and self.tokens[i] in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>", "</s>")


class Gemma4Tokenizer(Tokenizer):
    """Gemma 4 uses ranked BPE on Unicode symbols, with spaces escaped as ▁.
    Newline runs are their own pieces, and missing symbols fall back to UTF-8 bytes.
    """
    def __init__(self, meta):
        super().__init__(meta)
        self.unk = meta.get("tokenizer.ggml.unknown_token_id", 0)
        self.byte_ids = [self.ids.get(f"<0x{b:02X}>", self.unk) for b in range(256)]

    def _merge(self, word):
        # Unlike byte BPE's short words, a piece can span a whole paragraph.
        # A heap keeps the next merge local to just the neighbors that changed.
        import heapq
        if word.startswith("\n") and word in self.ids:
            return [self.ids[word]]
        parts = list(word)
        n = len(parts)
        prev, nxt = list(range(-1, n - 1)), list(range(1, n + 1))
        heap = []

        def offer(i):
            if i >= 0 and nxt[i] < n:
                j = nxt[i]
                rank = self.ranks.get((parts[i], parts[j]))
                if rank is not None:
                    heapq.heappush(heap, (rank, i, j))

        for i in range(n):
            offer(i)
        while heap:
            rank, i, j = heapq.heappop(heap)
            if not parts[i] or nxt[i] != j or self.ranks.get((parts[i], parts[j])) != rank:
                continue
            parts[i] += parts[j]
            parts[j] = ""
            nxt[i] = nxt[j]
            if nxt[i] < n:
                prev[nxt[i]] = i
            offer(prev[i])
            offer(i)
        out = []
        for p in parts:
            if not p:
                continue
            if p in self.ids:
                out.append(self.ids[p])
            else:
                out.extend(self.byte_ids[b] for b in p.encode())
        return out

    def encode(self, text, special=True):
        out = []
        chunks = self.special_rx.split(text) if special and self.special_rx else [text]
        for i, chunk in enumerate(chunks):
            if i % 2:
                out.append(self.ids[chunk])
            elif chunk:
                for word in _split(chunk.replace(" ", "▁"), self.pre):
                    out.extend(self._merge(word))
        return out

    def piece(self, i):
        return SPMTokenizer.piece(self, i)

    def decode(self, ids, *, final=True):
        return SPMTokenizer.decode(self, ids, final=final)

    add_prefix = False

    def is_stop(self, i):
        return super().is_stop(i) or self.tokens[i] in ("<eos>", "<turn|>", "<|tool_response>")


class SPMTokenizer(Tokenizer):
    """SentencePiece (GGUF type 'llama'): Llama 2, Mistral 7B, Gemma, Phi-3… As llama.cpp's llm_tokenizer_spm:
    spaces become '▁' (and one is prepended), then the adjacent pair whose merged text is a token with the highest
    score is merged, repeatedly; leftovers that are not tokens become <0xXX> byte tokens."""

    def __init__(self, meta):
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.types = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        self.scores = meta.get("tokenizer.ggml.scores") or [0.0] * len(self.tokens)
        self.ids = {}
        for i, t in enumerate(self.tokens):
            self.ids.setdefault(t, i)
        special = sorted((t for t, ty in zip(self.tokens, self.types) if ty in (3, 4) and t), key=len, reverse=True)
        self.special_rx = re.compile("(" + "|".join(map(re.escape, special)) + ")") if special else None
        self.add_prefix = meta.get("tokenizer.ggml.add_space_prefix", True)
        self.unk = meta.get("tokenizer.ggml.unknown_token_id", 0)
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.bos = meta.get("tokenizer.ggml.bos_token_id") if meta.get("tokenizer.ggml.add_bos_token", True) else None
        self.byte_id = {b: self.ids.get(f"<0x{b:02X}>") for b in range(256)}
        self.cache = {}
        self.texts = [self.piece(i) for i in range(len(self.tokens))]

    def _spm(self, text):
        import heapq
        syms = list(text)
        n = len(syms)
        prev, nxt = list(range(-1, n - 1)), list(range(1, n + 1))
        nxt[-1] = -1
        heap = []

        def add(l, r):
            if l < 0 or r < 0:
                return
            tid = self.ids.get(syms[l] + syms[r])
            if tid is not None:
                heapq.heappush(heap, (-self.scores[tid], l, r, len(syms[l]) + len(syms[r])))
        for i in range(1, n):
            add(i - 1, i)
        while heap:
            _, l, r, size = heapq.heappop(heap)
            if not syms[l] or not syms[r] or nxt[l] != r or len(syms[l]) + len(syms[r]) != size:
                continue
            syms[l], syms[r] = syms[l] + syms[r], ""
            nxt[l] = nxt[r]
            if nxt[r] >= 0:
                prev[nxt[r]] = l
            add(prev[l], l)
            add(l, nxt[l])
        out, i = [], 0
        while 0 <= i < n:
            s = syms[i]
            if s in self.ids:
                out.append(self.ids[s])
            else:
                out.extend(self.byte_id[b] if self.byte_id[b] is not None else self.unk for b in s.encode("utf-8"))
            i = nxt[i]
        return out

    def encode(self, text, special=True):
        out, prev_special = [], True
        chunks = self.special_rx.split(text) if (special and self.special_rx) else [text]
        for k, chunk in enumerate(chunks):
            if special and self.special_rx and k % 2 == 1:
                out.append(self.ids[chunk])
                prev_special = True
                continue
            if not chunk:
                continue
            t = (" " if self.add_prefix and prev_special else "") + chunk
            out.extend(self._spm(t.replace(" ", "▁")))
            prev_special = False
        return out

    def piece(self, i):
        t = self.tokens[i]
        if self.types[i] == 6:
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", t)
            if m:
                return bytes([int(m.group(1), 16)]).decode("latin-1")
        return t if self.types[i] in (3, 4, 5) else t.replace("▁", " ")

    def decode(self, ids, *, final=True):
        bs = bytearray()
        for i in ids:
            t = self.tokens[i]
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", t) if self.types[i] == 6 else None
            bs += bytes([int(m.group(1), 16)]) if m else (t if self.types[i] in (3, 4, 5) else t.replace("▁", " ")).encode()
        s = codecs.utf_8_decode(bs, "replace", final)[0]
        return s[1:] if self.add_prefix and s.startswith(" ") else s

    def is_stop(self, i):
        return i == self.eos or self.types[i] == 3 and self.tokens[i] in ("</s>", "<end_of_turn>", "<|end|>", "<|im_end|>", "<|eot_id|>")


def _unescape_rwkv(s):
    """llama.cpp's llama_unescape_rwkv_token: \\t \\n \\r \\xNN and \\<char> escapes → bytes."""
    out, i = bytearray(), 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            n = s[i + 1]
            if n == "x" and i + 3 < len(s) + 1:
                out.append(int(s[i + 2:i + 4], 16))
                i += 4
                continue
            out += {"t": b"\t", "n": b"\n", "r": b"\r"}.get(n, n.encode())
            i += 2
            continue
        out += c.encode()
        i += 1
    return bytes(out)


class RwkvTokenizer(Tokenizer):
    """RWKV world tokenizer (GGUF type 'rwkv'): greedy longest match over the bytes of the text, as llama.cpp."""

    def __init__(self, meta):
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.types = meta.get("tokenizer.ggml.token_type") or [1] * len(self.tokens)
        self.raw = [_unescape_rwkv(t) for t in self.tokens]
        self.trie = {}
        for i, b in enumerate(self.raw):
            if self.types[i] in (3, 4) or not b:
                continue
            node = self.trie
            for ch in b:
                node = node.setdefault(ch, {})
            node.setdefault(None, i)
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        special = sorted((t for t, ty in zip(self.tokens, self.types) if ty in (3, 4) and t), key=len, reverse=True)
        self.special_rx = re.compile("(" + "|".join(map(re.escape, special)) + ")") if special else None
        self.unk = meta.get("tokenizer.ggml.unknown_token_id", 0) or 0
        self.eos = meta.get("tokenizer.ggml.eos_token_id")
        self.bos = meta.get("tokenizer.ggml.bos_token_id") if meta.get("tokenizer.ggml.add_bos_token") else None
        self.texts = [self.piece(i) for i in range(len(self.tokens))]

    def _greedy(self, data):
        out, pos = [], 0
        while pos < len(data):
            node = self.trie.get(data[pos])
            if node is None:
                out.append(self.unk)
                pos += 1
                continue
            tid, length, p = 0, 0, pos
            while node is not None:
                if None in node:
                    tid, length = node[None], p + 1
                p += 1
                node = node.get(data[p]) if p < len(data) else None
            out.append(tid)
            pos = length if length else pos + 1
        return out

    def encode(self, text, special=True):
        out = []
        chunks = self.special_rx.split(text) if (special and self.special_rx) else [text]
        for k, chunk in enumerate(chunks):
            if special and self.special_rx and k % 2 == 1:
                out.append(self.ids[chunk])
            elif chunk:
                out.extend(self._greedy(chunk.encode("utf-8")))
        return out

    def piece(self, i):
        return self.tokens[i] if self.types[i] in (3, 4) else self.raw[i].decode("utf-8", errors="replace")

    def decode(self, ids, *, final=True):
        data = b"".join(self.tokens[i].encode() if self.types[i] in (3, 4) else self.raw[i] for i in ids)
        return codecs.utf_8_decode(data, "replace", final)[0]


TOKENIZERS = {"gpt2": Tokenizer, "llama": SPMTokenizer, "rwkv": RwkvTokenizer, "gemma4": Gemma4Tokenizer}


def make_tokenizer(meta):
    kind = meta.get("tokenizer.ggml.model")
    if kind not in TOKENIZERS:
        raise ValueError(f"Chat tracing can't tokenize for this model: tokenizer type {kind!r} (supported: {', '.join(TOKENIZERS)}).")
    return TOKENIZERS[kind](meta)


def prompt_ids(tok, prompt):
    """Token ids of a rendered prompt, with the model's start token in front unless the template already wrote it."""
    ids = tok.encode(prompt)
    if tok.bos is not None and (not ids or ids[0] != tok.bos):
        ids = [tok.bos] + ids
    return ids


def _generation_tag():
    """transformers' {% generation %}…{% endgeneration %} tag (marks the assistant's text for training masks):
    renders its body unchanged."""
    from jinja2 import nodes
    from jinja2.ext import Extension

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)
    return Generation


def _sanitize_user_specials(content, meta):
    """Break literal control/special tokens inside untrusted user messages so encode(special=True) cannot inject turns."""
    if not isinstance(content, str) or "<" not in content:
        return content
    toks = meta.get("tokenizer.ggml.tokens") or []
    types = meta.get("tokenizer.ggml.token_type") or []
    specials = {
        "<turn|>", "<|turn>", "<|channel>", "<channel|>",
        "<start_of_turn>", "<end_of_turn>", "<|im_start|>", "<|im_end|>",
        "<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>",
        "<|tool_response>", "<|tool_call>", "<tool_call|>", "<bos>", "<eos>", "</s>",
    }
    if toks and types and len(toks) == len(types):
        for t, ty in zip(toks, types):
            if ty in (3, 4) and isinstance(t, str) and len(t) >= 3 and "<" in t and ">" in t:
                specials.add(t)
    for sp in sorted(specials, key=len, reverse=True):
        if sp in content:
            content = content.replace(sp, sp[0] + "\u200b" + sp[1:])
    return content


def render_chat(meta, messages, thinking=False, sanitize_special=True):
    """Prompt text from the model's own chat template (Jinja, like llama.cpp / transformers)."""
    if sanitize_special and messages:
        messages = [
            {**m, "content": _sanitize_user_specials(m.get("content"), meta)}
            if isinstance(m, dict) and m.get("role") == "user" else m
            for m in messages
        ]
    tpl = meta.get("tokenizer.chat_template")
    if tpl:
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            def raise_exception(msg):
                raise ValueError(msg)
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_generation_tag()])
            env.globals["raise_exception"] = raise_exception
            toks = meta.get("tokenizer.ggml.tokens") or []
            tok = lambda k: toks[meta[k]] if isinstance(meta.get(k), int) and meta[k] < len(toks) else ""
            return env.from_string(tpl).render(messages=messages, add_generation_prompt=True, enable_thinking=bool(thinking),
                                               bos_token=tok("tokenizer.ggml.bos_token_id"),
                                               eos_token=tok("tokenizer.ggml.eos_token_id"))
        except Exception as e:                       # fall back to plain ChatML
            print("chat template failed, using ChatML:", e)
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return s + "<|im_start|>assistant\n"


# ============================================================== math helpers

def _rms(x, w, eps):
    x = x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
    return x * w if w is not None else x


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _rope_neox(x, pos, n_rot, base):
    """Rotary position embedding, NEOX style (first n_rot dims of each head, halves rotated). x: [n, H, d]."""
    half = n_rot // 2
    inv = base ** (-np.arange(half, dtype=np.float64) * 2.0 / n_rot)
    ang = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    out = x.copy()
    a, b = x[..., :half], x[..., half:n_rot]
    out[..., :half] = a * cos - b * sin
    out[..., half:n_rot] = b * cos + a * sin
    return out


def _rope_norm(x, pos, n_rot, base):
    """Rotary position embedding, original/GPT-J style (adjacent pairs): llama.cpp's LLAMA_ROPE_TYPE_NORM."""
    half = n_rot // 2
    inv = base ** (-np.arange(half, dtype=np.float64) * 2.0 / n_rot)
    ang = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    out = x.copy()
    a, b = x[..., 0:n_rot:2], x[..., 1:n_rot:2]
    out[..., 0:n_rot:2] = a * cos - b * sin
    out[..., 1:n_rot:2] = b * cos + a * sin
    return out


ATTN_KEEP = 32                 # per head and position, the earlier tokens with the most attention are kept


def _record_attention(rec, L, p):
    """p: [H, n, t] attention weights. Keeps the ATTN_KEEP strongest earlier tokens per head and position."""
    H, n, t = p.shape
    k = min(ATTN_KEEP, t)
    idx = np.argpartition(-p, k - 1, axis=-1)[..., :k]
    w = np.take_along_axis(p, idx, -1)
    o = np.argsort(-w, -1)
    idx, w = np.take_along_axis(idx, o, -1), np.take_along_axis(w, o, -1)
    idx = np.where(w > 0, idx, -1)            # masked keys (later tokens, outside the window) get exactly 0: not "looked at"
    I = np.full((n, H, ATTN_KEEP), -1, dtype=np.int32)
    W = np.zeros((n, H, ATTN_KEEP), dtype=np.float16)
    I[:, :, :k] = idx.transpose(1, 0, 2)
    W[:, :, :k] = w.transpose(1, 0, 2)
    rec.add(f"attn{L}_i", I)
    rec.add(f"attn{L}_w", W)


def _softmax_rows(s):
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


# ============================================================== weights

def _ws_stamp(d):
    """Changes whenever any edit that affects the weights changes."""
    parts = []
    for p in (d / "tensors.json", d / "metadata.json", d / "edit_weights.py", d / "source.json"):
        parts.append(p.stat().st_mtime_ns if p.exists() else 0)
    for sub in ("weights", "edits", "added", "computed"):
        q = d / sub
        if q.is_dir():
            with os.scandir(q) as it:
                parts.append(max((e.stat().st_mtime_ns for e in it), default=0))
    q = d / "computed"                                  # names too: deleting an edit must change the stamp
    if q.is_dir():
        parts.append("|".join(sorted(p.name for p in q.glob("*.npz"))))
    return tuple(parts)


def _load(ws, which, log):
    """name -> float32 array, metadata. which = 'edited' (workspace, all edits) or 'original' (source file).
    Everything is unpacked into memory (models that fit; bigger ones use _load_lazy)."""
    d = core.workspace_dir(ws)
    info, reader, ot = core.open_source(d, check=False)
    if which == "original":
        meta = core.original_metadata(reader)
        names = [t.name for t in reader.tensors]
        n_params = sum(int(np.prod(t.shape)) for t in reader.tensors)
    else:
        meta = core.load_user_metadata(d)
        man = core.load_manifest(d)
        names = [e["name"] for e in man]
        n_params = sum(e["n_elements"] for e in man)
    names = [n for n in names if not n.startswith(("v.", "a.", "mm."))]
    ram = core.total_ram()
    if ram and n_params * 4 > 0.6 * ram:
        raise MemoryError(f"Tracing runs the model in full precision: about {n_params * 4 / 1e9:.1f} GB of memory for "
                          f"{n_params / 1e9:.1f}B weights, and this computer has {ram / 1e9:.0f} GB. Use a smaller model.")
    T = {}
    if which == "original":
        tmap = {t.name: t for t in reader.tensors}
        for i, n in enumerate(names):
            a = core.full_tensor(tmap[n])
            T[n] = np.ascontiguousarray(a, dtype=np.float32).reshape(_unpadded(a.shape))
            if i % 40 == 0:
                log(f"Loading weights {i + 1}/{len(names)}…")
    else:
        man = core.load_manifest(d)
        w, edits, modified, _counts, _newp = core._apply_all_edits(d, ot, man, log)
        w._pending = edits
        for i, n in enumerate(names):
            T[n] = np.ascontiguousarray(w[n], dtype=np.float32)
            T[n] = T[n].reshape(_unpadded(T[n].shape))
            w._cache.pop(n, None)
            if i % 40 == 0:
                log(f"Loading weights {i + 1}/{len(names)}…")
        meta["_edited_tensors"] = sorted(modified)
    return T, meta


# ============================================================== low-memory mode (big models)
#
# The model file is memory-mapped and stays compressed (Q4_K, Q8_0, MXFP4…). A tensor is unpacked to float32
# only when a layer needs it, into a cache with a size limit; the least recently used are dropped first. In a
# mixture-of-experts layer only the experts a token was routed to are unpacked. Grid / CSV / Excel edits are
# applied as a tensor is unpacked; tensors edit_weights.py touched are held whole. Small models fit in the
# cache, so after the first token they run at full speed; big ones unpack layers again for every token.

class ExpertSlices:
    """A 3D expert tensor [experts, rows, cols] that unpacks one expert at a time (through the cache)."""
    ndim = 3

    def __init__(self, owner, name):
        self.owner, self.name = owner, name
        self.shape = tuple(int(x) for x in owner.shapes[name])

    def __getitem__(self, e):
        return self.owner._get_slice(self.name, int(e))


def _unpadded(shape):
    """Drop the leading 1s some files pad every shape with (4-D, e.g. 1×1×6144×4 for a 6144×4 matrix)."""
    shape = tuple(int(x) for x in shape)
    if len(shape) == 4:
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
    return shape


def _apply_scale(arr, scale, expert=None, experts=None):
    """Multiply in the "<name>.scale" a file may store beside a weight (NVFP4, some QAT files), as llama.cpp does
    inside its matrix product: one number, one per output row, one per expert, or one per expert and row.
    With expert given, arr is that expert's matrix out of `experts`."""
    s = np.asarray(scale, np.float32).reshape(-1)
    if s.size == 1:
        return arr * s[0]
    if expert is not None:
        return arr * s[expert] if s.size == experts else arr * s.reshape(experts, -1)[expert][:, None]
    if arr.ndim == 3:
        return arr * (s[:, None, None] if s.size == arr.shape[0] else s.reshape(arr.shape[0], -1)[:, :, None])
    return arr * s[:, None]


def _scale_fits(shape, size):
    """Can _apply_scale handle a scale of `size` numbers for a weight of this shape?"""
    if size == 1:
        return True
    if len(shape) == 2:
        return size == shape[0]
    return len(shape) == 3 and size in (shape[0], shape[0] * shape[1])


def _scale_names(T, name):
    """The scale tensors stored for weight `name` that apply as a multiplier. (llama.cpp applies them inside matrix
    products, so not to the lookup tables, whose rows are picked rather than multiplied.)"""
    if not name.endswith(".weight") or name.endswith("token_embd.weight"):
        return []
    base = name[:-len(".weight")]
    found = [n for n in (base + ".scale", base + ".input_scale") if n in T]
    if not found:
        return []
    shape = T.shapes[name] if hasattr(T, "shapes") else T[name].shape
    return [n for n in found if _scale_fits(shape, int(np.prod(T.shapes[n] if hasattr(T, "shapes") else T[n].shape)))]


_Q8_DOT32 = frozenset(("Q1_0", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
                      "IQ4_NL", "MXFP4", "NVFP4"))
_Q8_DOT256 = frozenset(("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ1_S", "IQ1_M",
                       "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "TQ1_0", "TQ2_0"))


def _cpu_dot_input(x, qtype):
    """Recreate the rounded input of ggml's CPU dot product, retaining Float32
    matrices for NumPy. Q8_0/Q8_1 store a half-precision scale per 32 values.
    Q8_K stores a signed Float32 scale per 256 values.
    """
    if qtype in _Q8_DOT32:
        blocks = x.reshape(*x.shape[:-1], -1, 32)
        scale = np.max(np.abs(blocks), axis=-1, keepdims=True) / np.float32(127)
        inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
        result = np.rint(blocks * inv) * scale.astype(np.float16).astype(np.float32)
    elif qtype in _Q8_DOT256:
        blocks = x.reshape(*x.shape[:-1], -1, 256)
        pos = np.argmax(np.abs(blocks), axis=-1, keepdims=True)
        largest = np.take_along_axis(blocks, pos, axis=-1)
        inv = np.divide(-127, largest, out=np.zeros_like(largest), where=largest != 0)
        scale = np.divide(1, inv, out=np.zeros_like(inv), where=inv != 0)
        result = np.rint(blocks * inv) * scale
    else:
        return x
    return result.reshape(x.shape)


_LIBC_HANDLE = None
_LIBC_PROBED = False


def _get_libc():
    global _LIBC_HANDLE, _LIBC_PROBED
    if _LIBC_PROBED:
        return _LIBC_HANDLE
    _LIBC_PROBED = True
    try:
        import ctypes, sys
        if sys.platform.startswith("linux"):
            _LIBC_HANDLE = ctypes.CDLL("libc.so.6")
            if hasattr(_LIBC_HANDLE, "malloc_trim"):
                _LIBC_HANDLE.malloc_trim.argtypes = [ctypes.c_size_t]
                _LIBC_HANDLE.malloc_trim.restype = ctypes.c_int
            if hasattr(_LIBC_HANDLE, "madvise"):
                _LIBC_HANDLE.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                _LIBC_HANDLE.madvise.restype = ctypes.c_int
    except Exception:
        _LIBC_HANDLE = None
    return _LIBC_HANDLE


def _trim_os_memory() -> bool:
    """Release unused glibc heap arenas back to the OS on Linux (safe no-op elsewhere; Bug B9/S10 fix)."""
    libc = _get_libc()
    if libc is None or not hasattr(libc, "malloc_trim"):
        return False
    try:
        return bool(libc.malloc_trim(0))
    except Exception:
        return False


def _madvise_dontneed_array(arr) -> bool:
    """Drop clean read-only mmap pages strictly inside page-aligned bounds (zero data loss; Bug B9/S10 fix)."""
    libc = _get_libc()
    if libc is None or not hasattr(libc, "madvise"):
        return False
    try:
        lo, hi = np.byte_bounds(arr)
        page = 4096
        a0 = ((lo + page - 1) // page) * page
        a1 = (hi // page) * page
        if a1 - a0 >= 4 * 1024 * 1024:
            return libc.madvise(a0, a1 - a0, 4) == 0  # MADV_DONTNEED = 4
    except Exception:
        return False
    return False


class LazyWeights:
    def __init__(self, ot, names, shapes, pending=None, pinned=None, budget=None, cpu_dot=False, retain_cache=False):
        self.ot, self.names, self.shapes = ot, set(names), shapes
        self.pending, self.pinned = pending or {}, dict(pinned or {})
        ram = core.total_ram() or 8e9
        self.budget = budget if budget is not None else int(0.45 * ram)
        self.cache, self.used = {}, 0                 # (name, expert or None) -> array, insertion order = LRU order
        self.unpacked = 0                             # numbers unpacked so far (for speed estimates)
        self.cpu_dot = cpu_dot
        self.retain_cache = retain_cache

    def dot_input(self, name, x):
        if self.cpu_dot and name in self.ot:
            return _cpu_dot_input(x, self.ot[name].tensor_type.name)
        return x

    def __contains__(self, name):
        return name in self.names

    def get(self, name, default=None):
        return self[name] if name in self.names else default

    def keys(self):
        return iter(self.names)

    def _remember(self, key, arr):
        self.unpacked += arr.size
        if arr.nbytes > self.budget:
            return arr
        if self.retain_cache and self.used + arr.nbytes > self.budget:
            # A dense model reads the same matrices in the same order each
            # token. LRU would evict them in that order before each reuse.
            return arr
        # Keep evicted counter so glibc malloc_trim runs every 16 evictions without syscall overhead
        n_ev = 0
        while self.cache and self.used + arr.nbytes > self.budget:
            old = self.cache.pop(next(iter(self.cache)))
            self.used -= old.nbytes
            n_ev += 1
        self._evict_total = getattr(self, "_evict_total", 0) + n_ev
        if n_ev and (self._evict_total // 16) != ((self._evict_total - n_ev) // 16):
            _trim_os_memory()
        self.cache[key] = arr
        self.used += arr.nbytes
        return arr

    def _decode(self, t, data):
        a = core._decode(data, t.tensor_type)
        return np.ascontiguousarray(a, dtype=np.float32)

    def _scales(self, name, arr, expert=None):
        for n in _scale_names(self, name):
            arr = _apply_scale(arr, self[n], expert, self.shapes[name][0]).astype(np.float32, copy=False)
        return arr

    def __getitem__(self, name):
        if name in self.pinned:
            return self.pinned[name]
        if name not in self.names:
            raise KeyError(name)
        shape = self.shapes[name]
        if len(shape) == 3 and "_exps." in name:
            return ExpertSlices(self, name)
        key = (name, None)
        if key in self.cache:
            arr = self.cache.pop(key)
            self.cache[key] = arr                     # most recently used
            return arr
        t = self.ot[name]
        arr = self._decode(t, t.data).reshape(shape)
        if getattr(t.data, "nbytes", 0) >= 8 * 1024 * 1024:
            _madvise_dontneed_array(t.data)
        ed = self.pending.get(name)
        if ed:
            arr = core._apply_flat(arr.copy(), ed).astype(np.float32, copy=False)
        return self._remember(key, self._scales(name, arr))

    def _get_slice(self, name, e):
        if name in self.pinned:
            return self.pinned[name][e]
        key = (name, e)
        if key in self.cache:
            arr = self.cache.pop(key)
            self.cache[key] = arr
            return arr
        t, shape = self.ot[name], self.shapes[name]
        data = t.data.reshape(_unpadded(t.data.shape))
        arr = self._decode(t, data[e]).reshape(shape[1:])
        ed = self.pending.get(name)
        if ed:
            per = int(np.prod(shape[1:]))
            sub = {k - e * per: v for k, v in ed.items() if e * per <= k < (e + 1) * per}
            if sub:
                arr = core._apply_flat(arr.copy(), sub).astype(np.float32, copy=False)
        return self._remember(key, self._scales(name, arr, e))


class LazyRowMatrix:
    """Zero-copy mmap row view for huge 2D tables (token_embd.weight / output.weight) under low-RAM budgets."""

    def __init__(self, lazy_T, name, max_rows=None):
        self.T = lazy_T
        self.name = name
        full_rows, cols = int(lazy_T.shapes[name][0]), int(lazy_T.shapes[name][1])
        self.max_rows = full_rows if max_rows is None else min(full_rows, int(max_rows))
        self.shape = (self.max_rows, cols)
        self.ndim = 2
        self.dtype = np.float32

    def __len__(self):
        return self.max_rows

    def _apply_pending(self, r0, arr):
        ed = self.T.pending.get(self.name)
        if not ed:
            return arr
        cols = self.shape[1]
        b0, b1 = r0 * cols, (r0 + arr.shape[0]) * cols
        sub = {k - b0: v for k, v in ed.items() if b0 <= k < b1}
        return core._apply_flat(arr.copy(), sub).astype(np.float32, copy=False) if sub else arr

    def _apply_scales(self, arr):
        for n in _scale_names(self.T, self.name):
            sc = self.T[n]
            if sc.ndim == 0 or sc.size == 1 or sc.shape[-1] == arr.shape[-1]:
                arr = (arr * sc).astype(np.float32, copy=False)
        return arr

    def rows(self, idx):
        rt = self.T.ot[self.name]
        idx_arr = np.asarray(idx, dtype=np.int64)
        flat = idx_arr.reshape(-1)
        cols = self.shape[1]
        if flat.size == 0:
            return np.empty((*idx_arr.shape, cols), dtype=np.float32)
        uniq, inv = np.unique(flat, return_inverse=True)
        u_rows = np.empty((len(uniq), cols), dtype=np.float32)
        for ui, r in enumerate(uniq):
            r_i = int(r)
            if r_i < 0:
                r_i += self.max_rows
            row = np.asarray(core.tensor_tile(rt, r_i, 1, 0, cols), dtype=np.float32).reshape(1, cols)
            u_rows[ui] = self._apply_pending(r_i, row)[0]
        u_rows = self._apply_scales(u_rows)
        return u_rows[inv].reshape(*idx_arr.shape, cols)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self.rows([int(idx)])[0]
        if isinstance(idx, slice):
            r0, r1, step = idx.indices(self.max_rows)
            if r0 == 0 and step == 1 and r1 > 4096:
                return LazyRowMatrix(self.T, self.name, max_rows=r1)
            if step == 1:
                rt = self.T.ot[self.name]
                arr = np.asarray(core.tensor_tile(rt, r0, r1 - r0, 0, self.shape[1]), dtype=np.float32).reshape(r1 - r0, self.shape[1])
                return self._apply_scales(self._apply_pending(r0, arr))
            return self.rows(range(r0, r1, step))
        return self.rows(idx)

    def matmul_t(self, xf, dot_fn=None, tile_rows=4096):
        V, D = self.shape
        x_in = dot_fn(xf, self.name) if dot_fn is not None else xf
        out = np.empty((x_in.shape[0], V), dtype=np.float32)
        rt = self.T.ot[self.name]
        for ti, v0 in enumerate(range(0, V, tile_rows)):
            nr = min(tile_rows, V - v0)
            tile = np.asarray(core.tensor_tile(rt, v0, nr, 0, D), dtype=np.float32).reshape(nr, D)
            tile = self._apply_scales(self._apply_pending(v0, tile))
            out[:, v0:v0 + nr] = x_in @ tile.T
            if ti > 0 and (ti % 16 == 0):
                _trim_os_memory()
        if getattr(rt.data, "nbytes", 0) >= 8 * 1024 * 1024:
            _madvise_dontneed_array(rt.data)
        _trim_os_memory()
        return out


def _natural_shape(t):
    return _unpadded(reversed([int(v) for v in t.shape]))


def _load_lazy(ws, which, log):
    """Weights for low-memory mode: memory-mapped, unpacked on demand. Same metadata as _load."""
    d = core.workspace_dir(ws)
    info, reader, ot = core.open_source(d, check=False)
    if which == "original":
        meta = core.original_metadata(reader)
        names = [t.name for t in reader.tensors if not t.name.startswith(("v.", "a.", "mm."))]
        return LazyWeights(ot, names, {n: _natural_shape(ot[n]) for n in names}), meta
    meta = core.load_user_metadata(d)
    man = core.load_manifest(d)
    if any(e["source"] != "original" for e in man):
        raise ValueError("Low-memory mode reads the weights from the model file, so it can't include grown or added "
                         "tensors yet. Trace the original weights, or export the grown model and open that.")
    w, edits, modified, _c, _n = core._apply_all_edits(d, ot, man, log)    # runs edit_weights.py if it has code
    names = [e["name"] for e in man if not e["name"].startswith(("v.", "a.", "mm."))]
    pinned = {n: np.ascontiguousarray(a, dtype=np.float32) for n, a in w._cache.items()}
    meta["_edited_tensors"] = sorted(modified)
    log(f"Low-memory mode: {len(pinned)} tensor(s) held whole for edit_weights.py, grid edits applied on unpacking")
    return LazyWeights({e["name"]: ot[e["orig"]] for e in man if e["name"] in names}, names,
                       {e["name"]: _unpadded(e["numpy_shape"]) for e in man}, pending=edits, pinned=pinned), meta


def _sizes(ws):
    """(all weights, weights used per token) in numbers, for memory and speed estimates."""
    d = core.workspace_dir(ws)
    meta = core.load_user_metadata(d)
    arch = meta.get("general.architecture")
    E, k = meta.get(f"{arch}.expert_count") or 0, meta.get(f"{arch}.expert_used_count") or 0
    k = max(k) if isinstance(k, list) else k                 # may differ per layer
    total = active = 0
    for e in core.load_manifest(d):
        if e["name"].startswith(("v.", "a.", "mm.")):
            continue
        total += e["n_elements"]
        active += e["n_elements"] * (k / E if E and "_exps." in e["name"] else 1)
    return total, int(active)


UNPACK_RATE = 1.5e8          # numbers per second numpy unpacks from Q4/Q8 blocks (rough, measured on this PC class)


# ============================================================== architectures
#
# One generic decoder (Model) covers most families; each family only says what differs from it. The rules
# follow llama.cpp's graph for that architecture (src/models/*.cpp), and every family is checked against
# llama.cpp by test_trace_arch.py on a small synthetic model.

# ---- stopping a long task: the app sets the flag of the thread running it; long loops call check_stop()
import threading as _threading
_JOB = _threading.local()


class Stopped(RuntimeError):
    pass


def set_stop_flag(event):
    _JOB.cancel = event


def check_stop():
    ev = getattr(_JOB, "cancel", None)
    if ev is not None and ev.is_set():
        raise Stopped("Stopped")


class State:
    def __init__(self, n_layer):
        self.pos = 0
        self.L = [dict() for _ in range(n_layer)]


class Recorder:
    """Collects per-position arrays during a forward pass."""
    def __init__(self):
        self.cols = {}

    def add(self, key, arr):
        self.cols.setdefault(key, []).append(arr)


class NullRecorder(Recorder):
    """Keeps nothing: for re-runs whose activations nobody reads (also skips sorting the attention weights)."""
    null = True

    def add(self, key, arr):
        pass


def _per(v, L, dflt=None):
    """A hyperparameter that may be one value or a per-layer list."""
    if isinstance(v, list):
        return v[L] if L < len(v) else dflt
    return dflt if v is None else v


def _layernorm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    y = xc * (1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps))
    if w is not None:
        y = y * w
    return y + b if b is not None else y


def _gelu_exact(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def _gelu(x):
    """GELU (tanh approximation) exactly as llama.cpp's CPU computes it: through a 16-bit lookup table
    (input rounded to float16, result stored as float16), 0 below -10 and x above 10."""
    x = np.asarray(x, np.float32)
    y = _gelu_exact(x.astype(np.float16).astype(np.float32)).astype(np.float16).astype(np.float32)
    return np.where(x <= -10.0, np.float32(0), np.where(x >= 10.0, x, y)).astype(np.float32)


ACTS = {"silu": _silu, "gelu": _gelu, "relu": lambda x: np.maximum(x, 0), "relu2": lambda x: np.square(np.maximum(x, 0)),
        "relu2_16": lambda x: np.square(np.maximum(16.0 * np.tanh(x / 16.0), 0))}   # NemoChonk: ReLU softly capped at 16


class Model:
    """Generic decoder-only transformer, as llama.cpp builds it:
        x = embed(tokens) * embedding_scale
        for each layer:  h = norm(x);  a = mixer(h);  a = post_norm(a);  x = x + a * residual_scale
                         h = norm(x);  m = ffn(h);    m = post_norm(m);  x = x + m * residual_scale
        logits = (norm(x) @ output.T) / logit_scale  (optionally soft-capped)
    Tensors that exist switch features on (biases, q/k norms, post-norms, fused qkv / gate-up, rope factors)."""
    rope_style = "norm"            # "norm": adjacent pairs (LLaMA); "neox": first and second half (Qwen, Gemma, Phi-3…)
    act = "silu"
    norm_kind = "rms"              # "rms" or "layer" (LayerNorm with mean)
    qk_norm_kind = "rms"
    emb_scale_sqrt = False         # Gemma multiplies embeddings by sqrt(n_embd)
    parallel = False               # attention and MLP read the same normed input (Command-R, Falcon, GPT-J…)

    def __init__(self, T, meta, arch):
        self.T, self.meta, self.name = T, meta, arch
        g = self.g = lambda k, dflt=None: meta.get(f"{arch}.{k}", dflt)
        self.n_layer = int(g("block_count"))
        self.D = int(g("embedding_length"))
        self.eps = float(g("attention.layer_norm_rms_epsilon") or g("attention.layer_norm_epsilon") or 1e-6)
        self.n_head_l = [int(_per(g("attention.head_count"), L, 0)) for L in range(self.n_layer)]
        self.n_head = max(self.n_head_l)
        self.n_kv_l = [int(_per(g("attention.head_count_kv"), L, self.n_head_l[L])) for L in range(self.n_layer)]
        self.hd = int(g("attention.key_length") or self.D // max(1, self.n_head))
        self.vd = int(g("attention.value_length") or self.hd)
        self.n_rot = int(g("rope.dimension_count") or self.hd)
        self.base = float(g("rope.freq_base") or 10000.0)
        self.base_swa = float(g("rope.freq_base_swa") or self.base)
        self.rope_pos_scale = 1.0
        self.yarn = None
        if g("rope.scaling.type") == "linear" and g("rope.scaling.factor"):
            self.rope_pos_scale = 1.0 / float(g("rope.scaling.factor"))
        if g("rope.scaling.type") == "yarn" and g("rope.scaling.factor"):
            # YaRN (long-context rope): low-frequency dims are interpolated, high-frequency ones kept (ggml rope_yarn)
            self.yarn = {"freq_scale": 1.0 / float(g("rope.scaling.factor")),
                         "n_ctx_orig": int(g("rope.scaling.original_context_length") or g("context_length") or 4096),
                         "beta_fast": float(g("rope.scaling.yarn_beta_fast") or 32.0),
                         "beta_slow": float(g("rope.scaling.yarn_beta_slow") or 1.0),
                         "ext_factor": float(g("rope.scaling.yarn_ext_factor") or 1.0),
                         "attn_factor": float(g("rope.scaling.attn_factor") or 1.0)}
        self.freq_factors = T.get("rope_freqs.weight")
        self.attn_scale = float(g("attention.scale") or 0) or 1.0 / math.sqrt(self.hd)
        self.softcap_attn = float(g("attn_logit_softcapping") or 0)
        self.softcap_final = float(g("final_logit_softcapping") or 0)
        self.emb_scale = float(g("embedding_scale") or 0) or (math.sqrt(self.D) if self.emb_scale_sqrt else 1.0)
        self.res_scale = float(g("residual_scale") or 0) or 1.0
        self.logit_scale = float(g("logit_scale") or 0) or 1.0
        self.swa = int(g("attention.sliding_window") or 0)
        self.swa_l = self._swa_layers()
        self.ff = int(_per(g("feed_forward_length"), 0, 0) or 0)
        def _maybe_lazy_2d(nm):
            if isinstance(T, LazyWeights) and nm in T.shapes:
                sh = T.shapes[nm]
                if len(sh) == 2 and int(sh[0]) * int(sh[1]) * 4 > max(64 * 1024 * 1024, int(T.budget // 2)):
                    return LazyRowMatrix(T, nm)
            return T[nm]

        self.E = _maybe_lazy_2d("token_embd.weight")
        self.U = _maybe_lazy_2d("output.weight") if "output.weight" in T else self.E
        self.out_norm, self.out_norm_b = T.get("output_norm.weight"), T.get("output_norm.bias")
        self.out_bias = T.get("output.bias")

    # ---- per-layer facts
    def _swa_layers(self):
        pat = self.g("attention.sliding_window_pattern")
        if isinstance(pat, list):
            return [bool(x) for x in pat] + [False] * (self.n_layer - len(pat))
        return [False] * self.n_layer

    def tensor_name(self, L, part):
        return f"blk.{L}.{part}"

    def w(self, L, part):
        return self.T.get(self.tensor_name(L, part))

    def is_attention(self, L):
        return self.w(L, "attn_q.weight") is not None or self.w(L, "attn_qkv.weight") is not None

    def kinds(self):
        return [("sliding attention" if self.swa_l[L] else "attention") if self.is_attention(L) else "other"
                for L in range(self.n_layer)]

    def n_heads(self, L):
        return self.n_head_l[L]

    def head_dim(self, L):
        return self.vd

    def out_proj(self, L):
        return self.w(L, "attn_output.weight")

    def rope_base(self, L):
        return self.base_swa if self.swa_l[L] else self.base

    def uses_rope(self, L):
        return True

    # ---- building blocks
    def norm(self, x, name_or_w, b=None):
        w = self.T.get(name_or_w) if isinstance(name_or_w, str) else name_or_w
        if isinstance(name_or_w, str) and b is None:
            b = self.T.get(name_or_w[:-len("weight")] + "bias") if name_or_w.endswith("weight") else None
        if self.norm_kind == "layer":
            return _layernorm(x, w, b, self.eps)
        y = _rms(x, w, self.eps)
        return y + b if b is not None else y

    def lin(self, x, L, name):
        """x @ W.T (+ bias) for blk.L.<name>.weight"""
        part = name + ".weight"
        y = self.dot_input(x, self.tensor_name(L, part)) @ self.w(L, part).T
        b = self.w(L, name + ".bias")
        return y + b if b is not None else y

    @property
    def cpu_dot(self):
        return bool(self.T.cpu_dot) if isinstance(self.T, LazyWeights) else bool(getattr(self, "_cpu_dot_flag", False))

    @cpu_dot.setter
    def cpu_dot(self, val):
        if isinstance(self.T, LazyWeights):
            self.T.cpu_dot = bool(val)
        else:
            self._cpu_dot_flag = bool(val)

    def dot_input(self, x, name):
        return self.T.dot_input(name, x) if isinstance(self.T, LazyWeights) else x

    def rope_dims(self, L):
        return self.n_rot

    def rope(self, x, pos, L):
        n_rot = self.rope_dims(L)
        if not self.uses_rope(L) or n_rot == 0:
            return x
        half = n_rot // 2
        inv = self.rope_base(L) ** (-np.arange(half, dtype=np.float64) * 2.0 / n_rot)
        ff = self.rope_factors(L)
        if ff is not None:
            inv = inv / ff[:half].astype(np.float64)
        y = self.yarn if self.uses_yarn(L) else None
        if y:
            ext = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]               # theta_extrap
            fs = y["freq_scale"]
            corr = lambda beta: n_rot * math.log(y["n_ctx_orig"] / (beta * 2 * math.pi)) / (2 * math.log(self.rope_base(L)))
            lo, hi = max(0.0, math.floor(corr(y["beta_fast"]))), min(n_rot - 1.0, math.ceil(corr(y["beta_slow"])))
            ramp = (1 - np.clip((np.arange(half) - lo) / max(0.001, hi - lo), 0, 1)) * y["ext_factor"]
            ang = ext * fs * (1 - ramp) + ext * ramp
            msc = self.yarn_attn_factor(L) * ((1.0 + 0.1 * math.log(1.0 / fs)) if y["ext_factor"] else 1.0)
        else:
            ang = (np.asarray(pos, dtype=np.float64) * self.rope_scale(L))[:, None] * inv[None, :]
            msc = 1.0
        cos = (np.cos(ang) * msc).astype(np.float32)[:, None, :]
        sin = (np.sin(ang) * msc).astype(np.float32)[:, None, :]
        out = x.copy()
        if self.rope_style == "neox":
            a, b = x[..., :half], x[..., half:n_rot]
            out[..., :half], out[..., half:n_rot] = a * cos - b * sin, b * cos + a * sin
        else:
            a, b = x[..., 0:n_rot:2], x[..., 1:n_rot:2]
            out[..., 0:n_rot:2], out[..., 1:n_rot:2] = a * cos - b * sin, b * cos + a * sin
        return out

    def rope_factors(self, L):
        return self.freq_factors

    def rope_scale(self, L):
        return self.rope_pos_scale

    def uses_yarn(self, L):
        return self.yarn is not None

    def yarn_attn_factor(self, L):
        return self.yarn["attn_factor"]

    def qkv(self, L, h):
        n, H, KV, hd, vd = h.shape[0], self.n_head_l[L], self.n_kv_l[L], self.hd, self.vd
        if self.w(L, "attn_qkv.weight") is not None:
            y = self.lin(h, L, "attn_qkv")
            q, k, v = y[:, :H * hd], y[:, H * hd:H * hd + KV * hd], y[:, H * hd + KV * hd:]
        else:
            q, k, v = self.lin(h, L, "attn_q"), self.lin(h, L, "attn_k"), self.lin(h, L, "attn_v")
        qn, kn = self.w(L, "attn_q_norm.weight"), self.w(L, "attn_k_norm.weight")
        # each norm is applied once: with a single head "all heads at once" and "per head" have the same size
        q_whole = qn is not None and qn.ndim == 1 and qn.shape[0] == H * hd
        k_whole = kn is not None and kn.ndim == 1 and kn.shape[0] == KV * hd
        if q_whole:                                                  # norm over all heads at once (OLMo 2, OLMoE)
            q = self._qk_norm(q, qn, self.w(L, "attn_q_norm.bias"))
        if k_whole:
            k = self._qk_norm(k, kn, self.w(L, "attn_k_norm.bias"))
        q, k, v = q.reshape(n, H, hd), k.reshape(n, KV, hd), v.reshape(n, KV, vd)
        if not q_whole and qn is not None and qn.shape[-1] == hd:    # per-head norm (Qwen3, Gemma 3; 2D = own weights per head, Command-R+)
            q = self._qk_norm(q, qn, self.w(L, "attn_q_norm.bias"))
        if not k_whole and kn is not None and kn.shape[-1] == hd:
            k = self._qk_norm(k, kn, self.w(L, "attn_k_norm.bias"))
        return q, k, v, None

    def _qk_norm(self, x, w, b):
        return _layernorm(x, w, b, self.eps) if self.qk_norm_kind == "layer" else _rms(x, w, self.eps)

    def attend(self, L, q, k, v, pos, st, rec):
        """Causal (optionally sliding-window, soft-capped) attention with a KV cache. q [n,H,d], k/v [n,KV,d]."""
        S = st.L[L]
        S["K"] = k if "K" not in S else np.concatenate([S["K"], k])
        S["V"] = v if "V" not in S else np.concatenate([S["V"], v])
        S["P"] = np.asarray(pos) if "P" not in S else np.concatenate([S["P"], pos])
        H, KV = q.shape[1], k.shape[1]
        r = H // KV
        Kr, Vr = np.repeat(S["K"], r, axis=1), np.repeat(S["V"], r, axis=1)
        s = np.matmul(q.transpose(1, 0, 2), Kr.transpose(1, 2, 0)) * np.float32(self.attn_scale)    # [H, n, t]
        if self.softcap_attn:
            c = np.float32(self.softcap_attn)
            s = np.tanh(s / c) * c
        kp, qp = S["P"][None, :], np.asarray(pos)[:, None]
        mask = kp > qp
        if self.swa_l[L] and self.swa:
            mask |= (qp - kp) >= self.swa
        em = self.extra_mask(L, qp, kp)
        if em is not None:
            mask |= em
        s = np.where(mask[None], -np.inf, s)
        sink = self.w(L, "attn_sinks.weight")
        if sink is not None:                                          # gpt-oss: a learned extra logit per head
            s = np.concatenate([s, np.broadcast_to(sink.reshape(H, 1, 1), (H, s.shape[1], 1))], -1)
            p = _softmax_rows(s)[..., :-1]
        else:
            p = _softmax_rows(s)
        o = np.matmul(p, Vr.transpose(1, 0, 2)).transpose(1, 0, 2)                                  # [n, H, vd]
        if not getattr(rec, "null", False):
            _record_attention(rec, L, p)
        return o.astype(np.float32)

    def attn_temp(self, L, pos):
        """Attention temperature tuning (Mistral 3, Llama 4 NoPE layers): queries × (1 + s·log(1 + floor((pos+1)/len))).
        Changes nothing until the position reaches temperature_length."""
        s, n = float(self.g("attention.temperature_scale") or 0), float(self.g("attention.temperature_length") or 0)
        if not s or not n or not self.uses_attn_temp(L):
            return None
        return (np.log(np.floor((np.asarray(pos, np.float64) + 1.0) / n) + 1.0) * s + 1.0).astype(np.float32)[:, None, None]

    def uses_attn_temp(self, L):
        return True

    def extra_mask(self, L, qp, kp):
        return None

    def attend_shared(self, L, q, pos, st, rec):
        """Attention of a layer without its own KV: queries against the source layer's cache (kv_source)."""
        S = st.L[self.kv_source(L)]
        H, KV = q.shape[1], S["K"].shape[1]
        r = H // KV
        Kr, Vr = np.repeat(S["K"], r, axis=1), np.repeat(S["V"], r, axis=1)
        s = np.matmul(q.transpose(1, 0, 2), Kr.transpose(1, 2, 0)) * np.float32(self.attn_scale)
        kp, qp = S["P"][None, :], np.asarray(pos)[:, None]
        mask = kp > qp
        if self.swa_l[L] and self.swa:
            mask |= (qp - kp) >= self.swa
        p = _softmax_rows(np.where(mask[None], -np.inf, s))
        if not getattr(rec, "null", False):
            _record_attention(rec, L, p)
        return np.matmul(p, Vr.transpose(1, 0, 2)).transpose(1, 0, 2).astype(np.float32)

    def table_rows(self, name, ids):
        """The rows of a lookup table for these token ids (in low-memory mode only those rows are unpacked)."""
        T = self.T
        if isinstance(T, LazyWeights) and name not in T.pinned:
            t = T.ot[name]
            data = t.data.reshape(_unpadded(t.data.shape))
            return T._decode(t, data[np.asarray(ids)]).reshape(len(ids), -1)
        return T[name][np.asarray(ids)]

    def per_layer_inputs(self, x0, ids, width):
        """Gemma's per-layer embeddings: each layer gets its own small vector, from a second lookup table plus a
        projection of the token's embedding."""
        n = len(ids)
        table = self.table_rows("per_layer_token_embd.weight", ids).reshape(n, -1, width) * np.float32(math.sqrt(width))
        proj = self.dot_input(x0, "per_layer_model_proj.weight") @ self.T["per_layer_model_proj.weight"].T * np.float32(1.0 / math.sqrt(self.D))
        proj = _rms(proj.reshape(n, -1, width), self.T["per_layer_proj_norm.weight"], self.eps)
        return ((proj + table) * np.float32(1.0 / math.sqrt(2.0))).astype(np.float32)

    def mixer(self, L, h, pos, st, rec):
        q, k, v, gate = self.qkv(L, h)
        q, k = self.rope(q, pos, L), self.rope(k, pos, L)
        t = self.attn_temp(L, pos)
        if t is not None:
            q = q * t
        o = self.attend(L, q, k, v, pos, st, rec)
        if gate is not None:
            o = o * gate
        n = h.shape[0]
        return self.lin(o.reshape(n, -1), L, "attn_output"), o

    def ffn(self, L, h, rec=None):
        """Returns (neuron activations, output) of the layer's MLP: dense, mixture of experts, or none (Mamba)."""
        if self.is_moe(L):
            return self.moe(L, h, rec)
        if self.w(L, "ffn_up.weight") is None:
            return np.zeros((h.shape[0], 1), np.float32), np.zeros_like(h)
        return self.dense_ffn(L, h)

    def dense_ffn(self, L, h, sfx=""):
        """Gated (SwiGLU / GeGLU), fused gate+up (Phi-3), or plain MLP. sfx='_shexp' for a shared expert."""
        f = ACTS[self.act]
        up = self.lin(h, L, "ffn_up" + sfx)
        if self.w(L, f"ffn_gate{sfx}.weight") is not None:
            act = f(self.lin(h, L, "ffn_gate" + sfx)) * up
        elif self.w(L, f"ffn_down{sfx}.weight").shape[1] * 2 == up.shape[1]:   # fused [gate; up]
            half = up.shape[1] // 2
            act = f(up[:, :half]) * up[:, half:]
        else:
            act = f(up)
        return act, self.lin(act, L, "ffn_down" + sfx)

    # ---- mixture of experts
    moe_gating = "softmax"          # how router scores become weights: softmax | sigmoid | softmax_weight (gpt-oss)
    moe_norm = False                # renormalize the chosen experts' weights to sum to 1
    moe_weight_before = False       # multiply the expert's input (not its output) by its weight (Llama 4)

    def is_moe(self, L):
        return self.w(L, "ffn_gate_inp.weight") is not None

    def moe_params(self):
        gf = self.g("expert_gating_func")
        gating = {1: "softmax", 2: "sigmoid", 3: "softmax_weight"}.get(gf, self.moe_gating)
        norm = self.g("expert_weights_norm")
        return gating, self.moe_norm if norm is None else bool(norm), float(self.g("expert_weights_scale") or 0) or 1.0

    bias_on_logits = False          # the selection bias (exp_probs_b) is added to the router's logits, not its weights

    def shared_input(self, L, h):
        return h

    def router_logits(self, L, h):
        return self.lin(h, L, "ffn_gate_inp")

    def moe(self, L, h, rec):
        """Router → top-k experts → weighted sum of their MLPs (+ shared expert). Activations returned are the
        chosen experts' neurons, slot by slot (slot 0 = highest weight), then the shared expert's."""
        f = ACTS[self.act]
        n = h.shape[0]
        k = int(_per(self.g("expert_used_count"), L) or 2)
        gating, norm, scale = self.moe_params()
        logits = self.router_logits(L, h)                                     # [n, E]
        if gating == "sigmoid":
            probs = _sigmoid(logits)
        elif gating == "softmax":
            probs = _softmax_rows(logits)
        else:
            probs = logits
        if self.w(L, "exp_probs_b.bias") is not None:
            sel = (logits if self.bias_on_logits else probs) + self.w(L, "exp_probs_b.bias")
        elif gating == "sigmoid":
            sel = logits            # same order as the sigmoid, but no float32 ties where the sigmoid saturates at 1.0
        else:
            sel = probs
        sel = self.limit_groups(sel, k)
        idx = np.argsort(-sel, axis=-1, kind="stable")[:, :k]
        wts = np.take_along_axis(probs, idx, -1)
        if gating == "softmax_weight":
            wts = _softmax_rows(np.take_along_axis(logits, idx, -1))
        if norm:
            wts = wts / wts.sum(-1, keepdims=True)
        wts = (wts * np.float32(scale)).astype(np.float32)
        G, U, Dn = self.w(L, "ffn_gate_exps.weight"), self.w(L, "ffn_up_exps.weight"), self.w(L, "ffn_down_exps.weight")
        bG, bU, bD = self.w(L, "ffn_gate_exps.bias"), self.w(L, "ffn_up_exps.bias"), self.w(L, "ffn_down_exps.bias")
        fused = self.w(L, "ffn_gate_up_exps.weight")          # one matrix per expert: gate rows, then up rows
        ffe = U.shape[1] if fused is None else fused.shape[1] // 2
        acts = np.zeros((n, k, ffe), np.float32)
        latent = self.w(L, "ffn_latent_down.weight")          # experts may work on a narrower copy of the vector
        inp = h if latent is None else self.dot_input(h, self.tensor_name(L, "ffn_latent_down.weight")) @ latent.T
        out = np.zeros((n, self.D if latent is None else latent.shape[0]), np.float32)
        for e in np.unique(idx):
            rows, slots = np.nonzero(idx == e)
            x = inp[rows]
            if self.moe_weight_before:                                       # Llama 4: weight scales the expert's input
                x = x * wts[rows, slots][:, None]
            if fused is None:
                Ge, Ue = None if G is None else G[e], U[e]
            else:
                both = fused[e]
                Ge, Ue = both[:ffe], both[ffe:]
            up = self.tensor_name(L, "ffn_up_exps.weight" if fused is None else "ffn_gate_up_exps.weight")
            gate = self.tensor_name(L, "ffn_gate_exps.weight") if fused is None else up
            u = self.dot_input(x, up) @ Ue.T + (bU[e] if bU is not None else 0)
            if Ge is not None:
                a = self.expert_act(self.dot_input(x, gate) @ Ge.T + (bG[e] if bG is not None else 0), u)
            else:
                a = f(u)
            acts[rows, slots] = a
            y = self.dot_input(a, self.tensor_name(L, "ffn_down_exps.weight")) @ Dn[e].T + (bD[e] if bD is not None else 0)
            out[rows] += y if self.moe_weight_before else wts[rows, slots][:, None] * y
        if latent is not None:
            routed = self.w(L, "ffn_routed_norm.weight")
            if routed is not None:
                out = _rms(out, routed, self.eps)
            out = self.dot_input(out, self.tensor_name(L, "ffn_latent_up.weight")) @ self.w(L, "ffn_latent_up.weight").T
        act = acts.reshape(n, k * ffe)
        sg = np.ones(n, np.float32)
        if self.w(L, "ffn_up_shexp.weight") is not None:
            sa, so = self.dense_ffn(L, self.shared_input(L, h), "_shexp")
            gi = self.w(L, "ffn_gate_inp_shexp.weight")
            if gi is not None:                                                # Qwen2-MoE: a sigmoid gate on the shared expert
                sg = _sigmoid(self.dot_input(h, self.tensor_name(L, "ffn_gate_inp_shexp.weight")) @ gi.reshape(-1)).astype(np.float32)
            out += sg[:, None] * so
            act = np.concatenate([act, sa], 1)
        if rec is not None:
            rec.add(f"moe{L}_ids", idx.astype(np.int32))
            rec.add(f"moe{L}_w", wts)
            rec.add(f"moe{L}_sg", sg)
            rec.add(f"moe{L}_router", probs.astype(np.float16) if gating != "softmax_weight" else _softmax_rows(logits).astype(np.float16))
        return act, out

    def expert_act(self, gate, up):
        return ACTS[self.act](gate) * up

    def limit_groups(self, sel, k):
        """Group-limited routing (DeepSeek V3, Kimi K2): experts are split into groups, each group is scored by the
        sum of its 2 best experts, and only the best `expert_group_used_count` groups may be chosen."""
        G, used = int(self.g("expert_group_count") or 0), int(self.g("expert_group_used_count") or 0)
        if G <= 1 or not used or used >= G:
            return sel
        n, E = sel.shape
        grp = sel.reshape(n, G, E // G)
        score = np.sort(grp, -1)[..., -2:].sum(-1)                              # [n, G]
        keep = np.argsort(-score, -1, kind="stable")[:, :used]
        mask = np.ones((n, G), bool)
        np.put_along_axis(mask, keep, False, -1)
        return np.where(np.repeat(mask, E // G, axis=1), -np.inf, sel)

    def moe_layout(self):
        """Per MoE layer: experts, experts per token, neurons per expert, shared-expert neurons (for the UI's links)."""
        out = {}
        for L in range(self.n_layer):
            if self.is_moe(L):
                fused = self.w(L, "ffn_gate_up_exps.weight")
                U, ds = self.w(L, "ffn_up_exps.weight") if fused is None else fused, self.w(L, "ffn_down_shexp.weight")
                out[L] = {"E": int(U.shape[0]), "k": int(_per(self.g("expert_used_count"), L) or 2),
                          "ffe": int(U.shape[1]) // (1 if fused is None else 2),
                          "ffs": int(ds.shape[1]) if ds is not None else 0, "D": self.D, "fused": fused is not None}
        return out

    # ---- the layer stack
    def pre_ffn_norm(self, L):
        for nm in ("ffn_norm.weight", "post_attention_norm.weight"):
            if self.w(L, nm) is not None:
                return f"blk.{L}.{nm}"
        return None

    def post_norm_names(self, L):
        """(norm applied to the mixer's output, norm applied to the MLP's output) or None."""
        has = lambda nm: self.w(L, nm) is not None
        sandwich = has("ffn_norm.weight") and has("post_attention_norm.weight")
        no_pre = not has("attn_norm.weight") and has("post_attention_norm.weight")
        pa = f"blk.{L}.post_attention_norm.weight" if (sandwich or no_pre) else None   # Gemma 2/3, OLMo 2, LFM
        pf = f"blk.{L}.post_ffw_norm.weight" if has("post_ffw_norm.weight") else None
        return pa, pf

    def _post(self, y, name):
        """Apply an output norm; also return the divisor it used (so attribution can stay exact)."""
        if not name:
            return y, np.ones(y.shape[0], np.float32)
        return self.norm(y, name), self.final_scale(y)

    def block(self, L, x, pos, st, rec):
        """One layer. Returns (x, neuron activations, head outputs, mixer output added, MLP output added,
        mixer post-norm divisor, MLP post-norm divisor)."""
        an = f"blk.{L}.attn_norm.weight"
        h = self.norm(x, an) if an in self.T else x
        a, hv = self.mixer(L, h, pos, st, rec)
        pa, pf = self.post_norm_names(L)
        a, a_div = self._post(a, pa)
        rs = np.float32(self.res_scale)
        if self.parallel:
            act, m = self.ffn(L, h, rec)
            m, m_div = self._post(m, pf)
            return x + (a + m) * rs, act, hv, a * rs, m * rs, a_div, m_div
        x = x + a * rs
        if pa and self.w(L, "ffn_norm.weight") is not None:
            fn = f"blk.{L}.ffn_norm.weight"
        elif self.w(L, "attn_norm.weight") is None:
            fn = None                                                  # OLMo 2: no pre-norms at all
        else:
            fn = self.pre_ffn_norm(L)
        h2 = self.norm(x, fn) if fn else x
        act, m = self.ffn(L, h2, rec)
        m, m_div = self._post(m, pf)
        return x + m * rs, act, hv, a * rs, m * rs, a_div, m_div

    def embed(self, ids):
        x = self.E[np.asarray(ids)].astype(np.float32)
        return x * np.float32(self.emb_scale) if self.emb_scale != 1.0 else x

    def final(self, x):
        if self.out_norm is None:
            return x
        if self.norm_kind == "layer":
            return _layernorm(x, self.out_norm, self.out_norm_b, self.eps)
        return _rms(x, self.out_norm, self.eps)

    def final_scale(self, x):
        """The divisor the final norm applies (for attribution): RMS, or the std for LayerNorm."""
        if self.norm_kind == "layer":
            xc = x - x.mean(-1, keepdims=True)
            return np.sqrt(np.mean(xc * xc, axis=-1) + self.eps)
        return np.sqrt(np.mean(x * x, axis=-1) + self.eps)

    def logits(self, xf):
        name = "output.weight" if "output.weight" in self.T else "token_embd.weight"
        if isinstance(self.U, LazyRowMatrix):
            y = self.U.matmul_t(xf, dot_fn=self.dot_input, tile_rows=4096)
        else:
            y = self.dot_input(xf, name) @ self.U.T
        if self.out_bias is not None:
            y = y + self.out_bias
        if self.logit_scale != 1.0:
            y = y / np.float32(self.logit_scale)
        if self.softcap_final:
            c = np.float32(self.softcap_final)
            y = np.tanh(y / c) * c
        return y

    def logit_direction(self, target, scale):
        """d such that (a part's vector) · d = its direct contribution to the target's score, before soft-capping."""
        w = self.out_norm if self.out_norm is not None else 1.0
        d = self.U[target] * w / float(scale) / self.logit_scale
        if self.norm_kind == "layer":
            d = d - d.mean()                                          # LayerNorm subtracts the mean first
        return d.astype(np.float32)

    # ---- attribution hooks: how a layer's outputs reach the final score (see attribute())
    embed_factor = 1.0
    attribution_exact = True        # False where layer pushes can't add up exactly (Gemma 3n's merged streams)

    def mlp_down(self, L):
        return self.w(L, "ffn_down.weight")

    def mlp_direction(self, L, dm, A, pos):
        return dm

    def mixer_direction(self, L, da, A, pos):
        return da

    def head_layout(self, L):
        if not self.is_attention(L):
            return {}
        H, KV, hd, vd = self.n_head_l[L], self.n_kv_l[L], self.hd, self.vd
        r = max(1, H // max(1, KV))
        if self.w(L, "attn_qkv.weight") is not None:
            nm = f"blk.{L}.attn_qkv.weight"
            reads = [[nm, "rows", hd, 1, "query", 0], [nm, "rows", hd, r, "key", H * hd], [nm, "rows", vd, r, "value", H * hd + KV * hd]]
        else:
            reads = [[f"blk.{L}.attn_q.weight", "rows", hd, 1, "query"], [f"blk.{L}.attn_k.weight", "rows", hd, r, f"key (shared by {r})"],
                     [f"blk.{L}.attn_v.weight", "rows", vd, r, f"value (shared by {r})"]]
        return {"kind": "attention", "out": f"blk.{L}.attn_output.weight", "out_cols": vd, "reads": reads}

    def forward(self, ids, st, rec):
        x = self.embed(ids)
        n = len(ids)
        pos = np.arange(st.pos, st.pos + n)
        resid = [x.astype(np.float16)]
        acts, heads, a_norm, m_norm, a_vec, m_vec, a_div, m_div = [], [], [], [], [], [], [], []
        for L in range(self.n_layer):
            if getattr(rec, "layer_start", None):
                rec.layer_start(L)
            x, act, hv, a_out, m_out, ad, md = self.block(L, x, pos, st, rec)
            if getattr(rec, "layer_done", None):
                rec.layer_done(L)
            check_stop()
            x = x.astype(np.float32, copy=False)
            assert x.dtype == np.float32, f"layer {L} produced {x.dtype}"
            resid.append(x.astype(np.float16))
            acts.append(act.astype(np.float16))
            heads.append(hv.reshape(n, -1).astype(np.float16))
            a_norm.append(np.linalg.norm(a_out, axis=-1))
            m_norm.append(np.linalg.norm(m_out, axis=-1))
            a_vec.append(a_out.astype(np.float16))
            m_vec.append(m_out.astype(np.float16))
            a_div.append(ad)
            m_div.append(md)
        st.pos += n
        rec.add("resid", np.stack(resid, 1))
        rec.add("a_vec", np.stack(a_vec, 1))                          # what each layer's mixer added   [n, L, D]
        rec.add("m_vec", np.stack(m_vec, 1))                          # what each layer's MLP added
        rec.add("a_div", np.stack(a_div, 1).astype(np.float32))       # post-norm divisors (1 = no post-norm)
        rec.add("m_div", np.stack(m_div, 1).astype(np.float32))
        aw = max(a.shape[1] for a in acts)
        rec.add("act", np.stack([np.pad(a, ((0, 0), (0, aw - a.shape[1]))) for a in acts], 1))
        hw = max(h.shape[1] for h in heads)
        rec.add("heads", np.stack([np.pad(h, ((0, 0), (0, hw - h.shape[1]))) for h in heads], 1))
        rec.add("attn_norm", np.stack(a_norm, 1).astype(np.float32))
        rec.add("mlp_norm", np.stack(m_norm, 1).astype(np.float32))
        rec.add("final_rms", self.final_scale(x).astype(np.float32))
        return self.final(x)


# ---------------------------------------------------------------- families (only what differs)

class Llama(Model):
    """LLaMA 1/2/3/3.x, Mistral, Yi, DeepSeek-R1-Distill-Llama, SmolLM 1/2… (rope: adjacent pairs).
    With experts in the file it is Mixtral: softmax router, top-k, weights renormalized."""
    moe_norm = True


class Mistral3(Llama):
    """Mistral 3 family (Ministral 3, Mistral Small 3.2+, Mistral Large 3 text): LLaMA layers with YaRN and
    attention temperature tuning on every layer: queries × (1 + s·log(1 + floor(pos / original_context))),
    s = attention.temperature_scale (as llama.cpp: only together with YaRN)."""

    def attn_temp(self, L, pos):
        s = float(self.g("attention.temperature_scale") or 0)
        if not s or not self.yarn:
            return None
        n = float(self.yarn["n_ctx_orig"])
        return (np.log(np.floor(np.asarray(pos, np.float64) / n) + 1.0) * s + 1.0).astype(np.float32)[:, None, None]


class Granite(Model):
    """IBM Granite 3.x: LLaMA plus embedding / residual / attention / logit multipliers (read from metadata).
    granitemoe: the same with a Mixtral-style mixture of experts."""
    moe_norm = True


class Qwen2(Model):
    """Qwen 2 / 2.5 (incl. DeepSeek-R1-Distill-Qwen), Qwen3 (per-head q/k norm), Phi-3/4 (fused qkv and gate+up).
    qwen2moe: softmax router without renormalizing, plus a shared expert behind a sigmoid gate."""
    rope_style = "neox"


class Qwen3Moe(Qwen2):
    """Qwen3-MoE (30B-A3B, 235B-A22B…): softmax router, top-k weights renormalized."""
    moe_norm = True


class Qwen3VL(Qwen2):
    """Text-only Qwen3-VL. All three positional axes agree on text tokens, so
    interleaved M-RoPE reduces to the ordinary split-half rotary embedding.
    The image encoder and its DeepStack injections require the vision runtime.
    """


class OLMoE(Model):
    """OLMoE: q/k norm over all heads, softmax router without renormalizing, NEOX rope."""
    rope_style = "neox"


class Phi3(Qwen2):
    """Phi-3 / 3.5 / 4. Its sliding window (2047 tokens or more in real models) is not applied: shorter chats
    are unaffected, and llama.cpp's own window for Phi-3 does not behave like a plain window in tests."""

    def rope_factors(self, L):
        return self.T.get("rope_factors_short.weight", self.freq_factors)


class Gemma(Model):
    """Gemma 1: embeddings × sqrt(n_embd), GeGLU MLP, NEOX rope, tied output."""
    rope_style, act, emb_scale_sqrt = "neox", "gelu", True


class Gemma2(Gemma):
    """Gemma 2: norms before AND after attention and MLP, soft-capped attention and final scores, sliding window
    on every other layer (even layers)."""
    big_layers = 46                                                   # the 27B uses n_embd/n_head for the query scale

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        if self.n_layer == self.big_layers:
            self.attn_scale = 1.0 / math.sqrt(self.D / self.n_head)

    def _swa_layers(self):
        return [bool(self.swa) and L % 2 == 0 for L in range(self.n_layer)]


class Gemma3(Gemma2):
    """Gemma 3: Gemma 2 without soft-capping, plus q/k norm; 5 sliding-window layers per global layer. Sliding
    layers use rope base 10000 without scaling; global layers use the file's base and (linear) scaling."""
    big_layers = 62

    def _swa_layers(self):
        return [bool(self.swa) and L % 6 < 5 for L in range(self.n_layer)]

    def rope_base(self, L):
        return 10000.0 if self.swa_l[L] else self.base

    def rope_scale(self, L):
        return 1.0 if self.swa_l[L] else self.rope_pos_scale


class CommandR(Model):
    """Cohere Command-R / R+: LayerNorm (no bias), attention and MLP in parallel from the same norm,
    scores multiplied by logit_scale, per-head LayerNorm on q/k in R+."""
    norm_kind = qk_norm_kind = "layer"
    parallel = True

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        self.logit_scale = 1.0 / (float(self.g("logit_scale") or 1.0))   # multiplies (Granite divides)


class StarCoder2(Model):
    """StarCoder 2: LayerNorm with bias, biases everywhere, plain (not gated) GELU MLP, NEOX rope."""
    norm_kind, act, rope_style = "layer", "gelu", "neox"


class Olmo2(Model):
    """OLMo 2: no norms before attention / MLP, RMS norms after them, q/k norm over all heads at once, NEOX rope."""
    rope_style = "neox"


class DeepSeek2(Model):
    """DeepSeek V2 / V2.5 / V3 / R1, Kimi K2 (and other models built on them).
    Multi-head latent attention: keys and values come from a small shared latent vector c (kv_lora_rank wide) that
    each head expands with its own matrices (attn_k_b / attn_v_b, or the older fused attn_kv_b); only the last
    `rope.dimension_count` dims of each query/key are rotated, and that rotated key part is shared by all heads.
    Queries may go through a low-rank pair (attn_q_a → norm → attn_q_b). The first layers are dense; the rest are
    MoE with shared experts, a softmax (V2) or sigmoid + bias (V3) router, optional group-limited routing."""

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        self.kv_lora = int(g("attention.kv_lora_rank"))
        kmla, vmla = g("attention.key_length_mla"), g("attention.value_length_mla")
        if kmla and vmla:                     # newer GGUFs: key/value_length describe the latent, *_mla the heads
            self.hd, self.vd = int(kmla), int(vmla)
        self.nope = self.hd - self.n_rot
        self.n_kv_l = list(self.n_head_l)     # after expanding the latent, every head has its own key and value
        fs = self.yarn["freq_scale"] if self.yarn else 1.0
        mscale = 1.0 + float(g("rope.scaling.yarn_log_multiplier") or 0.0) * math.log(1.0 / fs)
        self.attn_scale = mscale * mscale / math.sqrt(self.hd)

    def yarn_attn_factor(self, L):            # rope's own YaRN magnitude scaling is cancelled; it's in attn_scale
        return 1.0 / (1.0 + 0.1 * math.log(1.0 / self.yarn["freq_scale"]))

    def mixer(self, L, h, pos, st, rec):
        n, H, R = h.shape[0], self.n_head_l[L], self.n_rot
        if self.w(L, "attn_q_a.weight") is not None:
            q = self.lin(_rms(self.lin(h, L, "attn_q_a"), self.w(L, "attn_q_a_norm.weight"), self.eps), L, "attn_q_b")
        else:
            q = self.lin(h, L, "attn_q")
        q = q.reshape(n, H, self.hd)
        kva = self.lin(h, L, "attn_kv_a_mqa")
        c, k_pe = kva[:, :self.kv_lora], kva[:, self.kv_lora:].reshape(n, 1, R)
        c = _rms(c, self.w(L, "attn_kv_a_norm.weight"), self.eps)
        if self.w(L, "attn_k_b.weight") is not None:
            k_nope = np.einsum("nc,hcd->nhd", c, self.w(L, "attn_k_b.weight"))     # attn_k_b: [heads, latent, nope]
            v = np.einsum("nc,hvc->nhv", c, self.w(L, "attn_v_b.weight"))
        else:
            kv = (self.dot_input(c, self.tensor_name(L, "attn_kv_b.weight")) @ self.w(L, "attn_kv_b.weight").T).reshape(n, H, self.nope + self.vd)
            k_nope, v = kv[..., :self.nope], kv[..., self.nope:]
        q_pe, k_pe = self.rope(q[..., self.nope:], pos, L), self.rope(k_pe, pos, L)
        q = np.concatenate([q[..., :self.nope], q_pe], -1).astype(np.float32)
        k = np.concatenate([k_nope, np.broadcast_to(k_pe, (n, H, R))], -1).astype(np.float32)
        o = self.attend(L, q, k, np.ascontiguousarray(v, dtype=np.float32), pos, st, rec)
        return self.lin(o.reshape(n, -1), L, "attn_output"), o

    def head_layout(self, L):
        H, hd, vd = self.n_head_l[L], self.hd, self.vd
        q = [f"blk.{L}.attn_q_b.weight" if self.w(L, "attn_q_b.weight") is not None else f"blk.{L}.attn_q.weight", "rows", hd, 1, "query"]
        if self.w(L, "attn_k_b.weight") is not None:
            kb, vb = self.w(L, "attn_k_b.weight"), self.w(L, "attn_v_b.weight")
            reads = [q, [f"blk.{L}.attn_k_b.weight", "rows", kb.shape[1], 1, "key from latent (head's rows)"],
                     [f"blk.{L}.attn_v_b.weight", "rows", vb.shape[1], 1, "value from latent"]]
        else:
            reads = [q, [f"blk.{L}.attn_kv_b.weight", "rows", self.nope + vd, 1, "key + value from latent"]]
        return {"kind": "latent attention", "out": f"blk.{L}.attn_output.weight", "out_cols": vd, "reads": reads}

    def kinds(self):
        return ["latent attention" for _ in range(self.n_layer)]


class GptOss(Model):
    """OpenAI gpt-oss 20B / 120B: attention with a learned 'sink' per head, sliding window on even layers, YaRN,
    biases on attention, router and experts; softmax over the chosen experts only; clamped SwiGLU
    (gate capped at 7, up clamped to ±7, out = gate·sigmoid(1.702·gate)·(up+1))."""
    rope_style = "neox"
    moe_gating = "softmax_weight"

    def _swa_layers(self):
        return [bool(self.swa) and L % 2 == 0 for L in range(self.n_layer)]

    def expert_act(self, gate, up):
        x = np.minimum(gate, np.float32(7.0))
        return x * _sigmoid(np.float32(1.702) * x) * (np.clip(up, -7.0, 7.0) + 1)


class Llama4(Model):
    """Llama 4 Scout / Maverick: every 4th layer has no rope (NoPE); the other layers RMS-normalize q and k (no
    weights) after rope (not Maverick). MoE layers: sigmoid router, top-1, the weight multiplies the expert's
    input; plus a shared expert. Checked against llama.cpp for chats up to 8192 tokens. Beyond that the rope
    layers attend only within 8192-token chunks and NoPE layers scale queries by 1 + 0.1·log(1 + floor((pos+1)/8192))
    (Meta's reference code); those two parts are not checked against llama.cpp."""
    moe_gating = "sigmoid"
    moe_weight_before = True
    CHUNK, TEMP_FLOOR, TEMP_SCALE, TEMP_OFFSET = 8192, 8192.0, 0.1, 1.0      # fixed in llama.cpp's llama4 loader

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        swa = self.g("attention.sliding_window")
        self.mobile = swa is not None and int(swa) == 0       # MobileLLM-style: no chunking, no temperature
        pat = self.g("attention.sliding_window_pattern")
        self.chunked = ([False] * self.n_layer if self.mobile else
                        [bool(x) for x in pat] if isinstance(pat, list) else [L % 4 < 3 for L in range(self.n_layer)])
        self.base_chunk = float(self.g("rope.freq_base_swa") or self.base)

    def uses_rope(self, L):
        step = self.n_layer if self.mobile else 4
        return (L + 1) % step != 0

    def rope_base(self, L):
        return self.base_chunk if self.chunked[L] else self.base

    def kinds(self):
        return [("chunked attention" if self.chunked[L] else "attention") + ("" if self.uses_rope(L) else " (no rope)")
                for L in range(self.n_layer)]

    def _swa_layers(self):
        return [False] * self.n_layer

    def attn_temp(self, L, pos):
        if self.mobile or self.uses_rope(L):
            return None
        p = np.asarray(pos, np.float64)
        return (np.log(np.floor((p + self.TEMP_OFFSET) / self.TEMP_FLOOR) + 1.0) * self.TEMP_SCALE + 1.0
                ).astype(np.float32)[:, None, None]

    def extra_mask(self, L, qp, kp):
        """Chunked layers: a token only sees earlier tokens of its own 8192-token chunk (llama.cpp's CHUNKED mask)."""
        return kp < (qp // self.CHUNK) * self.CHUNK if self.chunked[L] else None

    def use_kq_norm(self):
        return int(self.g("expert_count") or 0) != 128                # llama.cpp: off for Maverick (128 experts)

    def mixer(self, L, h, pos, st, rec):
        q, k, v, _ = self.qkv(L, h)
        if self.uses_rope(L):
            q, k = self.rope(q, pos, L), self.rope(k, pos, L)
            if self.use_kq_norm():                    # Llama 4's "L2Norm" divides by the RMS (mean of squares)
                q, k = _rms(q, None, self.eps), _rms(k, None, self.eps)
        else:
            t = self.attn_temp(L, pos)
            if t is not None:
                q = q * t
        o = self.attend(L, q.astype(np.float32), k.astype(np.float32), v, pos, st, rec)
        return self.lin(o.reshape(h.shape[0], -1), L, "attn_output"), o


class Glm4(Model):
    """GLM-4 (0414) / GLM-Z1: norms before and after attention and MLP, fused gate+up MLP, rope on part of each head.
    glm4moe (GLM-4.5 / 4.6 / Air): sigmoid router with bias, dense first layers, shared expert. Their extra
    'next-token prediction' layer at the end (nextn_predict_layers) is skipped, as llama.cpp does.
    Rope: adjacent pairs for GLM-4, NEOX halves for GLM-4.5 (checked against llama.cpp)."""

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        self.n_layer -= int(self.g("nextn_predict_layers") or 0)
        self.rope_style = "neox" if arch == "glm4moe" else "norm"


class Lfm(Model):
    """Liquid LFM2 / LFM2.5 / LFM3: most layers are a gated short convolution instead of attention
    (in_proj → B, C, x; y = C · causal_conv(B · x); out_proj), the rest are grouped-query attention with per-head
    q/k norm. LFM3 adds a sigmoid gate per head (attn_gate), norms after attention and MLP, sliding-window
    layers with their own rope base, and rope frequency factors."""
    rope_style = "neox"

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        self.l_cache = int(self.g("shortconv.l_cache") or 3)
        if self.out_norm is None:                                      # LFM2 stores its final norm as token_embd_norm
            self.out_norm = T.get("token_embd_norm.weight")

    def is_attention(self, L):
        return self.w(L, "attn_q.weight") is not None

    def rope_factors(self, L):
        return None if self.swa_l[L] else self.freq_factors        # LFM3: factors only on the global layers

    def kinds(self):
        return [("sliding attention" if self.swa_l[L] else "attention") if self.is_attention(L) else "short conv"
                for L in range(self.n_layer)]

    def n_heads(self, L):
        return self.n_head_l[L] if self.is_attention(L) else 1

    def head_dim(self, L):
        return self.vd if self.is_attention(L) else self.D

    def out_proj(self, L):
        return self.w(L, "attn_output.weight") if self.is_attention(L) else self.w(L, "shortconv.out_proj.weight")

    def head_layout(self, L):
        if self.is_attention(L):
            return super().head_layout(L)
        D = self.D
        return {"kind": "short conv", "out": f"blk.{L}.shortconv.out_proj.weight", "out_cols": D,
                "reads": [[f"blk.{L}.shortconv.in_proj.weight", "rows", D, 1, "B (input gate)", 0],
                          [f"blk.{L}.shortconv.in_proj.weight", "rows", D, 1, "C (output gate)", D],
                          [f"blk.{L}.shortconv.in_proj.weight", "rows", D, 1, "x (value)", 2 * D]]}

    def mixer(self, L, h, pos, st, rec):
        if not self.is_attention(L):
            return self.shortconv(L, h, st)
        q, k, v, _ = self.qkv(L, h)
        q, k = self.rope(q, pos, L), self.rope(k, pos, L)
        o = self.attend(L, q.astype(np.float32), k.astype(np.float32), v, pos, st, rec)
        g = self.w(L, "attn_gate.weight")
        if g is not None:                                              # LFM3: one sigmoid gate per head
            o = o * _sigmoid(self.dot_input(h, self.tensor_name(L, "attn_gate.weight")) @ g.T)[:, :, None]
        return self.lin(o.reshape(h.shape[0], -1), L, "attn_output"), o

    def shortconv(self, L, h, st):
        n, D, K = h.shape[0], self.D, self.l_cache
        bcx = self.dot_input(h, self.tensor_name(L, "shortconv.in_proj.weight")) @ self.w(L, "shortconv.in_proj.weight").T
        b, c, x = bcx[:, :D], bcx[:, D:2 * D], bcx[:, 2 * D:]
        bx = b * x
        S = st.L[L]
        xin = np.concatenate([S.get("conv", np.zeros((K - 1, D), np.float32)), bx])
        S["conv"] = xin[-(K - 1):]
        wc = self.w(L, "shortconv.conv.weight")                        # [D, K]
        conv = sum(xin[j:j + n] * wc[:, j] for j in range(K))
        y = (c * conv).astype(np.float32)
        return self.dot_input(y, self.tensor_name(L, "shortconv.out_proj.weight")) @ self.w(L, "shortconv.out_proj.weight").T, y


def _gated_delta(q, k, v, beta, g, M0, C=64):
    """Gated delta rule, chunk by chunk (exact; the same as stepping token by token):
        M_t = g_t M_{t-1} + k_t δ_tᵀ,   δ_t = β_t (v_t − k_t·(g_t M_{t-1})),   out_t = q_t·M_t       (per head)
    Within a chunk, with γ_t = g_1…g_t:  g_t M_{t-1} = γ_t M0 + Σ_{s<t} (γ_t/γ_s) k_s δ_sᵀ, so the δ solve one unit
    lower-triangular system  (I + A) Δ = β (V − γ K M0),  A_ts = β_t (γ_t/γ_s) k_t·k_s (s<t),  and
        out = γ Q M0 + (R ∘ Q Kᵀ) Δ,   M_C = γ_C M0 + Kᵀ diag(γ_C/γ) Δ,   R_ts = γ_t/γ_s (s<=t).
    q, k: [n, H, dk], v: [n, H, dv], beta, g: [n, H], M0: [H, dk, dv]. Returns (out [n, H, dv], new state)."""
    n, H, dk = q.shape
    dv = v.shape[-1]
    out = np.empty((n, H, dv), dtype=np.float32)
    M = M0.astype(np.float64)
    logg = np.log(np.maximum(g.astype(np.float64), 1e-300))
    for c0 in range(0, n, C):
        sl = slice(c0, min(n, c0 + C))
        m = sl.stop - sl.start
        Q, K, V = (a[sl].transpose(1, 0, 2).astype(np.float64) for a in (q, k, v))     # [H, m, d]
        B = beta[sl].T.astype(np.float64)                                              # [H, m]
        lg = np.cumsum(logg[sl].T, axis=1)                                             # log γ_t, [H, m]
        gam = np.exp(lg)
        low = np.tril(np.ones((m, m), dtype=bool))
        Rt = np.exp(np.where(low, lg[:, :, None] - lg[:, None, :], -np.inf))           # γ_t/γ_s for s <= t, else 0
        strict = Rt * (~np.eye(m, dtype=bool))
        A = B[:, :, None] * strict * (K @ K.transpose(0, 2, 1))
        rhs = B[:, :, None] * (V - gam[:, :, None] * (K @ M))
        D = np.linalg.solve(np.eye(m) + A, rhs)                                        # Δ, [H, m, dv]
        O = gam[:, :, None] * (Q @ M) + (Rt * (Q @ K.transpose(0, 2, 1))) @ D
        out[sl] = O.transpose(1, 0, 2)
        w = np.exp(lg[:, -1:] - lg)                                                    # γ_C/γ_s
        M = gam[:, -1][:, None, None] * M + K.transpose(0, 2, 1) @ (w[:, :, None] * D)
    return out, M.astype(np.float32)


def _softplus_ggml(x):
    return np.where(x <= 20.0, np.log1p(np.exp(np.minimum(x, 20.0))), x).astype(np.float32)


class SSM(Model):
    """State-space (Mamba) layers, alone or mixed with attention:
      mamba   Mamba 1, Falcon-Mamba: in_proj → (x, z); causal conv + SiLU on x; x_proj → (dt, B, C);
              per channel a state h ← h·exp(dt·A) + dt·B·x, y = h·C + D·x; y·SiLU(z) → out_proj. No MLP.
      mamba2  Mamba 2: in_proj → (z, xBC, dt); conv + SiLU; heads share B/C per group; one decay A per head;
              y·SiLU(z) then RMS norm per group → out_proj.
    Hybrids use these classes too: jamba (Mamba 1 + attention without rope + MoE), granitehybrid (Granite 4:
    Mamba 2 + attention + MoE, Granite multipliers), nemotron_h (Mamba 2 / attention / MLP-only layers)."""
    attn_rope = True

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        self.d_conv = int(g("ssm.conv_kernel") or 4)
        self.d_inner = int(g("ssm.inner_size") or 2 * self.D)
        self.d_state = int(g("ssm.state_size") or 16)
        self.dt_rank = int(g("ssm.time_step_rank") or 0)
        self.n_group = int(g("ssm.group_count") or 1)
        self.dt_bc_rms = bool(g("ssm.dt_b_c_rms"))

    def is_ssm(self, L):
        return self.w(L, "ssm_in.weight") is not None

    def is_mamba2(self, L):
        return self.is_ssm(L) and self.w(L, "ssm_x.weight") is None       # Mamba 2 has no x_proj

    def is_attention(self, L):
        return self.w(L, "attn_q.weight") is not None or self.w(L, "attn_qkv.weight") is not None

    def kinds(self):
        return [("mamba 2" if self.is_mamba2(L) else "mamba") if self.is_ssm(L) else
                ("attention" if self.is_attention(L) else "mlp only") for L in range(self.n_layer)]

    def n_heads(self, L):
        if self.is_ssm(L):
            return self.w(L, "ssm_a").shape[0] if self.is_mamba2(L) else 1
        return self.n_head_l[L] if self.is_attention(L) else 1

    def head_dim(self, L):
        if self.is_ssm(L):
            return self.d_inner // self.n_heads(L)
        return self.vd if self.is_attention(L) else self.D

    def out_proj(self, L):
        if self.is_ssm(L):
            return self.w(L, "ssm_out.weight")
        return self.w(L, "attn_output.weight")

    def head_layout(self, L):
        if not self.is_ssm(L):
            return super().head_layout(L) if self.is_attention(L) else {}
        H, hd = self.n_heads(L), self.head_dim(L)
        return {"kind": self.kinds()[L], "out": f"blk.{L}.ssm_out.weight", "out_cols": hd,
                "reads": [[f"blk.{L}.ssm_in.weight", "rows", hd, 1, "input projection (this head's x)",
                           self.d_inner if self.is_mamba2(L) else 0]]}

    def uses_rope(self, L):
        return self.attn_rope

    def mixer(self, L, h, pos, st, rec):
        if self.is_ssm(L):
            return self.mamba2(L, h, st) if self.is_mamba2(L) else self.mamba1(L, h, st)
        if not self.is_attention(L):                                   # Nemotron-H MLP-only layer
            return np.zeros_like(h), np.zeros((h.shape[0], 1, self.D), np.float32)
        return super().mixer(L, h, pos, st, rec)

    def _conv(self, L, x, st):
        """Causal depthwise convolution over time with the state of the last d_conv-1 inputs, + bias, SiLU."""
        n, K = x.shape[0], self.d_conv
        S = st.L[L]
        xin = np.concatenate([S.get("conv", np.zeros((K - 1, x.shape[1]), np.float32)), x])
        S["conv"] = xin[-(K - 1):]
        wc = self.w(L, "ssm_conv1d.weight")                             # [channels, K]
        y = sum(xin[j:j + n] * wc[:, j] for j in range(K))
        b = self.w(L, "ssm_conv1d.bias")
        return _silu(y + b if b is not None else y).astype(np.float32)

    def mamba1(self, L, h, st):
        n, di, ds = h.shape[0], self.d_inner, self.d_state
        xz = self.dot_input(h, self.tensor_name(L, "ssm_in.weight")) @ self.w(L, "ssm_in.weight").T
        x, z = xz[:, :di], xz[:, di:]
        x = self._conv(L, x, st)
        xdb = self.dot_input(x, self.tensor_name(L, "ssm_x.weight")) @ self.w(L, "ssm_x.weight").T
        r = xdb.shape[1] - 2 * ds
        dt, B, C = xdb[:, :r], xdb[:, r:r + ds], xdb[:, r + ds:]
        for nm, val in (("ssm_dt_norm", "dt"), ("ssm_b_norm", "B"), ("ssm_c_norm", "C")):
            wn = self.w(L, nm + ".weight")                              # Jamba: weighted RMS norms on dt, B, C
            if wn is not None or self.dt_bc_rms:                         # Falcon-Mamba: the same without weights
                v = {"dt": dt, "B": B, "C": C}[val]
                v = _rms(v, wn, self.eps)
                dt, B, C = (v, B, C) if val == "dt" else (dt, v, C) if val == "B" else (dt, B, v)
        dt = _softplus_ggml(self.dot_input(dt, self.tensor_name(L, "ssm_dt.weight")) @ self.w(L, "ssm_dt.weight").T + self.w(L, "ssm_dt.bias"))
        A, Dk = self.w(L, "ssm_a"), self.w(L, "ssm_d")                   # A: [di, ds] (negative)
        S = st.L[L]
        s = S.get("ssm", np.zeros((di, ds), np.float32))
        y = np.empty((n, di), np.float32)
        for t in range(n):
            s = s * np.exp(dt[t][:, None] * A) + (x[t] * dt[t])[:, None] * B[t][None, :]
            y[t] = s @ C[t]
        S["ssm"] = s
        y = (y + x * Dk) * _silu(z)
        return self.dot_input(y, self.tensor_name(L, "ssm_out.weight")) @ self.w(L, "ssm_out.weight").T, y.reshape(n, 1, di)

    def mamba2(self, L, h, st):
        n, di, ds, G = h.shape[0], self.d_inner, self.d_state, self.n_group
        A, Dk = self.w(L, "ssm_a").reshape(-1), self.w(L, "ssm_d").reshape(-1)   # one decay and one skip per head
        H = A.shape[0]
        hd = di // H
        zxbcdt = self.dot_input(h, self.tensor_name(L, "ssm_in.weight")) @ self.w(L, "ssm_in.weight").T
        z, xbc, dt = zxbcdt[:, :di], zxbcdt[:, di:di + di + 2 * G * ds], zxbcdt[:, di + di + 2 * G * ds:]
        xbc = self._conv(L, xbc, st)
        x = xbc[:, :di].reshape(n, H, hd)
        B = xbc[:, di:di + G * ds].reshape(n, G, ds)
        C = xbc[:, di + G * ds:].reshape(n, G, ds)
        dt = _softplus_ggml(dt + self.w(L, "ssm_dt.bias"))               # [n, H]
        grp = np.arange(H) // (H // G)
        S = st.L[L]
        s = S.get("ssm", np.zeros((H, hd, ds), np.float32))
        y = np.empty((n, H, hd), np.float32)
        for t in range(n):
            dA = np.exp(dt[t] * A)                                       # [H]
            s = s * dA[:, None, None] + (x[t] * dt[t][:, None])[:, :, None] * B[t][grp][:, None, :]
            y[t] = np.einsum("hds,hs->hd", s, C[t][grp])
        S["ssm"] = s
        y = y + x * Dk[:, None]
        y = (y.reshape(n, di) * _silu(z)).reshape(n, G, di // G)
        y = _rms(y, self.w(L, "ssm_norm.weight").reshape(G, di // G), self.eps).reshape(n, di).astype(np.float32)
        return self.dot_input(y, self.tensor_name(L, "ssm_out.weight")) @ self.w(L, "ssm_out.weight").T, y.reshape(n, H, hd)


class Jamba(SSM):
    """AI21 Jamba: Mamba 1 layers with RMS norms on dt/B/C, attention layers without any position encoding,
    dense or MoE MLP in every layer."""
    attn_rope = False


class GraniteHybrid(SSM):
    """IBM Granite 4.0 hybrids (H-Tiny, H-Small, H-Micro…): Mamba 2 + attention, MoE with a shared expert,
    Granite's embedding / residual / attention / logit multipliers."""
    moe_norm = True


class NemotronH(SSM):
    """NVIDIA Nemotron-H / Nemotron Nano 2: each layer is ONE of Mamba 2, attention, or an MLP (squared-ReLU),
    each reading the layer's single norm (attn_norm). Its attention has no rope (the Mamba layers carry position)."""
    act = "relu2"
    attn_rope = False

    def block(self, L, x, pos, st, rec):
        h = self.norm(x, f"blk.{L}.attn_norm.weight")
        one = np.ones(x.shape[0], np.float32)
        if self.is_ssm(L) or self.is_attention(L):
            a, hv = self.mixer(L, h, pos, st, rec)
            return x + a, np.zeros((x.shape[0], 1), np.float32), hv, a, np.zeros_like(x), one, one
        act, m = self.ffn(L, h, rec)
        return x + m, act, np.zeros((x.shape[0], 1, self.D), np.float32), np.zeros_like(x), m, one, one


class NemotronHMoe(NemotronH):
    """NemotronH whose MLP layers are a mixture of experts without a gate (squared ReLU), picked by a sigmoid router
    plus a per-expert bias, beside a shared expert. Nemotron 3.5 Bolt also runs the experts on a narrower "latent" copy
    of the vector (ffn_latent_down / ffn_latent_up) and gives each layer its own number of experts."""

    def moe_params(self):
        return ("sigmoid", *super().moe_params()[1:])


class FalconH1(SSM):
    """TII Falcon-H1: in every layer attention and Mamba 2 read the same normed input side by side and both
    outputs are added; then the MLP. (Its µP multipliers are folded into the weights when the GGUF is made.)
    Heads listed for attribution are the attention heads; the Mamba 2 part counts in the layer's total."""
    rope_style = "neox"

    def kinds(self):
        return ["attention + mamba 2" for _ in range(self.n_layer)]

    def pre_ffn_norm(self, L):
        return f"blk.{L}.ffn_norm" if f"blk.{L}.ffn_norm" in self.T else super().pre_ffn_norm(L)

    def n_heads(self, L):
        return self.n_head_l[L]

    def head_dim(self, L):
        return self.vd

    def out_proj(self, L):
        return self.w(L, "attn_output.weight")

    def head_layout(self, L):
        return Model.head_layout(self, L)

    def mixer(self, L, h, pos, st, rec):
        a, hv = Model.mixer(self, L, h, pos, st, rec)
        s, _ = self.mamba2(L, h, st)
        return a + s, hv


class Rwkv6(Model):
    """RWKV-6 (Finch): no attention. Each layer: time mix (a recurrent memory per head, fed by a token-shifted,
    data-dependent mix of the current and previous token) then channel mix (squared-ReLU MLP with a sigmoid
    'receptance' gate), both after LayerNorm. Embeddings get a LayerNorm first."""
    norm_kind = "layer"

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        self.hs = int(self.g("wkv.head_size") or 64)
        self.H = self.D // self.hs
        self.rescale = int(self.g("rescale_every_n_layers") or 0)
        self.eps = float(self.g("attention.layer_norm_epsilon") or 1e-5)

    def kinds(self):
        return ["time mix" for _ in range(self.n_layer)]

    def n_heads(self, L):
        return self.H

    def head_dim(self, L):
        return self.hs

    def out_proj(self, L):
        return self.w(L, "time_mix_output.weight")

    def head_layout(self, L):
        return {"kind": "time mix", "out": f"blk.{L}.time_mix_output.weight", "out_cols": self.hs,
                "reads": [[f"blk.{L}.time_mix_receptance.weight", "rows", self.hs, 1, "receptance"],
                          [f"blk.{L}.time_mix_key.weight", "rows", self.hs, 1, "key"],
                          [f"blk.{L}.time_mix_value.weight", "rows", self.hs, 1, "value"]]}

    def embed(self, ids):
        x = super().embed(ids)
        return self.norm(x, "token_embd_norm.weight")

    def _shift(self, L, key, cur, st):
        S = st.L[L]
        prev = np.concatenate([S.get(key, np.zeros((1, self.D), np.float32)), cur[:-1]])
        S[key] = cur[-1:]
        return prev - cur

    def time_mix(self, L, cur, st):
        n, H, hs = cur.shape[0], self.H, self.hs
        w = lambda nm: self.w(L, nm)
        sx = self._shift(L, "tm", cur, st)
        xxx = cur + sx * w("time_mix_lerp_x.weight").reshape(-1)
        w1, w2 = w("time_mix_w1.weight"), w("time_mix_w2.weight")         # [5*extra, D], [5, D, extra]
        extra = w1.shape[0] // 5
        t = np.tanh(xxx @ w1.T).reshape(n, 5, extra)
        mix = np.einsum("nke,kde->nkd", t, w2)                                # [n, 5, D]
        lerp = w("time_mix_lerp_fused.weight").reshape(5, self.D)
        xw, xk, xv, xr, xg = [cur + sx * (lerp[i] + mix[:, i]) for i in range(5)]
        r = (xr @ w("time_mix_receptance.weight").T).reshape(n, H, hs)
        k = (xk @ w("time_mix_key.weight").T).reshape(n, H, hs)
        v = (xv @ w("time_mix_value.weight").T).reshape(n, H, hs)
        g = _silu(xg @ w("time_mix_gate.weight").T)
        dw = w("time_mix_decay.weight").reshape(-1) + np.tanh(xw @ w("time_mix_decay_w1.weight").T) @ w("time_mix_decay_w2.weight").T
        decay = np.exp(-np.exp(dw)).reshape(n, H, hs)
        u = w("time_mix_first.weight").reshape(H, hs)
        S = st.L[L]
        s = S.get("wkv", np.zeros((H, hs, hs), np.float32))
        out = np.empty((n, H, hs), np.float32)
        for i in range(n):
            kv = k[i][:, :, None] * v[i][:, None, :]                           # [H, hs_k, hs_v]
            out[i] = np.einsum("hk,hkv->hv", r[i], u[:, :, None] * kv + s)
            s = s * decay[i][:, :, None] + kv
        S["wkv"] = s
        o = out.reshape(n, H, hs)
        mu = o.mean(-1, keepdims=True)
        var = ((o - mu) ** 2).mean(-1, keepdims=True)
        o = ((o - mu) / np.sqrt(var + 64e-5)).reshape(n, self.D)               # group norm, one group per head
        o = o * w("time_mix_ln.weight").reshape(-1) + w("time_mix_ln.bias").reshape(-1)
        o = (o * g).astype(np.float32)
        return o @ w("time_mix_output.weight").T, o.reshape(n, H, hs)

    def channel_mix(self, L, cur, st):
        w = lambda nm: self.w(L, nm)
        sx = self._shift(L, "cm", cur, st)
        xk = cur + sx * w("channel_mix_lerp_k.weight").reshape(-1)
        xr = cur + sx * w("channel_mix_lerp_r.weight").reshape(-1)
        r = _sigmoid(xr @ w("channel_mix_receptance.weight").T)
        act = np.square(np.maximum(xk @ w("channel_mix_key.weight").T, 0))
        return act, r * (act @ w("channel_mix_value.weight").T), r

    def block(self, L, x, pos, st, rec):
        one = np.ones(x.shape[0], np.float32)
        a, hv = self.time_mix(L, self.norm(x, f"blk.{L}.attn_norm.weight"), st)
        x = x + a
        act, m, r = self.channel_mix(L, self.norm(x, f"blk.{L}.attn_norm_2.weight"), st)
        x = x + m
        rec.add(f"cmr{L}", r.astype(np.float16))                          # receptance gate, for attribution
        if self.rescale and (L + 1) % self.rescale == 0:
            x = x * np.float32(0.5)                                        # llama.cpp halves the stream here
        f = np.float32(self.later_factor(L))
        return x, act, hv, a * f, m * f, one, one                          # what each part adds to the FINAL stream

    def later_factor(self, L):
        """How much the halvings at and after layer L scale what layer L adds."""
        if not self.rescale:
            return 1.0
        return 0.5 ** sum(1 for p in range(L, self.n_layer) if (p + 1) % self.rescale == 0)

    @property
    def embed_factor(self):
        return self.later_factor(0)

    def mlp_down(self, L):
        return self.w(L, "channel_mix_value.weight")

    def mlp_direction(self, L, dm, A, pos):
        return dm * self.later_factor(L) * A[f"cmr{L}"][pos].astype(np.float32)

    def mixer_direction(self, L, da, A, pos):
        return da * self.later_factor(L)


class Rwkv7(Rwkv6):
    """RWKV-7 (Goose): the memory update becomes S ← S·diag(w) + v·kᵀ + (S·a)·bᵀ with a = −κ̂, b = κ̂·iclr (an
    in-context learning rate), low-rank (LoRA) paths make w, the learning rate a, the gate g and a mix of each
    layer's value with the FIRST layer's value; a bonus term (r·k·r_k)·v is added; the channel mix has no gate."""

    def time_mix(self, L, cur, st):
        n, H, hs, D = cur.shape[0], self.H, self.hs, self.D
        w_ = lambda nm: self.w(L, nm)
        flat = lambda nm: w_(nm).reshape(-1)
        sx = self._shift(L, "tm", cur, st)
        lerp = w_("time_mix_lerp_fused.weight").reshape(-1, D)
        xs = [cur + sx * lerp[i] for i in range(lerp.shape[0])]
        xr, xw, xk, xv, xa = xs[:5]
        xg = xs[5] if len(xs) > 5 else None
        r = xr @ w_("time_mix_receptance.weight").T
        wv = np.tanh(xw @ w_("time_mix_w1.weight").T) @ w_("time_mix_w2.weight").T + flat("time_mix_w0.weight")
        decay = np.exp(np.float32(-0.606531) * _sigmoid(wv))
        k = xk @ w_("time_mix_key.weight").T
        v = xv @ w_("time_mix_value.weight").T
        S = st.L[0]
        if L == 0:
            st.v_first = v
        else:
            mix = _sigmoid((xv @ w_("time_mix_v1.weight").T) @ w_("time_mix_v2.weight").T + flat("time_mix_v0.weight"))
            v = v + (st.v_first - v) * mix
        g = None
        if w_("time_mix_g1.weight") is not None:
            g = _sigmoid(xg @ w_("time_mix_g1.weight").T) @ w_("time_mix_g2.weight").T
        a = _sigmoid((xa @ w_("time_mix_a1.weight").T) @ w_("time_mix_a2.weight").T + flat("time_mix_a0.weight"))
        kk = (k * flat("time_mix_k_k.weight")).reshape(n, H, hs)
        kk = kk / np.maximum(np.sqrt(np.sum(kk * kk, -1, keepdims=True)), np.float32(1e-12))
        ka = k * flat("time_mix_k_a.weight")
        k = k + a * ka - ka
        r, decay, k, v, a = (t.reshape(n, H, hs).astype(np.float32) for t in (r, decay, k, v, a))
        bb = kk * a
        aa = -kk
        Sl = st.L[L]
        s = Sl.get("wkv", np.zeros((H, hs, hs), np.float32))                 # [head, value dim i, key dim j]
        out = np.empty((n, H, hs), np.float32)
        for t in range(n):
            sa = np.einsum("hij,hj->hi", s, aa[t])
            s = s * decay[t][:, None, :] + v[t][:, :, None] * k[t][:, None, :] + sa[:, :, None] * bb[t][:, None, :]
            out[t] = np.einsum("hij,hj->hi", s, r[t])
        Sl["wkv"] = s
        o = out
        if w_("time_mix_ln.weight") is not None:
            mu = o.mean(-1, keepdims=True)
            var = ((o - mu) ** 2).mean(-1, keepdims=True)
            o = ((o - mu) / np.sqrt(var + 64e-5)).reshape(n, D) * flat("time_mix_ln.weight") + flat("time_mix_ln.bias")
            o = o.reshape(n, H, hs)
        rk = np.sum(k * r * w_("time_mix_r_k.weight").reshape(H, hs), -1, keepdims=True)
        o = (o + v * rk).reshape(n, D)
        if g is not None:
            o = o * g
        o = o.astype(np.float32)
        return o @ w_("time_mix_output.weight").T, o.reshape(n, H, hs)

    def channel_mix(self, L, cur, st):
        w_ = lambda nm: self.w(L, nm)
        sx = self._shift(L, "cm", cur, st)
        xk = cur + sx * w_("channel_mix_lerp_k.weight").reshape(-1)
        act = np.square(np.maximum(xk @ w_("channel_mix_key.weight").T, 0))
        return act, act @ w_("channel_mix_value.weight").T, np.ones((cur.shape[0], self.D), np.float32)


class Gemma3n(Model):
    """Gemma 3n (E2B / E4B), following llama.cpp's gemma3n graph:
      - AltUp: the hidden state is 4 parallel streams; each layer PREDICTS all streams from a learned mix (router
        = tanh of a normed projection), runs attention + MLP on the active stream only, then CORRECTS every stream
        with the 'innovation' (what the layer added) times learned coefficients;
      - LAuReL: a low-rank residual (laurel_l → laurel_r → norm) added next to attention, (attn + laurel)/√2;
      - per-layer embeddings: a second embedding table gives each layer its own small input, gated into stream 1-3;
      - activation sparsity: in the first 10 layers MLP gates below mean + 1.645·std are cut to zero;
      - layers from 20 on reuse the key/value cache of layer 18 (sliding) or 19 (global);
      - q/k RMS norm with weights, v RMS norm without, attention scale 1, final soft-cap.
    Attribution is approximate here: the 4 streams are merged at the end with a magnitude normalization, so the
    per-layer pushes of the active stream don't add up exactly to the score."""
    rope_style, act, emb_scale_sqrt = "neox", "gelu", True
    attribution_exact = False
    KV_FROM_START, N_SPARSE, SPARSE_STD = 20, 10, 1.6448533535003662

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        self.n_altup = int(self.g("altup.num_inputs") or 4)
        self.i_act = int(self.g("altup.active_idx") or 0)
        self.dpl = int(self.g("embedding_length_per_layer_input") or 256)
        self.attn_scale = 1.0
        self.softcap_final = float(self.g("final_logit_softcapping") or 30.0)

    def _swa_layers(self):
        pat = self.g("attention.sliding_window_pattern")
        if isinstance(pat, list):
            return [bool(x) for x in pat] + [False] * (self.n_layer - len(pat))
        return [L % 5 < 4 for L in range(self.n_layer)]

    def has_kv(self, L):
        return L < self.KV_FROM_START

    def kv_source(self, L):
        return L if self.has_kv(L) else self.KV_FROM_START - (2 if self.swa_l[L] else 1)

    def kinds(self):
        return [("sliding attention" if self.swa_l[L] else "attention") + ("" if self.has_kv(L) else " (shared KV)")
                for L in range(self.n_layer)]

    def _router(self, L, x):
        r = _rms(x, self.w(L, "altup_router_norm.weight"), self.eps) * np.float32(1.0 / self.D)
        return np.tanh(r @ self.w(L, "altup_router.weight").T)                       # [n, A]

    @staticmethod
    def _match_mag(y, target):
        return y * (target / np.sqrt(np.sum(y * y, -1, keepdims=True)))

    def attention(self, L, h, pos, st, rec):
        n, H, KV, hd = h.shape[0], self.n_head_l[L], self.n_kv_l[L], self.hd
        q = _rms(self.lin(h, L, "attn_q").reshape(n, H, hd), self.w(L, "attn_q_norm.weight"), self.eps)
        q = self.rope(q, pos, L)
        if self.has_kv(L):
            k = _rms(self.lin(h, L, "attn_k").reshape(n, KV, hd), self.w(L, "attn_k_norm.weight"), self.eps)
            v = _rms(self.lin(h, L, "attn_v").reshape(n, KV, self.vd), None, self.eps)
            k = self.rope(k, pos, L)
            o = self.attend(L, q.astype(np.float32), k.astype(np.float32), v.astype(np.float32), pos, st, rec)
        else:
            o = self.attend_shared(L, q.astype(np.float32), pos, self._st, rec)
        return self.lin(o.reshape(n, -1), L, "attn_output"), o

    def forward(self, ids, st, rec):
        n, D, A, a = len(ids), self.D, self.n_altup, self.i_act
        self._st = st
        pos = np.arange(st.pos, st.pos + n)
        x0 = self.embed(ids)
        Lc = self.n_layer
        ple = self.per_layer_inputs(x0, ids, self.dpl)
        mag = np.sqrt(np.sum(x0 * x0, -1, keepdims=True))
        ap = self.T["altup_proj.weight"]
        X = np.stack([x0] + [self._match_mag(x0 @ ap[i].T, mag) for i in range(A - 1)]).astype(np.float32)   # [A, n, D]
        resid = [X[a].astype(np.float16)]
        acts, heads, a_norm, m_norm, a_vec, m_vec = [], [], [], [], [], []
        one = np.ones(n, np.float32)
        for L in range(Lc):
            if getattr(rec, "layer_start", None):
                rec.layer_start(L)
            w = lambda nm: self.w(L, nm)
            # AltUp predict
            mod = self._router(L, X[a])
            coefs = (mod @ w("altup_predict_coef.weight").T).reshape(n, A, A)              # [n, j, k]
            pred = np.einsum("njk,knd->jnd", coefs, X) + X
            active = pred[a]
            h = _rms(active, w("attn_norm.weight"), self.eps)
            lau = _rms((h @ w("laurel_l.weight").T) @ w("laurel_r.weight").T, w("laurel_post_norm.weight"), self.eps) + h
            att, hv = self.attention(L, h, pos, st, rec)
            att = _rms(att, w("post_attention_norm.weight"), self.eps)
            attn_gated = att + active
            attn_laurel = (attn_gated + lau) * np.float32(1.0 / math.sqrt(2.0))
            h2 = _rms(attn_laurel, w("ffn_norm.weight"), self.eps)
            up, gate = h2 @ w("ffn_up.weight").T, h2 @ w("ffn_gate.weight").T
            if L < self.N_SPARSE:                                                        # activation sparsity
                mu = gate.mean(-1, keepdims=True)
                sd = np.sqrt(np.sum((gate - mu) ** 2, -1, keepdims=True) / (gate.shape[-1] - 1))
                gate = np.maximum(gate - (mu + sd * np.float32(self.SPARSE_STD)), 0)
            act = _gelu(gate) * up
            m = _rms(act @ w("ffn_down.weight").T, w("post_ffw_norm.weight"), self.eps)
            afl = m + attn_laurel
            # AltUp correct
            cmod = self._router(L, afl)
            cco = cmod @ w("altup_correct_coef.weight").T + 1.0                           # [n, A]
            innov = afl - pred[a]
            corr = innov[None] * cco.T[:, :, None] + pred
            first = _gelu((corr[a] * w("altup_correct_scale.weight")) @ w("inp_gate.weight").T) * ple[:, L]
            first = _rms(first @ w("proj.weight").T, w("post_norm.weight"), self.eps)
            corr[1:] += first
            X = corr.astype(np.float32)
            if getattr(rec, "layer_done", None):
                rec.layer_done(L)
            check_stop()
            resid.append(X[a].astype(np.float16))
            acts.append(act.astype(np.float16))
            heads.append(hv.reshape(n, -1).astype(np.float16))
            a_vec.append(att.astype(np.float16))
            m_vec.append(m.astype(np.float16))
            a_norm.append(np.linalg.norm(att, axis=-1))
            m_norm.append(np.linalg.norm(m, axis=-1))
        # merge the streams back into one
        tmag = np.sqrt(np.sum(X[a] * X[a], -1, keepdims=True))
        un = self.T["altup_unembd_proj.weight"]
        cur = X[0] + sum(self._match_mag(X[1 + i] @ un[i].T, tmag) for i in range(A - 1))
        cur = (cur * np.float32(1.0 / A)).astype(np.float32)
        resid[-1] = cur.astype(np.float16)
        st.pos += n
        rec.add("resid", np.stack(resid, 1))
        rec.add("act", np.stack(acts, 1))
        rec.add("heads", np.stack(heads, 1))
        rec.add("a_vec", np.stack(a_vec, 1))
        rec.add("m_vec", np.stack(m_vec, 1))
        rec.add("a_div", np.stack([one] * Lc, 1))
        rec.add("m_div", np.stack([one] * Lc, 1))
        rec.add("attn_norm", np.stack(a_norm, 1).astype(np.float32))
        rec.add("mlp_norm", np.stack(m_norm, 1).astype(np.float32))
        rec.add("final_rms", self.final_scale(cur).astype(np.float32))
        return self.final(cur)


class Gemma4(Model):
    """Gemma 4 (llama.cpp's gemma4 graph):
      - sliding-window layers and global layers have different head widths, rope widths and rope bases; global layers
        also scale the rope frequencies with rope_freqs, and the last layers may reuse an earlier layer's key/value cache;
      - q and k RMS norm with weights, v without; attention scale 1; a norm after attention and after the MLP;
      - MoE layers run a dense MLP beside the experts, each on its own norm of the same vector, and add the two; the
        router reads that vector normed, divided by √width and scaled per number (ffn_gate_inp.scale);
      - small models also feed each layer its own per-layer embedding; a learned number scales each layer's output.
    Attribution is approximate here (two MLPs share one output norm, and the layer scale)."""
    rope_style, act, emb_scale_sqrt, moe_norm = "neox", "gelu", True, True
    attribution_exact = False

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        self.attn_scale = 1.0
        self.hd_swa = int(g("attention.key_length_swa") or self.hd)
        self.n_rot_swa = int(g("rope.dimension_count_swa") or self.n_rot)
        self.kv_from_start = self.n_layer - int(g("attention.shared_kv_layers") or 0)
        self.dpl = int(g("embedding_length_per_layer_input") or 0)

    def has_kv(self, L):
        return L < self.kv_from_start

    def kv_source(self, L):
        return L if self.has_kv(L) else self.kv_from_start - (2 if self.swa_l[L] else 1)

    def kinds(self):
        return [("sliding attention" if self.swa_l[L] else "attention") + ("" if self.has_kv(L) else " (shared KV)")
                for L in range(self.n_layer)]

    def head_dim(self, L):
        return self.hd_swa if self.swa_l[L] else self.hd

    def rope_dims(self, L):
        return self.n_rot_swa if self.swa_l[L] else self.n_rot

    def rope_factors(self, L):
        return None if self.swa_l[L] else self.freq_factors

    def head_layout(self, L):
        H, KV, hd = self.n_head_l[L], self.n_kv_l[L], self.head_dim(L)
        r = max(1, H // max(1, KV))
        reads = [[f"blk.{L}.attn_q.weight", "rows", hd, 1, "query"]]
        if self.has_kv(L):
            v = "attn_v" if self.w(L, "attn_v.weight") is not None else "attn_k"
            reads += [[f"blk.{L}.attn_k.weight", "rows", hd, r, f"key (shared by {r})"],
                      [f"blk.{L}.{v}.weight", "rows", hd, r, f"value (shared by {r})"]]
        return {"kind": "attention", "out": f"blk.{L}.attn_output.weight", "out_cols": hd, "reads": reads}

    def mixer(self, L, h, pos, st, rec):
        n, H, KV, hd = h.shape[0], self.n_head_l[L], self.n_kv_l[L], self.head_dim(L)
        q = _rms(self.lin(h, L, "attn_q").reshape(n, H, hd), self.w(L, "attn_q_norm.weight"), self.eps)
        q = self.rope(q, pos, L).astype(np.float32)
        if self.has_kv(L):
            k = self.lin(h, L, "attn_k")
            v = self.lin(h, L, "attn_v") if self.w(L, "attn_v.weight") is not None else k   # no attn_v: K is V
            v = _rms(v.reshape(n, KV, hd), None, self.eps)
            k = self.rope(_rms(k.reshape(n, KV, hd), self.w(L, "attn_k_norm.weight"), self.eps), pos, L)
            o = self.attend(L, q, k.astype(np.float32), v.astype(np.float32), pos, st, rec)
        else:
            o = self.attend_shared(L, q, pos, st, rec)
        return self.lin(o.reshape(n, -1), L, "attn_output"), o

    def embed(self, ids):
        x = super().embed(ids)
        self.ple = self.per_layer_inputs(x, ids, self.dpl) if self.dpl else None
        return x

    def router_logits(self, L, h):
        x = _rms(self.router_in, None, self.eps) * np.float32(1.0 / math.sqrt(self.D))
        return (x * self.T[f"blk.{L}.ffn_gate_inp.scale"]) @ self.w(L, "ffn_gate_inp.weight").T

    def block(self, L, x, pos, st, rec):
        norm = lambda y, name: _rms(y, self.w(L, name + ".weight"), self.eps)
        a, hv = self.mixer(L, norm(x, "attn_norm"), pos, st, rec)
        a, a_div = self._post(a, f"blk.{L}.post_attention_norm.weight")
        x = (x + a).astype(np.float32)
        if self.is_moe(L):
            dense = norm(self.dense_ffn(L, norm(x, "ffn_norm"))[1], "post_ffw_norm_1")
            self.router_in = x
            act, experts = self.moe(L, norm(x, "pre_ffw_norm_2"), rec)
            m = (dense + norm(experts, "post_ffw_norm_2")).astype(np.float32)
        else:
            act, m = self.ffn(L, norm(x, "ffn_norm"), rec)
        m, m_div = self._post(m, f"blk.{L}.post_ffw_norm.weight")
        x = x + m
        if self.ple is not None:
            y = _gelu(x @ self.w(L, "inp_gate.weight").T) * self.ple[:, L]
            x = x + norm(y @ self.w(L, "proj.weight").T, "post_norm")
        scale = self.w(L, "layer_output_scale.weight")
        if scale is not None:
            x = x * scale.reshape(-1)[0]
        return x.astype(np.float32), act, hv, a, m, a_div, m_div


class StreamModel(Model):
    """Models whose layers read from and write to several parallel copies ("streams") of the hidden vector
    (hyper-connections), instead of adding to one. Subclasses give stream_layer and read_head.
    Attribution is approximate: a layer's output reaches the score through the later mixing of the streams."""
    attribution_exact = False
    n_streams = 3

    def forward(self, ids, st, rec):
        n = len(ids)
        pos = np.arange(st.pos, st.pos + n)
        X = np.repeat(self.embed(ids)[None], self.n_streams, 0)          # [streams, n, D]
        resid = [self.read_head(X).astype(np.float16)]
        acts, heads, a_vec, m_vec, a_norm, m_norm = [], [], [], [], [], []
        for L in range(self.n_layer):
            if getattr(rec, "layer_start", None):
                rec.layer_start(L)
            X, act, hv, a, m = self.stream_layer(L, X, pos, st, rec)
            if getattr(rec, "layer_done", None):
                rec.layer_done(L)
            resid.append(self.read_head(X).astype(np.float16))
            acts.append(act.astype(np.float16))
            heads.append(np.asarray(hv).reshape(n, -1).astype(np.float16))
            a_vec.append(a.astype(np.float16))
            m_vec.append(m.astype(np.float16))
            a_norm.append(np.linalg.norm(a, axis=-1))
            m_norm.append(np.linalg.norm(m, axis=-1))
            check_stop()
        out = self.read_head(X)
        st.pos += n
        one = np.ones((n, self.n_layer), np.float32)
        aw, hw = max(a.shape[1] for a in acts), max(h.shape[1] for h in heads)
        rec.add("resid", np.stack(resid, 1))
        rec.add("act", np.stack([np.pad(a, ((0, 0), (0, aw - a.shape[1]))) for a in acts], 1))
        rec.add("heads", np.stack([np.pad(h, ((0, 0), (0, hw - h.shape[1]))) for h in heads], 1))
        rec.add("a_vec", np.stack(a_vec, 1))
        rec.add("m_vec", np.stack(m_vec, 1))
        rec.add("a_div", one)
        rec.add("m_div", one)
        rec.add("attn_norm", np.stack(a_norm, 1).astype(np.float32))
        rec.add("mlp_norm", np.stack(m_norm, 1).astype(np.float32))
        rec.add("final_rms", self.final_scale(out).astype(np.float32))
        return self.final(out)


class NemoChonk(StreamModel):
    """NemoChonk (llama.cpp's nemochonk graph):
      - three streams; before each block a learned weighted sum of them is read and normed, and after it the streams
        are mixed by a 3×3 matrix and the block's output is added to each with its own weight;
      - recurrent layers: a gated delta memory updated three times per token (three key / value pairs, one decay),
        read with the query after the last update, gated by silu(z) and normed per head;
      - attention layers: no positions, one key/value head; a small "indexer" scores all earlier tokens and, once
        there are more than top_k of them, only the top_k are attended to;
      - experts work on a narrow latent copy of the vector as it was before the layer's first block, beside a shared
        expert; the MLPs use a ReLU softly capped at 16 (16·tanh(x/16)), then squared."""
    act, moe_norm, moe_gating = "relu2_16", True, "sigmoid"
    UPDATES = 3

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        self.n_streams = int(g("hyper_connection.count") or 3)
        self.conv_k = int(g("ssm.conv_kernel") or 4)
        self.dk = int(g("ssm.state_size"))
        self.nh = int(g("ssm.group_count"))
        self.dv = int(g("ssm.inner_size")) // self.nh
        self.idx_heads = int(g("attention.indexer.head_count"))
        self.idx_dim = int(g("attention.indexer.key_length"))
        self.top_k = int(g("attention.indexer.top_k"))
        self.ln_eps = float(g("attention.layer_norm_epsilon") or 1e-6)
        self.bias_on_logits = g("router_bias_space") == "logit"

    def is_recr(self, L):
        return self.n_kv_l[L] == 0

    def uses_rope(self, L):
        return False

    def is_attention(self, L):
        return not self.is_recr(L)

    def kinds(self):
        return ["gated delta memory" if self.is_recr(L) else "sparse attention" for L in range(self.n_layer)]

    def n_heads(self, L):
        return self.nh if self.is_recr(L) else self.n_head_l[L]

    def head_dim(self, L):
        return self.dv if self.is_recr(L) else self.vd

    def out_proj(self, L):
        return self.w(L, "attn_output.weight")

    def head_layout(self, L):
        if self.is_recr(L):
            return {"kind": "gated delta", "out": f"blk.{L}.attn_output.weight", "out_cols": self.dv,
                    "reads": [[f"blk.{L}.attn_q.weight", "rows", self.dk, 1, "query"]]}
        H = self.n_head_l[L]
        return {"kind": "attention", "out": f"blk.{L}.attn_output.weight", "out_cols": self.vd,
                "reads": [[f"blk.{L}.attn_q.weight", "rows", self.hd, 1, "query"],
                          [f"blk.{L}.attn_k.weight", "rows", self.hd, H, f"key (shared by {H})"],
                          [f"blk.{L}.attn_v.weight", "rows", self.vd, H, f"value (shared by {H})"]]}

    # ---- the three streams
    def _read(self, L, X, weights, norm):
        y = np.tensordot(self.w(L, weights + ".weight"), X, 1)
        return _rms(y, self.w(L, norm + ".weight"), self.eps).astype(np.float32)

    def _write(self, L, X, name, y):
        mixed = np.tensordot(self.w(L, name + "_mix.weight"), X, 1)
        return (mixed + self.w(L, name + "_write.weight")[:, None, None] * y[None]).astype(np.float32)

    def read_head(self, X):
        return np.tensordot(self.T["hc_head_read.weight"], X, 1).astype(np.float32)

    def shared_input(self, L, h):
        return self.shared_x

    def stream_layer(self, L, X, pos, st, rec):
        h = self._read(L, X, "hc_attn_read", "attn_norm")
        routed = None
        if self.w(L, "hc_moe_read.weight") is not None:           # read before this layer changes the streams
            routed = self._read(L, X, "hc_moe_read", "ffn_pre_exp_norm")
        a, hv = self.mixer(L, h, pos, st, rec)
        X = self._write(L, X, "hc_attn", a)
        act, m = np.zeros((len(pos), 1), np.float32), np.zeros_like(a)
        if self.w(L, "ffn_norm.weight") is not None:
            h = self._read(L, X, "hc_ffn_read", "ffn_norm")
            if routed is not None:
                self.shared_x = h
                act, m = self.moe(L, routed, rec)
            else:
                act, m = self.dense_ffn(L, h)
            X = self._write(L, X, "hc_ffn", m)
        return X, act, hv, a, m

    # ---- the two kinds of mixer
    def mixer(self, L, h, pos, st, rec):
        if self.is_recr(L):
            return self._delta(L, h, st)
        n, H = h.shape[0], self.n_head_l[L]
        q = self.lin(h, L, "attn_q").reshape(n, H, self.hd)
        k = self.lin(h, L, "attn_k").reshape(n, 1, self.hd)
        v = self.lin(h, L, "attn_v").reshape(n, 1, self.vd)
        self.dropped = self._indexer(L, h, st)
        o = self.attend(L, q, k, v, pos, st, rec)
        return self.lin(o.reshape(n, -1), L, "attn_output"), o

    def extra_mask(self, L, qp, kp):
        return self.dropped

    def _indexer(self, L, h, st):
        """Which earlier tokens each new token may NOT look at (None while there are top_k or fewer)."""
        ln = lambda x, name: _layernorm(x, self.w(L, name + ".weight"), self.w(L, name + ".bias"), self.ln_eps)
        k = ln(self.lin(h, L, "indexer.attn_k"), "indexer.k_norm")
        S = st.L[L]
        S["I"] = k if "I" not in S else np.concatenate([S["I"], k])
        n, t = len(h), len(S["I"])
        if t <= self.top_k:
            return None
        q = self.lin(ln(h, "indexer.q_norm"), L, "indexer.attn_q_b").reshape(n, self.idx_heads, self.idx_dim)
        w = self.lin(h, L, "indexer.proj") * np.float32(1.0 / math.sqrt(self.idx_dim * self.idx_heads))
        qk = np.maximum(q.reshape(n * self.idx_heads, self.idx_dim) @ S["I"].T, 0).reshape(n, self.idx_heads, t)
        scores = np.einsum("nh,nht->nt", w, qk)
        later = np.arange(t)[None, :] > np.arange(t - n, t)[:, None]
        scores = np.where(later, -np.inf, scores)
        best = np.argsort(-scores, axis=-1, kind="stable")[:, :self.top_k]
        dropped = np.ones((n, t), bool)
        np.put_along_axis(dropped, best, False, -1)
        return dropped

    def _delta(self, L, h, st):
        n, K, r, nh, dk, dv = h.shape[0], self.conv_k, self.UPDATES, self.nh, self.dk, self.dv
        channels = np.concatenate([self.lin(h, L, "attn_q"), self.lin(h, L, "attn_k"), self.lin(h, L, "attn_v")], 1)
        S = st.L[L]
        tail = S.get("conv", np.zeros((K - 1, channels.shape[1]), dtype=np.float32))
        xin = np.concatenate([tail, channels])
        S["conv"] = xin[-(K - 1):]
        wc = self.w(L, "ssm_conv1d.weight")                                             # [C, K]
        conv = _silu(sum(xin[j:j + n] * wc[:, j] for j in range(K)))
        unit = lambda x: x / np.sqrt(np.sum(x * x, -1, keepdims=True) + 1e-6)
        q = unit(conv[:, :nh * dk].reshape(n, nh, dk)) / math.sqrt(dk)
        k = unit(conv[:, nh * dk:nh * dk * (1 + r)].reshape(n * r, nh, dk))
        v = conv[:, nh * dk * (1 + r):].reshape(n * r, nh, dv)
        beta = _sigmoid(self.lin(h, L, "ssm_beta")).reshape(n * r, nh)
        rate = _softplus_ggml(self.lin(h, L, "ssm_alpha") + self.w(L, "ssm_dt.bias")) * self.w(L, "ssm_a.weight")
        # one token is `r` steps of the memory: the decay comes with the first, the query with the last
        decay, qs = np.ones((n * r, nh), np.float32), np.zeros((n * r, nh, dk), np.float32)
        decay[::r], qs[r - 1::r] = np.exp(rate), q
        M = S.get("S", np.zeros((nh, dk, dv), dtype=np.float32))
        out, M = _gated_delta(qs, k, v, beta, decay, M)
        S["S"] = M
        out = out[r - 1::r].reshape(n, nh * dv) * _silu(self.lin(h, L, "attn_gate"))
        o = _rms(out.reshape(n, nh, dv), None, self.eps) * self.w(L, "ssm_norm.weight").reshape(nh, dv)
        o = o.astype(np.float32)
        return self.lin(o.reshape(n, -1), L, "attn_output"), o


class Qwen35(Model):
    """Qwen3.5 / Qwen3-Next: every 4th layer is gated full attention, the others are Gated DeltaNet
    (linear attention with a recurrent state). Dense MLP."""
    rope_style = "neox"

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        self.conv_k = int(g("ssm.conv_kernel", 4))
        self.dk = int(g("ssm.state_size"))
        self.nk = int(g("ssm.group_count"))
        self.nv = int(g("ssm.time_step_rank"))
        self.inner = int(g("ssm.inner_size"))
        self.dv = self.inner // self.nv
        self.full = [self.w(L, "attn_q.weight") is not None for L in range(self.n_layer)]

    def kinds(self):
        return ["full attention" if f else "linear attention" for f in self.full]

    def n_heads(self, L):
        return self.n_head_l[L] if self.full[L] else self.nv

    def head_dim(self, L):
        return self.vd if self.full[L] else self.dv

    def out_proj(self, L):
        return self.w(L, "attn_output.weight") if self.full[L] else self.w(L, "ssm_out.weight")

    def head_layout(self, L):
        if self.full[L]:
            r = self.n_head_l[L] // self.n_kv_l[L]
            return {"kind": "full", "out": f"blk.{L}.attn_output.weight", "out_cols": self.vd,
                    "reads": [[f"blk.{L}.attn_q.weight", "rows", 2 * self.hd, 1, "query + gate"],
                              [f"blk.{L}.attn_k.weight", "rows", self.hd, r, "key (shared by %d heads)" % r],
                              [f"blk.{L}.attn_v.weight", "rows", self.vd, r, "value (shared by %d heads)" % r]]}
        r = self.nv // self.nk
        return {"kind": "linear", "out": f"blk.{L}.ssm_out.weight", "out_cols": self.dv,
                "reads": [[f"blk.{L}.attn_qkv.weight", "rows", self.dk, r, "query", 0, self.nk],      # head h reads group h % nk
                          [f"blk.{L}.attn_qkv.weight", "rows", self.dk, r, "key", self.nk * self.dk, self.nk],
                          [f"blk.{L}.attn_qkv.weight", "rows", self.dv, 1, "value", 2 * self.nk * self.dk],
                          [f"blk.{L}.attn_gate.weight", "rows", self.dv, 1, "output gate (z)"]]}

    def qkv(self, L, h):
        n, H, KV, hd = h.shape[0], self.n_head_l[L], self.n_kv_l[L], self.hd
        qg = self.lin(h, L, "attn_q").reshape(n, H, 2 * hd)          # per head: [query | gate]
        q, gate = qg[..., :hd], qg[..., hd:]
        k = self.lin(h, L, "attn_k").reshape(n, KV, hd)
        v = self.lin(h, L, "attn_v").reshape(n, KV, self.vd)
        q = _rms(q, self.w(L, "attn_q_norm.weight"), self.eps)
        k = _rms(k, self.w(L, "attn_k_norm.weight"), self.eps)
        return q, k, v, _sigmoid(gate)

    def mixer(self, L, h, pos, st, rec):
        return super().mixer(L, h, pos, st, rec) if self.full[L] else self._linear(L, h, st)

    def _qkv_z(self, L, h):
        return (self.dot_input(h, self.tensor_name(L, "attn_qkv.weight")) @ self.w(L, "attn_qkv.weight").T,
                self.dot_input(h, self.tensor_name(L, "attn_gate.weight")) @ self.w(L, "attn_gate.weight").T)

    def _beta_alpha(self, L, h):
        return (self.dot_input(h, self.tensor_name(L, "ssm_beta.weight")) @ self.w(L, "ssm_beta.weight").T,
                self.dot_input(h, self.tensor_name(L, "ssm_alpha.weight")) @ self.w(L, "ssm_alpha.weight").T)

    def z_gate(self, z):
        return _silu(z)

    def _linear(self, L, h, st):
        n, K = h.shape[0], self.conv_k
        nk, nv, dk, dv = self.nk, self.nv, self.dk, self.dv
        qkv, z = self._qkv_z(L, h)
        z = z.reshape(n, nv, dv)
        b, a = self._beta_alpha(L, h)
        S = st.L[L]
        tail = S.get("conv", np.zeros((K - 1, qkv.shape[1]), dtype=np.float32))
        xin = np.concatenate([tail, qkv])
        S["conv"] = xin[-(K - 1):]
        wc = self.w(L, "ssm_conv1d.weight")                                         # [C, K]
        conv = sum(xin[j:j + n] * wc[:, j] for j in range(K))
        conv = _silu(conv)
        q = conv[:, :nk * dk].reshape(n, nk, dk)
        k = conv[:, nk * dk:2 * nk * dk].reshape(n, nk, dk)
        v = conv[:, 2 * nk * dk:].reshape(n, nv, dv)
        q = q / np.sqrt(np.sum(q * q, -1, keepdims=True) + self.eps)
        k = k / np.sqrt(np.sum(k * k, -1, keepdims=True) + self.eps)
        q = q / math.sqrt(dk)
        if nv != nk:
            q, k = np.tile(q, (1, nv // nk, 1)), np.tile(k, (1, nv // nk, 1))     # value head h uses head h % nk, as ggml does
        beta = _sigmoid(b)
        gdec = np.exp(np.logaddexp(0, a + self.w(L, "ssm_dt.bias")) * self.w(L, "ssm_a"))   # decay in (0, 1]
        M = S.get("S", np.zeros((nv, dk, dv), dtype=np.float32))
        out, M = _gated_delta(q, k, v, beta, gdec, M)
        S["S"] = M
        o = _rms(out, self.w(L, "ssm_norm.weight"), self.eps) * self.z_gate(z)
        return self.dot_input(o.reshape(n, nv * dv), self.tensor_name(L, "ssm_out.weight")) @ self.w(L, "ssm_out.weight").T, o


class Qwen35Moe(Qwen35):
    """Qwen3.5 / Qwen3.6 MoE (and models trained on it, such as Ornith 1.5): Gated DeltaNet and gated full attention
    as in Qwen35, with a mixture of experts (softmax router, top-k weights renormalized) plus a shared expert behind a
    sigmoid gate in place of the dense MLP. The draft-token layer at the end (nextn_predict_layers) is skipped."""
    moe_norm = True

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        self.n_layer -= int(self.g("nextn_predict_layers") or 0)
        self.full = self.full[:self.n_layer]


class MuseGlimmer(Model):
    """Muse Glimmer (llama.cpp's muse-glimmer graph): the embedding is RMS-normed; each layer is
    h = norm(x), a = attention(h) · sigmoid(h @ W_gate) per value, x = x + post_norm(a), then a SwiGLU MLP with its own
    norm before and after. q and k are RMS-normed per head. Only the sliding-window layers rotate q and k by position
    (llama.cpp's rope_pattern = the window pattern); the others see position through nothing but the causal mask.
    Scores are multiplied by logit_scale before being soft-capped with tanh."""
    POST_EPS = 1e-8                                   # llama.cpp fixes this for the two norms after attention / MLP

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        self.logit_scale = 1.0 / float(self.g("logit_scale") or 1.0)     # multiplies (Granite divides)

    def embed(self, ids):
        return _rms(super().embed(ids), None, self.eps).astype(np.float32)

    def uses_rope(self, L):
        return self.swa_l[L]

    def kinds(self):
        return ["sliding attention" if self.swa_l[L] else "attention (no rope)" for L in range(self.n_layer)]

    def mixer(self, L, h, pos, st, rec):
        q, k, v, _ = self.qkv(L, h)
        if self.uses_rope(L):
            q, k = self.rope(q, pos, L), self.rope(k, pos, L)
        o = self.attend(L, q.astype(np.float32), k.astype(np.float32), v, pos, st, rec)
        n = h.shape[0]
        o = o * _sigmoid(self.lin(h, L, "attn_gate")).reshape(o.shape)
        return self.lin(o.reshape(n, -1).astype(np.float32), L, "attn_output"), o

    def post_norm_names(self, L):
        return f"blk.{L}.post_attention_norm.weight", f"blk.{L}.post_ffw_norm.weight"

    def pre_ffn_norm(self, L):
        return f"blk.{L}.ffn_norm.weight"

    def _post(self, y, name):
        div = np.sqrt(np.mean(y * y, axis=-1) + self.POST_EPS)
        return (_rms(y, self.T[name], self.POST_EPS)).astype(np.float32), div


class Qwen4Exp(StreamModel, Qwen35):
    """Qwen3.8 / Qwen4 (llama.cpp's qwen4exp graph): Qwen35's two mixers (gated full attention every 4th layer, Gated
    DeltaNet elsewhere, with a sigmoid output gate) inside hyper-connections, with three additions:
      - hyper-connections: the hidden state is several streams; before each block they are normed, gated through a
        low-rank network and averaged, and the block's output goes back into each with 2·sigmoid(inject);
      - an n-gram memory at one layer: the last 2 and 3 tokens are hashed to rows of a very large table, mixed into
        every stream through a gate and a dilated convolution;
      - sparse attention: once there are more than top_k tokens, full-attention layers score earlier tokens in groups of
        compress_ratio and read only the best groups (and the last, unfinished one).
    The draft-token layer at the end (nextn_predict_layers) is skipped."""
    moe_norm = True

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        self.n_layer -= int(g("nextn_predict_layers") or 0)
        self.full = self.full[:self.n_layer]
        self.n_streams = int(g("hyper_connection.count"))
        self.ratio = g("attention.compress_ratios")
        self.top_k = int(g("attention.indexer.top_k") or 0)
        self.idx_heads = int(g("attention.indexer.head_count") or 0)
        self.idx_dim = int(g("attention.indexer.key_length") or 0)
        self.ple = ngram_settings(meta) if g("ple.layers") else None
        self.dpl = int(g("embedding_length_per_layer_input") or 0)

    def head_layout(self, L):
        layout = Qwen35.head_layout(self, L)
        if not self.full[L] and self.w(L, "attn_qkv_gate.weight") is not None:        # one fused matrix
            for read in layout["reads"][:3]:
                read[0] = f"blk.{L}.attn_qkv_gate.weight"
            layout["reads"][3] = [f"blk.{L}.attn_qkv_gate.weight", "rows", self.dv, 1, "output gate (z)",
                                  2 * self.nk * self.dk + self.nv * self.dv]
        return layout

    def embed(self, ids):
        self.ids = [int(i) for i in ids]
        return super().embed(ids)

    # ---- hyper-connections
    def _mix_streams(self, X, norm, down, up, inject, both):
        """One vector out of the streams, and how strongly each will take the block's output."""
        C, n, D = X.shape
        xn = _rms(X, None, self.eps) * norm.reshape(C, 1, D)
        flat = xn.transpose(1, 0, 2).reshape(n, C * D)
        share = np.float32(1.0 / C)
        if both is not None:                                              # [down; inject] stored as one matrix
            y = flat @ both.T * share
            low, weights = y[:, :-C], y[:, -C:]
        else:
            low = flat @ down.T * share
            weights = None if inject is None else flat @ inject.T * share
        gate = (_silu(low) @ up.T).reshape(n, C, D).transpose(1, 0, 2)
        return ((xn * _sigmoid(gate)).sum(0) * share).astype(np.float32), weights

    def _hc(self, L, X, name):
        w = lambda part: self.w(L, f"{name}_{part}")
        return self._mix_streams(X, w("norm.weight"), w("down.weight"), w("up.weight"), w("inject.weight"),
                                 w("down_inject.weight"))

    @staticmethod
    def _add_to_streams(X, y, weights):
        return (X + 2.0 * _sigmoid(weights).T[:, :, None] * y[None]).astype(np.float32)

    def read_head(self, X):
        T = self.T
        return self._mix_streams(X, T["output_hc_norm.weight"], T["output_hc_down.weight"],
                                 T["output_hc_up.weight"], None, None)[0]

    def stream_layer(self, L, X, pos, st, rec):
        if self.w(L, "ple_key.weight") is not None:
            X = self._ngram(L, X, st)
        h, weights = self._hc(L, X, "hc_attn")
        a, hv = self.mixer(L, h, pos, st, rec)
        X = self._add_to_streams(X, a, weights)
        h, weights = self._hc(L, X, "hc_ffn")
        act, m = self.ffn(L, h, rec)
        return self._add_to_streams(X, m, weights), act, hv, a, m

    # ---- the n-gram memory
    def _ngram(self, L, X, st):
        S, h = st.L[L], self.ple
        C, n, D = X.shape
        back = h["n"] - 1
        words, rows = S.get("words", []), []
        for token in self.ids:
            rows += ple_rows(h, token, ([None] * back + words)[-back:])[0]
            words = (words + [token])[-back:]
        S["words"] = words
        table = "per_layer_token_embd.weight"
        rows = np.asarray(rows)
        width = self.T.shapes[table][1] if isinstance(self.T, LazyWeights) else self.T[table].shape[1]
        if width == 2 * self.dpl:                                          # two table rows per stored row
            both = self.table_rows(table, rows >> 1)
            vectors = np.where((rows & 1)[:, None], both[:, self.dpl:], both[:, :self.dpl])
        else:
            vectors = self.table_rows(table, rows)
        emb = vectors.reshape(n, -1).astype(np.float32)
        scale = self.T.get("per_layer_token_embd.scale")
        if scale is not None:
            emb = emb * scale.reshape(-1)[0]
        norm = lambda y, name: _rms(y, None, self.eps) * self.w(L, name + ".weight").reshape(C, 1, D)
        key = norm((emb @ self.w(L, "ple_key.weight").T).reshape(n, C, D).transpose(1, 0, 2), "ple_norm_key")
        value = emb @ self.w(L, "ple_value.weight").T
        s = np.sum(key * norm(X, "ple_norm_query"), -1) * np.float32(1.0 / math.sqrt(D))             # [C, n]
        gate = _sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = value[None] * gate[:, :, None]
        flat = norm(gated, "ple_norm_conv").transpose(1, 0, 2).reshape(n, C * D)
        w, step = self.w(L, "ple_conv1d.weight"), h["n"]                    # dilated causal convolution over tokens
        keep = (w.shape[1] - 1) * step
        tail = S.get("ngram", np.zeros((keep, C * D), dtype=np.float32))
        xin = np.concatenate([tail, flat])
        S["ngram"] = xin[len(xin) - keep:]
        conv = _silu(sum(xin[j * step:j * step + n] * w[:, j] for j in range(w.shape[1])))
        return (X + gated + conv.reshape(n, C, D).transpose(1, 0, 2)).astype(np.float32)

    # ---- the two mixers
    def mixer(self, L, h, pos, st, rec):
        self.dropped = self._sparse(L, h, pos, st) if self.full[L] else None
        return super().mixer(L, h, pos, st, rec)

    def extra_mask(self, L, qp, kp):
        return self.dropped

    def _sparse(self, L, h, pos, st):
        """Which earlier tokens each new token may NOT look at (None while every group of tokens fits)."""
        ratio = _per(self.ratio, L, 0)
        if not ratio:
            return None
        S = st.L[L]
        new = self.lin(h, L, "indexer.k_proj")
        S["I"] = new if "I" not in S else np.concatenate([S["I"], new])
        n, total, best = len(h), len(S["I"]), self.top_k // ratio
        groups = total // ratio
        if groups <= best:
            return None
        pooled = S["I"][:groups * ratio].reshape(groups, ratio, -1).mean(1)
        pooled = _rms(pooled, self.w(L, "indexer.k_norm.weight"), self.eps)
        pooled = self.rope(pooled[:, None, :], np.arange(groups) * ratio, L)[:, 0]     # a group sits at its first token
        q = self.lin(h, L, "indexer.q_proj").reshape(n, self.idx_heads, self.idx_dim)
        q = self.rope(_rms(q, self.w(L, "indexer.q_norm.weight"), self.eps), pos, L)
        qk = np.maximum(q.reshape(n * self.idx_heads, self.idx_dim) @ pooled.T, 0)
        scores = qk.reshape(n, self.idx_heads, groups).sum(1) / math.sqrt(self.idx_dim)
        dropped = np.zeros((n, total), bool)
        for i, p in enumerate(pos):
            seen = (int(p) + 1) // ratio                                  # complete groups up to this token
            if seen > best:
                for j in np.argsort(-scores[i, :seen], kind="stable")[best:]:
                    dropped[i, j * ratio:(j + 1) * ratio] = True
        return dropped

    # ---- the linear layers
    def _qkv_z(self, L, h):
        if self.w(L, "attn_qkv_gate.weight") is None:
            return super()._qkv_z(L, h)
        y = self.lin(h, L, "attn_qkv_gate")
        cut = y.shape[1] - self.inner
        return y[:, :cut], y[:, cut:]

    def _beta_alpha(self, L, h):
        if self.w(L, "ssm_beta_alpha.weight") is None:
            return super()._beta_alpha(L, h)
        y = self.lin(h, L, "ssm_beta_alpha")
        return y[:, :self.nv], y[:, self.nv:]

    def z_gate(self, z):
        return _sigmoid(z)


MASK64 = (1 << 64) - 1


def ngram_settings(meta):
    arch = meta.get("general.architecture")
    g = lambda k, d=None: meta.get(f"{arch}.ple.{k}", d)
    if arch != "qwen4exp" or g("layer_multipliers") is None:
        raise ValueError("The n-gram explorer follows Qwen 3.8 / Qwen 4 (qwen4exp) files: this file has no such table. "
                         "Other architectures may hash differently, so nothing is shown rather than a guess.")
    eos = int(g("eos_token_id"))
    return {"n": int(g("ngram_size")), "per_gram": int(g("heads_per_ngram")), "eos": eos,
            "image": int(g("image_token_id") or 0) or eos, "kernel": int(g("conv_kernel") or 1),
            "multipliers": [int(x) for x in g("layer_multipliers")], "offsets": [int(x) for x in g("head_offsets")],
            "sizes": [int(x) for x in g("head_vocab_sizes")], "layers": [int(x) for x in (g("layers") or [])]}


def ple_rows(h, token, prev):
    """The table rows of one token, as llama.cpp's qwen4exp_ple_rows computes them.
    prev: the n − 1 tokens before it, oldest first (None where there is no token yet).
    Returns the rows and, per word-group length (2-gram, 3-gram, …), the running hash and the tokens it mixed."""
    n, per = h["n"], h["per_gram"]
    mixed = (token * h["multipliers"][0]) & MASK64
    cut, rows, groups, used = False, [], [], [token]
    for s in range(1, n):
        t = None if cut else prev[n - 1 - s]
        cut = cut or t is None or t < 0 or t == h["eos"]                # an end token resets the window
        t = h["eos"] if cut else t
        mixed ^= (t * h["multipliers"][s]) & MASK64
        base = (s - 1) * per
        got = [mixed % h["sizes"][base + g] + h["offsets"][base + g] for g in range(per)]
        rows += got
        used = [t] + used
        groups.append({"length": s + 1, "tokens": list(used), "cut": cut, "hash": f"{mixed:016x}", "rows": got})
    return rows, groups


def _clip_length(x, limit):
    """Shorten vectors longer than `limit` to that length (ggml l2_norm, then × limit)."""
    return x * (np.float32(limit) / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), np.float32(limit)))


class Inkling2(Model):
    """Inkling 2 (llama.cpp's inkling2 / inkling2_loop graph):
      - the middle layers run several times (loop.count). From the second pass each of them also reads a "message" mixed
        from the previous pass's outputs, and small control networks add it into the query, key, value and MLP inputs;
      - block attention residuals: instead of one running sum, a layer's inputs are weighted mixes of the normed
        outputs of earlier blocks (block_size layers each) and the current vector;
      - attention: no rotary positions. A learned bias per head for the distance between two tokens, a learned "sink"
        logit, lengths of query and key clipped, an output gate; most layers look back a sliding window, the others
        see everything and grow sharper with position. Keys, values and both outputs pass short convolutions;
      - every layer has experts: sigmoid routing, merged gate/up matrices, the SiTU activation.
    One "layer" of the trace is one visit: layer numbers count the repeats."""
    attribution_exact = False
    moe_gating, moe_norm = "sigmoid", True

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        if g("loop.core_start") is not None:
            raise ValueError("This Inkling 2 file uses the older loop layout, which the tracer doesn't read.")
        physical = self.n_layer
        start, end = int(g("loop.start") or 0), int(g("loop.end") or 0)
        count = int(g("loop.count") or 1) if end > start else 1
        core = list(range(start, end))
        self.phys = list(range(start)) + core * count + list(range(end, physical)) if count > 1 else list(range(physical))
        self.turn = [0] * len(self.phys)                     # which pass of the loop a visit belongs to
        if count > 1:
            self.turn[start:start + len(core) * count] = [p for p in range(count) for _ in core]
        self.loop_start, self.n_layer = start, len(self.phys)
        for name in ("n_head_l", "n_kv_l", "swa_l"):
            setattr(self, name, [getattr(self, name)[p] for p in self.phys])
        self.block_size = int(g("attn_res.block_size"))
        self.qk_clip, self.rel_clip = float(g("attention.qk_clip")), float(g("attention.relative_clip"))
        self.n_rel = int(g("attention.relative_length"))
        self.rel_extent = int(g("attention.relative_extent"))
        self.floor = float(g("attention.log_scale_floor"))
        self.alpha = float(g("attention.log_scale_alpha") or 0)
        self.conv_n = int(g("shortconv.l_cache"))
        self.beta = float(g("activation.situ_beta"))
        self.beta_linear = float(g("activation.situ_linear_beta"))
        self.U = self.U[:int(g("vocab_size_unpadded") or len(self.U))]

    def tensor_name(self, L, part):
        return f"blk.{self.phys[L]}.{part}"

    def uses_rope(self, L):
        return False

    def embed(self, ids):
        return _rms(super().embed(ids), self.T["token_embd_norm.weight"], self.eps)

    def head_layout(self, L):
        layout = super().head_layout(L)
        layout["out"] = f"blk.{self.phys[L]}.attn_output.weight"
        for read in layout["reads"]:
            read[0] = read[0].replace(f"blk.{L}.", f"blk.{self.phys[L]}.", 1)
        return layout

    def pre_ffn_norm(self, L):
        return f"blk.{self.phys[L]}.ffn_norm.weight"

    def moe_layout(self):
        out = super().moe_layout()
        for L in out:
            out[L]["blk"] = self.phys[L]
        return out

    def expert_act(self, gate, up):
        b, lb = np.float32(self.beta), np.float32(self.beta_linear)
        return b * np.tanh(gate / b) * _sigmoid(gate) * (lb * np.tanh(up / lb) if lb > 0 else up)

    # ---- block attention residuals
    def _mix(self, blocks, x, query):
        """One weighted mix of [earlier block outputs…, x] per query, every one of them normed first."""
        states = np.stack(blocks + [_rms(x, None, 1e-6)])                      # [B, n, D]
        scores = np.einsum("bnd,qd->nqb", states, np.atleast_2d(query)) * np.float32(1.0 / math.sqrt(self.D))
        return np.einsum("nqb,bnd->qnd", _softmax_rows(scores), states).astype(np.float32)

    def _control(self, L, x, message, name):
        gate = np.concatenate([_rms(x, None, 1e-6), _rms(message, None, 1e-6)], -1)
        gate = gate @ self.w(L, f"loop_{name}_ctrl_down.weight").T
        gain = np.tanh(gate @ self.w(L, f"loop_{name}_ctrl_gain.weight").T)
        forget = np.tanh(gate @ self.w(L, f"loop_{name}_ctrl_forget.weight").T)
        return (x - forget * x + gain * message).astype(np.float32)

    # ---- short convolution over the last few tokens (with taps that depend on the token in global layers)
    def _conv(self, S, key, x, w, taps=None):
        n, C = x.shape
        K = self.conv_n
        xin = np.concatenate([S.get(key, np.zeros((K - 1, C), np.float32)), x])
        S[key] = xin[len(xin) - (K - 1):]
        out = sum(xin[k:k + n] * w[:, k] for k in range(K))
        if taps is not None:
            heads = taps.shape[1] // K
            taps = taps.reshape(n, heads, K)
            for lag in range(K):
                out = out + (xin[K - 1 - lag:K - 1 - lag + n].reshape(n, heads, -1) * taps[:, :, lag, None]).reshape(n, C)
        return ((x + out) * np.float32(1.0 / math.sqrt((1 if taps is None else 2) * K + 1))).astype(np.float32)

    # ---- attention
    def _attention(self, L, inputs, pos, st, rec):
        S, n = st.L[L], len(pos)
        H, KV, hd, swa = self.n_head_l[L], self.n_kv_l[L], self.hd, self.swa_l[L]
        iq, ik, iv = inputs
        taps = lambda x, name: None if swa else self.lin(x, L, name)
        k = self._conv(S, "conv_k", self.lin(ik, L, "attn_k"), self.w(L, "attn_k_conv.weight"),
                       taps(ik, "attn_k_conv_proj"))
        v = self._conv(S, "conv_v", self.lin(iv, L, "attn_v"), self.w(L, "attn_v_conv.weight"),
                       taps(iv, "attn_v_conv_proj"))
        q = self.lin(iq, L, "attn_q").reshape(n, H, hd) * self.w(L, "attn_q_clip.weight").reshape(H, hd)
        q = _clip_length(q, self.qk_clip)
        k = _clip_length(k.reshape(n, KV, hd), self.qk_clip)
        v = _rms(v.reshape(n, KV, hd), None, self.eps)
        r = self.lin(iq, L, "attn_rel").reshape(n, H, self.n_rel) * self.w(L, "attn_rel_clip.weight").reshape(H, self.n_rel)
        r = _clip_length(r, self.rel_clip)
        if not swa:                                                            # sharper the later the token
            tau = 1.0 + self.alpha * np.log(np.maximum((pos + 1) / self.floor, 1.0))
            q, r = q * tau.astype(np.float32)[:, None, None], r * tau.astype(np.float32)[:, None, None]
        sinks = self.lin(iq, L, "attn_sink_proj").reshape(n, H)
        S["K"] = k if "K" not in S else np.concatenate([S["K"], k])
        S["V"] = v if "V" not in S else np.concatenate([S["V"], v])
        S["P"] = np.asarray(pos) if "P" not in S else np.concatenate([S["P"], pos])
        rep = H // KV
        Kr, Vr = np.repeat(S["K"], rep, axis=1), np.repeat(S["V"], rep, axis=1)
        s = np.matmul(q.transpose(1, 0, 2), Kr.transpose(1, 2, 0)) * np.float32(1.0 / math.sqrt(hd))       # [H, n, t]
        table = self.w(L, "attn_rel_bias.weight")                               # [distance, n_rel]
        table = np.concatenate([table, np.zeros((1, self.n_rel), np.float32)])  # beyond its reach: no bias
        extent = len(table) - 1
        dist = np.asarray(pos)[:, None] - S["P"][None, :]                       # [n, t]
        look = np.where((dist >= 0) & (dist < extent), dist, extent)
        bias = (r.reshape(n * H, self.n_rel) @ table.T).reshape(n, H, -1)
        for i in range(n):
            s[:, i] += bias[i][:, look[i]]
        mask = dist < 0
        if swa and self.swa:
            mask |= dist >= self.swa
        s = np.where(mask[None], -np.inf, s)
        p = _softmax_rows(np.concatenate([s, sinks.T[:, :, None]], -1))[..., :-1]
        if not getattr(rec, "null", False):
            _record_attention(rec, L, p)
        o = np.matmul(p, Vr.transpose(1, 0, 2)).transpose(1, 0, 2).astype(np.float32)                      # [n, H, hd]
        gated = o.reshape(n, -1) * _sigmoid(self.lin(iq, L, "attn_gate"))
        return self._conv(S, "conv_a", self.lin(gated, L, "attn_output"), self.w(L, "attn_post_conv.weight")), o

    def layer(self, L, x, blocks, message, pos, st, rec):
        """One visit of one layer. blocks grows when the layer starts a block."""
        S, p = st.L[L], self.phys[L]
        query = self.w(L, "attn_res_query.weight")
        if query is None:
            inputs = [x, x, x]
        else:
            mixed = self._mix(blocks, x, query)
            inputs = [mixed[0]] * 3 if self.swa_l[L] else [mixed[0], mixed[1], mixed[2]]
        if message is not None:
            inputs = [self._control(L, inputs[j], message[j], name) for j, name in enumerate("qkv")]
        if not self.swa_l[L]:
            inputs = [_rms(y, self.w(L, f"attn_{n}_inp_norm.weight"), self.eps) for y, n in zip(inputs, "qkv")]
        elif message is not None:
            inputs = [_rms(y, self.w(L, "attn_norm.weight"), self.eps) for y in inputs]
        else:
            inputs = [_rms(inputs[0], self.w(L, "attn_norm.weight"), self.eps)] * 3
        a, hv = self._attention(L, inputs, pos, st, rec)
        if p % self.block_size == 0:                        # a block starts: keep its input, drop the running sum
            blocks.append(_rms(x, None, 1e-6))
            y = a
        else:
            y = x + a
        h = self._mix(blocks, y, self.w(L, "ffn_res_query.weight"))[0]
        if message is not None:
            h = self._control(L, h, message[3], "ffn")
        h = _rms(h, self.w(L, "ffn_norm.weight"), self.eps)
        act, m = self.ffn(L, h, rec)
        m = self._conv(S, "conv_f", m, self.w(L, "ffn_post_conv.weight"))
        return (y + m).astype(np.float32), act, hv, a, m

    def forward(self, ids, st, rec):
        x = self.embed(ids)
        n = len(ids)
        pos = np.arange(st.pos, st.pos + n)
        read = lambda blocks, x: self._mix(blocks, x, self.T["output_res_query.weight"])[0]
        blocks = []
        resid = [read(blocks, x).astype(np.float16)]
        acts, heads, a_vec, m_vec, a_norm, m_norm = [], [], [], [], [], []
        start_x = start_blocks = bank = bank_out = None
        for L in range(self.n_layer):
            if getattr(rec, "layer_start", None):
                rec.layer_start(L)
            turn = self.turn[L]
            if self.phys[L] == self.loop_start and self.turn[-1] == 0 and max(self.turn) > 0:
                if turn == 0:                                             # remember where the loop begins
                    start_x, start_blocks = x, list(blocks)
                else:                                                     # go back, keeping this pass's outputs
                    bank, bank_out = blocks[len(start_blocks) + 1:], x
                    x, blocks = start_x, list(start_blocks)
            message = self._mix(bank, bank_out, self.w(L, "loop_msg_query.weight")) if turn else None
            x, act, hv, a, m = self.layer(L, x, blocks, message, pos, st, rec)
            if getattr(rec, "layer_done", None):
                rec.layer_done(L)
            resid.append(read(blocks, x).astype(np.float16))
            acts.append(act.astype(np.float16))
            heads.append(hv.reshape(n, -1).astype(np.float16))
            a_vec.append(a.astype(np.float16))
            m_vec.append(m.astype(np.float16))
            a_norm.append(np.linalg.norm(a, axis=-1))
            m_norm.append(np.linalg.norm(m, axis=-1))
            check_stop()
        out = read(blocks, x)
        st.pos += n
        one = np.ones((n, self.n_layer), np.float32)
        aw, hw = max(a.shape[1] for a in acts), max(h.shape[1] for h in heads)
        rec.add("resid", np.stack(resid, 1))
        rec.add("act", np.stack([np.pad(a, ((0, 0), (0, aw - a.shape[1]))) for a in acts], 1))
        rec.add("heads", np.stack([np.pad(h, ((0, 0), (0, hw - h.shape[1]))) for h in heads], 1))
        rec.add("a_vec", np.stack(a_vec, 1))
        rec.add("m_vec", np.stack(m_vec, 1))
        rec.add("a_div", one)
        rec.add("m_div", one)
        rec.add("attn_norm", np.stack(a_norm, 1).astype(np.float32))
        rec.add("mlp_norm", np.stack(m_norm, 1).astype(np.float32))
        rec.add("final_rms", self.final_scale(out).astype(np.float32))
        return self.final(out)


def _indexer_top_k(scores, k):
    """Pick the same tied keys as llama.cpp's GCC CPU partial_sort heap.

    The indexer's ReLU can leave several exact zeros at the cutoff. Sort the
    ordinary rows in NumPy and resolve only those boundary ties with a heap.
    """
    order = np.argsort(-scores, axis=-1, kind="stable")
    keep = order[:, :k].copy()
    lo = np.arange(len(scores))
    cutoff = scores[lo, order[:, k - 1]]
    tied = np.isfinite(cutoff) & (cutoff == scores[lo, order[:, k]])
    for row_id in np.flatnonzero(tied):
        row = scores[row_id]
        heap = list(range(k))

        def adjust(hole, item):
            start = hole
            child = 2 * hole + 1
            while child < k:
                if child + 1 < k and row[heap[child + 1]] <= row[heap[child]]:
                    child += 1
                heap[hole] = heap[child]
                hole = child
                child = 2 * hole + 1
            while hole > start:
                parent = (hole - 1) // 2
                if row[heap[parent]] <= row[item]:
                    break
                heap[hole] = heap[parent]
                hole = parent
            heap[hole] = item

        for j in range(k // 2 - 1, -1, -1):
            adjust(j, heap[j])
        for j in range(k, len(row)):
            if row[j] > row[heap[0]]:
                adjust(0, j)
        keep[row_id] = heap
    return keep


class GlmDsa(DeepSeek2):
    """GLM-5 / 5.1 / 5.2 (glm-dsa) and GLM-5.4 (glm-loop): DeepSeek2's latent attention and MoE with sparse
    attention: an indexer scores the earlier tokens and each token attends to the top_k best; some layers reuse the
    choice of the layer before. GLM-5.4 also runs a block of middle layers twice: the second time a layer attends to
    the keys it made the first time (the same top_k) plus its own new ones within a sliding window. Each cycle's
    change is scaled by a learned gate (0 … 1) read from the cycle's input. The draft-token layer is skipped."""
    moe_gating = "sigmoid"

    def __init__(self, T, meta, arch):
        super().__init__(T, meta, arch)
        g = self.g
        physical = self.n_layer - int(g("nextn_predict_layers") or 0)
        start, end = (int(g("loop.start") or 0), int(g("loop.end") or 0)) if arch == "glm-loop" else (0, 0)
        if arch == "glm-loop" and (int(g("loop.count") or 0) != 2 or not 0 <= start < end < physical):
            raise ValueError("This GLM loop layout isn't one the tracer knows (it needs two cycles).")
        self.start, self.end, self.width = start, end, end - start
        self.phys = list(range(end)) + list(range(start, end)) + list(range(end, physical)) if self.width else \
            list(range(physical))
        self.n_layer = len(self.phys)
        for name in ("n_head_l", "n_kv_l", "swa_l"):
            setattr(self, name, [getattr(self, name)[p] for p in self.phys])
        if self.width:
            self.attribution_exact = False
        self.idx_heads = int(g("attention.indexer.head_count"))
        self.idx_dim = int(g("attention.indexer.key_length"))
        self.top_k = int(g("attention.indexer.top_k"))
        types = g("attention.indexer.types")
        if types is None:                                              # llama.cpp's defaults for these files
            long = int(g("context_length") or 0) >= 1048576
            types = [int(L < 2 or (L - 2) % 4 == 0) if long else 1 for L in range(physical)]
        self.own_indexer = [bool(types[p]) for p in self.phys]

    def tensor_name(self, L, part):
        return f"blk.{self.phys[L]}.{part}"

    def again(self, L):
        """Is this visit a layer's second run of the loop?"""
        return self.end <= L < self.end + self.width

    def head_layout(self, L):
        layout = super().head_layout(L)
        here, there = f"blk.{L}.", f"blk.{self.phys[L]}."
        layout["out"] = layout["out"].replace(here, there, 1)
        for read in layout["reads"]:
            read[0] = read[0].replace(here, there, 1)
        return layout

    def pre_ffn_norm(self, L):
        return f"blk.{self.phys[L]}.ffn_norm.weight"

    def moe_layout(self):
        out = super().moe_layout()
        for L in out:
            out[L]["blk"] = self.phys[L]
        return out

    # ---- which earlier tokens a layer may read
    def _index(self, L, h, pos, st):
        """[n, tokens] True where the indexer did not pick that token (None while everything fits in top_k)."""
        n, H, D = len(pos), self.idx_heads, self.idx_dim
        q = _rms(self.lin(h, L, "attn_q_a"), self.w(L, "attn_q_a_norm.weight"), self.eps)
        q = self.lin(q, L, "indexer.attn_q_b").reshape(n, H, D)
        k = _layernorm(self.lin(h, L, "indexer.attn_k"), self.w(L, "indexer.k_norm.weight"),
                       self.w(L, "indexer.k_norm.bias"), 1e-12)
        at = np.asarray(pos, np.float64) * self.rope_pos_scale       # rotated in adjacent pairs, like the rest
        q, k = _rope_norm(q, at, self.n_rot, self.base), _rope_norm(k[:, None, :], at, self.n_rot, self.base)[:, 0]
        S = st.L[L]
        S["I"] = k if "I" not in S else np.concatenate([S["I"], k])
        t = len(S["I"])
        if t <= self.top_k:
            return None
        weight = self.lin(h, L, "indexer.proj") * np.float32(1.0 / math.sqrt(D * H))             # [n, H]
        qk = np.maximum(q.reshape(n * H, D) @ S["I"].T, 0).reshape(n, H, t)
        score = np.einsum("nht,nh->nt", qk, weight)
        score = np.where(np.arange(t)[None] > np.asarray(pos)[:, None], -np.inf, score)
        dropped = np.ones((n, t), bool)
        np.put_along_axis(dropped, _indexer_top_k(score, self.top_k), False, -1)
        return dropped

    def mixer(self, L, h, pos, st, rec):
        if not self.again(L):
            if self.own_indexer[L]:
                self.pick = self._index(L, h, pos, st)
            self.picks[L] = self.pick                                  # layers without an indexer reuse the last one
        return super().mixer(L, h, pos, st, rec)

    def extra_mask(self, L, qp, kp):
        return self.picks.get(L)

    def attend(self, L, q, k, v, pos, st, rec):
        if not self.again(L):
            return super().attend(L, q, k, v, pos, st, rec)
        S, first = st.L[L], st.L[L - self.width]
        S["K"] = k if "K" not in S else np.concatenate([S["K"], k])
        S["V"] = v if "V" not in S else np.concatenate([S["V"], v])
        K, V = np.concatenate([first["K"], S["K"]]), np.concatenate([first["V"], S["V"]])
        kp, qp = first["P"][None, :], np.asarray(pos)[:, None]
        causal = kp > qp
        picked = self.picks.get(L - self.width)
        window = causal | ((qp - kp) >= self.swa)
        mask = np.concatenate([causal if picked is None else causal | picked, window], 1)
        s = np.matmul(q.transpose(1, 0, 2), K.transpose(1, 2, 0)) * np.float32(self.attn_scale)
        p = _softmax_rows(np.where(mask[None], -np.inf, s))
        if not getattr(rec, "null", False):
            t = len(first["K"])
            _record_attention(rec, L, p[..., :t] + p[..., t:])          # both sets of keys belong to the same tokens
        return np.matmul(p, V.transpose(1, 0, 2)).transpose(1, 0, 2).astype(np.float32)

    # ---- the layers, with the loop's gates
    def block(self, L, x, pos, st, rec):
        if L == 0:
            self.picks, self.pick = {}, None
        if self.width and L in (self.start, self.end):
            cycle = int(L == self.end)
            normed = _rms(x, None, float(np.finfo(np.float32).eps))
            beta = normed @ self.T[f"loop_gate_{cycle}.weight"].reshape(-1) + self.T[f"loop_gate_{cycle}.bias"].reshape(-1)
            self.cycle_input, self.beta = x, _sigmoid(beta)[:, None].astype(np.float32)
        a, hv = self.mixer(L, self.norm(x, self.w(L, "attn_norm.weight")), pos, st, rec)
        y = x + a
        act, m = self.ffn(L, self.norm(y, self.w(L, "ffn_norm.weight")), rec)
        y = y + m
        if self.width and L + 1 in (self.end, self.end + self.width):
            y = self.cycle_input + (y - self.cycle_input) * self.beta
        one = np.ones(len(x), np.float32)
        return y.astype(np.float32), act, hv, a, m, one, one


# architecture name in the GGUF -> class. Aliases are families llama.cpp builds with the same graph.
ARCHS = {
    "llama": Llama, "granite": Granite, "granitemoe": Granite,
    "qwen2": Qwen2, "qwen3": Qwen2, "qwen3vl": Qwen3VL, "phi3": Phi3,
    "qwen2moe": Qwen2, "qwen3moe": Qwen3Moe, "olmoe": OLMoE,
    "deepseek2": DeepSeek2, "gpt-oss": GptOss, "glm4": Glm4, "glm4moe": Glm4,
    "lfm2": Lfm, "lfm3": Lfm,
    "mamba": SSM, "mamba2": SSM, "jamba": Jamba, "granitehybrid": GraniteHybrid, "nemotron_h": NemotronH,
    "nemotron_h_moe": NemotronHMoe,
    "falcon-h1": FalconH1, "mistral3": Mistral3, "rwkv6": Rwkv6, "rwkv7": Rwkv7,
    "llama4": Llama4,
    "gemma": Gemma, "gemma2": Gemma2, "gemma3": Gemma3, "gemma3n": Gemma3n,
    "command-r": CommandR, "starcoder2": StarCoder2, "olmo2": Olmo2,
    "qwen35": Qwen35, "qwen3next": Qwen35,
    "qwen4exp": Qwen4Exp, "glm-dsa": GlmDsa, "glm-loop": GlmDsa, "nemochonk": NemoChonk, "inkling2": Inkling2, "inkling2_loop": Inkling2, "gemma4": Gemma4, "qwen35moe": Qwen35Moe, "muse-glimmer": MuseGlimmer, "mistral4": DeepSeek2,     # llama.cpp builds it the same way
}


def _check_weight_scales(T):
    """Some files (NVFP4, some QAT models) store a multiplier for a weight in a separate "<name>.scale" tensor.
    LazyWeights and the loaders multiply it in; a scale of a kind they don't know is refused instead of ignored.
    (Gemma 4's router scale works per input number, so its engine applies that one itself.)"""
    for name in list(T.keys()):
        base, _, kind = name.rpartition(".")
        if kind not in ("scale", "input_scale") or f"{base}.weight" not in T or base.endswith("ffn_gate_inp") \
                or base == "per_layer_token_embd":
            continue
        if name not in _scale_names(T, f"{base}.weight"):
            raise ValueError(f"This file multiplies some weights by separate scale tensors (e.g. {name}) in a way "
                             "the Python tracer doesn't know, so its numbers would be wrong. Use the llama.cpp chat.")


def _scaled_weights(T):
    """Names of the weights that are multiplied by a scale tensor (editing those directly would be off by it)."""
    return {n for n in list(T.keys()) if _scale_names(T, n)}


def _apply_scales(T):
    """Multiply the scales into weights held in memory (LazyWeights does this itself as it unpacks)."""
    if not isinstance(T, LazyWeights):
        for name in _scaled_weights(T):
            for n in _scale_names(T, name):
                T[name] = _apply_scale(T[name], T[n]).astype(np.float32, copy=False)
    return T


def build(T, meta):
    _check_weight_scales(T)
    scaled = _scaled_weights(T)
    T = _apply_scales(T)
    arch = meta.get("general.architecture")
    if arch not in ARCHS:
        raise ValueError(f"Chat tracing doesn't support the '{arch}' architecture yet "
                         f"(supported: {', '.join(sorted(ARCHS))}).")
    model = ARCHS[arch](T, meta, arch)
    model.scaled = scaled
    return model


def load_file(path, log=lambda m: None, lowmem_budget="auto"):
    """Model + tokenizer straight from a .gguf file (no workspace): used by the tests.
    lowmem_budget: 'auto' (default) picks LazyWeights automatically when eager FP32 would exceed 35% of the app RAM budget;
    pass False/0 to force eager loading, or an integer byte budget for explicit low-memory caching."""
    reader = core.open_gguf(Path(path))[0]          # split files, large vocabularies and the newer weight formats
    meta = {k: core.json_safe(v) for k, v in core.read_metadata(reader).items()}
    if lowmem_budget == "auto":
        fp32_bytes = 0
        for t in reader.tensors:
            sh = _natural_shape(t)
            if sh:
                fp32_bytes += int(np.prod(sh)) * 4
        budget = core.effective_ram_budget_bytes()
        if fp32_bytes > 0.35 * budget:
            lowmem_budget = min(2 * 1024 ** 3, max(256 * 1024 ** 2, int(0.18 * budget)))
            log(f"Auto low-memory mode enabled ({fp32_bytes / 1e9:.1f} GB FP32 > 35% of {budget / 1e9:.1f} GB app RAM budget; cache={lowmem_budget / 1e6:.0f} MB).")
        else:
            lowmem_budget = None
    elif not lowmem_budget:
        lowmem_budget = None
    return build_file_model(reader, meta, lowmem_budget), make_tokenizer(meta), meta


def build_file_model(reader, meta, lowmem_budget=None, *, retain_cache=False):
    """Build from a GGUF header already opened by the Study tab or file loader."""
    if lowmem_budget is not None:
        ot = {t.name: t for t in reader.tensors}
        T = LazyWeights(ot, list(ot), {n: _natural_shape(t) for n, t in ot.items()}, budget=lowmem_budget,
                        retain_cache=retain_cache)
        T._reader = reader
    else:
        T = {t.name: np.ascontiguousarray(core.full_tensor(t), dtype=np.float32) for t in reader.tensors}
        T = {n: a.reshape(_unpadded(a.shape)) for n, a in T.items()}
    return build(T, meta)


# ============================================================== loaded model cache

_MODEL = {"key": None, "model": None, "tok": None, "meta": None}
_MLOCK = threading.Lock()


def _key(ws, which):
    d = core.workspace_dir(ws)
    return (ws, which, list(_ws_stamp(d)) if which == "edited" else core.load_info(d).get("file_mtime_ns"))


def status(ws):
    """Can this workspace be traced, how much memory would it need, and is it loaded?"""
    d = core.workspace_dir(ws)
    meta = core.load_user_metadata(d)
    arch = meta.get("general.architecture")
    n, active = _sizes(ws)
    ram = core.total_ram()
    reason = None
    lowmem = needs_lowmem(n)
    if arch not in ARCHS:
        reason = f"The '{arch}' architecture isn't supported by the tracer yet (supported: {', '.join(sorted(ARCHS))})."
    elif meta.get("tokenizer.ggml.model") not in TOKENIZERS:
        reason = (f"The tracer can't tokenize for this model yet: its tokenizer type is {meta.get('tokenizer.ggml.model')!r} "
                  f"(supported: {', '.join(sorted(TOKENIZERS))}).")
    elif meta.get("tokenizer.ggml.model") == "gpt2" and meta.get("tokenizer.ggml.pre") not in PRE_ALL:
        reason = (f"The tracer can't tokenize for this model yet: its splitting rule '{meta.get('tokenizer.ggml.pre')}' "
                  f"isn't implemented (supported: {', '.join(sorted(PRE_ALL))}).")
    loaded = None
    k = _MODEL["key"]
    if k and k[0] == ws:
        loaded = k[1] if k == _key(ws, k[1]) else None
    note = None
    if lowmem:
        sec = active / UNPACK_RATE
        note = (f"Big model ({n / 1e9:.1f}B weights; {active / 1e9:.1f}B used per token): it runs in low-memory mode. "
                f"The weights stay compressed in the file and are unpacked as each layer needs them, so expect "
                f"roughly {sec:.0f} s per token{' (fewer once parts are cached)' if n * 4 < 2 * 0.45 * (ram or 0) else ''}. "
                f"Fine for short questions; long chats take a while.")
    return {"supported": reason is None, "reason": reason, "architecture": arch,
            "need_gb": round(min(n * 4, 0.45 * (ram or 8e9)) / 1e9, 1) if lowmem else round(n * 4 / 1e9, 1),
            "ram_gb": round(ram / 1e9) if ram else None, "loaded": loaded, "lowmem": lowmem, "note": note,
            "params_b": round(n / 1e9, 2)}


FORCE_LOWMEM = False      # tests set this to run small models through the low-memory path


def needs_lowmem(n_params):
    ram = core.total_ram() or 8e9
    return FORCE_LOWMEM or n_params * 4 > 0.5 * ram


def ready_for(ws, tid):
    info, _ = _open_trace(ws, tid)
    return _MODEL["key"] == _key(ws, info["weights"])


def trace_weights(ws, tid):
    return _open_trace(ws, tid)[0]["weights"]


def get_model(ws, which="edited", log=print):
    key = _key(ws, which)
    with _MLOCK:
        if _MODEL["key"] == key:
            return _MODEL["model"], _MODEL["tok"]
        _MODEL.update(key=None, model=None, tok=None, meta=None)
        gc.collect()
        t0 = time.time()
        log(f"Loading the {'workspace (with your edits)' if which == 'edited' else 'original'} weights into memory…")
        n, active = _sizes(ws)
        lowmem = needs_lowmem(n)
        if lowmem:
            log(f"Low-memory mode: {n / 1e9:.1f}B weights stay compressed and are unpacked when needed")
            T, meta = _load_lazy(ws, which, log)
        else:
            T, meta = _load(ws, which, log)
        model = build(T, meta)
        tok = make_tokenizer(meta)
        if lowmem:
            log(f"Model ready in {time.time() - t0:.0f} s (cache limit {T.budget / 1e9:.1f} GB)")
        else:
            log(f"Model ready in {time.time() - t0:.0f} s ({sum(a.nbytes for a in T.values()) / 1e9:.1f} GB in memory)")
            core.release_sources()
        _MODEL.update(key=key, model=model, tok=tok, meta=meta)
        return model, tok


def unload():
    with _MLOCK:
        _MODEL.update(key=None, model=None, tok=None, meta=None)
    gc.collect()


# ============================================================== run (prefill + generation) with recording

def _logits(model, xf):
    return model.logits(xf)


def _record_preds(rec, logits, targets):
    """top-k, log-sum-exp and the log-probability of the known next token for each row of logits."""
    m = logits.max(-1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(logits - m).sum(-1))).astype(np.float32)
    k = np.argpartition(-logits, TOPK, axis=-1)[:, :TOPK]
    kv = np.take_along_axis(logits, k, -1)
    o = np.argsort(-kv, -1)
    rec.add("top_ids", np.take_along_axis(k, o, -1).astype(np.int32))
    rec.add("top_lp", (np.take_along_axis(kv, o, -1) - lse[:, None]).astype(np.float32))
    tl = np.array([logits[i, t] - lse[i] if t >= 0 else np.nan for i, t in enumerate(targets)], dtype=np.float32)
    rec.add("next_lp", tl)


def _sample(logits, temperature, top_p, top_k, rng):
    if temperature <= 0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64) / temperature
    if top_k and 0 < top_k < len(z):
        kth = np.partition(z, -top_k)[-top_k]
        z = np.where(z < kth, -np.inf, z)
    p = np.exp(z - z.max())
    p /= p.sum()
    if top_p and top_p < 1:
        order = np.argsort(-p)
        cum = np.cumsum(p[order])
        keep = order[:max(1, int(np.searchsorted(cum, top_p) + 1))]
        q = np.zeros_like(p)
        q[keep] = p[keep]
        p = q / q.sum()
    return int(rng.choice(len(p), p=p))


def run(model, tok, prompt_ids, max_new=256, temperature=0.0, top_p=1.0, top_k=0, seed=0, emit=None, cancel=None, log=print):
    """Prefill the prompt, then generate. Returns (all token ids, number of prompt tokens, recorder, timings)."""
    if len(prompt_ids) + max_new > MAX_POSITIONS:
        raise ValueError(f"Too long: the prompt has {len(prompt_ids)} tokens; with {max_new} new ones that is over "
                         f"{MAX_POSITIONS}. Start a new chat or ask for fewer tokens.")
    rng = np.random.default_rng(seed)
    st, rec = State(model.n_layer), Recorder()
    t0 = time.time()
    out_ids = list(prompt_ids)
    step = 64
    xf = None
    for s0 in range(0, len(prompt_ids), step):
        chunk = prompt_ids[s0:s0 + step]
        xf = model.forward(chunk, st, rec)
        targets = [prompt_ids[s0 + i + 1] if s0 + i + 1 < len(prompt_ids) else -1 for i in range(len(chunk))]
        lg = _logits(model, xf)
        _record_preds(rec, lg[:-1] if targets[-1] < 0 else lg, targets[:-1] if targets[-1] < 0 else targets)
        log(f"Read {min(s0 + step, len(prompt_ids))}/{len(prompt_ids)} prompt tokens")
    last = lg[-1]
    t_prompt = time.time() - t0
    t1 = time.time()
    n_gen = 0
    for i in range(max_new):
        y = _sample(last, temperature, top_p, top_k, rng)
        _record_preds(rec, last[None], [y])                 # the prediction row for the previous position
        out_ids.append(y)
        n_gen += 1
        if emit:
            emit({"id": y, "text": tok.texts[y]})
        if tok.is_stop(y) or (cancel is not None and cancel.is_set()) or i == max_new - 1:
            break
        xf = model.forward([y], st, rec)
        last = _logits(model, xf)[-1]
    t_gen = time.time() - t1
    return out_ids, len(prompt_ids), rec, {"prompt_s": round(t_prompt, 2), "gen_s": round(t_gen, 2), "n_gen": n_gen,
                                           "tok_per_s": round(n_gen / t_gen, 2) if t_gen > 0 else None}


# ============================================================== traces on disk

def traces_dir(ws):
    return core.workspace_dir(ws) / "traces"


def _pack(model, rec):
    arr = {k: np.concatenate(v) for k, v in rec.cols.items()}
    n = arr["act"].shape[0]
    for k in ("top_ids", "top_lp", "next_lp"):
        arr[k] = arr[k][:n]
    return arr


def chat(ws, messages, max_new=256, temperature=0.0, top_p=0.8, top_k=20, seed=0, thinking=False, which="edited",
         emit=None, cancel=None, log=print):
    """Run one chat turn and save its trace. messages: [{role, content}], last one from the user."""
    if not messages or messages[-1].get("role") != "user" or not str(messages[-1].get("content", "")).strip():
        raise ValueError("Type a message")
    model, tok = get_model(ws, which, log)
    loaded = (_MODEL["meta"], _MODEL["key"])           # as loaded now: unloading during the reply must not lose it
    prompt = render_chat(loaded[0], messages, thinking)
    ids = prompt_ids(tok, prompt)
    log(f"Prompt: {len(ids)} tokens")
    all_ids, n_prompt, rec, timing = run(model, tok, ids, max_new, temperature, top_p, top_k, seed, emit, cancel, log)
    settings = {"max_new": max_new, "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed, "thinking": thinking}
    tid = _save_trace(ws, model, tok, messages, all_ids, n_prompt, rec, which, settings, timing, loaded)
    log(f"Reply: {timing['n_gen']} tokens at {timing['tok_per_s']} tokens/s. Trace saved as {tid}")
    return summary(ws, tid)


def trace_ids(ws, messages, all_ids, n_prompt, which="edited", settings=None, log=print):
    """Save the trace of a reply written elsewhere (e.g. by llama.cpp): prompt + reply are read in one pass, which
    records exactly what generating them token by token would have (same positions, same predictions)."""
    model, tok = get_model(ws, which, log)
    loaded = (_MODEL["meta"], _MODEL["key"])
    all_ids = [int(i) for i in all_ids]
    if len(all_ids) > MAX_POSITIONS:
        raise ValueError(f"Too long: {len(all_ids)} tokens (at most {MAX_POSITIONS})")
    st, rec = State(model.n_layer), Recorder()
    t0 = time.time()
    n = len(all_ids) - 1
    for s0 in range(0, n, 64):
        chunk = all_ids[s0:min(s0 + 64, n)]
        lg = _logits(model, model.forward(chunk, st, rec))
        _record_preds(rec, lg, all_ids[s0 + 1:s0 + 1 + len(chunk)])
    dt = time.time() - t0
    timing = {"prompt_s": round(dt, 2), "gen_s": 0.0, "n_gen": len(all_ids) - n_prompt, "tok_per_s": None, "replayed": True}
    return _save_trace(ws, model, tok, messages, all_ids, n_prompt, rec, which, settings or {}, timing, loaded)


def _save_trace(ws, model, tok, messages, all_ids, n_prompt, rec, which, settings, timing, loaded=None):
    meta, key = loaded or (_MODEL["meta"], _MODEL["key"])
    arr = _pack(model, rec)
    reply_ids = all_ids[n_prompt:]
    reply = tok.decode([i for i in reply_ids if not tok.is_stop(i)])
    tid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    out = traces_dir(ws) / tid
    tmp = traces_dir(ws) / (tid + ".partial")         # written whole, then renamed: a failed save leaves no half trace
    tmp.mkdir(parents=True, exist_ok=True)
    np.savez(tmp / "trace.npz", **arr)
    info = {"id": tid, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "messages": messages, "reply": reply,
            "ids": [int(i) for i in all_ids], "n_prompt": n_prompt, "weights": which,
            "edited_tensors": meta.get("_edited_tensors", []) if which == "edited" else [],
            "settings": settings,
            "timing": timing, "architecture": model.name, "n_layer": model.n_layer,
            "kinds": model.kinds() if hasattr(model, "kinds") else None, "weights_key": key[2],
            "moe": {str(L): v for L, v in model.moe_layout().items()}}
    try:
        (tmp / "trace.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return tid


_TRACES = {}


def _open_trace(ws, tid):
    if not re.fullmatch(r"[\w-]+", tid or ""):
        raise ValueError("Bad trace id")
    p = traces_dir(ws) / tid
    if not (p / "trace.json").is_file():
        raise FileNotFoundError(f"No trace {tid!r}")
    key = (ws, tid)
    if key not in _TRACES:
        while len(_TRACES) >= 3:
            _TRACES.pop(next(iter(_TRACES)))
        info = json.loads((p / "trace.json").read_text(encoding="utf-8"))
        with np.load(p / "trace.npz") as z:                      # read once; NpzFile re-reads the zip on every access
            arrays = {k: z[k] for k in z.files}
        _TRACES[key] = (info, arrays)
    return _TRACES[key]


def neuron_ref(info, A, pos, L, j):
    """What column j of the recorded activations of layer L is at position pos, and where its weights are.
    Dense layer: neuron j. MoE layer: slot j // ffe holds the expert chosen at that rank for this token."""
    m = (info.get("moe") or {}).get(str(L))
    if not m:
        return {"expert": None, "local": j, "label": f"#{j}",
                "links": {"down": [f"blk.{L}.ffn_down.weight", "col", j], "up": [f"blk.{L}.ffn_up.weight", "row", j],
                          "gate": [f"blk.{L}.ffn_gate.weight", "row", j]}}
    k, ffe, D = m["k"], m["ffe"], m["D"]
    if j < k * ffe:
        s, jl = divmod(j, ffe)
        e = int(A[f"moe{L}_ids"][pos][s])
        up, gate = ([f"blk.{L}.ffn_gate_up_exps.weight", "row", e * 2 * ffe + ffe + jl],
                    [f"blk.{L}.ffn_gate_up_exps.weight", "row", e * 2 * ffe + jl]) if m.get("fused") else (
                    [f"blk.{L}.ffn_up_exps.weight", "row", e * ffe + jl], [f"blk.{L}.ffn_gate_exps.weight", "row", e * ffe + jl])
        return {"expert": e, "local": jl, "slot": s, "weight": float(A[f"moe{L}_w"][pos][s]), "label": f"expert {e} · #{jl}",
                "links": {"down": [f"blk.{L}.ffn_down_exps.weight", "col", jl, e * D, D], "up": up, "gate": gate}}
    jl = j - k * ffe
    return {"expert": -1, "local": jl, "label": f"shared · #{jl}",
            "links": {"down": [f"blk.{L}.ffn_down_shexp.weight", "col", jl], "up": [f"blk.{L}.ffn_up_shexp.weight", "row", jl],
                      "gate": [f"blk.{L}.ffn_gate_shexp.weight", "row", jl]}}


def neuron_over_trace(ws, tid, layer, neuron, expert=None):
    """Activation of one MLP neuron at every position of a trace (for highlighting tokens). In an MoE layer,
    neuron = the neuron inside `expert` (-1 = shared expert); positions that didn't use that expert show 0."""
    info, A = _open_trace(ws, tid)
    act = A["act"]
    m = (info.get("moe") or {}).get(str(layer))
    if m and expert is not None:
        ids, ffe, k = A[f"moe{layer}_ids"], m["ffe"], m["k"]
        width = m.get("ffs", 0) if expert == -1 else ffe
        if not (-1 <= expert < m["E"]) or (expert == -1 and not width):
            raise ValueError(f"Expert must be 0–{m['E'] - 1}" + (" or -1 (shared)" if m.get("ffs") else ""))
        if not 0 <= neuron < width:
            raise ValueError(f"Neuron must be 0–{width - 1}")
        a = np.zeros(act.shape[0], np.float32)
        for p in range(act.shape[0]):
            if expert == -1:
                a[p] = act[p, layer, k * ffe + neuron]
            else:
                hit = np.nonzero(ids[p] == expert)[0]
                if len(hit):
                    a[p] = act[p, layer, hit[0] * ffe + neuron]
        return {"layer": layer, "neuron": neuron, "expert": expert, "act": [round(float(x), 4) for x in a],
                "max": float(np.abs(a).max()) if len(a) else 0.0, "used": int((a != 0).sum())}
    if not (0 <= layer < act.shape[1] and 0 <= neuron < act.shape[2]):
        raise ValueError(f"Layer must be 0–{act.shape[1] - 1} and neuron 0–{act.shape[2] - 1}")
    a = act[:, layer, neuron].astype(np.float32)
    return {"layer": layer, "neuron": neuron, "act": [round(float(x), 4) for x in a],
            "max": float(np.abs(a).max()) if len(a) else 0.0}


def _trace_tests(ws):
    """trace id -> name of the saved test that made it (Test tab)."""
    d = core.workspace_dir(ws) / "tests"
    out = {}
    for p in d.glob("*.json") if d.is_dir() else []:
        if p.name.endswith(".checks.json"):
            continue
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for x in t.get("items", []):
            if x.get("trace"):
                out[x["trace"]] = t.get("name") or t.get("id")
    return out


def list_traces(ws):
    root = traces_dir(ws)
    out = []
    from_tests = _trace_tests(ws)
    if root.is_dir():
        for p in sorted(root.iterdir(), reverse=True):
            j = p / "trace.json"
            if j.is_file():
                try:
                    info = json.loads(j.read_text(encoding="utf-8"))
                except Exception:
                    continue
                user = next((m["content"] for m in reversed(info["messages"]) if m["role"] == "user"), "")
                test = from_tests.get(info["id"])
                replayed = bool((info.get("timing") or {}).get("replayed"))
                out.append({"id": info["id"], "created": info["created"], "question": user[:120], "reply": info["reply"][:120],
                            "weights": info["weights"], "n_tokens": len(info["ids"]), "edited": bool(info.get("edited_tensors")),
                            "source": "test" if test else ("replayed" if replayed else "chat"), "test": test,
                            "replayed": replayed})
    return out


def delete_trace(ws, tid):
    _open_trace(ws, tid)
    _TRACES.pop((ws, tid), None)
    gc.collect()
    shutil.rmtree(traces_dir(ws) / tid, ignore_errors=True)
    return {"ok": True}


def summary(ws, tid):
    """Everything the chat view needs for a trace, except per-position details."""
    info, A = _open_trace(ws, tid)
    v = ic.vocab(ws)
    ids = info["ids"]
    n = A["act"].shape[0]                           # positions traced = len(ids) - 1
    act = A["act"]
    npr = info["n_prompt"]
    reply_pos = np.arange(max(0, npr - 1), n)
    heat = np.abs(act[reply_pos].astype(np.float32)).mean(0) if len(reply_pos) else np.zeros(act.shape[1:], np.float32)
    toks = []
    for i, t in enumerate(ids):
        p = i - 1                                   # position whose prediction produced this token
        toks.append({"id": int(t), "text": v["texts"][t] if t < len(v["texts"]) else f"<{t}>", "reply": i >= npr,
                     "p": float(np.exp(A["next_lp"][p])) if 0 <= p < n and np.isfinite(A["next_lp"][p]) else None,
                     "top1": int(A["top_ids"][p][0]) if 0 <= p < n else None})
    moe = info.get("moe") or {}
    expert_heat = None
    if moe:                                          # how much weight each expert got over the reply
        Emax = max(m["E"] for m in moe.values())
        eh = np.zeros((info["n_layer"], Emax), np.float32)
        for Ls, m in moe.items():
            L = int(Ls)
            ids, w = A[f"moe{L}_ids"][reply_pos], A[f"moe{L}_w"][reply_pos]
            np.add.at(eh[L], ids.ravel(), w.ravel())
        expert_heat = eh / max(1, len(reply_pos))
    return {**{k: info[k] for k in ("id", "created", "messages", "reply", "n_prompt", "weights", "edited_tensors",
                                     "settings", "timing", "architecture", "n_layer")},
            "moe": moe, "expert_heat": _b64(expert_heat) if expert_heat is not None else None,
            "expert_shape": list(expert_heat.shape) if expert_heat is not None else None,
            "tokens": toks, "n_positions": int(n), "ff": int(act.shape[2]),
            "heat": _b64(heat), "heat_shape": list(heat.shape),
            "attn_norm": A["attn_norm"].round(3).tolist(), "mlp_norm": A["mlp_norm"].round(3).tolist(),
            "kinds": info.get("kinds"), "stale": _stale(ws, info)}


def _stale(ws, info):
    """True when the weights changed after this trace was recorded (its pushes would then mix old and new)."""
    try:
        return info.get("weights_key") != _key(ws, info["weights"])[2]
    except Exception:
        return False


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def token_kind(text, token_type=None):
    """A visible token category. Model probabilities do not classify whole replies."""
    if token_type in (2, 3, 4, 5, 6):
        return {2: "Unknown token", 3: "Control token", 4: "User-defined token",
                5: "Unused token", 6: "Byte token"}[token_type]
    if not text or text.isspace():
        return "Whitespace"
    stripped = text.strip()
    if stripped.isnumeric():
        return "Number"
    if any(c.isalpha() for c in stripped):
        return "Text"
    return "Punctuation or symbol"


def attribute(model, A, pos, target):
    """Direct logit attribution at one position: how much each part of the model added to the target's score.
    A: the recorded arrays (a trace, or a Recorder's columns joined). Every number is exact, not an estimate:
        score = embedding + constant + sum over layers (mixer push + MLP push)
        MLP push of a layer   = sum of its neurons' pushes (+ the ffn_down bias)
        mixer push of a layer = sum of its heads' pushes   (+ the output bias)
    Output norms (Gemma, OLMo 2, LFM) and residual multipliers (Granite) are linear once their divisor is
    known, and the divisor is recorded, so they are included exactly. The score is before any final soft-cap."""
    act = A["act"][pos].astype(np.float32)                    # [L, ff]
    heads = A["heads"][pos].astype(np.float32)                # [L, H*hd]
    d = model.logit_direction(target, A["final_rms"][pos])
    rs = np.float32(model.res_scale)
    nd, hd_rows = np.zeros_like(act), []
    for L in range(model.n_layer):
        pa, pf = model.post_norm_names(L)
        dm = model.mlp_direction(L, d * rs * (model.T[pf] / A["m_div"][pos, L] if pf else 1), A, pos)
        down = model.mlp_down(L)
        if model.is_moe(L):                                  # chosen experts, slot by slot, each × its router weight
            ids, wts, sg = A[f"moe{L}_ids"][pos], A[f"moe{L}_w"][pos], float(A[f"moe{L}_sg"][pos])
            Dn = model.w(L, "ffn_down_exps.weight")
            ffe = Dn.shape[2]
            up = model.w(L, "ffn_latent_up.weight")          # latent experts: their output passes through this
            de = dm if up is None else dm @ up
            for s, e in enumerate(ids):
                wf = 1.0 if model.moe_weight_before else wts[s]          # Llama 4: the weight is already inside act
                nd[L, s * ffe:(s + 1) * ffe] = act[L, s * ffe:(s + 1) * ffe] * wf * (de @ Dn[e])
            ds = model.w(L, "ffn_down_shexp.weight")
            if ds is not None:
                o = len(ids) * ffe
                nd[L, o:o + ds.shape[1]] = act[L, o:o + ds.shape[1]] * sg * (dm @ ds)
        elif down is not None:
            nd[L, :down.shape[1]] = act[L, :down.shape[1]] * (dm @ down)
        da = model.mixer_direction(L, d * rs * (model.T[pa] / A["a_div"][pos, L] if pa else 1), A, pos)
        op = model.out_proj(L)
        H, dh = model.n_heads(L), model.head_dim(L)
        if op is not None and H * dh == op.shape[1]:
            hd_rows.append((heads[L][:H * dh].reshape(H, dh) * (da @ op).reshape(H, dh)).sum(1))
        else:
            hd_rows.append(np.zeros(max(H, 1), np.float32))
    layer_attn = A["a_vec"][pos].astype(np.float32) @ d
    layer_mlp = A["m_vec"][pos].astype(np.float32) @ d
    emb = float(A["resid"][pos][0].astype(np.float32) @ d) * model.embed_factor
    const = 0.0
    if model.norm_kind == "layer" and model.out_norm_b is not None:
        const += float(model.out_norm_b @ model.U[target]) / model.logit_scale
    if model.out_bias is not None:
        const += float(model.out_bias[target]) / model.logit_scale
    return {"act": act, "neuron_push": nd, "head_push": hd_rows, "layer_attn": layer_attn, "layer_mlp": layer_mlp,
            "embedding": emb, "constant": const, "logit": float(emb + const + layer_attn.sum() + layer_mlp.sum())}


def position_detail(ws, tid, pos, target=None, which=None, log=print):
    """Why the model predicted what it did at position `pos` (reading token pos, predicting token pos+1).
    target: the token id to explain (default: the token that really came next)."""
    info, A = _open_trace(ws, tid)
    n = A["act"].shape[0]
    if not 0 <= pos < n:
        raise ValueError(f"Position must be between 0 and {n - 1}")
    ids = info["ids"]
    model, tok = get_model(ws, which or info["weights"], log)
    v = ic.vocab(ws)
    if target is None:
        target = ids[pos + 1]
    target = int(target)
    if not 0 <= target < model.U.shape[0]:
        raise ValueError(f"Token id must be between 0 and {model.U.shape[0] - 1}")
    att = attribute(model, A, pos, target)
    act, nd, hd_rows = att["act"], att["neuron_push"], att["head_push"]
    layer_attn, layer_mlp, emb, logit = att["layer_attn"], att["layer_mlp"], att["embedding"], att["logit"]
    resid = A["resid"][pos].astype(np.float32)
    # logit lens: what the hidden state after each layer would predict
    lg = model.logits(model.final(resid))
    lens = []
    physical = getattr(model, "phys", list(range(model.n_layer)))
    visits = {}
    for L in range(lg.shape[0]):
        row = lg[L]
        m = row.max()
        lse = m + np.log(np.exp(row - m).sum())
        take = min(5, len(row))
        top = np.argpartition(-row, take - 1)[:take]
        top = top[np.argsort(-row[top])]
        layer = physical[L - 1] if L else None
        visit = visits[layer] = visits.get(layer, 0) + 1
        lens.append({"after": L, "layer": layer, "visit": visit,
                     "top": [ic._tok(v, int(i), float(np.exp(row[i] - lse))) for i in top],
                     "target_p": float(np.exp(row[target] - lse)),
                     "target_rank": int((row > row[target]).sum()) + 1})
    flat = nd.ravel()
    ff = nd.shape[1]
    pick = lambda idx: [{"layer": int(i // ff), "neuron": int(i % ff), "push": float(flat[i]), "act": float(act.ravel()[i]),
                         **neuron_ref(info, A, pos, int(i // ff), int(i % ff))} for i in idx]
    experts = {}
    for Ls, m in (info.get("moe") or {}).items():
        L = int(Ls)
        rp = A[f"moe{L}_router"][pos].astype(np.float32)
        top = np.argsort(-rp)[:8]
        experts[L] = {**m, "ids": [int(e) for e in A[f"moe{L}_ids"][pos]], "w": [round(float(x), 4) for x in A[f"moe{L}_w"][pos]],
                      "router_top": [[int(e), round(float(rp[e]), 4)] for e in top]}
    up = np.argsort(-flat)[:20]
    down = np.argsort(flat)[:20]
    loud = np.argsort(-np.abs(act.ravel()))[:20]
    heads_out = []
    for L, row in enumerate(hd_rows):
        for h, val in enumerate(row):
            heads_out.append({"layer": L, "head": h, "push": float(val)})
    heads_out.sort(key=lambda x: -abs(x["push"]))
    attn = {}
    for L in range(model.n_layer):
        if f"attn{L}_i" in A:
            I, W = A[f"attn{L}_i"][pos], A[f"attn{L}_w"][pos].astype(np.float32)   # [H, keep]
            attn[L] = [{"head": h, "top": [[int(j), round(float(w), 4)] for j, w in zip(I[h], W[h]) if 0 <= j <= pos and w > 0]}
                       for h in range(I.shape[0])]
    def kind(i):
        return token_kind(tok.piece(i), tok.types[i] if i < len(tok.types) else None)

    top = [{"id": int(i), "text": v["texts"][i], "p": float(np.exp(lp)), "kind": kind(int(i))}
           for i, lp in zip(A["top_ids"][pos], A["top_lp"][pos])]
    pushes = layer_attn + layer_mlp
    strongest = int(np.argmax(pushes))
    return {"pos": pos, "reading": ic._tok(v, ids[pos]), "actual_next": ic._tok(v, ids[pos + 1]),
            "target": ic._tok(v, target), "actual_kind": kind(ids[pos + 1]),
            "target_logit": logit, "top": top, "prediction_layer": physical[-1],
            "strongest_push": {"layer": physical[strongest], "score": float(pushes[strongest]), "step": strongest + 1},
            "attribution_exact": model.attribution_exact,
            "softcap_final": model.softcap_final,
            "embedding_push": emb + att["constant"], "layer_attn": layer_attn.tolist(), "layer_mlp": layer_mlp.tolist(),
            "neuron_push": _b64(nd), "neuron_act": _b64(act), "shape": list(act.shape),
            "top_up": pick(up), "top_down": pick(down), "loudest": pick(loud),
            "heads": heads_out[:24], "head_layout": {L: model.head_layout(L) for L in range(model.n_layer)},
            "kinds": model.kinds() if hasattr(model, "kinds") else None,
            "attention": attn, "lens": lens, "stale": _stale(ws, info), "experts": experts,
            "note": "The final output head makes the prediction. The logit lens applies that head to intermediate "
                    "states. Layer pushes estimate direct contributions using recorded activations and omit indirect "
                    "effects through later layers."}
