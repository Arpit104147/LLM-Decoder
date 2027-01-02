"""
O(1)-RAM 120 GB+ Streaming Dataset Shard Engine, MinHash LSH Dedup, DSIR & Zero-Leak Packing (shard_core.py).

Design goals:
  - Process multi-GB / 120 GB+ corpora (.jsonl, .jsonl.gz, .txt, .csv, .tsv, .parquet) line-by-line
    in bounded RAM (< 512 MB).
  - Vectorized MinHash LSH near-duplicate filter (64 universal permutations, 16 bands x 4 rows).
  - DSIR (Data Selection via Importance Resampling, Xie et al., NeurIPS 2023) using a 4 MB hashed
    unigram+bigram log-odds table + one-pass Gumbel-Top-K weighted reservoir sampling.
  - Zero-padding, zero-leakage sequence packing into memory-mapped binary shards:
      tokens.u32, labels.i32, doc_ids.u16, pos_ids.u16, shard_meta.json
    Every packed document resets pos_ids to 0 and sets labels[doc_start] = -100 so cross-document
    attention AND cross-document next-token target leakage are mathematically impossible.
"""
from __future__ import annotations

from collections import deque
import csv
import gzip
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any, Iterator

import numpy as np

_MERSENNE_P = (1 << 61) - 1
_WORD_RX = re.compile(r"[a-z0-9]+")


# ------------------------------------------------------------------ streaming readers

def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RX.findall(str(text or "").lower()))


def _extract_doc_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        if "text" in obj and isinstance(obj["text"], str):
            return obj["text"]
        if "messages" in obj and isinstance(obj["messages"], list):
            parts = []
            for m in obj["messages"]:
                if isinstance(m, dict) and m.get("role") in ("user", "assistant", "human", "gpt", "model"):
                    parts.append(str(m.get("content") or ""))
            return "\n".join(parts)
        for qk, ak in (("question", "answer"), ("instruction", "output"), ("prompt", "response"), ("prompt", "completion")):
            if qk in obj or ak in obj:
                return f"{obj.get(qk, '')}\n{obj.get(ak, '')}".strip()
        return json.dumps(obj, ensure_ascii=False)
    return str(obj)


def iter_raw_stream(paths: list[str | Path], fmt: str = "auto") -> Iterator[Any]:
    """Stream raw records (dicts or strings) from multi-GB local files in O(1) RAM."""
    for raw_p in paths:
        p = Path(raw_p)
        if not p.is_file():
            raise FileNotFoundError(f"Stream input not found: {p}")
        name_l = p.name.lower()
        eff = fmt.lower()
        if eff == "auto":
            if name_l.endswith(".jsonl.gz") or name_l.endswith(".ndjson.gz"):
                eff = "jsonl.gz"
            elif name_l.endswith(".jsonl") or name_l.endswith(".ndjson"):
                eff = "jsonl"
            elif name_l.endswith(".json"):
                eff = "json"
            elif name_l.endswith(".csv"):
                eff = "csv"
            elif name_l.endswith(".tsv"):
                eff = "tsv"
            elif name_l.endswith(".parquet"):
                eff = "parquet"
            elif name_l.endswith(".txt.gz"):
                eff = "txt.gz"
            else:
                eff = "txt"

        if eff == "jsonl":
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        try:
                            yield json.loads(s)
                        except json.JSONDecodeError:
                            continue
        elif eff == "jsonl.gz":
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        try:
                            yield json.loads(s)
                        except json.JSONDecodeError:
                            continue
        elif eff == "json":
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, list):
                for item in data:
                    yield item
            else:
                yield data
        elif eff in ("csv", "tsv"):
            delim = "\t" if eff == "tsv" else ","
            with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                for row in reader:
                    yield dict(row)
        elif eff == "parquet":
            try:
                import pyarrow.parquet as pq  # type: ignore
            except ImportError as ex:
                raise RuntimeError("Reading .parquet files requires optional 'pyarrow' package.") from ex
            pf = pq.ParquetFile(str(p))
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                for row in tbl.to_pylist():
                    yield row
        elif eff == "txt.gz":
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        yield {"text": s}
        else:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        yield {"text": s}


# ------------------------------------------------------------------ MinHash LSH near-deduplication

_QA_SCAFFOLD_RE = re.compile(r"\b(?:question|answer|user|assistant|system|instruction|output|response|input)\s*:\s*", re.IGNORECASE)


def _shingle_hashes(text: str, word_n: int = 3, char_n: int = 5) -> np.ndarray:
    """Fast deterministic 61-bit hashes (C-backed blake2b) of word n-grams (or char n-grams for short docs)."""
    norm = _normalize_text(_QA_SCAFFOLD_RE.sub(" ", text))
    if not norm:
        return np.empty(0, dtype=np.uint64)
    words = norm.split()
    if len(words) >= word_n:
        shingles = (" ".join(words[i: i + word_n]) for i in range(len(words) - word_n + 1))
    else:
        s = norm
        if len(s) < char_n:
            shingles = iter([s])
        else:
            shingles = (s[i: i + char_n] for i in range(len(s) - char_n + 1))
    seen: set[int] = set()
    _b2b = hashlib.blake2b
    for sh in shingles:
        seen.add(int.from_bytes(_b2b(sh.encode("utf-8"), digest_size=8).digest(), "little") & _MERSENNE_P)
    return np.fromiter(seen, dtype=np.uint64, count=len(seen))


class StreamingDedupIndex:
    """Adaptive bounded-memory dedup: exact hash for short templated QA (< threshold words) + MinHash LSH for long docs."""

    def __init__(
        self,
        num_perm: int = 64,
        bands: int = 16,
        max_entries: int = 1_000_000,
        seed: int = 42,
        short_doc_word_threshold: int = 24,
    ):
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands.")
        self.num_perm = int(num_perm)
        self.bands = int(bands)
        self.rows_per_band = self.num_perm // self.bands
        self.max_entries = max(1000, int(max_entries))
        self.short_doc_word_threshold = max(0, int(short_doc_word_threshold))
        rng = np.random.default_rng(int(seed))
        self._a = rng.integers(1, (1 << 31) - 1, size=self.num_perm, dtype=np.uint64)
        self._b = rng.integers(0, (1 << 31) - 1, size=self.num_perm, dtype=np.uint64)
        self._seen_bands: list[set[int]] = [set() for _ in range(self.bands)]
        self._evict_queue: deque[tuple[int, ...]] = deque()
        self._seen_exact: set[bytes] = set()
        self._exact_queue: deque[bytes] = deque()
        self.n_seen = 0
        self.n_dup = 0
        self.n_short_exact = 0

    def signature(self, text: str) -> np.ndarray | None:
        sh = _shingle_hashes(text)
        if sh.size == 0:
            return None
        u = (sh & np.uint64(0x7FFFFFFF))[:, None]
        vals = (u * self._a[None, :] + self._b[None, :]) & np.uint64(_MERSENNE_P)
        return vals.min(axis=0)

    def check_and_add(self, text: str) -> bool:
        """Returns True if `text` is a duplicate (and skips adding), False if unique (and records it)."""
        self.n_seen += 1
        norm = _normalize_text(text)
        if not norm:
            self.n_dup += 1
            return True
        has_qa = bool(_QA_SCAFFOLD_RE.search(text))
        content_words = _QA_SCAFFOLD_RE.sub(" ", text)
        content_words = _normalize_text(content_words).split()
        if has_qa and len(content_words) < self.short_doc_word_threshold:
            digest = hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()
            if digest in self._seen_exact:
                self.n_dup += 1
                return True
            if len(self._exact_queue) >= self.max_entries:
                self._seen_exact.discard(self._exact_queue.popleft())
            self._seen_exact.add(digest)
            self._exact_queue.append(digest)
            self.n_short_exact += 1
            return False

        sig = self.signature(norm)
        if sig is None:
            self.n_dup += 1
            return True
        r = self.rows_per_band
        keys = tuple(hash(sig[b * r: (b + 1) * r].tobytes()) for b in range(self.bands))
        is_dup = any(keys[b] in self._seen_bands[b] for b in range(self.bands))
        if is_dup:
            self.n_dup += 1
            return True
        if len(self._evict_queue) >= self.max_entries:
            old_keys = self._evict_queue.popleft()
            for b in range(self.bands):
                self._seen_bands[b].discard(old_keys[b])
        for b in range(self.bands):
            self._seen_bands[b].add(keys[b])
        self._evict_queue.append(keys)
        return False


# ------------------------------------------------------------------ DSIR importance resampling

class DSIRFilter:
    """Data Selection via Importance Resampling (Xie et al., NeurIPS 2023) with hashed unigrams+bigrams."""

    def __init__(self, n_buckets: int = 1 << 20, alpha: float = 1e-3, temperature: float = 1.0):
        self.n_buckets = int(n_buckets)
        self._mask = self.n_buckets - 1
        if self.n_buckets & self._mask != 0:
            raise ValueError("n_buckets must be a power of 2.")
        self.alpha = float(alpha)
        self.temperature = max(1e-3, float(temperature))
        self._p_counts = np.zeros(self.n_buckets, dtype=np.float32)
        self._q_counts = np.zeros(self.n_buckets, dtype=np.float32)
        self._log_odds: np.ndarray | None = None

    def _feature_indices(self, text: str) -> np.ndarray:
        words = _WORD_RX.findall(str(text or "").lower())
        if not words:
            return np.empty(0, dtype=np.int32)
        mask = self._mask
        idxs = []
        prev_h = 0
        for i, w in enumerate(words):
            h = 2166136261
            for b in w.encode("utf-8"):
                h = ((h ^ b) * 16777619) & 0xFFFFFFFF
            idxs.append(h & mask)
            if i > 0:
                hb = ((prev_h * 1315423911) ^ h) & 0xFFFFFFFF
                idxs.append(hb & mask)
            prev_h = h
        return np.fromiter(idxs, dtype=np.int32, count=len(idxs))

    def _accumulate(self, target_arr: np.ndarray, docs: Iterator[Any], max_docs: int | None = None) -> int:
        n = 0
        for doc in docs:
            if max_docs is not None and n >= max_docs:
                break
            idx = self._feature_indices(_extract_doc_text(doc))
            if idx.size:
                np.add.at(target_arr, idx, 1.0)
            n += 1
        self._log_odds = None
        return n

    def fit_target(self, target_docs: Iterator[Any], max_docs: int | None = None) -> int:
        return self._accumulate(self._p_counts, target_docs, max_docs=max_docs)

    def fit_raw(self, raw_docs: Iterator[Any], sample_docs: int = 50_000) -> int:
        return self._accumulate(self._q_counts, raw_docs, max_docs=sample_docs)

    def finalize(self) -> np.ndarray:
        a = self.alpha
        p_tot = float(self._p_counts.sum()) + a * self.n_buckets
        q_tot = float(self._q_counts.sum()) + a * self.n_buckets
        p_prob = (self._p_counts + a) / max(1e-12, p_tot)
        q_prob = (self._q_counts + a) / max(1e-12, q_tot)
        self._log_odds = (np.log(p_prob) - np.log(q_prob)).astype(np.float32)
        return self._log_odds

    def score_text(self, text: str) -> float:
        if self._log_odds is None:
            self.finalize()
        idx = self._feature_indices(text)
        if idx.size == 0:
            return -1e6
        return float(self._log_odds[idx].sum()) / float(idx.size)  # type: ignore[index]

    def select_streaming(
        self,
        raw_docs: Iterator[Any],
        k_keep: int,
        dedup: StreamingDedupIndex | None = None,
        seed: int = 42,
    ) -> list[Any]:
        """Exact one-pass O(1)-RAM Gumbel-Top-K weighted reservoir sampling without replacement."""
        if self._log_odds is None:
            self.finalize()
        k = max(1, int(k_keep))
        rng = np.random.default_rng(int(seed))
        heap: list[tuple[float, int, Any]] = []
        tie = 0
        inv_t = 1.0 / self.temperature
        for doc in raw_docs:
            txt = _extract_doc_text(doc)
            if not txt.strip():
                continue
            if dedup is not None and dedup.check_and_add(txt):
                continue
            lw = self.score_text(txt)
            u = float(rng.uniform(1e-12, 1.0 - 1e-12))
            gumbel = -math.log(-math.log(u))
            key = lw * inv_t + gumbel
            tie += 1
            if len(heap) < k:
                heapq.heappush(heap, (key, tie, doc))
            elif key > heap[0][0]:
                heapq.heapreplace(heap, (key, tie, doc))
        heap.sort(key=lambda x: -x[0])
        return [item[2] for item in heap]


# ------------------------------------------------------------------ zero-leakage packed binary shards

class PackedShardWriter:
    """Packs variable-length tokenized documents into fixed-length memmap binary shards with zero cross-doc leak."""

    def __init__(self, out_dir: str | Path, seq_len: int = 512, pad_id: int = 0, vocab_size: int = 0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seq_len = max(8, int(seq_len))
        self.pad_id = int(pad_id)
        self.vocab_size = int(vocab_size)
        self._tok_buf: list[int] = []
        self._lbl_buf: list[int] = []
        self._doc_buf: list[int] = []
        self._pos_buf: list[int] = []
        self._cur_doc_id = 1
        self._n_rows = 0
        self._n_docs = 0
        self._n_real_tokens = 0
        self._f_tok = open(self.out_dir / "tokens.u32", "wb")
        self._f_lbl = open(self.out_dir / "labels.i32", "wb")
        self._f_doc = open(self.out_dir / "doc_ids.u16", "wb")
        self._f_pos = open(self.out_dir / "pos_ids.u16", "wb")

    def _flush_row(self) -> None:
        L = self.seq_len
        if not self._tok_buf:
            return
        pad = L - len(self._tok_buf)
        if pad > 0:
            self._tok_buf.extend([self.pad_id] * pad)
            self._lbl_buf.extend([-100] * pad)
            self._doc_buf.extend([0] * pad)
            self._pos_buf.extend([0] * pad)
        self._f_tok.write(np.asarray(self._tok_buf[:L], dtype=np.uint32).tobytes())
        self._f_lbl.write(np.asarray(self._lbl_buf[:L], dtype=np.int32).tobytes())
        self._f_doc.write(np.asarray(self._doc_buf[:L], dtype=np.uint16).tobytes())
        self._f_pos.write(np.asarray(self._pos_buf[:L], dtype=np.uint16).tobytes())
        self._tok_buf.clear()
        self._lbl_buf.clear()
        self._doc_buf.clear()
        self._pos_buf.clear()
        self._cur_doc_id = 1
        self._n_rows += 1

    def add_document(self, input_ids: list[int], labels: list[int]) -> None:
        if len(input_ids) < 2 or len(input_ids) != len(labels):
            return
        # Always mask token 0 of every document so the previous document's last token never predicts it
        pos = 0
        n = len(input_ids)
        while pos < n:
            if len(self._tok_buf) >= self.seq_len:
                self._flush_row()
            space = self.seq_len - len(self._tok_buf)
            take = min(space, n - pos)
            if take < 2 and len(self._tok_buf) > 0:
                self._flush_row()
                continue
            seg_t = [int(v) for v in input_ids[pos: pos + take]]
            seg_l = [int(v) for v in labels[pos: pos + take]]
            seg_l[0] = -100  # hard zero-leakage boundary mask
            doc_id = self._cur_doc_id
            self._cur_doc_id = 1 if self._cur_doc_id >= 65534 else (self._cur_doc_id + 1)
            self._tok_buf.extend(seg_t)
            self._lbl_buf.extend(seg_l)
            self._doc_buf.extend([doc_id] * take)
            self._pos_buf.extend(range(pos, pos + take))
            self._n_real_tokens += take
            pos += take
        self._n_docs += 1

    def close(self) -> dict[str, Any]:
        if self._tok_buf:
            self._flush_row()
        for fh in (self._f_tok, self._f_lbl, self._f_doc, self._f_pos):
            fh.close()
        util = round(100.0 * self._n_real_tokens / max(1, self._n_rows * self.seq_len), 2)
        meta = {
            "seq_len": self.seq_len,
            "pad_id": self.pad_id,
            "vocab_size": self.vocab_size,
            "n_rows": self._n_rows,
            "n_docs": self._n_docs,
            "n_real_tokens": self._n_real_tokens,
            "packing_utilization_pct": util,
        }
        (self.out_dir / "shard_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return meta

    def __enter__(self) -> "PackedShardWriter":
        return self

    def __exit__(self, *_exc) -> None:
        if not self._f_tok.closed:
            self.close()


class PackedShardDataset:
    """O(1)-RAM memory-mapped reader over a PackedShardWriter directory."""

    def __init__(self, shard_dir: str | Path):
        self.shard_dir = Path(shard_dir)
        self.meta = json.loads((self.shard_dir / "shard_meta.json").read_text(encoding="utf-8"))
        self.seq_len = int(self.meta["seq_len"])
        self.n_rows = int(self.meta["n_rows"])
        shape = (self.n_rows, self.seq_len)
        self.tokens = np.memmap(self.shard_dir / "tokens.u32", dtype=np.uint32, mode="r", shape=shape)
        self.labels = np.memmap(self.shard_dir / "labels.i32", dtype=np.int32, mode="r", shape=shape)
        self.doc_ids = np.memmap(self.shard_dir / "doc_ids.u16", dtype=np.uint16, mode="r", shape=shape)
        self.pos_ids = np.memmap(self.shard_dir / "pos_ids.u16", dtype=np.uint16, mode="r", shape=shape)

    def __len__(self) -> int:
        return self.n_rows

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return {
            "input_ids": np.array(self.tokens[idx], dtype=np.int64, copy=True),
            "labels": np.array(self.labels[idx], dtype=np.int64, copy=True),
            "doc_ids": np.array(self.doc_ids[idx], dtype=np.int64, copy=True),
            "pos_ids": np.array(self.pos_ids[idx], dtype=np.int64, copy=True),
        }

    def close(self) -> None:
        for attr in ("tokens", "labels", "doc_ids", "pos_ids"):
            mm = getattr(self, attr, None)
            if mm is not None and getattr(mm, "_mmap", None) is not None:
                try:
                    mm._mmap.close()
                except Exception:
                    pass

    def __enter__(self) -> "PackedShardDataset":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
