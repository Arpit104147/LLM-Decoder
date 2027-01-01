"""
Universal Hugging Face & local multi-dataset loader, subset sampler, and percentage mixer.

Zero heavy dependencies: uses the Hugging Face Datasets Server REST API
(https://datasets-server.huggingface.co) with automatic fallback to Hugging Face Hub
raw files (.jsonl/.json/.csv/.tsv/.txt) and, if installed, the local `datasets` library.
Supports local uploads, 15+ schema auto-detections (chat, ShareGPT, Alpaca, DPO chosen,
GSM8K, MATH, MMLU/ARC/MedQA/HellaSwag, SQuAD, summarization, translation, code, plain text,
and multimodal text-part extraction), per-dataset subset sizing (% of total or exact count),
and multi-dataset percentage mixing using exact largest-remainder (Hamilton) allocation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np

import gguf_core as core
import grade_core as gc_
import trace_core as tc

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
HF_HUB_API = "https://huggingface.co/api/datasets"
HF_RESOLVE_BASE = "https://huggingface.co/datasets"

_ROW_API_MAX_LEN = 100
_MAX_SUBSET_CAP = 50_000
_ROLE_MAP = {
    "system": "system",
    "sys": "system",
    "user": "user",
    "human": "user",
    "prompter": "user",
    "question": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "response": "assistant",
    "answer": "assistant",
}


def datasets_dir() -> Path:
    """Dynamic cache root next to workspaces/ so test monkeypatching of core.WORKSPACES works."""
    return core.WORKSPACES.parent / "datasets"


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s or "").strip()).strip("_") or "default"


def _token_of(hf_token: str | None = None) -> str | None:
    t = (hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return t or None


# ------------------------------------------------------------------ dataclasses

@dataclass
class ColumnMapping:
    kind: str = "auto"                  # "auto" | "chat" | "qa" | "text"
    messages_col: str | None = None
    question_col: str | None = None
    answer_col: str | None = None
    context_col: str | None = None      # optional system / input / passage / context field
    choices_col: str | None = None
    text_col: str | None = None
    system_prompt: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "ColumnMapping":
        if not isinstance(d, dict):
            return cls()
        known = {k: d.get(k) for k in ("kind", "messages_col", "question_col", "answer_col",
                                       "context_col", "choices_col", "text_col", "system_prompt") if k in d}
        if known.get("kind") not in ("auto", "chat", "qa", "text"):
            known["kind"] = "auto"
        known["system_prompt"] = str(known.get("system_prompt") or "")
        return cls(**known)


@dataclass
class DatasetSourceSpec:
    source_id: str
    category: str
    origin: str                         # "huggingface" | "local"
    repo_id: str = ""
    config: str = "default"
    split: str = "train"
    local_path: str = ""
    take_mode: str = "percent"          # "percent" | "count"
    take_value: float = 10.0
    sampling: str = "strided"           # "first" | "strided" | "random"
    seed: int = 42
    mix_pct: float = 100.0
    mapping: ColumnMapping = field(default_factory=ColumnMapping)
    is_anchor: bool = False
    total_rows: int | None = None       # optional cached count for dry-run / preview

    @classmethod
    def from_dict(cls, d: dict[str, Any], idx: int = 0) -> "DatasetSourceSpec":
        origin = str(d.get("origin") or ("local" if d.get("local_path") else "huggingface")).lower()
        if origin not in ("huggingface", "local"):
            raise ValueError(f"Unsupported dataset origin: {origin!r}")
        take_mode = str(d.get("take_mode") or "percent").lower()
        if take_mode not in ("percent", "count"):
            take_mode = "percent"
        sampling = str(d.get("sampling") or "strided").lower()
        if sampling not in ("first", "strided", "random"):
            sampling = "strided"
        repo_id = str(d.get("repo_id") or d.get("repo") or "").strip()
        if origin == "huggingface" and repo_id:
            repo_id = normalize_hf_repo(repo_id)
        sid = str(d.get("source_id") or f"ds_{idx + 1}")
        cat = str(d.get("category") or repo_id or Path(str(d.get("local_path") or "")).stem or sid)[:60]
        raw_total = d.get("total_rows")
        return cls(
            source_id=sid,
            category=cat,
            origin=origin,
            repo_id=repo_id,
            config=str(d.get("config") or "default"),
            split=str(d.get("split") or "train"),
            local_path=str(d.get("local_path") or ""),
            take_mode=take_mode,
            take_value=float(d.get("take_value", 10.0)),
            sampling=sampling,
            seed=int(d.get("seed", 42)),
            mix_pct=float(d.get("mix_pct", 100.0)),
            mapping=ColumnMapping.from_dict(d.get("mapping")),
            is_anchor=bool(d.get("is_anchor", False)),
            total_rows=int(raw_total) if raw_total not in (None, "") else None,
        )


@dataclass
class DatasetMixtureSpec:
    sources: list[DatasetSourceSpec]
    total_samples: int = 400
    val_ratio: float = 0.15
    seed: int = 42
    normalize_pct: bool = True
    natural_knowledge_mode: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DatasetMixtureSpec":
        raw_sources = d.get("sources") or []
        if not isinstance(raw_sources, list) or not raw_sources:
            raise ValueError("Add at least one dataset to the mixture.")
        sources = [DatasetSourceSpec.from_dict(s, i) for i, s in enumerate(raw_sources)]
        total_samples = max(1, min(_MAX_SUBSET_CAP, int(d.get("total_samples", 400))))
        val_ratio = float(d.get("val_ratio", 0.15))
        if not (0.0 <= val_ratio < 0.6):
            raise ValueError("Validation split ratio must be between 0 and 0.6.")
        return cls(
            sources=sources,
            total_samples=total_samples,
            val_ratio=val_ratio,
            seed=int(d.get("seed", 42)),
            normalize_pct=bool(d.get("normalize_pct", True)),
            natural_knowledge_mode=bool(d.get("natural_knowledge_mode", False)),
        )


GENERAL_ANCHOR_PROMPTS: tuple[str, ...] = (
    "Hello! How can you help me today?",
    "What is 15 + 27?",
    "Write a one-sentence summary of why plants need sunlight.",
    "Name three planets in our solar system.",
    "Write a Python function that returns the square of a number.",
    "Explain what gravity is in simple words.",
    "If a train travels 60 miles in 1 hour, how far does it travel in 3 hours?",
    "Fix the grammar in this sentence: 'She go to school every days.'",
    "What is the opposite of the word 'ancient'?",
    "List two differences between a list and a tuple in Python.",
    "Give a short polite thank-you message to a colleague.",
    "Why is water important for human health?",
    "Solve for x: 2x + 4 = 10.",
    "Explain what an algorithm is in two sentences.",
)

# Paired everyday conversations for 18x faster single-pass KL anchor prefill (no slow autoregressive setup)
GENERAL_ANCHOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("Hello! How can you help me today?", "Hello! I can answer questions, help with writing, explain concepts, and assist with coding tasks."),
    ("What is 15 + 27?", "15 + 27 equals 42."),
    ("Write a one-sentence summary of why plants need sunlight.", "Plants need sunlight to perform photosynthesis, which converts light into energy for growth."),
    ("Name three planets in our solar system.", "Three planets in our solar system are Earth, Mars, and Jupiter."),
    ("Write a Python function that returns the square of a number.", "def square(n):\n    return n * n"),
    ("Explain what gravity is in simple words.", "Gravity is an invisible force that pulls objects with mass toward each other, keeping us on Earth."),
    ("If a train travels 60 miles in 1 hour, how far does it travel in 3 hours?", "At 60 miles per hour, the train travels 180 miles in 3 hours."),
    ("Fix the grammar in this sentence: 'She go to school every days.'", "She goes to school every day."),
    ("What is the opposite of the word 'ancient'?", "The opposite of 'ancient' is 'modern'."),
    ("Solve for x: 2x + 4 = 10.", "Subtract 4 from both sides to get 2x = 6, then divide by 2 to get x = 3."),
    ("What is the boiling point of water at sea level?", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level."),
    ("Give one tip for staying focused while studying.", "Work in short, distraction-free blocks of 25 minutes followed by a brief break."),
    ("What does HTTP stand for?", "HTTP stands for Hypertext Transfer Protocol."),
    ("Write a short polite thank-you message to a colleague.", "Thank you so much for your help on this project — I really appreciate your time and support."),
)


def augment_knowledge_examples(
    train_examples: list["CanonicalExample"],
    factor: int = 3,
    seed: int = 42,
) -> list["CanonicalExample"]:
    """Train-only natural paraphrasing & multi-turn context expansion for short factual Q&A pairs.

    NEVER run this on validation items so held-out evaluation stays 100% leak-free.
    """
    factor = max(1, min(5, int(factor)))
    if factor <= 1 or not train_examples:
        return list(train_examples)

    prefixes = (
        "Could you tell me: ",
        "Quick question — ",
        "Please answer this accurately: ",
        "I need to check something: ",
        "Can you remind me: ",
    )
    openers = (
        ("Hi, can I ask you a quick question?", "Of course! Go ahead."),
        ("Hello, I have a question for you.", "Sure, what would you like to know?"),
        ("Hey there, need help remembering a fact.", "Happy to help! What is it?"),
    )
    out: list[CanonicalExample] = []
    for idx, ex in enumerate(train_examples):
        out.append(ex)
        if ex.kind != "qa" or not ex.question or not ex.answer:
            continue
        if len(ex.question) >= 240 or len(ex.answer) >= 160:
            continue
        rng = np.random.default_rng(int(seed) + idx * 7919)
        q_clean = ex.question.strip()
        a_clean = ex.answer.strip()
        is_choice = bool(re.fullmatch(r"[A-Ja-j]", a_clean))
        is_short = (len(a_clean.split()) <= 6) and (not is_choice)
        nat_ans = a_clean if (not is_short or a_clean.endswith(".")) else f"The answer is {a_clean}."

        # Variant A: conversational paraphrase + natural full-sentence answer
        pref = prefixes[int(rng.integers(0, len(prefixes)))]
        q_var = pref + (q_clean[0].lower() + q_clean[1:] if len(q_clean) > 1 and not q_clean[:2].isupper() else q_clean)
        sys_msgs = [m for m in ex.messages[:-2] if m.get("role") == "system"] if len(ex.messages) >= 2 else []
        out.append(CanonicalExample(
            ex_id=f"{ex.ex_id}:para",
            source_id=ex.source_id,
            category=ex.category,
            kind="qa",
            messages=[*sys_msgs, {"role": "user", "content": q_var}, {"role": "assistant", "content": nat_ans}],
            question=q_var,
            answer=nat_ans,
            text="",
            grade_item=None,
            row_idx=ex.row_idx,
        ))
        if factor >= 3:
            # Variant B: multi-turn mid-conversation recall
            op_u, op_a = openers[int(rng.integers(0, len(openers)))]
            out.append(CanonicalExample(
                ex_id=f"{ex.ex_id}:mt",
                source_id=ex.source_id,
                category=ex.category,
                kind="chat",
                messages=[
                    *sys_msgs,
                    {"role": "user", "content": op_u},
                    {"role": "assistant", "content": op_a},
                    {"role": "user", "content": q_clean},
                    {"role": "assistant", "content": nat_ans},
                ],
                question=q_clean,
                answer=nat_ans,
                text="",
                grade_item=None,
                row_idx=ex.row_idx,
            ))
        if factor >= 4 and (is_short or len(a_clean) <= 80):
            # Variant C: concise entity-first direct Q&A (places key entity/number at assistant token 0)
            q_conc = f"Answer concisely: {q_clean}"
            out.append(CanonicalExample(
                ex_id=f"{ex.ex_id}:direct",
                source_id=ex.source_id,
                category=ex.category,
                kind="qa",
                messages=[*sys_msgs, {"role": "user", "content": q_conc}, {"role": "assistant", "content": a_clean}],
                question=q_conc,
                answer=a_clean,
                text="",
                grade_item=None,
                row_idx=ex.row_idx,
            ))
    rng_sh = np.random.default_rng(int(seed) + 17)
    perm = rng_sh.permutation(len(out))
    return [out[int(i)] for i in perm]


@dataclass
class CanonicalExample:
    ex_id: str
    source_id: str
    category: str
    kind: str                           # "chat" | "qa" | "text"
    messages: list[dict[str, str]] = field(default_factory=list)
    question: str = ""
    answer: str = ""
    text: str = ""
    grade_item: dict[str, Any] | None = None
    row_idx: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ Hugging Face REST & Hub helpers

def normalize_hf_repo(repo_or_url: str) -> str:
    """Accept 'openai/gsm8k', 'squad', or a full https://huggingface.co/datasets/... URL."""
    s = str(repo_or_url or "").strip()
    if not s:
        raise ValueError("Enter a Hugging Face dataset name (e.g. openai/gsm8k) or URL.")
    s = re.sub(r"^https?://(?:www\.)?huggingface\.co/datasets/", "", s, flags=re.I)
    s = re.split(r"[?#]", s, maxsplit=1)[0]
    s = re.sub(r"/(?:tree|blob|resolve|viewer|raw)/.*$", "", s, flags=re.I)
    s = s.strip("/")
    if not re.fullmatch(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?", s):
        raise ValueError(f"Invalid Hugging Face dataset identifier: {repo_or_url!r}")
    return s


def _http_get_bytes(url: str, hf_token: str | None = None, timeout: float = 25.0, retries: int = 3) -> bytes:
    headers = {"User-Agent": "llm-decoder/1.0"}
    tok = _token_of(hf_token)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise ValueError(
                    "This Hugging Face dataset is gated or private. Enter a valid HF_TOKEN and accept the dataset terms."
                ) from e
            if e.code == 404:
                raise ValueError(f"Dataset or resource not found on Hugging Face ({url}).") from e
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2 ** attempt)
                last_err = e
                continue
            body_preview = ""
            try:
                body_preview = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            raise ValueError(f"Hugging Face request failed (HTTP {e.code}): {body_preview or e.reason}") from e
        except urllib.error.URLError as e:
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
                last_err = e
                continue
            raise ValueError(f"Could not reach Hugging Face: {e.reason}") from e
    raise ValueError(f"Hugging Face request failed: {last_err}")


def hf_http_json(endpoint: str, params: dict[str, Any] | None = None, hf_token: str | None = None,
                 timeout: float = 20.0, retries: int = 3, base_url: str = HF_DATASETS_SERVER) -> Any:
    """GET JSON from datasets-server.huggingface.co (or a custom base_url such as Hub API)."""
    ep = endpoint if endpoint.startswith("http") else f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
    if params:
        qs = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        url = f"{ep}?{qs}" if qs else ep
    else:
        url = ep
    raw = _http_get_bytes(url, hf_token=hf_token, timeout=timeout, retries=retries)
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON received from Hugging Face ({ep}).") from e


def hf_search(query: str, limit: int = 12, hf_token: str | None = None) -> list[dict[str, Any]]:
    """Search public Hugging Face datasets by keyword."""
    q = str(query or "").strip()
    if not q:
        return []
    lim = max(1, min(25, int(limit)))
    data = hf_http_json(
        HF_HUB_API,
        params={"search": q, "limit": lim, "sort": "downloads", "direction": "-1"},
        hf_token=hf_token,
    )
    out = []
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            out.append({
                "repo_id": str(item["id"]),
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "gated": bool(item.get("gated", False)),
                "description": str(item.get("description") or "")[:200],
            })
    return out


def _source_cache_dir(repo_id: str, config: str, split: str) -> Path:
    return datasets_dir() / f"{_slug(repo_id)}__cfg-{_slug(config)}__split-{_slug(split)}"


def _discover_hub_raw_files(repo_id: str, hf_token: str | None = None) -> list[dict[str, Any]]:
    """Fallback when datasets-server doesn't expose rows: inspect repository tree for text/data files."""
    try:
        info = hf_http_json(f"{HF_HUB_API}/{urllib.parse.quote(repo_id, safe='/')}", hf_token=hf_token)
    except ValueError:
        return []
    siblings = info.get("siblings") if isinstance(info, dict) else []
    exts = (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt")
    found = []
    for s in siblings or []:
        rf = str(s.get("rfilename") or "")
        low = rf.lower()
        if any(low.endswith(ext) for ext in exts) and not Path(rf).name.startswith("."):
            if Path(rf).name.lower() in ("dataset_infos.json", "readme.md", "config.json", "tokenizer.json"):
                continue
            found.append({"rfilename": rf, "size": int(s.get("size") or 0)})
    return found


def _download_and_parse_hub_file(repo_id: str, rfilename: str, hf_token: str | None = None) -> tuple[list[tuple[int, dict]], list[str]]:
    url = f"{HF_RESOLVE_BASE}/{urllib.parse.quote(repo_id, safe='/')}/resolve/main/{urllib.parse.quote(rfilename, safe='/')}"
    raw = _http_get_bytes(url, hf_token=hf_token, timeout=60.0, retries=2)
    cache_dir = datasets_dir() / "hub_raw" / _slug(repo_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / _slug(Path(rfilename).name)
    target.write_bytes(raw)
    return load_local_file(target)


def _guess_split_from_filename(rfilename: str) -> str:
    low = Path(rfilename).stem.lower()
    for sp in ("train", "validation", "val", "dev", "test"):
        if re.search(rf"(?:^|[_\-.]){sp}(?:$|[_\-.]|\d)", low):
            return "validation" if sp == "val" else sp
    return "train"


def _try_datasets_library(repo_id: str, config: str, split: str, hf_token: str | None = None) -> list[tuple[int, dict]] | None:
    """Optional fallback if the user happens to have the `datasets` package installed."""
    try:
        import datasets as hf_ds  # type: ignore
    except ImportError:
        return None
    tok = _token_of(hf_token)
    kwargs: dict[str, Any] = {"split": split}
    if tok:
        kwargs["token"] = tok
    if config and config != "default":
        ds = hf_ds.load_dataset(repo_id, config, **kwargs)
    else:
        ds = hf_ds.load_dataset(repo_id, **kwargs)
    return [(i, _sanitize_row(dict(row))) for i, row in enumerate(ds)]


def _sanitize_value(v: Any) -> Any:
    """Keep JSON-serializable values; strip binary blobs/bytes so multimodal datasets never crash."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return _safe_float(v)
    if isinstance(v, bytes):
        return "<binary>"
    if isinstance(v, dict):
        # Detect PIL/image dict payloads from HF datasets-server ({"src": ..., "height": ...} or {"bytes": ...})
        if "bytes" in v and "path" in v:
            return "<media>"
        if "src" in v and "height" in v and "width" in v:
            return "<image>"
        return {str(k): _sanitize_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_sanitize_value(x) for x in v]
    if isinstance(v, np.generic):
        return _sanitize_value(v.item())
    return str(v)


def _sanitize_row(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return {str(k): _sanitize_value(v) for k, v in row.items()}
    return {"text": str(row)}


def _extract_text_from_value(v: Any) -> str:
    """Convert plain strings, multimodal content arrays, or nested dicts cleanly into text."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, (int, float, bool)):
        return str(v)
    if isinstance(v, list):
        parts = []
        for item in v:
            if isinstance(item, dict):
                if item.get("type") in ("image", "image_url", "audio", "video"):
                    continue
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"].strip())
                elif "content" in item:
                    t = _extract_text_from_value(item["content"])
                    if t:
                        parts.append(t)
                elif "value" in item:
                    t = _extract_text_from_value(item["value"])
                    if t:
                        parts.append(t)
            else:
                t = _extract_text_from_value(item)
                if t and t not in ("<image>", "<media>", "<binary>"):
                    parts.append(t)
        return "\n".join(p for p in parts if p).strip()
    if isinstance(v, dict):
        if v.get("type") in ("image", "image_url", "audio", "video"):
            return ""
        if "text" in v:
            t = v["text"]
            if isinstance(t, list):
                return str(t[0]).strip() if t else ""
            return str(t).strip()
        if "content" in v:
            return _extract_text_from_value(v["content"])
        if "value" in v:
            return _extract_text_from_value(v["value"])
        if "en" in v and len(v) <= 4:
            return json.dumps(v, ensure_ascii=False)
        return json.dumps(v, ensure_ascii=False)
    return str(v).strip()


def hf_inspect(repo_or_url: str, config: str | None = None, split: str | None = None,
               hf_token: str | None = None) -> dict[str, Any]:
    """Inspect any Hugging Face dataset: configs, splits, row count, columns, preview & auto-mapping.

    Uses datasets-server REST API first, with seamless fallback to raw Hub files (.jsonl/.json/.csv/.tsv/.txt).
    """
    repo = normalize_hf_repo(repo_or_url)
    server_err: Exception | None = None
    try:
        sp_resp = hf_http_json("/splits", params={"dataset": repo}, hf_token=hf_token)
        configs: dict[str, list[str]] = {}
        for item in (sp_resp.get("splits") or []):
            c = str(item.get("config") or "default")
            s = str(item.get("split") or "train")
            configs.setdefault(c, [])
            if s not in configs[c]:
                configs[c].append(s)
        if not configs:
            raise ValueError("No splits listed by datasets-server.")
        if config and config in configs:
            cfg = config
        elif "default" in configs:
            cfg = "default"
        elif "main" in configs:
            cfg = "main"
        else:
            cfg = next(iter(configs))
        avail_splits = configs[cfg]
        if split and split in avail_splits:
            spl = split
        elif "train" in avail_splits:
            spl = "train"
        else:
            spl = avail_splits[0]

        total_rows = 0
        num_bytes = 0
        try:
            sz = hf_http_json("/size", params={"dataset": repo, "config": cfg, "split": spl}, hf_token=hf_token)
            size_obj = sz.get("size") or {}
            sp_info = size_obj.get("split") or {}
            if sp_info:
                total_rows = int(sp_info.get("num_rows") or 0)
                num_bytes = int(sp_info.get("num_bytes_original_files") or sp_info.get("num_bytes_parquet_files") or 0)
            else:
                for entry in (size_obj.get("splits") or []):
                    if entry.get("config") == cfg and entry.get("split") == spl:
                        total_rows = int(entry.get("num_rows") or 0)
                        num_bytes = int(entry.get("num_bytes_parquet_files") or entry.get("num_bytes_original_files") or 0)
                        break
        except ValueError:
            try:
                inf = hf_http_json("/info", params={"dataset": repo, "config": cfg}, hf_token=hf_token)
                sp_meta = ((inf.get("dataset_info") or {}).get("splits") or {}).get(spl) or {}
                total_rows = int(sp_meta.get("num_examples") or 0)
                num_bytes = int(sp_meta.get("num_bytes") or 0)
            except ValueError:
                pass

        rows_resp = hf_http_json(
            "/rows",
            params={"dataset": repo, "config": cfg, "split": spl, "offset": 0, "length": 5},
            hf_token=hf_token,
        )
        if not total_rows:
            total_rows = int(rows_resp.get("num_rows_total") or 0)
        features = [str(f.get("name")) for f in (rows_resp.get("features") or []) if f.get("name")]
        preview_rows = [_sanitize_row(r.get("row", r)) for r in (rows_resp.get("rows") or [])]
        if not features and preview_rows:
            features = list(preview_rows[0].keys())
        mapping = detect_column_mapping(features, preview_rows)
        return {
            "origin": "huggingface",
            "source_mode": "datasets_server",
            "repo_id": repo,
            "configs": configs,
            "selected_config": cfg,
            "selected_split": spl,
            "total_rows": total_rows,
            "num_bytes": num_bytes,
            "columns": features,
            "detected_mapping": asdict(mapping),
            "preview_rows": preview_rows[:5],
        }
    except ValueError as e:
        if "gated or private" in str(e).lower():
            raise
        server_err = e

    # Fallback: discover raw data files (.jsonl/.json/.csv/.tsv/.txt) directly from HF Hub API
    raw_files = _discover_hub_raw_files(repo, hf_token=hf_token)
    if raw_files:
        configs_fb: dict[str, list[str]] = {}
        file_map: dict[str, str] = {}
        for rf in raw_files:
            fn = rf["rfilename"]
            spl_guess = _guess_split_from_filename(fn)
            cfg_name = Path(fn).parent.name if Path(fn).parent.name not in ("", ".") else "raw"
            configs_fb.setdefault(cfg_name, [])
            if spl_guess not in configs_fb[cfg_name]:
                configs_fb[cfg_name].append(spl_guess)
            file_map.setdefault(f"{cfg_name}:{spl_guess}", fn)
        cfg = config if config in configs_fb else next(iter(configs_fb))
        spl = split if split in configs_fb[cfg] else ("train" if "train" in configs_fb[cfg] else configs_fb[cfg][0])
        chosen_file = file_map.get(f"{cfg}:{spl}") or raw_files[0]["rfilename"]
        indexed, cols = _download_and_parse_hub_file(repo, chosen_file, hf_token=hf_token)
        sample_rows = [r for _, r in indexed[:5]]
        mapping = detect_column_mapping(cols, sample_rows)
        # Cache parsed rows under normal cache dir so hf_fetch_rows hits cache immediately
        cdir = _source_cache_dir(repo, cfg, spl)
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "rows.jsonl").write_text(
            "\n".join(json.dumps({"row_idx": i, "row": r}, ensure_ascii=False) for i, r in indexed) + ("\n" if indexed else ""),
            encoding="utf-8",
        )
        meta = {
            "repo_id": repo, "config": cfg, "split": spl, "total_rows": len(indexed),
            "columns": cols, "source_mode": "hub_raw", "rfilename": chosen_file,
        }
        (cdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return {
            "origin": "huggingface",
            "source_mode": "hub_raw",
            "repo_id": repo,
            "configs": configs_fb,
            "selected_config": cfg,
            "selected_split": spl,
            "total_rows": len(indexed),
            "num_bytes": sum(f["size"] for f in raw_files),
            "columns": cols,
            "detected_mapping": asdict(mapping),
            "preview_rows": sample_rows[:5],
            "note": f"Loaded directly from repository file '{chosen_file}'.",
        }

    raise ValueError(
        f"Could not inspect dataset '{repo}'. Datasets Server returned: {server_err}. "
        "No raw .jsonl/.json/.csv/.tsv/.txt files were found either."
    )


def compute_row_indices(total_rows: int, take_mode: str, take_value: float,
                        sampling: str = "strided", seed: int = 42,
                        max_cap: int = _MAX_SUBSET_CAP) -> list[int]:
    """Choose deterministic row indices for a dataset subset."""
    total_rows = int(total_rows)
    if total_rows <= 0:
        return []
    val = float(take_value)
    if take_mode == "percent":
        if not (0.0 < val <= 100.0):
            raise ValueError("Subset percentage must be greater than 0 and at most 100.")
        k = max(1, min(total_rows, int(round(total_rows * val / 100.0))))
    elif take_mode == "count":
        if val <= 0:
            raise ValueError("Subset row count must be at least 1.")
        k = max(1, min(total_rows, int(round(val))))
    else:
        raise ValueError(f"Unknown take_mode: {take_mode!r}")
    k = min(k, int(max_cap))
    if k >= total_rows and sampling != "random":
        return list(range(total_rows))
    if sampling == "first":
        return list(range(k))
    if sampling == "strided":
        return [int(math.floor(i * total_rows / k)) for i in range(k)]
    if sampling == "random":
        rng = np.random.default_rng(int(seed))
        return sorted(int(x) for x in rng.choice(total_rows, size=k, replace=False).tolist())
    raise ValueError(f"Unknown sampling mode: {sampling!r}")


def _read_cached_rows(cache_dir: Path) -> dict[int, dict[str, Any]]:
    p = cache_dir / "rows.jsonl"
    cached: dict[int, dict[str, Any]] = {}
    if not p.is_file():
        return cached
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cached[int(obj["row_idx"])] = obj["row"]
            except Exception:
                continue
    return cached


def _group_row_spans(missing: list[int], max_span: int = _ROW_API_MAX_LEN) -> list[tuple[int, int]]:
    """Group sorted row indices into minimal HTTP window spans with length <= max_span."""
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(missing)
    while i < n:
        start = missing[i]
        j = i
        while j + 1 < n and missing[j + 1] - start < max_span:
            j += 1
        length = (missing[j] - start) + 1
        spans.append((start, length))
        i = j + 1
    return spans


def hf_fetch_rows(repo_or_url: str, config: str, split: str, indices: list[int],
                  hf_token: str | None = None, log=print, cancel=None) -> list[tuple[int, dict[str, Any]]]:
    """Fetch requested row indices with disk caching and minimal /rows span requests (length <= 100)."""
    repo = normalize_hf_repo(repo_or_url)
    cdir = _source_cache_dir(repo, config, split)
    cdir.mkdir(parents=True, exist_ok=True)
    cached = _read_cached_rows(cdir)
    wanted = [int(i) for i in indices if int(i) >= 0]
    missing = sorted(set(wanted) - set(cached))
    if missing:
        spans = _group_row_spans(missing, _ROW_API_MAX_LEN)
        cache_file = cdir / "rows.jsonl"
        new_count = 0
        try:
            with cache_file.open("a", encoding="utf-8") as fh:
                for si, (offset, length) in enumerate(spans):
                    if cancel is not None and cancel.is_set():
                        raise tc.Stopped("Stopped")
                    resp = hf_http_json(
                        "/rows",
                        params={
                            "dataset": repo,
                            "config": config,
                            "split": split,
                            "offset": offset,
                            "length": min(_ROW_API_MAX_LEN, length),
                        },
                        hf_token=hf_token,
                    )
                    for item in (resp.get("rows") or []):
                        ridx = int(item.get("row_idx", offset))
                        row = _sanitize_row(item.get("row", item))
                        if ridx not in cached:
                            cached[ridx] = row
                            fh.write(json.dumps({"row_idx": ridx, "row": row}, ensure_ascii=False) + "\n")
                            new_count += 1
                    if (si + 1) % 5 == 0 or si + 1 == len(spans):
                        log(f"  {repo} [{split}]: fetched {si + 1}/{len(spans)} chunk(s) (+{new_count} rows cached)")
        except ValueError as first_err:
            # Fallback to local `datasets` library if available and REST failed mid-way
            fb_rows = _try_datasets_library(repo, config, split, hf_token=hf_token)
            if fb_rows is None:
                raise first_err
            with cache_file.open("w", encoding="utf-8") as fh:
                cached.clear()
                for ridx, row in fb_rows:
                    cached[ridx] = row
                    fh.write(json.dumps({"row_idx": ridx, "row": row}, ensure_ascii=False) + "\n")
            log(f"  {repo} [{split}]: loaded {len(cached)} rows via local datasets library fallback")
    return [(i, cached[i]) for i in wanted if i in cached]


# ------------------------------------------------------------------ local file loaders

def load_local_file(path: str | Path) -> tuple[list[tuple[int, dict[str, Any]]], list[str]]:
    """Load .jsonl, .ndjson, .json, .csv, .tsv, or .txt (pipe Q|A or plain text) into indexed row dicts."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    ext = p.suffix.lower()
    raw_text = p.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
    rows: list[dict[str, Any]] = []
    if ext in (".jsonl", ".ndjson"):
        for ln, line in enumerate(raw_text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(_sanitize_row(obj))
    elif ext == ".json":
        obj = json.loads(raw_text)
        if isinstance(obj, list):
            rows = [_sanitize_row(r) for r in obj]
        elif isinstance(obj, dict):
            for key in ("data", "rows", "examples", "questions", "items", "records"):
                if isinstance(obj.get(key), list):
                    rows = [_sanitize_row(r) for r in obj[key]]
                    break
            else:
                rows = [_sanitize_row(obj)]
        else:
            raise ValueError("JSON dataset must be a list of objects or contain a 'data'/'rows' list.")
    elif ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        reader = csv.DictReader(io.StringIO(raw_text), delimiter=delim)
        rows = [_sanitize_row(dict(r)) for r in reader]
    elif ext == ".txt":
        non_empty = [l for l in raw_text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
        if non_empty and all("|" in l for l in non_empty[:min(10, len(non_empty))]):
            try:
                parsed = gc_.parse_questions(raw_text)
                for it in parsed:
                    row = {"question": it["question"], "answer": it["answer"]}
                    if it.get("choices"):
                        row["choices"] = it["choices"]
                    if it.get("solution"):
                        row["solution"] = it["solution"]
                    rows.append(row)
            except Exception:
                rows = [{"text": l.strip()} for l in non_empty]
        else:
            blocks = [b.strip() for b in re.split(r"\n\s*\n+", raw_text) if b.strip()]
            rows = [{"text": b} for b in (blocks if len(blocks) >= 2 else non_empty)]
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Use .jsonl, .json, .csv, .tsv, or .txt.")

    cols: list[str] = []
    seen: set[str] = set()
    for r in rows[:20]:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                cols.append(k)
    return list(enumerate(rows)), cols


def save_uploaded_dataset(filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """Save an uploaded local dataset into datasets/uploads/ and return inspect metadata."""
    orig = Path(filename or "dataset.jsonl").name
    ext = Path(orig).suffix.lower()
    if ext not in (".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt"):
        raise ValueError(f"Unsupported file extension '{ext}'. Use .jsonl, .json, .csv, .tsv, or .txt.")
    up_dir = datasets_dir() / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = _slug(Path(orig).stem)[:48]
    out_path = up_dir / f"{uuid.uuid4().hex[:8]}_{safe_stem}{ext}"
    out_path.write_bytes(raw_bytes)
    try:
        indexed, cols = load_local_file(out_path)
    except Exception:
        out_path.unlink(missing_ok=True)
        raise
    sample_rows = [r for _, r in indexed[:5]]
    mapping = detect_column_mapping(cols, sample_rows)
    return {
        "origin": "local",
        "source_mode": "local_file",
        "filename": orig,
        "local_path": str(out_path),
        "configs": {"local": ["all"]},
        "selected_config": "local",
        "selected_split": "all",
        "total_rows": len(indexed),
        "num_bytes": len(raw_bytes),
        "columns": cols,
        "detected_mapping": asdict(mapping),
        "preview_rows": sample_rows[:5],
    }


# ------------------------------------------------------------------ 15+ schema column auto-detector

def _find_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    low_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in low_map:
            return low_map[cand]
    return None


def _is_chat_list(val: Any) -> bool:
    if not isinstance(val, list) or not val:
        return False
    first = val[0]
    if not isinstance(first, dict):
        return False
    keys = {str(k).lower() for k in first.keys()}
    return ({"role", "content"} <= keys) or ({"from", "value"} <= keys) or ({"speaker", "text"} <= keys)


def detect_column_mapping(columns: list[str], sample_rows: list[dict[str, Any]]) -> ColumnMapping:
    """Deterministically detect the best schema mapping across 15+ common HF & local dataset formats."""
    cols = [str(c) for c in (columns or [])]
    samples = sample_rows or []

    # 1. Chat / ShareGPT / OpenAI multi-turn messages
    for cand in ("messages", "conversations", "conversation", "chat", "dialogue", "turns"):
        col = _find_col(cols, (cand,))
        if col and any(_is_chat_list(r.get(col)) for r in samples[:5]):
            return ColumnMapping(kind="chat", messages_col=col)
    for col in cols:
        if any(_is_chat_list(r.get(col)) for r in samples[:5]):
            return ColumnMapping(kind="chat", messages_col=col)

    # 2. DPO / Preference datasets (prompt + chosen)
    prompt_col = _find_col(cols, ("prompt", "query", "question"))
    chosen_col = _find_col(cols, ("chosen",))
    if prompt_col and chosen_col:
        if any(_is_chat_list(r.get(chosen_col)) for r in samples[:5]):
            return ColumnMapping(kind="chat", messages_col=chosen_col)
        return ColumnMapping(kind="qa", question_col=prompt_col, answer_col=chosen_col)

    # 3. Alpaca / Instruction tuning (instruction + optional input + output/response/code)
    instr_col = _find_col(cols, ("instruction", "system_prompt"))
    out_col = _find_col(cols, ("output", "response", "completion", "code", "canonical_solution"))
    if instr_col and out_col:
        ctx_col = _find_col(cols, ("input", "context", "system"))
        if instr_col == "system_prompt":
            q_col = _find_col(cols, ("question", "prompt", "query", "user"))
            if q_col:
                return ColumnMapping(kind="qa", question_col=q_col, answer_col=out_col, context_col=instr_col)
        return ColumnMapping(kind="qa", question_col=instr_col, answer_col=out_col, context_col=ctx_col)

    # 4. MATH (problem + solution)
    prob_col = _find_col(cols, ("problem",))
    sol_col = _find_col(cols, ("solution", "answer", "canonical_solution"))
    if prob_col and sol_col:
        return ColumnMapping(kind="qa", question_col=prob_col, answer_col=sol_col)

    # 5. Summarization (article/document + highlights/summary/tldr)
    doc_col = _find_col(cols, ("article", "document", "passage", "story"))
    sum_col = _find_col(cols, ("highlights", "summary", "tldr", "abstract"))
    if doc_col and sum_col:
        return ColumnMapping(kind="qa", question_col=doc_col, answer_col=sum_col,
                             system_prompt="Summarize the following text concisely.")

    # 6. GSM8K / SQuAD / MMLU / ARC / MedQA / HellaSwag / generic QA
    q_col = _find_col(cols, ("question", "q", "prompt", "query", "problem", "input", "ctx", "goal", "sentence"))
    a_col = _find_col(cols, ("answer", "answers", "a", "response", "output", "completion", "target",
                             "label", "answerkey", "answer_idx", "correct", "gold", "final_answer", "kw"))
    ch_col = _find_col(cols, ("choices", "options", "endings", "candidates", "answers_list"))
    ctx_col = _find_col(cols, ("context", "passage", "background", "system", "article"))
    if q_col and a_col:
        return ColumnMapping(kind="qa", question_col=q_col, answer_col=a_col,
                             context_col=ctx_col if ctx_col != q_col else None,
                             choices_col=ch_col)

    # 7. Translation dict column (e.g. {"en": ..., "fr": ...})
    tr_col = _find_col(cols, ("translation",))
    if tr_col:
        return ColumnMapping(kind="text", text_col=tr_col)

    # 8. Plain text / code / pretraining corpus
    t_col = _find_col(cols, ("text", "content", "code", "document", "body", "raw", "excerpt", "sentence"))
    if t_col:
        return ColumnMapping(kind="text", text_col=t_col)

    # 9. Fallback heuristics
    str_cols = []
    for c in cols:
        if any(isinstance(r.get(c), str) and r.get(c).strip() for r in samples[:5]):
            str_cols.append(c)
    if len(str_cols) >= 2:
        return ColumnMapping(kind="qa", question_col=str_cols[0], answer_col=str_cols[1])
    if len(str_cols) == 1:
        return ColumnMapping(kind="text", text_col=str_cols[0])
    if cols:
        return ColumnMapping(kind="text", text_col=cols[0])
    return ColumnMapping(kind="text")


def _normalize_messages(raw_msgs: Any, system_prompt: str = "") -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip()})
    if not isinstance(raw_msgs, list):
        return []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role_raw = str(m.get("role") or m.get("from") or m.get("speaker") or "").strip().lower()
        role = _ROLE_MAP.get(role_raw)
        if role is None:
            continue
        val = m.get("content")
        if val is None:
            val = m.get("value")
        if val is None:
            val = m.get("text")
        content = _extract_text_from_value(val)
        if not content:
            continue
        if role == "system" and out and out[0]["role"] == "system":
            out[0]["content"] = content
        else:
            out.append({"role": role, "content": content})
    # Ensure ending turn is assistant and at least one user turn precedes it
    while out and out[-1]["role"] != "assistant":
        out.pop()
    if len([m for m in out if m["role"] == "user"]) == 0 or not out:
        return []
    return out


def _format_choices(raw_choices: Any) -> tuple[list[str], list[str]] | None:
    if raw_choices is None:
        return None
    if isinstance(raw_choices, dict):
        if "text" in raw_choices and "label" in raw_choices:
            return [str(x) for x in raw_choices["label"]], [str(x) for x in raw_choices["text"]]
        labels = [str(k) for k in raw_choices.keys()]
        texts = [str(v) for v in raw_choices.values()]
        return labels, texts
    if isinstance(raw_choices, list) and raw_choices:
        labels = list(gc_.LETTERS[:len(raw_choices)])
        texts = [_extract_text_from_value(x) for x in raw_choices]
        return labels, texts
    return None


def row_to_canonical(row: dict[str, Any], row_idx: int, source_id: str, category: str,
                     mapping: ColumnMapping) -> CanonicalExample | None:
    """Convert one raw dataset row into a CanonicalExample according to mapping."""
    if not isinstance(row, dict):
        return None
    eff_map = mapping if mapping.kind != "auto" else detect_column_mapping(list(row.keys()), [row])
    ex_id = f"{source_id}:{row_idx}"

    if eff_map.kind == "chat":
        col = eff_map.messages_col
        if not col or col not in row:
            return None
        msgs = _normalize_messages(row[col], eff_map.system_prompt)
        if not msgs:
            return None
        last_user = next((m["content"] for m in reversed(msgs[:-1]) if m["role"] == "user"), "")
        return CanonicalExample(
            ex_id=ex_id,
            source_id=source_id,
            category=category,
            kind="chat",
            messages=msgs,
            question=last_user,
            answer=msgs[-1]["content"],
            text="",
            grade_item=None,
            row_idx=int(row_idx),
        )

    if eff_map.kind == "qa":
        q_col, a_col = eff_map.question_col, eff_map.answer_col
        if not q_col or not a_col or q_col not in row or a_col not in row:
            return None
        q = _extract_text_from_value(row[q_col])
        raw_a = row[a_col]
        # Handle SQuAD-style {"text": [...], "answer_start": [...]}
        if isinstance(raw_a, dict) and isinstance(raw_a.get("text"), list):
            a = str(raw_a["text"][0]).strip() if raw_a["text"] else ""
        else:
            a = _extract_text_from_value(raw_a)
        if not q or not a:
            return None
        if eff_map.context_col and eff_map.context_col in row and eff_map.context_col != q_col:
            ctx = _extract_text_from_value(row[eff_map.context_col])
            if ctx:
                q = f"{ctx}\n\n{q}"
        raw_choices = row.get(eff_map.choices_col) if eff_map.choices_col else None
        ch_fmt = _format_choices(raw_choices)
        q_display = q
        a_display = a
        if ch_fmt:
            labels, texts = ch_fmt
            if not any(f"{labels[i]}." in q or f"{labels[i]})" in q for i in range(min(2, len(labels)))):
                q_display = q + "\n" + "\n".join(f"{labels[i]}. {texts[i]}" for i in range(len(texts)))
            # Normalize numeric choice index (0..N-1) into letter
            if isinstance(raw_a, int) and 0 <= raw_a < len(labels):
                a_display = labels[raw_a]
            elif isinstance(raw_a, str) and raw_a.strip().isdigit() and int(raw_a.strip()) < len(labels):
                if raw_a.strip().upper() not in [l.upper() for l in labels]:
                    a_display = labels[int(raw_a.strip())]

        # Preserve worked explanation / CoT column for LoRA training while grading uses the short final answer
        work_col = next(
            (c for c in ("solution", "working", "rationale", "explanation", "chain_of_thought", "cot")
             if c in row and c != a_col and _extract_text_from_value(row.get(c))),
            None,
        )
        assistant_target = a_display
        if work_col is not None:
            worked = _extract_text_from_value(row[work_col])
            if len(worked) > len(a_display):
                assistant_target = worked if a_display.lower() in worked.lower() else f"{worked}\n\nAnswer: {a_display}"

        msgs: list[dict[str, str]] = []
        if eff_map.system_prompt.strip():
            msgs.append({"role": "system", "content": eff_map.system_prompt.strip()})
        msgs.append({"role": "user", "content": q_display})
        msgs.append({"role": "assistant", "content": assistant_target})

        grade_item: dict[str, Any] | None = None
        try:
            qa_obj: dict[str, Any] = {"question": q, "answer": raw_a if ch_fmt else a_display}
            if raw_choices is not None:
                qa_obj["choices"] = raw_choices
            if "solution" in row and row["solution"]:
                qa_obj["solution"] = _extract_text_from_value(row["solution"])
            items = gc_.parse_questions(json.dumps([qa_obj], ensure_ascii=False))
            if items:
                grade_item = items[0]
        except Exception:
            grade_item = None

        return CanonicalExample(
            ex_id=ex_id,
            source_id=source_id,
            category=category,
            kind="qa",
            messages=msgs,
            question=q_display,
            answer=a_display,
            text="",
            grade_item=grade_item,
            row_idx=int(row_idx),
        )

    # kind == "text"
    t_col = eff_map.text_col
    if t_col and t_col in row:
        val = row[t_col]
        if isinstance(val, dict) and len(val) >= 2 and all(isinstance(x, str) for x in val.values()):
            # Translation dict like {"en": "Hello", "fr": "Bonjour"}
            text = "\n".join(f"{k}: {v}" for k, v in val.items()).strip()
        else:
            text = _extract_text_from_value(val)
    else:
        text = "\n".join(_extract_text_from_value(v) for v in row.values() if _extract_text_from_value(v)).strip()
    if not text:
        return None
    return CanonicalExample(
        ex_id=ex_id,
        source_id=source_id,
        category=category,
        kind="text",
        messages=[],
        question="",
        answer="",
        text=text,
        grade_item=None,
        row_idx=int(row_idx),
    )


# ------------------------------------------------------------------ exact Hamilton mixer & loader

def allocate_mixture_quotas(percentages: list[float], total_samples: int) -> list[int]:
    """Exact Largest-Remainder (Hamilton) allocation: integer quotas ALWAYS sum to total_samples."""
    n = len(percentages)
    if n == 0:
        raise ValueError("Need at least one dataset percentage.")
    total_samples = int(total_samples)
    if total_samples < 0:
        raise ValueError("total_samples must be non-negative.")
    weights = [max(0.0, float(p)) for p in percentages]
    s = sum(weights)
    if s <= 0:
        raise ValueError("Mixture percentages must sum to more than 0.")
    if total_samples == 0:
        return [0] * n
    exact = [total_samples * (w / s) for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    rem = total_samples - sum(floors)
    order = sorted(range(n), key=lambda i: (-(exact[i] - floors[i]), i))
    for i in order[:rem]:
        floors[i] += 1
    # Guarantee every positive-weight source gets at least 1 example when budget permits
    pos = [i for i, w in enumerate(weights) if w > 0]
    if total_samples >= len(pos):
        for i in pos:
            if floors[i] == 0:
                donor = max(range(n), key=lambda j: (floors[j], exact[j]))
                if floors[donor] > 1:
                    floors[donor] -= 1
                    floors[i] = 1
    return floors


def _normalized_percentages(sources: list[DatasetSourceSpec], normalize_pct: bool) -> list[float]:
    raw = [max(0.0, float(s.mix_pct)) for s in sources]
    s = sum(raw)
    if s <= 0:
        raise ValueError("Mixture percentages must sum to more than 0.")
    if not normalize_pct and abs(s - 100.0) > 0.5:
        raise ValueError(f"Mixture percentages currently sum to {s:.2f}%. Adjust them to 100% or enable auto-normalize.")
    return [100.0 * x / s for x in raw]


def _interleave_by_quota(groups: list[list[CanonicalExample]], seed: int = 42) -> list[CanonicalExample]:
    """Smooth weighted round-robin interleaving so every batch mirrors the mixture ratios."""
    rng = np.random.default_rng(int(seed))
    shuffled = []
    for g in groups:
        arr = list(g)
        if len(arr) > 1:
            order = rng.permutation(len(arr))
            arr = [arr[int(i)] for i in order]
        shuffled.append(arr)
    totals = [len(g) for g in shuffled]
    grand = sum(totals)
    if grand == 0:
        return []
    pos = [0] * len(shuffled)
    out: list[CanonicalExample] = []
    for step in range(1, grand + 1):
        best_i = -1
        best_deficit = -1e18
        for i in range(len(shuffled)):
            if pos[i] >= totals[i]:
                continue
            target = step * (totals[i] / grand)
            deficit = target - pos[i]
            if deficit > best_deficit:
                best_deficit = deficit
                best_i = i
        if best_i < 0:
            break
        out.append(shuffled[best_i][pos[best_i]])
        pos[best_i] += 1
    return out


def fetch_source_examples(src: DatasetSourceSpec, max_rows_override: int | None = None,
                          hf_token: str | None = None, log=print, cancel=None) -> tuple[list[CanonicalExample], int, list[str]]:
    """Fetch & canonicalize a single dataset source. Returns (examples, total_rows, columns)."""
    cols: list[str] = []
    if src.origin == "local":
        indexed, cols = load_local_file(src.local_path)
        total_rows = len(indexed)
        if max_rows_override is not None:
            idxs = compute_row_indices(total_rows, "count", max_rows_override, src.sampling, src.seed)
        else:
            idxs = compute_row_indices(total_rows, src.take_mode, src.take_value, src.sampling, src.seed)
        idx_map = dict(indexed)
        rows = [(i, idx_map[i]) for i in idxs if i in idx_map]
    else:
        meta_file = _source_cache_dir(src.repo_id, src.config, src.split) / "meta.json"
        cached_total = 0
        if src.total_rows and src.total_rows > 0:
            cached_total = int(src.total_rows)
        elif meta_file.is_file():
            try:
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                cached_total = int(m.get("total_rows") or 0)
                cols = list(m.get("columns") or [])
            except Exception:
                cached_total = 0
        if cached_total <= 0:
            info = hf_inspect(src.repo_id, config=src.config, split=src.split, hf_token=hf_token)
            src.config = info["selected_config"]
            src.split = info["selected_split"]
            cached_total = int(info["total_rows"])
            cols = list(info["columns"])
            if src.mapping.kind == "auto":
                src.mapping = ColumnMapping.from_dict(info["detected_mapping"])
        total_rows = cached_total
        if total_rows <= 0:
            raise ValueError(f"Dataset '{src.repo_id}' ({src.config}/{src.split}) reported 0 rows.")
        if max_rows_override is not None:
            idxs = compute_row_indices(total_rows, "count", max_rows_override, src.sampling, src.seed)
        else:
            idxs = compute_row_indices(total_rows, src.take_mode, src.take_value, src.sampling, src.seed)
        rows = hf_fetch_rows(src.repo_id, src.config, src.split, idxs, hf_token=hf_token, log=log, cancel=cancel)
        if not cols and rows:
            cols = list(rows[0][1].keys())

    eff_map = src.mapping
    if eff_map.kind == "auto":
        eff_map = detect_column_mapping(cols, [r for _, r in rows[:5]])

    examples: list[CanonicalExample] = []
    for ridx, row in rows:
        ex = row_to_canonical(row, ridx, src.source_id, src.category, eff_map)
        if ex is not None:
            examples.append(ex)
    return examples, total_rows, cols


def preview_mixture(spec: DatasetMixtureSpec) -> dict[str, Any]:
    """Dry-run quota & subset preview without fetching any remote rows."""
    pcts = _normalized_percentages(spec.sources, spec.normalize_pct)
    quotas = allocate_mixture_quotas(pcts, spec.total_samples)
    rows_out = []
    warnings = []
    for src, pct, q in zip(spec.sources, pcts, quotas):
        total = int(src.total_rows or 0)
        if total > 0:
            subset = len(compute_row_indices(total, src.take_mode, src.take_value, src.sampling, src.seed))
            oversample = round(q / max(1, subset), 2)
            take_pct = round(100.0 * subset / total, 2)
            if oversample > 3.0:
                warnings.append(
                    f"'{src.category}' only selects {subset} rows for a quota of {q} ({oversample:.1f}× repeat). "
                    "Increase its subset % or lower total samples to reduce overfitting."
                )
        else:
            subset = None
            oversample = None
            take_pct = round(src.take_value, 2) if src.take_mode == "percent" else None
        rows_out.append({
            "source_id": src.source_id,
            "category": src.category,
            "mix_pct": round(pct, 2),
            "quota": q,
            "total_rows": total or None,
            "subset_rows": subset,
            "take_pct": take_pct,
            "oversample_factor": oversample,
        })
    return {
        "total_samples": spec.total_samples,
        "val_ratio": spec.val_ratio,
        "sources": rows_out,
        "warnings": warnings,
    }


def _sample_to_quota(pool: list[CanonicalExample], quota: int, seed: int) -> tuple[list[CanonicalExample], float]:
    if quota <= 0 or not pool:
        return [], 0.0
    rng = np.random.default_rng(int(seed))
    if len(pool) >= quota:
        idx = rng.choice(len(pool), size=quota, replace=False)
        return [pool[int(i)] for i in idx], 1.0
    out: list[CanonicalExample] = []
    while len(out) < quota:
        perm = rng.permutation(len(pool))
        need = quota - len(out)
        out.extend(pool[int(i)] for i in perm[:need])
    return out, float(quota) / float(len(pool))


def build_mixture(spec: DatasetMixtureSpec, hf_token: str | None = None,
                  log=print, cancel=None) -> dict[str, Any]:
    """Fetch all sources, apply per-dataset subset sizing, mix by exact ratios, and split train/val."""
    pcts = _normalized_percentages(spec.sources, spec.normalize_pct)
    quotas = allocate_mixture_quotas(pcts, spec.total_samples)
    train_groups: list[list[CanonicalExample]] = []
    val_groups: list[list[CanonicalExample]] = []
    per_source: list[dict[str, Any]] = []
    warnings: list[str] = []

    for idx, (src, pct, quota) in enumerate(zip(spec.sources, pcts, quotas)):
        if cancel is not None and cancel.is_set():
            raise tc.Stopped("Stopped")
        log(f"Loading dataset {idx + 1}/{len(spec.sources)}: {src.category} (target {pct:.1f}% = {quota} rows)…")
        examples, total_rows, _cols = fetch_source_examples(src, hf_token=hf_token, log=log, cancel=cancel)
        if not examples:
            raise ValueError(
                f"Dataset '{src.category}' produced 0 usable rows after column mapping. "
                "Check the selected columns in the dataset preview."
            )
        rng = np.random.default_rng(int(spec.seed) + idx * 1009)
        perm = rng.permutation(len(examples))
        shuffled = [examples[int(i)] for i in perm]

        if spec.val_ratio <= 0 or quota < 4 or len(shuffled) < 4:
            val_quota = 0
            n_avail_val = 0
        else:
            val_quota = max(1, int(round(quota * spec.val_ratio)))
            val_quota = min(val_quota, max(1, quota - 1))
            n_avail_val = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * spec.val_ratio))))
        train_quota = quota - val_quota
        avail_val = shuffled[:n_avail_val]
        avail_train = shuffled[n_avail_val:] if n_avail_val < len(shuffled) else shuffled

        picked_train, oversample_train = _sample_to_quota(avail_train, train_quota, spec.seed + idx * 31)
        picked_val, _ = _sample_to_quota(avail_val, val_quota, spec.seed + idx * 37) if val_quota > 0 else ([], 0.0)
        if oversample_train > 3.0:
            warnings.append(
                f"'{src.category}' repeated {oversample_train:.1f}× to fill its training share ({train_quota} of {len(avail_train)} unique rows)."
            )
        train_groups.append(picked_train)
        val_groups.append(picked_val)
        per_source.append({
            "source_id": src.source_id,
            "category": src.category,
            "origin": src.origin,
            "total_rows": int(total_rows),
            "subset_rows": len(examples),
            "take_pct_actual": round(100.0 * len(examples) / max(1, total_rows), 3),
            "mix_pct_target": round(pct, 2),
            "mix_pct_actual": round(100.0 * (len(picked_train) + len(picked_val)) / max(1, spec.total_samples), 2),
            "train_n": len(picked_train),
            "val_n": len(picked_val),
            "oversample_factor": round(oversample_train, 2),
            "kind": examples[0].kind,
        })

    train = _interleave_by_quota(train_groups, seed=spec.seed)
    val = _interleave_by_quota(val_groups, seed=spec.seed + 7)
    if spec.natural_knowledge_mode:
        before_n = len(train)
        train = augment_knowledge_examples(train, factor=3, seed=spec.seed)
        log(f"Natural Knowledge Expansion: expanded {before_n} train item(s) → {len(train)} (paraphrases + multi-turn, val untouched).")
    log(f"Mixture ready: {len(train)} train + {len(val)} val examples across {len(spec.sources)} dataset(s).")
    return {
        "train": train,
        "val": val,
        "per_source": per_source,
        "total_train": len(train),
        "total_val": len(val),
        "warnings": warnings,
    }


def build_streaming_shard(
    raw_paths: list[str | Path],
    out_dir: str | Path,
    tok: Any,
    meta: dict[str, Any],
    *,
    target_docs: list[str] | None = None,
    keep_docs: int = 10_000,
    seq_len: int = 512,
    dedup: bool = True,
    dsir_temperature: float = 1.0,
    seed: int = 42,
    log=print,
) -> dict[str, Any]:
    """O(1)-RAM streaming ingestion for multi-GB corpora: dedup -> optional DSIR -> packed memmap shard."""
    import lora_core as lrc
    import shard_core as shc

    dedup_idx = shc.StreamingDedupIndex() if dedup else None
    if target_docs:
        filt = shc.DSIRFilter(temperature=dsir_temperature)
        filt.fit_target(iter(target_docs))
        filt.fit_raw(shc.iter_raw_stream(raw_paths), sample_docs=min(50_000, max(500, keep_docs * 2)))
        filt.finalize()
        picked = filt.select_streaming(shc.iter_raw_stream(raw_paths), k_keep=keep_docs, dedup=dedup_idx, seed=seed)
    else:
        picked = []
        for obj in shc.iter_raw_stream(raw_paths):
            txt = shc._extract_doc_text(obj)
            if not txt.strip():
                continue
            if dedup_idx is not None and dedup_idx.check_and_add(txt):
                continue
            picked.append(obj)
            if len(picked) >= keep_docs:
                break

    with shc.PackedShardWriter(out_dir, seq_len=seq_len, pad_id=0, vocab_size=int(len(meta.get("tokenizer.ggml.tokens") or []))) as wr:
        for obj in picked:
            if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                ex = CanonicalExample(ex_id="sh", source_id="sh", category="shard", kind="chat", messages=obj["messages"])
            elif isinstance(obj, dict) and ("question" in obj or "instruction" in obj) and ("answer" in obj or "output" in obj):
                q = str(obj.get("question") or obj.get("instruction") or "")
                a = str(obj.get("answer") or obj.get("output") or "")
                ex = CanonicalExample(
                    ex_id="sh", source_id="sh", category="shard", kind="qa",
                    messages=[{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                    question=q, answer=a,
                )
            else:
                txt = shc._extract_doc_text(obj)
                ex = CanonicalExample(ex_id="sh", source_id="sh", category="shard", kind="text", text=txt)
            ids, lbls = lrc.encode_example(tok, meta, ex, seq_len)
            if ids:
                wr.add_document(ids, lbls)
        smeta = wr.close()
    if dedup_idx is not None:
        smeta["dedup_seen"] = dedup_idx.n_seen
        smeta["dedup_dropped"] = dedup_idx.n_dup
    log(f"Streaming shard ready: {smeta['n_rows']} packed rows ({smeta['n_docs']} docs, {smeta['packing_utilization_pct']}% utilization).")
    return smeta
