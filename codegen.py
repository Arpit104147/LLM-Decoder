"""
GGUF → a standalone, readable model.py, scored against llama.cpp.

A GGUF file holds weights, settings and the tokenizer, but not the program that combines them. So the program is
taken from this app's engine (trace_core), which is itself checked against llama.cpp: the classes and functions
this one model needs are copied out of the engine's source, comments included, the trace recording is removed, and
a header describes every step with its formula, tensor names, shapes and number formats. The result needs only
numpy and gguf: nothing from this app.

The score says how closely that program agrees with llama.cpp on the real file: how often both pick the same next
token, and how far apart their probabilities are.
"""
import ast
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

import inspect_core as ic
import study_core as sc
import trace_core as tc

ROOT = Path(__file__).resolve().parent
INTERNAL = ("trace_core", "gguf_core", "inspect_core", "gguf_compat")

PASS_AGREEMENT = 95.0          # % of positions where both pick the same next token
PASS_DIFFERENCE = 0.02         # average probability difference over llama.cpp's 10 likeliest tokens
MIN_PROBABILITY_COVERAGE = 0.95
AUDIT_VERSION = 3


# ---------------------------------------------------------------- copying code out of the app's source

class Source:
    def __init__(self, name):
        self.name = name
        self.text = (ROOT / f"{name}.py").read_text(encoding="utf-8")
        self.lines = self.text.split("\n")
        self.defs, self.imports, self.aliases = {}, {}, {}
        for n in ast.parse(self.text).body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                self.defs.setdefault(n.name, []).append(n)
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in targets:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            self.defs.setdefault(x.id, []).append(n)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name in INTERNAL:
                        self.aliases[a.asname or a.name] = a.name
                    else:
                        self.imports[a.asname or a.name.split(".")[0]] = ("", f"import {a.name}" + (f" as {a.asname}" if a.asname else ""))
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    local = a.asname or a.name
                    if n.module in INTERNAL:
                        self.imports[local] = (n.module, a.name)
                    else:
                        self.imports[local] = ("", f"from {n.module} import {a.name}" + (f" as {a.asname}" if a.asname else ""))


def _records(stmt):
    """A statement that only records a trace (or checks for a stop request): left out of the generated program."""
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        f = stmt.value.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "rec":
            return True
        return isinstance(f, ast.Name) and f.id == "check_stop"
    return isinstance(stmt, ast.If) and any(isinstance(x, ast.Name) and x.id == "rec" for x in ast.walk(stmt.test))


def _cleaned(source, first, node):
    """Source lines first..end of node without the recording statements."""
    drop, keep_pass = set(), {}
    for parent in ast.walk(node):
        if isinstance(parent, ast.stmt) and parent.lineno in drop:
            continue
        for field in ("body", "orelse", "finalbody"):
            body = getattr(parent, field, None)
            if not isinstance(body, list) or not body or not isinstance(body[0], ast.stmt):
                continue
            gone = [s for s in body if _records(s)]
            for s in gone:
                drop.update(range(s.lineno, s.end_lineno + 1))
            if gone and len(gone) == len(body):                     # a block can't be empty
                keep_pass[gone[0].lineno] = " " * gone[0].col_offset + "pass"
    out = []
    for no in range(first, node.end_lineno + 1):
        if no in keep_pass:
            out.append(keep_pass[no])
        elif no not in drop:
            out.append(source.lines[no - 1])
    return "\n".join(out)


def _global_names(source, node):
    """Module-level names a piece of code reads (local variables and arguments don't count)."""
    names, others = set(), set()

    def walk(n, local):
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            a = n.args
            args = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [y for y in (a.vararg, a.kwarg) if y]}
            stored = {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
            stored |= {x.name for x in ast.walk(n) if isinstance(x, ast.FunctionDef) and x is not n}
            declared = {g for x in ast.walk(n) if isinstance(x, ast.Global) for g in x.names}
            for d in list(a.defaults) + [d for d in a.kw_defaults if d] + list(getattr(n, "decorator_list", [])):
                walk(d, local)
            inner = local | args | (stored - declared)
            for child in (n.body if isinstance(n.body, list) else [n.body]):
                if not (isinstance(child, ast.stmt) and _records(child)):
                    walk(child, inner)
            return
        if isinstance(n, ast.stmt) and _records(n):
            return
        if isinstance(n, ast.Name):
            if isinstance(n.ctx, ast.Load) and n.id not in local:
                names.add(n.id)
            return
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in source.aliases:
            others.add((source.aliases[n.value.id], n.attr))
            return
        for child in ast.iter_child_nodes(n):
            walk(child, local)

    walk(node, set())
    return names, others


class Collector:
    """Gathers definitions and everything they use, dependencies first."""

    def __init__(self):
        self.sources = {n: Source(n) for n in INTERNAL}
        self.seen, self.chunks, self.imports = set(), [], set()

    def take(self, module, name):
        if (module, name) in self.seen:
            return
        self.seen.add((module, name))
        src = self.sources[module]
        if name in src.defs:
            for node in src.defs[name]:
                if (module, node.lineno) in self.seen:
                    continue
                self.seen.add((module, node.lineno))
                first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
                while first > 1 and src.lines[first - 2].startswith("#") and not src.lines[first - 2].startswith("# ===="):
                    first -= 1                                        # keep the comment written above it
                self.need(module, node)
                self.chunks.append(_cleaned(src, first, node))
        elif name in src.imports:
            where, what = src.imports[name]
            if where:
                self.take(where, what)
            else:
                self.imports.add(what)

    def need(self, module, node):
        names, others = _global_names(self.sources[module], node)
        for n in sorted(names):
            self.take(module, n)
        for m, n in sorted(others):
            self.take(m, n)

    def section(self):
        """The code gathered since the last call."""
        out, self.chunks = "\n\n\n".join(self.chunks), []
        return out

    # ---- the model classes: only the methods a forward pass uses
    def model_classes(self, cls):
        src = self.sources["trace_core"]
        mro = [c for c in cls.__mro__ if c is not object]
        nodes = {c.__name__: src.defs[c.__name__][0] for c in mro}
        needed = {"__init__", "embed", "block", "final", "logits"}
        if cls.forward is not tc.Model.forward:
            needed.add("forward")
        while True:
            found = set(needed)
            for node in nodes.values():
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name in needed:
                        found |= _attributes(item, set(nodes))
                    elif not isinstance(item, ast.FunctionDef):
                        found |= _attributes(item, set(nodes))
            if found == needed:
                break
            needed = found
        for c in reversed(mro):
            node = nodes[c.__name__]
            keep = [i for i in node.body if not isinstance(i, ast.FunctionDef) or i.name in needed]
            for b in node.bases:
                if isinstance(b, ast.Name) and b.id not in nodes:
                    self.take("trace_core", b.id)
            parts, prev = [], node.lineno - 1
            first_body = node.body[0].lineno
            parts.append("\n".join(src.lines[node.lineno - 1:first_body - 1]))
            prev = first_body - 1
            for item in node.body:
                if item in keep:
                    self.need("trace_core", item)
                    parts.append(_cleaned(src, prev + 1, item))
                prev = item.end_lineno
            self.seen.add(("trace_core", c.__name__))
            self.chunks.append("\n".join(p for p in parts if p))


def _attributes(node, class_names):
    """Names used as self.x, super().x or SomeModelClass.x."""
    out = set()

    def walk(n):
        if isinstance(n, ast.stmt) and _records(n):
            return
        if isinstance(n, ast.Attribute):
            v = n.value
            if (isinstance(v, ast.Name) and (v.id == "self" or v.id in class_names)) or \
                    (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super"):
                out.add(n.attr)
        for child in ast.iter_child_nodes(n):
            walk(child)

    walk(node)
    return out


# ---------------------------------------------------------------- the header: what this model is

def _wrap(text, indent, width=112):
    if len(indent) + len(text) <= width:                          # short formulas keep their spacing
        return [indent + text]
    words, line, out = text.split(), "", []
    for w in words:
        if line and len(indent) + len(line) + len(w) + 1 > width:
            out.append(indent + line)
            line = w
        else:
            line = f"{line} {w}" if line else w
    return out + ([indent + line] if line else [])


def _ranges(nums):
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if i == j else f"{nums[i]}–{nums[j]}")
        i = j + 1
    return ", ".join(out)


def model_card(path):
    o, p = sc.overview(path), sc.pipeline(path)
    L = [f"{o['name']}  —  {o['architecture']}",
         f"{o['params'] / 1e9:.3g} billion weights, {o['file_bytes'] / 1e9:.2f} GB on disk, {o['n_layers']} layers, "
         f"hidden size {o['hidden']:,}, vocabulary {o['vocab']:,}", "",
         "Generated by LLM Decoder from the GGUF file. " + p["status_note"], "",
         "Run it:   python model.py /path/to/model.gguf \"The capital of France is\"", "",
         "SETTINGS (from the file)"]
    for s in o["settings"]:
        L.append(f"  {s['key']:<52} {s['value']}")
    L += ["", "NUMBER FORMATS"]
    for t in o["storage"]["by_type"]:
        L.append(f"  {t['type']:<8} {t['bytes'] / 1e9:7.2f} GB  {t['bits']:>5} bits/weight  {t['how']}")

    def ops(items, layer):
        for op in items:
            L.append(f"  • {op['title']}" + ("" if op["status"] == "checked" else f"   [{op['status']}]"))
            for m in op["math"]:
                L.extend(_wrap(m, "        "))
            for t in op["tensors"]:
                L.append(f"        {t['part']:<9} {t['name']}  {t['shape']}  {t['type']}")

    L += ["", "BEFORE THE LAYERS"]
    ops(p["pre"], None)
    for ty in p["types"]:
        L += ["", f"LAYER TYPE: {ty['label']}   (layers {_ranges(ty['layers'])}; tensor names shown for layer {ty['layers'][0]})"]
        ops(ty["ops"], ty["layers"][0])
    L += ["", "AFTER THE LAYERS"]
    ops(p["post"], None)
    # File-supplied strings can contain line breaks. Every physical line in
    # the header must remain a comment before the benchmark imports the file.
    return "\n".join(("# " + line).rstrip() for x in L for line in (str(x).splitlines() or [""]))


# ---------------------------------------------------------------- the program

RUNNER = '''# ============================================================== running it

def load(path, cache_gb=None, cpu_dot=True):
    """Model and tokenizer from the GGUF file. Weights stay in the file and are unpacked when a layer needs them."""
    reader = open_gguf(Path(path))[0]
    meta = {k: json_safe(v) for k, v in read_metadata(reader).items()}
    tensors = {t.name: t for t in reader.tensors}
    if meta.get("general.architecture") != MODEL_ARCH or meta.get("tokenizer.ggml.model") != TOKENIZER_KIND:
        raise ValueError(f"This program expects {MODEL_ARCH} with tokenizer {TOKENIZER_KIND}")
    budget = int(cache_gb * 1e9) if cache_gb is not None else None
    weights = LazyWeights(tensors, list(tensors), {n: _natural_shape(t) for n, t in tensors.items()},
                          budget=budget, cpu_dot=cpu_dot)
    weights._reader = reader
    _check_weight_scales(weights)
    return MODEL_CLASS(weights, meta, meta["general.architecture"]), TOKENIZER_CLASS(meta), meta


def forward(model, ids, st):
    """One pass over some new tokens: returns, for each of them, the scores of every possible next token."""
    x = model.embed(ids)
    pos = np.arange(st.pos, st.pos + len(ids))
    for layer in range(model.n_layer):
        x = model.block(layer, x, pos, st, None)[0].astype(np.float32, copy=False)
    st.pos += len(ids)
    return model.logits(model.final(x))


def main():
    p = argparse.ArgumentParser(description="Generate text with this model in plain numpy.")
    p.add_argument("model", help="the .gguf file (the first part of a split model)")
    p.add_argument("prompt")
    p.add_argument("-n", "--tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--chat", action="store_true", help="wrap the prompt in the model's chat template")
    p.add_argument("--cache-gb", type=float, help="memory for unpacked weights (default: 45%% of RAM)")
    p.add_argument("--float-inputs", action="store_true", help="skip CPU quantized-dot input rounding")
    a = p.parse_args()
    if a.tokens < 0 or (a.cache_gb is not None and a.cache_gb < 0):
        p.error("--tokens and --cache-gb must be non-negative")
    model, tok, meta = load(a.model, a.cache_gb, cpu_dot=not a.float_inputs)
    text = render_chat(meta, [{"role": "user", "content": a.prompt}]) if a.chat else a.prompt
    ids = prompt_ids(tok, text)
    if not ids:
        p.error("this prompt produced no tokens")
    rng, st, new = np.random.default_rng(0), State(model.n_layer), []
    scores = forward(model, ids, st)[-1]
    for i in range(a.tokens):
        y = _sample(scores, a.temperature, 0.95, 40, rng)
        if tok.is_stop(y):
            break
        new.append(y)
        if i + 1 < a.tokens:
            scores = forward(model, [y], st)[-1]
    print(tok.decode(new))


if __name__ == "__main__":
    main()
'''

FORWARD_OWN = '''def forward(model, ids, st):
    """One pass over some new tokens: returns, for each of them, the scores of every possible next token."""
    return model.logits(model.forward(ids, st, None))
'''


def supported(path):
    """Can code be generated for this file? {supported, reason}"""
    m = sc.open_model(path)
    s = sc.engine_support(m)
    return s


def generate(path):
    """The text of model.py for this GGUF file."""
    ok = supported(path)
    if not ok["supported"]:
        raise ValueError(ok["reason"])
    m = sc.open_model(path)
    meta = m["meta"]
    cls = tc.ARCHS[meta["general.architecture"]]
    tok_cls = tc.TOKENIZERS[meta["tokenizer.ggml.model"]]
    c = Collector()

    for module, name in (("gguf_core", "open_gguf"), ("gguf_core", "read_metadata"), ("gguf_core", "json_safe"),
                         ("trace_core", "_natural_shape"), ("trace_core", "LazyWeights")):
        c.take(module, name)
    reading = c.section()
    c.take("trace_core", tok_cls.__name__)
    c.take("trace_core", "prompt_ids")
    c.take("trace_core", "render_chat")
    tokenizer = c.section()
    c.model_classes(cls)
    for name in ("_check_weight_scales", "State", "_sample"):
        c.take("trace_core", name)
    engine = c.section()

    runner = RUNNER
    if cls.forward is not tc.Model.forward:
        a, b = runner.index("def forward("), runner.index("def main()")
        runner = runner[:a] + FORWARD_OWN + "\n\n" + runner[b:]
    imports = sorted(c.imports | {"import argparse", "import numpy as np", "from pathlib import Path"})
    code = "\n\n".join([
        model_card(path),
        "\n".join(imports),
        "# ============================================================== 1. reading the GGUF file\n\n" + reading,
        "# ============================================================== 2. tokenizer\n\n" + tokenizer,
        "# ============================================================== 3. the model's maths\n\n" + engine,
        f"MODEL_CLASS = {cls.__name__}\nTOKENIZER_CLASS = {tok_cls.__name__}\n"
        f"MODEL_ARCH = {meta['general.architecture']!r}\nTOKENIZER_KIND = {meta['tokenizer.ggml.model']!r}",
        runner,
    ])
    for alias in ("core", "ic"):                                  # everything lives in this one file now
        code = _drop_prefix(code, alias)
    compile(code, "model.py", "exec")
    return code


def generate_native(path):
    """Emit a local llama.cpp runner for files outside the NumPy registry."""
    m = sc.open_model(path)
    header = ["# Native llama.cpp runner. The original GGUF is required.",
              "# The model operations are implemented by the installed llama.cpp executable.",
              "# Usage: python model.py /path/to/model.gguf 'A prompt' --server /path/to/llama-server",
              f"# Architecture: {m['meta']['general.architecture']!r}",
              "# Tensor inventory (GGUF name, shape, format, shard, byte offset)"]
    for t in m["tensors"].values():
        # A file can contain line breaks in a tensor name. repr keeps the inventory inside the comment.
        header.append(f"# {t['name']!r}  {t['shape']}  {t['type']}  {t['shard']!r}  {t['offset']}")
    code = "\n".join(header) + "\n\n" + NATIVE_RUNNER
    compile(code, "model.py", "exec")
    return code


NATIVE_RUNNER = '''import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="Run a GGUF using a local llama.cpp installation.")
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("--server", default=os.environ.get("LLAMA_SERVER") or shutil.which("llama-server"))
    p.add_argument("-n", "--tokens", default=32, type=int)
    p.add_argument("--context", default=2048, type=int)
    a = p.parse_args()
    if not a.server:
        p.error("set LLAMA_SERVER or pass --server with the path to llama-server")
    model = Path(a.model).expanduser().resolve()
    match = re.fullmatch(r"(.+)-[0-9]{5}-of-([0-9]{5})[.]gguf", model.name, re.IGNORECASE)
    if match:
        model = model.with_name(f"{match[1]}-00001-of-{match[2]}.gguf")
    if not model.is_file() or not 0 < a.tokens < a.context:
        p.error("select a readable GGUF and a positive reply length smaller than the context")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    root = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen([a.server, "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                                 "-c", str(a.context), "-ngl", "0", "--no-warmup", "-np", "1"],
                                stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urllib.request.urlopen(root + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                log.seek(0)
                detail = log.read().decode(errors="replace")[-1600:]
                p.exit(1, "llama.cpp could not load this GGUF.\\n" + detail + "\\n")
            payload = {"prompt": a.prompt, "temperature": 0, "n_predict": a.tokens}
            req = urllib.request.Request(root + "/completion", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as reply:
                print(json.load(reply)["content"])
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
'''


def _drop_prefix(code, alias):
    """core._decode(…) → _decode(…)."""
    lines = code.split("\n")
    spots = [n.value for n in ast.walk(ast.parse(code))
             if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == alias]
    for v in sorted(spots, key=lambda v: (v.lineno, v.col_offset), reverse=True):
        raw = lines[v.lineno - 1].encode("utf-8")                    # ast columns count bytes
        lines[v.lineno - 1] = (raw[:v.col_offset] + raw[v.col_offset + len(alias) + 1:]).decode("utf-8")
    return "\n".join(lines)


# ---------------------------------------------------------------- the score against llama.cpp

# Runs in a clean interpreter so the emitted file cannot find the app's modules.
CHECK = '''
import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location("model", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
with open(sys.argv[3], encoding="utf-8") as f:
    job = json.load(f)
model, tok, meta = m.load(sys.argv[2], job["cache_gb"], cpu_dot=job["cpu_dot"])
out = []
for k, case in enumerate(job["cases"]):
    print(f"STEP {k + 1}/{len(job['cases'])}", flush=True)
    st = m.State(model.n_layer)
    rows = []
    for j, top in enumerate(case["top"]):
        # Feed the same prefix to both implementations. One error must not
        # change the input to all later comparisons.
        ids = [case["tokens"][j - 1]] if j else case["prompt"]
        row = m.forward(model, ids, st)[-1].astype(np.float64)
        if np.isnan(row).any() or np.isposinf(row).any() or not np.isfinite(row).any():
            raise ValueError(f"Invalid logits in prompt {k + 1} at prediction {j + 1}")
        z = row - row.max()
        p = np.exp(z)
        p /= p.sum()
        pick = int(np.argmax(row))
        rows.append({"pick": pick, "p_pick": float(p[pick]), "p": [float(p[i]) for i, _ in top]})
    out.append({"rows": rows, "tokenized": m.prompt_ids(tok, case["text"])})
with open(sys.argv[4], "w", encoding="utf-8") as f:
    json.dump(out, f, allow_nan=False)
'''

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Water boils at a temperature of",
    "2, 4, 8, 16, 32,",
    "Once upon a time, there was a",
    "中文里，水的化学式是",
    "भारत की राजधानी है",
    "A café sells 17 cakes in the morning and 8 after lunch. The total is",
]


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise tc.Stopped("Stopped")


def _watch_process(process, cancel):
    """A stop request must interrupt a blocked HTTP or stdout read."""
    done = threading.Event()

    def watch():
        while not done.wait(0.1):
            if cancel.is_set():
                if process.poll() is None:
                    process.kill()
                return

    if cancel is not None:
        threading.Thread(target=watch, daemon=True).start()
    return done


class _Server:
    """The local CPU graph with Float32 KV cache and standard weight layouts."""

    def __init__(self, model, ctx, cancel=None, server=None):
        self.port = _free_port()
        self.log = tempfile.TemporaryFile()
        self.cancel = cancel
        exe = str(server or ic.find_llama_server())
        try:
            self.p = subprocess.Popen(
                [exe, "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port), "-c", str(ctx),
                 "-ngl", "0", "--device", "none", "--no-op-offload", "--no-repack", "-ctk", "f32", "-ctv", "f32",
                 "-fa", "off", "--no-warmup", "-np", "1", "-t", str(min(4, os.cpu_count() or 1))],
                stdout=subprocess.DEVNULL, stderr=self.log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except BaseException:
            self.log.close()
            raise
        self.done = _watch_process(self.p, cancel)
        deadline = time.monotonic() + 600
        try:
            while time.monotonic() < deadline:
                _check_cancel(cancel)
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1):
                        return
                except OSError:
                    if self.p.poll() is not None:
                        break
                    time.sleep(0.25)
            _check_cancel(cancel)
            self.log.seek(0)
            lines = self.log.read().decode(errors="replace").splitlines()[-16:]
            raise RuntimeError("llama.cpp couldn't load this model:\n" + "\n".join(lines)[-1800:])
        except BaseException:
            self.close()
            raise

    def post(self, where, data):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{where}", json.dumps(data).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as response:
                return json.load(response)
        except (OSError, EOFError) as e:
            _check_cancel(self.cancel)
            if isinstance(e, urllib.error.HTTPError):
                raise RuntimeError(f"llama.cpp returned HTTP {e.code}: {e.read(1200).decode(errors='replace')}") from e
            raise

    def close(self):
        self.done.set()
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()
        self.log.close()


def benchmark_stamp(path, code):
    """Identify the exact input and emitted program a badge describes."""
    m = sc.open_model(path)
    return {"version": AUDIT_VERSION, "files": [list(part) for part in m["stamp"]],
            "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()}


def _reference_probabilities(probs, tokens):
    """Map the server's sparse probability records to unambiguous token positions."""
    # A separate EOS record can follow the returned continuation. If all
    # preceding records line up we can read them directly.
    if len(probs) >= len(tokens) and all(p.get("id") == token for p, token in zip(probs, tokens)):
        probs = probs[:len(tokens)]
        first = last = list(range(len(tokens)))
    else:
        def positions(ids, order):
            out = []
            for token in ids:
                for i in order:
                    if tokens[i] == token:
                        out.append(i)
                        break
                else:
                    return []
            return out

        ids = [p.get("id") for p in probs]
        first = positions(ids, iter(range(len(tokens))))
        last = positions(reversed(ids), iter(reversed(range(len(tokens)))))[::-1]
    aligned = [[] for _ in tokens]
    for a, b, p in zip(first, last, probs):
        if a == b:
            aligned[a] = [(int(t["id"]), math.exp(float(t["logprob"]))) for t in p.get("top_logprobs", [])
                          if t.get("logprob") is not None]
    return aligned


def score(path, code, log=lambda m: None, cancel=None, prompts=None, n_new=None, server=None, *,
          cache_gb=None, cpu_dot=True):
    """Compare independent tokenizers and next-token distributions on the reference continuation."""
    m = sc.open_model(path)
    size = sum(s for _p, _t, s in m["stamp"])
    prompts = (PROMPTS[:4] if size > 4e9 else PROMPTS) if prompts is None else list(prompts)
    n_new = (8 if size > 4e9 else 12) if n_new is None else int(n_new)
    if not prompts or not 1 <= n_new <= 512:
        raise ValueError("Provide at least one prompt and a prediction limit from 1 to 512")
    exe = server or ic.find_llama_server()
    tok = sc.get_tokenizer(m)
    log("Starting llama.cpp for the reference answers…")
    srv = _Server(m["path"], 1024, cancel, exe)
    cases = []
    try:
        for i, prompt in enumerate(prompts):
            _check_cancel(cancel)
            log(f"llama.cpp: prompt {i + 1}/{len(prompts)}…")
            tokens = srv.post("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
            ids = [int(t["id"] if isinstance(t, dict) else t) for t in tokens]
            if not ids or len(ids) + n_new >= 1024:
                raise ValueError(f"Prompt {i + 1} needs at least one token and must fit with its continuation in 1024 tokens")
            r = srv.post("/completion", {"prompt": ids, "n_predict": n_new, "temperature": 0, "top_k": 1,
                                         "samplers": ["top_k"], "n_probs": 10, "cache_prompt": False,
                                         "post_sampling_probs": False, "return_tokens": True})
            new_ids = r.get("tokens") or []
            candidates = _reference_probabilities(r.get("completion_probabilities") or [], new_ids)
            cases.append({"text": prompt, "prompt": ids, "tokens": new_ids, "top": candidates})
    finally:
        srv.close()

    with tempfile.TemporaryDirectory(prefix="llmdec_code_") as folder:
        tmp = Path(folder)
        (tmp / "model.py").write_text(code, encoding="utf-8")
        job = {"cases": cases, "cache_gb": cache_gb, "cpu_dot": cpu_dot}
        (tmp / "job.json").write_text(json.dumps(job), encoding="utf-8")
        _check_cancel(cancel)
        log("Running the generated program with its token-by-token cache…")
        p = subprocess.Popen([sys.executable, "-I", "-B", "-c", CHECK, str(tmp / "model.py"), m["path"],
                              str(tmp / "job.json"), str(tmp / "out.json")],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        done = _watch_process(p, cancel)
        tail = []
        try:
            with p.stdout:
                for line in p.stdout:
                    tail = (tail + [line.rstrip()])[-12:]
                    if line.startswith("STEP "):
                        log(f"Generated program: prompt {line[5:].strip()}…")
            p.wait()
        finally:
            done.set()
            if p.poll() is None:
                p.kill()
                p.wait()
        _check_cancel(cancel)
        if p.returncode:
            raise RuntimeError("The generated program failed:\n" + "\n".join(tail))
        mine = json.loads((tmp / "out.json").read_text(encoding="utf-8"))

    agree, same_tokens, worst = 0, 0, 0.0
    diffs, rows = [], []
    for c, result in zip(cases, mine, strict=True):
        same_tokens += result["tokenized"] == c["prompt"]
        for step, (top, row, chosen) in enumerate(zip(c["top"], result["rows"], c["tokens"], strict=True), 1):
            same = row["pick"] == chosen
            agree += same
            if top:
                d = [abs(a - b) for (_i, a), b in zip(top, row["p"], strict=True)]
                diffs.append(sum(d) / len(d))
                worst = max(worst, max(d))
            rows.append({"text": c["text"], "step": step, "llama_id": chosen, "ours_id": row["pick"],
                         "llama": tok.piece(chosen), "ours": tok.piece(row["pick"]), "same": same,
                         "p_llama": dict(top).get(chosen), "p_ours": row["p_pick"]})
    positions = len(rows)
    if not positions:
        raise RuntimeError("llama.cpp returned no continuation tokens for these prompts")
    agreement = 100.0 * agree / positions
    difference = sum(diffs) / len(diffs) if diffs else None
    coverage = len(diffs) / positions
    return {"positions": positions, "matches": agree, "agreement": round(agreement, 1),
            "probability_positions": len(diffs), "difference": difference, "largest": worst if diffs else None,
            "tokenizer": f"{same_tokens}/{len(cases)}", "min_agreement": PASS_AGREEMENT,
            "min_probability_coverage": MIN_PROBABILITY_COVERAGE,
            "passed": agreement >= PASS_AGREEMENT and coverage >= MIN_PROBABILITY_COVERAGE
                      and difference <= PASS_DIFFERENCE and same_tokens == len(cases),
            "rows": rows, "llama_cpp": str(exe), "mode": "incremental", "cpu_dot": cpu_dot,
            "benchmark": benchmark_stamp(path, code)}


# ---------------------------------------------------------------- native PyTorch code generator

def pytorch_supported(path):
    import codegen_pytorch as cgp
    return cgp.pytorch_supported(path)


def generate_pytorch(path):
    import codegen_pytorch as cgp
    return cgp.generate_pytorch(path)


def generate_pytorch_package(path):
    import codegen_pytorch as cgp
    return cgp.generate_pytorch_package(path)


def generate_pytorch_zip(path):
    import codegen_pytorch as cgp
    return cgp.generate_pytorch_zip(path)


def pytorch_benchmark_stamp(path, code):
    import codegen_pytorch as cgp
    return cgp.pytorch_benchmark_stamp(path, code)


def score_pytorch(path, code=None, log=lambda m: None, cancel=None, prompts=None, n_new=None, server=None, *,
                  require_llama_cpp=False):
    import codegen_pytorch as cgp
    return cgp.score_pytorch(path, code, log=log, cancel=cancel, prompts=prompts, n_new=n_new, server=server,
                             require_llama_cpp=require_llama_cpp)
