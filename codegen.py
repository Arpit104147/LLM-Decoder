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
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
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
    return "\n".join(("# " + x).rstrip() for x in L)


# ---------------------------------------------------------------- the program

RUNNER = '''# ============================================================== running it

def load(path, cache_gb=None):
    """Model and tokenizer from the GGUF file. Weights stay in the file and are unpacked when a layer needs them."""
    reader = open_gguf(Path(path))[0]
    meta = {k: json_safe(v) for k, v in read_metadata(reader).items()}
    tensors = {t.name: t for t in reader.tensors}
    budget = int(cache_gb * 1e9) if cache_gb else None
    weights = LazyWeights(tensors, list(tensors), {n: _natural_shape(t) for n, t in tensors.items()}, budget=budget)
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
    a = p.parse_args()
    model, tok, meta = load(a.model, a.cache_gb)
    text = render_chat(meta, [{"role": "user", "content": a.prompt}]) if a.chat else a.prompt
    ids = prompt_ids(tok, text)
    rng, st, new = np.random.default_rng(0), State(model.n_layer), []
    scores = forward(model, ids, st)[-1]
    shown = ""
    for _ in range(a.tokens):
        y = _sample(scores, a.temperature, 0.95, 40, rng)
        if tok.is_stop(y):
            break
        new.append(y)
        full = tok.decode(new)
        print(full[len(shown):], end="", flush=True)
        shown = full
        scores = forward(model, [y], st)[-1]
    print()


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
    if s["supported"]:
        names = list(m["tensors"])
        shapes = tc.LazyWeights({}, names, {n: tc._unpadded(m["tensors"][n]["shape"]) for n in names}, budget=0)
        try:
            tc._check_weight_scales(shapes)                  # shapes only: nothing is read from the file
        except ValueError as e:
            return {"supported": False, "reason": str(e)}
        return s
    return {"supported": False, "reason": s["reason"] + " There is no checked maths to write the program from, and "
                                                        "the GGUF file alone doesn't contain it."}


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
        f"MODEL_CLASS = {cls.__name__}\nTOKENIZER_CLASS = {tok_cls.__name__}",
        runner,
    ])
    for alias in ("core", "ic"):                                  # everything lives in this one file now
        code = _drop_prefix(code, alias)
    compile(code, "model.py", "exec")
    return code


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

# runs the generated file by itself (python -I: the app's folder is not importable) and reports its numbers
CHECK = '''
import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location("model", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
job = json.load(open(sys.argv[3]))
model, tok, meta = m.load(sys.argv[2])
out = []
for k, case in enumerate(job["cases"]):
    print(f"STEP {k + 1}/{len(job['cases'])}", flush=True)
    st = m.State(model.n_layer)
    ids = case["prompt"] + case["tokens"][:-1]
    scores = m.forward(model, ids, st)[len(case["prompt"]) - 1:]
    rows = []
    for row, top in zip(scores, case["top"]):
        z = row.astype(np.float64) - row.max()
        lp = z - np.log(np.exp(z).sum())
        rows.append({"pick": int(np.argmax(row)), "p": [float(np.exp(lp[i])) for i, _ in top]})
    out.append({"rows": rows, "tokenized": tok.encode(case["text"])})
json.dump(out, open(sys.argv[4], "w"))
'''

PROMPTS = ["The capital of France is", "def fibonacci(n):\n    ", "Once upon a time, there was a",
           "Water boils at a temperature of"]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Server:
    """llama.cpp on the CPU with full-precision caches, so that differences come from the program, not from llama."""

    def __init__(self, model, ctx, cancel=None, server=None):
        self.port = _free_port()
        self.log = tempfile.TemporaryFile()
        exe = str(server or ic.find_llama_server())
        self.p = subprocess.Popen(
            [exe, "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port), "-c", str(ctx), "-ngl", "0",
             "--device", "none", "--no-op-offload", "-ctk", "f32", "-ctv", "f32", "-fa", "off", "--no-warmup", "-np", "1"],
            stdout=subprocess.DEVNULL, stderr=self.log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        start = time.time()
        while time.time() - start < 600:
            if cancel is not None and cancel.is_set():
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1)
                return
            except Exception:
                if self.p.poll() is not None:
                    break
                time.sleep(0.3)
        self.log.seek(0)
        msg = self.log.read().decode(errors="replace")
        self.close()
        if cancel is not None and cancel.is_set():
            raise tc.Stopped("Stopped")
        lines = [x for x in msg.splitlines() if "error" in x.lower() or "failed" in x.lower() or "unknown" in x.lower()]
        raise RuntimeError("llama.cpp couldn't load this model:\n" + "\n".join(lines)[-800:])

    def post(self, where, data):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{where}", json.dumps(data).encode(),
                                     {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=1800).read())

    def close(self):
        self.p.kill()
        self.p.wait()
        self.log.close()


def score(path, code, log=lambda m: None, cancel=None, prompts=None, n_new=None, server=None):
    """Runs llama.cpp and the generated program on the same prompts and compares every next-token prediction."""
    m = sc.open_model(path)
    size = sum(s for _p, _t, s in m["stamp"])
    prompts = prompts or (PROMPTS[:2] if size > 4e9 else PROMPTS)
    n_new = n_new or (6 if size > 4e9 else 16)
    tok = sc.get_tokenizer(m)
    cases = [{"text": t, "prompt": [int(i) for i in tc.prompt_ids(tok, t)]} for t in prompts]
    log("Starting llama.cpp for the reference answers…")
    srv = _Server(m["path"], 1024, cancel, server)
    try:
        for i, c in enumerate(cases):
            if cancel is not None and cancel.is_set():
                raise tc.Stopped("Stopped")
            log(f"llama.cpp: prompt {i + 1}/{len(cases)}…")
            c["llama_tokens"] = [t["id"] if isinstance(t, dict) else t for t in
                                 srv.post("/tokenize", {"content": c["text"], "add_special": False,
                                                        "parse_special": True})["tokens"]]
            r = srv.post("/completion", {"prompt": c["prompt"], "n_predict": n_new, "temperature": 0, "top_k": 1,
                                         "samplers": ["top_k"], "n_probs": 10, "cache_prompt": False,
                                         "return_tokens": True})
            probs = r.get("completion_probabilities") or []
            tokens = r.get("tokens") or []
            n = min(len(probs), len(tokens))
            c["tokens"] = tokens[:n]
            c["top"] = [[(t["id"], math.exp(t["logprob"])) for t in probs[j].get("top_logprobs") or []] for j in range(n)]
    finally:
        srv.close()
    cases = [c for c in cases if c["tokens"] and all(c["top"])]
    if not cases:
        raise RuntimeError("llama.cpp returned no probabilities to compare with")

    with tempfile.TemporaryDirectory(prefix="llmdec_code_") as tmp:
        tmp = Path(tmp)
        (tmp / "model.py").write_text(code, encoding="utf-8")
        (tmp / "job.json").write_text(json.dumps({"cases": cases}))
        log("Running the generated program on the same tokens…")
        p = subprocess.Popen([sys.executable, "-I", "-B", "-c", CHECK, str(tmp / "model.py"), m["path"],
                              str(tmp / "job.json"), str(tmp / "out.json")],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        tail = []
        try:
            for line in p.stdout:
                tail = (tail + [line.rstrip()])[-12:]
                if line.startswith("STEP "):
                    log(f"Generated program: prompt {line[5:].strip()}…")
                if cancel is not None and cancel.is_set():
                    raise tc.Stopped("Stopped")
            p.wait()
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
        if p.returncode:
            raise RuntimeError("The generated program failed:\n" + "\n".join(tail))
        mine = json.loads((tmp / "out.json").read_text())

    n = agree = 0
    diffs, worst, rows = [], 0.0, []
    same_tokens = 0
    for c, r in zip(cases, mine):
        same_tokens += r["tokenized"] == c["llama_tokens"]
        for top, row, chosen in zip(c["top"], r["rows"], c["tokens"]):
            n += 1
            agree += row["pick"] == chosen
            d = [abs(a - b) for (_i, a), b in zip(top, row["p"])]
            diffs.append(sum(d) / len(d))
            worst = max(worst, max(d))
            rows.append({"text": c["text"], "llama": tok.piece(chosen), "ours": tok.piece(row["pick"]),
                         "same": row["pick"] == chosen, "p_llama": round(top[0][1], 4), "p_ours": round(row["p"][0], 4)})
    agreement = 100.0 * agree / n
    difference = sum(diffs) / len(diffs)
    return {"positions": n, "agreement": round(agreement, 1), "difference": difference, "largest": worst,
            "tokenizer": f"{same_tokens}/{len(cases)}",
            "passed": agreement >= PASS_AGREEMENT and difference <= PASS_DIFFERENCE and same_tokens == len(cases),
            "rows": rows, "llama_cpp": str(server or ic.find_llama_server())}
