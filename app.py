"""
LLM Decoder - local web app.
Run:  python app.py      (opens http://127.0.0.1:8765 in your browser)
"""
import functools
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path

# Small decode batches are usually memory-bandwidth limited. Leave cores
# available for the browser and honor explicit workstation settings.
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(min(4, os.cpu_count() or 1)))

import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory

import gguf_core as core
import inspect_core as ic
import trace_core as tc
import native_core as nc
import fix_core as fc
import effects_core as ec
import test_core as tst
import validate_core as vc
import codegen as cg
import study_core as sc
import dataset_core as dsc
import recommend_core as rcc
import lora_core as lrc
import train_dispatch as tdp
import verify_core as vfc
import zo_core as zoc

PORT = 8765
app = Flask(__name__, static_folder="static", static_url_path="/static")
JOBS = {}
CANCEL = {}
BUSY = threading.Lock()  # one long job (extract/export/grow) at a time


def err(msg, code=400, **extra):
    return jsonify({"error": msg, **extra}), code


def ws_dir(ws):
    try:
        return core.workspace_dir(ws)
    except FileNotFoundError:
        abort(404, f"No workspace named {ws!r}")


def entry(d, name):
    for e in core.load_manifest(d):
        if e["name"] == name:
            return e
    abort(404, f"No tensor named {name!r}")


def body():
    return request.get_json(force=True, silent=True) or {}


# ------------------------------------------------------------------ background jobs

TITLES = {"trace_effects": "measuring which layers decided a token", "recommend": "computing an edit",
          "analyze": "analysing a test", "run": "running a test", "chat": "writing a chat reply",
          "export_gguf": "exporting a GGUF", "solve": "computing an edit", "extract_workspace": "extracting a model",
          "reply_effects": "measuring layers over a reply", "trace_reply_effects": "measuring layers over a reply",
          "check": "checking an edit on held-out questions", "search": "finding an edit that helps held-out questions",
          "measure_changes": "measuring the changes", "export_xlsx": "writing the Excel workbook",
          "import_xlsx": "reading the Excel workbook", "add_layers": "adding layers", "add_tokens": "adding tokens",
          "insert_slices": "inserting rows / columns", "undo_last": "undoing a change",
          "install_to_lmstudio": "adding the model to LM Studio", "logit_lens": "running the logit lens",
          "relink_source": "checking the model file",
          "recommend_mix": "analysing weights & probing datasets",
          "train_lora": "training LoRA adapter",
          "surgical_mixture": "running multi-dataset weight surgery"}
KEEP_JOBS = 20          # finished jobs remembered (the page reads a job's result right after it ends)
RUNNING = {}            # the job holding BUSY: {"job", "title", "started"}
STOPPABLE = {"trace_effects", "reply_effects", "trace_reply_effects", "recommend", "analyze", "solve", "run", "check", "search",
             "recommend_mix", "train_lora", "surgical_mixture"}   # loops that call check_stop()


def start_job(fn, *args, stream=False, title=None, stoppable=None, **kwargs):
    """Run fn in the background. stream=True also passes emit(item) (items the page reads as they come, e.g.
    generated tokens). fn gets cancel (a threading.Event set by POST /api/jobs/<id>/cancel) when it takes one.
    stoppable: say so for a function (a lambda) whose loop calls check_stop()."""
    import inspect
    if not BUSY.acquire(blocking=False):
        return None
    for old in [j for j, v in JOBS.items() if v["status"] != "running"][:-KEEP_JOBS]:
        JOBS.pop(old, None)                             # results can be large (a whole test, a chat's trace summary)
        CANCEL.pop(old, None)
    jid = uuid.uuid4().hex[:10]
    updates = threading.Condition()
    job = JOBS[jid] = {"status": "running", "log": [], "result": None, "error": None, "stream": [],
                       "_updates": updates}
    CANCEL[jid] = threading.Event()

    def append(key, item):
        with updates:
            job[key].append(item)
            updates.notify_all()

    try:
        takes_cancel = "cancel" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        takes_cancel = False
    if stream:
        kwargs.update(emit=lambda item: append("stream", item))
    if stream or takes_cancel:
        kwargs.update(cancel=CANCEL[jid])
    job["stoppable"] = bool(stream or takes_cancel or getattr(fn, "__name__", "") in STOPPABLE) if stoppable is None else bool(stoppable)
    RUNNING.clear()
    RUNNING.update(job=jid, title=title or TITLES.get(getattr(fn, "__name__", ""), "a task"), started=time.time(),
                   stoppable=job["stoppable"])

    def run():
        tc.set_stop_flag(CANCEL[jid])
        result, error = None, None
        try:
            result = fn(*args, log=lambda m: append("log", str(m)), **kwargs)
        except tc.Stopped:
            error = "Stopped"
        except Exception as e:
            error = str(e) or type(e).__name__
        finally:
            tc.set_stop_flag(None)
            with updates:
                job.update(result=result, error=error, status="error" if error else "done")
                RUNNING.clear()
                BUSY.release()
                updates.notify_all()

    threading.Thread(target=run, daemon=True).start()
    return jid


def job_response(jid):
    if jid:
        return jsonify({"job": jid, "stoppable": bool(JOBS[jid].get("stoppable"))})
    return busy_error()


def busy_error():
    r = dict(RUNNING)
    what = f" ({r['title']}, {int(time.time() - r['started'])} s so far)" if r else ""
    return err(f"Another task is still running{what}. Wait for it to finish" + (", or stop it." if r.get("stoppable") else "."),
               409, running=r.get("job"), stoppable=bool(r.get("stoppable")))


def when_idle(view):
    """For requests that change the workspace (or the loaded model) directly: refused while a background task is
    running, which reads the same files and weights (an export, a test, a reply being written)."""
    @functools.wraps(view)
    def wrapped(*a, **k):
        if BUSY.locked():
            return busy_error()
        return view(*a, **k)
    return wrapped


@app.get("/api/jobs/current")
def job_current():
    r = dict(RUNNING)
    return jsonify({**r, "seconds": int(time.time() - r["started"])} if r else {})


@app.get("/api/jobs/<jid>")
def job_status(jid):
    job = JOBS.get(jid) or abort(404)
    since, ssince = int(request.args.get("since", 0)), int(request.args.get("ssince", 0))
    with job["_updates"]:
        info = {k: v for k, v in job.items() if k != "_updates"}
        info.update(log=job["log"][since:], log_len=len(job["log"]),
                    stream=job["stream"][ssince:], stream_len=len(job["stream"]))
    return jsonify(info)


@app.get("/api/jobs/<jid>/events")
def job_events(jid):
    """Send worker events once as they arrive, with no browser replay delay."""
    job = JOBS.get(jid) or abort(404)
    updates = job["_updates"]

    def generate():
        seen = log_seen = 0
        while True:
            with updates:
                updates.wait_for(lambda: (job["status"] != "running" or len(job["stream"]) > seen
                                          or len(job["log"]) > log_seen), timeout=10)
                events, logs = job["stream"][seen:], job["log"][log_seen:]
                seen += len(events)
                log_seen += len(logs)
                status = job["status"]
                packet = {"stream": events, "log": logs, "status": status}
                if status != "running":
                    packet.update(result=job["result"], error=job["error"])
            try:
                line = json.dumps(packet, allow_nan=False) + "\n"
            except ValueError:
                line = json.dumps({"stream": [], "log": [], "status": "error",
                                   "result": None, "error": "Stream produced a non-finite number."}) + "\n"
                status = "error"
            yield line
            if status != "running":
                return

    return Response(generate(), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/jobs/<jid>/cancel")
def job_cancel(jid):
    (CANCEL.get(jid) or abort(404)).set()
    return jsonify({"ok": True})


# ------------------------------------------------------------------ pages & errors

@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/app")
def app_info():
    """What is answering here; the packaged app (no terminal to stop it from) shows a Quit button."""
    return jsonify({"name": "llm-decoder", "packaged": bool(os.environ.get("LLMDECODER_APP"))})


@app.post("/api/quit")
def quit_app():
    if not os.environ.get("LLMDECODER_APP"):
        return err("Stop the server with Ctrl+C in its terminal")
    threading.Timer(0.3, os.kill, [os.getpid(), signal.SIGINT]).start()      # after this reply has gone out
    return jsonify({"ok": True})


LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _host_port(value):
    """(host name, port or None) of a Host header ("localhost:8765") or an Origin ("http://localhost:8765")."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(value if "://" in (value or "") else "//" + (value or ""))
        return (u.hostname or "").lower(), u.port
    except ValueError:
        return "", None


@app.before_request
def only_this_page():
    """The app has no login: it is meant for the person at this computer. A web page from somewhere else, open in the
    same browser, could otherwise send requests here (delete traces, change metadata, start jobs). Refuse requests
    that weren't made for this address (DNS rebinding) or that come from another site's page."""
    if not request.path.startswith("/api/"):
        return None
    host, port = _host_port(request.host)
    if host not in LOCAL_HOSTS:
        return err("This app only answers on 127.0.0.1 / localhost", 403)
    origin = request.headers.get("Origin")
    if origin is not None:
        o_host, o_port = _host_port(origin)
        if o_host not in LOCAL_HOSTS or (o_port or 80) != (port or 80):
            return err("Requests from other web sites are not accepted", 403)
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return err("Requests from other web sites are not accepted", 403)
    return None


@app.after_request
def no_stale_page(resp):
    """The page and its files are checked with the server on every load (cheap: unchanged files answer 304), so
    the browser never keeps running an old version of the app after an update."""
    if request.path == "/" or request.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.errorhandler(404)
def not_found(e):
    return err(getattr(e, "description", "Not found"), 404)


@app.errorhandler(Exception)
def crashed(e):
    if hasattr(e, "code") and hasattr(e, "description"):
        return err(e.description, e.code)
    return err(str(e) if isinstance(e, (ValueError, RuntimeError, FileNotFoundError)) else f"{type(e).__name__}: {e}", 400)


# ------------------------------------------------------------------ study: read a model file, no extraction

def study_dir(path):
    """Where generated code and its score are kept for one model file."""
    src = sc.resolve(path)
    key = hashlib.sha256(str(src).encode("utf-8")).hexdigest()[:12]
    return core.WORKSPACES.parent / "studies" / f"{core.workspace_name_for(src)}-{key}"


@app.get("/api/study/models")
def study_models():
    return jsonify(sc.local_models())


@app.post("/api/study/open")
def study_open():
    path = body().get("path")
    o = sc.overview(path)
    o["code"] = {**cg.supported(path), "pytorch": cg.pytorch_supported(path)}
    sdir = study_dir(path)
    saved = sdir / "score.json"
    if o["code"]["supported"] and saved.is_file():
        try:
            r = json.loads(saved.read_text(encoding="utf-8"))
            if r.get("benchmark") == cg.benchmark_stamp(path, cg.generate(path)):
                o["score"] = r
        except (OSError, ValueError):
            pass
    saved_pt = sdir / "score_pytorch.json"
    if o["code"]["pytorch"]["supported"] and saved_pt.is_file():
        try:
            rpt = json.loads(saved_pt.read_text(encoding="utf-8"))
            if rpt.get("benchmark") == cg.pytorch_benchmark_stamp(path, cg.generate_pytorch(path)):
                o["score_pytorch"] = rpt
        except (OSError, ValueError):
            pass
    return jsonify({"overview": o, "pipeline": sc.pipeline(path)})


@app.post("/api/study/tokenize")
def study_tokenize():
    b = body()
    return jsonify(sc.tokenize(b.get("path"), b.get("text", "")))


@app.post("/api/study/tensor")
def study_tensor():
    b = body()
    return jsonify(sc.peek(b.get("path"), b.get("name"), b.get("row") or 0,
                           column=b.get("column") or 0, indices=b.get("indices")))


@app.post("/api/study/ngram")
def study_ngram():
    b = body()
    return jsonify(sc.ngram(b.get("path"), b.get("text", "")))


@app.post("/api/study/film")
def study_film():
    b = body()
    ok = sc.engine_support(sc.open_model(b.get("path")))
    if not ok["supported"]:
        return err(ok["reason"])
    return job_response(start_job(sc.film_values, b.get("path"), b.get("text", ""), title="running the model for the film",
                                  stoppable=True))


@app.post("/api/study/film/input")
def study_film_input():
    b = body()
    return jsonify(sc.film_input(b.get("path"), b.get("text", "")))


@app.post("/api/study/path")
def study_path():
    b = body()
    path, text = b.get("path"), str(b.get("text") or "").strip()
    if not text or len(text) > 4000:
        return err("Enter a prompt between 1 and 4000 characters.")
    ok = sc.engine_support(sc.open_model(path))
    if not ok["supported"]:
        return err(ok["reason"])
    mode = b.get("mode", "chat")
    if mode not in ("chat", "completion"):
        return err("Choose Chat or Continue text.")
    steps = max(1, min(256, int(b.get("tokens", 64))))
    return job_response(start_job(sc.live_path, path, text, steps, mode=mode, stream=True,
                                  title="following the model's token path"))


@app.post("/api/study/path/probe")
def study_probe():
    b = body()
    return job_response(start_job(sc.live_probe, b.get("path"), str(b.get("probe") or ""),
                                  int(b.get("position", -1)), int(b.get("layer", -1)), int(b.get("visit", 1)),
                                  title="reading predictions from an intermediate layer"))


@app.post("/api/study/export-original")
def study_export_original():
    b = body()
    path = sc.resolve(b.get("path"))
    return job_response(start_job(sc.export_original, path, bool(b.get("projectors", True)),
                                  title="copying the original GGUF files"))


def write_code(path, mode="numpy"):
    if mode == "pytorch":
        code, fname = cg.generate_pytorch(path), "model_pytorch.py"
    elif mode == "native":
        code, fname = cg.generate_native(path), "model_llama_cpp.py"
    else:
        code, fname = cg.generate(path), "model.py"
    f = study_dir(path) / fname
    f.parent.mkdir(parents=True, exist_ok=True)
    write_study_file(f, code)
    return code, f


def write_study_file(path, contents):
    pending = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        pending.write_text(contents, encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


@app.post("/api/study/code")
def study_code():
    b = body()
    mode = b.get("mode") or "numpy"
    if mode not in ("pytorch", "numpy", "native"):
        return err("Unknown code mode; choose pytorch, numpy, or native.")
    code, f = write_code(b.get("path"), mode=mode)
    return jsonify({"code": code, "file": str(f), "lines": len(code.splitlines()), "mode": mode})


@app.post("/api/study/code/package")
def study_code_package():
    b = body()
    path = b.get("path")
    ok = cg.pytorch_supported(path)
    if not ok["supported"]:
        return err(ok["reason"])
    data = cg.generate_pytorch_zip(path)
    stem = Path(sc.open_model(path)["path"]).stem + "_pytorch"
    out = study_dir(path) / f"{stem}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return Response(
        data,
        mimetype="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{stem}.zip"'},
    )


def score_code(path, mode="numpy", log=print, cancel=None):
    tc.unload()
    code, f = write_code(path, mode=mode)
    if mode == "pytorch":
        r = cg.score_pytorch(path, code, log=log, cancel=cancel)
        score_file = f.parent / "score_pytorch.json"
    else:
        r = cg.score(path, code, log=log, cancel=cancel)
        score_file = f.parent / "score.json"
    r.update(path=sc.open_model(path)["path"], scored_at=time.strftime("%Y-%m-%d %H:%M"))
    write_study_file(score_file, json.dumps(r, allow_nan=False))
    return r


@app.post("/api/study/code/score")
def study_code_score():
    b = body()
    path = b.get("path")
    mode = b.get("mode") or "numpy"
    if mode not in ("pytorch", "numpy"):
        return err("Choose pytorch or numpy mode to score.")
    ok = cg.pytorch_supported(path) if mode == "pytorch" else cg.supported(path)
    if not ok["supported"]:
        return err(ok["reason"])
    label = "native PyTorch" if mode == "pytorch" else "NumPy"
    return job_response(start_job(score_code, path, mode, title=f"scoring the generated {label} code",
                                  stoppable=True))


# ------------------------------------------------------------------ model loading

@app.post("/api/browse")
def browse():
    """Native file picker (the app only runs on this computer): the desktop's own chooser on Linux, else Tk."""
    zenity = shutil.which("zenity") if sys.platform.startswith("linux") else None
    if zenity:
        r = subprocess.run([zenity, "--file-selection", "--title=Choose a GGUF model",
                            "--file-filter=GGUF models | *.gguf", "--file-filter=All files | *"],
                           capture_output=True, text=True)
        return jsonify({"path": r.stdout.strip() if r.returncode == 0 else ""})
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(parent=root, title="Choose a GGUF model",
                                      filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")])
    root.destroy()
    return jsonify({"path": str(Path(path)) if path else ""})


@app.post("/api/extract")
def extract():
    b = body()
    path = (b.get("path") or "").strip().strip('"')
    if not path:
        return err("Enter the path of a .gguf file")
    p = Path(path).expanduser()
    if not p.is_file():
        return err(f"File not found: {p}")
    if p.suffix.lower() != ".gguf":
        return err("That file isn't a .gguf model")
    try:
        rows, cols = int(b.get("rows", 256)), int(b.get("cols", 256))
    except (TypeError, ValueError):
        return err("Rows and columns must be whole numbers")
    if not (1 <= rows <= 100_000 and 1 <= cols <= 100_000):
        return err("Rows and columns must be between 1 and 100000")
    name = core.workspace_name_for(p)
    if (core.WORKSPACES / name).exists() and not b.get("overwrite"):
        return err(f"A workspace for '{name}' already exists.", 409, exists=True, name=name)
    return job_response(start_job(core.extract_workspace, str(p), rows, cols, overwrite=bool(b.get("overwrite"))))


@app.get("/api/workspaces")
def workspaces():
    return jsonify(core.list_workspaces())


@app.get("/api/ws/<ws>")
def workspace(ws):
    d = ws_dir(ws)
    info = core.load_info(d)
    meta_ok, meta = True, {}
    try:
        meta = core.load_user_metadata(d)
    except ValueError as e:
        meta_ok = str(e)
    arch = meta.get("general.architecture") or info.get("architecture") or ""
    pick = lambda k: meta.get(f"{arch}.{k}")
    man = core.load_manifest(d)
    return jsonify({
        "name": ws, "source": info, "metadata_ok": meta_ok, "path": str(d), "source_missing": core.source_missing(d),
        "n_parameters": sum(e["n_elements"] for e in man), "n_tensors": len(man),
        "highlights": {
            "Layers": pick("block_count"), "Context length": pick("context_length"),
            "Embedding size": pick("embedding_length"), "FFN size": pick("feed_forward_length"),
            "Attention heads": pick("attention.head_count"), "KV heads": pick("attention.head_count_kv"),
            "Vocabulary": len(meta["tokenizer.ggml.tokens"]) if isinstance(meta.get("tokenizer.ggml.tokens"), list) else None,
            "Tokenizer": meta.get("tokenizer.ggml.model"),
        },
        "tensors": [{k: e.get(k) for k in ("name", "type", "numpy_shape", "window", "complete", "layout",
                                           "n_elements", "source", "added")} for e in man],
        "exports": [{"name": f.name, "size": f.stat().st_size} for f in sorted((d / "exports").glob("*.gguf"))],
        "history": core.list_history(ws),
        "companions": [{"path": p, "name": Path(p).name, "size": Path(p).stat().st_size if Path(p).is_file() else 0,
                        "workspace": core.safe_name(Path(p).stem) if (core.WORKSPACES / core.safe_name(Path(p).stem)).is_dir() else None}
                       for p in (info.get("companions") or core.find_companions(info["gguf_path"]))],
    })


@app.delete("/api/ws/<ws>")
@when_idle
def delete_workspace(ws):
    d = ws_dir(ws)
    tc.unload()
    core.release_sources()
    shutil.rmtree(d)
    return jsonify({"ok": True})


@app.post("/api/ws/<ws>/source")
@when_idle
def relink(ws):
    """The model file was moved or downloaded again somewhere else: use it from its new place (same model only)."""
    ws_dir(ws)
    path = (body().get("path") or "").strip().strip('"')
    if not path:
        return err("Choose the model's .gguf file")
    return jsonify(core.relink_source(ws, path, log=lambda m: None))


# ------------------------------------------------------------------ metadata

LARGE_ITEMS, LARGE_CHARS = 64, 400


def _value_summary(v):
    if isinstance(v, list):
        s = json.dumps(v[:20], ensure_ascii=False)
        return {"preview": (s[:-1] + ", …]") if len(v) > 20 else s, "large": len(v) > LARGE_ITEMS, "count": len(v)}
    s = json.dumps(v, ensure_ascii=False)
    return {"preview": s if len(s) <= LARGE_CHARS else s[:LARGE_CHARS] + "…", "large": len(s) > LARGE_CHARS, "count": None}


@app.get("/api/ws/<ws>/metadata")
def metadata(ws):
    d = ws_dir(ws)
    try:
        meta = core.load_user_metadata(d)
    except ValueError as e:
        return err(f"{e}. Fix it in the Code view (or re-extract).")
    try:
        fields = core.open_source(d, check=False)[1].fields
    except Exception:
        fields = {}
    rows = [{"key": k, "type": core.type_label(fields[k]) if k in fields else "new", **_value_summary(v)}
            for k, v in meta.items()]
    return jsonify(rows)


@app.get("/api/ws/<ws>/metadata/value")
def metadata_value(ws):
    meta = core.load_user_metadata(ws_dir(ws))
    key = request.args.get("key", "")
    if key not in meta:
        abort(404, f"No key {key!r}")
    return jsonify({"key": key, "value": meta[key]})


@app.get("/api/ws/<ws>/metadata/raw")
def metadata_raw(ws):
    return jsonify({"text": (ws_dir(ws) / "metadata.json").read_text(encoding="utf-8-sig")})


@app.put("/api/ws/<ws>/metadata/raw")
@when_idle
def metadata_raw_save(ws):
    """Save metadata.json from the code editor, after checking it is valid and exportable."""
    d = ws_dir(ws)
    text = body().get("text", "")
    try:
        meta = json.loads(text)
    except json.JSONDecodeError as e:
        return err(f"Not valid JSON: line {e.lineno}, column {e.colno}: {e.msg}", line=e.lineno, col=e.colno)
    if not isinstance(meta, dict):
        return err("metadata.json must be one JSON object { ... }")
    core.validate_metadata(meta, core.open_source(d, check=False)[1].fields)
    (d / "metadata.json").write_text(text, encoding="utf-8")
    return jsonify({"ok": True})


@app.put("/api/ws/<ws>/metadata")
@when_idle
def metadata_set(ws):
    d = ws_dir(ws)
    b = body()
    key = (b.get("key") or "").strip()
    if not key:
        return err("Key can't be empty")
    meta = core.load_user_metadata(d)
    if b.get("new") and key in meta:
        return err(f"'{key}' already exists; edit it instead")
    meta[key] = b.get("value")
    core.validate_metadata(meta, core.open_source(d, check=False)[1].fields)
    core.write_metadata(d, meta)
    return jsonify({"ok": True})


@app.delete("/api/ws/<ws>/metadata")
@when_idle
def metadata_delete(ws):
    d = ws_dir(ws)
    key = request.args.get("key", "")
    if key == "general.architecture":
        return err("general.architecture is required")
    meta = core.load_user_metadata(d)
    meta.pop(key, None)
    core.write_metadata(d, meta)
    return jsonify({"ok": True})


@app.post("/api/ws/<ws>/metadata/reset")
@when_idle
def metadata_reset(ws):
    d = ws_dir(ws)
    key = body().get("key")
    meta = core.load_user_metadata(d)
    orig = core.read_metadata(core.open_source(d, check=False)[1])
    if key:
        if key in orig:
            meta[key] = core.json_safe(orig[key])
        else:
            meta.pop(key, None)
    else:
        meta = {k: core.json_safe(v) for k, v in orig.items() if k not in core.PSEUDO_KEYS}
    core.write_metadata(d, meta)
    return jsonify({"ok": True})


# ------------------------------------------------------------------ weights grid

def _n_edits(d, ot, e):
    """Cells of this tensor that differ from its base (CSV block + edits outside it)."""
    n = 0
    try:
        cur = core.read_csv(d / e["csv"])
        base = core.entry_window(d, ot, e)
        if cur.shape == base.shape:
            n = int(core.changed_mask(cur, base, e["type"]).sum())
    except Exception:
        pass
    return n + len(core.load_sparse(d, e))


@app.get("/api/ws/<ws>/tensor")
def tensor(ws):
    """Tensor info for the grid (values come in tiles)."""
    d = ws_dir(ws)
    e = entry(d, request.args.get("name", ""))
    _, _, ot = core.open_source(d, check=False)
    R, C = core.ui_dims(e)
    return jsonify({**e, "rows": R, "cols": C, "n_changed": _n_edits(d, ot, e), "role": ic.describe_tensor(e["name"])})


@app.get("/api/ws/<ws>/tile")
def tile(ws):
    """Values of grid rows [r0, r0+nr) x cols [c0, c0+nc), with edits, plus which cells are edited."""
    d = ws_dir(ws)
    e = entry(d, request.args.get("name", ""))
    try:
        r0, nr = int(request.args.get("r0", 0)), int(request.args.get("nr", 64))
        c0, nc = int(request.args.get("c0", 0)), int(request.args.get("nc", 64))
    except ValueError:
        return err("Rows and columns must be whole numbers")
    if min(r0, c0) < 0 or min(nr, nc) < 1:
        return err("Rows and columns can't be negative")
    if nr * nc > 400_000:
        return err("Tile too large")
    _, _, ot = core.open_source(d, check=False)
    cur, base = core.tile(d, ot, e, r0, nr, c0, nc)
    mask = ~((cur == base) | (np.isnan(cur) & np.isnan(base)))
    vals = np.where(np.isfinite(cur), cur, np.nan)
    return jsonify({"r0": r0, "c0": c0, "values": [[None if x != x else float(x) for x in row] for row in vals],
                    "changed": np.argwhere(mask).tolist()})


_STATS = {}


@app.get("/api/ws/<ws>/tensor/stats")
def tensor_stats(ws):
    d = ws_dir(ws)
    e = entry(d, request.args.get("name", ""))
    info = core.load_info(d)
    key = (ws, e["name"], e["source"], e.get("npy"), info["file_mtime_ns"])
    if key not in _STATS:
        _, _, ot = core.open_source(d, check=False)
        _STATS[key] = core.tensor_stats(d, ot, e)
    return jsonify(_STATS[key])


@app.post("/api/ws/<ws>/tensor")
@when_idle
def tensor_save(ws):
    ws_dir(ws)
    b = body()
    cells = b.get("cells", [])
    for cell in cells:
        if not isinstance(cell, (list, tuple)) or len(cell) != 3:
            return err("Each cell must be [row, column, value]")
        r, c, v = cell
        if v is not None and not (isinstance(v, str) and v.lower() == "nan"):
            try:
                x = float(v)
            except (TypeError, ValueError):
                return err(f"Cell [{r}, {c}]: {v!r} is not a number")
            if not math.isfinite(x) or abs(x) > 3.4028234663852886e38:
                return err(f"Cell [{r}, {c}]: {v} is too large for a weight (float32 holds up to ±3.4e38); "
                           "an infinite weight makes the model's output meaningless")
    return jsonify(core.save_cells(ws, b.get("name", ""), cells))


@app.get("/api/ws/<ws>/raw")
def raw(ws):
    """How grid cell [r, c] is really stored in the model file (quantized integers, scales, bytes)."""
    d = ws_dir(ws)
    e = entry(d, request.args.get("name", ""))
    r, c = int(request.args.get("r", 0)), int(request.args.get("c", 0))
    row, col = (0, r) if e["layout"] == "column" else (r, c)
    if e["source"] != "original":
        what = "a new tensor (all zeros until you edit it)" if e["source"] == "zeros" else "a resized tensor"
        return jsonify({"kind": "workspace", "type": e["type"],
                        "explain": f"This is {what}. It isn't in the original file yet; on export it is "
                                   f"encoded as {e['type']}."})
    _, _, ot = core.open_source(d, check=False)
    res = core.raw_storage(ot[e["orig"]], row, col)
    res["matrix_index"] = [row, col]
    return jsonify(res)


@app.post("/api/ws/<ws>/tensor/revert")
@when_idle
def tensor_revert(ws):
    ws_dir(ws)
    core.revert_tensor(ws, body().get("name", ""))
    return jsonify({"ok": True})


@app.post("/api/ws/<ws>/install")
def install(ws):
    ws_dir(ws)
    return job_response(start_job(core.install_to_lmstudio, ws))


# ------------------------------------------------------------------ grow model (structure edits)

@app.post("/api/ws/<ws>/grow/layers")
def grow_layers(ws):
    ws_dir(ws)
    b = body()
    return job_response(start_job(core.add_layers, ws, b.get("count", 1), b.get("mode", "identity"),
                                  b.get("copy_from")))


@app.post("/api/ws/<ws>/grow/tokens")
def grow_tokens(ws):
    ws_dir(ws)
    b = body()
    toks = b.get("tokens") or []
    if isinstance(toks, str):
        toks = [t for t in toks.splitlines() if t.strip()]
    return job_response(start_job(core.add_tokens, ws, toks, b.get("token_type", "user_defined"),
                                  b.get("init", "mean"), b.get("copy_from")))


@app.post("/api/ws/<ws>/grow/insert")
def grow_insert(ws):
    ws_dir(ws)
    b = body()
    return job_response(start_job(core.insert_slices, ws, b.get("name"), b.get("axis", "rows"), b.get("at"),
                                  b.get("count", 1), b.get("init", "zeros"), b.get("copy_from")))


@app.post("/api/ws/<ws>/undo")
def undo(ws):
    ws_dir(ws)
    return job_response(start_job(core.undo_last, ws))


# ------------------------------------------------------------------ changes, export, files

@app.get("/api/ws/<ws>/changes")
def changes(ws):
    ws_dir(ws)
    return jsonify(core.pending_changes(ws))


@app.post("/api/ws/<ws>/measure")
def measure(ws):
    ws_dir(ws)
    return job_response(start_job(core.measure_changes, ws))


@app.post("/api/ws/<ws>/export")
def export(ws):
    ws_dir(ws)
    b = body()
    mode = str(b.get("mode") or "")
    smart_q = (mode == "smart") or bool(b.get("smart_quant"))
    exact_q = (mode == "exact") or bool(b.get("exact"))
    return job_response(start_job(core.export_gguf, ws, exact=exact_q, smart_quant=smart_q))


@app.post("/api/ws/<ws>/excel/export")
def excel_export(ws):
    ws_dir(ws)
    return job_response(start_job(core.export_xlsx, ws))


@app.post("/api/ws/<ws>/excel/import")
def excel_import(ws):
    ws_dir(ws)
    return job_response(start_job(core.import_xlsx, ws))


def _open(path):
    """Open a file or folder with the system's default program."""
    if hasattr(os, "startfile"):
        os.startfile(path)                                   # Windows
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


def _vscode(*args):
    code = shutil.which("code")
    if not code:
        return False
    subprocess.Popen([code, *map(str, args)])
    return True


@app.post("/api/ws/<ws>/open")
def open_target(ws):
    d = ws_dir(ws)
    b = body()
    what = b.get("what")
    files = {"metadata": d / "metadata.json", "script": d / "edit_weights.py", "readme": d / "README_FOR_AI.md"}
    if what in ("folder", "exports", "excel"):
        target = d if what == "folder" else d / what
        target.mkdir(exist_ok=True)
        _open(target)
    elif what == "excelfile":
        f = d / "excel" / f"{ws}_weights.xlsx"
        if not f.is_file():
            return err("Export to Excel first")
        _open(f)
    elif what == "vscode":
        _vscode(d) or _open(d)
    elif what in files:
        _vscode(d, "-g", files[what]) or _open(files[what])
    elif what == "csv":
        f = d / entry(d, b.get("name", ""))["csv"]
        _vscode(d, "-g", f) or _open(f)
    else:
        return err("Unknown target")
    return jsonify({"ok": True})


# ------------------------------------------------------------------ inspect (layer tools)

@app.get("/api/ws/<ws>/inspect/anatomy")
def inspect_anatomy(ws):
    ws_dir(ws)
    return jsonify(ic.anatomy(ws))


@app.get("/api/ws/<ws>/inspect/tokens")
def inspect_tokens(ws):
    ws_dir(ws)
    q = request.args.get("q", "")
    if request.args.get("id") not in (None, ""):
        v = ic.vocab(ws)
        i = int(request.args["id"])
        return jsonify([ic._tok(v, i)] if 0 <= i < len(v["tokens"]) else [])
    return jsonify(ic.search_tokens(ws, q) if q else [])


@app.post("/api/ws/<ws>/inspect/nearest")
def inspect_nearest(ws):
    ws_dir(ws)
    tid = int(body().get("id", 0))          # read the request now, not inside the background thread
    return job_response(start_job(lambda log: ic.nearest_tokens(ws, tid, log=log), title="finding the nearest tokens"))


@app.post("/api/ws/<ws>/inspect/neuron")
def inspect_neuron(ws):
    ws_dir(ws)
    b = body()
    name, index, axis = b.get("name"), int(b.get("index", 0)), b.get("axis") or None
    return job_response(start_job(lambda log: ic.neuron(ws, name, index, axis, log=log), title="analysing a neuron"))


@app.get("/api/ws/<ws>/inspect/lens")
def inspect_lens_info(ws):
    ws_dir(ws)
    layers = [int(x) for x in request.args.get("layers", "").split(",") if x.strip().isdigit()]
    return jsonify({"n_layers": ic.lens_layers(ws), **ic.lens_disk(ws, layers)})


@app.post("/api/ws/<ws>/inspect/lens")
def inspect_lens(ws):
    ws_dir(ws)
    b = body()
    return job_response(start_job(ic.logit_lens, ws, b.get("prompt", ""), b.get("layers", []), int(b.get("k", 8))))


@app.post("/api/ws/<ws>/inspect/lens/clear")
@when_idle
def inspect_lens_clear(ws):
    ws_dir(ws)
    return jsonify(ic.clear_lens(ws))


# ------------------------------------------------------------------ chat + trace (the model run in numpy)

@app.get("/api/ws/<ws>/chat/status")
def chat_status(ws):
    ws_dir(ws)
    return jsonify({**tc.status(ws), "llama": nc.status()})


@app.post("/api/ws/<ws>/chat/load")
def chat_load(ws):
    ws_dir(ws)
    which = body().get("weights", "edited")
    return job_response(start_job(lambda log: (tc.get_model(ws, which, log), tc.status(ws))[1], title="loading the model"))


@app.post("/api/ws/<ws>/chat/unload")
@when_idle
def chat_unload(ws):
    ws_dir(ws)
    tc.unload()
    return jsonify(tc.status(ws))


@app.post("/api/ws/<ws>/chat")
def chat(ws):
    ws_dir(ws)
    b = body()
    try:
        opts = dict(max_new=max(1, min(2048, int(b.get("max_tokens", 256)))), temperature=float(b.get("temperature", 0)),
                    top_p=float(b.get("top_p", 0.8)), top_k=int(b.get("top_k", 20)), seed=int(b.get("seed", 0)),
                    thinking=bool(b.get("thinking")), which="original" if b.get("weights") == "original" else "edited")
    except (TypeError, ValueError):
        return err("Settings must be numbers")
    msgs = []
    for m in b.get("messages", []):
        if m.get("role") not in ("system", "user", "assistant", "tool"):
            continue
        cnt = m.get("content", "")
        if isinstance(cnt, list):
            msgs.append({"role": m.get("role"), "content": cnt})
        else:
            msgs.append({"role": m.get("role"), "content": str(cnt)})
    if b.get("engine") == "llama":                     # llama.cpp runs the file itself: any model it knows, no trace
        llama_extra = {}
        if b.get("grammar"):
            llama_extra["grammar"] = str(b["grammar"])
        if isinstance(b.get("json_schema"), dict):
            llama_extra["json_schema"] = b["json_schema"]
        if b.get("mirostat") in (1, 2, "1", "2"):
            llama_extra["mirostat"] = int(b["mirostat"])
        if b.get("mmproj"):
            llama_extra["mmproj"] = str(b["mmproj"])
        def chat(log, emit, cancel):
            tc.unload()                                # don't hold a second copy of the model in memory
            return nc.chat(ws, msgs, emit=emit, cancel=cancel, log=log, **opts, **llama_extra)
        return job_response(start_job(chat, stream=True, title="writing a chat reply"))
    return job_response(start_job(tc.chat, ws, msgs, stream=True, **opts))


@app.get("/api/ws/<ws>/traces")
def traces(ws):
    ws_dir(ws)
    return jsonify(tc.list_traces(ws))


@app.get("/api/ws/<ws>/trace/<tid>")
def trace(ws, tid):
    ws_dir(ws)
    return jsonify(tc.summary(ws, tid))


@app.post("/api/ws/<ws>/traces/delete")
@when_idle
def traces_delete(ws):
    ws_dir(ws)
    ids = [str(i) for i in body().get("ids", [])][:5000]
    n = 0
    for tid in ids:
        try:
            tc.delete_trace(ws, tid)
            n += 1
        except (FileNotFoundError, ValueError):
            pass
    tst.forget_traces(ws, ids)
    return jsonify({"deleted": n, "traces": tc.list_traces(ws)})


@app.delete("/api/ws/<ws>/trace/<tid>")
@when_idle
def trace_delete(ws, tid):
    ws_dir(ws)
    return jsonify(tc.delete_trace(ws, tid))


@app.get("/api/ws/<ws>/trace/<tid>/neuron")
def trace_neuron(ws, tid):
    ws_dir(ws)
    ex = request.args.get("expert")
    return jsonify(tc.neuron_over_trace(ws, tid, int(request.args.get("layer", 0)), int(request.args.get("neuron", 0)),
                                        int(ex) if ex not in (None, "", "null") else None))


@app.get("/api/ws/<ws>/trace/<tid>/pos/<int:pos>")
def trace_pos(ws, tid, pos):
    ws_dir(ws)
    t = request.args.get("target")
    if not tc.ready_for(ws, tid):
        return err("The model isn't loaded for this trace yet", 409, need_load=tc.trace_weights(ws, tid))
    return jsonify(tc.position_detail(ws, tid, pos, int(t) if t not in (None, "") else None))


# ------------------------------------------------------------------ Fix answers (computed edits) and Test

def _num_arg(b, k, dflt, kind=float):
    v = b.get(k, dflt)
    return dflt if v in (None, "") else kind(v)


@app.post("/api/ws/<ws>/fix/solve")
def fix_solve(ws):
    ws_dir(ws)
    b = body()
    try:
        opts = dict(layer=_num_arg(b, "layer", None, int), neurons=_num_arg(b, "neurons", 64, int),
                    margin=_num_arg(b, "margin", 1.0), which="original" if b.get("weights") == "original" else "edited",
                    part="attn" if b.get("part") == "attn" else "mlp")
        fixes = [{"trace": str(f["trace"]), "pos": int(f["pos"]), "target": int(f["target"])} for f in b.get("fixes", [])]
    except (TypeError, ValueError, KeyError):
        return err("Settings must be numbers")
    return job_response(start_job(fc.solve, ws, fixes, **opts))


@app.post("/api/ws/<ws>/fix/save")
@when_idle
def fix_save(ws):
    ws_dir(ws)
    b = body()
    return jsonify(fc.save(ws, str(b.get("sid", "")), str(b.get("name", "")).strip(), force=bool(b.get("force"))))


@app.get("/api/ws/<ws>/fix")
def fix_list(ws):
    ws_dir(ws)
    return jsonify(fc.list_saved(ws))


@app.delete("/api/ws/<ws>/fix/<name>")
@when_idle
def fix_delete(ws, name):
    ws_dir(ws)
    return jsonify(fc.delete(ws, name))


@app.post("/api/ws/<ws>/test/parse")
def test_parse(ws):
    ws_dir(ws)
    items = tst.parse_questions(body().get("text", ""))
    return jsonify({"n": len(items), "items": items[:5]})


@app.post("/api/ws/<ws>/test/run")
def test_run(ws):
    ws_dir(ws)
    b = body()
    try:
        opts = dict(instruction=str(b.get("instruction", "")), max_tokens=max(1, min(2048, _num_arg(b, "max_tokens", 160, int))),
                    which="original" if b.get("weights") == "original" else "edited", name=str(b.get("name", ""))[:80],
                    engine="llama" if b.get("engine") == "llama" else "tracer",
                    parallel=max(1, min(8, _num_arg(b, "parallel", 3, int))))
    except (TypeError, ValueError):
        return err("Max tokens must be a number")
    tst.parse_questions(b.get("text", ""))                       # bad input fails now, not inside the job
    return job_response(start_job(tst.run, ws, b.get("text", ""), stream=True, **opts))


@app.get("/api/ws/<ws>/test/cache")
def test_cache(ws):
    ws_dir(ws)
    return jsonify(tst.cache_info(ws))


@app.delete("/api/ws/<ws>/test/cache")
@when_idle
def test_cache_clear(ws):
    ws_dir(ws)
    return jsonify(tst.clear_cache(ws))


@app.get("/api/ws/<ws>/tests")
def tests_list(ws):
    ws_dir(ws)
    return jsonify(tst.list_tests(ws))


@app.get("/api/ws/<ws>/test/<tid>")
def test_get(ws, tid):
    ws_dir(ws)
    return jsonify(tst.get_test(ws, tid))


@app.delete("/api/ws/<ws>/test/<tid>")
@when_idle
def test_delete(ws, tid):
    ws_dir(ws)
    return jsonify(tst.delete_test(ws, tid))


@app.post("/api/ws/<ws>/test/<tid>/analyze")
def test_analyze(ws, tid):
    ws_dir(ws)
    try:
        split = _num_arg(body(), "split", None)
        measure = max(0, min(200, _num_arg(body(), "measure", 8, int)))
    except (TypeError, ValueError):
        return err("Split must be a number")
    return job_response(start_job(tst.analyze, ws, tid, split=split, measure=measure, shuffle=bool(body().get("shuffle"))))


@app.post("/api/ws/<ws>/test/<tid>/trace/<int:i>")
def test_trace(ws, tid, i):
    ws_dir(ws)
    return job_response(start_job(lambda log: next(x["trace"] for x in tst.ensure_traces(ws, tid, [i], log)["items"] if x["i"] == i),
                                  title="tracing a reply", stoppable=True))


@app.post("/api/ws/<ws>/test/<tid>/recommend")
def test_recommend(ws, tid):
    ws_dir(ws)
    b = body()
    try:
        opts = dict(layer=_num_arg(b, "layer", None, int), neurons=_num_arg(b, "neurons", 0, int),
                    margin=_num_arg(b, "margin", 1.0), use=[int(i) for i in b["use"]] if b.get("use") is not None else None,
                    split=_num_arg(b, "split", None), mode="general" if b.get("mode") == "general" else "exact",
                    rank=max(1, min(64, _num_arg(b, "rank", 4, int))), strength=max(0.0, _num_arg(b, "strength", 0.5)),
                    measure=max(0, min(200, _num_arg(b, "measure", 8, int))),
                    choose="cheapest" if b.get("choose") == "cheapest" else "responsible",
                    part="attn" if b.get("part") == "attn" else "mlp",
                    per_answer=_num_arg(b, "per_answer", None, int) or None,
                    spread=str(b["spread"]).strip() if b.get("spread") else None, shuffle=bool(b.get("shuffle")))
    except (TypeError, ValueError):
        return err("Settings must be numbers")
    return job_response(start_job(tst.recommend, ws, tid, **opts))


def _train_arg(b):
    return b.get("train") if b.get("train") in ("wrong", "all", "none") else "wrong"


@app.post("/api/ws/<ws>/test/<tid>/check")
def test_check(ws, tid):
    """Ask the held-out questions without and with the computed edit(s) and compare (validate_core.check)."""
    ws_dir(ws)
    b = body()
    sids = [str(x) for x in (b.get("sids") or ([b["sid"]] if b.get("sid") else []))]
    try:
        par = max(1, min(8, _num_arg(b, "parallel", 3, int)))
    except (TypeError, ValueError):
        return err("Settings must be numbers")
    return job_response(start_job(vc.check, ws, tid, sids, parallel=par, train=_train_arg(b)))


@app.post("/api/ws/<ws>/test/<tid>/search")
def test_search(ws, tid):
    """Compute edits with several settings and keep the one that really helps held-out questions (validate_core.search)."""
    ws_dir(ws)
    b = body()
    try:
        opts = dict(split=_num_arg(b, "split", 0.5), measure=max(0, min(200, _num_arg(b, "measure", 8, int))),
                    parallel=max(1, min(8, _num_arg(b, "parallel", 3, int))), train=_train_arg(b), shuffle=bool(b.get("shuffle")))
    except (TypeError, ValueError):
        return err("Settings must be numbers")
    return job_response(start_job(vc.search, ws, tid, **opts))


@app.get("/api/ws/<ws>/test/<tid>/checks")
def test_checks(ws, tid):
    ws_dir(ws)
    tst.get_test(ws, tid)
    return jsonify(vc.list_checks(ws, tid))


@app.post("/api/ws/<ws>/trace/<tid>/effects")
def trace_reply_effects(ws, tid):
    ws_dir(ws)
    return job_response(start_job(ec.trace_reply_effects, ws, tid))


@app.post("/api/ws/<ws>/trace/<tid>/pos/<int:pos>/effects")
def trace_effects(ws, tid, pos):
    ws_dir(ws)
    b = body()
    try:
        t = _num_arg(b, "target", None, int)
        c = _num_arg(b, "contrast", None, int)
    except (TypeError, ValueError):
        return err("Token ids must be numbers")
    return job_response(start_job(ec.trace_effects, ws, tid, pos, t, c))


@app.get("/api/ws/<ws>/readme")
def readme(ws):
    d = ws_dir(ws)
    return jsonify({"text": (d / "README_FOR_AI.md").read_text(encoding="utf-8"), "path": str(d)})


# ------------------------------------------------------------------ Universal Datasets, Recommender, LoRA & Multi-Dataset Surgery

@app.post("/api/datasets/hf/search")
def datasets_hf_search():
    b = body()
    q = str(b.get("query", "")).strip()
    if not q:
        return jsonify({"results": []})
    try:
        res = dsc.hf_search(q, limit=_num_arg(b, "limit", 12, int), hf_token=b.get("hf_token") or None)
        return jsonify({"results": res})
    except ValueError as e:
        return err(str(e), 400)


@app.post("/api/datasets/hf/inspect")
def datasets_hf_inspect():
    b = body()
    try:
        info = dsc.hf_inspect(
            str(b.get("repo", "")),
            config=b.get("config") or None,
            split=b.get("split") or None,
            hf_token=b.get("hf_token") or None,
        )
        return jsonify(info)
    except ValueError as e:
        return err(str(e), 400)


@app.post("/api/datasets/local/upload")
def datasets_local_upload():
    try:
        if request.files and "file" in request.files:
            f = request.files["file"]
            raw = f.read()
            if len(raw) > 200 * 1024 * 1024:
                return err("File too large (max 200 MB).", 400)
            return jsonify(dsc.save_uploaded_dataset(f.filename or "dataset.jsonl", raw))
        b = body()
        filename = str(b.get("filename") or "dataset.jsonl")
        text = str(b.get("text") or "")
        if not text.strip():
            return err("Dataset content is empty.", 400)
        return jsonify(dsc.save_uploaded_dataset(filename, text.encode("utf-8")))
    except (ValueError, json.JSONDecodeError) as e:
        return err(str(e), 400)


@app.post("/api/datasets/preview-mix")
def datasets_preview_mix():
    try:
        spec = dsc.DatasetMixtureSpec.from_dict(body())
        return jsonify(dsc.preview_mixture(spec))
    except (ValueError, TypeError) as e:
        return err(str(e), 400)


@app.post("/api/ws/<ws>/surgery/recommend")
def surgery_recommend(ws):
    ws_dir(ws)
    b = body()
    sources = b.get("sources") or []
    if not isinstance(sources, list) or not sources:
        return err("Add at least one dataset before requesting a recommendation.", 400)
    preset = str(b.get("preset") or "balanced")
    which = "original" if b.get("which") == "original" else "edited"
    probe_n = max(4, min(32, _num_arg(b, "probe_n", 16, int)))
    hf_token = b.get("hf_token") or None

    def recommend_mix(log, emit, cancel):
        return rcc.recommend_mix_and_plan(
            ws, sources, preset=preset, which=which, probe_n=probe_n,
            hf_token=hf_token, log=log, emit=emit, cancel=cancel,
        )

    return job_response(start_job(recommend_mix, stream=True, title="analysing weights & probing datasets", stoppable=True))


@app.post("/api/ws/<ws>/surgery/lora/train")
def surgery_lora_train(ws):
    ws_dir(ws)
    b = body()
    try:
        mix_spec = dsc.DatasetMixtureSpec.from_dict(b.get("mixture") or {})
        raw_cfg = dict(b.get("config") or {})
        # Validate base LoraTrainConfig fields up front while keeping dispatch keys (engine, zo_steps, etc.)
        _ = lrc.LoraTrainConfig.from_dict(raw_cfg)
        _ = tdp.resolve_training_engine(ws, raw_cfg)
    except (ValueError, TypeError) as e:
        return err(str(e), 400)
    hf_token = b.get("hf_token") or None

    def train_lora(log, emit, cancel):
        mix = dsc.build_mixture(mix_spec, hf_token=hf_token, log=log, cancel=cancel)
        return tdp.run_universal_training(ws, mix, raw_cfg, log=log, emit=emit, cancel=cancel)

    t_name = str(raw_cfg.get("name") or "my_adapter")
    return job_response(start_job(train_lora, stream=True, title=f"training adapter '{t_name}'", stoppable=True))


@app.get("/api/ws/<ws>/surgery/engine-plan")
def surgery_engine_plan(ws):
    ws_dir(ws)
    eng = str(request.args.get("engine") or "auto")
    try:
        return jsonify(tdp.resolve_training_engine(ws, {"engine": eng}))
    except (ValueError, TypeError) as e:
        return err(str(e), 400)


@app.post("/api/ws/<ws>/surgery/esft/profile")
def surgery_esft_profile(ws):
    ws_dir(ws)
    b = body()
    try:
        mix_spec = dsc.DatasetMixtureSpec.from_dict(b.get("mixture") or {})
    except (ValueError, TypeError) as e:
        return err(str(e), 400)
    top_k = max(1, min(32, _num_arg(b, "top_k", 4, int)))
    p_thresh = max(0.05, min(1.0, _num_arg(b, "p_thresh", 0.25, float)))
    max_probe = max(1, min(32, _num_arg(b, "max_probe", 8, int)))
    hf_token = b.get("hf_token") or None

    def _run_esft(log, emit, cancel):
        mix = dsc.build_mixture(mix_spec, hf_token=hf_token, log=log, cancel=cancel)
        prompts_ids, _ = tdp._encode_prompts_for_zo(ws, mix, max_seq_len=128)
        if not prompts_ids:
            raise ValueError("No valid tokenized prompts available for ESFT profiling.")
        return zoc.profile_esft_experts(
            ws, prompts_ids, top_k=top_k, p_thresh=p_thresh, max_probe=max_probe, log=log,
        )

    return job_response(start_job(_run_esft, stream=True, title="profiling ESFT MoE experts", stoppable=True))


@app.get("/api/ws/<ws>/surgery/lora")
def surgery_lora_list(ws):
    ws_dir(ws)
    return jsonify(lrc.list_adapters(ws))


@app.delete("/api/ws/<ws>/surgery/lora/<name>")
@when_idle
def surgery_lora_delete(ws, name):
    ws_dir(ws)
    try:
        return jsonify(lrc.delete_adapter(ws, name))
    except ValueError as e:
        return err(str(e), 400)


@app.post("/api/ws/<ws>/surgery/free-memory")
@when_idle
def surgery_free_memory(ws):
    ws_dir(ws)
    tc.unload()
    return jsonify(lrc.release_base_model())


@app.post("/api/ws/<ws>/surgery/lora/<name>/export-merged")
def surgery_lora_export_merged(ws, name):
    """Apply saved adapter as factored patch and export standalone merged .gguf (smart balanced default!)."""
    ws_dir(ws)
    b = body()
    precision = str(b.get("precision") or "smart").lower()
    if precision not in ("smart", "smart_high", "same", "exact"):
        return err("precision must be 'smart', 'smart_high', 'same', or 'exact'.", 400)

    def _merge_and_export(log):
        d = ws_dir(ws)
        res = lrc.apply_lora_to_workspace(ws, name, computed_name=f"lora_{name}")
        out_path = d / "exports" / f"{ws}_{name}_{precision}.gguf"
        sq = "balanced" if precision == "smart" else ("high" if precision == "smart_high" else False)
        core.export_gguf(
            ws, out_path=out_path, log=log,
            exact=(precision == "exact"),
            smart_quant=sq,
            record=False,
        )
        return {
            "path": str(out_path),
            "filename": out_path.name,
            "size_bytes": int(out_path.stat().st_size),
            "precision": precision,
            "computed_name": res["computed_name"],
            "download_url": f"/api/ws/{ws}/exports/{out_path.name}",
        }

    return job_response(start_job(_merge_and_export, title=f"merging & exporting '{name}' ({precision})", stoppable=False))


@app.post("/api/ws/<ws>/surgery/lora/<name>/verify")
def surgery_lora_verify(ws, name):
    ws_dir(ws)
    b = body()
    eval_qa = b.get("eval_qa") if isinstance(b.get("eval_qa"), list) else None
    merged_file = b.get("merged_file") or None
    engine = str(b.get("engine") or "auto").lower()
    if engine not in ("auto", "llama", "torch"):
        return err("engine must be 'auto', 'llama', or 'torch'.", 400)
    d = ws_dir(ws)
    merged_path = None
    if merged_file:
        merged_path = d / "exports" / Path(str(merged_file)).name
    elif b.get("auto_merged", True):
        cands = sorted((d / "exports").glob(f"{ws}_{name}_*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            merged_path = cands[0]
    max_new = max(4, min(256, _num_arg(b, "max_new", 48, int)))

    def _run_verify(log, cancel):
        return vfc.verify_adapter(
            ws, name, eval_qa=eval_qa, merged_gguf=merged_path,
            max_new=max_new, engine=engine, log=log, cancel=cancel,
        )

    return job_response(start_job(_run_verify, title=f"verifying adapter '{name}'", stoppable=True))


@app.post("/api/ws/<ws>/surgery/lora/<name>/export-adapter")
def surgery_lora_export(ws, name):
    ws_dir(ws)
    b = body()
    dtype = str(b.get("dtype") or "F16").upper()
    try:
        return jsonify(lrc.export_lora_gguf(ws, name, dtype=dtype))
    except (ValueError, FileNotFoundError) as e:
        return err(str(e), 400)


@app.post("/api/ws/<ws>/surgery/lora/<name>/apply")
@when_idle
def surgery_lora_apply(ws, name):
    ws_dir(ws)
    b = body()
    cname = (str(b.get("computed_name") or "").strip() or None)
    try:
        res = lrc.apply_lora_to_workspace(ws, name, computed_name=cname)
        return jsonify({**res, "computed": fc.list_saved(ws), "pending": core.pending_changes(ws)})
    except (ValueError, FileNotFoundError) as e:
        return err(str(e), 400)


@app.get("/api/settings/memory")
def get_memory_settings_api():
    return jsonify(core.get_memory_settings())


@app.post("/api/settings/memory")
def set_memory_settings_api():
    b = body()
    try:
        res = core.save_memory_settings(
            mode=str(b.get("mode") or "auto"),
            limit_gb=b.get("limit_gb"),
            no_repack=str(b.get("no_repack") or "auto"),
        )
        return jsonify(res)
    except (ValueError, TypeError) as e:
        return err(str(e), 400)


@app.get("/api/ws/<ws>/surgery/hardware-plan")
def surgery_hardware_plan(ws):
    ws_dir(ws)
    import scale_core as scc
    rows = _num_arg(request.args, "dataset_rows", 0, int)
    mb = _num_arg(request.args, "dataset_mb", 0.0, float)
    return jsonify(scc.auto_plan_hardware(ws, dataset_rows=rows, dataset_mb=mb))


@app.get("/api/ws/<ws>/surgery/shards")
def surgery_shards_list(ws):
    d = ws_dir(ws)
    sdir = d / "shards"
    out = []
    if sdir.is_dir():
        for sub in sorted(sdir.iterdir()):
            mp = sub / "shard_meta.json"
            if mp.is_file():
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    m["name"] = sub.name
                    m["path"] = str(sub)
                    out.append(m)
                except Exception:
                    continue
    return jsonify(out)


@app.post("/api/ws/<ws>/surgery/shards/build")
def surgery_shards_build(ws):
    d = ws_dir(ws)
    b = body()
    raw_paths = [Path(str(p)).expanduser().resolve() for p in (b.get("paths") or []) if str(p).strip()]
    if not raw_paths:
        return err("Provide at least one local file path to shard.", 400)
    missing = [str(p) for p in raw_paths if not p.is_file()]
    if missing:
        return err(f"File(s) not found: {', '.join(missing)}", 400)
    shard_name = lrc._validate_name(str(b.get("name") or f"shard_{time.strftime('%Y%m%d_%H%M%S')}"))
    keep_docs = max(1, _num_arg(b, "keep_docs", 10_000, int))
    seq_len = max(16, min(4096, _num_arg(b, "seq_len", 512, int)))
    dedup = bool(b.get("dedup", True))
    target_texts = [str(x) for x in (b.get("target_texts") or []) if str(x).strip()] or None

    def _build_shard(log, emit, cancel):
        _, reader, _ = core.open_source(d, check=False)
        meta = core.original_metadata(reader)
        tok = tc.make_tokenizer(meta)
        out_dir = d / "shards" / shard_name
        res = dsc.build_streaming_shard(
            raw_paths, out_dir, tok, meta,
            target_docs=target_texts, keep_docs=keep_docs, seq_len=seq_len, dedup=dedup, log=log,
        )
        res["name"] = shard_name
        res["path"] = str(out_dir)
        return res

    return job_response(start_job(_build_shard, stream=True, title=f"building packed shard '{shard_name}'", stoppable=True))


@app.post("/api/ws/<ws>/surgery/lora/compose")
def surgery_lora_compose(ws):
    ws_dir(ws)
    import merge_core as mgc
    b = body()
    names = b.get("adapters") or []
    if not isinstance(names, list) or len(names) < 2:
        return err("Provide at least 2 saved adapters to compose.", 400)
    try:
        meta = mgc.compose_adapters(
            ws, [str(x) for x in names],
            weights=b.get("weights"),
            method=str(b.get("method") or "dare_ties"),
            density=float(b.get("density", 0.5)),
            dare_drop=float(b.get("dare_drop", 0.0)),
            out_name=str(b.get("out_name") or "composed_adapter"),
            target_rank=_num_arg(b, "target_rank", None, int),
        )
        return jsonify(meta)
    except (ValueError, FileNotFoundError) as e:
        return err(str(e), 400)


@app.get("/api/ws/<ws>/surgery/lora/<name>/diagnostics")
def surgery_lora_diagnostics(ws, name):
    ws_dir(ws)
    import research_core as rsc
    try:
        return jsonify({
            "diagnostics": rsc.adapter_diagnostics(ws, name),
            "experiment_card": rsc.export_experiment_card(ws, name),
        })
    except (ValueError, FileNotFoundError) as e:
        return err(str(e), 400)


@app.post("/api/ws/<ws>/surgery/export-cluster-job")
def surgery_export_cluster_job(ws):
    ws_dir(ws)
    import scale_core as scc
    b = body()
    try:
        return jsonify(scc.export_cluster_bundle(ws, config=b.get("config") if isinstance(b.get("config"), dict) else None))
    except Exception as e:
        return err(str(e), 400)


@app.post("/api/ws/<ws>/surgery/full-ft/train")
def surgery_full_ft_train(ws):
    ws_dir(ws)
    import full_ft_core as ffc
    b = body()
    try:
        cfg = ffc.FullFTConfig.from_dict(b.get("config") or {})
        mix_spec = dsc.DatasetMixtureSpec.from_dict(b.get("mixture") or {}) if b.get("mixture") else None
        raw_texts = b.get("texts") if isinstance(b.get("texts"), list) else None
    except (ValueError, TypeError) as e:
        return err(str(e), 400)
    hf_token = b.get("hf_token") or None

    def _run_fft(log, emit, cancel):
        src = dsc.build_mixture(mix_spec, hf_token=hf_token, log=log, cancel=cancel) if mix_spec else raw_texts
        return ffc.train_full_parameters(ws, src, cfg, log=log, emit=emit, cancel=cancel)

    return job_response(start_job(_run_fft, stream=True, title=f"full-param FT '{cfg.name}' ({cfg.mode})", stoppable=True))


@app.post("/api/ws/<ws>/surgery/align/train")
def surgery_align_train(ws):
    ws_dir(ws)
    import align_core as alc
    b = body()
    pref_rows = b.get("preference_data") or []
    if not isinstance(pref_rows, list) or not pref_rows:
        return err("Provide non-empty preference_data list of {prompt, chosen, rejected}.", 400)
    try:
        cfg = alc.AlignConfig.from_dict(b.get("config") or {})
    except (ValueError, TypeError) as e:
        return err(str(e), 400)

    def _run_align(log, emit, cancel):
        return alc.train_preference(ws, pref_rows, cfg, log=log, emit=emit, cancel=cancel)

    return job_response(start_job(_run_align, stream=True, title=f"aligning '{cfg.name}' ({cfg.method})", stoppable=True))


@app.post("/api/ws/<ws>/surgery/rl/grpo")
def surgery_rl_grpo(ws):
    ws_dir(ws)
    import align_core as alc
    b = body()
    prompts = b.get("rl_prompts") or []
    if not isinstance(prompts, list) or not prompts:
        return err("Provide non-empty rl_prompts list.", 400)
    raw_cfg = dict(b.get("config") or {})
    name = lrc._validate_name(str(raw_cfg.get("name") or "grpo_1"))

    def _run_grpo(log, emit, cancel):
        return alc.train_grpo(
            ws, prompts,
            name=name,
            variant=str(raw_cfg.get("variant") or "dr_grpo"),
            rank=int(raw_cfg.get("rank") or 8),
            group_size=int(raw_cfg.get("group_size") or 4),
            max_new=int(raw_cfg.get("max_new") or 12),
            steps=int(raw_cfg.get("steps") or 4),
            learning_rate=float(raw_cfg.get("learning_rate") or 2e-4),
            log=log, emit=emit, cancel=cancel,
        )

    return job_response(start_job(_run_grpo, stream=True, title=f"RLVR '{name}' ({raw_cfg.get('variant', 'dr_grpo')})", stoppable=True))


@app.get("/api/ws/<ws>/mmproj/info")
def mmproj_info_api(ws):
    ws_dir(ws)
    import mm_core as mmc
    import universal_arch as uarch
    comps = uarch.has_mmproj_companion(ws)
    if not comps:
        return jsonify({"found": False, "companions": []})
    try:
        info = mmc.inspect_mmproj(comps[0])
        return jsonify({"found": True, **info})
    except Exception as e:
        return jsonify({"found": False, "error": str(e), "companions": comps})


@app.post("/api/ws/<ws>/surgery/mmproj/train")
def surgery_mmproj_train(ws):
    ws_dir(ws)
    import mm_core as mmc
    import universal_arch as uarch
    b = body()
    mm_path = b.get("mmproj_path") or (uarch.has_mmproj_companion(ws) or [None])[0]
    if not mm_path:
        return err("No companion mmproj*.gguf found for this workspace.", 400)
    pairs = b.get("pairs") or []
    cfg = b.get("config") or {}

    def _run_mm(log, emit, cancel):
        return mmc.train_mmproj_lora(
            ws, mm_path, pairs,
            name=str(cfg.get("name") or "mm_tuned"),
            steps=int(cfg.get("steps") or 10),
            lr=float(cfg.get("lr") or 5e-3),
            train_vision=bool(cfg.get("train_vision", False)),
            log=log, emit=emit, cancel=cancel,
        )

    return job_response(start_job(_run_mm, stream=True, title="training multimodal mmproj adapter", stoppable=True))


@app.post("/api/import/convert")
def import_convert_api():
    import format_interop as fip
    b = body()
    src = str(b.get("src_path") or "").strip()
    if not src:
        return err("Provide src_path to a Hugging Face / AWQ / EXL2 / MLX folder.", 400)
    try:
        fmt = fip.detect_model_format(src)
    except Exception as e:
        return err(str(e), 400)
    out_gguf = Path(str(b.get("out_gguf") or (Path(src).resolve().parent / f"{Path(src).name}.gguf")))

    def _run_conv(log, emit, cancel):
        res = fip.import_any_to_gguf(src, out_gguf, log=log)
        ws = core.extract_workspace(out_gguf, log=log)
        return {**res, "ws": ws}

    return job_response(start_job(_run_conv, stream=True, title=f"converting {fmt} to GGUF", stoppable=False))


@app.post("/api/models/create-scratch")
def create_scratch_api():
    import scratch_gguf as sgg
    b = body()
    sp = dict(b.get("spec") or {})
    spec = sgg.ScratchModelSpec(
        arch=str(sp.get("arch") or "llama"),
        name=str(sp.get("name") or "scratch_tiny"),
        vocab_size=int(sp.get("vocab_size") or 512),
        hidden_size=int(sp.get("hidden_size") or 64),
        intermediate_size=int(sp.get("intermediate_size") or 128),
        num_layers=int(sp.get("num_layers") or 2),
        num_heads=int(sp.get("num_heads") or 4),
        num_kv_heads=int(sp.get("num_kv_heads") or 2),
    )
    out_p = Path(str(b.get("out_path") or (core.WORKSPACES / f"{spec.name}.gguf")))

    def _run_scratch(log, emit, cancel):
        res = sgg.create_scratch_gguf(spec, out_p, log=log)
        ws = core.extract_workspace(out_p, log=log)
        return {**res, "ws": ws}

    return job_response(start_job(_run_scratch, stream=True, title=f"creating scratch model '{spec.name}'", stoppable=False))


@app.get("/api/mcp/servers")
def mcp_servers_get():
    import mcp_client as mcpc
    return jsonify(mcpc.load_servers())


@app.post("/api/mcp/servers")
def mcp_servers_add():
    import mcp_client as mcpc
    b = body()
    srvs = mcpc.load_servers()
    item = {
        "id": str(b.get("id") or f"mcp_{len(srvs) + 1}"),
        "name": str(b.get("name") or "MCP Server"),
        "transport": "http" if b.get("transport") == "http" else "stdio",
        "command": str(b.get("command") or ""),
        "args": list(b.get("args") or []),
        "url": str(b.get("url") or ""),
    }
    srvs = [s for s in srvs if s.get("id") != item["id"]] + [item]
    return jsonify(mcpc.save_servers(srvs))


@app.delete("/api/mcp/servers/<sid>")
def mcp_servers_del(sid):
    import mcp_client as mcpc
    srvs = [s for s in mcpc.load_servers() if s.get("id") != sid]
    return jsonify(mcpc.save_servers(srvs))


@app.post("/api/ws/<ws>/chat/agent")
def chat_agent_api(ws):
    ws_dir(ws)
    import agent_core as agc
    b = body()
    messages = b.get("messages") or []
    max_turns = max(1, min(12, _num_arg(b, "max_turns", 6, int)))

    def _run_agent(log, emit, cancel):
        return agc.run_agent_loop(
            messages,
            lambda conv: nc.chat(ws, conv, max_new=int(b.get("max_new") or 256), log=log, cancel=cancel),
            max_turns=max_turns,
            emit=emit,
            cancel=cancel,
        )

    return job_response(start_job(_run_agent, stream=True, title="running tool-calling agent chat", stoppable=True))


@app.post("/api/ws/<ws>/surgery/surgical/run")
def surgery_surgical_run(ws):
    ws_dir(ws)
    b = body()
    try:
        mix_spec = dsc.DatasetMixtureSpec.from_dict(b.get("mixture") or {})
    except (ValueError, TypeError) as e:
        return err(str(e), 400)
    opts = b.get("options") or {}
    hf_token = b.get("hf_token") or None

    def surgical_mixture(log, emit, cancel):
        mix = dsc.build_mixture(mix_spec, hf_token=hf_token, log=log, cancel=cancel)
        return fc.solve_from_mixture(
            ws, mix,
            layer=_num_arg(opts, "layer", None, int),
            part="attn" if opts.get("part") == "attn" else "mlp",
            mode="exact" if opts.get("mode") == "exact" else "general",
            rank=max(1, min(64, _num_arg(opts, "rank", 4, int))),
            strength=max(0.0, _num_arg(opts, "strength", 0.5)),
            margin=max(0.1, _num_arg(opts, "margin", 1.0)),
            max_fixes=max(1, min(fc.MAX_FIXES, _num_arg(opts, "max_fixes", 64, int))),
            max_protect=max(0, min(256, _num_arg(opts, "max_protect", 64, int))),
            max_tokens=max(4, min(256, _num_arg(opts, "max_tokens", 64, int))),
            which="original" if opts.get("which") == "original" else "edited",
            emit=emit, cancel=cancel, log=log,
        )

    return job_response(start_job(surgical_mixture, stream=True, title="running multi-dataset weight surgery", stoppable=True))


@app.post("/api/ws/<ws>/fix/<name>/export-lora")
def fix_export_lora(ws, name):
    ws_dir(ws)
    b = body()
    dtype = str(b.get("dtype") or "F16").upper()
    try:
        return jsonify(vc.export_computed_as_lora(ws, name, dtype=dtype))
    except (ValueError, FileNotFoundError) as e:
        return err(str(e), 400)


@app.get("/api/ws/<ws>/exports/<filename>")
def download_export(ws, filename):
    d = ws_dir(ws)
    safe = Path(filename).name
    if safe != filename or "/" in filename or "\\" in filename or ".." in filename:
        return err("Invalid export filename.", 400)
    exp_dir = d / "exports"
    target = exp_dir / safe
    if not target.is_file():
        abort(404, f"Export file '{safe}' not found.")
    return send_from_directory(exp_dir, safe, as_attachment=True, download_name=safe)


if __name__ == "__main__":
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    print(f"LLM Decoder running at http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=PORT, threaded=True)
