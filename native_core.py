"""Local llama.cpp chat for GGUF models, independent of the NumPy architecture and tokenizer registry.

Each turn runs a private, short-lived llama-server. It applies the model's own chat template and tokenizer.
Its stream contains generated text and optional usage counts. No activation trace is produced.
"""
import atexit
import contextlib
import http.client
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time

import gguf_core as core
import inspect_core as ic
import test_core as tst


HOST = "127.0.0.1"
LOAD_TIMEOUT = 300


def status():
    """Report executable discovery only. A model's compatibility is determined when llama.cpp loads it."""
    try:
        return {"available": True, "server": str(ic.find_llama_server()), "error": None}
    except OSError as e:
        return {"available": False, "server": None, "error": str(e)}


def _has_edits(ws):
    p = core.pending_changes(ws)
    meta = p["metadata"] or {}
    return bool(p["weights"] or p["computed"] or p["script"] or p["structure"] or p["metadata_error"] or p["weights_error"]
                or any(meta.values()))


def _model_path(ws, path, which, log):
    if path is None:
        if not ws or which not in ("original", "edited"):
            raise ValueError("Choose a workspace and original or edited weights")
        if which == "edited" and not _has_edits(ws):
            which = "original"                      # the same weights: no need to write a copy of the whole model
        path = tst._model_file(ws, which, log)
    elif ws is not None:
        raise ValueError("Choose either a GGUF file or a workspace")
    src = Path(str(path).strip().strip('"')).expanduser().resolve()
    if src.suffix.lower() != ".gguf" or src.name.lower().startswith("mmproj"):
        raise ValueError("Select the language model .gguf file. A multimodal projector cannot run on its own.")
    if not src.is_file():
        raise FileNotFoundError(f"Model file not found: {src}")
    return core.split_parts(src)[0]  # llama.cpp discovers the remaining shards from the first filename


def _ready(port):
    conn = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        conn.request("GET", "/health")
        with conn.getresponse() as response:
            return response.status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def build_server_args(
    exe,
    model,
    port: int,
    ctx: int,
    *,
    no_repack: bool | str = "auto",
    gpu_layers: int = 0,
    mmproj=None,
) -> list[str]:
    """Build llama-server CLI flags respecting app RAM budget (--no-repack), GPU offload & mmproj."""
    args = [str(exe), "-m", str(model), "--host", HOST, "--port", str(int(port)),
            "-np", "1", "-c", str(int(ctx)), "-ngl", str(max(0, int(gpu_layers)))]
    if int(gpu_layers) <= 0:
        args.extend(["--device", "none"])
    args.extend(["--no-warmup", "--jinja"])
    if no_repack == "auto":
        try:
            use_nr = bool(core.should_no_repack(Path(model).stat().st_size))
        except OSError:
            use_nr = False
    else:
        use_nr = bool(no_repack)
    if use_nr:
        args.append("--no-repack")
    if mmproj is not None:
        args.extend(["--mmproj", str(mmproj)])
    return args


@contextlib.contextmanager
def _server(exe, model, ctx, cancel, log, *, no_repack="auto", gpu_layers=0, mmproj=None):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    args = build_server_args(exe, model, port, ctx, no_repack=no_repack, gpu_layers=gpu_layers, mmproj=mmproj)
    log(f"Loading {model.name} in llama.cpp ({'GPU' if gpu_layers > 0 else 'CPU'}{', --no-repack' if '--no-repack' in args else ''}) with a {ctx:,}-token context…")
    with tempfile.TemporaryFile() as stderr:
        p = subprocess.Popen(args, stdout=stderr, stderr=stderr, stdin=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        done = threading.Event()

        def stop():
            if p.poll() is None:
                p.kill()
            p.wait()

        def watch():
            # Prompt processing can take minutes before the first SSE chunk. Interrupt even a blocked read.
            while not done.wait(0.1):
                if cancel.is_set():
                    stop()
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        atexit.register(stop)  # the Flask job itself runs on a daemon thread
        try:
            deadline = time.monotonic() + LOAD_TIMEOUT
            while not cancel.is_set():
                if p.poll() is not None:
                    stderr.seek(max(0, stderr.tell() - 1600))
                    detail = stderr.read().decode(errors="replace").strip()
                    raise RuntimeError(f"llama.cpp could not load {model.name} (exit {p.returncode}). {detail}")
                if _ready(port):
                    watcher.start()
                    yield port
                    return
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"llama.cpp did not finish loading {model.name} within {LOAD_TIMEOUT} seconds")
                cancel.wait(0.2)
            yield None
        finally:
            done.set()
            if watcher.is_alive():
                watcher.join()
            stop()
            atexit.unregister(stop)


def _events(port, payload):
    """Read llama-server's OpenAI-compatible SSE response directly over loopback."""
    conn = http.client.HTTPConnection(HOST, port, timeout=3600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload, allow_nan=False).encode(),
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        with conn.getresponse() as response:
            if response.status != 200:
                detail = response.read(2048).decode(errors="replace").strip()
                raise RuntimeError(f"llama.cpp chat failed (HTTP {response.status}). {detail}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    return
                event = json.loads(data)
                if event.get("error"):
                    raise RuntimeError(f"llama.cpp chat failed. {event['error']}")
                yield event
            raise RuntimeError("llama.cpp closed the chat stream before it finished")
    finally:
        conn.close()


def _discover_mmproj(model: Path) -> Path | None:
    """Locate a companion mmproj*.gguf next to the language model when multimodal messages are sent."""
    if not model.parent.is_dir():
        return None
    cands = sorted(p for p in model.parent.glob("*.gguf") if "mmproj" in p.name.lower())
    return cands[0] if cands else None


def _has_multimodal_content(messages: list[dict]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image_url", "input_audio", "image", "audio") for p in c):
            return True
    return False


def _valid_message_content(content) -> bool:
    if isinstance(content, str):
        return True
    if isinstance(content, list) and content:
        return all(isinstance(p, dict) and isinstance(p.get("type"), str) for p in content)
    return False


def _nonempty_user_content(content) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for p in content:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "text" and str(p.get("text") or "").strip():
                return True
            if p.get("type") in ("image_url", "input_audio", "image", "audio"):
                return True
    return False


def chat(ws, messages, max_new=256, temperature=0.0, top_p=0.8, top_k=20, seed=0, thinking=False,
         which="edited", emit=None, cancel=None, log=print, *, path=None, ctx=4096,
         mmproj=None, grammar: str | None = None, json_schema: dict | None = None,
         mirostat: int = 0, mirostat_tau: float = 5.0, mirostat_eta: float = 0.1,
         tools: list[dict] | None = None, no_repack="auto", gpu_layers: int = 0):
    """Stream one text/multimodal turn from a workspace or local GGUF with optional grammar, Mirostat & tools (Bug B13 fix)."""
    if (not messages or not all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant", "tool")
                                and _valid_message_content(m.get("content")) for m in messages)
            or messages[-1]["role"] != "user" or not _nonempty_user_content(messages[-1]["content"])):
        raise ValueError("Enter a text or multimodal message from the user")
    ctx, max_new = int(ctx), int(max_new)
    if not 0 < max_new < ctx:
        raise ValueError("The reply token limit must be positive and smaller than the context size")
    eff_grammar = grammar
    if eff_grammar is None and json_schema is not None:
        import grammar_core as gc_mod
        eff_grammar = gc_mod.json_schema_to_gbnf(json_schema)
    payload: dict = {
        "messages": [dict(m) for m in messages],
        "max_tokens": max_new, "temperature": float(temperature), "top_p": float(top_p),
        "top_k": int(top_k), "seed": int(seed), "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        "stream": True, "stream_options": {"include_usage": True},
    }
    if eff_grammar:
        payload["grammar"] = str(eff_grammar)
    if int(mirostat or 0) in (1, 2):
        payload["mirostat"] = int(mirostat)
        payload["mirostat_tau"] = float(mirostat_tau)
        payload["mirostat_eta"] = float(mirostat_eta)
    if tools:
        payload["tools"] = list(tools)
    cancel = cancel if cancel is not None else threading.Event()
    started = time.monotonic()
    reply, reasoning = [], []
    tool_calls_by_idx: dict[int, dict] = {}
    reason, count = "stop", None
    eff_mmproj = mmproj
    if not cancel.is_set():
        exe = ic.find_llama_server()
        model = _model_path(ws, path, which, log)
        if eff_mmproj is None and _has_multimodal_content(messages):
            eff_mmproj = _discover_mmproj(model)
    if not cancel.is_set():
        try:
            with _server(exe, model, ctx, cancel, log, no_repack=no_repack, gpu_layers=gpu_layers, mmproj=eff_mmproj) as port:
                if port is not None and not cancel.is_set():
                    log("Generating with the model's llama.cpp chat template…")
                    with contextlib.closing(_events(port, payload)) as events:
                        for event in events:
                            if cancel.is_set():
                                break
                            usage = event.get("usage") or {}
                            timings = event.get("timings") or {}
                            count = usage.get("completion_tokens", timings.get("predicted_n", count))
                            if not event.get("choices"):  # a final usage-only event
                                continue
                            choice = event["choices"][0]
                            reason = choice.get("finish_reason") or reason
                            delta = choice.get("delta") or {}
                            thought = delta.get("reasoning_content") or delta.get("reasoning")
                            if thought:
                                reasoning.append(thought)
                                if emit:
                                    emit({"text": thought, "reasoning": True})
                            text = delta.get("content")
                            if text:
                                reply.append(text)
                                if emit:
                                    emit({"text": text})
                            tc_deltas = delta.get("tool_calls")
                            if isinstance(tc_deltas, list):
                                for tc_item in tc_deltas:
                                    idx = int(tc_item.get("index", 0))
                                    slot = tool_calls_by_idx.setdefault(idx, {"id": tc_item.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                                    if tc_item.get("id"):
                                        slot["id"] = tc_item["id"]
                                    fn_d = tc_item.get("function") or {}
                                    if fn_d.get("name"):
                                        slot["function"]["name"] += str(fn_d["name"])
                                    if fn_d.get("arguments"):
                                        slot["function"]["arguments"] += str(fn_d["arguments"])
        except (OSError, http.client.HTTPException, RuntimeError) as e:
            if not cancel.is_set():
                raise RuntimeError(f"Native chat failed. {e}") from e
    stopped = cancel.is_set()
    seconds = round(time.monotonic() - started, 2)
    log(f"Native chat {'stopped' if stopped else 'finished'} in {seconds:g} seconds")
    out = {"engine": "llama", "reply": "".join(reply), "reasoning": "".join(reasoning),
           "weights": "original" if path is not None else which,
           "timing": {"n_gen": count, "seconds": seconds},
           "finish_reason": "cancelled" if stopped else reason, "stopped": stopped}
    if tool_calls_by_idx:
        out["tool_calls"] = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
    return out
