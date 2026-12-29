"""Starts LLM Decoder from the AppImage: keeps workspaces in your home folder, runs the local server, opens the
browser. Starting it again while it runs just opens the browser on the running one."""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import urllib.request
import weakref
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPDIR = str(HERE.parents[1])
FIRST_PORT = 8765

os.environ.setdefault("LLMDECODER_DATA", str(Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
                                             / "llm-decoder"))
os.environ["LLMDECODER_APP"] = "1"
sys.path.insert(0, str(HERE))

helpers = weakref.WeakSet()          # llama.cpp servers and test runs we started: stopped when the app quits
_Popen = subprocess.Popen


class Popen(_Popen):
    """Programs from your computer (llama.cpp, the browser, the file chooser) must not load the app's own libraries."""
    def __init__(self, args, *a, **kw):
        exe = str(args if isinstance(args, (str, bytes, os.PathLike)) else args[0])
        ours = exe.startswith(APPDIR)
        if not ours:
            env = dict(kw.get("env") or os.environ)
            env.pop("LD_LIBRARY_PATH", None)
            if os.environ.get("LLMDECODER_HOST_LD"):
                env["LD_LIBRARY_PATH"] = os.environ["LLMDECODER_HOST_LD"]
            kw["env"] = env
        super().__init__(args, *a, **kw)
        if ours or Path(exe).name.startswith("llama"):
            helpers.add(self)


subprocess.Popen = Popen


def on_port(port):
    """'free', 'ours' (this app is already there) or 'busy'."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return "free"
        except OSError:
            pass
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/app", timeout=1.5) as r:
            a = json.load(r)
        return "ours" if a.get("name") == "llm-decoder" and a.get("packaged") else "busy"
    except Exception:
        return "busy"


def main():
    browse = "--no-browser" not in sys.argv
    for port in range(FIRST_PORT, FIRST_PORT + 20):
        state = on_port(port)
        if state != "busy":
            break
    else:
        sys.exit("No free port between 8765 and 8784")
    url = f"http://127.0.0.1:{port}"
    if state == "ours":
        print(f"LLM Decoder is already running at {url}")
        if browse:
            webbrowser.open(url)
        return
    import app as web
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    if browse:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    print(f"LLM Decoder running at {url}  (workspaces in {os.environ['LLMDECODER_DATA']})", flush=True)
    try:
        web.app.run(host="127.0.0.1", port=port, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        for p in list(helpers):
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
