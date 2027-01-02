"""
Zero-Dependency Model Context Protocol (MCP 2025-03-26) Client (mcp_client.py).

Supports JSON-RPC 2.0 over BOTH:
  - stdio subprocess pipes (`MCPStdioClient`)
  - Streamable HTTP endpoints (`MCPHttpClient`)
with persistent server registry stored in `<repo_or_user>/mcp_servers.json`.
"""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import threading
from typing import Any
from urllib.parse import urlparse


class MCPStdioClient:
    """Line-delimited JSON-RPC 2.0 client over stdio subprocess pipes."""

    def __init__(self, command: str, args: list[str] | None = None, env: dict[str, str] | None = None):
        self.command = str(command)
        self.args = list(args or [])
        self.env = env
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._req_id = 0

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self.env,
        )

    def _send(self, msg: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        with self._lock:
            self.start()
            self._req_id += 1
            rid = self._req_id
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
            assert self._proc is not None and self._proc.stdout is not None
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    err_txt = self._proc.stderr.read() if self._proc.stderr else ""
                    raise RuntimeError(f"MCP stdio server closed unexpectedly: {err_txt[-300:]}")
                obj = json.loads(line)
                if obj.get("id") == rid:
                    if "error" in obj and obj["error"]:
                        raise RuntimeError(f"MCP error: {obj['error']}")
                    return obj.get("result") or {}

    def initialize(self) -> dict[str, Any]:
        res = self._request("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "llm-decoder", "version": "1.0"},
        })
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return res

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._request("tools/list", {})
        return list(res.get("tools") or [])

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("tools/call", {"name": str(name), "arguments": dict(arguments or {})})

    def close(self) -> None:
        if self._proc is not None:
            for st in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def __enter__(self) -> "MCPStdioClient":
        self.initialize()
        return self

    def __exit__(self, *args) -> None:
        self.close()


class MCPHttpClient:
    """Minimal Streamable HTTP JSON-RPC 2.0 client."""

    def __init__(self, url: str, headers: dict[str, str] | None = None, timeout: float = 30.0):
        self.url = str(url)
        self.headers = dict(headers or {})
        self.timeout = float(timeout)
        self._req_id = 0

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        u = urlparse(self.url)
        conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(u.hostname, u.port, timeout=self.timeout)
        try:
            body = json.dumps({"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}).encode("utf-8")
            hdrs = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self.headers}
            conn.request("POST", u.path or "/mcp", body, hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise RuntimeError(f"MCP HTTP {resp.status}: {raw[:300]}")
            obj = json.loads(raw)
            if obj.get("error"):
                raise RuntimeError(f"MCP error: {obj['error']}")
            return obj.get("result") or {}
        finally:
            conn.close()

    def initialize(self) -> dict[str, Any]:
        return self._request("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "llm-decoder", "version": "1.0"}})

    def list_tools(self) -> list[dict[str, Any]]:
        return list(self._request("tools/list", {}).get("tools") or [])

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._request("tools/call", {"name": str(name), "arguments": dict(arguments or {})})


REGISTRY_PATH = Path(__file__).resolve().parent / "mcp_servers.json"


def load_servers() -> list[dict[str, Any]]:
    if not REGISTRY_PATH.is_file():
        return []
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_servers(servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    REGISTRY_PATH.write_text(json.dumps(servers, indent=2), encoding="utf-8")
    return servers
