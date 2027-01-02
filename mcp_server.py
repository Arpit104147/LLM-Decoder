"""Lightweight stdio JSON-RPC 2.0 MCP Server exposing LLM-Decoder workspace inspection tools."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gguf_core as core

TOOLS = [
    {"name": "list_workspaces", "description": "List all local LLM-Decoder workspaces.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "inspect_workspace", "description": "Return info.json metadata for a workspace.", "inputSchema": {"type": "object", "properties": {"ws": {"type": "string"}}, "required": ["ws"]}},
]


def handle_request(req: dict) -> dict | None:
    method = req.get("method")
    rid = req.get("id")
    if rid is None:
        return None
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "llm-decoder-mcp", "version": "1.0"}}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "list_workspaces":
            ws_list = core.list_workspaces()
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(ws_list)}]}}
        if name == "inspect_workspace":
            info = core.load_info(core.workspace_dir(str(args["ws"])))
            return {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(info)}]}}
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Unknown tool {name}"}}
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> None:
    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        resp = handle_request(json.loads(s))
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
