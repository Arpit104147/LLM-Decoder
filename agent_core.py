"""
Built-In Multi-Dialect Tool-Calling & Agentic Execution Loop (agent_core.py).

Parses tool calls across ALL 5 major open-weight model dialects:
  1. OpenAI / llama-server --jinja native `tool_calls` JSON
  2. Qwen 2.5 / Qwen 3 / Hermes: `<tool_call>{...}</tool_call>`
  3. Gemma 4: `<|call>call:func_name{key:val}<call|>`
  4. Llama 3.1/3.2/3.3: `<|python_tag|>{...}`
  5. Mistral / Granite: `[TOOL_CALLS] [{...}]`

Provides safe built-in local tools (`calculator`, `run_python_sandbox`) + MCP tool routing!
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import operator
import re
import subprocess
import sys
from typing import Any, Callable


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str = ""


_QWEN_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_GEMMA4_RE = re.compile(r"<\|call>call:([A-Za-z0-9_.-]+)\{(.*?)\}<call\|>", re.S)
_LLAMA3_RE = re.compile(r"<\|python_tag\|>\s*(\{.*?\})", re.S)
_MISTRAL_RE = re.compile(r"\[TOOL_CALLS\]\s*(\[.*?\])", re.S)


def _parse_gemma4_args(body: str) -> dict[str, Any]:
    s = body.strip()
    if not s:
        return {}
    try:
        return json.loads("{" + s + "}")
    except Exception:
        out: dict[str, Any] = {}
        for part in s.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                k = k.strip().strip('"').strip("'")
                vs = v.strip().strip('"').strip("'")
                try:
                    out[k] = json.loads(vs)
                except Exception:
                    out[k] = vs
        return out


def _extract_balanced_json(s: str, start: int) -> Any | None:
    dec = json.JSONDecoder()
    while start < len(s) and s[start] not in "{[":
        start += 1
    if start >= len(s):
        return None
    try:
        obj, _end = dec.raw_decode(s[start:])
        return obj
    except Exception:
        return None


def parse_tool_calls(text: str, raw_tool_calls: list[dict[str, Any]] | None = None) -> list[ToolCall]:
    """Parse tool calls across OpenAI native, Qwen3/Hermes, Gemma 4, Llama 3, and Mistral dialects."""
    calls: list[ToolCall] = []
    if raw_tool_calls:
        for i, tc in enumerate(raw_tool_calls):
            fn = tc.get("function") or tc
            args = fn.get("arguments") or fn.get("parameters") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
            calls.append(ToolCall(name=str(fn.get("name") or ""), arguments=dict(args), call_id=str(tc.get("id") or f"call_{i}")))
        return calls

    s = str(text or "")
    for m in _QWEN_RE.findall(s):
        try:
            obj = json.loads(m)
            calls.append(ToolCall(name=str(obj.get("name") or ""), arguments=dict(obj.get("arguments") or obj.get("parameters") or {})))
        except Exception:
            pass
    for fn_name, body in _GEMMA4_RE.findall(s):
        calls.append(ToolCall(name=fn_name.strip(), arguments=_parse_gemma4_args(body)))
    for m in re.finditer(r"<\|python_tag\|>", s):
        obj = _extract_balanced_json(s, m.end())
        if isinstance(obj, dict):
            calls.append(ToolCall(name=str(obj.get("name") or ""), arguments=dict(obj.get("parameters") or obj.get("arguments") or {})))
    for m in re.finditer(r"\[TOOL_CALLS\]", s):
        arr = _extract_balanced_json(s, m.end())
        if isinstance(arr, list):
            for obj in arr:
                if isinstance(obj, dict):
                    calls.append(ToolCall(name=str(obj.get("name") or ""), arguments=dict(obj.get("arguments") or obj.get("parameters") or {})))
    return [c for c in calls if c.name]


# ------------------------------------------------------------------ Safe built-in local tools

_SAFE_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_calculator(expression: str) -> str:
    def _ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_ev(node.operand))
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")
    val = _ev(ast.parse(str(expression), mode="eval").body)
    return str(val)


def run_python_sandbox(code: str, timeout_s: float = 3.0) -> str:
    script = (
        "import resource\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (256*1024*1024, 256*1024*1024))\n"
        "    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        "except Exception:\n"
        "    pass\n"
        f"{code}\n"
    )
    p = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=timeout_s)
    return (p.stdout + ("\nERR:" + p.stderr if p.returncode != 0 else "")).strip()


BUILTIN_TOOLS: dict[str, Callable[[dict[str, Any]], str]] = {
    "calculator": lambda args: safe_calculator(str(args.get("expression") or args.get("expr") or "")),
    "run_python_sandbox": lambda args: run_python_sandbox(str(args.get("code") or "")),
}


def run_agent_loop(
    messages: list[dict[str, Any]],
    chat_fn: Callable[[list[dict[str, Any]]], dict[str, Any]],
    tool_handlers: dict[str, Callable[[dict[str, Any]], str]] | None = None,
    *,
    max_turns: int = 6,
    emit: Callable[[dict[str, Any]], None] | None = None,
    cancel=None,
) -> dict[str, Any]:
    """Execute multi-turn tool-calling loop until final text answer or max_turns."""
    handlers = {**BUILTIN_TOOLS, **(tool_handlers or {})}
    conv = list(messages)
    trace: list[dict[str, Any]] = []
    final_reply = ""
    for turn in range(max(1, int(max_turns))):
        if cancel is not None and cancel.is_set():
            break
        resp = chat_fn(conv)
        txt = str(resp.get("reply") or "")
        calls = parse_tool_calls(txt, raw_tool_calls=resp.get("tool_calls"))
        if not calls:
            final_reply = txt
            break
        conv.append({"role": "assistant", "content": txt})
        for c in calls:
            if emit:
                emit({"type": "tool_call", "turn": turn + 1, "name": c.name, "arguments": c.arguments})
            h = handlers.get(c.name)
            try:
                out = str(h(c.arguments)) if h else f"Unknown tool: {c.name}"
            except Exception as e:
                out = f"Tool error: {e}"
            trace.append({"turn": turn + 1, "name": c.name, "arguments": c.arguments, "result": out})
            if emit:
                emit({"type": "tool_result", "turn": turn + 1, "name": c.name, "result": out})
            conv.append({"role": "tool", "name": c.name, "content": out})
        final_reply = txt
    return {"reply": final_reply, "turns": len(trace), "tool_trace": trace, "messages": conv}
