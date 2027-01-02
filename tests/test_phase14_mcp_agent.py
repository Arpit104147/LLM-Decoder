"""Phase 14 verification: 5-dialect tool parser, real stdio MCP client/server & multi-turn agent loop."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import agent_core as agc
import mcp_client as mcpc


class TestPhase14MCPAgent(unittest.TestCase):
    def test_parse_all_5_tool_call_dialects(self):
        # 1. OpenAI native
        c1 = agc.parse_tool_calls("", raw_tool_calls=[{"id": "1", "function": {"name": "calc", "arguments": '{"expression": "2+2"}'}}])
        self.assertEqual((c1[0].name, c1[0].arguments["expression"]), ("calc", "2+2"))
        # 2. Qwen3 / Hermes
        c2 = agc.parse_tool_calls('Let me check. <tool_call>{"name": "calculator", "arguments": {"expression": "6*7"}}</tool_call>')
        self.assertEqual((c2[0].name, c2[0].arguments["expression"]), ("calculator", "6*7"))
        # 3. Gemma 4
        c3 = agc.parse_tool_calls('<|call>call:calculator{expression:"15+27"}<call|>')
        self.assertEqual((c3[0].name, c3[0].arguments["expression"]), ("calculator", "15+27"))
        # 4. Llama 3
        c4 = agc.parse_tool_calls('<|python_tag|>{"name": "calculator", "parameters": {"expression": "10/2"}}')
        self.assertEqual((c4[0].name, c4[0].arguments["expression"]), ("calculator", "10/2"))
        # 5. Mistral / Granite
        c5 = agc.parse_tool_calls('[TOOL_CALLS] [{"name": "calculator", "arguments": {"expression": "9-4"}}]')
        self.assertEqual((c5[0].name, c5[0].arguments["expression"]), ("calculator", "9-4"))

    def test_real_stdio_mcp_server_and_agent_loop(self):
        srv_script = str(ROOT / "mcp_server.py")
        with mcpc.MCPStdioClient(sys.executable, [srv_script]) as cli:
            tools = cli.list_tools()
            names = [t["name"] for t in tools]
            self.assertIn("list_workspaces", names)
            self.assertIn("inspect_workspace", names)
            res = cli.call_tool("list_workspaces", {})
            self.assertIn("content", res)

        # Multi-turn agent loop using safe calculator + python sandbox
        turns = [
            {"reply": '<tool_call>{"name": "calculator", "arguments": {"expression": "17+25"}}</tool_call>'},
            {"reply": '<tool_call>{"name": "run_python_sandbox", "arguments": {"code": "print(42 * 2)"}}</tool_call>'},
            {"reply": "The sums are 42 and 84."},
        ]
        idx = [0]
        def _fake_chat(conv):
            out = turns[idx[0]]
            idx[0] += 1
            return out
        ag = agc.run_agent_loop([{"role": "user", "content": "calc"}], _fake_chat, max_turns=5)
        self.assertEqual(ag["turns"], 2)
        self.assertEqual(ag["tool_trace"][0]["result"], "42")
        self.assertEqual(ag["tool_trace"][1]["result"], "84")
        self.assertIn("42 and 84", ag["reply"])


if __name__ == "__main__":
    unittest.main()
