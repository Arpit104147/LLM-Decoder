"""Phase E verification: B13 multimodal/grammar/mirostat/tools chat, B9/S10 madvise+malloc_trim, S9 Basis-LoZO n_probs/par."""
import contextlib
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import native_core as nc
import trace_core as tc
import zo_core as zc


class TestPhaseEChatRamZo(unittest.TestCase):
    def test_b13_multimodal_grammar_mirostat_and_tool_calls(self):
        captured = {}

        @contextlib.contextmanager
        def _fake_server(exe, model, ctx, cancel, log, **kwargs):
            captured["server_kwargs"] = kwargs
            yield 12345

        def _fake_events(port, payload):
            captured["payload"] = payload
            yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "add", "arguments": '{"a":'}}]}}]}
            yield {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '1}'}}]}, "finish_reason": "tool_calls"}]}

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "model.gguf"
            gp.write_bytes(b"GGUF")
            mm = Path(td) / "mmproj-model.gguf"
            mm.write_bytes(b"GGUF")
            msgs = [{"role": "user", "content": [
                {"type": "text", "text": "Describe image"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ]}]
            tools = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]
            schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
            with mock.patch.object(nc.ic, "find_llama_server", return_value=Path("/usr/bin/true")), \
                 mock.patch.object(nc, "_server", _fake_server), \
                 mock.patch.object(nc, "_events", _fake_events):
                res = nc.chat(None, msgs, path=gp, json_schema=schema, mirostat=2, mirostat_tau=4.5, tools=tools, gpu_layers=8)
            self.assertEqual(captured["server_kwargs"]["mmproj"], mm.resolve())
            self.assertEqual(captured["server_kwargs"]["gpu_layers"], 8)
            self.assertIn("grammar", captured["payload"])
            self.assertEqual(captured["payload"]["mirostat"], 2)
            self.assertEqual(captured["payload"]["tools"], tools)
            self.assertEqual(res["tool_calls"][0]["function"]["name"], "add")
            self.assertEqual(res["tool_calls"][0]["function"]["arguments"], '{"a":1}')

    def test_s10_trim_os_memory_and_madvise_safe(self):
        import numpy as np
        # Must not crash on any platform
        _ = tc._trim_os_memory()
        buf = np.zeros(8 * 1024 * 1024, dtype=np.uint8)
        _ = tc._madvise_dontneed_array(buf)
        small = np.zeros(64, dtype=np.uint8)
        self.assertFalse(tc._madvise_dontneed_array(small))

    def test_s9_basis_lozo_signature(self):
        sig = inspect.signature(zc.train_basis_lozo_llama)
        self.assertEqual(sig.parameters["n_probs"].default, 48)
        self.assertIn("parallel_slots", sig.parameters)


if __name__ == "__main__":
    unittest.main()
