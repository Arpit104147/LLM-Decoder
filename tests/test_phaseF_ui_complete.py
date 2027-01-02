"""Phase F verification: JS syntax check + all Phase 7-14 UI routes wired & responding."""
from pathlib import Path
import re
import subprocess
import unittest

import app as server

ROOT = Path(__file__).resolve().parent.parent


class TestPhaseFUIComplete(unittest.TestCase):
    def test_surgery_js_and_index_html_syntax_and_routes(self):
        js_p = ROOT / "static" / "surgery.js"
        html_p = ROOT / "static" / "index.html"
        p1 = subprocess.run(["node", "--check", str(js_p)], capture_output=True, text=True)
        self.assertEqual(p1.returncode, 0, f"surgery.js syntax error: {p1.stderr}")

        html = html_p.read_text(encoding="utf-8")
        scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html)
        for idx, code in enumerate(scripts):
            if not code.strip():
                continue
            chk = subprocess.run(["node", "--check"], input=code, capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"index.html script[{idx}] syntax error: {chk.stderr}")

        js = js_p.read_text(encoding="utf-8")
        for needle in (
            "/surgery/full-ft/train",
            "/surgery/align/train",
            "/surgery/rl/grpo",
            "/mmproj/info",
            "/surgery/mmproj/train",
            "pack_sequences",
            "kl_every",
        ):
            self.assertIn(needle, js, f"Missing {needle} in surgery.js")
        for needle in (
            "/api/import/convert",
            "/api/models/create-scratch",
            "/api/mcp/servers",
            "/chat/agent",
            "Attach Image/Audio",
            "Mirostat v2",
        ):
            self.assertIn(needle, html, f"Missing {needle} in index.html")

    def test_phase_7_to_14_routes_registered_in_flask(self):
        client = server.app.test_client()
        r = client.get("/api/mcp/servers")
        self.assertEqual(r.status_code, 200)
        self.assertIsInstance(r.get_json(), list)
        routes = {rule.rule for rule in server.app.url_map.iter_rules()}
        for expected in (
            "/api/ws/<ws>/surgery/full-ft/train",
            "/api/ws/<ws>/surgery/align/train",
            "/api/ws/<ws>/surgery/rl/grpo",
            "/api/ws/<ws>/mmproj/info",
            "/api/ws/<ws>/surgery/mmproj/train",
            "/api/import/convert",
            "/api/models/create-scratch",
            "/api/mcp/servers",
            "/api/ws/<ws>/chat/agent",
        ):
            self.assertIn(expected, routes)


if __name__ == "__main__":
    unittest.main()
