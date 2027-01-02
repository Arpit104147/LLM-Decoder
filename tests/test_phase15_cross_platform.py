"""Phase 15 verification: cross-platform packaging specs, scripts & CI workflow."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent


class TestPhase15CrossPlatform(unittest.TestCase):
    def test_packaging_files_exist_and_syntax_valid(self):
        expected = [
            ROOT / "packaging" / "build_appimage.sh",
            ROOT / "packaging" / "build_macos.sh",
            ROOT / "packaging" / "build_windows.ps1",
            ROOT / "packaging" / "installer.nsi",
            ROOT / "packaging" / "llm_decoder.spec",
            ROOT / "packaging" / "smoke_test_bundle.py",
            ROOT / ".github" / "workflows" / "release.yml",
        ]
        for p in expected:
            self.assertTrue(p.is_file(), f"Missing {p}")
        for sh in (ROOT / "packaging" / "build_appimage.sh", ROOT / "packaging" / "build_macos.sh"):
            r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
        spec_src = (ROOT / "packaging" / "llm_decoder.spec").read_text(encoding="utf-8")
        compile(spec_src, "llm_decoder.spec", "exec")
        wf = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        for runner in ("ubuntu-latest", "windows-latest", "macos-14"):
            self.assertIn(runner, wf)


if __name__ == "__main__":
    unittest.main()
