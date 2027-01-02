"""Smoke test for packaged / read-only app bundles (verifies C kernels + Flask /api/app)."""
from __future__ import annotations

from pathlib import Path
import sys

def main(app_root: str | None = None) -> None:
    root = Path(app_root).resolve() if app_root else Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    import cpu_ops
    assert (root / "kernels" / "cpu_kernels.c").is_file(), "Missing kernels/cpu_kernels.c in bundle"
    st = cpu_ops.status()
    print("cpu_ops:", st)
    import app as web_app
    c = web_app.app.test_client()
    r = c.get("/api/app")
    assert r.status_code == 200, f"/api/app returned {r.status_code}"
    print("Bundle smoke test OK:", r.get_json())

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
