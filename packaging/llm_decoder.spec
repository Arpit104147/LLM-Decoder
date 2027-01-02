# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Windows (.exe) & macOS (.app) LLM-Decoder builds."""
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
datas = [
    (str(ROOT / "static"), "static"),
    (str(ROOT / "kernels"), "kernels"),
    (str(ROOT / "README.md"), "."),
    (str(ROOT / "requirements.txt"), "."),
]
a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=["torch", "gguf", "jinja2", "flask", "numpy", "xlsxwriter", "openpyxl"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="LLM-Decoder", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="LLM-Decoder")
