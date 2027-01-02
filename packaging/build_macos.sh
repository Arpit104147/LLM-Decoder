#!/bin/bash
# Build macOS LLM Decoder.app & DMG (Apple Silicon arm64 or Intel x86_64)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if command -v clang >/dev/null 2>&1 && [ -f "$ROOT/kernels/cpu_kernels.c" ]; then
    echo "Compiling native libllmd_cpu_portable.dylib..."
    clang -O3 -shared -fPIC "$ROOT/kernels/cpu_kernels.c" -o "$ROOT/kernels/libllmd_cpu_portable.dylib" -lm || true
fi
python3 -m pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm packaging/llm_decoder.spec
if [ -d "$ROOT/dist/LLM-Decoder" ] && command -v hdiutil >/dev/null 2>&1; then
    hdiutil create -volname "LLM Decoder" -srcfolder "$ROOT/dist/LLM-Decoder" -ov -format UDZO "$ROOT/dist/LLM_Decoder-macos.dmg"
fi
