#!/bin/bash
# Build dist/LLM_Decoder-x86_64.AppImage from this folder. Downloads nothing: it packs this computer's Python, the
# packages in .venv and the app. Needs mksquashfs, and the AppImage runtime: either set RUNTIME=<runtime file> or
# FROM_APPIMAGE=<any recent AppImage you have> to copy it from.
#   packaging/build_appimage.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
VER="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
STDLIB="$("$PY" -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
AD="$WORK/AppDir"
mkdir -p "$AD/usr/bin" "$AD/usr/lib/python$VER" "$AD/usr/lib/python3/dist-packages" "$AD/usr/app" \
         "$AD/usr/share/icons/hicolor/256x256/apps" "$ROOT/dist"

echo "Python $VER and its library…"
cp -L "$(readlink -f "$PY")" "$AD/usr/bin/python$VER"
tar -C "$STDLIB" -chf - --exclude=__pycache__ --exclude=./test --exclude=./idlelib --exclude=./turtledemo \
    --exclude=./tkinter --exclude=./ensurepip --exclude='./config-*' --exclude=./sitecustomize.py \
    --exclude=./site-packages --exclude=./dist-packages . | tar -C "$AD/usr/lib/python$VER" -xf -
tar -C "$SITE" -chf - --exclude=__pycache__ . | tar -C "$AD/usr/lib/python3/dist-packages" -xf -

echo "Shared libraries…"
# everything the interpreter and the compiled modules load, except the C library and compiler runtimes of the system
find "$AD/usr" -type f \( -name '*.so' -o -name '*.so.*' -o -name "python$VER" \) -print0 | xargs -0 ldd 2>/dev/null |
    awk '$2 == "=>" && $3 ~ /^\// {print $3}' | sort -u |
    grep -vE '/(ld-linux[^/]*|libc|libm|libdl|libpthread|librt|libutil|libresolv|libgcc_s|libstdc\+\+)\.so' |
    grep -vF "$AD/" | while read -r lib; do cp -Ln "$lib" "$AD/usr/lib/"; done || true

echo "The app…"
cp "$ROOT"/*.py "$ROOT/README.md" "$ROOT/FEATURES.md" "$ROOT/CAPABILITY_AUDIT.md" "$ROOT/GUIDE.md" "$ROOT/LICENSE" "$ROOT/requirements.txt" "$AD/usr/app/"
cp -r "$ROOT/static" "$AD/usr/app/static"
if [ -d "$ROOT/kernels" ]; then
    cp -r "$ROOT/kernels" "$AD/usr/app/kernels"
    if command -v gcc >/dev/null 2>&1 && [ -f "$AD/usr/app/kernels/cpu_kernels.c" ]; then
        echo "Prebuilding portable AVX2 kernel library…"
        gcc -O3 -mavx2 -mfma -mf16c -fopenmp -shared -fPIC \
            "$AD/usr/app/kernels/cpu_kernels.c" \
            -o "$AD/usr/app/kernels/libllmd_cpu_portable.so" -lm || true
    fi
    if command -v gcc >/dev/null 2>&1 && [ -f "$AD/usr/app/kernels/quant_kernels.c" ]; then
        echo "Prebuilding portable OpenMP quantizer library…"
        gcc -O3 -mavx2 -mfma -mf16c -fopenmp -shared -fPIC \
            "$AD/usr/app/kernels/quant_kernels.c" \
            -o "$AD/usr/app/kernels/libllmd_quant_portable.so" -lm || true
    fi
fi
cp "$ROOT/packaging/launcher.py" "$AD/usr/app/"
install -m 755 "$ROOT/packaging/AppRun" "$AD/AppRun"
cp "$ROOT/packaging/llm-decoder.desktop" "$AD/"
"$PY" "$ROOT/packaging/icon.py" "$AD/llm-decoder.svg" "$AD/llm-decoder.png"
cp "$AD/llm-decoder.png" "$AD/usr/share/icons/hicolor/256x256/apps/"
ln -s llm-decoder.png "$AD/.DirIcon"
LD_LIBRARY_PATH="$AD/usr/lib" "$AD/usr/bin/python$VER" -m compileall -q -j 1 "$AD/usr/lib" "$AD/usr/app" > /dev/null

echo "Packing…"
RT="$ROOT/packaging/runtime-x86_64"
if [ -n "${RUNTIME:-}" ]; then
    RT="$RUNTIME"
elif [ ! -f "$RT" ]; then
    "$PY" "$ROOT/packaging/runtime.py" "${FROM_APPIMAGE:?set FROM_APPIMAGE to an AppImage on this computer, or RUNTIME}" "$RT"
fi
OUT="$ROOT/dist/LLM_Decoder-x86_64.AppImage"
mksquashfs "$AD" "$WORK/app.squashfs" -root-owned -noappend -comp zstd -Xcompression-level 19 -quiet -no-progress
cat "$RT" "$WORK/app.squashfs" > "$OUT.partial"
chmod +x "$OUT.partial"
mv -f "$OUT.partial" "$OUT"
echo "Built $OUT ($(du -h "$OUT" | cut -f1))"
