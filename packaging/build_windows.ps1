# Windows PyInstaller + optional MinGW C kernel + NSIS installer build script
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root
if (Get-Command gcc -ErrorAction SilentlyContinue) {
    gcc -O3 -mavx2 -mfma -mf16c -shared "$Root\kernels\cpu_kernels.c" -o "$Root\kernels\libllmd_cpu_portable.dll" -lm
}
python -m pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm packaging\llm_decoder.spec
if (Get-Command makensis -ErrorAction SilentlyContinue) {
    makensis packaging\installer.nsi
}
