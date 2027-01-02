; NSIS Installer Script for LLM-Decoder (Windows x64)
Name "LLM Decoder"
OutFile "..\dist\LLM_Decoder-Setup-x64.exe"
InstallDir "$LOCALAPPDATA\LLM-Decoder"
Section "Install"
  SetOutPath "$INSTDIR"
  File /r "..\dist\LLM-Decoder\*"
  CreateShortcut "$DESKTOP\LLM Decoder.lnk" "$INSTDIR\LLM-Decoder.exe"
SectionEnd
