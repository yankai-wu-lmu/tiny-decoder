@echo off
REM Start the story generator on Windows (double-click).
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "CKPT=checkpoints\best.pt"
set "CKPT_URL=https://github.com/yankai-wu-lmu/tiny-decoder/releases/download/v1.0/best.pt"
set "CKPT_SHA=4e800e52379d897739c3c9060d8d976e240f5419438c577a47d250fb23962148"

echo ======================================
echo  tiny-decoder - story generator demo
echo ======================================

where python >nul 2>&1
if errorlevel 1 (
  echo Python 3 was not found. Install it from https://www.python.org/downloads/
  echo Make sure "Add python.exe to PATH" is checked during installation.
  pause
  exit /b 1
)

if not exist .venv (
  echo creating virtual environment ...
  python -m venv .venv
)

call .venv\Scripts\activate.bat

if not exist .venv\.deps-installed (
  echo installing dependencies ^(torch, large download^) ...
  python -m pip install --upgrade pip >nul
  python -m pip install -r requirements.txt
  echo done> .venv\.deps-installed
)

if not exist data\bpe8k.json (
  echo ERROR: data\bpe8k.json is missing - clone the repository completely.
  pause
  exit /b 1
)

if not exist "%CKPT%" (
  if not exist checkpoints mkdir checkpoints
  echo downloading pretrained checkpoint ^(33 MB^) ...
  curl -L --fail -o "%CKPT%" "%CKPT_URL%"
  if errorlevel 1 (
    echo download failed. Check your connection and retry.
    pause
    exit /b 1
  )
)

echo verifying checkpoint ...
for /f "delims=" %%h in ('powershell -NoProfile -Command "(Get-FileHash '%CKPT%' -Algorithm SHA256).Hash.ToLower()"') do set "GOT=%%h"
if /i not "!GOT!"=="%CKPT_SHA%" (
  echo WARNING: checkpoint hash mismatch
  echo expected %CKPT_SHA%
  echo got      !GOT!
)

echo.
echo starting the dashboard - the browser should open automatically.
echo if not, open http://127.0.0.1:8765
echo quit with Ctrl+C.
echo.
python app.py
pause
