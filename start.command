#!/bin/bash
# Double-click this file in Finder to start the story generator.
# It sets up the environment on first run, downloads the checkpoint, and opens
# the dashboard in your browser. Nothing to type.

set -euo pipefail
cd "$(dirname "$0")"

CKPT="checkpoints/best.pt"
CKPT_URL="https://github.com/yankai-wu-lmu/tiny-decoder/releases/download/v1.0/best.pt"
CKPT_SHA="4e800e52379d897739c3c9060d8d976e240f5419438c577a47d250fb23962148"
PY="${PYTHON:-python3}"

echo "======================================"
echo " tiny-decoder — story generator demo"
echo "======================================"

# --- 1. Python check ---------------------------------------------------------
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3 was not found."
  echo "Install it from https://www.python.org/downloads/ (or: brew install python)"
  echo
  read -r -p "Press Enter to close..."
  exit 1
fi
echo "python : $("$PY" -V 2>&1)"

# --- 2. Virtual environment --------------------------------------------------
if [ ! -d .venv ]; then
  echo "creating virtual environment (.venv) ..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# --- 3. Dependencies (only once) --------------------------------------------
if [ ! -f .venv/.deps-installed ]; then
  echo "installing dependencies (torch, ~1-2 GB download, this takes a while) ..."
  python -m pip install --upgrade pip >/dev/null
  python -m pip install -r requirements.txt
  touch .venv/.deps-installed
else
  echo "dependencies : already installed"
fi

# --- 4. Tokenizer ------------------------------------------------------------
if [ ! -f data/bpe8k.json ]; then
  echo "ERROR: data/bpe8k.json is missing — clone the repository completely."
  read -r -p "Press Enter to close..."
  exit 1
fi

# --- 5. Checkpoint -----------------------------------------------------------
if [ ! -f "$CKPT" ]; then
  mkdir -p checkpoints
  echo "downloading pretrained checkpoint (33 MB) ..."
  curl -L --fail --progress-bar -o "$CKPT" "$CKPT_URL"
fi

echo -n "verifying checkpoint ... "
if command -v shasum >/dev/null 2>&1; then
  GOT=$(shasum -a 256 "$CKPT" | awk '{print $1}')
else
  GOT=$(sha256sum "$CKPT" | awk '{print $1}')
fi
if [ "$GOT" = "$CKPT_SHA" ]; then
  echo "ok"
else
  echo "MISMATCH"
  echo "expected $CKPT_SHA"
  echo "got      $GOT"
  echo "delete $CKPT and run this script again."
fi

# --- 6. Start the dashboard --------------------------------------------------
echo
echo "starting the dashboard — the browser should open by itself."
echo "if not, go to: http://127.0.0.1:8765"
echo "quit with Ctrl+C (or close this window)."
echo
python app.py
