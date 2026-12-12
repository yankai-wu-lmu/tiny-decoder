#!/bin/bash
# Start the story generator (Linux / macOS terminal).
# Equivalent to double-clicking start.command on macOS.

set -euo pipefail
cd "$(dirname "$0")"

CKPT="checkpoints/best.pt"
CKPT_URL="https://github.com/yankai-wu-lmu/tiny-decoder/releases/download/v1.0/best.pt"
CKPT_SHA="4e800e52379d897739c3c9060d8d976e240f5419438c577a47d250fb23962148"
PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "python3 not found. Install Python 3.10+ and retry." >&2
  exit 1
fi

[ -d .venv ] || { echo "creating .venv ..."; "$PY" -m venv .venv; }
# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f .venv/.deps-installed ]; then
  echo "installing dependencies ..."
  python -m pip install --upgrade pip >/dev/null
  python -m pip install -r requirements.txt
  touch .venv/.deps-installed
fi

if [ ! -f "$CKPT" ]; then
  mkdir -p checkpoints
  echo "downloading checkpoint ..."
  curl -L --fail --progress-bar -o "$CKPT" "$CKPT_URL"
fi

GOT=$(sha256sum "$CKPT" 2>/dev/null | awk '{print $1}' || shasum -a 256 "$CKPT" | awk '{print $1}')
[ "$GOT" = "$CKPT_SHA" ] && echo "checkpoint ok" || echo "WARNING: checkpoint hash mismatch"

echo "dashboard: http://127.0.0.1:8765"
python app.py
