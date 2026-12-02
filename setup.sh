#!/usr/bin/env bash
# Create .venv, install dependencies, then download models once.
set -euo pipefail
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || echo "⚠ ffmpeg not found. Install it (sudo apt install ffmpeg / brew install ffmpeg)."
if command -v uv >/dev/null; then
  uv venv -p 3.10 .venv && uv pip install -p .venv/bin/python -r requirements.txt
else
  python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -r requirements.txt
fi
.venv/bin/python download_models.py "$@"
