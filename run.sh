#!/usr/bin/env bash
# Start the transcriber on http://127.0.0.1:8765 (localhost only, offline).
# If that port is taken it moves to the next free one (AT_PORT to change the start).
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first."; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is required (e.g. sudo apt install ffmpeg)."; exit 1; }
exec .venv/bin/python -m app
