#!/usr/bin/env bash
# Start Jarvis with this repository's virtual environment, from any folder.
#
#   ./run-jarvis.sh                       start the server (http://127.0.0.1:8765)
#   ./run-jarvis.sh window                open the Jarvis app window (starts the server if needed)
#   ./run-jarvis.sh autostart on          start Jarvis and its window when you log in
#   ./run-jarvis.sh --workspace ~/code    work in another folder
#   ./run-jarvis.sh setup-voice           download the voice models once
#
# Creates .venv and installs Jarvis's dependencies the first time.
set -euo pipefail

repo="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
venv="$repo/.venv"

if [[ ! -x "$venv/bin/python" ]]; then
  echo "Creating virtual environment in $venv"
  python3 -m venv "$venv"
fi

if ! "$venv/bin/python" -c "import anthropic, fastapi, uvicorn, PIL, faster_whisper" 2>/dev/null; then
  echo "Installing Jarvis dependencies into $venv"
  "$venv/bin/python" -m pip install -e "$repo[jarvis,voice]"
fi

# Jarvis and FlyCoder live at the repository root; keep it importable from anywhere.
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

# The workspace is --workspace, else the one in Settings, else the folder you ran this from.
exec "$venv/bin/python" -m jarvis "$@"
