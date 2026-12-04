#!/usr/bin/env bash
# Start the presenter app (Linux / macOS / WSL).  Usage:  ./presenter/run.sh [port]
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$APP")"
PORT="${1:-8501}"
PY="$REPO/.venv/bin/python"
[ -x "$PY" ] || PY="$REPO/.venv/Scripts/python.exe"   # Git Bash on Windows
if [ ! -x "$PY" ]; then
  echo "Project venv not found. Run scripts/setup_env.sh first (see presenter/README.md)." >&2
  exit 1
fi
"$PY" -c "import streamlit, plotly" 2>/dev/null || "$PY" -m pip install -r "$APP/requirements.txt"
# Streamlit reads .streamlit/config.toml from the current folder, so start it from presenter/.
cd "$APP"
echo "Presenter app: http://localhost:$PORT   (Ctrl+C to stop)"
exec "$PY" -m streamlit run app.py --server.port "$PORT"
