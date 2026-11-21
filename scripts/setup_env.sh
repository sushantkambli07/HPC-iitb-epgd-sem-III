#!/usr/bin/env bash
# Create the project virtual environment (Linux / WSL / macOS / cluster login node).
# Usage: scripts/setup_env.sh [python-executable] [--locked]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${1:-python3}"
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
if [[ "${2:-}" == "--locked" ]]; then python -m pip install -r requirements-lock.txt; fi
python -m pip install -e ".[dev]"
python -m pip install -r requirements-hpc.txt || echo "WARN: HPC extras failed (mpi4py needs OpenMPI)"
python -m cricket_detector --version
python tools/system/check_environment.py --skip-mpi || true
echo "Activate with: source .venv/bin/activate"
