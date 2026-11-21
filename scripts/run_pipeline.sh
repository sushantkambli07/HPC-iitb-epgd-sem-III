#!/usr/bin/env bash
# Run the end-to-end pipeline (Linux / WSL / cluster).
# Usage: scripts/run_pipeline.sh [config] [stages]
#   scripts/run_pipeline.sh configs/smoke.yaml
#   scripts/run_pipeline.sh configs/default.yaml extract,label,train
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/default.yaml}"
STAGES="${2:-extract,label,train,predict,mark}"
# shellcheck disable=SC1091
source .venv/bin/activate
python -m cricket_detector verify-data -c "$CONFIG"
python -m cricket_detector run-all -c "$CONFIG" --stages "$STAGES"
