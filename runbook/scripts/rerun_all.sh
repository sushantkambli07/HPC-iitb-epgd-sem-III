#!/usr/bin/env bash
# Rerun the whole project and collect the evidence in one go (Linux / WSL / macOS / cluster).
# Same steps as rerun_all.ps1 - see runbook/03_run_pipeline.md.
#
# Usage: runbook/scripts/rerun_all.sh [--skip-tests] [--skip-smoke] [--skip-full] [--save-reference]
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=.venv/bin/python
[ -x "$PY" ] || PY=.venv/Scripts/python.exe          # Git Bash on Windows
[ -x "$PY" ] || { echo "No .venv found. Run scripts/setup_env.sh first (runbook/01_setup_environment.md)."; exit 1; }

SKIP_TESTS=0; SKIP_SMOKE=0; SKIP_FULL=0; SAVE_REF=0
for arg in "$@"; do
  case "$arg" in
    --skip-tests) SKIP_TESTS=1 ;;
    --skip-smoke) SKIP_SMOKE=1 ;;
    --skip-full)  SKIP_FULL=1 ;;
    --save-reference) SAVE_REF=1 ;;
    *) echo "unknown option: $arg"; exit 2 ;;
  esac
done

SUMMARY=()
step() {  # step "<title>" <command...>
  local title="$1"; shift
  echo; echo "=== $title ==="
  local start=$SECONDS
  "$@"
  local code=$?
  local secs=$((SECONDS - start))
  if [ $code -ne 0 ]; then
    echo "--- $title FAILED (exit $code) after ${secs} s"
    SUMMARY+=("FAIL  $title (${secs} s)"); printf '%s\n' "${SUMMARY[@]}"; exit $code
  fi
  echo "--- $title OK in ${secs} s"; SUMMARY+=("OK    $title (${secs} s)")
}

T0=$SECONDS
step "1. Preflight (information only)" "$PY" runbook/scripts/preflight.py
step "2. Environment check"            "$PY" tools/system/check_environment.py --skip-mpi
step "3. Data freeze (verify-data)"    "$PY" -m cricket_detector verify-data
[ $SKIP_TESTS -eq 1 ] || step "4. Tests (pytest)" "$PY" -m pytest -q
if [ $SKIP_SMOKE -eq 0 ]; then
  step "5a. Smoke run (configs/smoke.yaml)" "$PY" -m cricket_detector run-all -c configs/smoke.yaml
  step "5b. Smoke quality gate"             "$PY" runbook/scripts/check_run.py -c configs/smoke.yaml
fi
if [ $SKIP_FULL -eq 0 ]; then
  step "6a. Full run (configs/default.yaml)" "$PY" -m cricket_detector run-all
  if [ $SAVE_REF -eq 1 ]; then
    step "6b. Full quality gate + save reference" "$PY" runbook/scripts/check_run.py --save-reference
  else
    step "6b. Full quality gate" "$PY" runbook/scripts/check_run.py
  fi
fi
step "7. System info (results/system/)" "$PY" tools/system/collect_system_info.py
if compgen -G "results/runs/*-run-all-*" > /dev/null; then
  step "8. Stage breakdown of the newest full run" "$PY" tools/analysis/stage_breakdown.py --latest run-all --plot
fi

echo; echo "=== Summary ($(( (SECONDS - T0) / 60 )) min) ==="
printf '%s\n' "${SUMMARY[@]}"
echo "Every run is already in final/RESULTS.md; add the machine state to runbook/RESULTS_LOG.md (see runbook/03_run_pipeline.md, section 3.7)."
