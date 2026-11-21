#!/usr/bin/env bash
# Sampling profile of a cricket-detector command with py-spy (Linux / WSL / macOS).
# Usage: tools/profiling/profile_pyspy.sh <name> <cricket-detector args...>
#   tools/profiling/profile_pyspy.sh extract20 extract --split train -o data.train_subset=20
# Linux may need: sudo sysctl kernel.yama.ptrace_scope=0  (or run with sudo)
set -euo pipefail
name="${1:?name required}"; shift
out_dir="${OUT_DIR:-results/profiles}"
mkdir -p "$out_dir"
command -v py-spy >/dev/null || { echo "pip install -r requirements-hpc.txt"; exit 1; }
py-spy record --rate "${RATE:-100}" --subprocesses --format flamegraph \
  --output "$out_dir/$name.pyspy.svg" -- python -m cricket_detector "$@"
echo "Flame graph: $out_dir/$name.pyspy.svg"
