#!/usr/bin/env bash
# gprof profile of the C++ feature code (Linux / WSL / MSYS2 / cluster). Opt-in only: nothing else
# in the project builds or runs with -pg.
#
# Usage: cpp/gprof.sh [out_dir=results/profiles/gprof] [images=4] [repeats=3]
#
# gprof cannot profile a shared library loaded by Python, so this uses the standalone driver
# (tests/profile_driver.cpp) on real pre-processed images. 1 thread: gprof only samples the
# main thread. Output: <out_dir>/gprof_cpp.txt (flat profile + call graph) and gmon.out.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/results/profiles/gprof}"
IMAGES="${2:-4}"
REPEATS="${3:-3}"
PY="${PY:-python}"
INPUT="$ROOT/cpp/build/profile_input_gprof"

command -v gprof >/dev/null || { echo "[gprof] gprof not found (install binutils)"; exit 1; }
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

echo "[gprof] Dumping $IMAGES pre-processed image(s) -> $INPUT"
"$PY" "$ROOT/cpp/tests/dump_images.py" --images "$IMAGES" --out "$INPUT"

"$ROOT/cpp/build.sh" --gprof

echo "[gprof] Running instrumented driver: $IMAGES image(s) x $REPEATS repeats, 1 thread"
rm -f "$OUT/gmon.out"
(cd "$OUT" && "$ROOT/cpp/build/profile_driver_gprof" "$INPUT" "$REPEATS" 1)
gprof -b "$ROOT/cpp/build/profile_driver_gprof" "$OUT/gmon.out" > "$OUT/gprof_cpp.txt"
echo "[gprof] Report: $OUT/gprof_cpp.txt"
head -n 25 "$OUT/gprof_cpp.txt"
