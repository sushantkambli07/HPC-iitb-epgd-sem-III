#!/usr/bin/env bash
# Build the C++/OpenMP feature library (Linux / WSL / macOS / cluster).
# Usage: cpp/build.sh            (uses $CXX or g++)
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-g++}"
mkdir -p build
case "$(uname -s)" in
  Darwin) OUT=build/libcricket_features.dylib; OMP="-Xpreprocessor -fopenmp -lomp" ;;
  *)      OUT=build/libcricket_features.so;    OMP="-fopenmp" ;;
esac
# -ffp-contract=off: no fused multiply-add, keeps results identical to NumPy/OpenCV
"$CXX" -O3 -std=c++17 -ffp-contract=off -fPIC -shared $OMP -Iinclude \
       src/cricket_features.cpp -o "$OUT"
echo "Built $OUT"
