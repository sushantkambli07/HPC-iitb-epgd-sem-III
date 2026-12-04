#!/usr/bin/env bash
# Build the C++/OpenMP feature library (Linux / WSL / macOS / cluster).
# Usage: cpp/build.sh            (uses $CXX or g++)
#        cpp/build.sh --gprof    only build the gprof-instrumented profile driver
#                                -> build/profile_driver_gprof (the library is not touched)
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-g++}"
mkdir -p build

if [ "${1:-}" = "--gprof" ]; then
  # -pg: gprof instrumentation. -fno-inline keeps each descriptor visible as its own function
  # (adds overhead, so never use this binary for timings). Separate file name, so neither the
  # library nor the normal profile_driver is ever replaced by an instrumented build.
  "$CXX" -O2 -pg -fno-inline -fno-omit-frame-pointer -std=c++17 -ffp-contract=off -fopenmp -Iinclude \
         tests/profile_driver.cpp src/cricket_features.cpp -o build/profile_driver_gprof
  echo "Built build/profile_driver_gprof (gprof-instrumented, not for timings)"
  exit 0
fi
case "$(uname -s)" in
  Darwin) OUT=build/libcricket_features.dylib; OMP="-Xpreprocessor -fopenmp -lomp" ;;
  *)      OUT=build/libcricket_features.so;    OMP="-fopenmp" ;;
esac
# -ffp-contract=off: no fused multiply-add, keeps results identical to NumPy/OpenCV
"$CXX" -O3 -std=c++17 -ffp-contract=off -fPIC -shared $OMP -Iinclude \
       src/cricket_features.cpp -o "$OUT"
echo "Built $OUT"
