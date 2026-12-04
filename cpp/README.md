# cpp/ — C++/OpenMP feature extraction backend

Feature extraction is the largest stage of the pipeline (~40 % of the 17-min baseline run, see
[docs/hpc/BASELINE_RESULTS.md](../docs/hpc/BASELINE_RESULTS.md)). This folder re-implements its hot
descriptors in C++ and runs the 64 tiles of an image in parallel with OpenMP. Training, prediction and
everything else stay in Python/scikit-learn, so model results are unchanged.

```
cpp/
  include/cricket_features.h   C API (ctypes-friendly, no Python/OpenCV dependency)
  src/cricket_features.cpp     hog, lbp, hsv_color, stats, gabor + OpenMP over tiles
  build.bat / build.sh         build -> cpp/build/cricket_features.dll | libcricket_features.so
  CMakeLists.txt               optional CMake build (same flags)
  tests/test_parity.py         C++ vs Python features on real images (exit 0 = parity OK)
  tests/bench_extract.py       Python vs C++ timing at 1..N threads -> results/profiles/
```
Python side: `src/cricket_detector/features/cpp_backend.py` (loader + drop-in `extract_image_features_cpp`)
and `tests/test_cpp_backend.py` (skipped if the library is not built).

## Build and run

**Windows** needs a C++ compiler: *Visual Studio Build Tools* with "Desktop development with C++"
(recommended, same C runtime as Python) or MinGW-w64 `g++` on PATH.

```bat
cpp\build.bat                                   :: -> cpp\build\cricket_features.dll
.conda-env\python.exe cpp\tests\test_parity.py   :: must print PARITY OK
run.bat smoke --cpp                             :: whole pipeline, C++ features (builds if needed)
run.bat full --cpp
```
**Linux / WSL / cluster:** `cpp/build.sh`, then `python cpp/tests/test_parity.py`.

Any pipeline command can switch backend with an override (default stays `python` = Sem-1 baseline):

```bat
cricket-detector run-all -o features.backend=cpp                 :: all cores
cricket-detector extract -o features.backend=cpp -o features.n_threads=4
```

## What is in C++ and why

| Descriptor | Values | Where | Matches Python |
|---|---:|---|---|
| hog (skimage `hog`, L2-Hys) | 3168 | C++ | ≤ 3e-16 (incl. skimage's float32 cell sums) |
| lbp (skimage uniform LBP, 2 scales) | 28 | C++ | bit-identical |
| hsv_color (skimage `rgb2hsv` + NumPy histograms/moments) | 57 | C++ | bit-identical |
| stats (mean/std/median/percentiles) | 7 | C++ | bit-identical |
| gabor (8 kernels, 21×21, mean/std) | 16 | C++, FFT | ≤ 2.6e-9 relative ¹ |
| edge (Canny + Sobel), shape (Otsu + contours) | 9 + 5 | Python/OpenCV | identical (same code) |

To match bit for bit, the C++ copies NumPy's pairwise summation, histogram binning rules, Python-style
modulo and percentile interpolation, and is built with fused multiply-add disabled.
edge and shape are only ~4 % of the tile cost, and porting OpenCV's Canny/contour tracing exactly is
high-risk for little gain, so they stay in OpenCV (Amdahl: they are now the serial part).

¹ OpenCV's `filter2D` itself switches to a DFT for kernels this size, which carries ~3e-9 relative
round-off. The C++ result agrees with an exact direct convolution to 3e-14, so it is the more precise of
the two. The C++ code also uses an FFT: kernel spectra computed once, one forward FFT per tile, and two
real responses packed into each inverse FFT (22.6 → 2.5 ms per tile vs a direct 21×21 convolution).

## Optimisations (v1.1)

Profiling v1.0 per descriptor (1 thread) showed LBP and Gabor at ~75 % of the C++ time. v1.1 reduces
the work per tile; OpenMP over tiles is unchanged, so the gain applies at every thread count.

| Descriptor | Change | Result vs v1.0 |
|---|---|---|
| lbp | `r + rp[i]` depends only on (row, point) and `c + cp[i]` only on (column, point): floor/ceil and interpolation fractions are precomputed once per tile in small tables (same expressions → same doubles). Samples read from a zero-padded copy of the tile, so the inner loop has no bounds checks. | bit-identical, ~2.8× |
| stats | Median, p25, p75, min, max need only 8 ranks: successive `std::nth_element` calls (O(n)) instead of `std::sort` (O(n log n)). Each placed rank holds the same element a full sort would. | bit-identical, ~2.9× |
| gabor | Every FFT pass now transforms along the row index with whole contiguous rows per butterfly (vectorised, no strided column gathers), with a blocked transpose between passes; spectra are kept transposed. Forward pass skips the all-zero columns, inverse pass only transforms the W output columns that are read. Work planes are per-thread (`thread_local`) instead of ~1 MB allocated per tile. | ≤ 1e-14 relative vs v1.0, ~1.8× |

Measured on a Ryzen 5 3500U laptop (4 cores / 8 threads, MSVC 19.52 `/O2 /openmp /fp:precise`), 6 train
images, C++ part only (`cf_extract_image`), v1.0 and v1.1 interleaved, median of 5:

| Threads | v1.0 ms / image | v1.1 ms / image | Speed-up |
|---:|---:|---:|---:|
| 1 | 858 | 468 | 1.84× |
| 2 | 568 | 345 | 1.65× |
| 4 | 448 | 261 | 1.72× |
| 8 | 376 | 202 | 1.86× |

`test_parity.py` (train and test split) and the full pytest suite (36 tests) pass with v1.1. The serial
Python parts are now the larger share per image (resize + gray ~250 ms, edge + shape ~160 ms), so they are
the next target (Amdahl).

## Profiling the C++ code

py-spy only follows Python threads and the compiler inlines the descriptors, so for the C++ internals use a
native profiler on the standalone driver (`tests/profile_driver.cpp`, real images, no Python):

**gprof, one command (opt-in flag).** Nothing is built with `-pg` unless you ask for it: the instrumented
binary is a separate file (`cpp/build/profile_driver_gprof[.exe]`), so the DLL/`.so` that Python loads
and the normal `profile_driver` are never replaced. gprof cannot profile a library loaded by Python, so
this profiles the standalone driver on real images, with 1 thread (gprof only samples the main thread).

```bat
run.bat smoke --cpp --gprof          :: pipeline as usual, then -> results\smoke_cpp\profiles\gprof\gprof_cpp.txt
cpp\gprof.bat [out_dir] [images=4] [repeats=3]   :: just the profile (Windows, MinGW g++ + gprof on PATH)
cpp\build.bat --gprof                :: just build cpp\build\profile_driver_gprof.exe
```
```bash
cpp/gprof.sh [out_dir] [images=4] [repeats=3]    # Linux / WSL / MSYS2 -> results/profiles/gprof/gprof_cpp.txt
cpp/build.sh --gprof                             # just build cpp/build/profile_driver_gprof
```
`-fno-inline` keeps each descriptor visible in the report but adds overhead, so use the gprof report for
the *share* of time per function, never for timings.

Manual steps (same thing by hand):

```bash
python cpp/tests/dump_images.py --images 4                  # -> cpp/build/profile_input/
# gprof (instrumentation; main thread only -> run with 1 thread; -fno-inline adds ~10x overhead)
g++ -O2 -pg -fno-inline -fopenmp -std=c++17 -Icpp/include cpp/tests/profile_driver.cpp \
    cpp/src/cricket_features.cpp -o cpp/build/profile_driver
cpp/build/profile_driver cpp/build/profile_input 3 1 && gprof -b cpp/build/profile_driver gmon.out
# perf (sampling + hardware counters, Linux/WSL)
perf record -g cpp/build/profile_driver_fast cpp/build/profile_input 3 4 && perf report
```
On Windows, Intel VTune (free) can profile `profile_driver.exe` directly: *Hotspots* for functions,
*Threading* for OpenMP balance, *Microarchitecture Exploration* for cache/vectorisation. Build with `/Zi`
so it shows function names.

Whole-pipeline view (Python + C++ together):
`py-spy record --native --format raw -o x.raw -- python -m cricket_detector extract -o features.backend=cpp ...`
then `python tools/profiling/pyspy_summary.py x.raw`.

## Verified results (dev sandbox: 2 cores, Linux, g++ 11)

* `cpp/tests/test_parity.py`: **PARITY OK** on train and test images.
* Smoke pipeline (60 train / 6 test images) with `features.backend=cpp`: all 4,224 tiles match the Python
  feature tables (non-gabor ≤ 1e-15, gabor ≤ 2.6e-9 relative); **CV F1, hold-out F1/accuracy and the
  submission grid `group_03_output.csv` are identical (byte-for-byte) to the Python run.**
* pytest: 30 existing + 6 C++ backend tests pass.

| Backend | Threads | Descriptors ms / image | Speed-up |
|---|---:|---:|---:|
| Python baseline | 1 | 982 | 1.0× |
| C++ / OpenMP | 1 | 460 | 2.1× |
| C++ / OpenMP | 2 | 291 | 3.4× |

Smoke `extract.train` (60 images): 87.5 s → 38.1 s. Re-run `cpp/tests/bench_extract.py` on your laptop
(more cores) for the numbers you report; pre-processing (decode + resize, ~150 ms/image) is still Python
and is the next candidate (or run several images in parallel with MPI / a process pool).
