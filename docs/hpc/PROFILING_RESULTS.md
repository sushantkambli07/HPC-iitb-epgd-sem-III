# Phase 0 profiling results (baseline code, 25 Nov 2026)

Phase 0 of [HPC_OPTIMIZATION_PLAN.md](HPC_OPTIMIZATION_PLAN.md): **measure and classify** before changing anything.
Code: unmodified baseline (`configs/default.yaml`). Machine: AMD Ryzen AI 5 340 (6 cores / 12 threads, L2 6 MB,
L3 16 MB, 15.3 GB RAM), Windows 11, **power plan "Balanced"**, on AC power.

Raw outputs are in `results/profiles/` (git-ignored). Profiling runs used separate work folders
(`results/profiles/work/`), so `data/processed` was not touched.

> Profiler timings include profiler overhead. They explain *where* time goes. They are **not** benchmark numbers
> (Profilers deck: "common mistakes"; Week 5: never report timings taken under a profiler).

## 1. Tools used and why (Profilers deck: sampling → instrumentation → counters)

| Tool | Type | Overhead | Run | Output file |
|---|---|---|---|---|
| `run.json` stage timers (built in) | timers | ~0 | full `run-all` | `results/runs/<id>/run.json` |
| py-spy 0.4.4 | sampling, 100 Hz (50 Hz for train) | low | `extract` 20 images; full `train` | `extract20.pyspy.{svg,json}`, `train.pyspy.json` |
| cProfile + snakeviz | instrumentation (exact call counts) | high | `extract` 20 images | `extract20.prof`, `extract20_{cumulative,tottime}.txt` |
| line_profiler 5.1 | instrumentation per line | high | descriptors, 10 images | `lines_extract.txt` |
| AMD uProf 6.0 `assess` | hardware counters (IPC, L1 misses, branch misses) | low | `extract` 20 images | `uprof_assess_extract20/report.csv` |
| `machine_roofs.py` (new) | micro-benchmarks | – | STREAM triad + GEMM | `machine_roofs.json` |

**uProf on Windows: a practical gotcha.** `.venv\Scripts\python.exe` is only a *launcher* that starts the real
interpreter as a child process. Pointed at the launcher, uProf's single-application mode samples a waiting process
(30 samples, all in `ntdll`). The fix is to profile the base interpreter with the venv activated through the same
variable the launcher uses:

```bash
export __PYVENV_LAUNCHER__="I:\...\HPC-iitb-epgd-sem-III\.venv\Scripts\python.exe"
AMDuProfCLI collect --config assess -o <outdir> C:\Users\<you>\AppData\Local\Programs\Python\Python313\python.exe -m cricket_detector extract ...
AMDuProfCLI report -i <outdir>
```

Without administrator rights only user-mode samples are collected, which is fine for our code. The report also says
`Virtual Machine: Yes (Hyper-V)`: Windows virtualization-based security is on. Counters still worked.

## 2. Whole pipeline: where the time goes (single run, `run-all`, 509.8 s)

| Group | Wall (s) | Share | CPU/wall | Classification |
|---|---:|---:|---:|---|
| RFE feature selection | 175.7 | 34.5 % | 1.0 | compute-bound, **1 core** |
| Feature extraction (train + test) | 163.3 | 32.0 % | 1.5 | compute-bound, ~1.5 cores (OpenCV threads) |
| CSV text I/O (writes, parse, rewrite) | 121.6 | 23.9 % | 1.0 | I/O, CPU-bound text formatting |
| Model CV + fits | 30.9 | 6.1 % | multi-process | compute, partly parallel |
| Inference, overlays, rest | 18.3 | 3.6 % | 1.0 | small |

Hold-out weighted F1 0.9003 (reference for the correctness gate). Peak RSS 2.85 GB.

## 3. Feature extraction

### 3.1 Sampling (py-spy, 20 images, % of samples)

| Function | Inclusive | Self |
|---|---:|---:|
| `extract_image_features` | 64.7 % | |
| `lbp_features` → `local_binary_pattern` | 20.3 % | 18.1 % |
| CSV writing (`to_csv` → `get_values_for_csv`, `_save_chunk`) | ~19 % | 19.0 % |
| **imports at start-up** (pandas, sklearn, scipy, matplotlib…) | **12.2 %** | |
| `hsv_color_features` | 11.0 % | |
| `hog_features` | 10.4 % | |
| `gabor_features` | 8.5 % | 7.0 % |
| `preprocess` (resize) | 6.1 % | 4.9 % (`zoom`) |

**Finding: start-up imports cost ~1.8 s per process.** Every worker of a `spawn` process pool, and every MPI rank,
pays this again. It is a fixed per-worker overhead: Amdahl's serial term, or the "c(p)" overhead in the Week 5
"Amdahl with overhead" model. Mitigation: a persistent pool, and lazy imports in `pipeline.py`.

### 3.2 Instrumentation (cProfile, 20 images = 1,280 tiles)

| Function | Calls | Self (s) | Note |
|---|---:|---:|---|
| `local_binary_pattern` | 2,560 | 2.06 | 2 scales per tile |
| `ndarray.astype` | **51,411** | **1.53** | **1.47 s of it is pandas CSV formatting** (`get_values_for_csv`); the descriptors' own conversions cost < 0.1 s *(corrected 27 Nov after tracing the callers)* |
| CSV `_save_chunk` | 43 | 1.01 | text formatting |
| `ufunc.reduce` (sum/mean/max…) | 327,812 | 0.85 | many tiny reductions per tile |
| `cv2.filter2D` (Gabor) | 10,240 | 0.76 | 8 filters × 1,280 tiles |
| `zoom_shift` (resize) | 20 | 0.72 | 36 ms per image |
| `hog` + `_hog_normalize_block` | 1,280 + 112,640 | 1.21 | |
| `np.histogram` | 7,680 | 0.42 | |
| `rgb2hsv` | 1,280 | 0.39 | |

### 3.3 Line level (line_profiler, 10 images)

| Descriptor | Hot line | Share of descriptor |
|---|---|---:|
| LBP | `local_binary_pattern(...)` | 85 % |
| HSV | `rgb2hsv(tile_rgb)` | 51 %; 3rd-moment line 19 % |
| Gabor | `cv2.filter2D(...)` | 65 %; mean/std 29 %; **kernel construction only 4.7 %** |
| Edge | `np.histogram(angles)` 30 %, `Canny` 27 %, `arctan2` 19 % | |
| Stats | `np.percentile` ×2 61 %, `np.median` 22 % | |
| Shape | `findContours` 43 % | (shape is ~1 % overall) |
| Per image | `resize` = 97.6 % of `preprocess` | ~10 % of an image's time |

### 3.4 Hardware counters (AMD uProf `assess`, 20 images)

| Module | Share of cycles | IPC | L1D miss % | Branch mispredict % |
|---|---:|---:|---:|---:|
| whole process | 100 % | **2.80** | **2.5** | 0.9 |
| `python313.dll` (interpreter) | 26 % | 2.00 | 2.1 | 1.2 |
| `cv2.pyd` (OpenCV) | 21 % | 2.59 | 4.1 | 0.7 |
| NumPy core | 20 % | 3.11 | 4.0 | 0.8 |
| `_texture` (LBP) | 12 % | **4.30** | **0.06** | 0.3 |
| `_nd_image` (resize) | 4 % | 5.58 | 0.7 | 0.03 |
| `_hoghistogram` (HOG) | 1.5 % | 1.29 | 4.6 | **8.1** |

**Interpretation (roofline / "three ways a machine runs out"):**

* **One extraction worker is compute-bound, not memory-bound.** IPC 2.8 is high and only 2.5 % of loads miss L1.
  The hottest kernel (LBP) runs from L1 at IPC 4.3. Per-tile data (60–180 KB) is served by L1/L2.
* **26 % of cycles are the Python interpreter itself**: the per-tile, per-descriptor Python calls
  (1,280 tiles × 7 descriptors × many small NumPy calls). This is interpretive overhead, not arithmetic.
* HOG's histogram binning is branchy (8 % mispredicts), but it is a small share.

## 4. Training

### 4.1 Stage times (from the profiled run; consistent with §2)

`train.selection` 172 s, `train.cv.SVC-RBF` 13.7 s, `train.fit.SVC-RBF` 9.2 s, `train.cv.RandomForest` 8.1 s,
everything else < 7 s (CSV read 6.3 s). Hold-out F1 0.9003: identical to the baseline run, so training is deterministic.

### 4.2 Sampling (py-spy, % of samples over all processes)

| Function | Share |
|---|---:|
| `_parallel_build_trees` / `BaseDecisionTree._fit` (tree building) | **80.6 %** (self 78 %) |
| └ inside `RFE.fit` (feature selection) | 30.4 % of samples, but 172 of ~215 s **wall** (1 core) |
| `BaseLibSVM._dense_fit` (SVC fits incl. internal calibration CV) | 11.8 % |
| `read_csv` | 0.8 % |
| `f_classif` (SelectKBest) | **0.2 %** |

**Finding:** training time is tree building. In RFE it runs on one core. SelectKBest is negligible, so a distributed
ANOVA (plan item M5) is useful only as a demonstration of the reduction pattern, not for speed.

## 5. Machine roofs (`tools/analysis/machine_roofs.py`)

| Roof | Value |
|---|---|
| Memory bandwidth β (STREAM-style triad, 400 MB arrays) | **39.4 GB/s** best (36.2 median) |
| Peak compute π, float64 GEMM, 1 thread | **62.2 GFLOP/s** |
| Peak compute π, float64 GEMM, all 12 threads | **165.6 GFLOP/s** (only 2.7× one thread) |
| Ridge point I* = π/β | 1.6 FLOP/byte (1 thread), 4.2 FLOP/byte (all threads) |

The all-thread GEMM reaches only 2.7× the single-thread rate on 6 cores / 12 threads. This early evidence of the
SMT limit, the slower Zen 5c cores and the power/thermal budget is exactly what the extraction scaling study must expect.

## 6. What this changes in the plan

| Plan item | Before profiling | After profiling |
|---|---|---|
| S1 (hoist Gabor kernel, uint8, `rgb2hsv`) | 10–20 % of extraction | **< 5 %**: kernel construction is 4.7 % of Gabor (~0.6 % of extraction). The expensive work is inside library kernels. Keep S1 (cheap, clean) but do not expect much |
| S2 (contiguous tiles for cache locality) | moderate gain | **likely small**: L1 miss rate is already 2.5 %. Keep it as a predicted-small, measured-to-confirm experiment |
| P1 (process pool over images) | main lever | **confirmed**: compute-bound and coarse-grained. Watch the 1.8 s per-worker import cost |
| P4 (parallel trees in RFE) | main lever | **confirmed**: 172 s on one core, all tree building |
| S4 (binary storage) | big | **confirmed**: CSV formatting is ~19 % even in a 20-image extraction, 24 % of `run-all` |
| L3-pressure hypothesis (time per image rises with p) | predicted | not visible with 1 worker (expected). Repeat uProf `assess` during the parallel run |
| M5 (Allreduce ANOVA) | speed + demo | demo only (`f_classif` = 0.2 %) |
| New idea | – | lazy imports in `pipeline.py` to cut the ~1.8 s start-up per process/rank |

## 7. Whole `run-all` profile on 40 + 10 images (27 Nov, `profile_run_all.py --name quick --tools all`)

Output: `results/profiles/runall/quick/README.md`. Run total 50.9 s (monitor run), "Balanced" power plan.

| Finding | Number | Meaning |
|---|---|---|
| The machine is mostly idle | **1.41 of 12** logical CPUs busy on average; peak 6.7 | same picture as the full run: serial stages dominate |
| Stage shares on 40 images match the full data | extraction 40 %, RFE 26 %, CSV 23 % | the subset is a valid stand-in for profiling, not for timing |
| Tree building is the top self-time function | `BaseDecisionTree._fit` 16.6 % of samples | P4 |
| CSV formatting is the 2nd and 4th | `get_values_for_csv` 7.6 %, `_save_chunk` 4.9 %; also **`astype` 134,378 calls = 10.8 % of the cProfile time, 98 % of it called from CSV formatting** | S4 |
| **Imports: ≈ 27 % of all sampled CPU time** | inclusive `_find_and_load` 26.8 % over 14 processes (main + joblib/loky workers) | fixed per-process start-up cost; dominates small runs (S5) |
| cProfile can distort | matplotlib text layout: **10.8 %** of cProfile time, **1.1 %** in py-spy, invisible in the stage timers | instrumentation overhead inflates functions with many tiny calls; always confirm cProfile findings with a sampling profiler (Profilers deck, "common mistakes") |

## 8. Next: official benchmark (B0)

Before the measured runs, switch Windows to **"Best performance"** power mode (the profiles above ran on "Balanced"),
close other heavy programs and keep the laptop plugged in. Then run 1 warm-up + 3 measured `run-all` repeats and
report the median and spread per stage.
