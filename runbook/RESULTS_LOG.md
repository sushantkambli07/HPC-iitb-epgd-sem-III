# Results log

The record of every rerun and HPC experiment, newest first. One row per experiment in the tracker, then
a short entry per rerun. Times are wall-clock seconds. *Indicative* means a single run or an uncontrolled machine
state (see [step 4.1](04_measure_baseline.md#41-put-the-machine-in-benchmark-condition)). Only *controlled* numbers
(1 warm-up + 3 repeats, median, `preflight.py` clean) go into the report.

**Since 27 Nov 2026 the numbers of every run are recorded automatically** in [`final/RESULTS.md`](../final/RESULTS.md)
(rebuilt after each run from `final/run_history.jsonl`), with the dataset (`--default` / `--augmented`), the image count
and the profiler. This log keeps what a run record cannot know: the purpose of a run, the machine state, and the
experiment decisions.

## Experiment tracker

| Date | ID | Change | Stage | T_ref (s) | T_new (s) | Speedup | F1 | Gate | Status | Notes |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| 2026-11-28 | opt-all | `augmented_optimised.yaml`: C++/OpenMP extraction (10 threads) + `.npz` + prefetch 2 + RFE on all cores | TOTAL | 14,862.4 | 7,557.0 | 1.97× | 0.9692 | PASS (CV and hold-out identical; 8 of 182,912 tiles differ) | indicative (both under VTune, 1 run each) | all augmented images; entry below |
| 2026-11-28 | opt-all | C++/OpenMP + prefetch (same run) | extract (train + test) | 2,897.8 | 492.6 | 5.88× | | | indicative | CPU time per image 1.27 → 1.45 s |
| 2026-11-28 | opt-all | `.npz` instead of CSV (same run) | file write / read | 1,636.8 | 41.8 | 39× | | | indicative | E1b with `features.storage: npz` |
| 2026-11-28 | opt-all | RFE forest on all cores (same run) | train.selection | 3,629.5 | 692.7 | 5.24× | | | indicative | E3a with `rfe_n_jobs: -1` |
| 2026-11-22 | rerun | none (full rerun of v1.0) | TOTAL | 1,010.4 | 1,183.9 | – | 0.9014 | PASS (bit-identical) | indicative | 0.85× = machine state, not code; see entry below |
| 2026-11-21 | E0 (pre) | baseline v1.0 | TOTAL | – | 1,010.4 | – | 0.9014 | – | indicative | single run, [BASELINE_RESULTS.md](../docs/hpc/BASELINE_RESULTS.md) |
| | E0 | baseline, 1 warm-up + 3 repeats | TOTAL | | | | | | **to do** | step 4 |
| | E3a | `rfe_n_jobs` 1→12 | train.selection | | | | | | to do | step 6.2 |
| | E3b | SVC `cache_size` 200→2000 | train.cv.SVC-RBF | | | | | | to do | |
| | E3c-cost | `probability` true/false | train.cv.SVC-RBF | | | | | | to do | |
| | E3d | `OMP_NUM_THREADS` 1→12 | TOTAL (train) | | | | | | to do | |
| | E4 | cv_n_jobs × rf n_jobs | train.cv.RandomForest | | | | | | to do | |
| | E1c | descriptor loop-invariant hoisting | extract.train | | | | | | needs code | step 6.3 |
| | E1a | float32 feature matrix | extract/label/train | | | | | | code ready (28 Nov), to measure | `-o storage.dtype=float32` |
| | E1b | `.npy` storage instead of CSV | *.write / *.read | | | | | | code ready (28 Nov), to measure | `-o storage.format=npy`; both: `-c configs/experiments/e1_npy_float32.yaml` |
| | E2 | process-pool extraction | extract.train | | | | | | needs code | |
| | E7 | strong / weak scaling | extract.train | | | | | | needs E2 | |
| | E6a/E6b | MPI extraction / HP search | | | | | | | needs code + MS-MPI | |
| | E5 | best configuration end to end | TOTAL | | | | | | after the above | step 6.7 |

## 2026-11-28: VTune hotspots on all augmented images: Python vs C++/OpenMP

**Purpose:** profile the full augmented workload (2,282 train + 576 test images) before and after the optimisations merged from
`27-11-2026-Swapnil` (C++/OpenMP extraction, `.npz` feature tables, prefetch), with the RFE forest on all cores, and check that the
results stay the same.

**Setup:** VTune 2026.7, Hotspots with software sampling (`-knob sampling-mode=sw`), Memory Integrity **on**. Both runs carry
`--profiler vtune`, so their times include the profiler's overhead and are *indicative* (one run each). The optimised run used
commit 54f91e7 plus the uncommitted fixes to the merge (the `dtype` fix and others). Its machine state was not recorded: there is no `preflight.txt`
in its session folder.

| | Python | Optimised |
|---|---|---|
| Command | `run-all --augmented --img all --profiler vtune` | `run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtune` |
| Run | `20261128-122021-run-all-fd91de` | `20261128-193125-run-all-318c09` |
| VTune result | `results/profiling/20261128-1217-base/08_vtune/hs_aug_all` | `results/profiling/20261128-1913-base/08_vtune/hs_aug_cpp_opt_all` |
| Exports (next to the result) | `hs_aug_all_summary.txt`, `_modules.csv`, `_functions.csv`, `_threads.csv`, `_processes.csv`, `_thread_module.csv` | the same with `hs_aug_cpp_opt_all` |
| Time covered by the profile | first 1,866 s: about ¾ of `extract.train` | first 1,244 s: extract, label, RFE, sampling / scaling / PCA |

**Both profiles stopped early.** VTune's default `-data-limit` of 1,000 MB was reached (logged in `log/perfrun-*.log`). The
pipelines ran to the end, so the stage times are complete, but **neither profile contains the SVC or the predict stages**.
How to profile those: [step 5a.4](05a_vtune.md#profile-the-stages-the-full-run-missed).

### Stage times (`run.json`)

| Part of the pipeline | Python (s) | Optimised (s) | Speedup | What changed |
|---|---:|---:|---:|---|
| Feature extraction (train + test) | 2,897.8 | 492.6 | 5.88× | C++/OpenMP on 10 threads, prefetch 2 |
| Feature file write / read | 1,636.8 | 41.8 | 39× | `.npz` instead of CSV |
| Feature selection (RFE) | 3,629.5 | 692.7 | 5.24× | RFE forest on all cores |
| Model CV + fits | 5,634.8 | 5,209.3 | 1.08× | nothing |
| Predict, evaluate, mark | 1,014.2 | 1,077.9 | 0.94× | nothing |
| Other | 46.4 | 40.9 | | |
| **Total** | **14,862.4** | **7,557.0** | **1.97×** | |

* **Noise:** the unchanged stages moved by up to about 20 % between the two runs (`train.cv.SVC-RBF` 3,530 → 3,092 s,
  `predict.train.infer` 770 → 873 s, `predict.test.infer` 193 → 156 s). The 5–39× speedups are far outside that. The exact total
  speedup needs controlled runs without the profiler.
* **Amdahl:** the three optimised parts were 55 % of the Python run. Even at zero time for them, the run could not go below 6,695 s
  (2.22×). In the optimised run, model CV + fits + prediction are **83 %**, and the SVC alone (CV 3,092 s + fit 2,002 s) is 67 %.
* **Throughput:** `extract.train` 0.98 → 5.94 images/s, `extract.test` 1.01 → 5.32 images/s. The main thread waited for
  prefetched images for only 17.5 s (train) and 7.2 s (test).
* **CPU time per image went up**, from 1.27 s to 1.45 s (`extract.train` CPU 2,898.5 → 3,308.2 s): faster, but not cheaper. See below.
* **Peak memory:** 9.9 → 10.6 GB (in feature selection). **Feature files:** CSV 18.4 GB → `.npz` 8.3 GB.

### Where the CPU time goes (VTune)

**Python run, first 1,866 s:** 2,158 s of CPU time, 1.16 CPUs busy on average. The main thread does all the work (1,746 s):
NumPy 412 s (24 %), scikit-image `_texture` (LBP, GLCM) 338 s (19 %), the interpreter `python313.dll` 242 s (14 %), OpenCV 227 s
(13 %; Gabor `filter2D` 205 s), `ucrtbase.dll` 182 s (10 %), scipy.ndimage 176 s (10 %, scikit-image's anti-aliased
`resize`), HOG 39 s (2 %). The other 410 s (19 %) is **OpenCV's thread pool spinning**: 11 threads, 1 s of work between them.

**Optimised run, first 1,244 s:** 10,218 s of CPU time, 8.2 CPUs busy on average; spin 1,739 s (17 %).

* The RFE forests are 58 % of it (5,938 s in scikit-learn's `_sorting`, `_criterion`, `_partitioner`, `_splitter`; the top function
  sorts feature values at each split node). It runs on 199 joblib threads.
* Extraction, about 4,150 s of CPU time for 2,858 images, by thread:

  | Where | CPU (s) | Share |
  |---|---:|---:|
  | C++ descriptors (`cricket_features.dll`, mostly the 9 OpenMP workers) | 1,329 | 32 % |
  | OpenCV's thread pool: 12 threads spinning, 22 s of work | 922 | 22 % |
  | OpenMP workers spin-waiting (`ntdll.dll`, 38 % of their CPU time) | 800 | 19 % |
  | 4 prefetch threads: decode (PIL) and anti-aliased resize (scipy.ndimage 598 s) | 755 | 18 % |
  | Main thread except `cricket_features.dll` (whole profile): edge and shape descriptors per tile in Python + OpenCV, matrix assembly | 347 | 8 % |

* The 9 OpenMP workers get almost equal CPU time (214–242 s), so the tiles are balanced among them. Their spin comes from waiting
  for the main thread. The C++ library computes every descriptor except edge and shape (14 of the 3,290 features). Those two still run in
  Python, one tile at a time, on the main thread (`cv2.Canny`, `Sobel`, `threshold`, `findContours`: 2 Sobel calls per tile, 365,824 in all).
* `python313.dll` falls to 61 s (0.6 % of CPU time).

### Results check

* Same 250 selected features, the same CV F1 (RandomForest 0.9237, SVC-RBF 0.9624), the same hold-out F1 (0.9692) and the same
  classification report, to every printed digit.
* **Not bit-identical.** The C++ features match the Python ones to rtol 1e-9 (1e-8 for Gabor; `cpp/tests/test_parity.py`), and the
  fitted scaler and PCA differ by about 1e-9 relative. On these inputs libsvm converges to a slightly different SVC: 19,356
  support vectors instead of 19,359, and class probabilities that differ by at most 0.0022 (median 1e-6).
* **8 of 182,912 tiles (0.004 %) change label** in `group_03_output.csv` (4 train, 4 test). 3 sit on the margin rule's threshold
  (margin 0.4502 → 0.4498, 0.4500 → 0.4496, 0.4507 → 0.4499), and 5 on the SVC's own decision boundary.
  In-sample weighted F1: 0.97021086 → 0.97021070. **Gate: PASS.**
* So: compare optimised runs with each other bit for bit, and with the Python baseline through the F1 gate.

### What to change next (not done yet)

| Change | Expected effect | Results |
|---|---|---|
| `cv2.setNumThreads(0)` in the extraction path | removes the idle OpenCV pool: 922 s of spinning CPU time (Python: 410 s) | should be identical; check with the parity test |
| Edge and shape descriptors in C++, inside the OpenMP region | removes the serial step that keeps the 9 workers waiting (800 s spin) | within the parity tolerance |
| E3c: SVC `probability=False` during CV, `True` only for the final fit | SVC CV about 3,500 → 850 s (estimate) | identical CV scores and model |
| Parallel, chunked inference in `Predictor` | predict infer about 1,030 → 100–150 s on 10 cores (estimate) | identical |
| Final SVC fit alongside its CV folds, and fit only the winning model | hides the 2,000 s single-threaded fit behind the CV | identical |
| Profile `train` and `predict` on their own with `-data-limit=0` | the SVC and inference hotspots this profile misses | – |

**Next:** the identical-result changes above, then controlled runs without the profiler (E0 against E5, step 4).

## 2026-11-27/28: `--augmented --img all` failed twice: disk full

| Run | Command | Result |
|---|---|---|
| `20261127-193120-run-all-cd2837` | `run-all --augmented --img all --profiler vtune` | failed after 3,406 s in `label.write`: `No space left on device` |
| `20261127-233133-run-all-43f873` | `run-all --augmented --img all` | failed after 2,446 s in `extract.train.write`, same error (the 8.5 GB file of the first attempt was still on disk) |

**Cause:** CSV text takes 3.74 MB per image. The full set needs about 19.3 GB of feature files, and only 1.9 GB was free.
**Actions (28 Nov):** freed 15 GB (failed-run outputs, the partial VTune result, the pip cache; 16 GB free afterwards). Implemented
E1a + E1b (`configs/experiments/e1_npy_float32.yaml`), which should need about 2.4 GB for the full set. Not measured yet.
Learnings: [final/RESULTS.md](../final/RESULTS.md) section 6; hardware: [final/HARDWARE.md](../final/HARDWARE.md).

## 2026-11-22: full rerun of the project (v1.0, branch `sushant`)

**Purpose:** confirm the project reruns end to end from the current branch, and that results reproduce the 21 Nov baseline.

**Machine:** Intel Core i7-1355U (10 cores = 2 P + 8 E, 12 threads), 15.7 GB RAM, Windows 11, Python 3.13.5,
`requirements-lock.txt` versions (numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, OpenCV 5.1.0).

**Machine state: loaded, so the times are indicative only.** Plugged in, but IDEs, browsers and other apps were open,
with **2.6 to 3.5 GB of RAM free** (below the 5 GB guideline) and the pagefile in use. `preflight.py` reported 3 WARN.

| Step | Command | Result |
|---|---|---|
| Environment | `python tools/system/check_environment.py` | 23 checks, **0 FAIL**, 2 WARN (MS-MPI not installed, which is expected until E6) |
| Data freeze | `cricket-detector verify-data` | **Dataset matches the manifest** (326 train + 64 test images) |
| Tests | `python -m pytest -q` | **30 passed**, 4 known `FutureWarning`s, 33.5 s |
| Smoke run | `cricket-detector run-all -c configs/smoke.yaml` | success, **163.5 s** (21 Nov: 84.8 s); hold-out F1 **0.8651806759603959**, identical to 21 Nov |
| Full run | `cricket-detector run-all` | success, **1,183.9 s (19.7 min)**, 21 Nov: 1,010.4 s. Hold-out F1 **0.9014058134159993**, identical. Run id `20261122-192637-run-all-a4fdab` |

### Full run: stage times vs the 21 Nov baseline

Grouped view (Amdahl input):

| Group | 21 Nov (s) | Share | 22 Nov (s) | Share | 22 Nov / 21 Nov |
|---|---:|---:|---:|---:|---:|
| Feature extraction (train + test) | 403.4 | 39.9 % | 502.9 | 42.5 % | 1.25 |
| RFE feature selection | 257.6 | 25.5 % | 295.3 | 24.9 % | 1.15 |
| CSV text I/O (writes + parses) | 238.8 | 23.6 % | 263.4 | 22.2 % | 1.10 |
| Model CV + fits | 73.6 | 7.3 % | 80.7 | 6.8 % | 1.10 |
| Prediction, evaluation, overlays, misc | 36.9 | 3.7 % | 41.6 | 3.5 % | 1.13 |
| **Total** | **1,010.4** | | **1,183.9** | | **1.17** |

Slowest stages of the 22 Nov run (`python runbook/scripts/check_run.py`):

| Stage | Wall (s) | Share | CPU/wall | 21 Nov (s) |
|---|---:|---:|---:|---:|
| `extract.train` | 413.7 | 34.9 % | 1.18 | 317.6 |
| `train.selection` | 295.3 | 24.9 % | 0.98 | 257.6 |
| `extract.train.write` | 110.9 | 9.4 % | 0.95 | 91.0 |
| `label.write` | 96.5 | 8.2 % | 0.97 | 85.8 |
| `extract.test` | 89.2 | 7.5 % | 1.19 | 85.8 |
| `train.cv.SVC-RBF` | 48.2 | 4.1 % | worker processes | 44.3 |
| `predict.train.infer` | 23.1 | 2.0 % | 0.98 | 23.6 |
| `extract.test.write` | 18.6 | 1.6 % | 0.98 | 16.0 |

Full per-stage comparison: `python tools/analysis/stage_breakdown.py results/runs/20261121-133522-run-all-06eca4/run.json results/runs/20261122-192637-run-all-a4fdab/run.json`

### Findings

1. **The project reproduces bit for bit.** `results/group_03_output.csv` is byte-identical to the 21 Nov file,
   `features_test.csv` has the same SHA-256, and the CV scores, hold-out metrics and classification report are identical.
   The smoke run also reproduced its F1 exactly. The pipeline is deterministic, so any F1 change in a later experiment comes from the change.
2. **The run took 17 % longer (1,183.9 s vs 1,010.4 s) because of the machine state, not the code.** The slowdown is largest in
   the serial compute stages (extraction 1.25×; throughput fell from 0.95 img/s after 60 images to 0.80 img/s at 320 images) and smaller in
   the text-I/O stages (1.10×). That fits a CPU with less clock budget per core: background apps took 20–30 % of the CPU, and only 2.6–3.5 GB of RAM was free.
   The laptop also seems to have been **unplugged during the run**: `preflight.py` showed *plugged in, 87 %* at about 19:30 and *on battery,
   76 %* at about 19:52. This is exactly why step 4 requires a controlled E0.
3. **The bottleneck profile is unchanged.** Extraction, RFE and CSV I/O are still 90 % of the run, and each is serial (CPU/wall ≈ 1.0).
   Amdahl ceilings from this run: extraction only f = 0.425, ceiling **1.74×**; extraction + RFE f = 0.674, ceiling **3.07×**
   (21 Nov: 1.66× / 2.89×). Same conclusion: remove the CSV I/O and parallelise RFE as well as extraction.
4. **Peak RSS read 2,844 MB (21 Nov: 3,216 MB).** On Windows, RSS is the working set, which the OS trims when RAM is scarce.
   Treat the memory numbers from a loaded machine as a lower bound.
5. **Threads:** OpenBLAS and OpenMP pools at 12 threads, and no thread environment variables set (recorded in `run.json`).
6. **Tooling fixed or verified during the rerun:**
   * `tools/profiling/profile_pyspy.ps1` failed for one-word commands such as the documented `-CliArgs "train"`. PowerShell splatted the
     string character by character (`t r a i n`). It also aborted on Python's stderr log lines when its output was captured. Both are fixed,
     and it now prefers the venv interpreter. py-spy itself works without Administrator rights on this laptop.
   * The profiling examples that run `extract ... -o data.train_subset=20` under the default config **overwrite the full
     `features_train.csv`**. The runbook profiles `extract`/`label` with `-c configs/smoke.yaml` instead ([step 5.2](05_profiling.md#52-do-not-overwrite-the-baseline-outputs)).
   * Checked on tiny inputs: `descriptor_benchmark.py`, `profile_cprofile.py`, `profile_lines.py`, `profile_memory.py`,
     `resource_monitor.py`, py-spy, `run_benchmark.py` (incl. `--dry-run` of E0/E3a/E4), `scaling_analysis.py`, `amdahl_calculator.py`,
     and the runbook's own scripts (`rerun_all.ps1` / `.sh` fast path, `preflight.py`, `check_run.py`, `perf_compare.py`).

**Next:** controlled E0 (step 4) on a quiet, plugged-in machine, then the profiling memo (step 5).
