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
