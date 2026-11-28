# Results and learnings: every run of the cricket detector

> Rebuilt automatically at the end of every recorded `cricket-detector` run, and by `cricket-detector report`, from [`run_history.jsonl`](run_history.jsonl) (one line per run). Only section 6, **Learnings**, is written by hand. It is kept when the document is rebuilt, and everything else is overwritten.

**Last update:** 2026-11-29 00:58 · **Runs recorded:** 44 (20 × `run-all`) · **Newest:** `20261129-000422-run-all-928c00` (success)

**Machine:** 10 cores / 12 threads, 15.7 GB RAM, Python 3.13.5 · what the hardware means for these numbers: [HARDWARE.md](HARDWARE.md)

Sections: 1 Headline · 2 How the cost grows with the data · 3 Where the time goes · 4 Profiled runs · 5 Observations computed from the runs · 6 Learnings · 7 Run history

## 1. Headline: one row per dataset and size

Complete pipeline runs (`run-all`, all five stages) that succeeded without a profiler. The median is over every such run of the same dataset, size and settings. Single runs vary with the machine state, so compare medians.

| Dataset | Settings | Images (train + test) | Runs | Median time (s) | Fastest (s) | Per image (s) | Hold-out F1 | Best model | Peak memory (MB) | Newest run |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| **default** | default | 326 + 64 | 9 | 706.6 | 608.2 | 1.81 | 0.9014 | SVC-RBF | 3,254 | `20261127-012827-run-all-a42c14` |
| **default** | smoke | 60 + 6 | 2 | 124.2 | 84.8 | 1.88 | 0.8652 | SVC-RBF | 852 | `20261122-192330-run-all-f8b5ba` |

## 2. How the cost grows with the data

Median seconds per part of the pipeline, same runs as section 1. Feature extraction and the feature files grow with the number of images, feature selection and model fitting with the number of training tiles (64 per image).

| Dataset | Settings | Images | Feature extraction | File write / read | Feature selection | Model CV + fits | Predict, evaluate, mark | Other | Total | Extraction per image (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | default | 326 + 64 | 247.3 | 142.3 | 220.8 | 65.8 | 25.3 | 1.8 | 706.6 | 0.634 |
| default | smoke | 60 + 6 | 66.4 | 35.4 | 8.6 | 11.0 | 2.1 | 0.7 | 124.2 | 1.005 |

_Scaling needs at least two sizes, for example `--augmented --img 500` and `--img 1000`._

## 3. Where the time goes (newest complete run of each dataset)

### default, 326 + 64 images: run `20261127-012827-run-all-a42c14`, 679.2 s

Share of the time: feature extraction 36.4 %, feature selection 28.0 %, file write / read 19.4 %, model cv + fits 12.2 %, predict, evaluate, mark 3.6 %, other 0.3 %.

| Stage | Wall (s) | Share | CPU/wall | Reading |
|---|---:|---:|---:|---|
| `extract.train` | 205.9 | 30.3 % | 1.35 | one core busy (serial) |
| `train.selection` | 190.1 | 28.0 % | 1.03 | one core busy (serial) |
| `extract.train.write` | 53.6 | 7.9 % | 1.06 | one core busy (serial) |
| `label.write` | 52.7 | 7.8 % | 1.06 | one core busy (serial) |
| `extract.test` | 41.3 | 6.1 % | 1.39 | one core busy (serial) |
| `train.cv.SVC-RBF` | 38.8 | 5.7 % | 0.09 | waiting, or work in worker processes |
| `train.cv.RandomForest` | 30.4 | 4.5 % | 0.14 | waiting, or work in worker processes |
| `predict.train.infer` | 15.1 | 2.2 % | 1.05 | one core busy (serial) |
| `train.fit.SVC-RBF` | 11.4 | 1.7 % | 1.07 | one core busy (serial) |
| `extract.test.write` | 10.1 | 1.5 % | 1.07 | one core busy (serial) |

### augmented, 2,282 + 576 images (augmented_optimised): run `20261129-000422-run-all-928c00`, 3,235.6 s, under **vtune**

Share of the time: model cv + fits 51.1 %, feature selection 21.5 %, feature extraction 14.2 %, predict, evaluate, mark 10.2 %, file write / read 1.7 %, other 1.2 %.

| Stage | Wall (s) | Share | CPU/wall | Reading |
|---|---:|---:|---:|---|
| `train.models` | 1,652.4 | 51.1 % | 0.01 | waiting, or work in worker processes |
| `train.selection` | 695.3 | 21.5 % | 8.92 | multi-threaded native code |
| `extract.train` | 355.5 | 11.0 % | 8.92 | multi-threaded native code |
| `predict.train.infer` | 257.7 | 8.0 % | 0.02 | waiting, or work in worker processes |
| `extract.test` | 104.4 | 3.2 % | 8.03 | multi-threaded native code |
| `predict.test.infer` | 59.4 | 1.8 % | 0.03 | waiting, or work in worker processes |
| `train.evaluate` | 28.2 | 0.9 % | 0.02 | waiting, or work in worker processes |
| `label.write` | 16.0 | 0.5 % | 0.87 | one core busy (serial) |
| `mark.test` | 12.7 | 0.4 % | 0.18 | waiting, or work in worker processes |
| `train.sampling` | 7.4 | 0.2 % | 7.90 | multi-threaded native code |

## 4. Profiled runs

Profiler times are **not** benchmark times. *Overhead* is the profiled time divided by the median time of successful runs without a profiler that had the same command, stages, dataset, image counts and settings.

| Started | Profiler | Command | Dataset | Images | Status | Wall (s) | Same workload, no profiler (s) | Overhead | Run |
|---|---|---|---|---|---|---:|---:|---:|---|
| 2026-11-29 00:04 | **vtune** | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | success | 3,235.6 | – | – | [`20261129-000422-run-all-928c00`](../results/augmented_optimised/augmented_all/runs/20261129-000422-run-all-928c00/summary.md) |
| 2026-11-28 19:31 | **vtune** | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | success | 7,557.0 | – | – | [`20261128-193125-run-all-318c09`](../results/augmented_optimised/augmented_all/runs/20261128-193125-run-all-318c09/summary.md) |
| 2026-11-28 19:18 | **vtune** | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | failed | 0.2 | – | – | [`20261128-191847-run-all-1b2258`](../results/augmented_optimised/augmented_all/runs/20261128-191847-run-all-1b2258/summary.md) |
| 2026-11-28 19:15 | **vtune** | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | failed | 0.0 | – | – | [`20261128-191523-run-all-32ce31`](../results/augmented_optimised/augmented_all/runs/20261128-191523-run-all-32ce31/summary.md) |
| 2026-11-28 12:20 | **vtune** | `cricket-detector run-all --augmented --img all --profiler vtune` | augmented | 2,282 + 576 | success | 14,862.4 | – | – | [`20261128-122021-run-all-fd91de`](../results/augmented_all/runs/20261128-122021-run-all-fd91de/summary.md) |
| 2026-11-27 19:31 | **vtune** | `cricket-detector run-all --augmented --img all --profiler vtune` | augmented | 2,282 + 576 | failed | 3,406.4 | – | – | [`20261127-193120-run-all-cd2837`](../results/augmented_all/runs/20261127-193120-run-all-cd2837/summary.md) |
| 2026-11-27 18:48 | **vtune** | `cricket-detector run-all --augmented --img 500 --profiler vtune` | augmented | 399 + 101 | success | 1,030.5 | – | – | [`20261127-184840-run-all-6a3629`](../results/augmented_500/runs/20261127-184840-run-all-6a3629/summary.md) |
| 2026-11-27 02:25 | **cprofile** | `cricket-detector run-all` | default | 326 + 64 | success | 757.3 | 706.6 | ×1.07 | [`20261127-022533-run-all-16c048`](../results/runs/20261127-022533-run-all-16c048/summary.md) |
| 2026-11-23 01:38 | **cprofile** | `cricket-detector train` | default | – + – | success | 245.5 | 258.1 | ×0.95 | [`20261123-013845-train-2ff4ec`](../results/runs/20261123-013845-train-2ff4ec/summary.md) |
| 2026-11-23 01:38 | **cprofile** | `cricket-detector extract --split train -c configs/smoke.yaml -o data.train_subset=20` | default | 20 + – | success | 16.2 | 13.2 | ×1.22 | [`20261123-013824-extract-0e8486`](../results/smoke/runs/20261123-013824-extract-0e8486/summary.md) |
| 2026-11-22 19:47 | **tracemalloc** | `cricket-detector extract --split test -c configs/smoke.yaml -o data.test_subset=1 -o paths.processed=…/toolte…` | default | – + 1 | success | 5.2 | 1.5 | ×3.46 | [`20261122-194754-extract-33a5de`](../results/smoke/runs/20261122-194754-extract-33a5de/summary.md) |
| 2026-11-22 19:47 | **cprofile** | `cricket-detector extract --split train -c configs/smoke.yaml -o data.train_subset=3 -o paths.processed=…/tool…` | default | 3 + – | success | 4.6 | – | – | [`20261122-194729-extract-d66259`](../results/smoke/runs/20261122-194729-extract-d66259/summary.md) |
| 2026-11-21 13:57 | **tracemalloc** | `cricket-detector label -c configs/smoke.yaml --log-level WARNING` | default | 60 + 6 | success | 204.8 | – | – | [`20261121-135700-label-1d42d5`](../results/smoke/runs/20261121-135700-label-1d42d5/summary.md) |
| 2026-11-21 13:56 | **cprofile** | `cricket-detector extract --split test -c configs/smoke.yaml -o data.test_subset=2 --log-level WARNING` | default | – + 2 | success | 4.6 | – | – | [`20261121-135614-extract-edbfb6`](../results/smoke/runs/20261121-135614-extract-edbfb6/summary.md) |

## 5. Observations computed from the runs

* **default, 326 + 64 images** (run `20261127-012827-run-all-a42c14`): 80 % of the time is single-core work (CPU/wall ≈ 1): `extract.train` 30 %, `train.selection` 28 %, `extract.train.write` 8 %, `label.write` 8 %, `extract.test` 6 %. Parallelising exactly these stages perfectly on 12 logical cores would cap the end-to-end speedup at **3.76×** (Amdahl's law).
* **default, 326 + 64 images, 9 runs:** hold-out F1 identical in all 9 runs (0.9014), so the pipeline is deterministic and any F1 change comes from a code or setting change; time-to-solution 608–1,733 s around a median of 707 s (spread 159 % of the median), so compare medians of repeated runs, not single runs.
* **default, 60 + 6 images (smoke), 2 runs:** hold-out F1 identical in all 2 runs (0.8652), so the pipeline is deterministic and any F1 change comes from a code or setting change; time-to-solution 85–164 s around a median of 124 s (spread 63 % of the median), so compare medians of repeated runs, not single runs.
* **cprofile** made the profiled command ×1.07 slower than the same workload without a profiler (median of 3 run(s)).
* **tracemalloc** made the profiled command ×3.46 slower than the same workload without a profiler (median of 1 run(s)).

_Runs imported from before profilers were recorded show **not recorded**. Runs started through `profile_cprofile.py` or `profile_memory.py` are recognised from their command line. The others are counted as runs without a profiler, which is wrong for any of them that ran under py-spy or VTune._

## 6. Learnings

<!-- learnings:start -->
### 6.1 Storage, not compute, stopped the full augmented run first (27–28 Nov 2026)

* **Two `run-all --augmented --img all` attempts failed with `OSError: [Errno 28] No space left on device`.** The first, under
  VTune, failed after 3,406 s while writing the labelled copy (`label.write`). The second, without a profiler, failed after
  2,446 s, already in `extract.train.write`.
* **The CSV text format causes the size.** One image gives 64 tiles × 3,290 features = 210,560 numbers. That is **3.74 MB per image as
  CSV text**, against 1.68 MB as float64 binary and 0.84 MB as float32 binary. For the full set: 8.54 GB `features_train.csv`
  + 2.17 GB `features_test.csv` + about 8.5 GB `train_labeled.csv`, so **about 19.3 GB** of feature files.
* **The labelled table copies the whole matrix to add one column (`y`).** That doubles the disk cost of the training features.
* **Atomic writes need room for two copies.** The writer keeps the old file until the new one is complete. Overwriting the 8.5 GB
  file left by the first attempt therefore needed another 8.5 GB, which is why the second attempt failed earlier.
* **Memory would have been the next wall.** Peak memory grows by 0.14–0.16 MB per training tile, so the full set (146,048 tiles)
  needs about 20–23 GB against 15.7 GB of RAM. One float64 copy of the training matrix alone is 3.8 GB.
* **Single timings are noisy.** The same extraction ran at 0.85 s per image in the first attempt and 0.99 s in the second, on the same
  machine. Compare medians, not single runs.
* **Resolved by:** freeing 15 GB (the failed runs' outputs, a 3 GB partial VTune result, the pip cache), then **E1a + E1b**:
  `storage.format: npy` + `storage.dtype: float32` (`-c configs/experiments/e1_npy_float32.yaml`). The matrix is binary float32
  (4.4× smaller than CSV, no text conversion), the labelled table hard-links the features matrix instead of copying it, and
  extraction fills one preallocated matrix instead of a list of blocks plus a stacked copy. Expected for the full set: **about
  2.4 GB of feature files instead of 19.3 GB**. Still to measure: disk, peak memory and time at `--img 1000` and `--img all`, and the
  F1 gate on `--default` (float32 must stay within 0.01 of 0.9014).
* **Hardware context:** [HARDWARE.md](HARDWARE.md). 2 P-cores + 8 E-cores, a 15 W base power limit, 15.7 GB of RAM, about
  42.7 GB/s of memory bandwidth shared by every core, and a 512 GB disk.

### 6.2 VTune on all augmented images: Python vs the C++/OpenMP pipeline (28 Nov 2026)

* **The optimised pipeline halved the full run: 14,862 s → 7,557 s (1.97×), both under VTune.** Extraction ran 5.9× faster
  (C++/OpenMP on 10 threads, prefetch), the feature files 39× (`.npz` instead of CSV), and RFE 5.2× (forest on all cores). Model CV, fits and
  prediction did not change and are now **83 %** of the run. The SVC alone (CV + fit) is 67 %. With the three optimised parts at
  zero time, the run still could not go below 6,695 s (2.2×, Amdahl), so the SVC is the next target.
* **Faster, but not cheaper.** Extraction uses 1.45 s of CPU per image, against 1.27 s in Python. Only a third of the extraction
  CPU time is the C++ descriptors. OpenCV's idle thread pool spins (922 s). The OpenMP workers spin-wait 38 % of their time
  while the main thread computes the edge and shape descriptors in Python, tile by tile. The prefetch threads spend 755 s
  decoding and resizing (scipy.ndimage inside scikit-image's anti-aliased `resize`).
* **The Python baseline is library- and interpreter-bound on one core.** Its main thread does all the work (1.2 CPUs busy on
  average): NumPy 24 %, scikit-image LBP/GLCM 19 %, the interpreter (`python313.dll`) 14 %, OpenCV 13 %, scipy.ndimage 10 %.
  OpenCV's thread pool spins on the idle cores (19 % of the CPU time) for almost no work.
* **Same model quality, not the same bits.** CV and hold-out F1 are identical (0.9624 / 0.9692). But the C++ features agree with
  the Python ones only to about 1e-9, so libsvm ends at a slightly different SVC (19,356 vs 19,359 support vectors), and **8 of
  182,912 tiles** change label, all on a decision or margin-rule boundary. Compare optimised runs with each other bit for bit,
  and with the Python baseline through the F1 gate.
* **VTune keeps only the first 1,000 MB of data by default.** Both full-run profiles stopped early (after 31 and 21 min), so neither
  contains the SVC or the predict stages. Profile long stages on their own with `-data-limit=0`
  ([runbook 5a.4](../runbook/05a_vtune.md#profile-the-stages-the-full-run-missed)).
* Stage table, module and thread breakdowns, the check of the predictions, and what to change next:
  [runbook/RESULTS_LOG.md](../runbook/RESULTS_LOG.md#2026-11-28-vtune-hotspots-on-all-augmented-images-python-vs-copenmp).

### 6.3 Phase A: the same results, 2.34× faster (29 Nov 2026)

* **The full augmented run went from 7,557 s to 3,236 s (−57 %, 2.34×), and from 14,862 s for the Python run (−78 %,
  4.59×).** All three ran under VTune, one run each. The results are bit-identical to the 28 Nov optimised run: CV and
  hold-out F1 to every digit, the same 19,356 support vectors, and a byte-identical `group_03_output.csv`.
* **82 % of the saving came from training.** Without the calibration, each SVC CV fold is 3.2× cheaper (A1). Running all
  folds and both final fits as one task list (A2) cut the model stage from 5,209 s to 1,652 s. Parallel inference and
  overlays (A3, A4) gave the other 17 %: train inference 3.4×, test 2.6×, overlays 3.7×.
* **Removing work beat adding workers.** A1 removed about two thirds of the CV work. On this laptop, 12 parallel workers give
  only about 3–3.4× (2 P-cores + 8 E-cores sharing 15 W), so removing work gains more than spreading it.
* **The critical path is now one serial libsvm fit.** The final SVC fit took 1,616 s of the 1,652 s model stage. For its last
  650 s or so it ran alone while 11 workers were idle, so the 12 logical CPUs were only 4.2 busy on average. More parallelism
  cannot help; making that fit cheaper can (B1: calibrate from the CV folds instead of libsvm's internal 5-fold CV).
* **Turning off one spinning thread pool moved the spinning to the other pool.** With OpenCV serial (A5), its 922 s of spinning
  disappeared, but the OpenMP workers' spin rose from 804 s to 1,711 s, and the total spin did not change. Extraction was still
  6.6 % faster. The cause of the spin is the serial Python step (edge and shape) that both pools wait for (A6).
* **The run record undercounts work in worker processes.** Stage CPU time and peak memory cover the main process only. Peak RSS
  fell from 10.6 to 8.7 GB only because the final fits moved into workers.
* Stage tables with each run's percentages, each change against its estimate, and the VTune comparison:
  [runbook/RESULTS_LOG.md](../runbook/RESULTS_LOG.md#2026-11-29-phase-a-on-all-augmented-images-7557--3236-s-same-results).

_Add your own learnings below. This section is kept when the document is rebuilt; everything outside the two markers is overwritten._
<!-- learnings:end -->

## 7. Run history (newest first)

| Started | Command | Dataset | Images (train + test) | Profiler | Status | Wall (s) | Hold-out F1 | Run |
|---|---|---|---|---|---|---:|---:|---|
| 2026-11-29 00:04 | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | vtune | success | 3,235.6 | 0.9692 | [`20261129-000422-run-all-928c00`](../results/augmented_optimised/augmented_all/runs/20261129-000422-run-all-928c00/summary.md) |
| 2026-11-28 19:31 | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | vtune | success | 7,557.0 | 0.9692 | [`20261128-193125-run-all-318c09`](../results/augmented_optimised/augmented_all/runs/20261128-193125-run-all-318c09/summary.md) |
| 2026-11-28 19:18 | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | vtune | failed: NameError: name 'dtype' is not defined | 0.2 | – | [`20261128-191847-run-all-1b2258`](../results/augmented_optimised/augmented_all/runs/20261128-191847-run-all-1b2258/summary.md) |
| 2026-11-28 19:15 | `cricket-detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtu…` | augmented | 2,282 + 576 | vtune | failed: CppBackendError: C++ feature library not found. Build it wit | 0.0 | – | [`20261128-191523-run-all-32ce31`](../results/augmented_optimised/augmented_all/runs/20261128-191523-run-all-32ce31/summary.md) |
| 2026-11-28 12:20 | `cricket-detector run-all --augmented --img all --profiler vtune` | augmented | 2,282 + 576 | vtune | success | 14,862.4 | 0.9692 | [`20261128-122021-run-all-fd91de`](../results/augmented_all/runs/20261128-122021-run-all-fd91de/summary.md) |
| 2026-11-27 23:31 | `cricket-detector run-all --augmented --img all` | augmented | 2,282 + – | none | failed: OSError: [Errno 28] No space left on device | 2,445.7 | – | [`20261127-233133-run-all-43f873`](../results/augmented_all/runs/20261127-233133-run-all-43f873/summary.md) |
| 2026-11-27 19:31 | `cricket-detector run-all --augmented --img all --profiler vtune` | augmented | 2,282 + 576 | vtune | failed: OSError: [Errno 28] No space left on device | 3,406.4 | – | [`20261127-193120-run-all-cd2837`](../results/augmented_all/runs/20261127-193120-run-all-cd2837/summary.md) |
| 2026-11-27 18:48 | `cricket-detector run-all --augmented --img 500 --profiler vtune` | augmented | 399 + 101 | vtune | success | 1,030.5 | 0.9713 | [`20261127-184840-run-all-6a3629`](../results/augmented_500/runs/20261127-184840-run-all-6a3629/summary.md) |
| 2026-11-27 02:25 | `cricket-detector run-all` | default | 326 + 64 | cprofile | success | 757.3 | 0.9014 | [`20261127-022533-run-all-16c048`](../results/runs/20261127-022533-run-all-16c048/summary.md) |
| 2026-11-27 01:28 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 679.2 | 0.9014 | [`20261127-012827-run-all-a42c14`](../results/runs/20261127-012827-run-all-a42c14/summary.md) |
| 2026-11-27 01:18 | `cricket-detector extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/…` | default | 20 + – | not recorded | success | 13.2 | – | [`20261127-011844-extract-965af2`](../results/smoke/runs/20261127-011844-extract-965af2/summary.md) |
| 2026-11-27 01:06 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 623.6 | 0.9014 | [`20261127-010625-run-all-71c553`](../results/runs/20261127-010625-run-all-71c553/summary.md) |
| 2026-11-27 00:30 | `cricket-detector train` | default | – + – | not recorded | success | 258.1 | 0.9014 | [`20261127-003049-train-57af36`](../results/runs/20261127-003049-train-57af36/summary.md) |
| 2026-11-27 00:09 | `cricket-detector extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/…` | default | 20 + – | not recorded | success | 12.9 | – | [`20261127-000942-extract-fe8623`](../results/smoke/runs/20261127-000942-extract-fe8623/summary.md) |
| 2026-11-26 23:51 | `cricket-detector extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/…` | default | 20 + – | not recorded | success | 47.4 | – | [`20261126-235120-extract-a786b3`](../results/smoke/runs/20261126-235120-extract-a786b3/summary.md) |
| 2026-11-23 01:38 | `cricket-detector train` | default | – + – | cprofile | success | 245.5 | 0.9014 | [`20261123-013845-train-2ff4ec`](../results/runs/20261123-013845-train-2ff4ec/summary.md) |
| 2026-11-23 01:38 | `cricket-detector extract --split train -c configs/smoke.yaml -o data.train_subset=20` | default | 20 + – | cprofile | success | 16.2 | – | [`20261123-013824-extract-0e8486`](../results/smoke/runs/20261123-013824-extract-0e8486/summary.md) |
| 2026-11-23 01:14 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 667.5 | 0.9014 | [`20261123-011445-run-all-6bcb5a`](../results/runs/20261123-011445-run-all-6bcb5a/summary.md) |
| 2026-11-23 01:02 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 722.7 | 0.9014 | [`20261123-010238-run-all-972934`](../results/runs/20261123-010238-run-all-972934/summary.md) |
| 2026-11-23 00:52 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 608.2 | 0.9014 | [`20261123-005226-run-all-c1e544`](../results/runs/20261123-005226-run-all-c1e544/summary.md) |
| 2026-11-23 00:40 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 706.6 | 0.9014 | [`20261123-004032-run-all-689919`](../results/runs/20261123-004032-run-all-689919/summary.md) |
| 2026-11-23 00:38 | `cricket-detector verify-data` | default | – + – | not recorded | success | 0.3 | – | [`20261123-003845-verify-data-235248`](../results/runs/20261123-003845-verify-data-235248/summary.md) |
| 2026-11-22 20:21 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 1,732.8 | 0.9014 | [`20261122-202147-run-all-c6ed86`](../results/runs/20261122-202147-run-all-c6ed86/summary.md) |
| 2026-11-22 20:19 | `cricket-detector verify-data` | default | – + – | not recorded | success | 0.5 | – | [`20261122-201956-verify-data-e7e317`](../results/runs/20261122-201956-verify-data-e7e317/summary.md) |
| 2026-11-22 19:52 | `cricket-detector verify-data` | default | – + – | not recorded | success | 0.5 | – | [`20261122-195201-verify-data-f2a915`](../results/runs/20261122-195201-verify-data-f2a915/summary.md) |
| 2026-11-22 19:51 | `cricket-detector verify-data` | default | – + – | not recorded | success | 0.6 | – | [`20261122-195125-verify-data-d5b77d`](../results/runs/20261122-195125-verify-data-d5b77d/summary.md) |
| 2026-11-22 19:49 | `cricket-detector verify-data -c configs/default.yaml` | default | – + – | not recorded | success | 0.6 | – | [`20261122-194936-verify-data-c74ffc`](../results/runs/20261122-194936-verify-data-c74ffc/summary.md) |
| 2026-11-22 19:48 | `cricket-detector verify-data -c configs/default.yaml` | default | – + – | not recorded | success | 1.0 | – | [`20261122-194831-verify-data-245d1b`](../results/runs/20261122-194831-verify-data-245d1b/summary.md) |
| 2026-11-22 19:47 | `cricket-detector extract --split test -c configs/smoke.yaml -o data.test_subset=1 -o paths.processed=…/toolte…` | default | – + 1 | tracemalloc | success | 5.2 | – | [`20261122-194754-extract-33a5de`](../results/smoke/runs/20261122-194754-extract-33a5de/summary.md) |
| 2026-11-22 19:47 | `cricket-detector extract --split train -c configs/smoke.yaml -o data.train_subset=3 -o paths.processed=…/tool…` | default | 3 + – | cprofile | success | 4.6 | – | [`20261122-194729-extract-d66259`](../results/smoke/runs/20261122-194729-extract-d66259/summary.md) |
| 2026-11-22 19:26 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 1,183.9 | 0.9014 | [`20261122-192637-run-all-a4fdab`](../results/runs/20261122-192637-run-all-a4fdab/summary.md) |
| 2026-11-22 19:23 | `cricket-detector run-all -c configs/smoke.yaml` | default | 60 + 6 | not recorded | success | 163.5 | 0.8652 | [`20261122-192330-run-all-f8b5ba`](../results/smoke/runs/20261122-192330-run-all-f8b5ba/summary.md) |
| 2026-11-22 19:22 | `cricket-detector verify-data` | default | – + – | not recorded | success | 0.9 | – | [`20261122-192238-verify-data-8f885e`](../results/runs/20261122-192238-verify-data-8f885e/summary.md) |
| 2026-11-22 19:22 | `cricket-detector verify-data` | default | – + – | not recorded | success | 1.2 | – | [`20261122-192212-verify-data-ce998b`](../results/runs/20261122-192212-verify-data-ce998b/summary.md) |
| 2026-11-21 14:02 | `cricket-detector extract --split test -c configs/smoke.yaml -o data.test_subset=1 --log-level WARNING` | default | – + 1 | not recorded | success | 1.5 | – | [`20261121-140203-extract-e03122`](../results/smoke/runs/20261121-140203-extract-e03122/summary.md) |
| 2026-11-21 14:01 | `cricket-detector train -c configs/smoke.yaml -o training.feature_selection.rfe_n_jobs=4` | default | 60 + 6 | not recorded | success | 18.6 | 0.8652 | [`20261121-140127-train-f7eeb6`](../results/smoke/runs/20261121-140127-train-f7eeb6/summary.md) |
| 2026-11-21 14:00 | `cricket-detector train -c configs/smoke.yaml -o training.feature_selection.rfe_n_jobs=1` | default | 60 + 6 | not recorded | success | 25.6 | 0.8652 | [`20261121-140057-train-2df43c`](../results/smoke/runs/20261121-140057-train-2df43c/summary.md) |
| 2026-11-21 14:00 | `cricket-detector extract --split test -c configs/smoke.yaml -o data.test_subset=3 --log-level WARNING` | default | – + 3 | not recorded | success | 4.1 | – | [`20261121-140035-extract-1a66e7`](../results/smoke/runs/20261121-140035-extract-1a66e7/summary.md) |
| 2026-11-21 13:57 | `cricket-detector label -c configs/smoke.yaml --log-level WARNING` | default | 60 + 6 | tracemalloc | success | 204.8 | – | [`20261121-135700-label-1d42d5`](../results/smoke/runs/20261121-135700-label-1d42d5/summary.md) |
| 2026-11-21 13:56 | `cricket-detector extract --split test -c configs/smoke.yaml -o data.test_subset=2 --log-level WARNING` | default | – + 2 | cprofile | success | 4.6 | – | [`20261121-135614-extract-edbfb6`](../results/smoke/runs/20261121-135614-extract-edbfb6/summary.md) |
| 2026-11-21 13:35 | `cricket-detector run-all` | default | 326 + 64 | not recorded | success | 1,010.4 | 0.9014 | [`20261121-133522-run-all-06eca4`](../results/runs/20261121-133522-run-all-06eca4/summary.md) |
| 2026-11-21 13:33 | `cricket-detector run-all -c configs/smoke.yaml` | default | 60 + 6 | not recorded | success | 84.8 | 0.8652 | [`20261121-133345-run-all-41f8b4`](../results/smoke/runs/20261121-133345-run-all-41f8b4/summary.md) |
| 2026-11-21 13:32 | `cricket-detector verify-data` | default | – + – | not recorded | success | 0.3 | – | [`20261121-133207-verify-data-55cdb1`](../results/runs/20261121-133207-verify-data-55cdb1/summary.md) |
| 2026-11-21 13:31 | `cricket-detector prepare-data --train-source …/input/train_images --test-source …/input/test_images` | default | – + – | not recorded | success | 8.5 | – | [`20261121-133156-prepare-data-c56740`](../results/runs/20261121-133156-prepare-data-c56740/summary.md) |

---

**Add runs:** every `cricket-detector` pipeline command updates this file, for example `cricket-detector run-all --default` or `cricket-detector run-all --augmented --img 500`. **Rebuild it:** `cricket-detector report`. **Import older run records:** `cricket-detector report --import-runs`. Each run's own page is `summary.md` in its run folder (the *Run* links; `results/` is not committed, so they work only on the machine that ran it).
