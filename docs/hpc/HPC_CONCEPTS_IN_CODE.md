# HPC concepts in the code: where, why, and how profiling shows them

This document links three things for every optimisation we implemented:

1. the **course concept** (lecture tag as in [HPC_OPTIMIZATION_PLAN.md](HPC_OPTIMIZATION_PLAN.md) §1),
2. the **place in the code** (file, function, config switch),
3. the **profiling evidence**: what made us do it, and where the effect shows up after the change.

Read it next to the code. Every place listed here carries an inline comment starting with `[HPC <ID>]`, so
`git grep "\[HPC "` lists them all. IDs (S1, P4, …) are the plan's IDs.

| | |
|---|---|
| Baseline ("before", B0) | `cricket-detector run-all` → `configs/default.yaml`, everything serial, CSV storage |
| Optimised ("after", F) | `cricket-detector run-all -c configs/hpc.yaml` |
| One item at a time | baseline plus one override, e.g. `-o training.feature_selection.rfe_n_jobs=6` |
| Correctness gate | `python tools/analysis/check_gate.py --before-… --after-…` (plan §9.5) |
| Status | implemented and tested, 27 Nov 2026. The official B0/F benchmarks (warm-up + 3 repeats) are still to be run |

---

## 1. The pipeline stages and what was done to each

`run-all` runs five stages. Each stage writes timed sub-stages into `results/runs/<id>/run.json`. Those stage names are
what the profiling tools (`profile_run_all.py`, `stage_breakdown.py`, `check_gate.py`) read, so the table uses them.

| # | Stage | Sub-stages in `run.json` | What it does | Share of B0* | HPC items applied |
|---|---|---|---|---:|---|
| 1 | **extract** | `extract.pool_start`, `extract.{train,test}`, `extract.{split}.write` | decode → resize → 8×8 tiles → 7 descriptors (3,290 values per tile) → store the matrix | 32 % compute + 10 % write | S1, S2, S5, P1, P2, P3, M1, M2 (compute); S3, S4 (write) |
| 2 | **label** | `label.read`, `label.merge`, `label.write` | attach ball/bat/stump labels to the training tiles | 10.9 % | S4 |
| 3 | **train** | `train.read`, `train.selection`, `train.sampling`, `train.scaling`, `train.pca`, `train.split`, `train.cv[.<model>]`, `train.fit.<model>`, `train.evaluate` | SelectKBest + RFE → SMOTE → scaler → PCA → 5-fold CV of RF and SVC → final fit | 34.5 % RFE + 6.1 % CV/fit + 2.9 % read | P4 (RFE), P5, P5b, P6, P7, S6 (CV/fit), S3/S4 (read) |
| 4 | **predict** | `predict.{split}.read`, `.infer`, `.write`, `.evaluate`, `predict.grid` | selector → scaler → PCA → SVC → margin rule → grid CSV | 2.6 % | I1 (infer), S4 (read) |
| 5 | **mark** | `mark.test` | draw overlays on the test images | 0.7 % | none: too small to matter (Amdahl) |

\*Shares from the 509.8 s baseline run on the original data (plan §5.2).

Where the code switches between "before" and "after":

```
cli.main ──► pipeline.run_all ──► run_extract ──► _extraction_backend ─┬─ serial : extractor.extract_dataset      (B0)
                                                                       ├─ process: parallel.ProcessPoolExtractor  (P1-P3, S5)
                                                                       └─ mpi    : mpi_backend.extract_mpi        (M1, M2)
                                       │         └► extractor.extract_image_features ─┬─ baseline descriptors     (B0)
                                       │                                              └─ lean descriptors         (S1, S2)
                                       ├► run_label / run_train / run_predict ─┬─ csv : data/io.py               (B0)
                                       │                                       └─ npy : data/feature_store.py    (S3, S4)
                                       ├► trainer._train ── selection._rfe (P4), _estimator_for_cv (P5),
                                       │                    _flat_cross_val_scores (P6), refit_only_best (P5b)
                                       └► predictor.Predictor._model_outputs (I1)
```

---

## 2. Concept cards

Every card has the same parts:

- **Concept:** the idea from the course.
- **Where:** the code that implements it.
- **Why:** the profiling evidence that motivated it.
- **How to see it in profiling:** which tool and which number change after the switch.
- **Correctness:** how we know the results did not change.

### Phase 1: lean serial code (the "best serial" reference B1)

#### S4. Remove I/O-bound work: binary storage instead of CSV text
* **Concept [FUND]:** "three ways a machine runs out" (compute, memory, I/O). I/O-bound work should be *removed
  before parallelising*, because it is serial and caps every Amdahl ceiling (plan §5.3: extraction alone can never
  give more than 1.47×).
* **Where:**
  * [`data/feature_store.py`](../../src/cricket_detector/data/feature_store.py) writes the matrix with `write_npy` and
    reads it with `read_npy`, memory-mapped through `np.load(mmap_mode="r")`. `read_labelled` returns the labelled rows.
  * In [`pipeline.py`](../../src/cricket_detector/pipeline.py), `run_label` only reads three metadata columns and
    writes labels plus a `row` pointer. The 1.2 GB matrix is never rewritten.
  * Switch: `storage.format: csv | npy`.
* **Why (evidence):**
  * The CSV stages are 24 % of the run (121.6 s), and 1,943 s on the augmented data.
  * CPU/wall is ≈ 1.0, which means the time goes on formatting text, not on waiting for the disk.
  * py-spy puts ≈ 19 % of an extraction in `to_csv`. cProfile shows 134k `astype` calls, 98 % from pandas CSV
    formatting (PROFILING_RESULTS.md).
* **How to see it:**
  * The *Feature storage I/O* group in `profile_run_all.py` README §1 should drop to almost zero.
  * In py-spy, `to_csv` / `read_csv` disappear from the flame graph.
  * In `check_gate.py`, compare the `*.write` / `*.read` rows.
* **Correctness:** binary is bit-exact. `check_gate.py` and `tests/test_hpc.py` verify that `features_train.npy` is
  identical to the matrix parsed from the CSV.

#### S3. Precision as a lever: float32 storage
* **Concept [FUND]:** half the bytes means half the memory traffic, file size and RAM.
* **Where:** `storage.dtype: float32` (npy only). The cast happens once, at the write
  ([`feature_store.write_npy`](../../src/cricket_detector/data/feature_store.py)), or directly into the shared buffer
  (P2). The descriptors still compute in float64.
* **Why:** peak RSS is 2.85 GB on the original data and **8.0 GB of 15.3 GB** on the augmented data. At that size,
  memory rather than cores will cap the number of workers.
* **How to see it:**
  * the `file_mb` attribute of `extract.train.write` halves;
  * `peak_rss_mb` in `run.json` falls;
  * the monitor's RSS curve (`timeline.png`) is lower.
* **Correctness:** **not bit-identical by design.** The gate is `allclose(rtol=1e-6)` on the features and hold-out F1
  within ±0.01. RFE rankings can flip on near-ties. That is why `configs/hpc.yaml` keeps float64 until the gate has
  been run (`--catalog S3`).

#### S1. Hoist loop invariants, remove redundant work
* **Concept [OMP optimisation checklist]:** do not recompute inside a loop what does not change in the loop.
* **Where:**
  * [`descriptors.py`](../../src/cricket_detector/features/descriptors.py): `GABOR_KERNELS` is built once per process
    instead of 8 × 64 times per image.
  * `tile_feature_vector_lean`.
  * [`extractor.extract_image_features`](../../src/cricket_detector/features/extractor.py) converts uint8 and HSV once
    per *image* and slices them per tile.
  * Switch: `features.lean`.
* **Why:**
  * line_profiler found ~200,000 identical Gabor kernels per run, the uint8 conversion repeated 4× per tile, and
    `rgb2hsv` run per tile.
  * Profiling also predicted a **small** gain: kernel construction is 4.7 % of Gabor time, and IPC is 2.8. The work is
    compute-bound inside library kernels.
* **How to see it:**
  * `extract.train` `images_per_s` with `--catalog S1`;
  * in line_profiler (`5_lines/lines_extract.txt`), the `getGaborKernel` and `_to_uint8` lines vanish.
* **Correctness:** bit-identical. Both conversions work pixel by pixel. Verified by
  `test_lean_and_contiguous_descriptors_are_bit_identical` and by `check_gate.py` on real images.

#### S2. Cache locality: contiguous tiles
* **Concept [FUND memory hierarchy, lecture `cache_locality.c`]:** unit-stride access uses every byte of a cache
  line. A tile *view* of a 15 MB image jumps 4,800 B (gray) or 14,400 B (RGB) between rows.
* **Where:** [`tiling.iter_tiles(contiguous=True)`](../../src/cricket_detector/features/tiling.py) and the lean branch
  of `extract_image_features`. Switch: `features.contiguous_tiles`.
* **Why:** a test of a prediction. uProf shows an L1D miss rate of only 2.5 %, so the roofline says memory locality
  is *not* the limit. Prediction: < 5 %.
* **How to see it:**
  * `--catalog S2` (extraction time);
  * `profile_run_all.py --tools uprof`: the L1D miss % should barely move.
  * A measured "no gain, as predicted" is a valid analysis result.
* **Correctness:** bit-identical (same test as S1).

#### S5. Fixed overhead c(p): lazy imports + one persistent pool
* **Concept [PERF, "Amdahl with overhead"]:** T(p) = T₁(s + (1−s)/p) + c(p). A fixed start-up cost does not shrink
  with p. On Windows every worker is a fresh interpreter (`spawn`) that repeats all imports.
* **Where:**
  * [`features/__init__.py`](../../src/cricket_detector/features/__init__.py) uses lazy exports (PEP 562).
  * `extractor.py` imports pandas only inside `features_to_frame`.
  * `pipeline.py` imports scikit-learn and matplotlib inside the stages that need them.
  * [`parallel.ProcessPoolExtractor`](../../src/cricket_detector/features/parallel.py) is created once and used for
    both splits, in `_extraction_backend`.
* **Why:**
  * ≈ 1.8 s of imports per process;
  * ≈ 27 % of all sampled CPU time in the 40-image `run-all` profile.
* **How to see it:**
  * The `extract.pool_start` stage records `pool_start_s` (the measured c(p)).
  * It also records `worker_heavy_modules`, which must be `[]`: no pandas or sklearn in the workers.
  * `--catalog S5` sweeps the workers to get c(p) as a function of p.
  * In py-spy, the `<module>` import frames of the workers shrink.
* **Measured (80-image subset):** 6 workers ready in **0.70 s**, with `worker_heavy_modules = []`.

#### S6. Memory hierarchy: a bigger SVC kernel cache
* **Concept [FUND]:** a cache trades memory for recomputation. A working set larger than the cache means
  recomputation, just like L3 misses.
* **Where:** [`modeling/models.py`](../../src/cricket_detector/modeling/models.py) (`cache_size`); `hpc.yaml` sets
  1,000 MB.
* **Why:**
  * `train.fit.SVC-RBF` runs on one core and grows super-linearly with the data (9.9 s → 1,532 s).
  * A kernel row is ≈ 250 KB on the augmented data, so 200 MB holds ≈ 1 % of the rows.
* **How to see it:** `--catalog S6`, comparing `train.fit.SVC-RBF` / `train.cv*` times with `peak_rss_mb`. Expect a
  small gain on the original data and a large one on the augmented data.
* **Correctness:** identical model. The cache only stores values the solver would otherwise recompute.
* **Watch:** the cache is per process, so 5 parallel CV folds × cache_size must fit in RAM. That is why
  `augmented_hpc.yaml` keeps 1,000 MB.

### Phase 2: shared-memory parallelism on one node

All of P1–P3 live in [`features/parallel.py`](../../src/cricket_detector/features/parallel.py). Its module docstring is
the OpenMP → Python mapping table.

#### P1. `parallel for` over images + scheduling + autotuning
* **Concepts [FUND, OMP]:**
  * embarrassingly parallel loop;
  * threads vs processes (the GIL);
  * `schedule(static | dynamic | guided, chunk)`;
  * load balancing on heterogeneous cores;
  * stragglers [PERF].
* **Where:**
  * `ProcessPoolExtractor.extract`: `pool.imap_unordered(_run_task, tasks, chunksize=1)`.
  * `make_tasks` implements the three schedules.
  * Results are tagged with the image index and written to row `index × 64`, so the order is deterministic.
  * Switches: `execution.backend: process`, `workers`, `schedule`, `chunksize`.
* **Why:**
  * Images are independent.
  * One worker is compute-bound (IPC 2.8).
  * On average only **1.41 of 12** CPUs are busy.
  * 26 % of cycles are in the Python interpreter, so threads would serialise on the GIL and we use processes.
  * Granularity: ≈ 0.6 s of compute per image against ≈ 2 ms to return 1.68 MB, so communication is negligible.
* **How to see it:**
  * `extract.train` now records `workers_used`, `busy_s_per_image` and `imbalance_max_over_mean` (max/mean worker busy
    time, the straggler effect).
  * The monitor's `timeline.png` shows 6 bright rows instead of one.
  * `--catalog P1` gives speed-up, efficiency and Karp–Flatt via `scaling_analysis.py` (A1).
* **Measured (80 images, 6 workers, dynamic, chunk 2, single run):**
  * **48.1 s → 13.5 s = 3.56×**, against the plan's hypothesis of 3.5×.
  * Why not 6×: in parallel each image costs **0.96 s** of worker time against **0.60 s** serial (×1.6). The laptop
    cannot run all cores at full clock, which is the same effect as the GEMM roof (12 threads = 2.7×), plus shared L3.
    6 / 1.6 ≈ 3.75, and an imbalance of 1.04 brings that to ≈ 3.6.
  * The test split (16 images = 8 tasks on 6 workers) shows the **granularity** limit: imbalance 1.38 and only 2.8×.
* **Correctness:** `test_process_pool_matches_serial` covers all three schedules, and the matrix is `array_equal` to
  the serial one.

#### P2. Shared vs private data: a shared-memory output matrix
* **Concept [OMP data scoping]:** `shared(A)` for the result matrix, `private(tmp)` for scratch. Disjoint writes need
  no lock (no race).
* **Where:**
  * `ProcessPoolExtractor.extract` creates one `multiprocessing.shared_memory` block per split.
  * `_run_task` writes `view[index*64:(index+1)*64] = features`.
  * Switch: `execution.shared_memory`.
* **Why:**
  * Without it, every image's 1.68 MB is pickled, sent through a pipe, unpickled and finally `vstack`ed: two extra
    copies and a serial loop in the parent.
  * Extraction peaked at 7 GB on the augmented data.
* **How to see it:**
  * `--catalog P2`: parent `cpu_s` of `extract.train`, `peak_rss_mb`, wall time.
  * Expect a small wall-time gain and a clearly lower parent CPU time and memory.
* **Correctness:** `test_process_pool_matches_serial` runs with `shared=True` and `shared=False`.

#### P3. Nested parallelism / oversubscription
* **Concept [OMP]:** `OMP_NUM_THREADS`, nested teams. p processes × t library threads must not exceed the hardware
  threads, or time slicing and cache thrashing follow.
* **Where:**
  * `ProcessPoolExtractor.__enter__` sets `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / … for the children.
  * `_init_worker` calls `cv2.setNumThreads(1)` and `threadpool_limits(1)`.
  * Switch: `execution.inner_threads`.
* **Why:**
  * Each process starts OpenCV (12 threads) and OpenBLAS (12 threads) pools.
  * The `quick` profile peaked at **173 threads** on 12 hardware threads.
  * The serial extraction already uses 1.5 cores (CPU/wall 1.5) through OpenCV's threads.
* **How to see it:**
  * `extract.pool_start.worker_cv2_threads` = `[1]`.
  * The monitor's `threads` column and `summary.json` peak thread count.
  * `--catalog P3` sweeps limits on/off at p = 6 and 12.

#### P4. Loop-carried dependency: parallelise inside each RFE step
* **Concept [OMP]:** a loop whose iteration k needs the result of k−1 cannot be parallelised, but the work *inside*
  each iteration can.
* **Where:** [`modeling/selection.py::_rfe`](../../src/cricket_detector/modeling/selection.py),
  `RandomForestClassifier(n_jobs=rfe_n_jobs)`. Switch: `training.feature_selection.rfe_n_jobs`.
* **Why:**
  * `train.selection` is the **largest stage** (34.5 %) at CPU/wall 1.0.
  * Tree building is 80.6 % of training samples in py-spy.
  * The 14 RFE steps are chained, but the 50 trees of each step are independent.
  * Threads work here because the tree builder releases the GIL, so the trees share one copy of the matrix.
* **How to see it:**
  * `train.selection` wall time.
  * Its `cpu_s` rises above `wall_s`: threads are visible to `process_time`.
  * `--catalog P4` + `scaling_analysis.py --stage train.selection`.
  * Granularity ceiling: ⌈50/6⌉ = 9 rounds instead of 8.33, so at most 93 % efficiency.
* **Measured (80-image subset):** **47.0 s → 11.8 s = 3.97×** with 6 threads. CPU 61.9 s against ≈ 47 s, so the
  threads run ≈ 1.3× slower each, the same power-limit effect as P1.
* **Correctness:** identical selected features for any `n_jobs`, because the per-tree seeds are drawn before
  distribution. CV scores are identical to the last digit (`check_gate.py`).

#### P5 / P5b. Remove redundant work in model selection
* **Concept [OMP optimisation checklist]:** the fastest work is the work you do not do.
* **Where:**
  * [`trainer._estimator_for_cv`](../../src/cricket_detector/modeling/trainer.py) uses an SVC *without* Platt
    calibration inside CV. Switch: `training.cv_svc_calibration: false`.
  * `refit_only_best: true` fits only the CV winner at the end.
* **Why:**
  * `SVC(probability=True)` runs a hidden 5-fold CV in every fit. One calibrated fit costs ≈ 1 + 5 × (0.8² … 0.8³) =
    3.6–4.2 plain fits.
  * CV only calls `predict`, which never uses the probabilities.
  * The SVC is the largest group on the augmented data: 3,830 s, 32 %.
  * Without P5b, the losing model's final fit was thrown away.
* **How to see it:**
  * `train.cv.SVC-RBF` (or `train.cv` when flat) time with `--catalog P5`.
  * The `train.fit.RandomForest` stage disappears when SVC wins.
* **Correctness:** CV scores identical (`test_p5_cv_scores_identical_without_calibration`; real-data gate). The final
  model still has `probability=True`, because the margin rule needs `predict_proba` (plan §8 explains why the
  calibration itself may not be replaced).

#### P6 / P7. Task parallelism and nested pools in cross-validation
* **Concept [OMP `sections` / `collapse(2)`; nested parallelism]:** merge two small parallel loops into one bigger
  task list, and size inner × outer parallelism to the machine.
* **Where:** [`trainer._flat_cross_val_scores`](../../src/cricket_detector/modeling/trainer.py) uses one
  `joblib.Parallel` over (model × fold) = 10 tasks. Switches: `training.cv_flat`, `cv_n_jobs`,
  `models.random_forest.n_jobs`.
* **Why:** two sequential CV runs of 5 tasks each leave 7 of 12 hardware threads idle and start the pool twice.
* **How to see it:**
  * one `train.cv` stage instead of `train.cv.RandomForest` + `train.cv.SVC-RBF`;
  * `--catalog P6`, and `--catalog P7` for the heat map (F9).
* **Correctness:** `test_p6_flat_cv_matches_cross_val_score` gives identical scores.

### Phase 3: distributed memory (MPI)

#### M1 / M2. SPMD extraction with collectives
* **Concepts [MPI]:**
  * SPMD (rank/size);
  * `Bcast` of the work list;
  * cyclic decomposition;
  * `Gather` (pickled) vs `Gatherv` (contiguous buffers, counts + displacements);
  * `Reduce(MAX/MIN)` + `Wtime` for stragglers;
  * the α–β cost model.
* **Where:**
  * [`features/mpi_backend.py::extract_mpi`](../../src/cricket_detector/features/mpi_backend.py).
  * `cli.main`: only rank 0 records the run.
  * `pipeline.run_all`: ranks > 0 stop after extraction.
  * Switches: `execution.backend: mpi`, `execution.mpi_gather: gatherv | pickle`.
* **Run:** `mpiexec -n 6 python -m cricket_detector extract -c configs/hpc.yaml -o execution.backend=mpi`
* **How to see it:** `extract.train` records `t_compute_max_s`, `t_compute_min_s`, `imbalance_max_over_min`,
  `t_gather_s` and `gathered_mb`. Compare `t_gather_s` with the α–β prediction `(P−1)·α + bytes/β` (A5).
* **Status:** written, but **not yet run**. The benchmark laptop has `mpi4py` but no MPI runtime (`msmpi.dll`
  missing). `tests/test_hpc.py::test_mpi_backend_matches_serial` runs automatically once `mpiexec` is on the PATH.

### Phase 4: inference

#### I1. Offline batch inference = shard + parallel tasks
* **Concepts [INF; FUND granularity]:** independent rows can be predicted in blocks in parallel. You need at least as
  many blocks as workers.
* **Where:**
  * [`inference/predictor.py::Predictor._model_outputs`](../../src/cricket_detector/inference/predictor.py) uses a
    `ThreadPoolExecutor` over row blocks.
  * The block size is capped at ⌈n / workers⌉.
  * Switches: `inference.n_jobs`, `inference.block_size`.
* **Why:**
  * `predict.*.infer` runs on one core (CPU/wall 0.99): 12.5 s on the original data, **647 s** on the augmented data.
  * Threads, not processes: libsvm's predict releases the GIL. We measured 6 threads = **4.4×** with identical
    probabilities, so all threads share one model and nothing is pickled.
* **How to see it:** `predict.{split}.infer` time; `--catalog I1` and `--catalog I1-block`.
* **Measured (subset):**
  * `predict.train.infer` went **0.90 s → 0.29 s** (3.1×).
  * The first version used fixed 4,096-tile blocks. That gave only 2 blocks for 5,120 tiles, and therefore only 1.2×.
    It is a granularity lesson we found by measuring, and it is why the block size is now capped at ⌈n / workers⌉.
* **Correctness:** `test_i1_block_parallel_prediction_is_identical` (labels and probabilities).

---

## 3. Profiling tool → concept → what to read

| Tool (how to run) | Concept it measures [PROF] | Items it proves | Number to read before → after |
|---|---|---|---|
| Stage timers, `run.json` (every run) | time-to-solution, Amdahl shares | all | `wall_s` per stage; groups + Amdahl ceilings in `profile_run_all.py` README §1 |
| `resource_monitor.py` (`--tools monitor`) | utilisation, oversubscription, memory | P1, P3, P4, S3 | mean cores busy (1.41 of 12 → several); thread count; peak RSS |
| py-spy (`--tools pyspy`) | sampling: where the CPU is, across worker processes | S4, S5, P4 | `to_csv` / `read_csv` share; import frames; `_fit` share in the main process vs workers |
| cProfile (`--tools cprofile`) | instrumentation: call counts | S1, S4 | `astype`, `getGaborKernel` call counts |
| line_profiler (`--tools lines`) | per-line cost in descriptors | S1, S2 | % time of `_to_uint8`, `getGaborKernel`, `rgb2hsv` lines |
| AMD uProf (`--tools uprof`) | hardware counters: IPC, L1D miss | S2, P1 (L3 contention) | L1D miss % (2.5 % before); IPC per worker as p grows |
| New `run.json` attributes | load balance, c(p), oversubscription | P1, P2, P3, S5, M1 | `imbalance_max_over_mean`, `busy_s_per_image`, `pool_start_s`, `worker_heavy_modules`, `worker_cv2_threads` |
| `check_gate.py` | correctness first [OMP] | all | features equal, grid equal, F1 ±0.01 |
| `run_benchmark.py --catalog <ID>` + `scaling_analysis.py` | timing correctly; speed-up, efficiency, Karp–Flatt, Amdahl/USL fits [PERF] | A1–A3, A7 | medians of 3 repeats, interleaved |

A practical rule from the course [PROF]: **profile → change one thing → re-profile with the same tool.** For example,
P4 was motivated by py-spy (`_fit` = 80.6 % of training samples on one core). After P4, py-spy should show the
same `_fit` frames spread across 6 threads, and the stage timer should show `train.selection` ≈ 3.5–4× shorter.

---

## 4. First measurement: correctness and an indicative speed-up

The first 80 annotated training images and 16 test images of the current working copy (which holds the augmented
set). One run each, back to back, **not** the official B0 (no warm-up, no repeats, "Balanced" power plan). The
purpose is to show that the gate passes and the order of magnitude is right.

`python tools/analysis/check_gate.py` output, summarised:

| Check | Result |
|---|---|
| `features_train` (5,120 × 3,290) / `features_test` | **identical** (float64, CSV vs `.npy`, serial vs 6-worker pool + lean descriptors) |
| `group_03_output.csv` | **identical** (96 images) |
| CV means (RF 0.9562, SVC 0.9653) | **identical** to the last digit (P4, P5, P6 changed nothing) |
| Hold-out F1 | 0.9731 → 0.9731 |

| Stage group | B0 (s) | F (s) | Factor | Items |
|---|---:|---:|---:|---|
| Feature extraction (train + test + pool start) | 58.0 | 17.7 | 3.3× | S1, S5, P1–P3 |
| Feature storage I/O (writes, label, reads) | 36.5 | 0.2 | ≈ 190× | S4 |
| Feature selection (RFE) | 47.0 | 11.8 | 4.0× | P4 |
| Model CV + fits | 6.0 | 4.3 | 1.4× | P5, P5b, P6, S6 |
| Inference + evaluate + mark + rest | 5.5 | 4.9 | 1.1× | I1 (+ unchanged plotting) |
| **Total `run-all`** | **153.0** | **39.0** | **3.9×** | |
| Peak RSS | 1,062 MB | 699 MB | | S4, P2 |

How this matches the plan's model:

* **Amdahl's ordering argument holds.** S4 alone removed 36 s of serial time (24 %). Without it, the 6 parallel
  workers could have given at most 1 / 0.24 ≈ 4× even with infinite cores.
* **The parallel stages land on the revised hypothesis.** Extraction and RFE came out at 3.6× and 4.0× on 6 cores.
  Before the profiling revision the plan assumed 5×. The GEMM roof (2.7× on 12 threads) predicted the shortfall,
  and the per-image busy time (0.60 s → 0.96 s) measures it.
* **What remains** is plotting (evaluation figures, overlays) and CV, both small on this subset. On the augmented data
  the serial **final SVC fit** becomes the next Amdahl wall (plan §5.5).

---

## 5. What is not implemented (and why)

| Item | Status | Reason |
|---|---|---|
| Official B0 / F (warm-up + 3, Best performance, both datasets) | to run | `run_benchmark.py --catalog B0` then `--catalog F` in one session (plan §9.2) |
| `hpc.yaml` values from sweeps | starting values | workers 6, dynamic, chunk 2, rfe_n_jobs 6, cache 1,000 MB come from the hardware facts. Run `--catalog P1`, `P1-chunk`, `P4`, `S6` and update |
| S3 float32 in `hpc.yaml` | off | needs the F1 gate on the full data first |
| M1/M2 runs | code ready, not run | no MPI runtime on the laptop |
| M3 (MPI-IO), M4 (master–worker), M5 (Allreduce ANOVA), M6–M8 | not implemented | Phase 3 stretch (plan §7) |
| I2 (p50/p99 latency), I3 (ONNX) | not implemented | Phase 4 P2/P3 items |
| X1–X3 (Numba kernel, cluster, overlap) | not implemented | stretch |
| A1–A7 analysis | tools exist | `run_benchmark.py` + `scaling_analysis.py`; experiments in `tools/benchmarking/experiments.yaml` |

---

## 6. Reproduce

```powershell
# correctness: unit tests (serial == pool == shared memory; P5/P6/I1 identical; CSV == npy)
python -m pytest tests/test_hpc.py

# before and after on a subset, then the gate
$o = "results/hpc_check"
cricket-detector run-all -o data.train_subset=80 -o data.test_subset=16 -o paths.processed=$o/b0/processed -o paths.artifacts=$o/b0/artifacts -o paths.results=$o/b0/results
cricket-detector run-all -c configs/hpc.yaml -o data.train_subset=80 -o data.test_subset=16 -o paths.processed=$o/hpc/processed -o paths.artifacts=$o/hpc/artifacts -o paths.results=$o/hpc/results
python tools/analysis/check_gate.py --before-processed $o/b0/processed --before-results $o/b0/results --after-processed $o/hpc/processed --after-results $o/hpc/results

# profile the optimised pipeline with the same tools as the baseline (PROFILING_RUNBOOK.md)
python tools/profiling/profile_run_all.py --name after_full -c configs/hpc.yaml

# one ladder row = one item switched on (plan §9.3), e.g. P4
python tools/benchmarking/run_benchmark.py --catalog P4
```
