# HPC improvements: what can be improved, and how

This document is the **analysis and work list** for the HPC capstone. For each opportunity it gives
the evidence from the baseline, the HPC concept (with the course week), the exact code location,
an implementation sketch, how to measure it, the expected effect *as a hypothesis*, and the risks.

* Target architecture and diagram: [HPC_ARCHITECTURE.md](HPC_ARCHITECTURE.md)
* Measurement rules: [BENCHMARKING_METHODOLOGY.md](BENCHMARKING_METHODOLOGY.md)
* Runnable experiment catalogue: [`tools/benchmarking/experiments.yaml`](../../tools/benchmarking/experiments.yaml)

> **Do not promise speedups.** The capstone proposal and the guidelines value honest, measured results.
> "It did not help, and here is why" is a valid finding.

---

## 1. Baseline profile (indicative first run)

Single run of `cricket-detector run-all` on 21 Nov 2026: i7-1355U (2 P + 8 E cores, 12 threads),
15.7 GB RAM, Windows 11, Python 3.13.5, plugged in, other work running lightly in parallel.
It is **not** a controlled benchmark (no warm-up, no repeats). Re-measure with `--catalog E0`.
Full table: [BASELINE_RESULTS.md](BASELINE_RESULTS.md).

| Stage | Wall (s) | What it does | Bound (first evidence) |
|---|---:|---|---|
| `extract.train` | 317.6 | 326 images × 64 tiles × 7 descriptors, **serial** | compute, 1 core |
| `extract.train.write` | 91.0 | write 1.20 GB CSV (20,864 × 3,293) | I/O + text formatting |
| `extract.test` | 85.8 | 64 images, serial | compute, 1 core |
| `extract.test.write` | 16.0 | 0.24 GB CSV | I/O |
| `label.read` + `label.write` | 13.2 + 85.8 | parse the 1.2 GB CSV, rewrite it with `y` | I/O |
| `train.read` | 12.6 | parse the 1.2 GB CSV again | I/O |
| `train.selection` | 257.6 | SelectKBest + RFE (~14 RandomForest(50) fits, **1 core**) | compute, 1 core |
| `train.cv.SVC-RBF` + fit | 44.3 + 12.9 | 5-fold CV (5 processes) + refit, `probability=True` | compute, ≤ 5 cores |
| `train.cv.RandomForest` + fit | 14.0 + 2.5 | 5-fold CV × RF(200, all cores) | compute, multi-core |
| sampling, scaling, PCA, split | < 1 | | negligible |
| predict (read + infer + evaluate), mark | 51.2 + 5.0 | 25k tiles, overlays | mixed, small |
| **Total** | **1,010** | **16.8 min** | |

### Key observations

1. **Feature extraction is the largest block** (≈ 400 s for 390 images) and runs on **one core** of twelve.
   Every image is independent, so this is embarrassingly parallel. It is the biggest lever (E2, E6a).
2. **CSV text I/O costs ≈ 239 s (24 %)**: the feature matrix is written once, parsed three times and rewritten once. It
   carries no computation at all, and it is serial time that caps every parallel speedup (Amdahl). → E1a/E1b.
3. **RFE feature selection takes 258 s on one core.** The RFE forest has no `n_jobs` (Sem-1 setting), so
   11 logical CPUs sit idle. → E3a (a one-line config change).
4. **Throughput drifts under sustained load.** Extraction ran at ≈ 1.63 img/s for the first 60 images and
   ≈ 0.95 img/s afterwards; the test split, extracted later, ran at 0.75 img/s. The images are identical in
   size (800×600). This is consistent with the 15 W U-series CPU leaving its turbo budget. **Consequence:**
   warm-up runs and interleaved sweeps are mandatory, or later configurations will look slower.
5. Model fitting itself (RF/SVC CV and fit ≈ 74 s) is already partly parallel and is not the main problem.

### Amdahl estimate (to verify with `amdahl_calculator.py`)

If only extraction is parallelised (f = 0.40), the serial remainder (I/O ≈ 239 s + RFE ≈ 258 s + rest) caps the
end-to-end speedup at **1.66×**, *no matter how many cores*. Parallelising RFE as well (f = 0.65) raises it to
2.9×, and removing the CSV I/O first raises it to roughly 6–7×. That ordering argument is a strong report/viva point.
The numbers are in [BASELINE_RESULTS.md](BASELINE_RESULTS.md#grouped-view-amdahl-input).

```powershell
python tools/analysis/amdahl_calculator.py --run results/runs/<E0 run>/run.json --parallel extract.train,extract.test
python tools/analysis/amdahl_calculator.py --run results/runs/<E0 run>/run.json --parallel extract.train,extract.test,train.selection
```

---

## 2. Improvement catalogue

Legend. **Status:** *ready* = runnable today through config/env (no code change); *code* = needs the change
described. **Effort:** S < ½ day, M ≈ 1 day, L ≈ 2 days. Priority follows the Amdahl argument above.

| ID | Improvement | Concept (course week) | Status | Effort | Priority |
|---|---|---|---|---|---|
| E1a | Contiguous float32 feature matrix | memory hierarchy, data layout (Wk 1–2) | code | S | 1 |
| E1b | Binary storage (`.npy` / Parquet) instead of CSV | I/O-bound, bandwidth (Wk 1) | code | M | 1 |
| E1c | Remove repeated work in descriptors | loop-invariant hoisting, measure → optimise (Wk 3) | code | S | 2 |
| E1d | Prefetching + per-image feature cache | latency hiding / pipelining, memoisation (Wk 1–3) | **done** | S | 2 |
| E2 | Process-pool parallel extraction + scheduling study | shared-memory data parallelism, OpenMP `schedule` (Wk 3–4) | code | M | 1 |
| E3a | Parallel trees inside RFE | loop-carried dependency, task granularity (Wk 3) | **ready** | S | 1 |
| E3b | SVC kernel cache size | memory hierarchy (Wk 1) | **ready** | S | 3 |
| E3c | `probability=True` only for the final refit | removing redundant work | code | S | 2 |
| E3d | BLAS/OpenMP thread count | thread pools, `OMP_NUM_THREADS` (Wk 3) | **ready** | S | 4 |
| E4 | Nested parallelism / oversubscription study | nested parallel regions, oversubscription (Wk 3–4) | **ready** | S | 2 |
| E6a | MPI distributed feature extraction | MPI bcast/scatter/gather/reduce (Wk 9–11) | code | M | 2 |
| E6b | MPI distributed hyper-parameter search | task farming, collectives (Wk 9–11) | code | M | 3 |
| E7 | Strong / weak scaling study | Amdahl, Gustafson, Karp–Flatt (Wk 2, 12) | needs E2/E6a | S | 1 |
| E8 | Inference throughput & latency | latency vs throughput, batching (Wk 12) | code | S | 4 |
| S1 | Numba `prange` kernel for colour/stat descriptors | OpenMP-style parallel for, reductions, races (Wk 3–4) | stretch | M | 5 |
| S2 | MPI master–worker dynamic scheduling | point-to-point Send/Recv (Wk 9–10) | stretch | M | 5 |
| S3 | Multi-node run on a cluster (Slurm) | distributed memory at scale (Wk 1, 9–11) | stretch | M | 5 |

---

### E1a: contiguous float32 feature matrix

* **Evidence:** the feature table is float64 (20,864 × 3,290 × 8 B ≈ 549 MB in RAM); pandas parsing needs several times that at peak.
* **Concept:** halving the bytes halves memory traffic and cache footprint; contiguous NumPy arrays avoid per-object overhead.
* **Where:** `features/extractor.py::extract_image_features` / `_to_table`, `data/io.py`, `modeling/trainer.py` (`X` dtype).
* **Change:** extract into `np.empty((N*64, 3290), np.float32)` (the descriptors still compute in float64 and are
  cast per tile); pass NumPy arrays to training instead of a 3,293-column DataFrame.
* **Measure:** `profile_memory.py` + `peak_rss_mb` for `extract`, `label`, `train`; wall time per stage.
* **Expected:** about half the RAM for the matrix; small speed gain; **F1 may change slightly** (selection and SVM on float32), so the gate is mandatory.
* **Risk:** f_classif / RFE ties can reorder near-equal features. Accept if F1 is within ±0.01, otherwise keep float64 storage and float32 transport only.

### E1b: binary feature storage instead of CSV

* **Evidence:** 1.20 GB CSV; write 91 s, parse 13 s, rewrite 86 s, parse 13 s, which is **≈ 200 s of pure I/O** in the training path.
* **Concept:** text formatting and parsing are CPU-bound conversions of 68.6 M numbers; binary I/O is bandwidth-bound
  and can be memory-mapped (the OS page cache does the work).
* **Where:** `data/io.py` (new `write_matrix` / `read_matrix`), `config.py` (`storage.format: csv|npy|parquet`),
  `pipeline.py` (`features_file`), `data/labeling.py` (join on metadata only).
* **Sketch:**
  ```python
  # data/io.py
  def write_features(meta: pd.DataFrame, X: np.ndarray, stem: Path) -> None:
      np.save(stem.with_suffix(".npy"), X.astype(np.float32, copy=False))   # 20,864 x 3,290 -> 275 MB
      write_table(meta, stem.with_suffix(".meta.csv"))                     # image, tile_i, tile_j[, y]
  def read_features(stem: Path) -> tuple[pd.DataFrame, np.ndarray]:
      return read_table(stem.with_suffix(".meta.csv")), np.load(stem.with_suffix(".npy"), mmap_mode="r")
  ```
  `label` then only reads and writes the small `.meta.csv` (adds `y`); the 275 MB matrix is never rewritten.
* **Measure:** `run_benchmark.py --experiment E1b --command run-all --sweep storage.format=csv,npy` (after the knob exists); compare `*.write`/`*.read` stages and file MB.
* **Expected:** I/O stages drop from minutes to seconds; file 4.4× smaller (1,202 MB → 275 MB).
* **Risk:** keep CSV export for the submission/humans (`--format csv`); the grid CSV is unaffected.
* **Status: implemented** as `features.storage: csv | npz` (default `csv` = baseline). One uncompressed `.npz`
  per table: all float64 columns as a single contiguous block + metadata columns, no pickle, no new dependency;
  float64 kept so results are bit-exact (float32 is E1a). `data/io.py` picks the codec from the file suffix, so
  `label` / `train` / `predict` read either format unchanged. Measured on the Ryzen 5 3500U laptop
  (`data/io.py` only, real feature rows):

  | Table | Format | Write (s) | Read (s) | File (MB) |
  |---|---|---:|---:|---:|
  | smoke train, 3,840 × 3,293 | csv | 44.2 | 3.3 | 210 |
  | smoke train, 3,840 × 3,293 | npz | 1.2 | 0.3 | 97 |
  | full size, 20,864 × 3,293 | csv | 227.3 | 21.9 | 1,138 |
  | full size, 20,864 × 3,293 | npz | 12.3 | 2.4 | 525 |

  End-to-end smoke `run-all` (60 train / 6 test images, `features.backend=cpp`): table I/O stages
  92.1 s → 2.2 s, whole run 213.7 s → 110.5 s (**1.9×**). CV F1, hold-out F1, train-split metrics and
  `group_03_output.csv` (byte-for-byte) are identical to the CSV run.

  ```powershell
  cricket-detector run-all -c configs/smoke.yaml -o features.backend=cpp -o features.storage=npz
  ```

### E1d: prefetching and the per-image feature cache

* **Evidence:** with the C++ backend, the main thread spent ~300 ms / image (≈ 40 %) in *load* (file read, PNG
  decode, resize + gray), all serial and not overlapped with the descriptor *compute*. Every run also recomputed
  every image, even when nothing that affects the features had changed.
* **Concepts:** latency hiding / software pipelining (overlap producer and consumer, bounded buffer), and
  memoisation of a pure function with content-addressed keys.
* **Where:** `features/extractor.py` (`extract_dataset` = load → compute per image, `_loads_in_order`),
  `features/cache.py` (`FeatureCache`), knobs `features.prefetch` (int, 0 = off) and `features.cache`
  (bool, off), folder `paths.cache` (default `data/cache`, git-ignored). Both are **off by default**, so the
  baseline and every benchmark keep measuring real compute.
* **Prefetch:** N loader threads run *load* for the next N images while the main thread computes the current one;
  output order is unchanged and unreadable images are still skipped. It works because ctypes (C++ backend),
  PIL and OpenCV release the GIL. `run.json` records `load_wait_s` (load time *not* hidden) and `descriptor_s`.
* **Cache:** key = SHA-256 of the image bytes, folder tag = hash of feature spec, backend (+ C++ library version),
  grid/resize and NumPy / scikit-image / OpenCV / Pillow versions. A hit skips decode, resize and compute; any
  change that could alter the numbers lands in a new folder. Entries are written atomically; a damaged entry is
  recomputed. `run.json` records `cache_hits` / `cache_misses`. Delete `data/cache/` to clear it.
* **Measured** (Ryzen 5 3500U laptop, 24 train images, C++ backend v1.1, configurations interleaved):

  | Configuration | ms / image | load wait (ms / img) | Speed-up |
  |---|---:|---:|---:|
  | no prefetch (baseline) | 705 | 298 | 1.00× |
  | prefetch 1 | 590 | 103 | 1.20× |
  | prefetch 2 | 590 | 26 | 1.20× |
  | prefetch 3 | 554 | 25 | 1.27× |
  | prefetch 2 + OpenMP 6 threads | 507 | 18 | **1.39×** |
  | cache cold (prefetch 2, 24 writes) | 533 | – | 1.32× |
  | cache warm, no prefetch (24 hits) | 5 | – | **~140×** |

  Python backend (holds the GIL in compute): prefetch 1 gives only 1.09×.
* **Interpretation:** prefetch hides almost all load latency (wait 298 → 26 ms), but on 4 physical cores with a
  15 W power limit the loader threads take CPU time from OpenMP, so wall time improves less than the hidden
  latency; leaving cores for the loaders (OpenMP 6 t) is best. On a machine with spare cores the gain approaches
  (load + compute) / max(load, compute). The cache costs nothing measurable when cold (hash ≈ 2 ms, write
  1.7 MB per image) and removes extraction almost entirely on re-runs.
* **Recommended:** `-o features.backend=cpp -o features.prefetch=2 -o features.n_threads=6` for timing runs;
  add `-o features.cache=true` for development re-runs (never for benchmarks).

### E1c: remove repeated work in descriptors

* **Evidence.** First `descriptor_benchmark.py` run (2 images, 3 repeats, CPU already warm; indicative), cost per image:

  | Step | ms / image | Share |
  |---|---:|---:|
  | LBP (2 scales) | 351 | 26 % |
  | HSV histograms + moments | 244 | 18 % |
  | HOG | 241 | 18 % |
  | Gabor (8 filters) | 211 | 16 % |
  | resize 800×600 + gray | 160 | 12 % |
  | edge / stats / decode / shape | 129 | 10 % |

  `profile_lines.py` shows `cv2.filter2D` is ≈ 64 % of the Gabor time; the rest is mostly kernel construction,
  which is repeated for every tile (8 × 64 × 390 ≈ 200 k identical kernels). Four descriptors each recompute
  `(tile * 255).astype(uint8)`, and `rgb2hsv` runs per tile.
* **Concept:** loop-invariant code motion; "optimise the serial code before parallelising it" (Wk 3 measure → optimise → re-measure).
* **Where:** `features/descriptors.py`, `features/extractor.py`.
* **Changes that keep features bit-identical** (allowed under the feature contract):
  1. Build the 8 Gabor kernels once (module level).
  2. Convert gray → uint8 **once per image** and slice tiles from it (pixel-wise operation, so the result is identical).
  3. Run `rgb2hsv` **once per image** and slice tiles (pixel-wise, identical).
* **Considered and rejected:** computing LBP / Sobel / Canny / Gabor on the whole image and slicing. These are
  neighbourhood operations, so tile-border pixels would differ, the features would change, and the model contract
  (`FEATURE_SPEC_VERSION`) would break. This is a good viva example of a speedup that is *not* allowed.
* **Expected:** a moderate serial gain (estimate: part of the HSV and Gabor shares). Most importantly, it becomes the new
  **best serial** reference for E2 speedups.
* **Gate:** `np.array_equal` with the old features (bit-identical).

### E2: process-pool parallel feature extraction (main lever)

* **Evidence:** ≈ 400 s serial; one core busy (confirm with `resource_monitor.py`); 390 independent tasks of ≈ 1 s.
* **Concept:** shared-memory data parallelism with *processes* (the GIL rules out threads for this mixed Python/C code);
  coarse-grained decomposition (1 task = 1 image); scheduling is the OpenMP `schedule(static|dynamic, chunk)` analogue.
* **Where:** new `features/parallel.py`; `pipeline.run_extract` chooses the backend from `execution.backend` / `execution.workers` (new config section).
* **Sketch:**
  ```python
  # features/parallel.py
  import math, multiprocessing as mp, os
  import numpy as np
  from cricket_detector.features.descriptors import N_FEATURES
  from cricket_detector.features.extractor import extract_image_features

  def _init_worker() -> None:
      import cv2
      from threadpoolctl import threadpool_limits
      cv2.setNumThreads(1)          # no OpenCV thread pool inside each worker
      threadpool_limits(1)          # no BLAS threads inside each worker

  def _task(item):
      index, path = item
      return index, extract_image_features(path)

  def extract_parallel(paths, workers, schedule="dynamic", chunksize=1) -> np.ndarray:
      os.environ.setdefault("OMP_NUM_THREADS", "1")        # inherited by spawned children
      X = np.empty((len(paths) * 64, N_FEATURES), dtype=np.float64)
      with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
          if schedule == "static":                         # one block per worker
              it = pool.imap(_task, enumerate(paths), chunksize=math.ceil(len(paths) / workers))
          else:                                            # work queue
              it = pool.imap_unordered(_task, enumerate(paths), chunksize=chunksize)
          for index, feats in it:                          # results tagged by index -> order-independent
              X[index * 64:(index + 1) * 64] = feats
      return X
  ```
* **Measure:**
  `run_benchmark.py --experiment E2 --command "extract --split train" --sweep execution.workers=1,2,4,6,8,10,12 --sweep execution.schedule=static,dynamic`,
  then `scaling_analysis.py --param execution.workers --workers --plot`; `resource_monitor.py` heat map shows P- vs E-core usage.
* **Expected (hypothesis):** near-linear speedup for the first workers, flattening beyond the P-cores (E-cores are slower,
  shared L3/memory bandwidth, 15 W limit). Dynamic scheduling should beat static because a static block on an E-core
  finishes last (load imbalance `t_max / t_min`). Karp–Flatt `e(p)` rising with p would indicate overhead (spawn, pickling ~0.8 MB results).
* **Risks:** Windows `spawn` requires workers in importable modules (done: `extract_image_features` is a pure module function)
  and the `if __name__ == "__main__"` guard (the CLI entry point already has it). RAM: each worker holds one image (~10 MB). Fine.
* **Gate:** `np.array_equal(X_parallel, X_serial)`. Add `tests/test_parallel.py` on the synthetic images.

### E3a: parallel trees inside RFE *(ready now)*

* **Evidence:** `train.selection` = 258 s on 1 core.
* **Concept:** RFE iterations have a **loop-carried dependency** (iteration k ranks the features left by k−1), so they cannot
  run in parallel. Parallelism must come from *inside* each iteration: the 50 independent trees of each forest.
  With 50 trees on ≤ 12 workers, granularity is fine.
* **Run:** `python tools/benchmarking/run_benchmark.py --catalog E3a` (sweeps `rfe_n_jobs` = 1, 2, 4, 8, 12)
* **Expected:** large reduction of `train.selection`; flattening as p approaches the tree count per worker and the E-cores.
* **Gate:** RandomForest results are deterministic for a fixed `random_state` regardless of `n_jobs`, so the selected features must be identical.
* **Status: done.** Measured on the Ryzen 5 3500U laptop (`select_features` on the 3,840 × 3,290 smoke training
  matrix, core counts interleaved, median). Selected features, RFE support and ranking were **identical** in every run:

  | `rfe_n_jobs` | smoke settings, k=200 → 80 (s) | speed-up | full settings, k=500 → 250 (s) | speed-up |
  |---:|---:|---:|---:|---:|
  | 1 (Sem-1) | 12.07 | 1.00× | 44.01 | 1.00× |
  | 2 | 7.44 | 1.62× | 25.34 | 1.74× |
  | 4 | 4.61 | 2.62× | 15.82 | 2.78× |
  | 8 | 3.55 | 3.40× | 12.09 | 3.64× |

  8 threads beats 4 on 4 physical cores: tree building is memory-bound, so SMT helps. Trees run in threads (the
  forest's GIL-free Cython code), so there is none of the worker start-up cost seen in cross-validation.
  `configs/experiments/optimised.yaml` and `smoke_optimised.yaml` set `rfe_n_jobs: -1`; the default stays `null`.

### E3b: SVC kernel cache *(ready now)*

* **Evidence:** 9,084 balanced rows, so 7,267 in the training split and ≈ 5,814 per CV training fold. libsvm caches
  kernel rows as float32: the full kernel is 7,267² × 4 B ≈ 211 MB for the final fit (just above the 200 MB default)
  and ≈ 135 MB per CV fold (already fits).
* **Concept:** memory hierarchy: trade RAM for recomputation.
* **Run:** `run_benchmark.py --catalog E3b` (`cache_size` = 200, 500, 1000, 2000).
* **Expected (hypothesis):** **little or no gain.** The arithmetic above predicts that the cache already holds most of
  the kernel. This is a useful "predicted not to help, measured to confirm" experiment for the report. RAM per CV
  process grows (×5 processes), so watch peak RSS.

### E3c: probability only for the final refit

* **Evidence:** `probability=True` makes every SVC fit run an internal 5-fold Platt-scaling CV, roughly 6× the fits, while
  `predict()` (used for the CV score) does not use probabilities at all.
* **Where:** `modeling/trainer.py`: build SVC with `probability=False` for `cross_val_score`; after choosing the best model,
  `model.set_params(probability=True).fit(X_train, y_train)` if it is the SVC.
* **Measure:** `E3c-cost` (ready) shows the cost; after the change compare `train.cv.SVC-RBF`.
* **Gate:** CV scores identical (predict is independent of `probability`); final bundle unchanged in behaviour.
* **Note:** scikit-learn 1.9 deprecates `SVC(probability=True)` (removed in 1.11). The long-term replacement is
  `CalibratedClassifierCV(SVC(), ensemble=False)`, which also fits only once for the final model.

### E3d: BLAS / OpenMP threads *(ready now)*

* **Run:** `run_benchmark.py --catalog E3d` (`OMP_NUM_THREADS` = 1, 2, 4, 8, 12).
* **Expected:** small (PCA/scaling < 1 s today). Worth one data point to show *why* it is not a priority (Amdahl: optimise what dominates).

### E4: nested parallelism / oversubscription *(ready now)*

* **Evidence:** baseline runs `cross_val_score(n_jobs=-1)` (5 processes) around RandomForest(`n_jobs=-1`, 12 threads each).
* **Concept:** nested parallel regions; oversubscription (more runnable threads than cores → context switches, cache thrashing).
  joblib/loky partially protects against it; **measure, do not assume**.
* **Run:** `run_benchmark.py --catalog E4` (cv_n_jobs ∈ {1, 2, 5} × rf n_jobs ∈ {1, 2, 6, 12}); add `resource_monitor.py` to record peak thread count.
* **Deliverable:** heat map (outer × inner → `train.cv.RandomForest` time). Flattening (params × folds) into one task list is the OpenMP `collapse(2)` idea and leads to E6b.

### E6a: MPI distributed feature extraction

* **Concept:** distributed memory; rank 0 broadcasts the work list, every rank takes a cyclic slice, results are gathered.
  Parallel time = slowest rank (`reduce(MAX)`), imbalance = `t_max / t_min`.
* **Where:** new `features/mpi_backend.py`; launched as `mpiexec -n P python -m cricket_detector extract -o execution.backend=mpi`.
* **Sketch:**
  ```python
  from mpi4py import MPI
  comm = MPI.COMM_WORLD; rank, size = comm.Get_rank(), comm.Get_size()
  paths = comm.bcast(paths if rank == 0 else None, root=0)          # MPI_Bcast
  mine = list(range(rank, len(paths), size))                        # static cyclic decomposition
  t0 = MPI.Wtime()
  local = np.stack([extract_image_features(paths[i]) for i in mine]) if mine else np.empty((0, 64, N_FEATURES))
  elapsed = MPI.Wtime() - t0
  parts = comm.gather((mine, local), root=0)                        # MPI_Gather (pickled)
  t_max = comm.reduce(elapsed, op=MPI.MAX, root=0); t_min = comm.reduce(elapsed, op=MPI.MIN, root=0)
  if rank == 0:                                                     # assemble in original order
      X = np.empty((len(paths), 64, N_FEATURES))
      for indices, block in parts:
          X[indices] = block
      # ... then write the feature table exactly as the serial path does
  ```
  Only rank 0 writes files and the `run.json`.
* **Expected:** on one laptop, similar to or slightly slower than E2 (same cores + message passing; ~0.8 MB per image gathered).
  The value is the model that scales to multiple nodes, plus measured communication cost (`mpi_hello.py` latency/bandwidth).
* **Variants to compare:** pickled `gather` vs buffer-based `Gatherv` of NumPy arrays (no pickling).

### E6b: MPI distributed hyper-parameter search

* **Concept:** task farming; flatten `params × folds` (e.g. 9 SVC configs × 5 folds = 45 tasks) and distribute cyclically; gather scores; rank 0 picks the best and refits.
* **Compare with:** `GridSearchCV(n_jobs=P)` on the same grid (shared memory). Same best parameters required.

### E7: strong and weak scaling study

* Strong: fixed 326 images, p = 1…12 (E2 and E6a). Weak: `data.train_subset = 32 × p`.
* Report speedup, efficiency (linear axis 0–1), Karp–Flatt per p, the Amdahl fit, and how scaling relates to the P/E-core boundary.

### E8: inference throughput and latency

* Test-set extraction with the E2 backend; batch `predict` on all 4,096 tiles vs per-image calls; per-image latency p50/p99;
  images/min vs the Sem-1 claim (~100 images/min). Ties to Week 12 (latency vs throughput, batching).

### Stretch goals

* **S1, Numba `prange`:** rewrite `hsv_color_features` + `statistical_features` for all 64 tiles in one `@njit(parallel=True)`
  kernel. Demonstrate the shared-histogram **race** and fix it with per-thread private histograms + reduction (the OpenMP lecture pattern).
* **S2, MPI master–worker:** rank 0 hands out images on request (`send`/`recv`), which gives dynamic scheduling across ranks.
* **S3, multi-node:** run E6a on 2+ nodes with Slurm (`sbatch`, `srun --mpi=pmix`); weak scaling across nodes.
* **Quality (not HPC):** fit selection/SMOTE/PCA inside each CV fold (`imblearn.pipeline.Pipeline`) to remove the optimistic hold-out bias. Apply to baseline and optimised runs alike.

---

## 3. Recommended order (Amdahl-driven)

1. **E0** controlled baseline (warm-up + 3) → stage breakdown → Amdahl ceilings.
2. **E3a** (free, big): parallel RFE trees.
3. **E1c → E1a → E1b**: best serial version and no text I/O. This raises the Amdahl ceiling for everything after.
4. **E2** process pool + scheduling study → **E7** strong/weak scaling.
5. **E4 / E3b / E3c / E3d** training knobs.
6. **E6a / E6b** MPI, then **E8** if time allows.

## 4. Things not to do

* Do not parallelise before removing serial waste. Measure speedup against the best serial code.
* Do not use threads for the descriptor loop (GIL), and do not nest pools without limiting inner threads.
* Do not change feature definitions while optimising. Speed work must keep the outputs identical.
* Do not compare numbers across laptops, or numbers taken under a profiler.
* Do not run sweeps sequentially on a 15 W laptop. Interleave them (thermal drift is real; see observation 4).
