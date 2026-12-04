# Plan: which HPC techniques from the course to apply, and in what order

**Status: plan only, nothing implemented yet** (22 Nov 2026).
**Update 28 Nov 2026:** on all augmented images the SVC is 67 % of the optimised run, so the next steps are in
[OPTIMISATION_PLAN_AUGMENTED.md](OPTIMISATION_PLAN_AUGMENTED.md).
**Sources:** the course folder `C:\Sushant\IITB-EPGD\Sem-III\HPC` (week folders, capstone proposal, submission guidelines)
and the measured runs in `results/runs/`.
Per-experiment details are in [docs/hpc/HPC_IMPROVEMENTS.md](../docs/hpc/HPC_IMPROVEMENTS.md). The commands for running
and analysing the experiments are in [step 6](06_hpc_experiments_and_performance.md). The dates are in
[docs/hpc/PROJECT_PLAN.md](../docs/hpc/PROJECT_PLAN.md).

## 1. Starting point: where the time goes

Time-to-solution of `cricket-detector run-all`. The 21 Nov run is the cleanest one we have. It will be replaced by the E0 median.

| Group | Stages | 21 Nov (s) | Share | CPU/wall | Bound |
|---|---|---:|---:|---:|---|
| Feature extraction | `extract.train`, `extract.test` | 403 | 40 % | ≈ 1.2 | compute, 1 core (Python tile loop) |
| RFE feature selection | `train.selection` | 258 | 25 % | ≈ 0.96 | compute, 1 core (RFE forest has no `n_jobs`) |
| CSV text I/O | `*.write`, `*.read`, `label.write` | 239 | 24 % | ≈ 0.95 | CPU-bound text conversion, not the disk |
| Model CV + fits | `train.cv.*`, `train.fit.*` | 74 | 7 % | worker processes | compute, ≤ 5 processes |
| Prediction, overlays, misc | `predict.*`, `mark.*` | 37 | 4 % | ≈ 1.0 | compute, 1 core |
| **Total** | | **1,010 (16.8 min)** | | | |

* The three big blocks are each **serial**, and together they are 90 % of the run.
* **Amdahl ceilings today:** parallelising extraction alone gives at most **1.66×**; extraction + RFE together, at most **2.89×**.
  So the serial CSV I/O has to go **before** the parallel work pays off.
* **Machine state:** the same code took 19.7 min and then 28.9 min on 22 Nov, on battery with background apps running.
  RFE alone went from 258 s to 793 s. Every benchmark must be run plugged in and in a controlled state. The
  Week 1 slide *Power and Energy* explains why.

## 2. Course map: which week provides which technique

| Week (folder → file) | Topics we use | Applied as |
|---|---|---|
| **1**: `week1/Week 1 - Faculty Sessions.pdf`, `week1/cache_locality.c`; full deck in `week2/week 2_hpc_fundamentals.pdf` | memory hierarchy, caches and locality, row vs column layout, latency vs bandwidth, *Is it compute-, memory- or I/O-bound?*, *How to time correctly*, *Power and Energy*, *Threads versus Processes*, granularity, load balancing, embarrassingly parallel, Amdahl / Gustafson, roofline | E0 rules, bottleneck memo, E1a, E1b, choosing processes rather than threads for E2 |
| **2**: `week2/amdahl_gustafson.py`, `week2/training_cost_calculator.py` | speedup prediction from a measured fraction f | the Amdahl prediction before any change |
| **3–4**: `week3_openmp.pdf` (same deck in both folders) | fork–join, *When is a loop parallelisable?* (loop-carried dependency), loop scheduling, controlling the number of threads, nested and collapsed loops, reductions, race conditions, histogram and stencil patterns, AoS vs SoA, kernel fusion, vectorisation and loop transformations, *Precision as a performance lever*, thread-scaling study, optimisation checklist, *When to stop optimising*, Numba | E1c, E1a, E2, E3a, E3d, E4, S1 |
| 5 | (empty: project week) | – |
| **6**: `Profilers.pdf` | sampling vs instrumentation, hardware counters, gprof / Valgrind, VTune hotspots and threading analysis, common profiling mistakes | py-spy (sampling), cProfile (instrumentation), line_profiler, tracemalloc, resource monitor; VTune optional |
| **9 / 11**: `week4_mpi.pdf` (same deck) | SPMD, rank and size, point-to-point, deadlock, collectives (bcast, scatter / gather, reduce, variable-size), cost of collectives, non-blocking and overlap, hybrid MPI + threads, `MPI_Wtime` | E6a, E6b, S2 |
| **10**: `MPI_Intro.pdf`, `MPI_Collective_communication.pdf`, `codes.zip` | MPI basics and collectives; the example codes include **MPI-IO** (`mpi_io_write.c`, `mpi_file_set_view.c`) and `mpi_comm_split.c` | E6a, **E6c (MPI-IO, new)** |
| **12**: `week5g_performance_scaling.pdf` | variance and honest numbers, roofline on a laptop, Amdahl with overhead (optimal p), Karp–Flatt, Universal Scalability Law, strong vs weak scaling, stragglers, isoefficiency, *How to fool the masses* | E7, the final comparison E5, the report |
| **12**: `inference.pdf` | inference metrics, batching, the latency–throughput curve, benchmarking inference correctly, CPU inference | E8 |

## 3. Techniques to apply, in order

The order follows the Amdahl argument and the Week 3 optimisation loop (measure → optimise → re-measure).
**Optimise the serial code first**, then quote every parallel speedup against the *best serial* version.

### Phase 0: measure before changing anything (Weeks 1, 6, 12)

| ID | Technique | Course | How | Done when |
|---|---|---|---|---|
| P0.1 | Controlled baseline **E0** | W1 *How to time correctly*, *Power and Energy*; W12 *Variance, noise and honest numbers* | plugged in, power mode *Best performance*, apps closed, `preflight.py` clean; `run_benchmark.py --catalog E0` (1 warm-up + 3 repeats) | median time-to-solution with spread < 10 % |
| P0.2 | **Bottleneck memo**: label each stage compute-, memory- or I/O-bound | W1 bound classification; W6 sampling vs instrumentation | py-spy, cProfile, line_profiler, tracemalloc, resource monitor ([step 5](05_profiling.md)) | one page: stage → function → line → bound |
| P0.3 | **Amdahl prediction** before optimising | W1 / W12 Amdahl, Gustafson; `week2/amdahl_gustafson.py` | `tools/analysis/amdahl_calculator.py` on the E0 run | predicted ceiling per plan |
| P0.4 | *(optional)* hardware counters and a roofline point | W6 VTune; W12 *Measuring a roofline on a laptop* | Intel VTune hotspots and threading on the i7-1355U; place Gabor `filter2D` on the laptop roofline | evidence for "compute- vs memory-bound" |

### Phase 1: optimise the serial code (Weeks 1, 3)

| ID | Technique | Course | Where in the code | Target | Correctness gate |
|---|---|---|---|---|---|
| **E1b** | **Binary storage**: `.npy` matrix + small metadata file instead of the 1.2 GB CSV | W1 memory hierarchy, I/O-bound, latency vs bandwidth | `data/io.py`, `features/extractor.py`, `data/labeling.py`, `modeling/trainer.py`, `inference/predictor.py` | CSV I/O 239 s → **≈ 20 s** | float64 `.npy` gives bit-identical features |
| **E1a** | **Contiguous float32 matrix** (no 3,293-column DataFrame) | W1 caches and locality (`cache_locality.c`); W3 *AoS vs SoA*, *Precision as a performance lever* | `features/extractor.py`, `modeling/trainer.py` | matrix 549 → 275 MB; lower peak RSS; small speed-up | F1 within ±0.01 (RFE ties may reorder) |
| **E1c** | **Loop-invariant hoisting**: build the Gabor kernels once instead of per tile, and convert to uint8 once per tile | W3 vectorisation and loop transformations, kernel fusion, optimisation checklist | `features/descriptors.py` | `extract.*` −10 to 20 % (confirm with `descriptor_benchmark.py` + line_profiler) | features bit-identical |
| **E3c** | **Remove redundant work**: `probability=False` during CV, `True` only for the final refit | W3 optimisation checklist (remove work before parallelising) | `modeling/models.py`, `modeling/trainer.py` | `train.cv.SVC-RBF` 44 s → ≈ 10 s | CV scores identical (`f1_weighted` uses `predict`, which `probability` does not change; verify) |

### Phase 2: shared-memory parallelism on one laptop (Weeks 1, 3–4)

These are the OpenMP concepts from weeks 3 and 4. They are realised with **processes** (`concurrent.futures`, joblib/loky) because the Python
tile loop holds the GIL (W1 *Threads versus Processes*). The library thread pools (BLAS, RandomForest) are tuned through their `n_jobs`
and thread-count settings.

| ID | Technique | Course | How | Target | Gate |
|---|---|---|---|---|---|
| **E3a** | **Parallel trees inside RFE** *(ready: config only)* | W3 *When is a loop parallelisable?*: the RFE rounds have a loop-carried dependency, so parallelise **inside** a round (50 independent trees) | `-o training.feature_selection.rfe_n_jobs={1,2,4,8,12}` (`--catalog E3a`) | 258 s → **≈ 70–90 s** | same selected features (RF is deterministic for a fixed `random_state` regardless of `n_jobs`) |
| **E2** | **Process-pool feature extraction** over images + **scheduling study** | W1 embarrassingly parallel, granularity, load balancing; W3 loop scheduling (static vs dynamic, chunk size); W12 stragglers (2 P + 8 E cores) | new `execution` config: backend, workers, schedule, chunk size | 403 s → **≈ 80–110 s** | features identical to serial |
| E4 | **Nested parallelism / oversubscription** study *(ready)* | W3 nested and collapsed loops, controlling the number of threads | `cv_n_jobs` ∈ {1, 2, 5} × RF `n_jobs` ∈ {1, 2, 6, 12}; resource monitor for the thread count. Optional: flatten (model × fold) into one task list, the `collapse(2)` idea | best pair; thread count ≤ 12 | same CV scores |
| E3d | **BLAS / OpenMP thread count** *(ready)* | W3 controlling the number of threads | `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` ∈ {1 … 12} | small gain in SMOTE / PCA / SVC | same F1 |
| E3b | **SVC kernel cache** *(ready)* | W1 memory hierarchy | `cache_size` 200 → 2000 MB | small gain in SVC fits | same F1 |
| S1 | *(stretch)* **Numba `prange` kernel** for the HSV / LBP histograms | W3 histogram pattern, race condition → private histograms + reduction, *CUDA Python with Numba* | `@njit(parallel=True)` per-tile histograms | worth more for teaching than for speed | histograms equal |

### Phase 3: distributed memory with MPI (Weeks 9–11, Week 10 codes)

> **Superseded on 1 Dec 2026** by [MPI_PLAN.md](MPI_PLAN.md) (items D0–D10), which is based on the Phase B profile. MPI
> across two laptops, step by step: [08_mpi_two_laptops.md](08_mpi_two_laptops.md).

Uses `mpi4py` + MS-MPI on Windows, or OpenMPI on WSL2 ([tools/mpi/README.md](../tools/mpi/README.md)). On one laptop MPI uses
the same cores as E2. Its value is the distributed-memory model and the route to more nodes. Expect it to roughly match E2.

| ID | Technique | Course | How | Measure |
|---|---|---|---|---|
| **E6a** | **MPI feature extraction (SPMD)** | W9 SPMD, rank and size, collectives; W10 bcast / scatter / gather / reduce | rank 0 `bcast`s the file list and config → cyclic split of images → `Gatherv` of NumPy blocks (variable-size, no pickling) → `reduce(MAX/MIN)` of timings for load imbalance; `MPI.Wtime` | `mpiexec -n {1,2,4,8,10,12}`: time, imbalance t_max / t_min, vs E2 |
| E6c | **MPI-IO parallel write** *(new, from the Week 10 example codes)* | W10 `mpi_io_write.c`, `mpi_file_set_view.c` | each rank writes its rows directly into one binary feature file at its own offset (`File.Write_at_all`) instead of gathering to rank 0; builds on E1b | gather + write vs collective write |
| E6b | **MPI task farm** for the hyper-parameter search / (model × fold) tasks | W9 collectives, cost of collectives; W10 scatter / gather | split the parameter × fold task list over ranks; compare with `GridSearchCV(n_jobs=P)` | same best parameters; time vs P |
| S2 | *(stretch)* master–worker **dynamic scheduling** with point-to-point | W10 Send / Recv, deadlock and its fixes | rank 0 hands out images on request | compare with the static split in E6a |

### Phase 4: scaling analysis and final comparison (Weeks 2, 12)

| ID | Technique | Course | How |
|---|---|---|---|
| **E7** | **Strong and weak scaling** of E2 (and E6a) | W12 strong vs weak scaling, Karp–Flatt, Amdahl with overhead (optimal p), Universal Scalability Law, stragglers, isoefficiency | strong: 326 images, p = 1, 2, 4, 6, 8, 10, 12; weak: 32 images per worker. Report speedup, efficiency, Karp–Flatt e(p), the P-core → E-core knee, and a USL fit (contention σ, coherency κ) |
| **E5** | **Best configuration end to end vs E0** | W12 *How to fool the masses*: baseline = best serial, medians, spread, same machine, power state recorded | `perf_compare.py compare --before E0 --after E5`; F1 gate ±0.01 and grid check |
| E8 | *(optional)* **inference throughput and latency** | W12 inference: metrics, batching, the latency–throughput curve, benchmarking inference correctly | images/min vs the Sem-1 claim (~100/min); p50 / p99 per image; batched vs per-tile predict; workers sweep |

## 4. Expected result (a hypothesis to test, not a promise)

| Group | 21 Nov (s) | Techniques | Target (s) |
|---|---:|---|---:|
| Feature extraction | 403 | E1c + E2 | ≈ 90 |
| RFE feature selection | 258 | E3a | ≈ 75 |
| CSV text I/O | 239 | E1b (+ E1a) | ≈ 20 |
| Model CV + fits | 74 | E3c, E4, E3b, E3d | ≈ 40 |
| Prediction, overlays, misc | 37 | (E8) | ≈ 35 |
| **Total** | **1,010** | | **≈ 260 (≈ 3.9×)** |

After E1b and E3c the serial remainder is about 97 s, so the Amdahl ceiling for parallelising extraction + RFE rises from
2.89× to about 10× against the baseline. The capstone proposal warns against promising a speed-up in advance. A measured
and explained negative result (for example, E-cores limiting E2, or MPI matching the pool) is valid and good viva material.

## 5. Course topics that do not apply here, and why (useful for the viva)

| Topic (week) | Why not |
|---|---|
| GPUs, CUDA, Nsight, Triton, OpenMP offload, tensor cores (W1, W3, W6) | no GPU on the laptop; the models are CPU scikit-learn estimators |
| Data-parallel training, all-reduce, DDP / Horovod, ZeRO, tensor / pipeline parallelism (W9, W12) | no gradients to synchronise; each model trains in seconds to minutes on one machine |
| LLM serving: KV cache, vLLM, TensorRT, quantisation (W12) | not an LLM; inference is about 23 s for the training set |
| Slurm and multi-node clusters (W1) | one laptop; only a stretch goal (S3) if cluster access appears |

## 6. Schedule and priorities

This fits the day-by-day plan in [docs/hpc/PROJECT_PLAN.md](../docs/hpc/PROJECT_PLAN.md):

| Days | Dates | Phase |
|---|---|---|
| 1–2 | Mon 23 – Tue 24 Nov | Phase 0: E0 + bottleneck memo + Amdahl prediction |
| 3–5 | Wed 25 – Fri 27 Nov | Phase 1 (E1c, E1a, E1b, E3c) and, in parallel, the ready sweeps E3a, E3b, E3d, E4 |
| 5–6 | Fri 27 – Sat 28 Nov | Phase 2: E2 process pool + scheduling study |
| 7 | Sun 29 Nov | checkpoint: E5 (best single-node configuration) vs E0 |
| 8–9 | Mon 30 Nov – Tue 1 Dec | Phase 3: E6a, then E6c / E6b |
| 10 | Wed 2 Dec | Phase 4: E7 scaling study (overnight) |
| 11–13 | Thu 3 – Sat 5 Dec | code freeze, slides, rehearsal |
| 14 | **Sun 6 Dec** | presentation; report and code afterwards |

* **Minimum, never cut:** E0 + bottleneck memo + E1b + E3a + E2 + quality gate. That meets the guidelines' "baseline, profiling,
  at least two measured optimisations".
* **If behind, cut in this order:** E8 → S1 / S2 → E6c → E6b → E4 (keep 2 points) → weak scaling.

## 7. Rules for every experiment

1. One change at a time (an ablation), on the same benchmark laptop, plugged in, with `preflight.py` clean.
2. 1 warm-up + 3 repeats; report the median and the spread; investigate any spread above 10 %.
3. Quality gate: hold-out F1 within ±0.01 of 0.9014. Where the change should not alter the numbers, features must be bit-identical.
4. Record every result, including the ones that did not help, in [RESULTS_LOG.md](RESULTS_LOG.md).
