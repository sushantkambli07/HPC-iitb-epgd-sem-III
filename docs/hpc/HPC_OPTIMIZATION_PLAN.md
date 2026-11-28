# HPC optimisation plan for cricket-detector (built from the course lecture material)

| | |
|---|---|
| **Status** | plan for team sign-off, 25 Nov 2026. **Revised 27 Nov 2026 after Phase 0 profiling** (see "What changed"). **Implemented 27 Nov 2026**: see "Implementation status" below and [HPC_CONCEPTS_IN_CODE.md](HPC_CONCEPTS_IN_CODE.md) |
| **Basis** | only the course material in `lecture-doc/` plus the project source code and measurements on our benchmark laptop |
| **Presentation** | Sun 6 Dec 2026: 7 min talk + 3 min viva (60 %). Report + code after the talk (40 %) |
| **Rule for every number** | marked *measured* or *hypothesis*. Hypotheses are tested, never presented as results |

---

## What changed in the 27 Nov revision (and why)

Phase 0 profiling ([PROFILING_RESULTS.md](PROFILING_RESULTS.md)), two more baseline runs and one full run on the new
augmented dataset (2,282 train / 576 test images) changed the plan as follows:

| # | Change | Evidence | Section |
|---|---|---|---|
| R1 | **S1 and S2 downgraded** to "cheap, small, measured to confirm" (< 5 % of extraction, not 10–20 %) | Gabor kernel construction is 4.7 % of Gabor time; L1D miss rate is only 2.5 %; the hot work is inside library kernels | §7 Phase 1 |
| R2 | **Parallel speed-up hypotheses lowered** from ≈ 5× to **3.5×** (6 cores) for extraction and RFE | GEMM on all 12 threads is only **2.7×** one thread: the laptop's power budget, SMT and slower Zen 5c cores cap throughput | §4, §5.3 |
| R3 | **New S5: persistent pool + lazy imports** | every new Python process spends **≈ 1.8 s importing** pandas, sklearn, scipy, matplotlib (12 % of a 20-image extraction; **≈ 27 % of all sampled CPU time** in the 40-image `run-all` profile) | §7 Phase 1 |
| R4 | **New S6: larger SVC kernel cache** | `train.fit.SVC-RBF` is single-core and grows super-linearly with the data (9.9 s → 1,532 s); libsvm's 200 MB cache holds ≈ 1 % of the kernel rows on the augmented data | §7 Phase 1 |
| R5 | **P5 (SVC calibration only once) raised to "must do"**; inference (I1) raised to P1 for the augmented data | on the augmented data, SVC CV + fit + inference = **3,830 s (32 %)**, the largest group | §5.5, §7 |
| R6 | **Rejected: replacing SVC's calibration** with a parallel `CalibratedClassifierCV` | the final labels depend on the probabilities (margin rule in `inference/predictor.py`), so changing the calibration can change labels | §8 |
| R7 | **Measurement rules tightened** | three runs of the same code took **510 s, 698 s and 748 s**, every stage ≈ 1.4× slower together; in the 3.3 h augmented run, the CPU-seconds per image doubled | §5.4, §9.2 |
| R8 | **Two datasets, two roles**: original = primary benchmark; augmented = size-scaling study and headline demo | 8.5 min vs 3.3 h per run; F1 not comparable between them | §5.5, §9.1 |
| R9 | **"Why it will work"** subsection added to every phase: mechanism + measured evidence + what would prove it wrong | requested for the report and viva | §7 |
| R10 | New tooling: `tools/profiling/profile_run_all.py` + [PROFILING_RUNBOOK.md](PROFILING_RUNBOOK.md) | one command profiles `run-all` before and after each change | §9 |

---

## Implementation status (27 Nov 2026)

Every item is behind a config switch: `configs/default.yaml` = B0 (unchanged behaviour), `configs/hpc.yaml` = F.
Code locations, concepts and the profiling number each item moves are in
[HPC_CONCEPTS_IN_CODE.md](HPC_CONCEPTS_IN_CODE.md). Inline comments in the code start with `[HPC <ID>]`.

| Items | Status | Gate |
|---|---|---|
| S1, S2, S4, S5, S6; P1, P2, P3, P4, P5 (+ P5b refit only the winner), P6; I1 | **implemented, tested** | bit-identical features, identical CV scores, grid and F1 (tests + real-image check) |
| S3 float32 | implemented, **off** in `hpc.yaml` | needs the F1 gate on the full data |
| M1, M2 (MPI) | implemented, **not run** | no MPI runtime on the laptop; test skips until `mpiexec` exists |
| P7, A1–A7 | experiments ready in `tools/benchmarking/experiments.yaml` | – |
| M3–M8, I2, I3, X1–X3 | not implemented | stretch / P2–P3 items |
| Official B0, F (warm-up + 3) | **to run next** | – |

First indicative result (single runs, 80 + 16 images): `run-all` **153.0 s → 39.0 s (3.9×)**, extraction 3.6×, RFE
4.0×, storage I/O ≈ 190×, with identical features, predictions and F1 (HPC_CONCEPTS_IN_CODE.md §4).

---

## Contents

0. [What changed in the 27 Nov revision](#what-changed-in-the-27-nov-revision-and-why)
1. [Where the plan comes from](#1-where-the-plan-comes-from)
2. [Objective and success criteria](#2-objective-and-success-criteria)
3. [The workload: what the program actually does](#3-the-workload-what-the-program-actually-does)
4. [The machine: hardware facts and what they predict](#4-the-machine-hardware-facts-and-what-they-predict)
5. [Starting point: measured baseline on this laptop](#5-starting-point-measured-baseline-on-this-laptop)
6. [Lecture concepts → places in our code](#6-lecture-concepts--places-in-our-code)
7. [The optimisation plan, phase by phase](#7-the-optimisation-plan-phase-by-phase)
8. [Considered and rejected](#8-considered-and-rejected)
9. [Before / after comparison protocol](#9-before--after-comparison-protocol)
10. [Documentation we will produce](#10-documentation-we-will-produce)
11. [Timeline to 6 December](#11-timeline-to-6-december)
12. [Risks](#12-risks)
13. [Housekeeping](#13-housekeeping)
14. [Appendix A: formula sheet](#appendix-a-formula-sheet)
15. [Appendix B: lecture file index](#appendix-b-lecture-file-index)

---

## 1. Where the plan comes from

Every technique below is taken from one of the course decks or code examples in `lecture-doc/`:

| Short name used here | File(s) | Main ideas we use |
|---|---|---|
| **[FUND]** | `Week 1 - Faculty Sessions.pdf`, `week 2_hpc_fundamentals.pdf`, `week1_online_material.pdf`, `week1_reference_mapping.pdf` | three ways a machine runs out (compute / memory / I/O), memory hierarchy and latency numbers, cache locality, SIMD, multicore + SMT, NUMA, false sharing, precision as a lever, threads vs processes, Amdahl / Gustafson, strong vs weak scaling, granularity, load balancing, embarrassingly parallel work, timing correctly, roofline, profiling, "measure → classify → change one thing → re-measure" |
| **[OMP]** | `week3_openmp.pdf` | fork–join, `parallel for`, scheduling (static/dynamic/guided, chunk), data scoping (shared/private), races, reduction vs atomic vs critical, sections/tasks, `collapse`, nested parallelism and oversubscription, thread pinning, ML kernels (reduction, histogram, stencil, GEMM tiling), AoS vs SoA, optimisation checklist, autotuning, thread-scaling study |
| **[MPI]** | `week4_mpi.pdf`, `MPI_Intro.pdf`, `MPI_Collective_communication.pdf` | distributed memory, SPMD, rank/size, send/recv, deadlock, collectives (bcast, scatter, gather, reduce, allreduce, allgather), α–β message model, derived datatypes, non-blocking overlap, persistent requests, hybrid MPI + threads, data-parallel training = map + allreduce, checkpointing |
| **[PERF]** | `week5g_performance_scaling.pdf` | step-time equation and "exposed" time, roofline (incl. hierarchical and network rooflines), Amdahl derivation with overhead term (optimal p), Gustafson, Karp–Flatt, Universal Scalability Law, isoefficiency, stragglers, scaling-study design, "how to fool the masses", overlap (hide → shrink → move) |
| **[PROF]** | `Profilers.pdf` | sampling vs instrumentation vs hardware counters, gprof / Valgrind / VTune / Nsight, profiling workflow, common profiling mistakes |
| **[INF]** | `inference.pdf` | latency vs throughput, p50/p99, batching raises arithmetic intensity, offline batch inference = shard + parallel tasks, quantisation / lower precision, layer fusion, export out of Python (ONNX), cost model |
| **[CODE]** | `codes/*.c`, `cache_locality.c`, `amdahl_gustafson.py`, `training_cost_calculator.py`, `train_from_scratch.py` | runnable patterns: OpenMP schedule + reduction (`prime_number_count_omp.c`, `pi_calc_omp.c`, `reduction_sum.c`), MPI scatter/gather/reduce/bcast, send/recv, MPI-IO (`mpi_file_*.c`, `mpi_io*.c`), one-sided RMA (`mpi_put.c`, `mpi_win_post.c`), `MPI_Comm_split`, derived types, hybrid MPI+OpenMP (`prime_number_count_mpi_omp.c`), cache demo, Amdahl/Gustafson calculator |

The course's central loop **[FUND]**, repeated in **[OMP]** and **[PERF]**, is the structure of this whole plan:

> **Measure** (time, utilisation) → **Classify** (compute-, memory- or I/O-bound) → **Change one thing** → **Re-measure**.

---

## 2. Objective and success criteria

**Problem.** `cricket-detector run-all` takes 390 cricket images and produces a trained tile classifier
(ball / bat / stump / background), predictions, a submission grid and overlay images. The code is a faithful,
almost entirely **serial** port of the Sem-1 notebooks.

**Objective.** Make `run-all` (time-to-solution) and its stages faster on one laptop with the techniques from the
course, **without changing the results**, and explain every gain or non-gain with the course's performance models.

| Criterion | Target | Type |
|---|---|---|
| Features unchanged | optimised feature matrix `np.array_equal` to the serial one (float64 paths); `np.allclose(rtol=1e-6)` only where lower precision is the deliberate change | hard gate |
| Model quality unchanged | hold-out weighted F1 within ±0.01 of the baseline run on the same laptop | hard gate |
| Same predictions | `group_03_output.csv` identical for deterministic paths | hard gate |
| Speed | *hypothesis (revised 27 Nov):* ≈ 3.5–4× faster end-to-end on both datasets (derived in §5.3 and §5.5); report whatever we measure | measured |
| Analysis depth | every change: evidence → concept → change → measurement → explanation | what the guidelines grade |

The submission guidelines state that evaluation focuses on *"the thoroughness and depth of your analysis rather than
only the absolute performance numbers"*. A measured and explained "this did not help" is a valid result.

---

## 3. The workload: what the program actually does

Derived from the source code and the data (no timing involved).

**Pipeline:** `extract` (train + test) → `label` → `train` → `predict` → `mark`.

| Quantity | Value | Consequence (lecture link) |
|---|---|---|
| Images | 326 labelled train + 64 test, all 800×600 RGB | 390 **independent** tasks → embarrassingly parallel [FUND] |
| Pre-processing per image | `skimage.resize` 600×800 → 800×600 (anti-aliased) + `rgb2gray` | part of the feature definition: must stay exactly as is |
| Tiles | 8×8 grid → 64 tiles of 100×75 px per image (24,960 tiles in total) | second, finer level of parallelism (granularity choice) [FUND] |
| Descriptors per tile | HOG 3,168 + LBP 28 + HSV 57 + edge 9 + shape 5 + stats 7 + Gabor 16 = **3,290** values | HOG is 96 % of the matrix |
| Train feature matrix | 20,864 × 3,290 float64 = **549 MB** (275 MB in float32) | memory traffic, I/O volume |
| Storage format | **CSV text**: train CSV ≈ 1.2 GB; written by `extract`, parsed + rewritten by `label`, parsed by `train` and `predict` | text formatting/parsing of ~69 M numbers, several times |
| Result per image | 64 × 3,290 × 8 B = **1.68 MB** | message size if images are farmed out to workers/ranks |
| Per-image working set | resized RGB float64 11.5 MB + gray 3.8 MB ≈ **15.4 MB** | about the size of the whole L3 cache (§4) |
| Per-tile working set | RGB 180 KB + gray 60 KB | fits in L2 (1 MB/core), not in L1 |
| Tiles in memory | `image[y0:y1, x0:x1]` **views**: row stride 4,800 B (gray) / 14,400 B (RGB) | strided, not contiguous access (`cache_locality.c`) |
| Repeated work in descriptors | 8 Gabor kernels rebuilt **per tile** (≈ 200,000 identical kernels); tile → uint8 recomputed in 4 descriptors; `rgb2hsv` per tile | loop-invariant code inside the hot loop [OMP §5] |
| Feature selection | SelectKBest 3,290 → 500, then RFE 500 → 250 in steps of 20 → **14 RandomForest(50 trees) fits** on 20,864 rows; `n_jobs` unset → **1 core** | each RFE step depends on the previous one: a **loop-carried dependency** [OMP] |
| Rebalancing + model | BorderlineSMOTE → 9,084 rows → RobustScaler → PCA (95 %) → 5-fold CV of RandomForest(200) and SVC-RBF | many independent fits (folds × models) |
| SVC | `probability=True`: every fit runs an internal 5-fold calibration, but CV scoring only calls `predict` | redundant work |
| Thread pools inside one process | OpenCV 12 threads, OpenBLAS 12 threads, joblib for CV and RF | nested parallelism / oversubscription risk [OMP] |

**Augmented dataset (added 27 Nov by the team, `tools/data/augment_dataset.py`).** Every labelled image is written in
7 versions (flips + photometric changes) and every test image in 9: **2,282 train + 576 test**. The images have the same
size (800×600), and the per-image extraction cost is the same (0.39 s per image for both, measured warm on 3 + 3 images). Everything that scales
with the number of rows grows ≈ 7×: train matrix ≈ 146,000 × 3,290 = **3.8 GB** in float64, CSV ≈ 8 GB of text.

**Granularity argument [FUND, PERF].** One image ≈ 0.6 s of compute (*measured*, §5) and returns 1.68 MB. Even at
1 GB/s through a pipe or MPI that is ~2 ms, so T_comm / T_comp ≈ 0.3 %. Image-level parallelism is **coarse-grained**:
it should scale until we run out of cores or memory bandwidth, not until communication dominates.

---

## 4. The machine: hardware facts and what they predict

| Item | Value | Source |
|---|---|---|
| CPU | AMD Ryzen AI 5 340: **6 cores / 12 hardware threads** (SMT), heterogeneous Zen 5 + Zen 5c cores | WMI (*measured*); core split to confirm from the AMD spec sheet |
| Caches | L1 480 KB total, **L2 6 MB (1 MB per core)**, **L3 16 MB shared** | WMI (*measured*) |
| Memory | 15.3 GB, one socket (single NUMA domain) | WMI (*measured*) |
| GPU | AMD Radeon 840M, integrated, shares system RAM, **no CUDA** | WMI |
| Software | Windows 11, Python 3.13.9, NumPy 2.5.5, scikit-learn 1.9.1, scikit-image 0.26, OpenCV 5.1, OpenBLAS | venv (*measured*) |
| Default thread pools | OpenCV = 12, OpenBLAS = 12 | `threadpoolctl` (*measured*) |
| Measured roofs | memory bandwidth β = **39.4 GB/s**; float64 GEMM π = **62 GFLOP/s** (1 thread), **166 GFLOP/s** (12 threads) | `tools/analysis/machine_roofs.py` |
| Installed for profiling | py-spy, line_profiler, snakeviz, **AMD uProf 6.0** (hardware counters) | checked |
| Not installed yet | MPI runtime (MS-MPI or WSL2 OpenMPI; `mpi4py` binding is present), C compiler, Numba | checked |

**Status of the predictions after Phase 0 (27 Nov):**

| # | Prediction | Status | Evidence |
|---|---|---|---|
| 1 | SMT gives less than cores | **supported** | GEMM: 12 threads = 2.7× one thread, far below 6× |
| 2 | dynamic beats static | open | needs the P1 sweep |
| 3 | L3 pressure grows with p | open; **not visible with one worker** | 1 worker: L1D miss 2.5 %, IPC 2.8 (compute-bound). Repeat uProf in the parallel run |
| 4 | oversubscription slows parallel runs | open | needs P3 |
| 5 | NUMA not relevant | confirmed | one socket |
| 6 | no CUDA | confirmed | – |
| 7 | thermals / power add noise | **strongly supported** | identical code: 510 s, 698 s, 748 s (§5.4) |

**Predictions from the hardware (to test, not to assume):**

1. **6 cores vs 12 threads [FUND: SMT].** Near-linear speedup up to ~6 workers. From 6 to 12 the gain is smaller,
   because SMT shares one core's execution units: it hides stalls but does not add arithmetic. Every scaling plot must mark **p = 6**.
2. **Heterogeneous cores [FUND: load balancing; OMP: schedule].** Zen 5c cores run at lower clocks, so an equal static
   split finishes late on the slow cores. Prediction: **dynamic scheduling beats static**.
3. **Working set ≈ L3 [FUND: memory hierarchy, memory wall].** Each worker touches ~15 MB per image and the L3 is
   16 MB shared. With several workers the L3 is overcommitted, so **time per image should grow with p**. This is a
   rising overhead that Karp–Flatt should expose [PERF].
4. **12 + 12 threads in every process [OMP: nested parallelism].** A pool of 12 processes could create ~288 threads
   on 12 hardware threads. Prediction: without limiting inner pools to 1 thread, parallel runs get **slower**.
5. **One socket [FUND: NUMA].** NUMA placement does not apply here. We say so instead of pretending to tune it.
6. **No CUDA [FUND/OMP GPU segments, INF].** The GPU techniques can be used as concepts (offload cost, batching,
   lower precision, roofline) but not run. See §8.
7. **Thin-and-light laptop thermals [PERF: noise].** Sustained load lowers clocks, so later runs look slower.
   Warm-up, repeats and interleaving are required (§9).

---

## 5. Starting point: measured baseline on this laptop

### 5.1 Per-descriptor cost (*measured*, 25 Nov, 3 images × 2 repeats, warm)

| Step | ms / image | Share |
|---|---:|---:|
| LBP (2 scales) | 166 | 27 % |
| HSV histograms + moments | 106 | 17 % |
| HOG | 93 | 15 % |
| resize + gray | 73 | 12 % |
| Gabor (8 filters) | 72 | 12 % |
| edge (Canny + Sobel) | 43 | 7 % |
| decode (PIL) | 27 | 4 % |
| stats | 22 | 4 % |
| shape | 6 | 1 % |
| **Total** | **≈ 607 ms / image** | ≈ 4 min serial for 390 images |

### 5.2 End-to-end stage breakdown (*measured*, single run, default config)

Run `20261125-013418-run-all-791ca9`, 25 Nov 2026, default config. This is **one run without warm-up**, enough to plan
with. The official B0 (warm-up + 3 repeats) is the first task of Phase 0.

| Stage | Wall (s) | Share | CPU / wall | Classification (first evidence) |
|---|---:|---:|---:|---|
| `extract.train` (326 images, 2.39 img/s) | 136.6 | 26.8 % | 1.54 | compute-bound, ~1.5 cores (OpenCV's internal threads) |
| `extract.test` (64 images) | 26.7 | 5.2 % | 1.57 | same |
| `extract.train.write` + `extract.test.write` (CSV) | 51.5 | 10.1 % | 1.0 | I/O: CPU-bound text formatting |
| `label.read` + `label.write` (parse + rewrite 1.2 GB CSV) | 55.5 | 10.9 % | 1.0 | I/O: text parse/format |
| `label.merge` (the actual labelling) | 0.3 | 0.1 % | – | trivial |
| `train.read` + `predict.*.read` (CSV parses) | 14.6 | 2.9 % | 1.0 | I/O |
| **`train.selection`** (SelectKBest + RFE, 14 forests) | **175.7** | **34.5 %** | **1.0** | **compute-bound, 1 core: the largest single stage** |
| `train.cv.*` + `train.fit.*` (RF and SVC) | 30.9 | 6.1 % | multi-process | compute, partly parallel already |
| sampling, scaling, PCA, split, evaluate, save | 1.2 | 0.2 % | – | negligible |
| `predict.*.infer` + evaluate + grid | 13.2 | 2.6 % | 1.0 | compute (SVC kernel), 1 core |
| `mark.test` | 3.4 | 0.7 % | 1.0 | small |
| **Total** | **509.8** | 100 % | | peak RSS **2.85 GB** (during selection) |

Model quality of this run (reference for the gate): best model SVC-RBF, CV weighted F1 0.8824 ± 0.0091,
**hold-out weighted F1 0.9003**, accuracy 0.9009.

**Grouped view (the input to Amdahl):**

| Group | Wall (s) | Share | Parallel structure |
|---|---:|---:|---|
| Feature selection (RFE) | 175.7 | 34.5 % | inside each step only (trees): loop-carried dependency |
| Feature extraction | 163.3 | 32.0 % | embarrassingly parallel over images |
| CSV text I/O | 121.6 | 23.9 % | none: remove it rather than parallelise it |
| Model CV + fits | 30.9 | 6.1 % | folds × models |
| Inference, overlays, rest | 18.3 | 3.6 % | tiles / images |

**What the measurement already tells us:**

1. **Only ~1 of 12 hardware threads is busy for ~95 % of the run** (CPU/wall ≈ 1–1.5). The machine is barely used.
2. **The biggest stage is not extraction but RFE**, which runs on one core because `rfe_n_jobs` is unset.
3. **A quarter of the run is turning numbers into text and back.** It does no useful computation at all.
4. Model fitting itself (6 %) is not the problem. Optimising it first would be "optimising the non-hotspot" [PROF].

### 5.3 Amdahl: what this tells us about the order of work [FUND, PERF]

`S_max = 1 / (1 − f)`, where f is the share of the run we parallelise (from the measured shares above):

| What we parallelise | f | Ceiling (p → ∞) | Amdahl at p = 6 |
|---|---:|---:|---:|
| extraction only | 0.32 | **1.47×** | 1.36× |
| RFE only | 0.345 | 1.53× | 1.40× |
| extraction + RFE | 0.665 | 2.98× | 2.24× |
| extraction + RFE + CV | 0.726 | 3.65× | 2.53× |
| the same, **after removing the CSV I/O first** (121.6 s → ~5 s; new total ≈ 393 s, f ≈ 0.94) | 0.94 | ≈ 17× of the new total | **≈ 6× vs today's 510 s** |

**The conclusion that fixes the order of work:** however well we parallelise feature extraction, on its own it can
never make `run-all` more than **1.47×** faster, because 68 % of the run is something else. The serial text I/O
must go first (it raises every later ceiling), and RFE must be parallelised as well as extraction. This is the
headline argument for the talk, straight from the Amdahl slides in [FUND] and [PERF].

**End-to-end hypothesis, revised 27 Nov (to be tested).** The first version assumed ≈ 5× for extraction. The measured
GEMM roof (12 threads = only 2.7× one thread) shows the laptop cannot run 6 cores at full speed at once, so we now plan with
**3.5×** for both parallel stages and treat anything better as a bonus:

| Group (original data) | B0 (s) | Change | Factor | After (s) |
|---|---:|---|---:|---:|
| Feature extraction | 163.3 | P1–P3 process pool | 3.5× | 47 |
| Feature selection (RFE) | 175.7 | P4 parallel trees | 3.5× | 50 |
| CSV text I/O | 121.6 | S4 binary storage | ≈ 20× | 6 |
| Model CV + fits | 30.9 | P5, P6, S6 | ≈ 1.5× | 20 |
| Inference, overlays, rest | 18.3 | I1, S5 | ≈ 1.5× | 12 |
| **Total** | **509.8** | | | **≈ 135 → ≈ 3.8×** (range 3–5×) |

Run the lecture's `amdahl_gustafson.py --f 0.94` to show the curve.

### 5.4 Run-to-run variation (*measured*): why every number needs repeats

Three `run-all` runs of the **same code, same data, same F1 (0.9003)** on this laptop:

| Run | Total (s) | `extract.train` | `train.selection` | `label.write` |
|---|---:|---:|---:|---:|
| 25 Nov 00:49 | 697.9 | 194.8 | 229.5 | 62.4 |
| 25 Nov 01:34 (§5.2) | **509.8** | 136.6 | 175.7 | 49.2 |
| 26 Nov 12:18 | 747.5 | 203.9 | 255.0 | 80.0 |

Spread (max − min) / min = **47 %**. Every stage moved by about the same factor (≈ 1.4×), compute stages and I/O stages
alike. **Why that matters:** a uniform slowdown means the *machine* was slower (power mode, temperature, background
load), not the code. A 47 % noise band is larger than several of the gains we plan to show. Consequences, all in §9.2:
best-performance power mode, warm-up, 3 repeats, median, **interleaved** before/after runs in the same session, and the
CPU-seconds per image recorded as a check of the machine state. Until the official B0 exists, the 509.8 s run is used for
*shares* (which do not depend on the machine speed), not as the absolute "before" time.

### 5.5 Augmented dataset: the same pipeline at 7× the size (*measured*, one run, "Balanced" power plan)

Run `20261127-145628-run-all-ea8fef`: **11,919 s (3.3 h)**, peak RSS **8.0 GB** of 15.3 GB, hold-out F1 0.971.

| Group | Wall (s) | Share | Growth vs original | Growth ÷ machine factor 2 | Expected from the algorithm |
|---|---:|---:|---:|---:|---|
| **SVC (CV + final fit + inference)** | **3,831** | **32 %** | 110× | ≈ 55× | n² … n³ = 49× … 343× (libsvm SMO); inference ∝ n_SV × n_rows ≈ 49× |
| Feature extraction | 3,234 | 27 % | 20× | ≈ 10× | linear in images: 7.3× |
| Feature selection (RFE) | 2,687 | 23 % | 15× | ≈ 8× | trees ≈ n log n: ≈ 8× |
| CSV text I/O | 1,943 | 16 % | 16× | ≈ 8× | linear in rows: 7–8× |
| Rest (RF CV/fit, mark, …) | 224 | 2 % | | | |

"Machine factor 2": the CPU-seconds per extracted image were 1.26 s in this run vs 0.645 s in the 509.8 s run, while a
warm single-image test shows the same 0.39 s per image for both datasets. So this run ran at about half speed (3 h of sustained load on
"Balanced"). The growth columns are therefore indicative only.

**What the size study teaches (Gustafson / algorithmic complexity [FUND, PERF]):** stages grow at different rates.
Linear stages (extraction, CSV) keep their share; the SVC grows super-linearly and **becomes the largest group**. A plan
tuned only on the small dataset would optimise the wrong thing at scale. This is why P5, S6 and I1 move up in priority,
and why the augmented data is used as the size-scaling study (§9.1).

**Hypothesis for the augmented data after the plan:** extraction 3,234 → 924, RFE 2,687 → 768, CSV 1,943 → 80,
SVC CV 1,652 → 413 (P5), SVC final fit 1,532 → ≈ 1,000 (S6), inference 647 → 185 (I1), rest 224 → 150:
**≈ 3,520 s → ≈ 3.4×**. The **serial final SVC fit then becomes ≈ 28 % of the run**: the next Amdahl wall, and an honest
"what we could not remove" point for the talk (§8 explains why its calibration may not be replaced).

### 5.6 What profiling showed (*measured*, details in [PROFILING_RESULTS.md](PROFILING_RESULTS.md))

| Finding | Number | Consequence for the plan |
|---|---|---|
| One extraction worker is **compute-bound** | IPC 2.80, L1D miss 2.5 %; LBP kernel IPC 4.3 | more cores help (P1); cache tricks (S2) will not help much |
| **26 % of cycles in the Python interpreter** | `python313.dll` | per-tile Python calls cost real time; processes, not threads (GIL) |
| Redundant work is small | Gabor kernel build 4.7 % of Gabor | S1 downgraded |
| Start-up imports | ≈ 1.8 s per process; **≈ 27 % of all sampled CPU time** in the whole-pipeline profile on 40 images (main + 13 joblib workers) | S5: persistent pool, lazy imports |
| Whole pipeline uses little of the machine | **1.41 of 12** logical CPUs busy on average (`quick` profile) | headroom for Phase 2 |
| `astype` (134k calls, 10.8 % of cProfile time) | 98 % called from pandas CSV formatting | more evidence for S4; not a descriptor problem |
| cProfile distortion | matplotlib text layout 10.8 % in cProfile, 1.1 % in py-spy, absent in stage timers | confirm every cProfile finding with py-spy [PROF] |
| RFE is tree building on one core | 80.6 % of training samples in `_fit`, CPU/wall 1.0 | P4 confirmed |
| CSV formatting is pure CPU | ≈ 19 % of samples in a 20-image extraction | S4 confirmed |
| `f_classif` (SelectKBest) | 0.2 % | M5 is a demo, not a speed-up |
| GEMM scaling | 2.7× on 12 threads | parallel hypotheses lowered to 3.5×

---

## 6. Lecture concepts → places in our code

This is the answer to **"where can we use the concepts?"**. IDs refer to §7.

| Lecture | Concept | Where in our code | ID |
|---|---|---|---|
| [FUND] | Three ways a machine runs out | classify every stage as compute / memory / I/O-bound | Phase 0 |
| [FUND] | Memory hierarchy, cache lines, row vs column access (`cache_locality.c`) | tiles are strided views of a 15 MB image (`features/tiling.py::iter_tiles`) | S2 |
| [FUND] | Precision as a lever (half the bytes) | float64 → float32 storage of the feature matrix | S3 |
| [FUND] | I/O-bound work: remove before parallelising | 1.2 GB CSV written/parsed repeatedly (`data/io.py`, `pipeline.py`) | S4 |
| [FUND] | Threads vs processes | descriptors are Python + C: use processes | P1 |
| [FUND] | SMT / hyperthreading | the 6 → 12 worker region of every scaling curve | A1 |
| [FUND] | Embarrassingly parallel work (sweeps, CV folds, batch inference) | images, CV folds × models, tile blocks at inference | P1, P6, I1 |
| [FUND] | Load balancing, static vs dynamic | heterogeneous cores | P1 |
| [FUND] | False sharing, padded per-thread accumulators | per-thread histograms in a Numba kernel | X1 (stretch) |
| [FUND] [PERF] | Amdahl, Gustafson, strong/weak scaling | whole pipeline and extraction stage | §5.3, A1, A2 |
| [FUND] [PERF] | Roofline, arithmetic intensity | Gabor `filter2D`, histograms, SVC kernel, CSV parsing | A4 |
| [FUND] [PERF] | Timing correctly: warm-up, repeats, median, spread | every measurement | §9 |
| [OMP] | `parallel for` over independent iterations | the `for path in image_paths` loop in `features/extractor.py::extract_dataset` | P1 |
| [OMP] | `schedule(static / dynamic / guided, chunk)` (`prime_number_count_omp.c`) | how images are handed to workers | P1 |
| [OMP] | shared vs private data | one shared output matrix, private per-image scratch | P2 |
| [OMP] | Nested parallelism, oversubscription, `OMP_NUM_THREADS`, pinning | OpenCV / BLAS / joblib pools inside workers; CV × RF threads | P3, P7 |
| [OMP] | Loop-carried dependency | RFE elimination steps (`modeling/selection.py`) | P4 |
| [OMP] | Optimisation checklist: remove redundant work, hoist invariants | Gabor kernels, uint8 conversion, `rgb2hsv` per tile; SVC calibration inside CV | S1, P5 |
| [OMP] | `sections` / tasks, `collapse(2)` | the RF CV and the SVC CV run one after the other (`modeling/trainer.py`) | P6 |
| [OMP] | Reduction pattern (`reduction_sum.c`, `pi_calc_omp.c`) | per-class sums for the ANOVA F-test of SelectKBest | M5 |
| [OMP] | Histogram pattern with private copies | HSV / LBP / edge histograms | X1 (stretch) |
| [OMP] | Autotuning (sweep chunk / block size) | worker count × chunk size sweep | P1 |
| [OMP] | Thread-scaling study | extraction, RFE | A1 |
| [MPI] | SPMD, rank, size, `mpiexec -n P` | MPI backend for extraction | M1 |
| [MPI] | `Bcast`, `Scatter`, `Gather`, `Reduce(MAX/MIN)` (`broadcast.c`, `scatter_gather.c`, `mpi_reduce.c`) | broadcast image list, cyclic split, gather feature blocks, slowest-rank timing | M1 |
| [MPI] | Derived datatypes, contiguous buffers vs pickled objects | `Gatherv` of NumPy rows vs pickled `gather` | M2 |
| [MPI] | MPI-IO (`mpi_file_set_view.c`, `mpi_io_write.c`) | each rank writes its rows straight into one binary file | M3 |
| [MPI] | Send/Recv, deadlock, `Sendrecv` (`send_receive*.c`) | master–worker dynamic distribution of images | M4 |
| [MPI] | Non-blocking `Isend`/`Irecv`, overlap | send block k while computing block k+1 | M4 |
| [MPI] | `Allreduce` (data-parallel = map + allreduce) | distributed ANOVA statistics for feature selection | M5 |
| [MPI] | Hybrid MPI + OpenMP (`prime_number_count_mpi_omp.c`), `Comm_split` (`mpi_comm_split.c`) | ranks × inner threads; separate train / test extraction groups | M6 |
| [MPI] | Task farming of independent jobs | hyper-parameter × fold grid over ranks | M7 |
| [MPI] | One-sided RMA (`mpi_put.c`) | ranks `Put` rows into rank 0's window | M8 (stretch) |
| [MPI] [PERF] | α–β message model, latency vs bandwidth | predict gather/transfer cost before measuring it | M1, A5 |
| [PERF] | Step-time equation, exposed time | serial I/O and serial selection are the "exposed" parts of our run | §5 |
| [PERF] | Karp–Flatt, USL, Amdahl with overhead (optimal p) | extraction and RFE scaling curves | A1, A3 |
| [PERF] | Weak scaling / isoefficiency | images per worker held constant | A2 |
| [PERF] | Stragglers (max of p random variables) | the slowest worker sets the stage time | P1, M4 |
| [PERF] | Overlap: hide → shrink → move | stream results while workers compute; write while computing | P1, M3, M4 |
| [PERF] | "How to fool the masses" | best-serial baseline, absolute times, spread, no profiler numbers | §9 |
| [PROF] | Sampling (py-spy) vs instrumentation (cProfile, line_profiler) vs hardware counters | find hot functions/lines; confirm memory-bound kernels | Phase 0 |
| [PROF] | VTune threading analysis → AMD uProf on this Ryzen | spin/idle time and cache misses of workers | A4 (optional) |
| [PROF] | Common mistakes (tiny inputs, not re-profiling) | profile ≥ 20 images; re-profile after every change | all |
| [INF] | Throughput vs latency, p50/p99 | per-image latency vs whole-set throughput | I2 |
| [INF] | Batching raises intensity; offline batch inference = shard + parallel tasks | SVC `predict_proba` over tile blocks in parallel | I1 |
| [INF] | Lower precision / export out of Python (ONNX Runtime) | float32 or ONNX inference of scaler + PCA + SVC | I3 (stretch) |
| [INF] | Cost model (throughput → cost) | images/min, CPU-seconds per image, before vs after | §9 |
| [FUND] | Caches trade memory for recomputation; working set vs cache size | libsvm kernel-row cache (`cache_size`, 200 MB) in SVC fits | S6 |
| [PERF] | Amdahl with overhead c(p): fixed per-worker start-up cost | ≈ 1.8 s of imports in every new process | S5 |
| [FUND] [PERF] | Gustafson / problem-size scaling; algorithmic complexity decides which stage dominates at scale | original vs augmented dataset (§5.5) | A2, A7 |
| [PERF] | Variance, noise, honest numbers | 47 % spread between identical runs (§5.4) | §9.2 |

---

## 7. The optimisation plan, phase by phase

Each item: **concept → where → change → measure → expected (hypothesis) → gate.**
Priority: **P1** must do (minimum for the talk), **P2** should do, **P3** stretch.

### Phase 0: measure and classify (P1) [FUND, PROF, PERF]

| Step | How | Output |
|---|---|---|
| Hardware/software record | system info script (CPU, caches, RAM, versions, thread pools) | report section "Hardware" |
| **Baseline B0** | `run-all` with the default config, **1 warm-up + 3 measured runs**, median and spread; stage times from `results/runs/<id>/run.json` | the official "before" |
| Size scaling | `run-all` with 40, 80, 160, 326 training images (`-o data.train_subset=N`) | how each stage grows with N |
| Utilisation | sample per-core CPU % and process-tree RSS during `run-all` (`psutil`) | "1 busy core of 12" picture |
| Sampling profile | `py-spy record` on `extract` (20 images) and on `train` | flame graphs |
| Instrumentation | `cProfile` on `extract` 20 images; `line_profiler` on the descriptors | exact hot functions and lines |
| **Roofs** | NumPy STREAM-triad (`a = b + s·c`, 10⁸ float64) for bandwidth β; large `np.dot` GEMM for peak π | machine roofline, ridge I* = π/β |

**Exit criterion:** a one-page bottleneck memo: each stage classified compute / memory / I/O with evidence, plus the
Amdahl table of §5.3 filled from the B0 medians.

**Status 27 Nov:** hardware record, roofs, py-spy, cProfile, line_profiler and uProf **done**
([PROFILING_RESULTS.md](PROFILING_RESULTS.md)); one-command profiling of `run-all` available
([PROFILING_RUNBOOK.md](PROFILING_RUNBOOK.md)). **Still open: official B0** (1 warm-up + 3 runs, "Best performance"
power mode) and the size-scaling runs. §5.4 shows why B0 cannot be replaced by the single 509.8 s run.

**Why Phase 0 comes first (and already paid off):** the course's rule "measure → classify → change" [FUND] stopped us
from spending two days on S1/S2. Before profiling they were predicted at 10–20 %; the counters show < 5 %. Profiling also
found two items no one had planned (S5, S6).

### Phase 1: make the serial code lean (P1) [FUND memory hierarchy, OMP §5 optimisation checklist]

The course's order: *optimise the serial code first, then parallelise*, and *measure speedup against the best serial
version* [PERF "how to fool the masses"]. Phase 1 creates that **best-serial reference (B1)**.

| ID | Concept | Where | Change | Gate |
|---|---|---|---|---|
| **S1** | hoist loop invariants, remove redundant work | `features/descriptors.py`, `features/extractor.py` | build the 8 Gabor kernels once (module level); compute `gray → uint8` once per image and slice; compute `rgb2hsv` once per image and slice (both are pixel-wise, so per-tile results are identical) | `np.array_equal` |
| **S2** | cache locality, contiguous memory (`cache_locality.c`) | `features/tiling.py::iter_tiles` | make each tile contiguous once (`np.ascontiguousarray`) so all 7 descriptors read unit-stride data that stays in L2, instead of strided views of a 15 MB image | `np.array_equal` |
| **S3** | precision as a lever, data layout (SoA / one contiguous array) | `features/extractor.py`, `data/io.py`, `modeling/trainer.py` | preallocate one contiguous `(N·64, 3290)` array; store and pass the matrix as **float32** (descriptors still compute in float64); hand NumPy arrays to training instead of a 3,293-column DataFrame | `allclose` + F1 ±0.01. If F1 moves, keep float64 and report it |
| **S4** | I/O-bound → remove it (three ways a machine runs out) | `data/io.py`, `config.py` (new `storage.format: csv \| npy`), `pipeline.py`, `data/labeling.py` | store the matrix as `.npy` (read with `mmap_mode="r"`) + a small metadata CSV; `label` writes only labels/metadata and never rewrites the matrix; keep a CSV export option for humans | identical predictions and grid |
| **S5** *(new)* | fixed overhead c(p) in "Amdahl with overhead" | `pipeline.py`, `cli.py`, `features/parallel.py` | import pandas / sklearn / matplotlib only in the stages that need them (lazy imports), so extraction workers start light; create the worker pool **once** per run and reuse it for train and test | `python -X importtime`; pool start-up time vs p | per-run output unchanged |
| **S6** *(new)* | memory hierarchy: a cache trades memory for recomputation | config only: `models.svc.cache_size` | raise libsvm's kernel cache from 200 MB to 1,000–2,000 MB; sweep 200 / 500 / 1,000 / 2,000 | `train.fit.SVC-RBF`, `train.cv.SVC-RBF` and peak RSS | identical model (the cache only stores values the solver would otherwise recompute) |

Priority within Phase 1 after profiling: **S4 (P1) → S6 (P1, config only) → S5 (P2) → S3 (P2) → S1, S2 (P2, cheap
experiments with predicted small effect).**

#### Why Phase 1 will work (mechanism → evidence → what would prove us wrong)

* **S4 binary storage.** *Mechanism:* CSV turns every float64 into ~20 characters of decimal text and back. That is
  pure CPU work (number formatting and parsing, ~100 ns per number), done for 69 M numbers when writing, again when
  `label` parses and rewrites the 1.2 GB file, and again in `train` and `predict`. A `.npy` file is the array's raw bytes:
  writing or reading 549 MB is a memory copy at GB/s, and `mmap_mode="r"` defers even that until the data is touched.
  Binary is also **bit-exact**, whereas a decimal round-trip is exact only if every digit is written.
  *Evidence:* CSV stages have CPU/wall ≈ 1.0 (formatting, not the disk), take 24 % of `run-all` (121.6 s) and 1,943 s on
  the augmented data; py-spy puts ≈ 19 % of an extraction run in `to_csv`. *Wrong if:* the `.npy` stages still take
  more than a few seconds, which would mean the disk, not formatting, was the limit.
* **S6 SVC kernel cache.** *Mechanism:* libsvm's SMO solver repeatedly needs kernel rows K(xᵢ, ·), each costing n × d
  multiply-adds. Rows that are cached are reused; rows that are not are recomputed. A row holds n float32 values: 36 KB on
  the original data (n ≈ 9,100 after SMOTE), so 200 MB keeps ≈ 60 % of the rows; ≈ 250 KB on the augmented data
  (n ≈ 64,000), so 200 MB keeps only ≈ 800 rows (≈ 1 %). That is a classic working-set-larger-than-cache problem [FUND].
  *Evidence:* `train.fit.SVC-RBF` runs on one core (CPU/wall 0.99) and grew 155× for 7× the rows. *Expected:* small
  gain on the original data, large on the augmented data. *Watch:* the cache is per process, and the CV runs 5 folds
  in parallel, so 5 × 2 GB = 10 GB on a 15 GB laptop. Size the cache together with `cv_n_jobs`. *Wrong if:* time does not
  fall as the cache grows; then the solver is limited by iterations, not by kernel recomputation.
* **S5 lazy imports + one persistent pool.** *Mechanism:* on Windows, a new process is a fresh interpreter (`spawn`,
  no `fork`), so every worker repeats all imports. That cost is the c(p) term in "Amdahl with overhead" [PERF]: it does
  not shrink with p, and it is paid again for every new pool. *Evidence:* ≈ 1.8 s of imports per process (12 % of a
  20-image extraction). *Wrong if:* `-X importtime` shows the workers' import time is already small.
* **S3 float32.** *Mechanism:* half the bytes → half the memory traffic, file size and RAM ("precision as a lever"
  [FUND]). *Evidence:* peak RSS 2.85 GB (original) and **8.0 GB of 15.3 GB** (augmented): memory, not cores, will cap the
  number of workers on the augmented data. *Risk:* RFE's ranking can flip on near-ties, so F1 is gated.
* **S1, S2: kept as tests of a prediction.** *Mechanism:* hoisting invariants and contiguous tiles only help if the
  removed work or the cache misses are a large share. *Evidence:* kernel construction is 4.7 % of Gabor, L1D misses are
  2.5 %, and LBP runs at IPC 4.3 from L1: the code is compute-bound inside library kernels, below the roofline's compute
  roof, so memory-locality changes cannot move it much [FUND, PERF roofline]. *Prediction:* < 5 % of extraction.
  Reporting a measured small effect that the roofline predicted is a strong analysis result, not a failure.

### Phase 2: shared-memory parallelism on one node (P1) [OMP, FUND]

Python cannot use OpenMP pragmas directly. Each OpenMP construct below is mapped to its Python equivalent,
and the report explains the mapping explicitly.

| OpenMP construct [OMP] | Python equivalent we use |
|---|---|
| `#pragma omp parallel for` | `multiprocessing` pool (`spawn`) mapping `extract_image_features` over images |
| `schedule(static, N/p)` | `pool.imap(f, items, chunksize=ceil(N/p))` |
| `schedule(dynamic, c)` | `pool.imap_unordered(f, items, chunksize=c)` |
| `schedule(guided)` | decreasing chunk sizes submitted manually |
| `shared(A)` output array | `multiprocessing.shared_memory` buffer written in place by workers |
| `private(tmp)` | per-worker local arrays (automatic with processes) |
| `OMP_NUM_THREADS`, `num_threads` | `OMP_NUM_THREADS`, `cv2.setNumThreads`, `threadpoolctl` limits per worker |
| `sections` / `collapse(2)` | one joblib task list over (model, fold) pairs |
| `reduction(+:x)` | per-worker partial results combined at the end |

| ID | Concept | Where | Change | Measure | Hypothesis |
|---|---|---|---|---|---|
| **P1** | `parallel for` + scheduling + autotuning | new `features/parallel.py`; new config section `execution: {backend: serial\|process\|mpi, workers, schedule, chunksize}`; `pipeline.run_extract` | process pool over images; results tagged with their index so order is deterministic | workers 1, 2, 3, 4, 6, 8, 10, 12 × static/dynamic/guided × chunk 1, 4, 16 | **≈ 3.5× at p = 6** (revised from ≈ 5×), little more to 12; dynamic > static on heterogeneous cores |
| **P2** | shared vs private data (shared-memory model) | `features/parallel.py` | workers write rows into one shared-memory matrix instead of pickling 1.68 MB per image back to the parent | P1 vs P2 at best p: wall time, parent CPU, peak RSS | small wall gain, clearly lower parent CPU and memory |
| **P3** | oversubscription, nested parallelism | pool initializer | in each worker: `cv2.setNumThreads(1)`, BLAS limited to 1 thread, `OMP_NUM_THREADS=1` | with vs without limits at p = 6 and 12; record thread counts | without limits is slower |
| **P4** | loop-carried dependency → parallelise *inside* each step | `modeling/selection.py` (`rfe_n_jobs` config) | RFE steps stay sequential; the 50 trees of each forest run in parallel | `rfe_n_jobs` = 1, 2, 4, 6, 8, 12 | **≈ 3.5× at p = 6**; flat after ~6. RF with fixed `random_state` is deterministic for any `n_jobs` → identical features |
| **P5** *(raised to must-do)* | remove redundant work | `modeling/trainer.py`, `modeling/models.py` | CV scores with `probability=False` (CV only calls `predict`); refit only the final SVC with `probability=True` | `train.cv.SVC-RBF` time | **≈ 3.5–4× faster SVC CV**; identical CV scores |
| **P6** | `sections` / `collapse(2)` task parallelism | `modeling/trainer.py` | one flat task list of (model × fold) = 10 fits in one pool instead of two sequential CV runs | combined CV wall time | better core use; identical scores |
| **P7** | nested parallelism study | config only: `training.cv_n_jobs` × `models.random_forest.n_jobs` | grid {1, 2, 5} × {1, 2, 6, 12} | heat map of CV time + thread counts | oversubscribed corners are slowest |

Order after profiling: **P4 and P5 first** (config / small code changes, biggest measured stages), then P1 + P3, then
P2, P6, P7.

#### Why Phase 2 will work (mechanism → evidence → what would prove us wrong)

* **P4 parallel trees inside each RFE step.** *Mechanism:* RFE is a chain: step k needs the feature ranking of step k−1
  (a loop-carried dependency [OMP]), so the 14 steps cannot run in parallel. But each step fits a forest of 50 trees,
  and the trees are independent (each draws its own bootstrap sample). That is a `parallel for` over trees inside a
  serial loop. scikit-learn builds the trees in threads, and the tree code releases the GIL, so no data is copied.
  *Evidence:* tree building is **80.6 %** of training samples and the top self-time function in the whole-pipeline
  profile (16.6 %); `train.selection` CPU/wall = 1.0 (one core) for 175.7 s, and 2,687 s on the augmented data.
  *Determinism:* the per-tree seeds are drawn from `random_state` before the work is distributed, so the forest, the
  ranking and the selected features are identical for any `n_jobs`. *Why ≈ 3.5× and not 6×:* granularity: 50 trees on
  6 workers need ⌈50/6⌉ = 9 rounds instead of 8.33 (≤ 93 % efficiency), and on 12 workers ⌈50/12⌉ = 5 instead of 4.17
  (≤ 83 %); in addition the measured GEMM roof shows the chip cannot run all cores at full clock. *Wrong if:* the time stays flat
  beyond 2 workers, which would point to memory bandwidth (all trees read the same 20,864 × 500 matrix).
* **P5 calibrate the SVC only once.** *Mechanism:* `SVC(probability=True)` runs an extra internal 5-fold CV to fit
  Platt scaling, i.e. 5 additional SVC fits on 80 % of the data **inside every CV fold**. The CV only scores with
  `predict`, and `SVC.predict` uses the decision function, never the probabilities. SVC training costs ∝ n² … n³, so
  one fit with calibration ≈ 1 + 5 × (0.8² … 0.8³) = **3.6–4.2 fits**. Removing it from the CV is pure redundant-work
  removal [OMP optimisation checklist]. The **final** model keeps `probability=True`, because the margin rule in
  `inference/predictor.py` turns probabilities into labels. *Evidence:* `train.cv.SVC-RBF` 12.6 s (original) and
  **1,652 s** (augmented). *Gate:* CV scores identical to the last digit. *Wrong if:* CV scores change; then
  `predict` depends on the calibration and we revert.
* **P1 process pool over images.** *Mechanism:* the images are independent (no shared state, embarrassingly
  parallel [FUND]). One image costs 0.39–0.6 s of computation and returns 1.68 MB, ≈ 2 ms to transfer: communication /
  computation ≈ 0.5 %, so the work is coarse-grained enough to scale. Processes rather than threads, because
  **26 % of the cycles are in the Python interpreter**, which holds the GIL. *Evidence:* compute-bound worker (IPC 2.8,
  L1D miss 2.5 %), so each extra core adds throughput until the power limit; mean CPU use today is **1.41 of 12**.
  *Scheduling:* the chip mixes fast Zen 5 and slower Zen 5c cores, and image cost varies; with a static split the
  slowest worker decides the stage time (straggler: E[max] ≈ μ + σ√(2 ln p) [PERF]). Dynamic scheduling with small
  chunks lets fast workers take more images. *Wrong if:* time per image rises sharply with p (shared-L3 or
  bandwidth contention: check with uProf in the parallel run) or memory runs out (peak RSS).
* **P3 one thread per worker.** *Mechanism:* each process starts its own OpenCV (12 threads) and OpenBLAS
  (12 threads) pools; 12 workers × 24 threads = 288 threads on 12 hardware threads → time slicing, cache thrashing,
  spin-waiting [OMP nested parallelism]. *Evidence:* the stand-alone extraction already uses 1.5 cores (CPU/wall 1.5)
  because of OpenCV's threads: in a pool those threads compete with sibling workers. The `quick` profile peaked at
  173 threads on 12 hardware threads with today's code. *Wrong if:* "limits on" and "limits off" are equal at p = 12.
* **P2 shared-memory output.** *Mechanism:* returning results through a pool pickles 1.68 MB per image, which the
  parent unpickles and later stacks into one matrix: two extra copies and a serial parent loop. Writing rows straight
  into one preallocated shared buffer removes both (shared vs private data [OMP]). *Evidence:* extraction peak RSS
  7.0 GB on the augmented data with today's list-then-stack. *Expected:* small wall-time gain, clearly lower parent CPU
  and peak memory. That matters most on the augmented data.
* **P6 / P7.** *Mechanism:* the RF CV and the SVC CV each use 5 workers one after the other, leaving 7 of 12 hardware
  threads idle. One task list of 10 fits fills them (task parallelism [OMP sections]). *Evidence:* the CV stages show
  CPU/wall ≈ 0 in the main process because all their work runs in loky workers. This is only 6 % of the original run,
  so it is a P2 item.

### Phase 3: distributed memory with MPI (P2) [MPI, CODE]

Prerequisite: install an MPI runtime (MS-MPI on Windows, or WSL2 + OpenMPI). On one laptop MPI uses the same cores as
Phase 2, plus message costs, so **it is not expected to beat the process pool**. Its value is a backend that would
run unchanged across cluster nodes, plus **measured communication costs** that we predict first with the α–β model.

| ID | Concept (lecture code) | Design | Measure |
|---|---|---|---|
| **M1** | SPMD; `Bcast`; cyclic decomposition; `Gather`; `Reduce(MAX/MIN)` + `Wtime` (`broadcast.c`, `scatter_gather.c`, `mpi_reduce.c`) | `mpiexec -n P python -m cricket_detector extract -o execution.backend=mpi`; rank 0 broadcasts the image list; rank r takes images r, r+P, …; blocks gathered on rank 0, which alone writes files | P = 1, 2, 3, 4, 6, 8, 12; slowest-rank time; imbalance t_max/t_min; features identical |
| **M2** | contiguous buffers vs pickled objects (derived datatypes) | uppercase `Gatherv` with counts/displacements of float NumPy rows vs lowercase pickled `gather` | gather time for ~657 MB; compare with the α–β prediction |
| **M3** | MPI-IO (`mpi_file_set_view.c`, `mpi_io_write.c`) | each rank writes its rows straight into one shared binary file at `offset = first_row × 3290 × itemsize` (`File.Write_at_all`); rank 0 writes the header and metadata | no gather at all; compare with M1/M2 |
| **M4** | point-to-point master–worker, dynamic scheduling, deadlock-free protocol, non-blocking overlap (`send_receive*.c`) | rank 0 answers "give me work" requests (`Recv(ANY_SOURCE)` → `Send`); workers `Isend` the result of image k while computing image k+1 | vs static cyclic M1: imbalance and wall time |
| **M5** | reduction / `Allreduce` (data-parallel = map + allreduce) | each rank computes per-class counts, sums and sums of squares of its rows; `Allreduce(SUM)` gives exact ANOVA F-scores → same top-500 features as sklearn's SelectKBest | selected columns identical. A small but exact demonstration of the reduction pattern |
| **M6** | hybrid MPI + threads (`prime_number_count_mpi_omp.c`); `Comm_split` (`mpi_comm_split.c`) | e.g. 12 × 1, 6 × 2, 3 × 4 (ranks × OpenCV threads); split communicator so one group extracts train while another extracts test | best mix and why (P3) |
| **M7** | task farming of independent jobs | (hyper-parameter × fold) grid over ranks; scores reduced on rank 0, which refits the best | vs `GridSearchCV(n_jobs=P)`: same best parameters (P3) |
| M8 | one-sided RMA (`mpi_put.c`) | ranks `Put` rows into rank 0's exposed window between fences | stretch only |

#### Why Phase 3 is worth doing even though it will not beat Phase 2 on one laptop

* **Mechanism:** MPI ranks are processes too, on the same 6 cores, plus explicit messages. On one node it can at best
  match the process pool. Its value is that the same code runs unchanged across nodes, and that its communication
  can be **predicted** with the α–β model before it is measured [MPI, PERF].
* **Evidence that it can scale:** per image 1.68 MB of results for ≈ 0.4–0.6 s of work. Even a 1 GB/s network gives
  T_comm/T_comp < 1 %, so extraction stays compute-bound across nodes.
* **S5 matters doubly here:** every rank is a fresh interpreter, so the ≈ 1.8 s import cost is paid P times at start-up.
* **What would make it look bad (and is still a result):** pickled `gather` of ≈ 657 MB (original) or 3.8 GB
  (augmented) on rank 0. That is exactly what M2 (`Gatherv`) and M3 (MPI-IO, no gather) are meant to show.

### Phase 4: inference (P2; **P1 for the augmented data**) [INF]

| ID | Concept | Change | Measure |
|---|---|---|---|
| **I1** | offline batch inference = shard + parallel tasks; batching | split the tiles to predict into blocks; run `predict` + `predict_proba` per block in a process pool (also use the parallel extractor for the test split) | tiles/s vs block size and workers |
| **I2** | latency vs throughput, p50/p99 | time single-image end-to-end prediction (extract + predict) repeatedly | p50/p99 latency per image; images/min for the batch |
| I2-note | redundant work | `predict` and `predict_proba` both evaluate the SVC kernel. Taking `argmax(proba)` would halve the work but **can change labels** (calibrated probabilities vs decision function), so it is measured and reported, not adopted | number of tiles whose label would change |
| I3 | lower precision / export out of Python | ONNX export of scaler + PCA + SVC, run with ONNX Runtime; float32 inference | speed and agreement rate; adopt only if predictions are identical (stretch) |

#### Why Phase 4 will work

* **I1.** *Mechanism:* predicting a tile needs the RBF kernel between that tile and every support vector, independently
  of every other tile, so the tiles can be split into blocks and predicted in parallel with no change to any result
  (offline batch inference = shard + parallel tasks [INF]). *Evidence:* `predict.*.infer` runs on one core (CPU/wall
  0.99): 12.5 s on the original data, but **647 s** on the augmented data. The cost ∝ support vectors × tiles, and both grew
  ≈ 7×. *Expected:* ≈ 3.5× like the other parallel stages; this is why I1 is P1 for the augmented data. *Wrong if:* the
  per-block results differ (they must not: prediction is row-wise).
* **I2-note: why the double kernel evaluation stays.** The final label comes from the margin rule applied to *both*
  `predict` (decision function) and `predict_proba` (calibrated). Deriving one from the other would change labels, so
  the redundancy is measured and explained, not removed.

### Phase 5: analysis with the course's performance models (P1) [PERF, FUND]

| ID | Study | Fixed | Varied | Outputs |
|---|---|---|---|---|
| **A1** | strong scaling | 326 training images | p = 1, 2, 3, 4, 6, 8, 10, 12 (P1 and M1) | speedup vs ideal; efficiency on a linear 0–1 axis; **Karp–Flatt e(p)**; Amdahl fit; p = 6 marked |
| **A2** | weak scaling (Gustafson) | 32 images per worker | p = 1 … 12 (`train_subset = 32·p`) | weak efficiency T(1, N) / T(p, p·N) |
| **A3** | Universal Scalability Law, Amdahl with overhead | A1 data | – | fitted contention σ and coherency κ; predicted best p* = √((1 − σ)/κ) vs measured best p |
| **A4** | roofline | measured β and π (Phase 0) | kernels | place: Gabor `filter2D` (21×21 kernel ≈ 882 FLOP per output pixel, high intensity), histograms/stats (≈ 0 FLOP/byte, memory-bound), SVC RBF kernel evaluation (GEMM-like), CSV parsing (not FLOP-bound: off the roofline, I/O). Optional hardware counters with AMD uProf |
| **A5** | α–β communication model | MPI ping-pong of 1 B … 64 MB | message size | fitted α (latency) and β (bandwidth); predicted vs measured gather time in M1/M2 |
| **A6** | Amdahl / Gustafson projections | B0 and final stage times | – | lecture's `amdahl_gustafson.py` with our measured f; predicted vs achieved end-to-end speedup |
| **A7** *(new)* | problem-size scaling: which stage dominates at scale | code and config fixed (B0, then F) | data: 40, 80, 160, 326 original images, then the 2,282 augmented images | per-stage time vs N on log–log axes; fitted exponent per stage (≈ 1 for extraction/CSV, ≈ 2–3 for SVC); shows why the plan's priorities shift with data size (§5.5) |

**Why Phase 5 is what earns the marks:** the guidelines grade *depth of analysis*. Each model gives a falsifiable
prediction before the run (Amdahl ceiling, ≈ 3.5× from the roofs and granularity, α–β gather time, n² … n³ for the SVC),
and the report compares prediction with measurement. Where they differ, Karp–Flatt and USL tell us *why* (rising serial
fraction vs contention vs coherency).

### Stretch (P3, only after the minimum is done)

* **X1, Numba `prange` kernel** for the HSV histogram + statistics over all 64 tiles of an image. Demonstrates the
  histogram **race** (shared bins), the fix with private per-thread histograms + reduction, and **false sharing**
  from adjacent accumulators, as in [OMP] and [FUND].
* **X2, cluster run** of M1 on 2+ nodes with Slurm, if the course gives cluster access.
* **X3, pipeline overlap:** extract the test split while training runs (task decomposition [FUND]). They compete
  for the same cores, so measure before claiming any gain.

---

## 8. Considered and rejected

Reasons we can give in the viva:

| Idea | Why not |
|---|---|
| GPU offload (CUDA, OpenMP `target`, Numba CUDA, TensorRT) [OMP, INF] | No CUDA GPU. The integrated Radeon could run OpenCL (`cv2.UMat`), but each tile is only 100×75 px, so launch and transfer overhead dominate (small kernels are latency-bound [FUND]); and OpenCL filters are not guaranteed bit-identical to the CPU path, which would change the features |
| Threads instead of processes for the descriptor loop [FUND] | the Python parts hold the interpreter lock, so threads would mostly take turns |
| Run LBP / Sobel / Canny / Gabor on the whole image, then cut tiles | these are stencil (neighbourhood) operations [OMP]: pixels on tile borders would see their neighbours, so features change. Faster, but not allowed |
| Faster resize (`cv2.resize`) | different interpolation → different pixels → different features |
| Separable or FFT-based Gabor filtering | fewer FLOPs but different floating-point rounding; would need a tolerance gate and model re-validation |
| Fewer RFE steps, fewer trees, fewer features | changes the model, so it is not an HPC optimisation |
| NUMA first-touch tuning [FUND] | single-socket laptop, one memory domain |
| Data-parallel gradient training, ZeRO/FSDP, DDP buckets [MPI, PERF] | our models are a random forest and an SVM, not gradient-trained networks; their parallel structure is trees, folds and grids, which we do use |
| 6PT training-cost estimates (`training_cost_calculator.py`) | defined for neural networks; we use the same idea (work ÷ sustained rate) via the roofline instead |
| *(added 27 Nov)* Replace `SVC(probability=True)` by a parallel `CalibratedClassifierCV(n_jobs=5)` to speed up the final fit | it would parallelise the 5 calibration fits, but it fits a different Platt calibration. The margin rule in `inference/predictor.py` turns probabilities into labels, so labels can change. The serial final fit stays, and we report it as the remaining Amdahl term (§5.5) |
| *(added 27 Nov)* Optimise the descriptors' `astype` calls | the 134k `astype` calls are 98 % pandas CSV formatting; S4 removes them. The descriptors' own conversions cost < 0.1 s |

---

## 9. Before / after comparison protocol

### 9.1 Configurations

| Name | Meaning | Command |
|---|---|---|
| **B0: before** | default config, everything serial, CSV storage | `cricket-detector run-all` |
| **B1: best serial** | B0 + S1 + S2 (+ S3, S4), 1 worker | reference T(1) for every speedup |
| **F: after** | new `configs/hpc.yaml` (`extends: default.yaml`): process backend with the best workers/schedule/chunk, shared-memory output, inner threads = 1, `.npy` storage, float32 (if it passes the gate), parallel RFE trees, SVC calibration fix, flattened CV | `cricket-detector run-all -c configs/hpc.yaml` |
| **F-MPI** | F with the MPI backend for extraction | `mpiexec -n P python -m cricket_detector run-all -c configs/hpc.yaml -o execution.backend=mpi` |

The live demo is two commands: `run-all` and `run-all -c configs/hpc.yaml`.

**Datasets (added 27 Nov).** Each configuration is measured on a fixed dataset, and the two datasets are never mixed in one table:

| Dataset | Role | Why |
|---|---|---|
| **Original** (326 / 64, ≈ 8.5 min per run) | **primary**: B0, B1, F, the ladder, all sweeps (A1, A2, P1, P4, S6, P7) | short enough for warm-up + 3 repeats and dozens of sweep points; F1 0.9003 is the gate reference |
| **Augmented** (2,282 / 576, ≈ 3.3 h per run) | B0-aug and F-aug **once each** (same session, Best performance) + the size study A7 | shows how priorities shift with size (SVC), gives the headline absolute saving (hours → ≈ 1 h), stresses memory. Its F1 (0.971) is gated only against B0-aug |

Every before/after uses `tools/profiling/profile_run_all.py --tools monitor` (or `run_benchmark.py` for repeats), so
each run also produces the utilisation timeline (F10) and peak memory (F11). See [PROFILING_RUNBOOK.md](PROFILING_RUNBOOK.md).

### 9.2 Measurement rules [FUND "timing correctly", PERF "variance and honest numbers"]

* One laptop for all reported numbers; plugged in; best-performance power mode; no other heavy programs.
* **1 warm-up + 3 measured runs** per configuration; report the **median and the spread** (max − min)/median.
* **Interleave** configurations (A B C A B C …), so thermal drift does not favour the first one.
* If the difference between two configurations is smaller than their spread, we have not shown a difference.
* Speedup is always against **B1 (best serial)**; absolute times are always shown next to speedups.
* No number taken under a profiler is reported as a timing.
* *(added 27 Nov, from §5.4)* Before and after are run **in the same session**, interleaved, never on different days:
  identical runs differed by 47 % across days.
* *(added 27 Nov)* Every run reports **CPU-seconds per image** of `extract.train` (≈ 0.65 s in the fast baseline run). A
  value far above that means the machine was slow (power or temperature), and the run is repeated, not reported.
* *(added 27 Nov)* Speed-ups are quoted from stage timers, but **shares** (for Amdahl) can come from any clean run,
  because a uniform slowdown does not change them.

### 9.3 The ladder table: one change per row

Modelled on the [PERF] case study ("from 19 % to 41 % MFU, each row one change, re-measured"):

| # | Change | Evidence that motivated it | `run-all` (s) | Δ vs previous | Cumulative speedup | F1 |
|---|---|---|---:|---:|---:|---:|
| 0 | B0 baseline | – | | | 1.00× | |
| 1 | S4 binary storage (+ S3) | CSV I/O 24 % of the run, CPU/wall 1.0; `to_csv` + `astype` top of the profiles | | | | |
| 2 | S6 SVC kernel cache | single-core SVC fit, super-linear growth with data | | | | |
| 3 | P5 SVC calibration only once | 5 redundant calibration fits inside every CV fold | | | | |
| 4 | S1 + S2 + S5 lean descriptors, lazy imports | kernel rebuilds 4.7 % of Gabor; L1 miss 2.5 %; imports ≈ 1.8 s per process (**predicted small**) | | | | |
| – | **= B1, best serial** (reference for all speed-ups) | | | | | |
| 5 | P4 parallel RFE trees | `train.selection` on 1 core, 80.6 % of training samples | | | | |
| 6 | P1 + P3 process pool, dynamic, 1 thread per worker | extraction compute-bound, 1.41 of 12 CPUs busy | | | | |
| 7 | P2 shared-memory output | parent copies, 7 GB extraction peak (augmented) | | | | |
| 8 | P6 flattened CV task list | two sequential CV pools of 5 | | | | |

Rows are ordered serial first (so B1 is a fair T(1) [PERF "how to fool the masses"]), then by measured stage size.

### 9.4 Figures and tables

| # | Content |
|---|---|
| F1 | stacked per-stage time, before vs after, same axis |
| F2 | ladder / waterfall chart of §9.3 |
| F3 | strong scaling: speedup vs p with ideal line, Amdahl fit, USL fit, p = 6 marked (process pool and MPI) |
| F4 | parallel efficiency vs p (linear 0–1 axis) |
| F5 | Karp–Flatt e(p) |
| F6 | weak-scaling efficiency |
| F7 | static vs dynamic vs guided × chunk size; per-worker busy time (imbalance) |
| F8 | CPU roofline with measured roofs and the placed kernels |
| F9 | nested-parallelism heat map (P7) and thread counts (P3) |
| F10 | per-core CPU utilisation over time, before vs after |
| F11 | peak memory per stage, before vs after |
| F12 | RFE thread scaling (P4) |
| F13 | MPI: pickled gather vs `Gatherv` vs MPI-IO, with the α–β prediction |
| F14 | inference throughput vs block size; p50/p99 latency |
| F15 | per-stage time vs data size, log–log, with fitted exponents (A7) |
| F16 | SVC fit time vs `cache_size` (S6), original and augmented |
| T1 | hardware and software |
| T2 | correctness gate per change (features equal? F1 within ±0.01? grid identical?) |

### 9.5 Correctness gate (every change, before its timing is reported)

1. Feature matrix equal to the serial path (`array_equal`, or `allclose(rtol=1e-6)` for float32), rows ordered by (image, tile_i, tile_j).
2. Hold-out weighted F1 within ±0.01 of B0 on this laptop.
3. `group_03_output.csv` identical for deterministic paths.
4. New tests: serial == process pool == shared memory on synthetic images; CSV ↔ `.npy` round-trip; an MPI test with `mpiexec -n 2` (skipped when MPI is missing).

A change that fails the gate is written up as a failed attempt with the reason [OMP: "correctness first"].

---

## 10. Documentation we will produce

Mapped to the report structure in the submission guidelines (§3 of the guidelines):

| Document | Content | Guideline section |
|---|---|---|
| `docs/hpc/HPC_OPTIMIZATION_PLAN.md` (this file) | plan, concept map, protocol | Project objective, Approaches |
| `docs/hpc/PROFILING_RESULTS.md`, `docs/hpc/PROFILING_RUNBOOK.md` *(done)* | Phase 0 findings; how to profile `run-all` | Starting point, Performance analysis (pre-analysis) |
| `docs/hpc/HPC_CONCEPTS_IN_CODE.md` *(done)* | per item: concept, code location, profiling evidence, how to see the effect, correctness | Approaches attempted, Analysis depth |
| `docs/hpc/BASELINE.md` | B0 medians, stage table, profiles, bottleneck memo, Amdahl table | Starting point / baseline |
| `docs/hpc/HARDWARE.md` | machine table (§4) | Hardware specifications |
| `docs/hpc/EXPERIMENT_LOG.md` | one entry per experiment: question, change, method, result, gate, explanation, including failed attempts | Approaches attempted, Performance analysis |
| `docs/hpc/RESULTS_BEFORE_AFTER.md` | ladder table, figures F1–F14, scaling and roofline analysis, MPI communication model, discussion | Performance analysis, Results and observations |
| `docs/hpc/CONCEPTS_EXPLAINED.md` | short explanations of every concept used (Amdahl, Karp–Flatt, USL, roofline, α–β, scheduling, oversubscription, MPI patterns), each with *our* numbers as the example; doubles as viva preparation | Analysis depth |
| Configuration docs update | new `execution.*` and `storage.*` keys, `configs/hpc.yaml` | Code submission |
| Final report | assembled from the above: objective, baseline, hardware, approaches, analysis, results, conclusion | all sections |
| Slides (7 min) | problem → baseline → Amdahl ordering → ladder → scaling → roofline → lessons | presentation |

Every code change ships with a docstring naming the HPC concept, a config switch (so the "before" stays runnable),
a test, and its own stage name in `run.json` so it appears in the stage breakdown.

---

## 11. Timeline to 6 December

Suggested owners: **M1** benchmarking & analysis, **M2** feature extraction, **M3** training & inference, **M4** MPI & integration.

*Re-planned 27 Nov.* Days 1–3 went to profiling (which changed the priorities). The implementation days are compressed,
and the cheapest high-value items (config-only S6, P4; small P5) come first.

| Day | Date | Work | Exit criterion | Status |
|---|---|---|---|---|
| 1–3 | 25–27 Nov | hardware record; roofs; py-spy / cProfile / line_profiler / uProf; whole-pipeline profiling tool + runbook; augmented run; plan revision | bottleneck memo ([PROFILING_RESULTS.md](PROFILING_RESULTS.md)) | **done**, except B0 |
| 4 | Sat 28 Nov | **B0** (warm-up + 3, Best performance) (M1); S6 + P4 sweeps, config only, and P5 code (M3); S4 storage (M2/M4) | B0 medians; RFE and SVC gains measured | |
| 5 | Sun 29 Nov | P1 + P3 + S5 backend and tests (M2); S3 (M4); install MPI runtime (M4) | parallel features == serial | |
| 6 | Mon 30 Nov | P1 sweep: workers × schedule × chunk + utilisation (M1/M2); P2; `configs/hpc.yaml`; ladder runs | **minimum met:** B0, profiles, ≥ 4 measured changes, gate, before/after | |
| 7 | Tue 1 Dec | M1 + M2 + α–β fit (M4); I1 + I2 (M3); P6/P7; S1 + S2 experiment (M2) | MPI features identical | |
| 8 | Wed 2 Dec | M3, M4, M5 (M4); A1 + A2 + A7 runs; **B0-aug vs F-aug overnight** (M1); final repeats of B0/B1/F | all raw data | |
| 9 | Thu 3 Dec | A3–A6 analysis, figures F1–F14, results doc; code freeze and tag | results document complete |
| 10 | Fri 4 Dec | slides v1; viva question bank (one question per row of §6) | deck v1 |
| 11 | Sat 5 Dec | two timed rehearsals (7 + 3 min); backup recording of the demo | deck final |
| 12 | **Sun 6 Dec** | **presentation** | – |
| +1…+7 | 7–13 Dec | final report from §10 documents; submit code + PPT | submitted |

**If behind, cut in this order:** X1–X3 → M8 → I3 → M7 → M6 → M3 → S1/S2 → P6 → A2 → the augmented runs (keep A7 on the original-data subsets).
**Never cut:** B0, profiling, S4, S6, P1 with the schedule study, P4, P5, the gate, A1, the ladder table.

---

## 12. Risks

| Risk | Mitigation |
|---|---|
| thermal throttling distorts comparisons | warm-up, interleaving, spread reporting; record it as an observation |
| MPI runtime does not install on Windows | WSL2 + OpenMPI; MPI is Phase 3, nothing earlier depends on it |
| float32 changes the RFE ranking and F1 | keep float64 storage; report float32 as a measured ablation |
| process start-up (`spawn`) cost on Windows hides gains on small inputs | one persistent pool; measure start-up separately; claim results on the full 326-image run |
| memory: many workers + 549 MB matrix on a 15 GB laptop | monitor peak memory; cap workers; shared-memory output (P2) avoids copies |
| `SVC(probability=True)` deprecated in newer scikit-learn | keep the pinned version; note `CalibratedClassifierCV` as the future route |
| team laptops differ | all reported numbers from one benchmark laptop |
| *(27 Nov)* run-to-run noise of 47 % (measured) | same-session interleaving, CPU-seconds-per-image check, repeats (§9.2) |
| *(27 Nov)* augmented data: 8 GB peak on a 15.3 GB laptop; more workers, or a bigger SVC cache × 5 parallel folds, can exhaust RAM | S3 float32, P2 shared output, cap workers by memory; size `cache_size` × `cv_n_jobs` together; watch the monitor's RSS curve |
| *(27 Nov)* wrong dataset in a run (the working copy's `data/annotations` currently holds the augmented annotations) | `profile_run_all.py` prints image counts and records them in every README; check before each run |
| *(27 Nov)* overlap with the team branch `feature/swapnil-changes` (feature cache, C++ backend, I/O changes) | agree ownership per item before coding; this plan stays the basis for the analysis |

---

## 13. Housekeeping

* `lecture-doc/` sits **inside the repository, untracked**. Its PDFs say *"meant for personal use … sharing or
  publishing is liable for legal action"*. Do **not** commit it: add `lecture-doc/` to `.gitignore` or move it out.
* `group_03/` (copied images) is untracked and not ignored. The images may be copyrighted; add it to `.gitignore`.
* `data/manifest.json` is modified locally. Decide which manifest is the frozen one before committing.
* Do the work on a feature branch, not directly on `develop`.

---

## Appendix A: formula sheet

| Quantity | Formula | Lecture |
|---|---|---|
| Speedup, efficiency | S(p) = T₁ / T_p,  E(p) = S(p) / p | [FUND] [PERF] |
| Amdahl | S(p) = 1 / ((1 − f) + f/p),  S_max = 1 / (1 − f) | [FUND] [PERF] |
| Amdahl with overhead | T(p) = T₁(s + (1 − s)/p) + c(p) → an optimal p exists | [PERF] |
| Gustafson | S(p) = p − (1 − f)(p − 1) | [FUND] [PERF] |
| Karp–Flatt | e(p) = (1/S − 1/p) / (1 − 1/p); rising e → overhead grows with p | [PERF] |
| USL | C(p) = p / (1 + σ(p − 1) + κ p(p − 1)),  p* = √((1 − σ)/κ) | [PERF] |
| Roofline | P = min(π, β · I),  ridge I* = π / β | [FUND] [PERF] |
| Message cost | T(n) = α + n/β;  half-performance size n½ = α·β | [MPI] [PERF] |
| Gather (linear) | ≈ (P − 1)·α + total_bytes / β | [MPI] [PERF] |
| Stragglers | E[max of p] ≈ μ + σ√(2 ln p) | [PERF] |
| Isoefficiency | to keep E fixed, work W must grow with the total overhead T_o(W, p) | [PERF] |

## Appendix B: lecture file index

| File | Used for |
|---|---|
| `Week 1 - Faculty Sessions.pdf`, `week 2_hpc_fundamentals.pdf` | §3, §4, Phase 0, Phase 1, A1, A4 |
| `week1_online_material.pdf`, `week1_reference_mapping.pdf` | further reading (CMU 15-418, CS:APP memory hierarchy, ATPESC roofline) |
| `week3_openmp.pdf` | Phase 1 checklist, Phase 2, X1 |
| `week4_mpi.pdf`, `MPI_Intro.pdf`, `MPI_Collective_communication.pdf` | Phase 3, A5 |
| `week5g_performance_scaling.pdf` | §5.3, §9, Phase 5 |
| `Profilers.pdf` | Phase 0, A4 |
| `inference.pdf` | Phase 4 |
| `cache_locality.c` | S2 |
| `amdahl_gustafson.py` | §5.3, A6 |
| `codes/prime_number_count_omp.c`, `pi_calc_omp.c`, `reduction_sum.c` | P1 scheduling, M5/X1 reductions |
| `codes/broadcast.c`, `scatter_gather.c`, `scatter_allgather.c`, `mpi_reduce.c` | M1 |
| `codes/mpi_type_vector.c`, `mpi_pack.c` | M2 |
| `codes/mpi_file_set_view.c`, `mpi_io_write.c`, `mpi_file_open*.c` | M3 |
| `codes/send_receive*.c` | M4 |
| `codes/prime_number_count_mpi_omp.c`, `mpi_comm_split.c` | M6 |
| `codes/mpi_put.c`, `mpi_win_post.c` | M8 |
| `training_cost_calculator.py`, `train_from_scratch.py` | not applicable to RF/SVM (§8) |
