# Viva preparation: questions and answers

The end-term presentation is **7 minutes of presentation + 3 minutes of Q&A / oral viva**, and the viva is part of the
60 % "live presentation" mark. The guidelines say the examiners grade **depth of analysis**, not only the final speed-up,
and that they take differences in hardware into account. So every answer should show that we **measured first, linked the
measurement to a course concept, changed one thing, and measured again**.

The questions come from two sources: the course lectures (Weeks 1–5, OpenMP, MPI, profilers, inference) and what we
actually built and measured in this project.

## Files

| File | Covers | Lectures |
|---|---|---|
| [01_project_and_results.md](01_project_and_results.md) | objective, workload, hardware, baseline, what we changed, results, correctness | all |
| [02_hpc_fundamentals.md](02_hpc_fundamentals.md) | memory hierarchy, locality, compute/memory/I/O-bound, roofline, SMT, NUMA, threads vs processes, GIL, precision, decomposition, granularity | Weeks 1–2 |
| [03_profiling.md](03_profiling.md) | profiler types, the tools we used, what each one showed, timing correctly, the observer effect | Profilers, Week 5 |
| [04_shared_memory_openmp.md](04_shared_memory_openmp.md) | `parallel for`, scheduling, shared/private, races, reductions, nested parallelism, loop-carried dependencies, and how each one maps to our Python code | Week 3 |
| [05_mpi_distributed.md](05_mpi_distributed.md) | SPMD, collectives, Gatherv, α–β cost model, deadlock, why MPI does not beat the pool on one laptop | Week 4, MPI decks |
| [06_performance_and_scaling.md](06_performance_and_scaling.md) | Amdahl, Gustafson, strong/weak scaling, Karp–Flatt, USL, overheads, efficiency, honest numbers | Week 5 |
| [07_inference.md](07_inference.md) | our batch inference (I1), throughput vs latency, batching, quantisation, why GPU serving ideas do not apply | Inference deck |
| [08_tough_questions.md](08_tough_questions.md) | the critical questions: why not 6×, why not GPU, can we trust the numbers, what did not work, what next | all |

## How to answer in 3 minutes

A good viva answer has four parts and takes about 30 seconds:

1. **Claim:** "RFE was our biggest stage."
2. **Number:** "176 s of 510 s, 34.5 %, at CPU/wall 1.0, so one core."
3. **Concept:** "Its 14 steps have a loop-carried dependency, so we parallelised *inside* each step: the 50 trees."
4. **Result + caveat:** "4.0× on 6 cores, with identical features. It is not 6× because the laptop cannot hold all
   cores at full clock."

If you don't know an answer, say which measurement would settle it. "We have not measured that; the P1 sweep with
`run_benchmark.py --catalog P1` would show it" is a good HPC answer.

## Numbers to know by heart

| What | Number | Where it comes from |
|---|---|---|
| Machine | AMD Ryzen AI 5 340, **6 cores / 12 threads**, L2 1 MB/core, L3 16 MB, 15.3 GB RAM, no CUDA | PROFILING_RESULTS.md |
| Measured roofs | β = **39.4 GB/s**, π = **62 GFLOP/s** (1 thread), **166 GFLOP/s** (12 threads = only 2.7×) | `machine_roofs.py` |
| Baseline `run-all` (original data, 326 + 64 images) | **509.8 s**, hold-out F1 **0.9003**, peak RSS 2.85 GB | plan §5.2 |
| Biggest groups | RFE **34.5 %**, extraction **32 %**, CSV text I/O **23.9 %**, CV/fits 6.1 %, rest 3.6 % | plan §5.2 |
| Machine use in the baseline | **1.41 of 12** logical CPUs busy on average | `quick` profile |
| Amdahl ceiling, extraction only | **1.47×** | 1 / (1 − 0.32) |
| Run-to-run noise, same code | 510 s / 698 s / 748 s = **47 % spread** | plan §5.4 |
| Augmented data (2,282 + 576 images) | **11,919 s (3.3 h)**, peak RSS 8 GB, SVC becomes the largest group (32 %) | plan §5.5 |
| First before/after check (80 + 16 images, one run each) | **153.0 s → 39.0 s = 3.9×**, features / grid / CV / F1 identical | HPC_CONCEPTS_IN_CODE.md §4 |
| Extraction with 6 workers | **3.56×**; per-image busy time 0.60 s → 0.96 s | same |
| RFE with 6 threads | **47.0 s → 11.8 s = 3.97×** | same |
| CSV → `.npy` | **36.5 s → 0.2 s** | same |
| Worker start-up (S5) | 6 workers ready in **0.70 s**, no pandas/sklearn loaded in them | same |

> **Two different baselines exist in the docs.** `BASELINE_RESULTS.md` (1,010 s) is from an earlier build on an
> Intel i7-1355U. The numbers above are all from the Ryzen laptop that runs the HPC work. Quote only the Ryzen numbers,
> and say which machine they come from if asked.

## Top 15 quick-fire questions

| # | Question | One-line answer |
|---|---|---|
| 1 | What was your objective? | Make `run-all` faster on one laptop with course techniques, without changing the results, and explain every gain with a performance model. |
| 2 | What did you measure first? | Stage timers for the whole pipeline, then py-spy, cProfile, line_profiler and AMD uProf counters, before changing any code. |
| 3 | What was the biggest surprise? | The biggest stage was RFE, not feature extraction, and a quarter of the run was converting numbers to CSV text and back. |
| 4 | Why remove CSV first? | It is serial and does no useful work. While it stays, extraction alone can never give more than 1.47× (Amdahl). |
| 5 | Compute-, memory- or I/O-bound? | Extraction is compute-bound (IPC 2.8, L1D miss 2.5 %); the CSV stages are CPU-bound text formatting; RFE is compute on 1 core. |
| 6 | Threads or processes? | Processes for extraction (the Python code holds the GIL; 26 % of cycles are in the interpreter); threads for RFE and inference (the C code releases the GIL). |
| 7 | Which OpenMP ideas did you use? | `parallel for`, `schedule(static/dynamic/guided)`, `shared`/`private`, limiting nested threads, parallelising inside a loop-carried dependency, `collapse`/`sections` for CV. |
| 8 | Which MPI ideas? | SPMD, Bcast, cyclic split, Gatherv vs pickled gather, Reduce(MAX/MIN) with Wtime. The code is written but not run: no MPI runtime on the laptop. |
| 9 | Speed-up achieved? | 3.9× end-to-end on an 80 + 16 image subset (single runs). The official benchmark with repeats is still to run. |
| 10 | Why not 6× on 6 cores? | The laptop's power limit: each image takes 0.96 s of CPU in parallel against 0.60 s alone. 6 / 1.6 ≈ 3.75, close to the 3.6 measured. |
| 11 | How do you know results did not change? | Feature matrix `array_equal`, identical submission grid, identical CV scores, F1 0.9731 = 0.9731, checked by `check_gate.py` and the unit tests in `tests/test_hpc.py`. |
| 12 | What is still serial? | The final SVC fit (its built-in 5-fold calibration). On the augmented data it becomes the next Amdahl wall, about 28 % after the plan. |
| 13 | Strong or weak scaling? | Strong scaling (fixed image set, more workers) for P1/P4; the augmented data is a problem-size study, not weak scaling. |
| 14 | Why no GPU? | No CUDA GPU; and 100×75-pixel tiles are too small, so launch and transfer cost would dominate. OpenCL filters are also not bit-identical. |
| 15 | What would you do next? | The official B0/F benchmark with repeats, the worker/chunk sweeps, the S3 float32 gate, and a real MPI run on 2+ nodes. |
