# HPC optimisation: summary of changes and results

A one-page summary of what we changed to make `cricket-detector run-all` faster, and what each change measured.
The details are in [HPC_CONCEPTS_IN_CODE.md](HPC_CONCEPTS_IN_CODE.md) (where each change is in the code),
[HPC_OPTIMIZATION_PLAN.md](HPC_OPTIMIZATION_PLAN.md) (the reasoning) and [PROFILING_RESULTS.md](PROFILING_RESULTS.md)
(the baseline profile).

**Machine:** AMD Ryzen AI 5 340: 6 cores / 12 threads, L2 1 MB per core, L3 16 MB, 15.3 GB RAM, no CUDA GPU.

---

## 1. Headline result

| | Before (B0) | After (F, `configs/hpc.yaml`) | Change |
|---|---:|---:|---:|
| **Total `run-all` time** | **153.0 s** | **39.0 s** | **3.9× faster** |
| Peak memory (RSS) | 1,062 MB | 699 MB | −34 % |
| Feature matrices | | | identical (bit-for-bit) |
| Submission grid (96 images) | | | identical |
| CV mean scores (RF 0.9562, SVC 0.9653) | | | identical |
| Hold-out F1 | 0.9731 | 0.9731 | unchanged |

> **How it was measured:** the first 80 training and 16 test images, one run each, back to back, on the same laptop.
> That makes it an **indicative** result, not the official benchmark. The official benchmark (warm-up + 3 repeats,
> full data, "Best performance" power mode) is still to run: `run_benchmark.py --catalog B0` and then `--catalog F`.

---

## 2. Where the time went before we started (the baseline profile)

Full `run-all` on the original data (326 training + 64 test images): **509.8 s**, hold-out F1 0.9003, peak RSS 2.85 GB.

| Stage group | Share of run time | Notes from profiling |
|---|---:|---|
| Feature selection (RFE) | **34.5 %** | 14 sequential steps of 50 trees, **1 core busy** (CPU/wall 1.0) |
| Feature extraction | **32 %** | serial loop over images; compute-bound (IPC 2.8, L1D miss 2.5 %) |
| CSV text I/O (write, label, read) | **23.9 %** | converting floats to text and back; CPU-bound, not disk-bound |
| Model CV + final fits | 6.1 % | |
| Everything else | 3.6 % | inference, plots, overlays |

- On average only **1.41 of 12** logical CPUs were busy.
- Amdahl's law showed that parallelising extraction alone could give at most **1.47×** (1 / (1 − 0.32)). So the order
  of the work was: remove the serial CSV I/O first, then parallelise both extraction and RFE.

---

## 3. What we changed, and what each change gave

Each stage group of the 80 + 16 image run, before and after:

| Stage group | Before (s) | After (s) | Speed-up | Changes applied |
|---|---:|---:|---:|---|
| Feature storage I/O | 36.5 | 0.2 | **≈ 190×** | S4 |
| Feature selection (RFE) | 47.0 | 11.8 | **4.0×** | P4 |
| Feature extraction (train + test + pool start) | 58.0 | 17.7 | **3.3×** | S1, S5, P1, P2, P3 |
| Model CV + fits | 6.0 | 4.3 | **1.4×** | P5, P5b, P6, S6 |
| Inference, evaluation, overlays, rest | 5.5 | 4.9 | 1.1× | I1 (plotting unchanged) |
| **Total** | **153.0** | **39.0** | **3.9×** | |

### 3.1 Serial improvements (Phase 1)

| ID | Change | Course concept | Result |
|---|---|---|---|
| **S4** | Feature matrices saved as binary `.npy` instead of CSV text (`storage.format: npy`) | remove I/O-bound work; Amdahl | storage I/O **36.5 s → 0.2 s** |
| **S1** | Lean descriptors: loop invariants (e.g. Gabor kernels) built once, not per tile | hoist loop invariants | small (profiling predicted < 5 %); output identical |
| **S5** | Lazy imports + one persistent worker pool for train and test | fixed overhead c(p) | 6 workers ready in **0.70 s** (≈ 1.8 s per worker import before) |
| **S6** | Bigger SVC kernel cache (`cache_size: 1000` MB) | memory hierarchy | part of the CV/fit gain |
| S2 | Contiguous tiles | cache locality | implemented, **off** (L1D miss only 2.5 %, little to gain) |
| S3 | float32 storage | precision as a lever | implemented, **off** until the full-data accuracy check passes |

### 3.2 Parallel improvements on one node (Phase 2)

| ID | Change | Course concept (OpenMP) | Result |
|---|---|---|---|
| **P1** | Process pool over images: 6 workers, dynamic schedule, chunk size 2 | `parallel for` + `schedule(dynamic)` | extraction **3.56×**; load imbalance (max ÷ mean busy time) **1.04** |
| **P2** | Workers write straight into one shared-memory output matrix | `shared` vs `private` data | no result copies or pickling; lower peak RSS |
| **P3** | Inner library threads limited to 1 per worker | nested parallelism / oversubscription | stops 6 × 12 threads fighting for 6 cores (173 threads were seen before) |
| **P4** | RFE steps stay in order; the 50 trees inside each step are built on 6 threads | loop-carried dependency: parallelise inside the step | RFE **47.0 s → 11.8 s (3.97×)**, same selected features |
| **P5** | No probability calibration inside CV fits (CV scores use `predict` only) | remove redundant work | identical CV scores |
| **P5b** | Refit only the best model at the end | remove redundant work | one fewer final fit |
| **P6** | All model × fold CV fits flattened into one parallel task list (`cv_n_jobs: 5`) | `collapse` / task parallelism | part of the 1.4× CV gain |

Threads or processes:
- **Processes** for extraction, because that code holds Python's GIL (26 % of cycles are in the interpreter).
- **Threads** for RFE and inference, because the C code underneath releases the GIL.

### 3.3 Inference (Phase 4)

| ID | Change | Result |
|---|---|---|
| **I1** | Tiles split into blocks and predicted on 6 threads (`inference.n_jobs: 6`), results joined in order | `predict.train.infer` **0.90 s → 0.29 s (3.1×)**; labels and probabilities identical |

The first version used a fixed block of 4,096 tiles. That gave only 2 blocks for 6 threads, so just **1.2×**. Capping
the block size at ⌈tiles ÷ workers⌉ fixed it (a granularity lesson). On the augmented data, where single-core
inference took **647 s**, this change matters much more.

### 3.4 Distributed memory (Phase 3)

| ID | Change | Status |
|---|---|---|
| M1 / M2 | MPI extraction: `Bcast` of the image list, cyclic split, `Reduce(MAX/MIN)` timing, `Gatherv` of feature rows | **written and tested by design, not run**: the laptop has no MPI runtime |

---

## 4. Why 3.6–4× and not 6× on 6 cores

- Each image took **0.96 s** of CPU in the parallel run, against **0.60 s** when it ran alone: 1.6× more per image.
  The laptop cannot hold all 6 cores at full clock (power and thermal limit), and the workers share one 16 MB L3.
- 6 ÷ 1.6 ≈ 3.75, and load imbalance 1.04 brings that to about 3.6, which is what we measured.
- This was predicted before coding. The measured GEMM roof scaled only **2.7×** on 12 threads (62 → 166 GFLOP/s), so we
  lowered the expected parallel gain from 5× to about 3.5×.
- Karp–Flatt gives an apparent serial fraction of 0.14 (extraction) and 0.10 (RFE). The busy-time numbers show this is
  clock-frequency loss, not serial code.

---

## 5. How correctness was checked

- `tools/analysis/check_gate.py` compares a before run with an after run:
  - feature matrices with `np.array_equal`;
  - the submission grid;
  - the CV means;
  - F1 within ±0.01.

  **Every check passed exactly.**
- The unit tests in `tests/test_hpc.py` check that:
  - serial = pool for every schedule, with and without shared memory;
  - lean descriptors = baseline;
  - CSV = npy;
  - flat CV = `cross_val_score`;
  - block prediction = one call;
  - a full baseline pipeline = the optimised one.
- Our parallelism never reorders a floating-point sum. We only split whole independent tasks: images, trees and tiles.
  That is why the results are bit-identical.

---

## 6. Other additions

- **Live status line** while a run is going (stage, bar, rate, ETA). Off in pipes and logs; turn it off with
  `--no-progress`.
- **Profiling tools:**
  - `tools/profiling/profile_run_all.py`;
  - `tools/analysis/machine_roofs.py` (memory bandwidth 39.4 GB/s; compute roof 62 / 166 GFLOP/s);
  - `tools/analysis/check_gate.py`;
  - the runbook in [PROFILING_RUNBOOK.md](PROFILING_RUNBOOK.md).
- **Configs:**
  - `configs/hpc.yaml` (all optimisations on);
  - `configs/experiments/augmented_hpc.yaml` (the same settings for the data in `data/augmented/`).

---

## 7. Still to do

1. The official B0 / F benchmark: warm-up + 3 repeats, median, both datasets. The run-to-run noise is large: 510 s,
   698 s and 748 s for the same code, a **47 % spread**.
2. Sweeps to tune `hpc.yaml`: workers and chunk size (P1), RFE threads (P4), cache size (S6). Then a scaling analysis
   with speed-up, efficiency, Karp–Flatt and a USL fit.
3. The S3 float32 accuracy check on the full data.
4. Install MS-MPI and run M1/M2 with `mpiexec -n 1…6`.
5. On the augmented data (11,919 s baseline), the serial **final SVC fit** becomes the next bottleneck: about 28 % of the
   optimised run.

**Run it:** `cricket-detector run-all -c configs/hpc.yaml`
