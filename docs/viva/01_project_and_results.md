# 1. The project: objective, starting point, what we changed, results

Sources: [HPC_OPTIMIZATION_PLAN.md](../hpc/HPC_OPTIMIZATION_PLAN.md) §2–§5,
[PROFILING_RESULTS.md](../hpc/PROFILING_RESULTS.md), [HPC_CONCEPTS_IN_CODE.md](../hpc/HPC_CONCEPTS_IN_CODE.md).

---

## 1.1 Problem and objective

### Q: What does your project do, in one minute?
**Answer:** `cricket-detector` detects a ball, a bat and stumps in cricket photos. Every image is resized to 800×600 and cut
into an 8×8 grid of 64 tiles. For each tile we compute 3,290 hand-crafted features: HOG, LBP, HSV colour, edges, shape,
statistics and Gabor. Then we select features with SelectKBest and RFE, balance the classes with SMOTE, scale, run PCA,
and pick between a random forest and an RBF SVM with 5-fold cross-validation. The best model labels every tile.
`run-all` runs the whole chain: extract → label → train → predict → mark. It was a faithful, almost completely serial
port of our Semester-1 notebooks, and our HPC job was to make it fast.

### Q: What exactly was the objective?
**Answer:** To make `run-all` (time-to-solution) and its stages faster on **one laptop**, using the course techniques,
**without changing the results**, and to explain every gain, and every non-gain, with a course performance model.
"Without changing results" is a hard gate. The feature matrix must be bit-identical, the submission grid identical, and
the hold-out F1 within ±0.01.

### Q: Why is this an HPC problem at all? It is not a supercomputer job.
**Answer:** The course defines HPC by the limits a machine runs into: compute, memory and I/O. All three show up here.
- **Compute:** 390 images × 64 tiles × 7 descriptors, plus 14 random-forest fits inside RFE.
- **Memory:** the training matrix is 549 MB in float64 and 3.8 GB on the augmented data, where peak memory reached
  8 GB of 15.3 GB.
- **I/O:** a 1.2 GB CSV is written, parsed and rewritten several times.

The augmented dataset took **3.3 hours** for one run. The techniques are the course's, applied at laptop scale.

### Q: Why did you choose time-to-solution as the metric?
**Answer:** That is what a user waits for. Week 5 separates time-to-solution, throughput and step time. We report all
three levels: the total `run-all` time, the per-stage times from `run.json`, and per-stage throughput such as
images/s and `busy_s_per_image`. Speed-ups are always paired with absolute seconds, so a slow baseline cannot fool us.

---

## 1.2 The workload

### Q: How big is the workload?
**Answer:**

| Quantity | Value |
|---|---|
| Images | 326 labelled train + 64 test (original); 2,282 + 576 (augmented, 7× / 9× copies) |
| Tiles | 64 per image → 20,864 training tiles |
| Features per tile | 3,290 (HOG is 3,168 of them) |
| Training matrix | 20,864 × 3,290 float64 = **549 MB**; CSV text ≈ 1.2 GB |
| Result per image | 64 × 3,290 × 8 B = **1.68 MB** |
| Compute per image | ≈ **0.6 s** (measured, serial) |
| RFE | 500 → 250 features in steps of 20 = **14 forest fits** of 50 trees on 20,864 rows |

### Q: Which part is parallel by nature?
**Answer:**
- **Extraction** is embarrassingly parallel: every image is independent.
- **CV folds and models** are independent fits.
- **Prediction** is independent per tile.
- **RFE** is the exception. Each step needs the feature importances of the previous step, so the 14 steps are a
  chain. Only the trees inside each step are parallel.

### Q: What is the granularity of the image-level parallelism?
**Answer:** Coarse. One image is ≈ 0.6 s of compute and returns 1.68 MB. Even at 1 GB/s that is about 2 ms of
communication, so T_comm / T_comp ≈ 0.3 %. Communication cannot be the limit. Cores, memory bandwidth or power will be.

---

## 1.3 The machine

### Q: What hardware did you use, and how did it shape the plan?
**Answer:** An AMD Ryzen AI 5 340 laptop: 6 cores / 12 hardware threads (SMT), mixed Zen 5 and Zen 5c cores, L2 1 MB per
core, L3 16 MB shared, 15.3 GB RAM, one socket, and an integrated Radeon GPU without CUDA. Before measuring anything we
wrote down predictions from these facts:
- SMT gives less than real cores, so mark p = 6 on every plot.
- The mixed cores mean dynamic scheduling should beat static.
- One socket means NUMA does not apply.
- There is no CUDA, so GPU techniques can be discussed but not run.
- Thermal and power limits add noise.

Each prediction is then confirmed or refuted by a measurement (plan §4).

### Q: Did you measure the machine itself?
**Answer:** Yes, with `tools/analysis/machine_roofs.py`. A STREAM-style triad gave memory bandwidth β = **39.4 GB/s**. A
float64 GEMM gave π = **62 GFLOP/s on 1 thread** and **166 GFLOP/s on 12 threads**. That is only **2.7×** for 12 threads,
which was our first warning that this laptop cannot run all cores at full speed together. We lowered our parallel
expectation from 5× to **3.5×** *before* implementing anything.

---

## 1.4 Starting point (baseline)

### Q: What was your baseline?
**Answer:** The unmodified code (`configs/default.yaml`), everything serial, CSV storage. One `run-all` on the original
data took **509.8 s**, with peak memory 2.85 GB and hold-out weighted F1 **0.9003**.

| Group | Wall (s) | Share | CPU/wall | Meaning |
|---|---:|---:|---:|---|
| RFE feature selection | 175.7 | **34.5 %** | 1.0 | compute, **1 core** |
| Feature extraction | 163.3 | **32.0 %** | 1.5 | compute, ~1.5 cores (OpenCV threads) |
| CSV text I/O | 121.6 | **23.9 %** | 1.0 | CPU-bound text formatting |
| Model CV + fits | 30.9 | 6.1 % | multi-process | partly parallel already |
| Inference, overlays, rest | 18.3 | 3.6 % | 1.0 | small |

### Q: What did the baseline tell you?
**Answer:** Three things.
1. On average only **1.41 of 12** hardware threads were busy. The machine was mostly idle.
2. The biggest stage was **RFE, not extraction**, because `rfe_n_jobs` was unset, so it ran on one core.
3. **A quarter of the run** turned numbers into text and back. That does no useful computation.

Optimising the model fits first (6 %) would have been "optimising a non-hotspot", which the Profilers deck warns against.

### Q: Is 509.8 s your official "before" number?
**Answer:** No, and we say so. It is a single run without warm-up. The same code on the same data also took 698 s and
748 s, a **47 % spread** caused by power mode and temperature. We use that run for **shares**, which do not depend on the
machine's speed. The official before/after needs warm-up, 3 repeats and the median, in "Best performance" power mode
(`run_benchmark.py --catalog B0` and `--catalog F`).

---

## 1.5 What we changed

### Q: Summarise the optimisations.
**Answer:** Four phases, each item with an ID used in the code comments (`[HPC S4]` etc.) and in the config:

| Phase | ID | Change | Course concept |
|---|---|---|---|
| 1 lean serial | **S4** | CSV text → binary `.npy`, memory-mapped; `label` no longer rewrites the matrix | remove I/O-bound work; Amdahl |
| | S3 | float32 storage (implemented, kept off until its accuracy gate passes) | precision as a lever |
| | S1 | Gabor kernels built once; uint8 and HSV converted once per image | hoist loop invariants |
| | S2 | contiguous tiles | cache locality |
| | **S5** | lazy imports + one persistent pool | fixed overhead c(p) |
| | S6 | bigger SVC kernel cache | memory hierarchy (cache vs recompute) |
| 2 shared memory | **P1** | process pool over images, static/dynamic/guided schedules | `parallel for`, `schedule` |
| | P2 | workers write into one shared-memory matrix | `shared(A)`, no race |
| | P3 | one library thread per worker | nested parallelism / oversubscription |
| | **P4** | parallel trees inside each RFE step | loop-carried dependency |
| | P5 / P5b | no hidden SVC calibration inside CV; refit only the winner | remove redundant work |
| | P6 / P7 | one flat (model × fold) task list | `sections` / `collapse` |
| 3 MPI | M1 / M2 | SPMD extraction: Bcast, cyclic split, Gatherv, Reduce(MAX/MIN) | distributed memory, collectives |
| 4 inference | **I1** | predict tiles in blocks on threads | offline batch inference = shard + parallel tasks |

`configs/default.yaml` is still the exact baseline. `configs/hpc.yaml` switches everything on. Any single item can be
tested on its own with one `-o` override.

### Q: Why in that order?
**Answer:** Amdahl's law, computed from the measured shares.

| What we parallelise | f | Ceiling S_max = 1 / (1 − f) |
|---|---:|---:|
| extraction only | 0.32 | **1.47×** |
| extraction + RFE | 0.665 | 2.98× |
| extraction + RFE + CV | 0.726 | 3.65× |
| the same, after removing the CSV I/O first | ≈ 0.94 | ≈ 17× of the new total |

The serial text I/O caps every later gain, so it had to go first. RFE had to be parallelised as well as extraction.

---

## 1.6 Results

### Q: What speed-up did you get?
**Answer:** On a subset of 80 training and 16 test images, one run each:

| Stage group | Before (s) | After (s) | Factor |
|---|---:|---:|---:|
| Feature extraction | 58.0 | 17.7 | 3.3× |
| Feature storage I/O | 36.5 | 0.2 | ≈ 190× |
| RFE | 47.0 | 11.8 | 4.0× |
| CV + fits | 6.0 | 4.3 | 1.4× |
| Rest | 5.5 | 4.9 | 1.1× |
| **Total `run-all`** | **153.0** | **39.0** | **3.9×** |
| Peak memory | 1,062 MB | 699 MB | −34 % |

The plan had predicted ≈ 3.8× (range 3–5×), and the parallel stages landed on the 3.5× hypothesis. These are **indicative**
numbers. The official benchmark with repeats on the full data is the next step.

### Q: Did the results stay correct?
**Answer:** Yes, bit for bit where they should be. `tools/analysis/check_gate.py` compares the two runs:
- the feature matrices are `np.array_equal`: serial CSV against a 6-worker pool with lean descriptors and `.npy`;
- the submission grid is identical;
- the CV means are identical to the last digit (RF 0.9562, SVC 0.9653);
- the hold-out F1 is 0.9731 → 0.9731.

Unit tests also check serial = pool for all three schedules, shared memory on and off, CSV = npy, and identical CV and
prediction results.

### Q: Why is the F1 0.9731 in that check but 0.9003 in the baseline?
**Answer:** Different data. The check used the first 80 images of the working copy, which holds the **augmented** set,
and augmented copies of one photo can land on both sides of the hold-out split, so its F1 is optimistic. 0.9003 is the
original data. We only compare F1 between runs **on the same data**: 0.9731 against 0.9731.

### Q: What is the most important lesson of the project?
**Answer:** Measure before optimising. Our intuition said "parallelise feature extraction". The measurements said:
- the biggest stage is RFE;
- a quarter of the run is text I/O;
- extraction alone can never give more than 1.47×.

Then the hardware said 6 cores give about 3.5×, not 6×. Every one of those was a number, not an opinion, and each one
changed the plan before we wrote code.
