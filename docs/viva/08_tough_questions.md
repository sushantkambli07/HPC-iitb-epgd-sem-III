# 8. Tough and critical questions

These are the questions that test whether we understand our own results. Answer them calmly and with numbers, and admit
the limits. An examiner trusts a team that names its own caveats.

---

## 8.1 About the speed-up

### Q: You have 6 cores. Why only 3.6× and not 6×?
**Answer:** We measured why. In the parallel run each image cost **0.96 s** of worker CPU time against **0.60 s** when it
ran alone, which is 1.6× more work per image. That is the laptop's power and thermal limit: it cannot hold 6 cores at
full clock, and the workers also share one 16 MB L3. So 6 / 1.6 ≈ 3.75, and a load imbalance of 1.04 brings that to
≈ 3.6, which is what we measured. We **predicted** this before writing the code: the GEMM benchmark scaled only 2.7× on
12 threads, so we lowered our hypothesis from 5× to 3.5×.

### Q: Why didn't you use all 12 hardware threads?
**Answer:** 12 hardware threads are 6 cores with SMT. SMT shares the arithmetic units, so for compute-bound work
(IPC 2.8) the extra 6 threads add little and also compete for L3 and power. The default is therefore 6. The P1 sweep
(p = 1 … 12) is designed to measure that directly; we would report the measured optimum, which may be slightly above 6.

### Q: Your 3.9× is on 80 images and single runs. Why should we believe it?
**Answer:** It is **indicative**, and we label it that way. Three reasons it is still meaningful:
1. Before and after ran back to back on the same data and settings, and the **correctness gate passed exactly**.
2. Each stage moved by the amount its own model predicted: S4 removed the I/O; P1 and P4 landed on 3.5–4×.
3. The profiling shares on the 40-image subset matched the full data, so the subset is representative of the *shares*.

What it is not: the official number. That needs 1 warm-up + 3 repeats on the full data in "Best performance" mode,
because we measured a 47 % run-to-run spread. Those runs are `run_benchmark.py --catalog B0` and `--catalog F`.

### Q: Isn't most of your gain just from deleting the CSV? That is not HPC.
**Answer:** It is half the story, and it is very much HPC. Week 1 lists I/O as one of the three ways a machine runs out,
and Amdahl's law says serial work caps every parallel gain. While the CSV stayed, extraction alone could never give
more than 1.47×. Removing it is what **allowed** the parallel work to pay off. The parallel stages then contributed
3.3× (extraction) and 4.0× (RFE) on their own. The measured CPU/wall of 1.0 also told us the CSV was CPU-bound text
formatting, not disk-bound, so a faster disk would not have helped. Diagnosing that correctly is the HPC part.

### Q: Did anything not work, or make things worse?
**Answer:** Yes, and those are results too:
- **I1, first version:** 4,096-tile blocks gave only 2 blocks for 6 threads, so 1.2× instead of the expected ≈ 4×.
  Measuring found it, and capping the block size gave 3.1×.
- **The test split:** 16 images = 8 tasks on 6 workers gave imbalance 1.38 and only 2.8×. Too few tasks.
- **S1 and S2:** profiling predicted small gains (Gabor kernel build 4.7 %, L1D miss 2.5 %), and they are small.
- **Karp–Flatt:** it reported a "serial fraction" of 0.10–0.14 that is really clock-frequency loss, not serial code.
- **cProfile** overstated matplotlib's cost tenfold (10.8 % against 1.1 % in py-spy).

---

## 8.2 About correctness and the data

### Q: How do you know you didn't change the science?
**Answer:**
- Hard gates, run by `tools/analysis/check_gate.py` after every change: feature matrices `np.array_equal`, identical
  submission grid, identical CV means, F1 within ±0.01 (we got exactly equal).
- Unit tests in `tests/test_hpc.py`:
  - serial = pool for every schedule, with and without shared memory;
  - lean descriptors = baseline;
  - CSV = npy;
  - calibration-free CV scores = calibrated;
  - flat CV = `cross_val_score`;
  - block prediction = single call;
  - and a full pipeline baseline vs optimised.
- Changes that would not be bit-identical (float32, a parallel calibration, whole-image filters, `cv2.resize`) are off
  or rejected.

### Q: Why is the result bit-identical at all? Parallel floating point usually isn't.
**Answer:** Because none of our parallelism **reorders a floating-point reduction**. Each image is computed by one worker
with exactly the same code. Each tree is built from a seed drawn before the trees are distributed. Each tile is predicted
independently. We split *whole independent tasks*, never the inside of a sum. If we had split a sum across threads,
we would have needed a tolerance.

### Q: Your F1 is 0.90 on the original data and 0.97 on the augmented. Which is right?
**Answer:** Neither is a generalisation estimate. In both, the hold-out set contains SMOTE samples and was also used in
feature selection, which we inherited from Sem-1. The augmented one is even more optimistic, because flipped copies of
the same photo can end up on both sides of the split. For the HPC work F1 is a **consistency check**: same data, same
settings, F1 must stay within ±0.01. We never compare F1 across the two datasets.

### Q: You changed SVC's calibration inside cross-validation (P5). Isn't that changing the model?
**Answer:** No. Cross-validation scores with `predict`, which uses the SVM decision function and never the
probabilities. The calibration inside every CV fit was computed and thrown away. Removing it gives **identical CV scores**
(tested). The final model is still fitted with `probability=True`, because the margin rule needs `predict_proba`.

---

## 8.3 About choices

### Q: Why not just use a GPU?
**Answer:**
1. There is no CUDA GPU, only an integrated Radeon.
2. The kernels are tiny: 100×75-pixel tiles. Week 1 notes that a GPU kernel launch costs 5–10 µs, so small kernels are
   latency-bound, and transfer plus launch overhead would dominate.
3. The OpenCL versions of the filters are not guaranteed bit-identical, so the features would change.
4. Most of our time was RFE (trees) and CSV text, not dense maths.

The GPU ideas (offload cost, batching, lower precision) are still in our analysis, as concepts.

### Q: Why not just use fewer RFE steps, fewer trees or fewer features? That would be much faster.
**Answer:** That changes the model, so it is model tuning, not an HPC optimisation. Our objective was the same results,
faster. The same goes for a faster resize (different interpolation, different pixels) and FFT-based Gabor (different
rounding). They are all in the plan's "considered and rejected" table.

### Q: Why Python multiprocessing instead of writing C with real OpenMP?
**Answer:** The pipeline is Python and its hot work is already inside C libraries (OpenCV, scikit-image, libsvm,
scikit-learn's Cython trees). Rewriting them in C would change the implementations and the bit-exact features. The
course concepts are not tied to the language. We implemented the same patterns (`parallel for`, schedules, `shared` and
`private`, nested limits, the loop-carried dependency, collapse) and measured them with the same methods.

### Q: Is MPI useful if you never ran it?
**Answer:** We say clearly that it is written and tested by design but **not run**: the laptop lacks an MPI runtime. The
design follows the course (SPMD, Bcast, cyclic split, Gatherv, Reduce(MAX/MIN) with Wtime). On one node it can at best
match the pool. Its value is the measured communication cost compared with the α–β prediction, and a backend that runs
unchanged on a cluster. Installing MS-MPI and running `mpiexec -n 1…6` is a short next step.

---

## 8.4 About the method

### Q: What would you do with one more week?
**Answer:** In order:
1. The official **B0 / F benchmark**: warm-up + 3 repeats, median, "Best performance" mode, both datasets.
2. The **sweeps** that tune `hpc.yaml` (P1 workers and chunk, P4, S6) and the scaling analysis: speed-up, efficiency,
   Karp–Flatt, USL fit, p = 6 marked.
3. The **S3 float32** accuracy gate on the full data.
4. **MS-MPI** + the M1/M2 runs, with an α–β ping-pong to compare the predicted and measured gather times.
5. On the augmented data, attack the **final SVC fit**, the remaining serial wall, without changing its calibration.

### Q: What would change on a cluster?
**Answer:**
- Extraction scales across nodes with the MPI backend: it is coarse-grained, under 1 % communication.
- The 6-core power limit disappears, because server cores sustain their clocks.
- NUMA would matter on multi-socket nodes: pin processes and use first-touch.
- The final gather would become the network-bound step, so M3 (MPI-IO, every rank writes its own rows) would replace it.
- The sequential RFE chain and the final SVC fit would then dominate: Amdahl again.

### Q: Which course concept was most useful?
**Answer:** **Amdahl's law with measured shares.** It told us, before any code, that parallelising the "obvious" stage
(extraction) could give at most 1.47×, and that the real order was: remove the serial I/O, then parallelise RFE and
extraction. The second most useful was the **roofline / hardware counters** pair. It told us extraction was
compute-bound (IPC 2.8), so cores would help and cache tricks would not.

### Q: If you had to name one mistake you made?
**Answer:** Assuming a 5× parallel speed-up from 6 cores before measuring the machine. The GEMM roof (2.7× on 12
threads) corrected it to 3.5×, and the measurement agreed. Another: the first inference block size ignored granularity.
Both were caught because we measured before claiming anything.

### Q: Explain your whole project in one sentence.
**Answer:** We profiled a serial image-classification pipeline, found that a quarter of it was text I/O and the biggest
stage was a single-core feature selection, removed the I/O and parallelised the three independent levels (images, trees,
tiles) with course patterns, and got ≈ 3.9× with bit-identical results, while explaining with Amdahl, the roofline and
the per-image busy time why it is 3.9× and not 6×.
