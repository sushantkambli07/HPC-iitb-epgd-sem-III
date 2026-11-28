# 4. Shared-memory parallelism (Week 3, OpenMP) and how it maps to our code

Our code is Python, so we did not write `#pragma omp`. We implemented the **same concepts** with Python tools.
`src/cricket_detector/features/parallel.py` starts with the OpenMP → Python mapping table, and every place is marked
`[HPC P1]`, `[HPC P4]` and so on.

| OpenMP concept | Our implementation | ID |
|---|---|---|
| `#pragma omp parallel for` | process pool over images (`ProcessPoolExtractor`) | P1 |
| `schedule(static / dynamic / guided, chunk)` | `make_tasks()` + `imap_unordered(chunksize=1)` | P1 |
| `shared(A)` / `private(tmp)` | one `multiprocessing.shared_memory` output matrix; locals inside each worker | P2 |
| `OMP_NUM_THREADS`, nested parallelism | 1 OpenCV/BLAS thread per worker (`cv2.setNumThreads`, `threadpool_limits`, env vars) | P3 |
| loop-carried dependency | RFE steps stay sequential; trees inside each step in parallel (`n_jobs`) | P4 |
| `sections` / `collapse(2)` | one flat task list over (model × fold) in CV | P6 |
| parallel threads over independent rows | thread pool over tile blocks in inference | I1 |
| optimisation checklist: remove redundant work | no calibration inside CV; refit only the winner; hoist invariants | P5, P5b, S1 |

---

## 4.1 Basics

### Q: What is the fork–join model?
**Answer:** The program runs serially, **forks** a team of threads for a parallel region, and **joins** back to one
thread at the end of the region. In our code, the pool is the team; it is created once (S5) and reused for the train and
test splits. Each `extract()` call is one parallel region, with an implicit "barrier" when all tasks have returned.

### Q: When is a loop safe to parallelise?
**Answer:** When every iteration writes its own output and no iteration reads what another one writes, so there is no
loop-carried dependency. Our image loop qualifies: image *i* reads only its own file and writes only rows
`i × 64 … i × 64 + 63`. The RFE loop does not: step *k* needs the importances from step *k − 1*.

### Q: OpenMP parallelises with threads. Why did you use processes?
**Answer:** Because of Python's GIL. The descriptor loop is Python-heavy: 26 % of its cycles are in the interpreter. Real
threads would mostly take turns. Processes give each worker its own interpreter, which makes them the Python analogue of
OpenMP threads for this loop. Where the C code releases the GIL (tree building, libsvm predict), we did use threads (P4, I1).

---

## 4.2 Scheduling

### Q: Explain static, dynamic and guided scheduling.
**Answer:**

| Schedule | How | Good for | Cost |
|---|---|---|---|
| `static` | p equal blocks up front | uniform work | lowest overhead, but the slowest worker sets the end time |
| `dynamic, c` | tasks of c items, handed to whichever worker is idle | uneven work, mixed cores | one message per task |
| `guided, c` | big tasks first, then smaller: size ⌈remaining / p⌉, never below c | uneven work with less overhead | in between |

Our `make_tasks(n, workers, schedule, chunksize)` builds exactly these task lists. Workers pull tasks from a queue
(`imap_unordered` with `chunksize=1`), which is what makes dynamic scheduling dynamic.

### Q: Which schedule did you choose and why?
**Answer:** `dynamic` with chunk 2. The laptop mixes full Zen 5 and slower Zen 5c cores, so equal static blocks would wait
for the slow cores. Chunk 2 keeps the queue overhead small: at 0.6 s per image, one task is about 1.2 s of work against
a few milliseconds per message. This is a starting value from the hardware facts. The `P1` and `P1-chunk` sweeps in
`tools/benchmarking/experiments.yaml` are designed to confirm or replace it.

### Q: The results come back in any order with `imap_unordered`. Is the output still deterministic?
**Answer:** Yes. Every task carries its image index, and each worker writes into rows `index × 64` of the shared
matrix. The **order of completion** varies; the **position of every row** does not. The test
`test_process_pool_matches_serial` checks `array_equal` for all three schedules.

---

## 4.3 Data sharing and races

### Q: What is the difference between shared and private data?
**Answer:**
- **Shared:** one copy that all threads see, e.g. a result array.
- **Private:** each thread gets its own copy, e.g. a scratch variable.

Forgetting to make scratch data private is the #1 OpenMP bug: a silent race.

**In our project (P2):** the output matrix is **shared** (one `shared_memory` block per split). Everything else (image,
tiles, descriptor buffers) is **private** by construction, because every worker is a separate process. Without P2,
every image's 1.68 MB was pickled, sent through a pipe, unpickled and then `vstack`ed in the parent: two extra copies
and a serial loop.

### Q: Why don't you need a lock on the shared matrix?
**Answer:** Writes are **disjoint**: each image owns its own 64 rows, and no two workers write the same element. A race
needs two writers to the same location, or one writer and one reader without ordering. Neither happens. The parent reads
only after every task has returned, which is the join. It is the same reasoning as `c[i] = a[i] + b[i]` in a
`parallel for`, which needs no `critical`.

### Q: What is a race condition? Give the classic example.
**Answer:** `sum += a[i]` in a parallel loop is really load → add → store. Two threads interleave and lose updates, and
the answer changes from run to run. The fixes, in order of preference:
1. `reduction(+:sum)`: private partial sums, combined at the end;
2. `atomic`, for a single cheap update;
3. `critical`, for multi-statement updates. It is correct but serialised.

### Q: Do you have a reduction anywhere?
**Answer:** Implicitly, yes:
- the per-worker busy times are summed into a dictionary in the parent, and the imbalance is max/mean of those;
- in the MPI backend, `Reduce(MAX)` and `Reduce(MIN)` of the compute times;
- the CV mean over folds.

None of them sums floating-point features in parallel, so the results stay bit-identical. A planned MPI demo (M5) would
compute ANOVA F-scores with `Allreduce(SUM)` of per-class counts, sums and sums of squares. It is a textbook reduction,
but **not implemented**, because `f_classif` is only 0.2 % of the time.

### Q: What is a barrier and where is yours?
**Answer:** All threads wait until everyone arrives. Work-sharing loops have an implicit one at the end. We use an
explicit `multiprocessing.Barrier` in one place: the start-up "ping" tasks that measure the pool. Each worker waits at
the barrier, so **each worker answers exactly one ping**, and we get one record per worker for `worker_heavy_modules` and
`worker_cv2_threads`. The end of each `extract()` call is the implicit barrier.

---

## 4.4 Nested parallelism and oversubscription (P3)

### Q: What is oversubscription and did you see it?
**Answer:** Running more busy threads than hardware threads. The OS then time-slices them, caches thrash, and the run can
get **slower** with more workers. We saw it coming: every process starts OpenCV (12 threads) and OpenBLAS (12 threads)
pools by default, and the `quick` profile peaked at **173 threads** on 12 hardware threads.

**Fix (P3):**
- set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and similar variables for the children;
- call `cv2.setNumThreads(1)` and `threadpool_limits(1)` in each worker.

Then p processes × 1 thread ≤ the hardware threads. We verify it with `worker_cv2_threads = [1]` in `run.json`.

### Q: How does that relate to OpenMP's nested parallelism warning?
**Answer:** OpenMP turns nested parallelism off by default, because nested teams multiply: 12 outer × 12 inner = 144
threads. The course advice is one well-sized parallel level. Ours is: parallelism over images, one thread inside.

### Q: And in cross-validation (P7)?
**Answer:** Same issue. 5 CV processes × a random forest with `n_jobs=-1` (12 threads) would be 60 threads. In
`hpc.yaml` the outer CV uses 5 workers and the forest uses 2 threads, so about 10 busy threads on 12.

---

## 4.5 Loop-carried dependency (P4)

### Q: RFE was your biggest stage. Why couldn't you parallelise it like extraction?
**Answer:** RFE removes 20 features per step, 500 → 250, in 14 forest fits. Step *k* decides which 20 features to drop
from the importances of step *k − 1*. That is a **loop-carried dependency**, so the steps cannot run at the same time.
The work **inside** each step can: a forest's 50 trees are independent. So we set `RandomForestClassifier(n_jobs=6)`
inside RFE. Threads work there, because scikit-learn's tree builder releases the GIL, and all threads share one copy of
the matrix.

### Q: What speed-up did that give, and what limits it?
**Answer:** **47.0 s → 11.8 s = 3.97×** on 6 threads, with identical selected features and CV scores. Two limits:
- **granularity:** 50 trees on 6 threads take ⌈50/6⌉ = 9 rounds instead of 8.33, so the efficiency is at most 93 %;
- **power:** CPU time rose from ≈ 47 s to 61.9 s, so each thread ran ≈ 1.3× slower than a lone one. This is the same
  power-limit effect as in extraction.

### Q: Does `n_jobs` change the random forest's result?
**Answer:** No. scikit-learn draws every tree's random seed from `random_state` **before** handing the trees to threads,
so tree *k* is the same tree whichever thread builds it. The checks confirm identical features and identical CV scores.

---

## 4.6 Tasks, sections and collapse (P6)

### Q: What did you do in cross-validation?
**Answer:** The baseline ran two separate CVs, RF then SVC, each with 5 parallel folds. That leaves 7 of 12 threads idle
and starts the worker pool twice. P6 makes **one flat list of 10 tasks** (model × fold) for one `joblib.Parallel` call.
That is the idea of OpenMP `collapse(2)` (merge two loops so there are enough iterations for all workers) and of
`sections` (different jobs running at the same time). The scores are identical to `cross_val_score`, which is tested.

---

## 4.7 The optimisation loop and checklist

### Q: What is the "measure–optimise–remeasure" loop and did you follow it?
**Answer:** Measure a baseline → find the dominant bottleneck → classify it (compute, memory or sync) → apply **one**
change → re-measure and keep it only if it helped. Yes: every item is a config switch, so the ladder table adds one item
per row (`run_benchmark.py --catalog S4`, `P1`, `P4`, …), and `check_gate.py` checks correctness before a timing is
reported.

### Q: What redundant work did you remove (P5 / P5b)?
**Answer:** `SVC(probability=True)` runs a **hidden 5-fold Platt calibration** inside every fit, so one fit costs about
3.6–4.2 plain fits. Cross-validation only calls `predict`, which never uses the probabilities. So P5 uses an SVC
without calibration inside CV, and the scores are identical (tested). P5b fits only the CV winner at the end instead of
both models. The final model still has `probability=True`, because the margin rule needs `predict_proba`.

### Q: What is hoisting a loop invariant (S1)? Give your example.
**Answer:** Don't recompute inside a loop what does not change in the loop. The baseline built the same 8 Gabor kernels
for **every tile**, about 200,000 identical kernels per run. It also converted each tile to uint8 four times and ran
`rgb2hsv` per tile. S1 builds the kernels once per process and converts each image once. The results are bit-identical.
The gain is small, as line_profiler predicted (kernel construction was 4.7 % of Gabor).

### Q: Why didn't you do tiling / cache blocking like the GEMM example?
**Answer:** Our hot kernels (LBP, `filter2D`, HOG, resize) are library calls that are already optimised inside OpenCV
and scikit-image, and the counters show they run from L1/L2 (L1D miss 2.5 %). The course says to use tuned libraries
rather than hand-writing kernels. We could not change *how* they compute anyway: running Gabor or LBP on the whole image
and then cutting tiles would change the border pixels and therefore the features. That is a **stencil** operation, and
the results must stay identical.

### Q: What about SIMD (`omp simd`)?
**Answer:** NumPy, OpenCV and OpenBLAS already use AVX on contiguous arrays inside their C loops. A Python-level change
cannot add it. The stretch item X1 (a Numba `prange` kernel for the HSV histogram) would show SIMD, the histogram race
and the private-histogram fix directly, but it is not implemented.
