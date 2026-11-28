# 2. HPC fundamentals (Weeks 1–2), each linked to the project

Each question gives the concept in plain words first, then **"In our project"** with the evidence.

---

## 2.1 Why HPC, and the three limits

### Q: What are the three ways a single machine runs out?
**Answer:** **Compute** (the work takes too long), **memory** (the data does not fit) and **I/O** (data cannot be read or
written fast enough). Each has its own remedy, and they interact.

**In our project:**
- **Compute:** extraction and RFE.
- **Memory:** the augmented run peaked at 8 GB of 15.3 GB, which limits how many workers can hold data at once.
- **I/O:** 24 % of the baseline was CSV text.

We addressed all three: parallelism for compute, binary storage and float32 for memory and I/O.

### Q: What ended the "free lunch", and why does it matter to you?
**Answer:** Dennard scaling ended around 2005. Transistors kept shrinking, but power density no longer stayed constant,
so clock speeds stalled at about 3–4 GHz. Since then, speed has come from **more cores**, not faster ones, so software
must be parallel to get faster.

**In our project:** the baseline used ~1 core of 6, so on this laptop the speed was there but unused.

### Q: What is the von Neumann bottleneck?
**Answer:** Instructions and data share one memory over one path, so the processor often waits for data. Caches,
prefetchers, SIMD, multicore and GPUs are all workarounds for it.

---

## 2.2 Memory hierarchy and locality

### Q: Describe the memory hierarchy and the latencies.
**Answer:** Registers → L1 (~1 ns) → L2 (~4 ns) → L3 (~20 ns) → DRAM (~100 ns) → SSD (~100 µs). Each level is roughly
10× slower and 10× bigger than the one above it. Performance engineering means keeping the hot data high in this pyramid.

**In our project:** L1 480 KB in total, L2 1 MB per core, L3 16 MB shared. One image's working set is ≈ 15.4 MB, about
the whole L3. One tile is 60–180 KB, which fits in L2.

### Q: What are temporal and spatial locality?
**Answer:**
- **Temporal locality:** you reuse the same data soon.
- **Spatial locality:** you use its neighbours soon.

Memory moves in **64-byte cache lines**, so touching one float64 brings in 8 values. Unit-stride access uses all of them.

**In our project:** a tile is a *view* of the image, so stepping to its next row jumps 4,800 B (gray) or 14,400 B (RGB).
That is strided access, like the lecture's `cache_locality.c` column-major loop. S2 copies each tile to contiguous memory.

### Q: Did S2 (contiguous tiles) help? Why or why not?
**Answer:** We predicted a gain **below 5 %** and treated S2 as a test of that prediction. AMD uProf showed an L1D miss
rate of only **2.5 %** and IPC 2.8 for one worker, so memory locality was not the bottleneck: each tile already fits in
L2. If a change is aimed at a bottleneck that is not there, it should give nothing. A measured "no gain, as predicted"
is a valid analysis result. The output is bit-identical either way.

### Q: What is the memory wall?
**Answer:** Compute speed has outgrown memory speed for decades, so many kernels wait for bytes, not for arithmetic. The
ridge point of the roofline keeps moving right.

---

## 2.3 Compute-, memory- or I/O-bound and the roofline

### Q: How did you decide whether extraction was compute- or memory-bound?
**Answer:** With hardware counters (AMD uProf `assess`, 20 images):

| Module | Share of cycles | IPC | L1D miss % |
|---|---:|---:|---:|
| whole process | 100 % | **2.80** | **2.5** |
| LBP kernel (`_texture`) | 12 % | **4.30** | 0.06 |
| Python interpreter | 26 % | 2.00 | 2.1 |

A high IPC with few cache misses means **compute-bound**, so more cores help (P1) and cache tricks do not (S2). It also
showed **26 % of cycles in the Python interpreter**: interpretive overhead from many small calls per tile.

### Q: Explain the roofline model.
**Answer:** A kernel does W FLOPs and moves Q bytes, so its arithmetic intensity is I = W / Q. The attainable
performance is `min(π, β × I)`, where π is the peak compute and β the memory bandwidth. Below the ridge point I* = π / β
the kernel is memory-bound; above it, compute-bound. It gives an upper bound that no code can beat, and tells you
which family of optimisation can help.

**In our project:** β = 39.4 GB/s and π = 62 GFLOP/s (1 thread), so I* ≈ 1.6 FLOP/byte. With all threads, π = 166
and I* ≈ 4.2.
- **Gabor `filter2D`:** a 21×21 kernel is ~880 FLOPs per output pixel, far right of the ridge, so compute-bound.
- **Histograms and statistics:** almost no FLOPs per byte, so memory-bound.
- **CSV parsing:** it is not even on the roofline. It is text processing, measured by time, not FLOP/s.

### Q: Where does the CSV stage sit, I/O-bound or CPU-bound?
**Answer:** That is a subtle one. It *looks* like I/O, but CPU/wall was **1.0**: the core was fully busy, not waiting for
the disk. The time went on formatting floats into text (`to_csv` → `get_values_for_csv`, 134k `astype` calls). So it was
**CPU-bound text formatting**. The fix was to remove the formatting (binary `.npy`), not to buy a faster disk or
parallelise the writer.

---

## 2.4 Parallel hardware

### Q: What is SMT / hyperthreading and what did you expect from it?
**Answer:** Two hardware threads share one core's execution units. That hides stalls (memory waits), but it does not add
arithmetic units. For compute-bound work, 12 threads on 6 cores give little more than 6.

**In our project:** a float64 GEMM ran only **2.7× faster on 12 threads** than on 1. That is why the plan uses p = 6
workers and marks p = 6 on every scaling plot.

### Q: What is NUMA, and did you tune for it?
**Answer:** On a multi-socket node, each socket has "near" and "far" memory. A remote access costs 1.5–2× more, and a
page lives where it was **first touched**. We did **not** tune for it, on purpose: the laptop has one socket and one
memory domain. We say so rather than pretend to tune it.

### Q: What is false sharing? Can it happen in your shared-memory matrix?
**Answer:** Two threads write *different* variables that sit in the *same* 64-byte cache line, so the line keeps moving
between cores. In our P2 shared matrix each worker writes whole images, and one image is 64 × 3,290 × 8 B =
**1,684,480 B = exactly 26,320 cache lines**. The shared block is page-aligned, so image boundaries fall on cache-line
boundaries. Two workers never write the same line. Each worker writes a whole image at once, not element by element, so
nothing goes back and forth between cores.

### Q: What is Flynn's taxonomy and where is your code in it?
**Answer:** SISD, SIMD, MISD, MIMD. Our process pool is **MIMD** (independent instruction streams on different cores),
used in **SPMD** style: the same program on different images, exactly as MPI does. Inside each worker, NumPy and OpenCV
use **SIMD** (AVX) instructions on contiguous arrays.

---

## 2.5 Threads, processes and the GIL

### Q: Threads or processes: what is the difference?
**Answer:**

| Threads | Processes |
|---|---|
| share one address space | separate address spaces |
| cheap to create | more expensive (on Windows a fresh interpreter: `spawn`) |
| communicate by writing memory | communicate by messages or explicit shared memory |
| hazard: **race conditions** | hazard: communication cost, **deadlock** |
| OpenMP model | MPI model |

### Q: Why did you use processes for extraction but threads for RFE and inference?
**Answer:** Because of Python's **GIL** (global interpreter lock). Only one thread can run Python bytecode at a time.
- **Extraction** runs many small Python calls per tile: 26 % of its cycles are in the interpreter. Threads would take
  turns on the GIL, so we use **processes**.
- **RFE** (scikit-learn's tree builder) and **inference** (libsvm's predict) spend their time in C code that **releases
  the GIL**, so threads run in parallel there. They also share one copy of the data or model, and nothing has to be
  pickled. We measured it: 6 threads gave **4.4×** for SVC prediction, with identical probabilities.

### Q: What does `spawn` cost you on Windows?
**Answer:** Windows cannot `fork`, so every worker is a new Python interpreter that re-imports everything. py-spy showed
≈ **1.8 s of imports per process**, and about **27 %** of all sampled CPU time in a small whole-pipeline profile. That
is a fixed overhead per worker, the c(p) term in "Amdahl with overhead". S5 fixes it with lazy imports, so workers never
load pandas or scikit-learn, and with **one pool reused** for train and test. Measured: 6 workers ready in **0.70 s**.

---

## 2.6 Precision

### Q: Why is lower precision a performance lever?
**Answer:** Half the bytes means half the memory traffic, half the file size and half the RAM. On hardware with
low-precision units it also doubles arithmetic throughput. The cost is numerical care: overflow, rounding, accuracy loss.

**In our project:** S3 stores features as float32. The training matrix goes 549 MB → 275 MB, and 3.8 → 1.9 GB on the
augmented data. It is **implemented but switched off** in `hpc.yaml`, because float32 is not bit-identical. Its gate is
`allclose(rtol=1e-6)` plus F1 within ±0.01, and RFE rankings can flip on near-ties. It needs its own accuracy check on
the full data before we enable it.

### Q: Why can a parallel sum differ from a serial one?
**Answer:** Floating-point addition is **not associative**: (a + b) + c ≠ a + (b + c). A parallel reduction changes the
order of additions, so the result can change in the last digits and differ between thread counts.

**In our project:** our parallelism does **not** reorder any reduction. Each image is computed entirely by one worker
with the same code, and the random-forest seeds are drawn before the trees are distributed. That is why we get
**bit-identical** results and can use `array_equal` as the gate, instead of a tolerance.

---

## 2.7 Decomposition, granularity, load balance

### Q: What kinds of decomposition did you use?
**Answer:**
- **Data decomposition** (same operation, different data): images in P1 and M1, tile blocks in I1, trees in P4.
- **Task decomposition** (different operations at once): the flat (model × fold) CV list in P6.
- **Pipeline decomposition:** not used. Overlapping test extraction with training (X3) is a stretch idea, because both
  compete for the same cores.

### Q: What is granularity and how did it affect you?
**Answer:** Granularity is the size of a task compared with its communication or scheduling overhead. Fine tasks
balance well but cost more overhead; coarse tasks cost little but can leave workers idle. Three places in our project:
- **Image-level extraction** is coarse (0.6 s against 2 ms of communication), which is good.
- **The 16-image test split** gave only 8 tasks of 2 images for 6 workers, so the second round left 4 workers idle:
  imbalance 1.38 and only 2.8×. Too *coarse* for that size.
- **Inference with fixed 4,096-tile blocks** gave only 2 blocks for 5,120 tiles, so 4 of 6 threads had nothing to do
  and we got 1.2×. Capping the block at ⌈n / workers⌉ gave 3.1×. We found this by measuring.

### Q: Why does load balancing matter, and what did you do?
**Answer:** The total time is set by the **slowest** worker, not the average. Our laptop has mixed Zen 5 and Zen 5c cores,
so a static equal split would wait for the slow cores. We implemented OpenMP-style `static`, `dynamic` and `guided`
schedules and use `dynamic` (chunk 2) by default. We **measure** the balance: `imbalance_max_over_mean` (max/mean
worker busy time) was **1.04** on the 80-image train split.

### Q: What is an embarrassingly parallel problem? Do you have one?
**Answer:** Tasks with no communication between them: parameter sweeps, CV folds, batch inference over independent
inputs. Extraction (independent images), CV folds and tile prediction are all embarrassingly parallel. They need no
MPI and should scale until cores, memory bandwidth or power run out.
