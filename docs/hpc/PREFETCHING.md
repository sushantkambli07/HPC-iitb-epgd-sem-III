# Prefetching: what it is, and where it fits in this project

This note explains what prefetching is in HPC, where it already works in `cricket-detector` without us asking,
and where we could add it on purpose. It also explains why the gain on this laptop is small, using our own
profiling numbers.

Related documents: [PROFILING_RESULTS.md](PROFILING_RESULTS.md) (the counters used below),
[OPTIMISATION_SUMMARY.md](OPTIMISATION_SUMMARY.md) (changes S1–S6, P1–P6, I1),
[HPC_CONCEPTS_IN_CODE.md](HPC_CONCEPTS_IN_CODE.md).

---

## 1. What prefetching is

**Prefetching means asking for data before the code needs it**, so the data is already close to the processor when
the code gets there. It does not make memory or the disk any faster. It **hides latency** by doing the waiting at
the same time as useful work.

The reason it matters is the memory hierarchy (see the von Neumann bottleneck in
[../viva/02_hpc_fundamentals.md](../viva/02_hpc_fundamentals.md)):

| Level | Latency (approx.) | On our laptop |
|---|---:|---|
| L1 cache | ~1 ns | 48 KB data per core |
| L2 cache | ~4 ns | 1 MB per core |
| L3 cache | ~20 ns | 16 MB shared |
| DRAM | ~100 ns | 15.3 GB |
| SSD | ~100 µs | 2.6 GB of raw images in `data/raw/` |
| Network file system on a cluster | ~1–10 ms | (not used here; relevant for MPI on a cluster) |

A core at ~4 GHz can do several hundred instructions in the time one DRAM access takes. If each load waits for
DRAM, the core sits idle. A prefetch starts the slow access early and lets the core keep working.

### 1.1 The main kinds of prefetching

| Kind | Who does it | What it fetches | Example |
|---|---|---|---|
| **Hardware prefetch** | the CPU, automatically | cache lines, from DRAM/L3 into L2/L1 | it sees a stream or a constant stride and fetches the next lines |
| **Software prefetch** | the programmer or compiler | cache lines | C: `__builtin_prefetch(&a[i + 16]);` or `_mm_prefetch` |
| **OS readahead** | the operating system | file pages, from disk into RAM (page cache) | sequential `read()`, `mmap` + `madvise(MADV_WILLNEED)` |
| **Application prefetch (double buffering)** | the program | whole work items (files, images, batches) | a background thread loads image *i + 1* while image *i* is processed |
| **GPU / distributed versions** | runtime / programmer | pages or messages | `cudaMemPrefetchAsync`; MPI `Irecv` posted before the data is needed |

All of these follow the same idea: **overlap the wait with computation**.

### 1.2 Two rules for a useful prefetch

1. **Prefetch distance.** Fetch far enough ahead to cover the latency, but no further:

   ```
   distance (in iterations) ≈ latency of one fetch ÷ time of one iteration of work
   ```

   Too late means the code still waits. Too early means the data may be evicted before it is used, and it takes
   up space that other data needed (**cache pollution**).

2. **Prefetching only helps when the code waits for data.** If the code is **compute-bound**, there is little wait
   to hide, so there is little to gain. This is the key point for our project (section 4).

### 1.3 A small C example (the classic course example)

Hardware prefetchers handle simple patterns (`a[i]`, `a[i + stride]`) on their own. Software prefetch is useful when
the address is **irregular**, such as an indirect access `a[idx[i]]`, which the hardware cannot guess:

```c
for (int i = 0; i < n; i++) {
    __builtin_prefetch(&a[idx[i + 16]], 0, 1);  /* read, low temporal reuse; 16 = distance */
    sum += a[idx[i]];
}
```

Without the prefetch, every `a[idx[i]]` can be a DRAM miss (~100 ns). With it, the miss for iteration `i + 16`
overlaps the work of iterations `i … i + 15`.

---

## 2. Where prefetching already works in the project (without explicit code)

### 2.1 Hardware prefetch on tile rows (explains why S2 was left off)

`iter_tiles` in [tiling.py](../../src/cricket_detector/features/tiling.py) gives each descriptor a **view** of a
tile. A 100 × 75 gray tile is 100 rows of 600 B, and the rows are 4,800 B apart. That is a **constant stride**.

The Zen 5 cores have stream and stride prefetchers in L1 and L2. A constant-stride pattern like this one is what they
are built to detect, so the next tile rows are fetched before the descriptor reaches them. This fits what we
measured:

- L1D miss rate **2.5 %** for the whole process, and **0.06 %** in the LBP kernel (IPC 4.3);
- that is why **S2 (contiguous tiles)** was predicted to give < 5 % and is switched off. The hardware prefetcher
  already does most of what the copy into a contiguous block would do.

> Viva point: S2 and hardware prefetching attack the same problem (strided access). Our counters show the hardware
> already solved it, so S2 had little left to win.

### 2.2 OS readahead on the feature matrix (S4)

[feature_store.py](../../src/cricket_detector/data/feature_store.py) opens `features_<split>.npy` with
`np.load(..., mmap_mode="r")`. `read_labelled` then reads either the whole matrix in order (`np.asarray(store.X)`)
or a subset of rows (`store.X[rows]`).

- When the reads are **sequential**, the OS sees the pattern and reads ahead into the page cache. This is part of
  why storage I/O fell from **36.5 s to 0.2 s**. A binary file read in order is the easiest case for readahead.
- When `rows` is a **random** subset, every new page causes a page fault with no readahead. Keeping `rows`
  **sorted** keeps the access sequential. The label stage writes rows in file order, so this is already true.

### 2.3 The process pool hides I/O through overlap (P1)

With 6 workers and `schedule: dynamic`, while one worker waits for `Image.open` to read a JPEG from disk, the other
5 are computing. The pool also queues the next tasks before a worker asks for them. Across the pool, the disk wait
is already overlapped with computation. That is the same effect as prefetching, reached through parallelism instead.

---

## 3. Where explicit prefetching could be added

Each idea gets an ID in the same style as the other plan items (PF = prefetch).

| ID | Where | What | Expected value here | Value on a cluster / larger data |
|---|---|---|---|---|
| **PF1** | `extract_image_features` callers (serial loop and `_run_task`) | load + decode image *i + 1* on a background thread while image *i* is processed | **low** (≤ 3 %) | medium |
| **PF2** | `mpi_backend.extract_mpi` | the same double buffering inside each MPI rank | n/a (no MPI here) | **high** on NFS/Lustre with a cold cache |
| **PF3** | `feature_store.read_npy` | OS hint: `madvise(MADV_SEQUENTIAL / MADV_WILLNEED)` on the mapped `.npy` | very low | low–medium for multi-GB matrices (augmented data) |
| **PF4** | C kernels (LBP, HOG, tree traversal) | software prefetch instructions | **not applicable** | not applicable |

### 3.1 PF1: double-buffered image loading

**Idea.** Split one image into two parts:

- **load:** read the file and decode the JPEG (`load_rgb`). This is I/O plus C code that releases the GIL.
- **compute:** resize, tile and compute the 7 descriptors (`preprocess` and the descriptor loop).

Then load image *i + 1* on a background thread while the main thread computes image *i*.

**Measured costs** (this laptop, 800 × 600 JPEGs of ~0.7 MB, lean descriptors, OS cache warm):

| Step per image | Time |
|---|---:|
| read file bytes | ~1 ms (warm cache; a cold SSD read adds a few ms) |
| JPEG decode (`load_rgb`) | ~13 ms |
| `preprocess` (resize) | ~55 ms |
| full `extract_image_features` | ~500 ms |

**Prefetch distance:** 13 ms of loading against ~490 ms of compute, so a distance of **1** (one image ahead) is
enough. A deeper queue only uses more memory (1.4 MB per decoded image).

**Upper bound on the gain** (Amdahl): only the loading part can be hidden, so at most
14 ÷ 500 ≈ **2.8 %** of extraction time.

**Sketch** (not merged; for discussion):

```python
# features/tiling.py
from concurrent.futures import ThreadPoolExecutor

def prefetch_images(paths, depth=1):
    """Yield (path, rgb_or_error) in order, loading up to `depth` images ahead on one thread.

    Pillow releases the GIL while it decodes, so the decode really runs in parallel
    with the descriptor code on the main thread.
    """
    def _load(p):
        try:
            return load_rgb(p)
        except ImageReadError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=1) as io:
        pending = [io.submit(_load, p) for p in paths[:depth]]
        for i, path in enumerate(paths):
            if i + depth < len(paths):
                pending.append(io.submit(_load, paths[i + depth]))
            yield path, pending.pop(0).result()
```

`extract_image_features` would need a variant that accepts the decoded array instead of a path. Inside `_run_task`
the same generator would be used over the images of one task, so prefetching only helps with `chunksize ≥ 2`
(our `hpc.yaml` uses 2).

**Prototype result.** A quick prototype (16 images, serial, lean) produced **bit-identical** features. The timings
were serial 12.1 s / 10.5 s and prefetch 10.6 s / 12.9 s over two runs each. That is ±15 % noise, much larger than
the ≤ 2.8 % we could gain. **A gain this small cannot be seen without the full benchmark method** (warm-up,
3+ repeats, median) from [BENCHMARKING_METHODOLOGY.md](BENCHMARKING_METHODOLOGY.md).

**Cost / risk.** One extra thread per worker (6 more threads, mostly asleep) and one extra decoded image in memory
per worker. Errors must keep the current behaviour (skip and report unreadable images), which is why the sketch
returns the exception instead of raising it on the I/O thread.

### 3.2 PF2: prefetching in the MPI backend on a cluster

On a real cluster the images usually sit on a **shared network file system** (NFS, Lustre, GPFS). There, reading a
file can take **milliseconds to tens of milliseconds**, the OS cache is cold, and many ranks hit the file server at
the same time. The load part of each image becomes a much larger share of the time, so PF1 applied inside each rank
of `extract_mpi` is worth more there than on the laptop.

The MPI counterpart of the same idea is **communication / computation overlap**: post `Irecv` / `Isend` early and
`Wait` only when the data is needed. Our M2 `Gatherv` runs once at the end, so there is nothing to overlap today.
A streaming design (send each image's rows as soon as they are ready) would need it.

### 3.3 PF3: readahead hints for the feature matrix

For multi-GB matrices (the augmented data: ~2,300 training images → several GB of float64 features), we can tell the
OS how we will read the mapped file:

- **Linux / macOS:** `mmap.madvise(mmap.MADV_SEQUENTIAL)` or `MADV_WILLNEED` (Python ≥ 3.8). NumPy's `np.memmap`
  does not expose this directly, so open the file with the `mmap` module and build the array on it.
- **Windows:** readahead is automatic. The explicit API is `PrefetchVirtualMemory` (Windows 8+), which is not
  exposed by Python's standard library.

Value is low here, because training copies the matrix into RAM once (`np.asarray`) and then works from RAM.

### 3.4 PF4: why software prefetch instructions do not apply

- Our code is Python. Python cannot issue prefetch instructions; the hot loops are inside compiled libraries
  (scikit-image LBP and HOG, OpenCV `filter2D`, NumPy, scikit-learn trees).
- Those kernels are already **not waiting on memory**: LBP runs at IPC 4.3 with 0.06 % L1D misses.
- The one place with irregular, prefetch-friendly access is decision-tree traversal in the random forest (each node
  jumps to a child somewhere else in memory). That is inside scikit-learn's compiled code, and changing it is out
  of scope.

---

## 4. Why prefetching gives little on this laptop

The profiling tells us what kind of bottleneck we have ("three ways a machine runs out": compute, memory, I/O):

| Evidence | Value | Meaning for prefetching |
|---|---|---|
| IPC of one extraction worker | **2.80** | the core is busy, not stalled |
| L1D miss rate | **2.5 %** | the hardware prefetcher is already doing its job |
| Interpreter share of cycles | **26 %** | time goes on Python overhead, which no prefetch can hide |
| Image load + decode share | **~3 %** | the most PF1 can remove |
| CSV text I/O (before S4) | 23.9 % | CPU-bound text formatting, not disk waits, so S4 (remove it) was right and prefetching would not have helped |

Prefetching hides **waiting**. Our extraction stage is **compute-bound**. So the correct order was what we did:
remove I/O-bound work (S4), then parallelise the compute (P1, P4, I1). PF1 is a small refinement after those.

When prefetching **would** matter more:

- **cold cache:** the first run after a reboot, or data larger than RAM (the 23 GB of `data/processed/`);
- **slow storage:** a network file system on a cluster (PF2), or a USB / HDD drive;
- **faster compute:** if extraction became 10× faster (e.g. a GPU or a C rewrite of the descriptors), the same
  14 ms load would become ~22 % of the time, and PF1 would be worth adding (Amdahl again).

---

## 5. How to measure it properly (if PF1 is implemented)

1. Add a config switch, e.g. `execution.prefetch: 0 | 1 | 2` (the depth; 0 = off), so the ladder method
   (`-o execution.prefetch=0`) can measure it alone.
2. Record per image `load_s` and `compute_s` separately in `run.json`. Without prefetching, the stage time is about
   Σ(load + compute); with it, it should approach Σ compute.
3. Measure **both cache states:**
   - warm: run twice and keep the second run;
   - cold: Linux `sync; echo 3 > /proc/sys/vm/drop_caches`; Windows: reboot, or clear the standby list with
     Sysinternals RAMMap.
4. Follow [BENCHMARKING_METHODOLOGY.md](BENCHMARKING_METHODOLOGY.md): warm-up + ≥ 3 repeats, median, same power
   mode. Run-to-run noise on this laptop has been as high as 47 %, so a 3 % effect needs many repeats.
5. Correctness: features must stay **bit-identical** (`tools/analysis/check_gate.py`). Prefetching only changes
   *when* an image is loaded, not *what* is computed, so this should hold, and the prototype confirmed it.

---

## 6. Short viva answers

**Q: What is prefetching?**
Fetching data into a faster level of the memory hierarchy before it is needed, so the latency overlaps with useful
work. It hides latency; it does not reduce it.

**Q: Hardware vs software prefetching?**
Hardware prefetchers detect sequential and strided patterns automatically. Software prefetch (`__builtin_prefetch`)
is for irregular patterns the hardware cannot predict, such as `a[idx[i]]` or linked structures.

**Q: Did you use prefetching?**
Not as explicit code. Hardware prefetching already covers our strided tile access (L1D miss 2.5 %), which is why S2
was not needed. OS readahead serves the sequential `.npy` reads (S4). The 6-worker pool overlaps disk reads with
computation. Explicit image prefetching (PF1) can win at most ~3 % because extraction is compute-bound (IPC 2.8).
That is below our run-to-run noise, so we did not add it.

**Q: When would you add it?**
On a cluster with a network file system (PF2), with a cold cache, or after the compute gets much faster, because then
the load time becomes a larger share of the total.
