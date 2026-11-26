<div class="title-page">
<p class="kicker">HPC Capstone Project &middot; IIT Bombay ePGD &middot; Semester III</p>
<h1 class="doc-title">Accelerating a hand-crafted-feature cricket object detector with HPC techniques</h1>
<p class="subtitle">Project report &middot; Group 03</p>

<p class="abstract">The Sem-1 cricket object detector spent most of its time computing hand-crafted tile
descriptors in Python and writing and re-reading very large CSV feature tables. We profiled the pipeline, then
rebuilt feature extraction and data handling with an optimised C++/OpenMP descriptor library, binary feature
storage, background prefetching, a content-addressed feature cache and parallel trees inside feature selection.
On the full dataset (390 images) one end-to-end run went from <b>1,673 s to 668 s (2.5&times;)</b>; on the
smoke subset the pipeline runs <b>4.9&times;</b> faster, and <b>7.5&times;</b> on a re-run with a warm cache.
Model quality is unchanged: the same hold-out F1 in every run.</p>

<table>
<thead>
<tr>
<th></th>
<th></th>
</tr>
</thead>
<tbody>
<tr>
<td>Machine</td>
<td>AMD Ryzen 5 3500U, 4 cores / 8 threads, 15 W, 5.9 GB RAM</td>
</tr>
<tr>
<td>Software</td>
<td>Windows 11, MSVC 19.52, Python 3.13, NumPy 2.5, scikit-learn 1.9, scikit-image 0.26, OpenCV 5.1</td>
</tr>
<tr>
<td>Workload</td>
<td><code>configs/smoke.yaml</code>: 60 train + 6 test images, 64 tiles × 3,290 features per image</td>
</tr>
<tr>
<td>Branch</td>
<td><code>feature/swapnil-changes</code> (commits listed in Appendix A)</td>
</tr>
</tbody>
</table>
<table>
<thead>
<tr>
<th>Result</th>
<th>Value</th>
</tr>
</thead>
<tbody>
<tr>
<td>End-to-end pipeline, full dataset (390 images)</td>
<td>1,673.4 s → 668.0 s, <strong>2.51×</strong></td>
</tr>
<tr>
<td>End-to-end pipeline (ladder, L0 → L4)</td>
<td>364.2 s → 74.5 s, <strong>4.9×</strong></td>
</tr>
<tr>
<td>End-to-end pipeline (profiling session)</td>
<td>359.2 s → 112.2 s, <strong>3.2×</strong></td>
</tr>
<tr>
<td>Re-run with warm feature cache</td>
<td>364.2 s → 48.6 s, <strong>7.5×</strong></td>
</tr>
<tr>
<td>Feature extraction</td>
<td>203.0 s → 23.6 s, <strong>8.6×</strong></td>
</tr>
<tr>
<td>Feature table I/O</td>
<td>104.1 s → 2.0 s, <strong>52×</strong></td>
</tr>
<tr>
<td>Feature selection (parallel RFE, M9)</td>
<td>11.4 s → 3.8 s, <strong>3.0×</strong>, identical selected features</td>
</tr>
<tr>
<td>Changed predictions</td>
<td><strong>none</strong> on the smoke subset (same F1 in all 9 runs, byte-identical output); 1 of 24,960 grid cells on the full dataset, same F1</td>
</tr>
</tbody>
</table>

<p class="date">Report date: 27 November 2026</p>
</div>


[TOC]

## Executive summary

The Sem-1 pipeline spent 81 % of a smoke run in two places: computing hand-crafted tile descriptors in Python
(192 s) and writing and re-reading 200 MB CSV feature tables (100 s). We attacked both.

Nine methods were tried. Seven were adopted: three algorithmic fixes inside the existing C++/OpenMP descriptor
library (LBP, Gabor FFT, statistics), binary `.npz` storage, background prefetching of images, a
content-addressed feature cache, and parallel trees inside RFE feature selection. Image-level process/thread pools were measured and dropped in favour of
prefetching, because the laptop's 15 W power limit made extra processes compete with OpenMP. Native profiling with
`py-spy --native` was also abandoned on Windows.

Run one after another in a single session (section 5.2), the methods took the smoke pipeline from 364 s to 75 s
(4.9×), and to 49 s (7.5×) when the feature cache already holds the images. An earlier profiling session of the
same optimised configuration measured 112 s (3.2×); the gap is this laptop's clock speed varying between sessions
(section 5.1). sections 5.3 and 5.5 use the profiling session because its py-spy samples belong to it.

Every step was checked for correctness: the C++ features match the Python reference (bit-identical for HOG, LBP,
HSV and statistics; Gabor within 1.2e-4 absolute, the same as before), the full test suite passes, and the trained model,
its scores and the submission grid are identical to the baseline.

![Baseline vs optimised, profiling session](../hpc/profile/profile_stages.png)

> **The bottleneck has moved.** Model training (feature selection, cross-validation and fitting) is now about half
> of the run, and the profiler shows most of that is worker processes starting up, not model maths.

## 1. Project objective

**Problem.** The Sem-1 project detects the ball, bat and stumps in cricket images. Each image is divided into
an 8 &times; 8 grid of tiles; for every tile the pipeline computes 3,290 hand-crafted features (HOG, LBP, HSV
colour, Gabor, intensity statistics, edge and shape descriptors), selects the most useful ones (SelectKBest and
recursive feature elimination), and classifies each tile with a random forest or an RBF SVM. The dataset has 326
labelled and 64 test images, giving 20,864 training tiles &times; 3,290 features.

One run of the pipeline, from raw images to a trained model and the submission grid, took **about 28 minutes
(1,673 s)** on our laptop, and almost every experiment with features or models needs a full re-run.

**Objective.** Reduce the *time-to-solution* of the whole pipeline (raw images &rarr; features &rarr; trained
model &rarr; predictions) with HPC techniques, **without changing model quality**. The quality gate for every
change was: hold-out weighted F1 within &plusmn;0.01 of the baseline and at most 0.1 % of grid cells changed;
in practice we aimed for identical results.

**Questions we set out to answer**

1. Which stages dominate the run time, and are they bound by compute, memory or I/O?
2. How much do algorithmic changes, data layout, shared-memory parallelism (OpenMP, threads, processes) and
   overlap of I/O with compute give on a 4-core, 15 W laptop?
3. Where and why does scaling stop (Amdahl's law, the Python GIL, process start-up, the power limit)?

**Scope.** Single-node, shared-memory techniques on the laptop described in section 2. Distributed-memory
parallelism (MPI) was designed but left as future work (section 7.3).


## 2. Hardware and software specifications

All measurements in this report were taken on one machine, plugged in, on the Windows *Balanced* power plan.
Values are from `tools/system/collect_system_info.py`
(`results/full/ryzen-3500u/system/system_info.md`); clock and TDP are from AMD's specification.

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 3500U (Zen+, 12 nm), 4 cores / 8 threads (SMT) |
| Clock | 2.1 GHz base, up to 3.7 GHz boost |
| Power limit (TDP) | 15 W |
| Cache | L2 2 MB (512 KB per core), L3 4 MB shared |
| Memory | 5.9 GB usable RAM |
| GPU | AMD Radeon Vega 8 (integrated; not used, no CUDA) |
| Operating system | Windows 11 (build 26300), Balanced power plan, on mains power |
| Compiler | MSVC 19.52: `/O2 /openmp /fp:precise` |
| Python | 3.13.18 |
| Key packages | NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, scikit-image 0.26.0, OpenCV 5.1.0, imbalanced-learn 0.14.2, joblib 1.6.0 |
| BLAS | OpenBLAS 0.3.34, 8 threads |
| Profilers | py-spy 0.4.4, line_profiler 5.1.0, built-in run recorder, C++ `std::chrono` harness |
| MPI | no MPI launcher installed (mpi4py 4.1.2 present) |

**Why the hardware matters for the results**

* **15 W power limit.** Under sustained all-core load the clock drops well below boost, so 8 busy threads do
  not give 8&times; the work of one, and timings drift by 10&ndash;30 % between sessions as the laptop heats up.
  Section 5.1 explains how we measured around this.
* **4 physical cores.** OpenMP threads, prefetch loader threads and worker processes all compete for the same
  four cores, so adding more workers can make a run slower (section 4, M1 and M7).
* **5.9 GB RAM.** On the full dataset the feature matrix and model training use 2&ndash;2.6 GB; memory
  pressure slowed some training stages on the full run (section 5.4).
* **Windows.** Python worker processes are *spawned*, not forked, so each one starts a new interpreter and
  re-imports scikit-learn. This turned out to be the largest remaining cost (section 5.5).
* **No CUDA GPU and no MPI launcher**, so GPU offload and multi-node runs were out of scope.


## 3. Starting point and baseline

A teammate's commit (`978c5f3`) had already ported HOG, LBP, HSV, statistics and Gabor to a C++ library with OpenMP
over the 64 tiles of an image. Edge and shape descriptors stayed in Python/OpenCV. Measured on this laptop, it was
2.1× faster than Python on one thread but scaled poorly: 8 threads gave only 4.1×, a parallel efficiency of 24 %.

**Descriptor time per image, C++ v1.0** (`bench_extract.py`, 4 images × 3 repeats, median; includes Python edge + shape)

| Backend | Threads | ms / image | Speed-up vs Python | Efficiency |
|---|---:|---:|---:|---:|
| Python baseline | 1 | 2,607.6 | 1.0× | – |
| C++ v1.0 | 1 | 1,236.0 | 2.1× | 100 % |
| C++ v1.0 | 2 | 901.6 | 2.9× | 69 % |
| C++ v1.0 | 4 | 744.7 | 3.5× | 41 % |
| C++ v1.0 | 8 | 637.3 | 4.1× | 24 % |

**Where one image's time goes (C++ v1.0, 1 thread)**

| Part | ms / image | Runs on |
|---|---:|---|
| C++ descriptors | 930 | OpenMP threads |
| Resize + gray (scikit-image) | 250 | serial Python |
| Edge + shape (OpenCV) | 186 | serial Python |
| PNG decode (PIL) | 30 | serial Python |

About 466 ms per image is serial Python, so Amdahl's law caps the gain from adding OpenMP threads. Inside the C++
part, the per-descriptor timing harness showed LBP and Gabor took about 75 % of the time:

| Descriptor (C++ v1.0, 1 thread) | ms / image |
|---|---:|
| gabor | 469.9 |
| lbp | 463.0 |
| hog | 137.4 |
| hsv_color | 114.6 |
| stats | 74.2 |

## 4. Approaches attempted

Each method below states the problem the profile showed, the change, the measured result and whether it was adopted. Methods that did not help are kept, as they explain the final design.

### M1. Image-level parallelism (thread and process pools) — measured, replaced by M7

* **Idea:** process several images at once, splitting the 8 hardware threads between image workers and OpenMP
  threads per image.
* **Why:** the serial Python steps (decode, resize, edge, shape) cannot use OpenMP; running images side by side
  would overlap them.
* **Result:** best case 1.36× (941 → 696 ms/image). Eight thread-pool workers with 1 OpenMP thread each were
  *slower* (1,103 ms), because Python holds the GIL during edge/shape work.
* **Verdict:** limited by the 15 W power budget, since all-core load lowers the clock. The useful part (overlap
  loading with compute) was kept in a lighter form as prefetching (M7).

| Configuration (C++ v1.0, 16 images) | ms / image |
|---|---:|
| Serial images, OpenMP 8 threads | 941 |
| Thread pool 2 × OpenMP 4 | 708 |
| Thread pool 4 × OpenMP 2 | 706 |
| Thread pool 8 × OpenMP 1 | 1,103 |
| Process pool 4 × OpenMP 2 | 770 |
| Process pool 8 × OpenMP 1 | 696 |

### M2. LBP: precompute interpolation tables — adopted, 2.8×

* **Problem:** for every pixel and each of 24 sample points (8 at radius 1, 16 at radius 2) the code recomputed
  `floor`, `ceil` and interpolation fractions and bounds-checked four neighbours: about 40 ns per sample.
* **Change:** the sample row depends only on (row, point) and the column only on (column, point), so both are
  computed once per tile into small tables with exactly the same expressions. Out-of-image samples read from a zero
  border, removing all bounds checks.
* **Result:** prototype 5.01 → 2.26 ms/tile (2.2×); final 284.7 → 101.6 ms/image (2.8×). Bit-identical output on
  60 test tiles and on real images.

### M3. Gabor: vectorised FFT passes — adopted, 1.8×

* **Problem:** each tile needs 1 forward and 4 inverse 128 × 128 2-D FFTs. Column FFTs gathered every column into a
  temporary with stride-128 loads, and every tile allocated about 1 MB of buffers.
* **Iteration 1:** column FFTs processed all columns at once (each butterfly updates whole contiguous rows), and the
  inverse transform skipped the 53 output rows never read: 1.32×.
* **Iteration 2:** both passes use the vectorised row-wise butterfly with a blocked transpose in between, spectra
  kept transposed, zero columns skipped in the forward pass, only the 100 needed columns transformed in the
  inverse, and per-thread reusable buffers: 276.9 → 155.2 ms/image (1.78×).
* **Accuracy:** within 6.8e-15 relative of v1.0. Versus the Python/OpenCV reference the Gabor check (1e-8 relative)
  still passes with the same 1.2e-4 absolute difference v1.0 had; OpenCV's own DFT carries that round-off.

### M4. Statistics: partial selection instead of a full sort — adopted, 2.9×

* **Problem:** median, 25th/75th percentiles, minimum and maximum were computed by sorting all 7,500 pixels of every
  tile (O(n log n)).
* **Change:** only 8 ranks are needed, so successive `std::nth_element` calls place exactly those ranks (O(n)
  overall). Each placed rank holds the same value a full sort would put there.
* **Result:** 44.5 → 15.1 ms/image (2.95×), bit-identical.

### M5. Combined result: C++ library v1.1 — adopted, 1.65–1.86×

**Per-descriptor time** (1 thread, best of 5, old and new code compiled into one benchmark)

| Descriptor | v1.0 (ms/image) | v1.1 (ms/image) | Speed-up |
|---|---:|---:|---:|
| gabor | 276.9 | 155.2 | 1.78× |
| lbp | 284.7 | 101.6 | 2.80× |
| hsv_color | 80.0 | 78.6 | 1.02× (unchanged code) |
| hog | 44.6 | 52.4 | 0.85× (unchanged code, noise) |
| stats | 44.5 | 15.1 | 2.95× |
| **total** | **730.7** | **402.9** | **1.81×** |

**Thread scaling** (C++ part only, 6 real images, v1.0 and v1.1 interleaved, median of 5)

| OpenMP threads | v1.0 (ms/image) | v1.1 (ms/image) | Speed-up |
|---:|---:|---:|---:|
| 1 | 858 | 468 | 1.84× |
| 2 | 568 | 345 | 1.65× |
| 4 | 448 | 261 | 1.72× |
| 8 | 376 | 202 | 1.86× |

The gain holds at every thread count because the work per tile shrank; OpenMP over tiles is unchanged.

### M6. Binary feature storage (`.npz` instead of CSV) — adopted, 18× write, 9× read

* **Problem:** each feature table is 3,290 float columns. CSV formats 13 million numbers as text on write and parses
  them on every read; the table was written, read, rewritten (labels) and read twice more.
* **Change:** option `features.storage: csv | npz`. One uncompressed NumPy zip per table: all float columns as one
  contiguous block plus metadata columns. No pickle, no new dependency, bit-exact round trip. Predictions and the
  submission grid stay CSV.
* **Result:** in the smoke pipeline table I/O fell from 92.1 s to 2.2 s and the run from 213.7 s to 110.5 s
  (1.93×), with identical metrics.

| Table | Format | Write (s) | Read (s) | File (MB) |
|---|---|---:|---:|---:|
| smoke, 3,840 × 3,293 | CSV | 44.19 | 3.26 | 210 |
| smoke, 3,840 × 3,293 | npz | 1.23 | 0.30 | 97 |
| full size, 20,864 × 3,293 | CSV | 227.31 | 21.93 | 1,138 |
| full size, 20,864 × 3,293 | npz | 12.32 | 2.43 | 525 |

### M7. Prefetching images in background threads — adopted, 1.39×

* **Problem:** the main thread spent about 300 ms per image reading, decoding and resizing before compute could
  start, and nothing overlapped.
* **Change:** option `features.prefetch: N`. N loader threads prepare the next N images while the main thread
  computes the current one; output order and failed-image handling are unchanged. It works because the C++ call,
  PIL and OpenCV release the GIL.
* **Result:** load wait fell from 298 to 26 ms per image. Wall time improved less (1.20–1.39×) because the loader
  threads take CPU from OpenMP on 4 physical cores; leaving cores free (6 OpenMP threads) worked best. With the
  Python backend, prefetch gives only 1.09× because the descriptors hold the GIL.

| Configuration (C++ v1.1, 24 images) | ms / image | Load wait (ms/image) | Speed-up |
|---|---:|---:|---:|
| No prefetch | 705 | 298 | 1.00× |
| Prefetch 1 | 590 | 103 | 1.20× |
| Prefetch 2 | 590 | 26 | 1.20× |
| Prefetch 3 | 554 | 25 | 1.27× |
| Prefetch 2 + 6 OpenMP threads | 507 | 18 | **1.39×** |
| Prefetch 2 + cache, cold | 533 | – | 1.32× |
| Prefetch 2 + cache, warm | 14 | – | 50× |
| Cache warm, no prefetch | 5 | – | 139× |

### M8. Per-image feature cache — adopted, ~29× on re-runs

* **Problem:** every run recomputed every image, even when nothing affecting the features had changed.
* **Change:** option `features.cache: true`. Features of each image are stored under `data/cache/`, keyed by
  SHA-256 of the image bytes. The folder name hashes the feature spec, backend, C++ library version and
  NumPy/scikit-image/OpenCV/Pillow versions, so a stale entry cannot be reused. Atomic writes; damaged entries are
  recomputed. Off by default so benchmarks measure real work.
* **Result:** smoke extract of 60 train images: 39.0 s cold, 1.4 s warm (about 29×). Cold-cache overhead is not
  measurable.

### M9. Parallel trees inside RFE feature selection (E3a) — adopted, 3.0× on feature selection

* **Problem:** feature selection (SelectKBest, then RFE with a 50-tree random forest) ran on one core
  (`rfe_n_jobs: null`, the Sem-1 setting). It was 20 % of the optimised run.
* **Why only the trees:** RFE rounds depend on each other (round k ranks the features left after round k−1), so
  they must stay sequential. The 50 trees inside each round's forest are independent and can be trained in
  parallel. scikit-learn trains them in threads, so there is no worker start-up cost.
* **Change:** `training.feature_selection.rfe_n_jobs: -1` (all cores) in the new presets
  `configs/experiments/optimised.yaml` and `configs/experiments/smoke_optimised.yaml`. The default stays `null`.
* **Accuracy:** a random forest with a fixed `random_state` builds the same trees for any `n_jobs`. Measured:
  identical SelectKBest support, RFE support and RFE ranking at 1, 2, 4 and 8 threads, and identical F1 and
  `group_03_output.csv` end to end.

| `rfe_n_jobs` | Smoke settings, k=200 → 80 (s) | Speed-up | Full settings, k=500 → 250 (s) | Speed-up |
|---:|---:|---:|---:|---:|
| 1 (Sem-1) | 12.07 | 1.00× | 44.01 | 1.00× |
| 2 | 7.44 | 1.62× | 25.34 | 1.74× |
| 4 | 4.61 | 2.62× | 15.82 | 2.78× |
| 8 | 3.55 | 3.40× | 12.09 | 3.64× |

`select_features` alone on the 3,840 × 3,290 smoke training matrix, thread counts interleaved, median. 8 threads
beats 4 on 4 physical cores because tree building waits on memory, which hyper-threading hides.

**In the pipeline** (separate session, L4 and L7 alternated twice):

| Run | Feature selection (s) | Feature selection CPU/wall | Total (s) | Hold-out F1 | Output grid vs baseline |
|---|---:|---:|---:|---:|---|
| L4 (a) | 11.3 | 1.00 | 45.8 | 0.8652 | identical |
| L7 = L4 + parallel RFE (a) | 3.8 | 4.39 | 33.4 | 0.8652 | identical |
| L4 (b) | 11.6 | 0.99 | 45.8 | 0.8652 | identical |
| L7 = L4 + parallel RFE (b) | 3.8 | 4.92 | 41.0 | 0.8652 | identical |

Feature selection is 3.0× faster and saves about 7.6 s per smoke run; the total goes from 45.8 s to 37.2 s on
average (1.23×). The total varies more than the saving because cross-validation time is noisy (10.9–14.7 s).
On the full data, where the Sem-1 baseline measured 258 s for this stage, the same 3–3.6× applies.

## 5. Performance analysis

### 5.1 Methodology: how we measured

All numbers come from the same laptop. Its clock speed drops under sustained all-core load (15 W budget), so
timings drift by 10–30 % between runs. To keep comparisons fair:

* **Interleave before and after.** Micro-benchmarks alternate old and new code in one process (A, B, A, B…) and
  report the median or best of several repeats.
* **Run pipelines back to back.** End-to-end comparisons ran consecutively in one session with the same smoke
  configuration and separate output folders.
* **Check results, not just speed.** Every change was checked for parity with the Python reference and the full
  test suite was re-run.
* **Keep the cache off** in every benchmark except the one that measures the cache.

#### Profilers and measurement tools used

| Tool | What it measures | Used for |
|---|---|---|
| `RunRecorder` → `run.json` | Wall time, CPU time, RSS and peak RSS per pipeline stage, plus stage metrics (images/s, cache hits, load wait) | All end-to-end comparisons; built into every command |
| `tools/analysis/stage_breakdown.py` | Before/after table of two `run.json` files | Per-stage speed-ups |
| `py-spy 0.4.4` (sampling, 100 Hz, `--subprocesses`) | Call stacks of all Python threads and worker processes | Hotspots of the optimised run |
| C++ timing harness (`std::chrono`) | Per-descriptor time per tile, old and new code compiled side by side, with a bit-identity check | Finding and fixing C++ hotspots |
| Interleaved A/B DLL benchmark (ctypes) | v1.0 vs v1.1 library at 1/2/4/8 OpenMP threads | Thread scaling |
| `cpp/tests/bench_extract.py`, `cpp/tests/test_parity.py` | Python vs C++ per-image time; feature parity on real images | Starting point; correctness |
| Storage and prefetch benchmarks | Table write/read time and size; per-image time and load wait per prefetch depth | Methods M6–M8 |
| `tools/analysis/profile_charts.py` | Groups stages and py-spy samples into charts and tables | sections 5.3 and 5.5 |

### 5.2 Improvement after each method (smoke subset)

The smoke pipeline was run once per step, each step adding one method on top of the previous one, back to back on
25 Nov 2026 between 02:47 and 03:13. Every step produced the same hold-out F1 (0.8652) and a byte-identical
`group_03_output.csv`. Raw numbers: `docs/hpc/profile/ladder.json`.

![Ladder](../hpc/profile/profile_ladder.png)

| Step | Adds | Total (s) | Extraction (s) | Table I/O (s) | Training (s) | vs previous | vs baseline | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L0 | Sem-1 baseline: Python descriptors, CSV, serial loading | 364.2 | 203.0 | 104.1 | 46.2 | – | 1.00× | 685 |
| L1 | C++/OpenMP v1.0, 8 threads | 187.7 | 50.1 | 84.3 | 43.1 | 1.94× | 1.94× | 840 |
| L2 | C++ v1.1 (M2–M5) | 188.9 | 42.1 | 83.7 | 50.9 | 0.99× | 1.93× | 852 |
| L3 | `.npz` storage (M6) | 92.0 | 40.7 | 3.0 | 36.9 | 2.05× | 3.96× | 592 |
| L4 | Prefetch 2, 6 OpenMP threads (M7) | 74.5 | 23.6 | 2.0 | 39.9 | 1.23× | **4.89×** | 590 |
| L5 | Feature cache, cold (M8) | 77.9 | 27.5 | 2.4 | 39.0 | 0.96× | 4.68× | 590 |
| L6 | Feature cache, warm (M8) | 48.6 | 1.7 | 2.0 | 36.4 | 1.60× | **7.49×** | 576 |

Training = feature selection + cross-validation + final fit.

| Step | Effect | Reading |
|---|---|---|
| L1 | Extraction 203.0 → 50.1 s (4.1×); total 1.94× | The C++/OpenMP library removes most descriptor time. Table I/O (84 s) becomes the largest stage. |
| L2 | Extraction 50.1 → 42.1 s (1.19×); total unchanged | The v1.1 kernels are 1.8× faster, but at 8 threads they were already a small part of extraction; resize and edge/shape in Python remain. Training ran 6 s slower in this run (noise), hiding the gain in the total. |
| L3 | Table I/O 83.7 → 3.0 s; total 2.05×; peak memory 852 → 592 MB | The largest single gain: no text formatting or parsing of 13 million numbers. |
| L4 | Extraction 40.7 → 23.6 s (1.72×); total 1.23× | Loading the next images while the current one is computed hides decode and resize. |
| L5 | Total 77.9 s, within noise of L4 | Filling the cache (hashing plus writing 66 × 1.7 MB) costs no measurable time. |
| L6 | Extraction 27.5 → 1.7 s; total 7.5× vs L0 | All 66 images come from the cache. About 75 % of what remains is training. |

**L7: + parallel RFE (M9).** Measured later, in a session where the laptop ran faster (L4 took 45.8 s instead of
74.5 s), so L7 is compared only with L4 runs from that session: 45.8 s → 37.2 s on average (1.23×), with feature
selection 11.4 s → 3.8 s. Assuming the same ratio holds in the ladder session, L7 would land near 61 s, about 6×
the baseline; that figure is an estimate, not a measurement.

> **Session-to-session variance.** L4 uses the same configuration as the "optimised" run in sections 5.3 and 5.5, but
> took 74.5 s here and 112.2 s there (extraction 23.6 vs 37.8 s, cross-validation 22.5 vs 35.7 s). Within one
> session comparisons are reliable; across sessions the laptop's thermal and power state dominates. Both results
> are reported rather than picking the better one.

### 5.3 Before and after, stage by stage (smoke subset)

Profiling session: baseline run `20261125-021127-run-all-ea45fa`, optimised run `20261125-021742-run-all-5e0215`
(`-o features.backend=cpp -o features.n_threads=6 -o features.prefetch=2 -o features.storage=npz`, cache off).

![Per-stage before/after](../hpc/profile/profile_speedup.png)

| Stage group | Baseline (s) | Optimised (s) | Speed-up | Share of optimised run |
|---|---:|---:|---:|---:|
| Feature extraction | 192.0 | 37.8 | 5.08× | 34 % |
| Table I/O (write + read) | 99.9 | 2.9 | 34.6× | 3 % |
| Feature selection (RFE) | 22.0 | 22.3 | 0.99× | 20 % |
| Model CV + fit | 33.6 | 35.7 | 0.94× | 32 % |
| Predict + evaluate | 7.1 | 7.5 | 0.95× | 7 % |
| Other (label, mark, save) | 4.5 | 6.0 | 0.75× | 5 % |
| **Total** | **359.2** | **112.2** | **3.20×** | 100 % |

All 30 recorded stages, including main-process CPU time. CPU/wall above 1 means several cores were busy; near 0
means the main process was waiting (for worker processes in cross-validation).

| Stage | Baseline wall (s) | Baseline CPU (s) | Optimised wall (s) | Optimised CPU (s) | Opt. CPU/wall | Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| extract.train | 177.72 | 191.86 | 34.61 | 167.89 | 4.85 | 5.13× |
| extract.train.write | 42.94 | 41.66 | 0.62 | 0.59 | 0.95 | 69.3× |
| extract.test | 14.27 | 14.88 | 3.21 | 15.86 | 4.94 | 4.45× |
| extract.test.write | 4.07 | 3.89 | 0.07 | 0.06 | – | 58.1× |
| label.read | 3.47 | 4.17 | 0.26 | 0.23 | 0.88 | 13.3× |
| label.merge | 0.62 | 0.48 | 0.26 | 0.25 | 0.96 | 2.38× |
| label.write | 38.69 | 37.66 | 0.80 | 0.27 | 0.34 | 48.4× |
| train.read | 2.48 | 3.09 | 0.52 | 0.20 | 0.38 | 4.77× |
| train.prepare | 0.08 | 0.08 | 0.06 | 0.06 | 1.00 | 1.33× |
| train.selection | 22.00 | 21.58 | 22.26 | 21.67 | 0.97 | 0.99× |
| train.sampling | 0.12 | 0.17 | 0.06 | 0.14 | 2.33 | 2.00× |
| train.scaling | 0.05 | 0.25 | 0.04 | 0.17 | – | 1.25× |
| train.pca | 0.03 | 0.12 | 0.01 | 0.06 | – | 3.00× |
| train.split | 0.01 | 0.00 | 0.01 | 0.00 | – | 1.00× |
| train.cv.RandomForest | 20.80 | 0.22 | 18.51 | 0.41 | 0.02 | 1.12× |
| train.fit.RandomForest | 2.00 | 4.53 | 2.73 | 5.73 | 2.10 | 0.73× |
| train.cv.SVC-RBF | 9.76 | 0.09 | 11.35 | 0.23 | 0.02 | 0.86× |
| train.fit.SVC-RBF | 1.08 | 1.08 | 3.11 | 2.52 | 0.81 | 0.35× |
| train.evaluate | 0.15 | 0.11 | 0.63 | 0.33 | 0.52 | 0.24× |
| train.save | 2.16 | 2.11 | 3.64 | 3.41 | 0.94 | 0.59× |
| predict.load_model | 0.15 | 0.11 | 0.15 | 0.12 | 0.80 | 1.00× |
| predict.train.read | 7.20 | 5.88 | 0.28 | 0.28 | 1.00 | 25.7× |
| predict.train.infer | 2.27 | 2.19 | 2.54 | 2.58 | 1.02 | 0.89× |
| predict.train.write | 0.12 | 0.12 | 0.21 | 0.19 | 0.90 | 0.57× |
| predict.train.evaluate | 4.39 | 4.30 | 4.50 | 4.44 | 0.99 | 0.98× |
| predict.test.read | 0.93 | 1.12 | 0.09 | 0.05 | – | 10.3× |
| predict.test.infer | 0.18 | 0.19 | 0.20 | 0.20 | 1.00 | 0.90× |
| predict.test.write | 0.03 | 0.03 | 0.03 | 0.03 | – | 1.00× |
| predict.grid | 0.08 | 0.05 | 0.08 | 0.06 | – | 1.00× |
| mark.test | 1.31 | 1.20 | 1.31 | 1.30 | 0.99 | 1.00× |
| **Total** | **359.2** | **343.2** | **112.2** | **229.3** | 2.04 | **3.20×** |

Stages whose code did not change vary by about ±10–30 % between runs (training, prediction, save); their ratios are
noise, not regressions. Peak memory fell from 701 MB to 588 MB. Extraction throughput rose from 0.34 to 1.76 images
per second, and extraction CPU/wall went from 1.08 to 4.85 cores.

### 5.4 Full dataset: all 390 images

The smoke subset (66 images) was used for the step-by-step work because one baseline run takes 6 minutes rather
than 28. To check that the gains hold at full size, the baseline and the optimised preset
(`configs/experiments/optimised.yaml`) were run back to back on all 390 images with
`tools/benchmarking/full_comparison.ps1`, on 25 Nov 2026. Raw data: `results/full/ryzen-3500u/`.

![Full dataset: baseline vs optimised](../hpc/profile/full/profile_stages.png)

| Stage group | Baseline (s) | Optimised (s) | Speed-up | Share of optimised run |
|---|---:|---:|---:|---:|
| Feature extraction | 529.6 | 67.8 | 7.82&times; | 10 % |
| Table I/O (write + read) | 445.2 | 11.7 | 37.96&times; | 2 % |
| Feature selection (RFE) | 336.0 | 112.4 | 2.99&times; | 17 % |
| Model CV + fit | 257.3 | 365.1 | 0.70&times; | 55 % |
| Predict + evaluate | 83.1 | 87.6 | 0.95&times; | 13 % |
| Other (label, mark, save) | 22.3 | 23.4 | 0.95&times; | 4 % |
| **Total** | **1,673.4** | **668.0** | **2.51&times;** | 100 % |

![Full dataset: per-stage speed-up](../hpc/profile/full/profile_speedup.png)

**Reading the result**

* The methods that were adopted behave as on the smoke subset: extraction 7.8&times;, table I/O 38&times;
  (1.1 GB of CSV per table replaced by 0.5 GB of `.npz`) and feature selection 3.0&times;. RFE ran with
  4 threads here (`rfe_n_jobs=4`) so its memory fits in 5.9 GB.
* The end-to-end gain is smaller than on the smoke subset (2.5&times; vs 3.2&ndash;4.9&times;) because training
  grows faster with data than extraction does. Training (feature selection + CV + fit) is now **72 %** of the
  optimised run, so by Amdahl's law even free extraction and I/O would give at most about 2.9&times;.
* Model CV + fit, which our changes did not touch, ran **slower** (257 &rarr; 365 s). The work was identical, but
  the run was under memory pressure: Windows trimmed the working set and, for example, the final random-forest
  fit used 129 s of CPU instead of 19 s. Peak memory fell from 2.6 GB to 2.1 GB, yet the machine stayed close to
  its 5.9 GB limit.
* **Quality:** hold-out F1 0.9014 in both runs. One of the 24,960 grid cells differs (one tile of
  `image3062.png`). That tile's prediction sits on a decision boundary, and the 1e-4 round-off of the Gabor
  features (section 6.2) moves its score by 4e-5, enough to flip it. This is within the quality gate
  (0.004 % of cells, limit 0.1 %).


### 5.5 Profiler output

#### py-spy: where the optimised run spends its time

`py-spy record --subprocesses --rate 100` on the optimised run: 47,828 samples. Values are busy time summed over
all threads and worker processes, so they add up to more than the 112 s wall time. C++ time shows as the main
thread waiting in the ctypes call; the OpenMP threads are native and are not sampled.

![py-spy hotspots](../hpc/profile/profile_hotspots.png)

| Step | Seconds | Share |
|---|---:|---:|
| CV worker processes re-importing scikit-learn (Windows spawn) | 202.6 | 42.3 % |
| Random forest trees (CV, fit and inside RFE) | 92.3 | 19.3 % |
| Resize + gray (scikit-image, prefetch threads) | 49.0 | 10.2 % |
| Other (main process) | 27.9 | 5.8 % |
| Edge + shape descriptors (OpenCV) | 21.9 | 4.6 % |
| Main process imports (start-up) | 19.1 | 4.0 % |
| C++ descriptors (main thread waiting) | 17.6 | 3.7 % |
| CV worker processes: start-up / scheduling | 17.2 | 3.6 % |
| SVC (libsvm) | 10.9 | 2.3 % |
| Plots + overlays (matplotlib, PIL) | 9.6 | 2.0 % |
| Image decode (PIL, prefetch threads) | 5.8 | 1.2 % |
| Table I/O (.npz) | 2.8 | 0.6 % |
| Feature selection glue (RFE ranking, f_classif) | 1.3 | 0.3 % |
| SMOTE / scaling / PCA | 0.5 | 0.1 % |

> The largest item is not computation. With `cv_n_jobs: -1`, joblib starts worker processes for cross-validation,
> and on Windows each one starts a fresh Python that re-imports scikit-learn: about 203 s of CPU, against about
> 15 s of actual cross-validation work inside those workers.

#### Run recorder: CPU vs wall per extraction stage

| Stage | Backend | Images | Wall (s) | CPU (s) | CPU/wall | Load wait (s) | Descriptors (s) | Images/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| extract.train, baseline | python, serial | 60 | 177.7 | 191.9 | 1.08 | 20.6 | 156.4 | 0.34 |
| extract.train, optimised | cpp-openmp-6t, prefetch 2 | 60 | 34.6 | 167.9 | 4.85 | 0.7 | 33.4 | 1.76 |
| extract.test, baseline | python, serial | 6 | 14.3 | 14.9 | 1.04 | 1.8 | 12.4 | 0.42 |
| extract.test, optimised | cpp-openmp-6t, prefetch 2 | 6 | 3.2 | 15.9 | 4.94 | 0.4 | 2.7 | 1.90 |

#### C++ timing harness output

```text
tiles with any difference (60 tiles): hog 0, lbp 0, hsv 0, stats 0
gabor max relative diff old vs new: 6.84e-15

descriptor     before      after  speedup   (ms per image = 64 tiles, 1 thread)
hog              44.6       52.4    0.85x
lbp             284.7      101.6    2.80x
hsv_color        80.0       78.6    1.02x
stats            44.5       15.1    2.95x
gabor           276.9      155.2    1.78x
total           730.7      402.9    1.81x
```

#### Profiling attempts that failed

| Attempt | What happened | Resolution |
|---|---|---|
| `py-spy --native --subprocesses` | Refused: "Can't get native stack traces with the --subprocesses option on windows" | Dropped `--subprocesses` |
| `py-spy --native` (main process only) | Pausing the process for native stack unwinding stalled it: the run used 7 s of CPU in 16 minutes and py-spy fell 670 s behind | Stopped; used Python-level sampling plus the C++ timing harness for native detail |
| Grouping py-spy frames by path | Windows frames use backslashes, so `sklearn/…` patterns missed all scikit-learn time | Patterns match either separator |

## 6. Results and observations

### 6.1 Results

The headline results are on the title page and in the executive summary; the full tables are in section 5. The table below collects the gain of each adopted method where it was measured in isolation.

| Method | Stage it targets | Measured gain | Where |
|---|---|---|---|
| M2–M5: C++ v1.1 kernels | descriptor compute | 1.65–1.86× at 1–8 threads | 4, M5 |
| M6: `.npz` storage | feature-table I/O | 18× write, 9× read; 52× in the pipeline | 4, M6; 5.2 |
| M7: prefetch + 6 OpenMP threads | image loading | 1.39× per image | 4, M7 |
| M8: feature cache | re-runs | about 29× on extraction | 4, M8 |
| M9: parallel RFE trees | feature selection | 3.0× (smoke and full) | 4, M9; 5.4 |
| All adopted methods | end to end | 4.9× smoke, 7.5× cached, 2.5× full | 5.2, 5.4 |

### 6.2 Correctness checks

#### Feature parity, C++ v1.1 vs Python reference (real images, `cpp/tests/test_parity.py`)

| Descriptor | Values / tile | Max \|diff\|, train (4 img) | Max \|diff\|, test (6 img) | Tolerance (rtol) | Result |
|---|---:|---:|---:|---:|---|
| hog | 3,168 | 2.2e-16 | 3.3e-16 | 1e-9 | OK |
| lbp | 28 | 0 | 0 | 1e-9 | OK, bit-identical |
| hsv_color | 57 | 0 | 8.7e-19 | 1e-9 | OK |
| edge (Python) | 9 | 0 | 0 | 1e-9 | OK |
| shape (Python) | 5 | 0 | 0 | 1e-9 | OK |
| stats | 7 | 0 | 0 | 1e-9 | OK, bit-identical |
| gabor | 16 | 1.2e-4 | 1.0e-4 | 1e-8 | OK (same as v1.0) |

#### Model and output

| Metric | Baseline | Optimised |
|---|---:|---:|
| Best model | SVC-RBF | SVC-RBF |
| Hold-out F1 (weighted) | 0.8652 | 0.8652 |
| CV F1, random forest / SVC | 0.8326 / 0.8437 | 0.8326 / 0.8437 |
| Train split: accuracy / F1 weighted / F1 macro | 0.9073 / 0.9170 / 0.7514 | 0.9073 / 0.9170 / 0.7514 |
| `group_03_output.csv` | byte-identical (`cmp`), also in all 7 ladder runs | |

#### Test suite

| After | Tests passing | Added |
|---|---:|---|
| C++ v1.1 (M2–M5) | 36 | none (existing suite + 6 C++ backend tests) |
| Binary storage (M6) | 45 | round trip bit-exact, dtypes match CSV, column order, size, no temp files, npz end-to-end run |
| Prefetch + cache (M7, M8) | 57 | prefetch = serial result at depths 1–16, cache hit/miss, content keying, damaged entry, per-backend folders, bit-identical cached features, CLI run |

### 6.3 What did not work, and lessons

| Observation | Measurement | Lesson |
|---|---|---|
| More OpenMP threads barely helped v1.0 | 8 threads: 4.1× vs Python, 24 % efficiency | Serial Python (≈466 ms/image) capped the gain. Reduce per-tile work and overlap serial parts instead of adding threads. |
| 8 image workers × 1 OpenMP thread | 1,103 ms vs 941 ms serial | Python-heavy work in threads contends for the GIL; processes help but compete with OpenMP for 4 cores. |
| C++ v1.1 in the full pipeline (L2) | Kernels 1.8× faster, extraction only 1.19× faster, total unchanged | Once a part is small, speeding it up further barely moves the total (Amdahl). |
| All-core load on a 15 W laptop | Prefetch hid 272 ms of load wait but saved only 115 ms of wall time | Hidden latency is not free CPU. Leave cores for helpers (6 OpenMP threads + 2 loaders was best). |
| Prefetch with the Python backend | 1.09× | Overlap needs code that releases the GIL. |
| Prefetch with a warm cache | 14 ms vs 5 ms per image without prefetch | Thread hand-off costs more than a 1.7 MB cache read. |
| Untouched stages varied | ±10–30 % within a session; 74.5 vs 112.2 s for one config across sessions | Interleave A/B runs, compare within one session, and only claim gains well above the noise. |
| Native profiling on Windows | `py-spy --native` stalled the process | Combine Python-level sampling with a dedicated C++ timing harness. |

## 7. Conclusion

### 7.1 Outcome

Starting from a 6-minute smoke run and a 28-minute full run, the optimised pipeline is **4.9&times; faster on
the smoke subset, 7.5&times; on a cached re-run and 2.5&times; on the full dataset**, with the same model, the same
F1 and (on the smoke subset) a byte-identical submission file. Feature extraction became 8&times; faster and
feature-table I/O 38&ndash;52&times; faster. Seven of the nine methods tried were adopted; the two that were not,
and why, are documented in sections 4 and 6.3.

### 7.2 What we learned

1. **Profile before optimising.** 81 % of the baseline was in two places, descriptor computation and CSV I/O.
   Measuring first decided where the effort went.
2. **The biggest single win was not parallelism.** Replacing CSV with binary storage removed text
   formatting of 13 million numbers per table and saved more time than any parallel change.
3. **Amdahl's law limits threads.** With 466 ms of serial Python per image, 8 OpenMP threads gave only 24 %
   efficiency. Reducing the work per tile (LBP lookup tables, vectorised FFT, partial selection) helped at
   every thread count, where adding threads did not.
4. **On a power-limited laptop, overlap beats more workers.** Extra image workers competed with OpenMP for
   four cores and a 15 W budget; prefetching the next images while the current one computes gave a cleaner
   gain, and only for code that releases the GIL.
5. **Parallelise what is independent.** RFE rounds depend on each other, but the trees inside each round do
   not; parallel trees made feature selection 3&times; faster with identical selected features.
6. **Correctness is part of performance work.** Every change was checked against the Python reference
   (bit-identical except Gabor round-off), the trained model and output grid were compared, and the test suite
   now has 61 tests.
7. **Measure the noise.** The same configuration took 74.5 s in one session and 112.2 s in another, so every
   comparison was interleaved within one session and both numbers are reported.

### 7.3 Next bottleneck and future work

Extraction and I/O are now a minority of the run (about 34 % in L4, 8 % in L6). By Amdahl's law, even zero-cost
extraction would bring the profiling-session run from 112 s only to about 74 s (1.5×). Further gains must come
from training:

1. **Cross-validation workers.** Try `training.cv_n_jobs` = 2 or 4, or a thread backend, so fewer processes
   re-import scikit-learn (experiment E4). The profile suggests most of the ~30 s of CV is start-up.
2. **Feature selection.** Done (M9): parallel RFE trees made this stage 3.0× faster with identical features. The
   remaining option is a modelling change, such as replacing RFE with SelectKBest + PCA, which needs an accuracy
   comparison (ablation) because it changes the selected features.
3. **Resize in C++.** The scikit-image resize (about 250 ms per image) is the largest remaining serial part of
   extraction; prefetching hides it today, but it still uses a core.
4. **Full ladder and scaling study.** Section 5.4 compares baseline and optimised on all 390 images;
   repeating every ladder step at full size, and a strong/weak scaling study, are still to do.
5. **Distributed memory (MPI).** The next scaling step is to split images across MPI ranks (`mpi4py`: scatter
   the image list, compute features per rank, gather the feature blocks) and measure strong and weak scaling on
   a multi-node cluster. The design (experiments E6a/E6b, `tools/mpi/`) is in place, but it was parked so the
   remaining time could go to the full-dataset run and the analysis in this report; the laptop also has no MPI
   launcher.


## Appendix A. Commits and commands

| Commit | Change |
|---|---|
| `978c5f3` | C++/OpenMP feature backend v1.0 (starting point, teammate) |
| `00cbf75` | C++ v1.1: LBP tables, vectorised Gabor FFT, nth_element statistics (M2–M5) |
| `1fdba3c` | Binary `.npz` storage for feature tables (M6) |
| `e960e54` | Image prefetching and per-image feature cache (M7, M8) |
| `c317bc8` | Profiling charts and results (`docs/hpc/profile/`) |
| `3b9496c` | Optimisation report (`docs/hpc/OPTIMISATION_REPORT.md`), the source of this report |
| `fc08c0d` | Parallel RFE trees (M9) and optimised config presets |
| `dfece47` | Full-dataset benchmark tooling, portable thread count, full-data results (section 5.4) |

```powershell
# baseline (Sem-1 behaviour)
cricket-detector run-all -c configs/smoke.yaml

# optimised, for timing runs: every adopted method in one preset
cricket-detector run-all -c configs/experiments/smoke_optimised.yaml   # smoke subset
cricket-detector run-all -c configs/experiments/optimised.yaml         # full data

# everyday development re-runs: add the cache
cricket-detector run-all -c configs/smoke.yaml -o features.backend=cpp -o features.prefetch=2 `
    -o features.storage=npz -o features.cache=true

# profile and charts
py-spy record --subprocesses --rate 100 --format raw -o results/profiles/opt.pyspy.raw -- `
    python -m cricket_detector run-all -c configs/smoke.yaml <optimised overrides>
python tools/analysis/profile_charts.py <before>/run.json <after>/run.json `
    --pyspy results/profiles/opt.pyspy.raw --out docs/hpc/profile

# parity of the C++ features with the Python reference
python cpp/tests/test_parity.py --images 4
```

The ladder in section 5.2 was produced by running the smoke pipeline seven times with the overrides listed in its
table (L1 used the v1.0 library via `CRICKET_FEATURES_LIB`), each into its own `paths.results` folder.

Full-dataset comparison (section 5.4), one command per machine:

```powershell
powershell -ExecutionPolicy Bypass -File tools/benchmarking/full_comparison.ps1
```
