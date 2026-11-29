# Presentation outline: 7 minutes + 3 minutes viva (6 Dec 2026)

Rule of thumb: ≈ 9 slides, ≈ 45 s each, one message per slide, numbers on every results slide.
Every member presents about 1.5 minutes. The talk should tell the analysis story; it is not a tour of the code.

| # | Slide | Time | Speaker | Content |
|---|---|---|---|---|
| 1 | Title + one-line result | 0:20 | M1 | "We cut end-to-end training of our cricket detector from **X min to Y min** (Z×) on a 10-core laptop, with no loss in F1" |
| 2 | Problem & baseline | 0:50 | M1 | 8×8 tile detection, 3,290 hand-crafted features, 326 images. System architecture diagram (simplified) |
| 3 | Hardware | 0:30 | M1 | i7-1355U: 2 P + 8 E cores / 12 threads, 15.7 GB, no CUDA; why this matters |
| 4 | Where does the time go? | 1:00 | M2 | Stage breakdown bar chart (baseline). Profiling evidence: compute-bound extraction and RFE (1 core busy), CSV passes limited by text conversion on 1 core, not the disk. Amdahl ceiling |
| 5 | Approach 1: data layout & serial fixes (E1) | 0:45 | M4 | CSV float64 → binary float32; ablation table; memory saved |
| 6 | Approach 2: shared-memory parallel extraction (E2) | 1:00 | M2 | Process pool, static vs dynamic scheduling on P/E cores; speedup + efficiency plot; Karp–Flatt |
| 7 | Approach 3: training parallelism (E3/E4) | 0:45 | M3 | RFE loop-carried dependency, tree parallelism, SVC cache, oversubscription heat map |
| 8 | Approach 4: MPI (E6) | 0:45 | M4 | Bcast → scatter → gather, single-node result vs pool, latency/bandwidth; path to multi-node |
| 9 | Results & lessons | 0:45 | M3 | Before/after table, F1 unchanged, what did *not* help and why, future work |
| | **Total** | **6:50** | | buffer 10 s |

Backup slides (for the viva only): methodology (repeats, interleaving, correctness gate), full scaling table,
weak scaling, the HPC target architecture diagram, MPI ping-pong numbers, Windows spawn pitfall.

## Tips

* Use the PNG diagrams in `docs/architecture/diagrams/` and `docs/hpc/diagrams/`. They are 1560 px wide and
  readable when projected. For slides, crop to the relevant rows.
* Plots: same colours as the diagrams (blue = data layout, green = shared memory, orange = training,
  purple = MPI). Label axes with units; efficiency on a linear 0–1 axis.
* Do **not** run the full pipeline live; show a 30 s recording of `run-all` with the resource monitor heat map.
* Rehearse the 3-minute viva with the question bank in [SUBMISSION_GUIDE.md](SUBMISSION_GUIDE.md#5-viva-preparation-bank-likely-questions).
