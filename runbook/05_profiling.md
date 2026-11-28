# Step 5: Profiling: find out where the time and memory go

**Time:** 30 to 60 minutes, plus one unprofiled reference run. **Done when:** you can write the one-page *bottleneck memo* (section 5.9):
for each big stage, say which function and which lines cost the time, and whether the stage is
compute-, memory- or I/O-bound.

Profilers answer *why* a stage is slow. Benchmarks (step 4) answer *how slow*.
**Never report a profiled run as a benchmark time.** Profilers add overhead (cProfile 1.5–3× on Python-heavy code, tracemalloc up to 10×).

The profiles run on the **augmented images** (`--augmented`), at a size you choose with `--img N` (step [3.4](03_run_pipeline.md#34-pick-the-dataset-and-size---default---augmented---img)).
Every image is 800 × 600 and gives 64 tiles, so the per-image cost is the same in the default and augmented sets. The augmented set
lets you profile at sizes the 326 originals cannot reach (`--img 500`, `--img 1000`) and see how each stage grows with the data.
To profile the original photos instead, replace `--augmented` with `--default` in any command.

## 5.0 Dataset, size and the record of every run

| Workload | `cricket-detector` arguments | Images (train + test) | Used for |
|---|---|---|---|
| `aug_extract25` | `extract --augmented --img 25` | 20 + 5 | function and line hotspots of extraction (cProfile, py-spy, tracemalloc, VTune) |
| `aug_train500` | `train --augmented --img 500` | 399 + 101 (25,536 training tiles, 1.2× the default set) | RFE and CV hotspots (cProfile, py-spy, resource monitor, VTune) |
| `aug_e2e500` | `run-all --augmented --img 500` | 399 + 101 | the whole pipeline (py-spy, resource monitor) |
| `aug_e2e1000` (optional) | `run-all --augmented --img 1000` | 798 + 202 | how the stages grow with the data, about 35–50 min |

`--augmented --img all` (2,282 + 576) needs about 21 GB of memory with the current CSV storage, more than this laptop has. See the size table in [3.4](03_run_pipeline.md#34-pick-the-dataset-and-size---default---augmented---img).

**Run every workload once without a profiler first.** `train --augmented --img 500` reads the features that
`run-all --augmented --img 500` writes, and the unprofiled run is the reference for the profiler overhead:

```powershell
cricket-detector run-all --augmented --img 500     # ≈ 15–20 min; inputs for aug_train500 + reference time
cricket-detector extract --augmented --img 25      # ≈ 20 s; reference time for aug_extract25
```

**Every run is recorded for you.** Each command, profiled or not, writes `run.json` and `summary.md` to `results/<tag>/runs/<run_id>/`
and updates [`final/RESULTS.md`](../final/RESULTS.md). That document has a *Profiled runs* table with each profiler's overhead against
the unprofiled run of the same workload, the stage breakdown, and how the cost grows from one size to the next. The wrappers in
`tools/profiling/` and `tools/monitoring/` label their runs automatically (`profiler = cprofile`, `py-spy`, `tracemalloc`, `resource-monitor`).
For VTune, add `--profiler vtune` to the command.

## 5.1 Pick the right tool

| Question | Tool | Overhead | Output (in `results/`) |
|---|---|---|---|
| Which descriptor / pre-processing step costs most per image? | `tools/profiling/descriptor_benchmark.py` | none (plain timers) | `profiles/descriptor_benchmark.{csv,md}` |
| Which **functions** dominate a command (exact call counts)? | `tools/profiling/profile_cprofile.py` + `snakeviz` | 1.5–3× | `profiles/<name>.prof`, `<name>_cumulative.txt`, `<name>_tottime.txt` |
| Low-overhead whole-program view, **including worker processes** | `tools/profiling/profile_pyspy.ps1` (py-spy) | 1–5 % | `profiles/<name>.pyspy.svg` (flame graph) |
| Which **lines** inside the descriptors are hot? | `tools/profiling/profile_lines.py` (line_profiler) | high, on instrumented functions only | `profiles/lines_extract.txt` |
| Where is memory allocated? What is the peak RSS? | `tools/profiling/profile_memory.py` (tracemalloc) | up to 10× on allocation-heavy code | `profiles/<name>_memory.txt` |
| Are all cores busy? Too many threads? Memory over time? | `tools/monitoring/resource_monitor.py` (psutil sampler) | ≈ 0 (external) | `monitoring/<name>/samples.csv`, `summary.json`, `timeline.png` |
| Native-code hotspots; compute- or memory-bound (hardware counters, P- vs E-cores)? | Intel VTune, see [step 5a](05a_vtune.md) | low | `profiling/<session>/08_vtune/` |

Recommended order: **5.3 → 5.4 → 5.5 → 5.6 → 5.7 → 5.8**, from the cheapest and broadest view to the most detailed.
The full procedure for 5.4–5.6, with a session folder, how to read each output, and py-spy on the whole pipeline (`run-all`),
is in [step 5b](05b_python_profilers.md).

## 5.2 Outputs are kept apart automatically

Profilers run normal `cricket-detector` commands, which **write their normal output files**. Each dataset + size has its own
folders (`data/processed/augmented_25`, `artifacts/augmented_500`, `results/augmented_500`, ...), so a profiled
`extract --augmented --img 25` can never replace the baseline `data/processed/features_train.csv`. The old workarounds
(`-c configs/smoke.yaml` plus a `paths.processed` override to a scratch folder) are no longer needed.

Two rules remain:

* **Use the same flags for every stage of one workload.** `train --augmented --img 500` reads `data/processed/augmented_500`, which only
  `extract`/`label` (or `run-all`) with `--augmented --img 500` write.
* **A profiled run rewrites the outputs of its size.** The pipeline is deterministic, so the files come out identical. But an *interrupted*
  profiled run can leave a half-written feature file. Rerun `cricket-detector run-all --augmented --img 500 --stages extract,label` before trusting a later `train`.

## 5.3 Descriptor micro-benchmark: what does each feature cost?

```powershell
python tools/profiling/descriptor_benchmark.py --images 4 --repeats 5 --augmented
```

Reads 4 augmented training images, times each of the 7 descriptors per tile and the per-image pre-processing (decode,
resize, gray conversion), and prints the median ms per image and each step's share. The 21 Nov result on the original photos: LBP 26 %,
HSV 18 %, HOG 18 %, Gabor 16 %, resize + gray 12 %. The augmented images have the same size, so the shares should match. If they do not,
the photometric jitter changed the work (for example, more edges to histogram). This feeds E1c (remove repeated work) and the Amdahl estimate.

## 5.4 cProfile: which functions?

```powershell
python tools/profiling/profile_cprofile.py --name aug_extract25 -- extract --augmented --img 25
python tools/profiling/profile_cprofile.py --name aug_train500  -- train --augmented --img 500    # needs the 5.0 reference run

snakeviz results/profiles/aug_extract25.prof       # interactive icicle chart in the browser
```

Read `results/profiles/<name>_tottime.txt` (time spent *inside* each function) to find the hotspots, and
`<name>_cumulative.txt` (time including callees) to find which high-level call they belong to.
cProfile only sees the **main process**. Work done in joblib worker processes (the CV of both models) shows up as
waiting time. Use py-spy (5.5) for that.

## 5.5 py-spy: sampling flame graph, including worker processes

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name aug_extract25 -CliArgs "extract --augmented --img 25"
.\tools\profiling\profile_pyspy.ps1 -Name aug_train500  -CliArgs "train --augmented --img 500"
.\tools\profiling\profile_pyspy.ps1 -Name aug_e2e500    -CliArgs "run-all --augmented --img 500"
.\tools\profiling\profile_pyspy.ps1 -Name aug_train500_timeline -CliArgs "train --augmented --img 500" -Format speedscope   # open in https://www.speedscope.app
```

Linux/WSL: `tools/profiling/profile_pyspy.sh <name> <cricket-detector args...>`. Open the `.svg` in a browser. The x-axis is the
share of samples, not time order. Wide boxes are where the time goes. `--subprocesses` is on, so the joblib/loky CV workers and,
later, your process-pool workers appear too. The wrapper uses `.venv\Scripts\python.exe` even when the venv is not active.
On the reference laptop py-spy worked **without** Administrator rights. If it says *access denied* on another machine, run the terminal as Administrator.

## 5.6 line_profiler: which lines inside the descriptors?

```powershell
python tools/profiling/profile_lines.py --images 5 --augmented       # -> results/profiles/lines_extract.txt
```

Shows time per line of `extract_image_features`, the tiling helpers and every descriptor. The 23 Nov line profile (original photos) shows that
about 68 % of the Gabor time is `cv2.filter2D` and 26 % is `np.mean` / `np.std` of the responses. The kernel construction repeated
for every tile, the loop-invariant work that E1c removes, is only about 4.5 % ([5b.5](05b_python_profilers.md#5b5-line_profiler-which-lines-inside-the-extraction-code)).

## 5.7 Memory: where is it allocated, and what is the peak?

```powershell
python tools/profiling/profile_memory.py --name aug_extract25 -- extract --augmented --img 25
cricket-detector extract --augmented --img 100                                          # input for the next line, ≈ 1 min
python tools/profiling/profile_memory.py --name aug_label100 -- label --augmented --img 100
```

Shows the top allocation sites (e.g. `read_csv` parsing the feature CSV) and the peak RSS. Keep to small sizes:
tracemalloc makes the CSV parse about 10× slower. For the peak at larger sizes without overhead, use `peak_rss_mb` in `run.json`,
the *Peak memory* column of `final/RESULTS.md`, or the resource monitor. With two or more sizes recorded, `final/RESULTS.md` also fits the memory
per training image and estimates what the full augmented set would need.

## 5.8 Resource monitor: is the machine actually busy?

```powershell
python tools/monitoring/resource_monitor.py --name aug_train500   -- python -m cricket_detector train --augmented --img 500
python tools/monitoring/resource_monitor.py --name aug_extract25  -- python -m cricket_detector extract --augmented --img 25
```

`timeline.png` shows per-core utilisation (a heat map: P-cores vs E-cores), process-tree CPU, RSS and thread count
over time. `summary.json` gives mean busy cores, peak RSS and peak threads. What to look for:

* **One core at 100 %, the rest idle** during `extract.*` and `train.selection`: serial stages to parallelise (E2, E3a).
* **Thread count much larger than 12** during CV: oversubscription (outer CV jobs × inner RF threads × BLAS threads), studied in E4.
* **RSS spikes** at CSV reads: the text-parsing cost that E1b removes.

## 5.9 Write the bottleneck memo (one page)

| Stage | Share of total | cpu/wall | Hot function / line (tool) | Bound | Planned fix |
|---|---:|---:|---|---|---|
| `extract.train` + `extract.test` | ≈ 40 % | ≈ 1.2 | LBP, HSV, HOG, Gabor `filter2D` (5.3, 5.6) | compute, 1 core | E1c, then E2 process pool |
| `*.write`, `label.*`, `*.read` | ≈ 24 % | ≈ 0.95 | pandas `to_csv` / `read_csv` (5.4) | CPU-bound text conversion, not disk | E1b binary `.npy` |
| `train.selection` | ≈ 25 % | ≈ 0.96 | RFE → `RandomForest.fit` with 1 job (5.4, 5.5) | compute, 1 core | E3a `rfe_n_jobs` |
| `train.cv.*` | ≈ 6 % | worker processes | SVC `probability=True` internal CV (5.5) | compute, ≤ 5 processes | E3c, E4 |

The shares above are from the 21 Nov run on the original photos. Replace them with your own: sections 3 and 5 of
[`final/RESULTS.md`](../final/RESULTS.md) list the shares, CPU/wall and the serial (single-core) part of the newest run of each dataset,
with the Amdahl ceiling. At `--img 500` and above, expect `train.selection` and `train.cv.*` to take a larger share than at
default size, because they grow faster than the data. Section 2 of `final/RESULTS.md` shows this once two sizes are recorded.
The memo is the *pre-analysis* section of the report and the evidence for the priority order in step 6. Copy its conclusions into the
*Learnings* section of `final/RESULTS.md`.

---
Next: [Step 5b: cProfile, line_profiler and py-spy, step by step](05b_python_profilers.md), [Step 5a: Intel VTune (optional)](05a_vtune.md)
or [Step 6: HPC experiments and performance calculation](06_hpc_experiments_and_performance.md)
