# Step 5: Profiling: find out where the time and memory go

**Time:** 30 to 60 minutes. **Done when:** you can write the one-page *bottleneck memo* (section 5.9):
for each big stage, say which function and which lines cost the time, and whether the stage is
compute-, memory- or I/O-bound.

Profilers answer *why* a stage is slow. Benchmarks (step 4) answer *how slow*.
**Never report a profiled run as a benchmark time.** Profilers add overhead (cProfile 1.5–3×, tracemalloc up to 10×).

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

## 5.2 Do not overwrite the baseline outputs

The profilers run normal `cricket-detector` commands, which **write their normal output files**. For example,
`extract --split train -o data.train_subset=20` under the default config replaces the 1.2 GB
`data/processed/features_train.csv` with a 20-image version, and a later `label` / `train` would silently use it.

**Rule:** profile `extract` and `label` with `-c configs/smoke.yaml`. It writes to `data/processed/smoke/`,
`artifacts/smoke/` and `results/smoke/`, never to the baseline folders. Profiling `train` with the default config
is safe. Training is deterministic, so it rewrites an identical model bundle.

The smoke folders are a sandbox. After profiling, `cricket-detector run-all -c configs/smoke.yaml` restores them
(for example, after a 20-image `extract` replaced the 60-image smoke features). To leave even the smoke folders untouched,
add `-o paths.processed=data/processed/profiling` to the profiled command.

Prerequisites: the smoke run (step 3.2) and the full run (step 3.3) have been done once, so the input files exist.

## 5.3 Descriptor micro-benchmark: what does each feature cost?

```powershell
python tools/profiling/descriptor_benchmark.py --images 4 --repeats 5
```

Reads 4 real training images, times each of the 7 descriptors per tile and the per-image pre-processing (decode,
resize, gray conversion), and prints the median ms per image and each step's share. The 21 Nov result: LBP 26 %,
HSV 18 %, HOG 18 %, Gabor 16 %, resize + gray 12 %. This feeds E1c (remove repeated work) and the Amdahl estimate.

## 5.4 cProfile: which functions?

```powershell
# extraction of 20 images (smoke folders, see 5.2)
python tools/profiling/profile_cprofile.py --name extract20 -- extract --split train -c configs/smoke.yaml -o data.train_subset=20

# training on the full labelled data (about 6 min + overhead)
python tools/profiling/profile_cprofile.py --name train -- train

snakeviz results/profiles/extract20.prof       # interactive icicle chart in the browser
```

Read `results/profiles/<name>_tottime.txt` (time spent *inside* each function) to find the hotspots, and
`<name>_cumulative.txt` (time including callees) to find which high-level call they belong to.
cProfile only sees the **main process**. Work done in joblib worker processes (the CV of both models) shows up as
waiting time. Use py-spy (5.5) for that.

## 5.5 py-spy: sampling flame graph, including worker processes

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name train -CliArgs "train"
.\tools\profiling\profile_pyspy.ps1 -Name extract20 -CliArgs "extract --split train -c configs/smoke.yaml -o data.train_subset=20"
.\tools\profiling\profile_pyspy.ps1 -Name train -CliArgs "train" -Format speedscope   # open in https://www.speedscope.app
```

Linux/WSL: `tools/profiling/profile_pyspy.sh <name> <cricket-detector args...>`. Open the `.svg` in a browser. The x-axis is the
share of samples, not time order. Wide boxes are where the time goes. `--subprocesses` is on, so the joblib/loky CV workers and,
later, your process-pool workers appear too. The wrapper uses `.venv\Scripts\python.exe` even when the venv is not active.
On the reference laptop py-spy worked **without** Administrator rights. If it says *access denied* on another machine, run the terminal as Administrator.

## 5.6 line_profiler: which lines inside the descriptors?

```powershell
python tools/profiling/profile_lines.py --images 5       # -> results/profiles/lines_extract.txt
```

Shows time per line of `extract_image_features`, the tiling helpers and every descriptor. The 23 Nov line profile shows that
about 68 % of the Gabor time is `cv2.filter2D` and 26 % is `np.mean` / `np.std` of the responses. The kernel construction repeated
for every tile, the loop-invariant work that E1c removes, is only about 4.5 % ([5b.5](05b_python_profilers.md#5b5-line_profiler-which-lines-inside-the-extraction-code)).

## 5.7 Memory: where is it allocated, and what is the peak?

```powershell
python tools/profiling/profile_memory.py --name label_smoke -- label -c configs/smoke.yaml
python tools/profiling/profile_memory.py --name extract20 -- extract --split train -c configs/smoke.yaml -o data.train_subset=20
```

Shows the top allocation sites (e.g. `read_csv` parsing the feature CSV) and the peak RSS. Keep to the smoke data.
tracemalloc makes the 1.2 GB CSV parse about 10× slower. For the full-size peak without overhead, use `peak_rss_mb` in `run.json` or the resource monitor.

## 5.8 Resource monitor: is the machine actually busy?

```powershell
python tools/monitoring/resource_monitor.py --name e0_train -- python -m cricket_detector train
python tools/monitoring/resource_monitor.py --name e0_extract_smoke -- python -m cricket_detector extract --split train -c configs/smoke.yaml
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

The shares above are from the 21 Nov run. Fill in your own numbers from E0 and your profiles. The memo is the
*pre-analysis* section of the report and the evidence for the priority order in step 6.

---
Next: [Step 5b: cProfile, line_profiler and py-spy, step by step](05b_python_profilers.md), [Step 5a: Intel VTune (optional)](05a_vtune.md)
or [Step 6: HPC experiments and performance calculation](06_hpc_experiments_and_performance.md)
