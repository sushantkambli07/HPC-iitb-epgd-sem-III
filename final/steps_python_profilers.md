# cProfile and the other Python profilers: the steps in short

This is the short version. For the full procedure, how to read each output and troubleshooting, see
[runbook/05b_python_profilers.md](../runbook/05b_python_profilers.md) (cProfile, line_profiler, py-spy) and
[runbook/05_profiling.md](../runbook/05_profiling.md) sections 5.3, 5.7 and 5.8 (micro-benchmark, memory, resource monitor).

**Status:** the single-command profiles ran on 23 Nov (into `results\profiles`), and the smoke-size end-to-end py-spy run ran on 26 Nov.
The full-size end-to-end py-spy run (`e2e_full`) has not been run yet.

## Which tool answers what

| Step | Tool | Question it answers | Overhead | Sees CV worker processes? |
|---|---|---|---|---|
| 1 | `descriptor_benchmark.py` | what each descriptor costs per image | none (plain timers) | n/a |
| 2 | **cProfile** (+ snakeviz) | which functions, exact call counts, who calls them | 1.5–3× | no, main process only |
| 3 | line_profiler | which *line* inside the extraction functions | high, on those functions only | no |
| 4 | py-spy | where the CPU goes across the whole program (flame graph) | 1–5 % | **yes** |
| 5 | tracemalloc (`profile_memory.py`) | where memory is allocated, peak RSS | up to 10× | no |
| 6 | resource monitor (psutil) | are all cores busy, thread count, memory over time | about 0 | yes (whole process tree) |

## Before you start

- **Profiler times are not benchmark times.** Never report them as results.
- **Run one profile at a time.** Never run one alongside a VTune collection, a benchmark or another profile. They compete for cores and turbo, which distorts both.
- Put the machine in benchmark condition: plugged in, other programs closed (VS Code and Edge show up as WARN in the preflight).
- **Set `$S` once and keep it.** If `$S` includes the current time, every paste makes a new empty folder. If you reopen the
  window, run step 0 again with the same `$S`.

## 0. Session setup (once per PowerShell window, from the repo root)

```powershell
$ErrorActionPreference = "Continue"          # Python writes its progress log to stderr
$env:PATH = "$((Resolve-Path .\.venv\Scripts).Path);$env:PATH"     # py-spy and snakeviz; lasts only for this window
$S  = "results\profiling\20261127-0007-base"   # the existing session, also used by VTune. New one: "results\profiling\$(Get-Date -Format yyyyMMdd-HHmm)-base"
New-Item -ItemType Directory -Force "$S\01_descriptor", "$S\02_cprofile", "$S\03_pyspy", "$S\04_line_profiler", "$S\05_memory", "$S\06_monitor", "$S\runs" | Out-Null
$PY = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $PY runbook/scripts/preflight.py | Out-File -Encoding utf8 "$S\preflight.txt"
Get-Content "$S\preflight.txt"               # the block above prints nothing; this shows that it worked
```

Check once that the tools are installed: `& $PY -m pip show py-spy line_profiler snakeviz | Select-String "^(Name|Version)"`.
If any is missing, run `& $PY -m pip install -r requirements-hpc.txt`.

All `extract` commands below write to the scratch folder `data/processed/profiling`, so the baseline features are never touched.

## 1. Descriptor micro-benchmark (about 1 min)

```powershell
& $PY tools/profiling/descriptor_benchmark.py --images 4 --repeats 5 --out "$S\01_descriptor\descriptor_benchmark"
```

Read `descriptor_benchmark.md`, which gives each descriptor's share of the per-image time. On 21 Nov: LBP 26 %, HSV 18 %, HOG 18 %, Gabor 16 %, resize + gray 12 %.

## 2. cProfile: which functions (about 20 s, then about 4–5 min)

```powershell
& $PY tools/profiling/profile_cprofile.py --name extract20 --out "$S\02_cprofile" -- extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling
& $PY tools/profiling/profile_cprofile.py --name train     --out "$S\02_cprofile" -- train
```

Each run writes `<name>.prof`, `<name>_tottime.txt` (the hotspots) and `<name>_cumulative.txt` (which high-level call each hotspot belongs to).

```powershell
snakeviz "$S\02_cprofile\extract20.prof"     # interactive view in the browser; Ctrl+C in PowerShell when done
& $PY -c "import pstats; pstats.Stats(r'$S\02_cprofile\extract20.prof').strip_dirs().sort_stats('tottime').print_callers('astype')"   # who calls astype?
```

What to look for:
- `extract20`: `local_binary_pattern`, `astype`, resize, `filter2D` and the pandas CSV write.
- `astype`: mostly called by pandas `get_values_for_csv`, i.e. the CSV write (E1b), not the descriptors.
- `train`: `_classes.py:_fit` under `_rfe.py:_fit`, which is RFE running on one core (E3a).
- If the function times add up to more than the wall time, or matplotlib or `time.sleep` is near the top: cProfile has charged
  the time spent waiting for workers to the wrong function. Check those rows against py-spy.

## 3. line_profiler: which lines (under 1 min)

```powershell
& $PY tools/profiling/profile_lines.py --images 5 --out "$S\04_line_profiler\lines_extract.txt"
```

Start at `extract_image_features` and follow the largest `% Time` down into the descriptors.
On 23 Nov, Gabor spent 68 % in `filter2D` and only 4.5 % in `getGaborKernel` (so E1c saves little).
A line that calls into C is a single row; line_profiler cannot see inside it.

## 4. py-spy: flame graphs, up to the whole pipeline

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name extract20 -OutDir "$S\03_pyspy" -CliArgs "extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling"
.\tools\profiling\profile_pyspy.ps1 -Name train     -OutDir "$S\03_pyspy" -CliArgs "train"
```

Under 1 min, then 4–6 min. Open the `.svg` files in a browser. End to end, run the smoke size first (about 4 min), then the full size (about 20 min, unattended):

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name e2e_smoke -OutDir "$S\03_pyspy" -CliArgs "run-all -c configs/smoke.yaml -o paths.processed=data/processed/profiling -o paths.artifacts=artifacts/profiling -o paths.results=$S\e2e_smoke"
.\tools\profiling\profile_pyspy.ps1 -Name e2e_full  -OutDir "$S\03_pyspy" -CliArgs "run-all -o paths.processed=data/processed/profiling -o paths.artifacts=artifacts/profiling -o paths.results=$S\e2e_full"
```

Stage table of the profiled run, to read next to the flame graph:

```powershell
$RUN = Get-ChildItem "$S\e2e_full\runs" -Directory | Sort-Object Name | Select-Object -Last 1
& $PY tools/analysis/stage_breakdown.py "$($RUN.FullName)\run.json"
```

What to look for:
- Width in the flame graph is CPU samples added over all processes, not wall time, and the x-axis is not time order.
- Search for `run_extract`, `run_train`, `tile_feature_vector`, `write_table`, `RFE` and the loky worker boxes.
- A long stage with a wide main-process box means serial compute. A long stage with a narrow box means the process was waiting (I/O).
- The `-CliArgs` string is split at spaces, so the session path must not contain spaces.

## 5. Memory: allocations and peak (a few minutes each, smoke data only)

```powershell
& $PY tools/profiling/profile_memory.py --name extract20   --out "$S\05_memory" -- extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling
& $PY tools/profiling/profile_memory.py --name label_smoke --out "$S\05_memory" -- label -c configs/smoke.yaml
```

Read `<name>_memory.txt`: the top allocation sites (expect `read_csv` parsing the feature CSV in `label`) and the peak RSS.
Do not use full-size data, because tracemalloc makes the 1.2 GB CSV parse about 10× slower. For the full-size peak, use `peak_rss_mb` in `run.json` or step 6.

## 6. Resource monitor: is the machine actually busy? (about 6 min, then about 1 min)

```powershell
& $PY tools/monitoring/resource_monitor.py --name train         --out "$S\06_monitor" -- $PY -m cricket_detector train
& $PY tools/monitoring/resource_monitor.py --name extract_smoke --out "$S\06_monitor" -- $PY -m cricket_detector extract --split train -c configs/smoke.yaml -o paths.processed=data/processed/profiling
```

Open `timeline.png` (per-core heat map, CPU, RSS, threads) and `summary.json`. What to look for:
- One core at 100 % and the rest idle during extraction and RFE: serial stages to parallelise (E2, E3a).
- More than 12 threads during CV: oversubscription (E4).
- RSS spikes at CSV reads: the parse cost that E1b removes.

## 7. Cross-check and record

1. Check that the tools agree. Extraction should be dominated by LBP, HSV, HOG and Gabor (steps 1–4). The CSV write should be large
   (cProfile `_save_chunk` / `astype`, py-spy `write_table`). RFE should be the main serial cost of `train` (cProfile, py-spy).
   When two tools disagree, find out why before you trust either.
2. Copy the `run.json` files of the profiled commands into the session folder. The `extract` commands use `-c configs/smoke.yaml`,
   so their records are in `results\smoke\runs`. The `train` records are in `results\runs`.
   ```powershell
   $T0 = (Get-Item "$S\02_cprofile").CreationTime
   Get-ChildItem results\runs, results\smoke\runs -Directory | Where-Object { $_.CreationTime -ge $T0 } | ForEach-Object { Copy-Item -Recurse $_.FullName "$S\runs\" }
   ```
3. Bottleneck memo ([5.9](../runbook/05_profiling.md#59-write-the-bottleneck-memo-one-page)): one line per stage with the function, the line and the tool that showed it.
4. Slides: a screenshot of `e2e_full.pyspy.svg` with the five stages visible, and `timeline.png` from step 6.
5. Add an entry to [RESULTS_LOG.md](../runbook/RESULTS_LOG.md) with the date, the session folder and what was collected.
6. When the memo is written, free about 2.6 GB with `Remove-Item -Recurse data\processed\profiling, artifacts\profiling`. Keep the session folder.
