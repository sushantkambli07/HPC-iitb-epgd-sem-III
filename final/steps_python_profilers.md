# cProfile and the other Python profilers: the steps in short (augmented images)

This is the short version. For the full procedure, how to read each output and troubleshooting, see
[runbook/05b_python_profilers.md](../runbook/05b_python_profilers.md) (cProfile, line_profiler, py-spy) and
[runbook/05_profiling.md](../runbook/05_profiling.md) sections 5.0, 5.3, 5.7 and 5.8 (workloads, micro-benchmark, memory, resource monitor).

**Status:** on the original photos, the single-command profiles ran on 23 Nov (into `results\profiles`) and the smoke-size end-to-end py-spy
run ran on 26 Nov. **None of the augmented commands below has been run yet.** Their dataset selection was checked with
`cricket-detector info --augmented --img 25 / 500`.

## Dataset, size and where the results go

- `--augmented` uses `data/raw/augmented/train` (2,282) + `data/raw/augmented/test` (576). The labels are derived from `data/annotations` on every run.
- `--img N` is the total number of images, split between train and test in the 80 : 20 ratio: `--img 25` = 20 + 5, `--img 500` = 399 + 101.
- Each size writes to its own folders (`data/processed/augmented_500`, `artifacts/augmented_500`, `results/augmented_500`), so profiling never
  touches the baseline outputs, and no `-c configs/smoke.yaml` or `-o paths...` overrides are needed.
- **Every run is recorded:** `run.json` + `summary.md` in `results\augmented_<N>\runs\<run_id>\`, and a line in [`final/RESULTS.md`](RESULTS.md).
  The wrappers label their runs (`cprofile`, `py-spy`, `tracemalloc`, `resource-monitor`). `final/RESULTS.md` then shows each profiler's overhead
  against the unprofiled run of the same workload.
- `--img all` would need about 21 GB of memory with CSV storage, more than this laptop has. Profile at 25, 100 and 500, and 1000 if you want the growth curve.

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

- **Profiler times are not benchmark times.** Never report them as results. `final/RESULTS.md` keeps them apart (section 4).
- **Run one profile at a time.** Never run one alongside a VTune collection, a benchmark or another profile. They compete for cores and turbo, which distorts both.
- Put the machine in benchmark condition: plugged in, other programs closed (VS Code and Edge show up as WARN in the preflight).
- **Set `$S` once and keep it.** If `$S` includes the current time, every paste makes a new empty folder. If you reopen the
  window, run step 0 again with the same `$S`.

## 0. Session setup and reference runs (once)

```powershell
$ErrorActionPreference = "Continue"          # Python writes its progress log to stderr
$env:PATH = "$((Resolve-Path .\.venv\Scripts).Path);$env:PATH"     # py-spy and snakeviz; lasts only for this window
$S  = "results\profiling\20261127-aug"       # keep the same value for the whole session
New-Item -ItemType Directory -Force "$S\01_descriptor", "$S\02_cprofile", "$S\03_pyspy", "$S\04_line_profiler", "$S\05_memory", "$S\06_monitor" | Out-Null
$PY = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $PY runbook/scripts/preflight.py | Out-File -Encoding utf8 "$S\preflight.txt"
Get-Content "$S\preflight.txt"               # the block above prints nothing; this shows that it worked
```

Check once that the tools are installed: `& $PY -m pip show py-spy line_profiler snakeviz | Select-String "^(Name|Version)"`.
If any is missing, run `& $PY -m pip install -r requirements-hpc.txt`.

Run the workloads once **without** a profiler. They create the inputs the later steps read, and give the reference times for the overhead:

```powershell
& $PY -m cricket_detector run-all --augmented --img 500     # ≈ 15–20 min: features + model of 399 + 101 images
& $PY -m cricket_detector run-all --augmented --img 100     # ≈ 3–4 min: reference for the small end-to-end profile
& $PY -m cricket_detector extract --augmented --img 25      # ≈ 20 s
```

## 1. Descriptor micro-benchmark (about 1 min)

```powershell
& $PY tools/profiling/descriptor_benchmark.py --images 4 --repeats 5 --augmented --out "$S\01_descriptor\descriptor_benchmark"
```

Read `descriptor_benchmark.md`, which gives each descriptor's share of the per-image time. On 21 Nov (original photos): LBP 26 %, HSV 18 %, HOG 18 %,
Gabor 16 %, resize + gray 12 %. The augmented images have the same size, so expect similar shares.

## 2. cProfile: which functions (about 25 s, then about 5–7 min)

```powershell
& $PY tools/profiling/profile_cprofile.py --name aug_extract25 --out "$S\02_cprofile" -- extract --augmented --img 25
& $PY tools/profiling/profile_cprofile.py --name aug_train500  --out "$S\02_cprofile" -- train --augmented --img 500
```

Each run writes `<name>.prof`, `<name>_tottime.txt` (the hotspots) and `<name>_cumulative.txt` (which high-level call each hotspot belongs to).

```powershell
snakeviz "$S\02_cprofile\aug_extract25.prof"     # interactive view in the browser; Ctrl+C in PowerShell when done
& $PY -c "import pstats; pstats.Stats(r'$S\02_cprofile\aug_extract25.prof').strip_dirs().sort_stats('tottime').print_callers('astype')"   # who calls astype?
```

What to look for:
- `aug_extract25`: `local_binary_pattern`, `astype`, resize, `filter2D` and the pandas CSV write.
- `astype`: mostly called by pandas `get_values_for_csv`, i.e. the CSV write (E1b), not the descriptors.
- `aug_train500`: `_classes.py:_fit` under `_rfe.py:_fit`, which is RFE running on one core (E3a). At 1.2× the default tiles it should take a larger share than on 23 Nov.
- If the function times add up to more than the wall time, or matplotlib or `time.sleep` is near the top: cProfile has charged
  the time spent waiting for workers to the wrong function. Check those rows against py-spy.

## 3. line_profiler: which lines (under 1 min)

```powershell
& $PY tools/profiling/profile_lines.py --images 5 --augmented --out "$S\04_line_profiler\lines_extract.txt"
```

Start at `extract_image_features` and follow the largest `% Time` down into the descriptors.
On 23 Nov (original photos), Gabor spent 68 % in `filter2D` and only 4.5 % in `getGaborKernel` (so E1c saves little).
A line that calls into C is a single row; line_profiler cannot see inside it. This tool writes no `run.json`, so it is not in `final/RESULTS.md`.

## 4. py-spy: flame graphs, up to the whole pipeline

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name aug_extract25 -OutDir "$S\03_pyspy" -CliArgs "extract --augmented --img 25"
.\tools\profiling\profile_pyspy.ps1 -Name aug_train500  -OutDir "$S\03_pyspy" -CliArgs "train --augmented --img 500"
```

Under 1 min, then about 5–8 min. Open the `.svg` files in a browser. End to end, run the small size first (about 4 min), then 500 images (about 20 min, unattended):

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name aug_e2e100 -OutDir "$S\03_pyspy" -CliArgs "run-all --augmented --img 100"
.\tools\profiling\profile_pyspy.ps1 -Name aug_e2e500 -OutDir "$S\03_pyspy" -CliArgs "run-all --augmented --img 500"
```

Stage table of the profiled run, to read next to the flame graph:

```powershell
$RUN = Get-ChildItem "results\augmented_500\runs" -Directory | Sort-Object Name | Select-Object -Last 1
Get-Content "$($RUN.FullName)\summary.md"
```

What to look for:
- Width in the flame graph is CPU samples added over all processes, not wall time, and the x-axis is not time order.
- Search for `run_extract`, `run_train`, `tile_feature_vector`, `write_table`, `RFE` and the loky worker boxes.
- A long stage with a wide main-process box means serial compute. A long stage with a narrow box means the process was waiting (I/O).
- The `-CliArgs` string is split at spaces, so the session path must not contain spaces.

## 5. Memory: allocations and peak (a few minutes each, small sizes only)

```powershell
& $PY tools/profiling/profile_memory.py --name aug_extract25 --out "$S\05_memory" -- extract --augmented --img 25
& $PY tools/profiling/profile_memory.py --name aug_label100  --out "$S\05_memory" -- label --augmented --img 100
```

Read `<name>_memory.txt`: the top allocation sites (expect `read_csv` parsing the feature CSV in `label`) and the peak RSS.
`label --augmented --img 100` reads the features of the reference run from step 0. Do not use larger sizes, because tracemalloc makes the CSV parse
about 10× slower. For the peak at 500 images and above, use the *Peak memory* column of `final/RESULTS.md` or step 6. With two sizes recorded,
section 5 of `final/RESULTS.md` also estimates the memory the full augmented set would need.

## 6. Resource monitor: is the machine actually busy? (about 6–8 min, then about 1 min)

```powershell
& $PY tools/monitoring/resource_monitor.py --name aug_train500  --out "$S\06_monitor" -- $PY -m cricket_detector train --augmented --img 500
& $PY tools/monitoring/resource_monitor.py --name aug_extract25 --out "$S\06_monitor" -- $PY -m cricket_detector extract --augmented --img 25
```

Open `timeline.png` (per-core heat map, CPU, RSS, threads) and `summary.json`. What to look for:
- One core at 100 % and the rest idle during extraction and RFE: serial stages to parallelise (E2, E3a).
- More than 12 threads during CV: oversubscription (E4).
- RSS spikes at CSV reads: the parse cost that E1b removes.

## 7. Cross-check and record

1. Check that the tools agree. Extraction should be dominated by LBP, HSV, HOG and Gabor (steps 1–4). The CSV write should be large
   (cProfile `_save_chunk` / `astype`, py-spy `write_table`). RFE should be the main serial cost of `train` (cProfile, py-spy).
   When two tools disagree, find out why before you trust either.
2. Open [`final/RESULTS.md`](RESULTS.md). Every command of this session is already there: section 4 lists the profiled runs with their overhead,
   sections 2 and 3 show how the stages grow from 100 to 500 images and where the time goes. Nothing needs to be copied by hand.
3. Bottleneck memo ([5.9](../runbook/05_profiling.md#59-write-the-bottleneck-memo-one-page)): one line per stage with the function, the line and the tool that showed it.
4. Write the conclusions in section 6 (*Learnings*) of `final/RESULTS.md`, between the markers. That text survives every rebuild.
5. Slides: a screenshot of `aug_e2e500.pyspy.svg` with the five stages visible, `timeline.png` from step 6, and the tables of `final/RESULTS.md`.
6. Add an entry to [RESULTS_LOG.md](../runbook/RESULTS_LOG.md) with the date, the session folder and the machine state.
7. When the memo is written, free disk space with `Remove-Item -Recurse data\processed\augmented_25, data\processed\augmented_100`.
   Keep `data\processed\augmented_500` (about 3.1 GB) while you still profile `train`. Keep the session folder.
