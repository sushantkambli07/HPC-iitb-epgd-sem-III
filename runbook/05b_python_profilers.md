# Step 5b: cProfile, line_profiler and py-spy, step by step (end to end included)

**Time:** about 45 min hands-on, plus about 20 min unattended for the reference run and 20 min for the end-to-end py-spy run. Reading the results takes about 30 min.
**Done when:** you have, in one session folder, the cProfile reports for `aug_extract25` and `aug_train500`, the line profile of the
extraction hot path, and py-spy flame graphs for `aug_extract25`, `aug_train500` and the **end-to-end run** (`aug_e2e500`), all on the
augmented images. You can then write one line per stage in the bottleneck memo ([5.9](05_profiling.md#59-write-the-bottleneck-memo-one-page)) that names the function,
the line and the tool that showed it. Every profiled run is also listed, with its overhead, in [`final/RESULTS.md`](../final/RESULTS.md).

Step 5 (5.4–5.6) has the short form of each command. This page is the full procedure: one session folder, the end-to-end run,
and how to read each output. These three tools are the core of the profiling evidence. VTune ([step 5a](05a_vtune.md)) is optional.

**Profiler times are not benchmark times.** Never report them as results (step 4). cProfile adds 1.5–3×, line_profiler more on
the instrumented functions, py-spy 1–5 %.

## 5b.1 Three tools, and what each one can see

| Tool | Kind (course week 6) | Overhead | Sees worker processes? | Answers |
|---|---|---|---|---|
| **cProfile** | instrumentation: records every Python call | 1.5–3× | **no**, main process only | which functions, with exact call counts and who called them |
| **line_profiler** | instrumentation of selected functions, line by line | high, on those functions only | no | which *line* inside a hot function |
| **py-spy** | sampling: reads the call stack 100×/s from outside the process | 1–5 % | **yes** (`--subprocesses`) | where the CPU time goes across the whole program, including the joblib/loky CV workers |

Use them in this order: py-spy for the whole picture, cProfile to count and attribute calls, line_profiler to find the line.
When two tools disagree, find out why before trusting either (5b.7).

Two facts about this machine that the commands below handle:

* **The venv's `python.exe` is a launcher.** It starts the base interpreter (`...\Python313\python.exe`) as a child process.
  cProfile and line_profiler run *inside* the interpreter, so they are not affected. py-spy follows the child because the wrapper passes
  `--subprocesses`. In the flame graph, the launcher is the outermost box and the real program is the box inside it.
* **py-spy needs to be on the PATH.** The wrapper `tools/profiling/profile_pyspy.ps1` calls `py-spy` by name, and a PATH change lasts only
  for the window it was made in. The session block in 5b.3 puts `.venv\Scripts` on the PATH. py-spy works **without** Administrator rights on the reference laptop.

## 5b.2 Check the tools (once)

```powershell
$PY = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $PY -m pip show py-spy line_profiler snakeviz | Select-String "^(Name|Version)"
```

Checked on 26 Nov 2026: py-spy 0.4.4, line_profiler 5.1.0, snakeviz 2.2.2. If one is missing: `& $PY -m pip install -r requirements-hpc.txt`.

**What has been run.** On the *original photos*, the single-command profiles (`extract20`, `train`) ran on 23 Nov into `results\profiles`, and
the numbers quoted below come from those files. On 26 Nov the end-to-end py-spy wrapper ran at smoke size (`e2e_smoke`, 248 s, exit 0).
**None of the augmented workloads on this page has been run yet.** The commands were checked with `cricket-detector info`, which resolves the
dataset and size without running anything (`--augmented --img 25` → 20 + 5 images, `--img 500` → 399 + 101).

## 5b.3 Prepare the session

Put the machine in benchmark condition first ([step 4.1](04_measure_baseline.md#41-put-the-machine-in-benchmark-condition)): plugged in,
other programs closed. Profiles are less sensitive to noise than timings, but a busy machine still distorts them.

```powershell
$ErrorActionPreference = "Continue"          # Python writes its progress log to stderr
$env:PATH = "$((Resolve-Path .\.venv\Scripts).Path);$env:PATH"     # py-spy, snakeviz; PATH changes last only for this window
$S  = "results\profiling\$(Get-Date -Format yyyyMMdd-HHmm)-aug"    # or the folder of an existing session, e.g. the VTune one
New-Item -ItemType Directory -Force "$S\02_cprofile", "$S\03_pyspy", "$S\04_line_profiler" | Out-Null
$PY = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $PY runbook/scripts/preflight.py | Out-File -Encoding utf8 "$S\preflight.txt"
& $PY -m cricket_detector info --augmented --img 500 2>$null | Out-File -Encoding utf8 "$S\dataset_500.json"   # what --img 500 selects
```

The folder numbers follow the order of step 5 (5.4 cProfile, 5.5 py-spy, 5.6 line_profiler). VTune uses `08_vtune`.
`results/`, `data/processed/` and `artifacts/` are Git-ignored, so nothing here is committed by accident.
**The session path must not contain spaces.** The py-spy wrapper splits its `-CliArgs` string at spaces.

**The workloads** (all on the augmented images; each size writes to its own folders, [5.2](05_profiling.md#52-outputs-are-kept-apart-automatically)):

| Name | `cricket-detector` arguments | Used by | Why this size |
|---|---|---|---|
| `aug_extract25` | `extract --augmented --img 25` | cProfile, py-spy | 20 + 5 images. Every image is independent and has the same size (800×600, 64 tiles), so 25 images show the same per-image hotspots as 2,858 |
| `aug_train500` | `train --augmented --img 500` | cProfile, py-spy | 399 training images = 25,536 tiles, 1.2× the default set. RFE and CV cost depend on the size of the feature matrix, so it must not be tiny. Needs the reference run below |
| 5 images | `profile_lines.py --images 5 --augmented` (no CLI command) | line_profiler | calls the extraction functions directly and writes only its report |
| `aug_e2e100` | `run-all --augmented --img 100` | py-spy | 80 + 20 images, about 4 min: checks the end-to-end command before the long run |
| `aug_e2e500` | `run-all --augmented --img 500` | py-spy | the whole pipeline at 500 images, about 20 min with py-spy |

**Reference runs without a profiler (once, before profiling).** They create the inputs of `aug_train500` and give `final/RESULTS.md` the
unprofiled times it divides by to get each profiler's overhead:

```powershell
& $PY -m cricket_detector run-all --augmented --img 500     # ≈ 15–20 min, writes data/processed/augmented_500 + artifacts/augmented_500
& $PY -m cricket_detector extract --augmented --img 25      # ≈ 20 s
& $PY -m cricket_detector run-all --augmented --img 100     # ≈ 3–4 min, reference for aug_e2e100
```

## 5b.4 cProfile: which functions, how many calls

```powershell
& $PY tools/profiling/profile_cprofile.py --name aug_extract25 --out "$S\02_cprofile" -- extract --augmented --img 25
& $PY tools/profiling/profile_cprofile.py --name aug_train500  --out "$S\02_cprofile" -- train --augmented --img 500
```

About 25 s and about 5–7 min (23 Nov on the original photos: 20.0 s for 20 images and 249.7 s for `train` at 326 images, profiler overhead included).
Each run writes three files:

| File | What it is |
|---|---|
| `<name>.prof` | the raw profile, for snakeviz and `pstats` |
| `<name>_tottime.txt` | top 40 functions by time spent *inside* the function: **the hotspots** |
| `<name>_cumulative.txt` | top 40 by time *including* callees: which high-level call a hotspot belongs to |

Interactive view (opens the browser; press Ctrl+C in PowerShell when done):

```powershell
snakeviz "$S\02_cprofile\aug_extract25.prof"
```

**Who calls a hot function?** The text reports show *what* is hot, not *why*. `print_callers` answers that.
This example lists the callers of NumPy's `astype`:

```powershell
& $PY -c "import pstats; pstats.Stats(r'$S\02_cprofile\aug_extract25.prof').strip_dirs().sort_stats('tottime').print_callers('astype')"
```

**What to read** (23 Nov profiles of the original photos, `extract20` = 20 training images and `train` = 326, for orientation. `aug_extract25` has
25 images, so expect call counts about 25/20 of these. `aug_train500` has 1.2× the tiles, and RFE and CV grow faster than that):

* **`extract20_tottime.txt`** (20 images): scikit-image `local_binary_pattern` 2.7 s (2,560 calls = 20 images × 64 tiles × 2 scales),
  NumPy `astype` 2.0 s, the resize (`zoom_shift`) 1.2 s, OpenCV `filter2D` 1.2 s (10,240 calls = 20 × 64 × 8 Gabor filters),
  pandas `_save_chunk` (CSV write) 1.0 s.
* **The `astype` row is a good example of why callers matter.** It has 51,411 calls, most of them in the descriptors, but `print_callers`
  shows that 1.88 s of its 1.97 s come from 129 calls in pandas `get_values_for_csv`, i.e. **turning floats into text for the CSV**.
  That cost belongs to E1b (binary `.npy`), not to the descriptors.
* **`train_tottime.txt`**: scikit-learn `_classes.py:_fit` (decision-tree building) 183 s of 250 s, under `_rfe.py:_fit` in
  `train_cumulative.txt`. This is RFE fitting its forests on one core: the E3a target.
* **Distrust rows that cannot be true.** The 23 Nov `train_tottime.txt` charges 102 s to matplotlib's `get_text_width_height_descent`
  (9 calls) and 38 s to `time.sleep`. The function times add up to 351 s while the run took 250 s, and py-spy on the same command
  records no samples at all in that matplotlib function. Most likely it is time the main process spent waiting for the CV worker
  processes, charged to the wrong function. cProfile does not see the workers (5b.1), so check every surprising cProfile row against py-spy.

## 5b.5 line_profiler: which lines inside the extraction code

```powershell
& $PY tools/profiling/profile_lines.py --images 5 --augmented --out "$S\04_line_profiler\lines_extract.txt"
```

Under a minute (23 Nov: 3.1 s for 5 original photos with instrumentation, plus start-up). The script reads the first 5 augmented training images
(`image3000.png` and four of its copies) and writes only the report, so no pipeline output changes. It creates no `run.json` and does not appear in `final/RESULTS.md`. It instruments `extract_image_features`, the tiling helpers `load_rgb` and `preprocess`,
`tile_feature_vector`, and all 7 descriptors.

**How to read the report.** There is one block per function: `Total time`, then one row per line with `Hits` (how often it ran),
`Time` and `Per Hit` (in ms) and `% Time` (share of *that function's* time). Start at `extract_image_features`, follow the largest
`% Time` into the function it calls, and repeat.

**What to read** (23 Nov, 5 images):

* **`extract_image_features`:** 86 % in the per-tile loop (`tile_feature_vector`), 13.5 % in load + pre-processing. Inside
  `preprocess`, 97 % is the scikit-image `resize`.
* **Per descriptor (`Total time`):** LBP 0.69 s, HOG 0.62 s, HSV 0.54 s, Gabor 0.39 s, edge 0.27 s, statistics 0.14 s, shape 0.04 s.
* **LBP:** 84 % in `local_binary_pattern`, 15 % in `np.histogram`.
* **Gabor:** 68 % in `cv2.filter2D`, 26 % in `np.mean` / `np.std` of the filter responses, **4.5 % in `cv2.getGaborKernel`** (the kernel
  rebuilt for every tile), 1 % in `_to_uint8`. Building the kernels once (E1c) therefore saves at most about 5 % of the Gabor time.
  Instrumentation makes cheap lines look more expensive, so the true saving is smaller still.

**Limits:**

* A line that calls into C (`filter2D`, `local_binary_pattern`) is a single row. line_profiler cannot see inside it. py-spy `--native` or VTune can.
* Instrumentation overhead is larger for functions with many short lines, so the *ranking* of descriptors can differ from
  `descriptor_benchmark.py` (5.3), which uses plain timers (23 Nov: LBP 28 %, HSV 18 %, resize 15 %, HOG 14 %, Gabor 12 %).
  Use the micro-benchmark for the shares and line_profiler for the line inside a function.
* To profile other functions, add them to the tuple passed to `profiler.add_function` in `tools/profiling/profile_lines.py`.

## 5b.6 py-spy: flame graphs, from one command to the whole pipeline

### Single commands

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name aug_extract25 -OutDir "$S\03_pyspy" -CliArgs "extract --augmented --img 25"
.\tools\profiling\profile_pyspy.ps1 -Name aug_train500  -OutDir "$S\03_pyspy" -CliArgs "train --augmented --img 500"
```

Under a minute and about 5–8 min. Each writes `<name>.pyspy.svg`. Open it in a browser (double-click). Click a box to zoom in, use the
search button (top right) to highlight a function, for example `filter2D` or `RFE`.

### End to end: the whole pipeline (`run-all`)

`run-all` runs `extract` → `label` → `train` → `predict` → `mark`. With `--augmented --img N` it writes only to the folders of that size
(`data/processed/augmented_N`, `artifacts/augmented_N`, `results/augmented_N`), so the baseline outputs are never touched and no output
overrides are needed. Its `run.json` is labelled `profiler = py-spy`, so it never mixes with the unprofiled runs in `final/RESULTS.md`.
It does rewrite the outputs of the unprofiled reference run of the same size. They come out identical, because the pipeline is deterministic.

Run the small size first. It checks the command in about 4 minutes, before you spend 20 minutes on the larger run:

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name aug_e2e100 -OutDir "$S\03_pyspy" -CliArgs "run-all --augmented --img 100"
.\tools\profiling\profile_pyspy.ps1 -Name aug_e2e500 -OutDir "$S\03_pyspy" -CliArgs "run-all --augmented --img 500"
```

The unprofiled `--img 500` reference run gives the time to expect: py-spy adds 1–5 %. Leave the machine alone meanwhile, and
**do not run two profiles at the same time** (for example py-spy here and a VTune collection in another window). They compete for the
cores, the caches and the turbo budget, and both profiles are then distorted.

For orientation, here is the 26 Nov `e2e_smoke` graph (60 + 6 original photos). The main process splits into `run_extract` 35 % (`tile_feature_vector` 25 %, `write_table` 6 %),
`run_label` 5 %, `run_train` 4.5 % (RFE 3 %), `run_predict` 1.4 % and `run_mark` 0.3 %. The 12 CV worker processes hold 45 % of the samples,
and most of the rest is start-up (imports). At larger sizes RFE and the CSV passes grow much more than at small sizes, so use `aug_e2e500` for the memo.
To see the growth itself, add `aug_e2e1000` (`run-all --augmented --img 1000`, about 40–55 min with py-spy) after an unprofiled run of that size.

Optional, for a **timeline**: a flame graph merges all samples, so it cannot show *when* something ran. Add `-Format speedscope`
(with a new `-Name`, for example `aug_e2e500_timeline`) to write a `.json` file instead. Open it at <https://www.speedscope.app>
(the file is read in the browser, not uploaded). Its *Time Order* view shows the stages one after the other, one tab per process.
It costs a second 20-minute run, so do it only if you want the timeline for a slide.

Then read the wall-time stage table of the profiled run next to the flame graph. It is in that run's `summary.md`:

```powershell
$RUN = Get-ChildItem "results\augmented_500\runs" -Directory | Sort-Object Name | Select-Object -Last 1
Get-Content "$($RUN.FullName)\summary.md"                          # dataset, profiler, stages with share and CPU/wall
& $PY tools/analysis/stage_breakdown.py "$($RUN.FullName)\run.json"  # the same table as plain text
```

### What to read in a flame graph

* **Width is CPU samples, not wall time.** Waiting (idle) stacks are left out, because the wrapper does not pass `--idle`. The samples of all
  processes are added up: 5 workers busy for 1 minute add 5 minutes of width. In the 23 Nov `train` graph the 12 loky workers hold
  61 % of the samples, more than RFE (32 %), although RFE takes far more wall time. Use `run.json` for wall-time shares and the flame graph for *where the CPU goes*.
* **The boxes nest by process.** Outermost is the venv launcher (100 %), inside it the real interpreter (the same command line), and inside that
  the Python stack and one box per worker process. Worker boxes show `...\Python313\python.exe -c "from joblib.externals.loky.backend.popen_loky_win32 import main"`.
  The two small `resource_tracker` boxes are loky's bookkeeping. Ignore them.
* **The x-axis is not time order.** Boxes are sorted alphabetically within each level. Only width matters.
* **In `aug_e2e500`,** search for the pipeline stages: `run_extract`, `run_label`, `run_train`, `run_predict`, `run_mark`. Below them:
  `extract_image_features` and the descriptors, `write_table` / `read_table` (pandas CSV), `RFE.fit`, the CV workers.

**Compare the flame graph with the stage table.** This is the most useful reading of the end-to-end run:

| In `run.json` | In the flame graph | Meaning |
|---|---|---|
| long stage, CPU/wall ≈ 1 | wide box in the main process | serial compute: parallelise (E2 for extraction, E3a for RFE) |
| long stage | narrow box | the process was *waiting*: disk, network or sleep. I/O-bound |
| short stage | wide, spread over worker boxes | already parallel. Check for oversubscription (E4) |
| `*.write` / `*.read` long, CPU/wall ≈ 0.95 | wide `to_csv` / `read_csv` boxes | CPU-bound text conversion, not disk: E1b |

The 22 Nov run of the original photos for orientation: `extract.train` 35 %, `train.selection` (RFE) 25 %, CSV write/read of the train tables about 18 %,
`extract.test` 7.5 %, `train.cv.SVC-RBF` 4 % (worker processes). The current shares of every dataset and size are in sections 2 and 3 of
`final/RESULTS.md`.

## 5b.7 Cross-check the tools

Before you write the memo, check that the tools agree on the main points:

| Claim | cProfile | py-spy | line_profiler / micro-benchmark |
|---|---|---|---|
| Extraction is dominated by LBP, HSV, HOG, Gabor | `aug_extract25_tottime.txt` | `aug_extract25.pyspy.svg`, under `tile_feature_vector` | `lines_extract.txt`, `descriptor_benchmark.md` |
| Writing the feature CSV is a large cost | `_save_chunk`, `astype` via `get_values_for_csv` | `write_table` box | – |
| RFE is the main serial cost of `train` | `_classes.py:_fit` under `_rfe.py:_fit` | `RFE.fit` in the main process | – |
| CV runs in worker processes | waiting time only (`time.sleep`, wrong attribution) | worker boxes | – |

Expect small differences in ranking. Instrumentation (cProfile, line_profiler) charges a fixed cost per call or per line, so functions
called very often look worse than they are: HOG's `_hog_normalize_block` had 112,640 calls for 20 images (23 Nov). Sampling (py-spy) does not
have that bias. A large disagreement means one of the tools is wrong for that row: the matplotlib row in 5b.4 is the example.

## 5b.8 Record

**The runs record themselves.** Every profiled command wrote `run.json` and `summary.md` to `results\augmented_<N>\runs\<run_id>\` and added a line to
`final\run_history.jsonl`. [`final/RESULTS.md`](../final/RESULTS.md) now lists them in section 4, *Profiled runs*, with each profiler's overhead against the unprofiled
reference run of the same workload, and in section 7, the history. Nothing needs to be copied by hand. To keep the records of this session next to the profiles anyway:

```powershell
New-Item -ItemType Directory -Force "$S\runs" | Out-Null
$T0 = (Get-Item $S).CreationTime
Get-ChildItem results\augmented_*\runs -Directory | Where-Object { $_.CreationTime -ge $T0 } | ForEach-Object { Copy-Item -Recurse $_.FullName "$S\runs\" }
```

* **Session folder:** `02_cprofile/` (`.prof` + two text reports per command), `03_pyspy/` (`.svg` flame graphs), `04_line_profiler/`
  (`lines_extract.txt`), `dataset_500.json`, `preflight.txt`, and `runs/` if you copied them.
* **Bottleneck memo (5.9):** one line per stage with the evidence, for example *"`extract.train` 35 % of wall: per-tile descriptors, LBP
  `local_binary_pattern` largest (cProfile, line_profiler); serial (py-spy: main process only)"*. Take the shares from the run's `summary.md`
  or section 3 of `final/RESULTS.md`.
* **Learnings:** write the conclusions in section 6 of `final/RESULTS.md`, between the `learnings` markers. That text is kept when the file is rebuilt after the next run.
* **Slides:** a screenshot of `aug_e2e500.pyspy.svg` with the five stages visible, one zoomed into `tile_feature_vector`, and the tables of `final/RESULTS.md`.
* **Results log:** add an entry to [RESULTS_LOG.md](RESULTS_LOG.md) with the date, the session folder and the machine state (the numbers are in `final/RESULTS.md`).
* **Clean up** when the memo is written: `Remove-Item -Recurse data\processed\augmented_25, data\processed\augmented_100` frees the small sizes.
  Keep `data\processed\augmented_500` (about 3.1 GB) as long as you still profile `train` at that size. Keep the session folder.

## 5b.9 Troubleshooting

| Symptom | Fix |
|---|---|
| `py-spy not found` from the wrapper | `.venv\Scripts` is not on the PATH in this window. Run the `$env:PATH = ...` line from 5b.3 |
| py-spy: *access denied* | run PowerShell as Administrator (not needed on the reference laptop) |
| py-spy ends with `Errors: N` | a few failed samples while processes start or exit (26 Nov: 3 of 38,710). Harmless |
| Flame graph shows almost nothing under the outer box | the child interpreter was not followed. The wrapper always passes `--subprocesses`. Do not call `py-spy record` without it |
| cProfile function times add up to more than the wall time, or an unlikely function is on top | wrong attribution of waiting time while workers run (5b.4). Check against py-spy |
| `snakeviz` keeps the window busy | it is a small web server. Press Ctrl+C after closing the browser tab |
| `line_profiler missing` | `& $PY -m pip install -r requirements-hpc.txt` |
| An `-o` override seems ignored, or the run fails on a path | a path with spaces in `-CliArgs`. The wrapper splits at spaces. Use a session path without spaces |
| `train --augmented --img 500` fails with `FileNotFoundError ... train_labeled.csv` | the features of that size do not exist yet. Run `cricket-detector run-all --augmented --img 500` (or `--stages extract,label`) first, with the same flags |
| `Configuration error: --augmented: Augmented image folder not found` | the augmented images are not in `data\raw\augmented\train` and `\test`. Move them there, or create them with `python tools/data/augment_dataset.py` |
| Disk full during `aug_e2e500` | it needs about 3.1 GB in `data\processed\augmented_500` (`--img 1000`: about 6.3 GB). Delete the folders of sizes you no longer use |
| A profiled run shows `profiler: none` in `final/RESULTS.md` | it was started without a wrapper. Add `--profiler <name>` to the `cricket-detector` command, or set `$env:CRICKET_PROFILER` in that window |
| Baseline `features_train.csv` changed | an `extract` ran without `--augmented`/`--img` and with the default config. Rerun `cricket-detector run-all --stages extract,label` and check with `check_run.py` |

## References

* [Python profilers: `cProfile` and `pstats`](https://docs.python.org/3/library/profile.html)
* [line_profiler](https://github.com/pyutils/line_profiler)
* [py-spy](https://github.com/benfred/py-spy) (options: `py-spy record --help`)
* [snakeviz](https://jiffyclub.github.io/snakeviz/), [speedscope](https://www.speedscope.app)

---
Next: [Step 5a: Intel VTune (optional)](05a_vtune.md) or [Step 6: HPC experiments and performance calculation](06_hpc_experiments_and_performance.md)
