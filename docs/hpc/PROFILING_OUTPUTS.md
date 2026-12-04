# Profiling outputs: what was produced, where it is, and how to use it

A catalogue of everything the baseline profiling (3–4 Dec 2026) produced for the cricket detector:
each file, what it shows, what it helps you understand, and where it is used (report, slides, viva).
How the measurements were made is in [PROFILING_PLAN.md](PROFILING_PLAN.md). The numbers behind
them are summarised in its §16.1.

> **Two kinds of output**
> - **Committed to git**: `docs/submission/` (deck + figures), the tools, and the raw measurements in
>   `results/profiling/`, `results/timings/`, `results/benchmarks/` and `results/system/` (about 19 MB).
> - **Local only**: the AMD uProf session databases in `results/profiling/D/uprof_*/` (917 MB; three
>   files are over GitHub's 100 MB limit). Only each session's `report.csv` is in git. They are needed
>   only to open a session in the uProf GUI; share them separately (e.g. Google Drive).
>   The per-run folders `results/runs/`, `results/w1/` … also stay local; `step_log.csv` holds their stages.

---

## 1. Start here (the five things to open first)

| # | Open | Why |
|---|------|-----|
| 1 | [docs/submission/Group03_HPC_Profiling.pptx](../submission/Group03_HPC_Profiling.pptx) | The presentation: 10 main slides + 27 backup slides, numbers filled in from the measurements |
| 2 | [docs/submission/figures/](../submission/figures/) | Every chart and screenshot as PNG, ready for the report |
| 3 | [PROFILING_PLAN.md §16.1](PROFILING_PLAN.md) | The results in one page (times, shares, Amdahl limit, roofline, uProf findings) |
| 4 | `results/timings/step_log.csv` | Time of every stage of every run, in one table (open in Excel) |
| 5 | `results/profiling/D/uprof_modules.md` | AMD uProf hardware counters per library, as a table you can paste into the report |

**The story the outputs tell, in one paragraph.** On the full data (2,282 training images) the
baseline takes 139.5 min and uses on average 1.8 of 12 logical CPUs. The time splits into model
cross-validation and fits (39 %), feature selection with RFE (23 %), feature extraction (16 %) and CSV
text I/O (13 %). The machine is mostly idle, and the busy code is far below both roofs of the roofline:
extraction runs at 4 % of the 1-thread compute roof and 3 % of DRAM bandwidth. So the problem is
serial Python and serial library calls, not the hardware. The parallel part f = 0.86 gives an Amdahl
limit of 7.1×.

---

## 2. Folder map

```
docs/
  hpc/PROFILING_PLAN.md            the plan, the method, and the results (§16)
  hpc/PROFILING_OUTPUTS.md         this file
  submission/
    Group03_HPC_Profiling.pptx     the deck (tools/report/build_pptx.py)
    figures/C*.png                 charts C1–C16 (tools/analysis/make_charts.py, uprof_charts.py)
    figures/uprof_*.png            AMD uProf GUI and PCM report screenshots
    figures/profiler_*.png         snakeviz and speedscope screenshots
results/                           (profiling/, timings/, benchmarks/, system/ are in git)
  timings/step_log.csv             every stage of every run (the step log)
  runs/<run_id>/                   one folder per W3 run: run.json, run.log, steps.csv
  w1/ w2/ w2scale/ ...             the same for the smaller workloads (runs/<run_id>/ inside)
  system/                          machine description (CPU, caches, RAM, OS, library versions)
  benchmarks/benchmarks.csv        repeats and sweeps (baseline repeats, thread sweep, size sweep)
  charts/                          the same charts as docs/submission/figures (working copy)
  profiling/
    suite_log.csv                  how long each profiling step took, and its exit code
    A/                             machine roofs and power plan
    B/w2/                          resource monitor on the 326-image run
    C/                             py-spy, cProfile, line_profiler, memory, descriptor benchmark
    D/                             AMD uProf CLI sessions + report.csv + per-library table
    F/w3/                          resource monitor on the full 2,282-image run
    pcm/                           AMD uProf PCM counters (time series + per-stage join + HTML report)
```

Workloads used throughout: **W1** = 40 train + 10 test images (heavy profilers), **W2** = 326 + 64
(timed baseline, sweeps, counters), **W3** = 2,282 + 576 augmented images (the full run).

---

## 3. The deck, slide by slide

| Slide | Title | Figure | What to say |
|------:|-------|--------|-------------|
| 1 | Title | – | Goal: measure where the time goes and why, before changing code |
| 2 | Problem and machine | – | Pipeline, data size, AMD Ryzen AI 5 340 (Zen 5), measured roofs, profilers used |
| 3 | The baseline run | C3_timeline_W3 | 139.5 min, F1 0.971; which stage runs when |
| 4 | Where the time goes | C2_groups_amdahl | Stage groups and the Amdahl ceiling of each |
| 5 | Is the machine busy? | C4_cores_W3 | 1.8 of 12 CPUs on average; one core busy for long periods |
| 6 | Bound analysis: roofline | C10_roofline | Far below both roofs → overhead, not memory |
| 7 | Inside the CPU: AMD uProf per library | C12_uprof_modules | Interpreter and NumPy take the most CPU; sklearn tree sort has low IPC and 11 % mispredicts |
| 8 | How the stages grow with the data | C15_size_scaling | SVC cross-validation grows fastest (slope 1.7–1.8) → bottleneck at full size |
| 9 | Scaling the feature selection | C13_strong_scaling | RFE: 4.75× on 12 threads, a library setting only |
| 10 | Lessons and next steps | – | Optimisation order and how to re-measure |
| 11–20 | Backup charts | C1, C5, C7, C8, C9, C11, C12b, C12c, C14, C16 | For questions in the viva |
| 21–31 | Backup: AMD uProf GUI | uprof_*.png | Proof the numbers come from uProf; call graph and stage windows |
| 32–34 | Backup: PCM HTML report | uprof_pcm_html_*.png | Counters over the whole W2 run |
| 35–37 | Backup: snakeviz, speedscope | profiler_*.png | Python-level view of the same hot spots |

Rebuild after any new result: `python tools/report/build_pptx.py --main-run W3`.

---

## 4. Charts (`docs/submission/figures/C*.png`)

Made by `python tools/analysis/make_charts.py` and `python tools/analysis/uprof_charts.py` (both re-runnable,
Phase G of the suite). Each chart is drawn from files in `results/`, listed in the "Source" column.

| Chart | What it shows | What it helps you understand | Source | Use it in |
|-------|---------------|------------------------------|--------|-----------|
| **C1** stage times | The 14 longest stages of W2 and W3, in seconds | Which individual step is slow | step_log.csv | Backup, report §results |
| **C2** groups + Amdahl | Share of run time per stage group, and 1/(1−f) for each | Where optimisation pays off most, and its upper limit | step_log.csv | Slide 4 |
| **C3** timeline (W2, W3) | Stages laid out over time with CPU use | The order of the stages and which ones run long | step log + monitor | Slide 3 |
| **C4** per-core heatmap (W2, W3) | Utilisation of each of the 12 logical CPUs over time | That the machine is mostly idle; one busy core in RFE and CSV writing | resource monitor `samples.csv` | Slide 5 |
| **C5** memory + disk (W2, W3) | Memory (RSS) and disk read/write rate over time | Peak memory (3.1 GB W2, 8.0 GB W3); CSV writes at ≤ 39 MB/s while the disk can do 792 MB/s → text formatting, not the disk | resource monitor | Backup |
| **C7** hot functions | Functions with most self time (py-spy + cProfile) | Which Python functions burn the time | `C/w2.pyspy.json`, `C/w1_runall.prof` | Backup |
| **C8** descriptor cost | Time per image of each of the 7 feature descriptors | Which descriptor to optimise first (LBP, HOG, …) | `C/descriptor_benchmark.csv` | Backup |
| **C9** Amdahl / Gustafson | Speed-up limits for the measured parallel fraction f = 0.86 | Why 12 cores can give at most ~7× | step log | Backup |
| **C10** roofline | Measured roofs (L2, L3, DRAM, compute) with one point per stage | Each stage is far below both roofs: not memory-bound, not compute-bound | `A/machine_roofs.json`, `pcm/w2/stage_counters.csv` | Slide 6 |
| **C11** top-down per stage | Pipeline slots: retiring, front-end, bad speculation, back-end, per stage | Extraction is front-end bound (interpreter overhead) | `pcm/w2/stage_counters.csv` | Backup |
| **C12** uProf per library | CPU time, IPC, % branches mispredicted, % L1D misses per library | Interpreter + NumPy take most time; sklearn tree sort: IPC 1.15, 11 % mispredicts; native image code is efficient (IPC 4–5) | `D/uprof_*/report.csv` | Slide 7 |
| **C12b** uProf top-down per library | Pipeline slots per library | sklearn sort loses 38 % of slots to bad speculation | `D/uprof_pipeline_util/report.csv` | Backup |
| **C12c** L1 refill sources | Where L1 data-cache misses are served from (L2, L3, DRAM) per library | Misses are absorbed by L2/L3; almost nothing from DRAM | `D/uprof_data_access/report.csv` | Backup |
| **C13** strong scaling | RFE time and speed-up on 1, 2, 4, 8, 12 threads | 1.80×, 2.90×, 3.22×, 4.75×: helps, but far from linear | `benchmarks.csv` (E3a) | Slide 9 |
| **C14** Karp–Flatt + USL | Serial fraction e(p) per thread count and a USL fit | The loss is contention (σ = 0.16), not coherency (κ ≈ 0) | `benchmarks.csv` (E3a) | Backup |
| **C15** growth with data | Log–log time per stage from 40 to 2,282 images | Stages with slope > 1 (CV + fits 1.71, inference 1.81) dominate at full size | step log (E0-scale + W3) | Slide 8 |
| **C16** noise | Spread of repeated runs | How much a single timing can be trusted (W2 spread 22 %) | `benchmarks.csv` (B0-W2) | Backup |

C6 (flame graph) is covered by the speedscope and uProf flame-graph screenshots. C17 (before/after)
needs the optimised run and is not made yet.

---

## 5. Screenshots (`docs/submission/figures/uprof_*.png`, `profiler_*.png`)

| File | Tool / session | What it shows | What it helps you understand |
|------|----------------|---------------|------------------------------|
| `uprof_assess_function_hotspot.png` | uProf GUI, `D/uprof_assess` | Functions with IPC, CPI, mispredicts | Hardware efficiency per function (U1) |
| `uprof_hotspots_function_hotspot.png` | uProf GUI, `D/uprof_hotspots` | Functions by CPU time | Where CPU time goes in native code (U2) |
| `uprof_hotspots_callgraph_callgraph.png` | uProf GUI, `D/uprof_hotspots_callgraph` | Callers and callees of the hot sklearn sort | The sort is called only by the tree partitioner → RFE / forest building (U3) |
| `uprof_hotspots_callgraph_flamegraph.png` | same | Flame graph of the whole run | The interpreter frames under everything (U3) |
| `uprof_hotspots_timeline_1_feature_extraction.png` | uProf GUI, `D/uprof_hotspots`, 2–25 s | Thread concurrency + hot functions during extraction | OpenCV, scikit-image LBP and SciPy dominate; a little parallelism (U4) |
| `uprof_hotspots_timeline_2_csv_write.png` | same, 25–32 s | CSV writing | Only interpreter + NumPy on one thread: text formatting (U4) |
| `uprof_hotspots_timeline_3_rfe.png` | same, 48–67 s | Feature selection | One thread, almost all in sklearn tree sort (U4) |
| `uprof_hotspots_timeline_4_random_forest_cv.png` | same, 67–69 s | Random-forest cross-validation | Nearly empty: the CV workers are separate processes (joblib), not sampled (U4) |
| `uprof_data_access_function_hotspot.png` | uProf GUI, `D/uprof_data_access` | L1 / DTLB miss metrics per function | Memory behaviour is good (U5) |
| `uprof_pipeline_util_function_hotspot.png` | uProf GUI, `D/uprof_pipeline_util` | Top-down slots per function | Front-end and bad-speculation losses (U6) |
| `uprof_branch_function_hotspot.png` | uProf GUI, `D/uprof_branch` | Branch mispredicts per function | sklearn sort mispredicts ~11 % of branches (U7) |
| `uprof_pcm_html_1_bottlenecks.png` | PCM HTML report, W2 | Sunburst of pipeline slots for the whole run | Overall: front-end and back-end memory losses (U8) |
| `uprof_pcm_html_2_cpu_freq_ipc.png` | same | CPU utilisation, clock frequency, IPC over the W2 run | Low utilisation; clock drops 4.2 → 3.3 GHz during the multi-core CV burst; IPC changes per stage (U8) |
| `uprof_pcm_html_3_pipeline.png` | same | Top-down slots over time | How the bottleneck changes from stage to stage (U8) |
| `profiler_snakeviz_w1_extract.png` | snakeviz, `C/w1_runall.prof` | Icicle chart of the extraction stage | Extraction 23.6 s vs CSV writing 12.5 s; `to_csv` → `_save_chunk` |
| `profiler_speedscope_w2_1_time_order.png` | speedscope, `C/w2.pyspy.json` | Python call stacks over time (main process) | The stage order at Python level |
| `profiler_speedscope_w2_2_left_heavy.png` | same, "Left Heavy" | Call stacks merged by total time | RFE fits trees through `Parallel._get_sequential_output` → `BaseDecisionTree._fit`: **sequential**, the cause of the single busy core |

---

## 6. Raw measurements (`results/`)

### 6.1 Timings and runs

| File | What it contains | How to use it |
|------|------------------|---------------|
| `results/timings/step_log.csv` | One row per stage per run: run_id, workload, git commit, start/end time, wall s, CPU s, CPU/wall, memory, items/s | Open in Excel; filter by `workload` (W1/W2/W3) and `stage`. `cpu_util` ≈ 1 means one core busy. The `TOTAL` row is the whole run |
| `results/runs/<run_id>/` (W3), `results/w2/runs/…`, `results/w1/runs/…` | `run.json` (config, metrics, F1), `run.log` (console log with progress), `steps.csv` (that run's stages) | The full W3 run is `results/runs/20261203-191924-run-all-1a8a1f` |
| `results/benchmarks/benchmarks.csv` | Every repeat of the experiments B0-W2 (baseline repeats), E3a (RFE threads 1–12), E0-scale (40–326 images) | Source of C13–C16. Group by `experiment` and `params`, use the median |
| `results/profiling/suite_log.csv` | Each profiling step: phase, start, end, seconds, exit code | Shows the effort (262 min suite) and that every step finished (exit 0) |
| `results/profiling/suite_console*.log` | Full console output of the suite | For debugging a step |

### 6.2 Machine (Phase A)

| File | What it contains | How to use it |
|------|------------------|---------------|
| `results/system/system_info.md` (+ `.json`) | CPU model, cores/threads, cache sizes, RAM, OS, Python and library versions | The "machine" slide and the report's experimental setup |
| `results/profiling/A/machine_roofs.json` | Measured bandwidth (L2 ~214, L3 ~116, DRAM ~38 GB/s) and compute (63 GFLOP/s 1 thread, 192 all) | The roofs in C10; quote them in the bound analysis |
| `results/profiling/A/power_plan.txt` | Windows power plan during the runs (Balanced) | State it in the report: affects clock speed |

### 6.3 Resource monitor (Phase B, F)

| File | What it contains | How to use it |
|------|------------------|---------------|
| `results/profiling/B/w2/samples.csv`, `F/w3/samples.csv` | Every 1–2 s: per-core CPU %, process-tree CPU, memory, disk read/write MB/s | Source of C3–C5. Plot any column against `epoch`; line it up with stage times from `steps.csv` |
| `…/summary.json` | Mean CPUs busy, peak memory, peak disk rates | The headline numbers on slide 5 |
| `…/timeline.png` | Quick-look plot made by the monitor | Sanity check |

### 6.4 Python profilers (Phase C)

| File | Tool | What it helps you understand | How to open |
|------|------|------------------------------|-------------|
| `C/w2.pyspy.json` | py-spy (sampling, all processes) | Which Python functions run, over time, in every process | Drag into https://www.speedscope.app (runs in the browser; the file is not uploaded) or see §8 |
| `C/w1_runall.prof` | cProfile (deterministic) | Exact call counts and cumulative time per function | `snakeviz results/profiling/C/w1_runall.prof` |
| `C/w1_runall_cumulative.txt`, `_tottime.txt` | cProfile as text | Top functions by cumulative / own time | Any text editor; paste into the report appendix |
| `C/lines_extract.txt` | line_profiler | Time per source line inside the descriptor functions | Shows which lines of `descriptors.py` are expensive |
| `C/w1_runall_memory.txt` | tracemalloc | Where memory is allocated | Explains peak memory |
| `C/descriptor_benchmark.csv` / `.md` | own micro-benchmark | ms per image for each of the 7 descriptors | Source of C8; ranks descriptors for optimisation |

### 6.5 AMD uProf (Phase D)

| File | What it contains | How to use it |
|------|------------------|---------------|
| `D/uprof_assess/`, `uprof_hotspots/`, `uprof_pipeline_util/`, `uprof_data_access/`, `uprof_branch/` | uProf CLI sessions on W1 (hardware counters) | Open in the uProf GUI: File → Import Session → pick the folder |
| `D/uprof_hotspots_callgraph/` | Hotspots with call stacks (`-g`) | The only session with a call graph and flame graph |
| `D/uprof_*/report.csv` | Text report of each session: 10 hottest functions, modules, threads with all metrics | Read in Excel, or let `uprof_charts.py` chart it |
| `D/uprof_modules.csv` / `.md` | Merged per-library table: CPU s, IPC, mispredicts, L1D misses, top-down, DRAM refills | Paste the `.md` table into the report |

### 6.6 AMD uProf PCM counters (Phase D, F)

| File | What it contains | How to use it |
|------|------------------|---------------|
| `pcm/w2/pcm-timeseries.csv` | System-wide counters every ~1.1 s for the whole W2 run: GFLOP/s, IPC, clock, top-down slots, DRAM GB/s | Raw counters over time |
| `pcm/w2/stage_counters.csv` / `.md` | The counters averaged per pipeline stage (joined by time with `steps.csv`) | The roofline points (C10) and C11; the `.md` is report-ready |
| `pcm/w2_session/report.html` | AMD's own interactive PCM report of the W2 run | Open in a browser; good for a live demo |
| `pcm/w3/…` | The same for W3, but PCM kept only the last 25 min (18 % coverage) | Use W2 for the roofline; W3 only for the late stages |

---

## 7. Collect everything in one zip

The measurements are in git, but a single zip is handy for the submission or for anyone without
the repository. Run this from the repository root (PowerShell). It leaves out the 917 MB of uProf
session binaries and keeps their `report.csv`.

```powershell
$out = "Group03_profiling_outputs"
Remove-Item -Recurse -Force $out, "$out.zip" -ErrorAction SilentlyContinue
New-Item -ItemType Directory "$out\profiling\D" -Force | Out-Null
Copy-Item -Recurse docs\submission "$out\submission"
Copy-Item docs\hpc\PROFILING_PLAN.md, docs\hpc\PROFILING_OUTPUTS.md $out
foreach ($d in "timings", "benchmarks", "system") { Copy-Item -Recurse "results\$d" "$out\$d" }
# everything in results\profiling except the uProf session binaries in D
Get-ChildItem results\profiling | Where-Object { $_.Name -ne "D" } | Copy-Item -Destination "$out\profiling" -Recurse
Copy-Item results\profiling\D\uprof_modules.* "$out\profiling\D\"
Get-ChildItem results\profiling\D -Directory -Filter "uprof_*" | ForEach-Object {
    New-Item -ItemType Directory "$out\profiling\D\$($_.Name)" -Force | Out-Null
    Copy-Item "$($_.FullName)\report.csv" "$out\profiling\D\$($_.Name)\" }
Copy-Item -Recurse results\runs "$out\runs_W3"
Compress-Archive -Path $out -DestinationPath "$out.zip" -Force
```

The zip is about 13 MB (checked on 4 Dec 2026). Do not commit it: `Group03_profiling_outputs*` holds the
raw data, which is meant to stay out of git. To open the uProf sessions in the GUI you still need the full
`results/profiling/D/` folders (copy them separately, about 0.9 GB).

---

## 8. Re-open or re-make an output

| To … | Run |
|------|-----|
| Re-draw charts C1–C16 | `python tools/analysis/make_charts.py` |
| Re-draw the uProf charts C12, C12b, C12c and the per-library table | `python tools/analysis/uprof_charts.py` |
| Rebuild the deck | `python tools/report/build_pptx.py --main-run W3` |
| See the cProfile interactively | `snakeviz results/profiling/C/w1_runall.prof` |
| See the py-spy profile interactively | open https://www.speedscope.app and drop `results/profiling/C/w2.pyspy.json` (choose the process with the most samples in the top drop-down) |
| See a uProf session | AMD uProf GUI → File → Import Session → `results/profiling/D/uprof_<config>` |
| See the PCM report | open `results/profiling/pcm/w2_session/report.html` in a browser |
| Re-take a page screenshot | `node tools/report/screenshot_page.mjs <url> <out.png> 1600 1000 [js]` |
| Re-run any profiling phase | `.\tools\profiling\profile_suite.ps1 -Phases B,C` (phases A–G, DU; see the script header for times) |

---

## 9. Not produced yet

| Item | Why | How |
|------|-----|-----|
| C17 before/after | Needs the optimised pipeline | `make_charts.py --before <baseline run_id> --after <optimised run_id>` |
| Task Manager screenshots | Skipped (C4 shows the same per-core picture from measured data) | Task Manager → Performance → CPU → Logical processors during a W2 run |
| Thread sweeps E3d/E4 (BLAS threads, nested parallelism) | Optional, +3 h | `profile_suite.ps1 -Phases E -WithThreadSweeps` |
