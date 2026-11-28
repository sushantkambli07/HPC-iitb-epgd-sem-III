# Runbook: profiling `cricket-detector run-all`

This runbook explains how to profile the whole pipeline with one command, where the results go, and how to read
them for the report and the presentation.

Script: [`tools/profiling/profile_run_all.py`](../../tools/profiling/profile_run_all.py).
For background on why we profile this way, see [PROFILING_RESULTS.md](PROFILING_RESULTS.md) and
[HPC_OPTIMIZATION_PLAN.md](HPC_OPTIMIZATION_PLAN.md).

---

## 1. One-time setup

Run every command from the **repository root** in PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install -r requirements-hpc.txt          # py-spy, line_profiler, snakeviz
python tools/system/check_environment.py     # should report PASS for the profilers
```

| Requirement | Needed for | Check |
|---|---|---|
| Project venv active | everything | `python -c "import cricket_detector"` |
| py-spy | `pyspy` tool | `py-spy --version` |
| line_profiler | `lines` tool | `python -c "import line_profiler"` |
| AMD uProf (installed in `C:\Program Files\AMD\AMDuProf`) | `uprof` tool | `& "C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe" --version` |
| ~2 GB free disk per tool run (temporary `work/` folder) | full-data runs | |

If uProf is not installed, the `uprof` tool is skipped and the other tools still run.

## 2. Before every measured run (checklist)

These steps make the numbers repeatable. The script records most of them in its README, so the reader can check them.

- [ ] Laptop **plugged in** (the script records AC power).
- [ ] Windows power mode set to **Best performance**: Settings → System → Power & battery → Power mode.
  The script prints a note if the power plan is still "Balanced".
- [ ] Other heavy programs closed: browsers with many tabs, Teams, OneDrive sync, antivirus scans.
- [ ] You know **which dataset** the config points to (see §3). The script prints the image counts at the start.
- [ ] Code state: commit or note your changes. The README records the git commit and the number of modified files.

## 3. Which dataset will be used?

The pipeline reads `paths.train_images`, `paths.annotations` and `paths.test_images` from the config.

| Dataset | Images (train / test) | One plain `run-all` on this laptop | How to select it |
|---|---|---|---|
| Original | 326 / 64 | ≈ 510 s (8.5 min) | original `data/annotations/batch_*.csv` + `data/raw` |
| Augmented | 2,282 / 576 | ≈ 11,900 s (3.3 h), peak RSS ≈ 8 GB | `-c configs/experiments/augmented_baseline.yaml`, or augmented files copied into `data/` |

> **Check your working copy.** If `data/annotations/` contains only `augmented.csv`, the **default** config
> uses the augmented data. `git restore data/annotations` brings back the original annotation files.
> Never put results from the two datasets in the same before/after table. Their F1 scores are not comparable
> either (0.9003 on the original data, 0.971 on the augmented data, which is optimistic because copies of one photo can land on both sides of the hold-out split).

## 4. Choosing the tools

Each tool runs `run-all` **once, by itself**. Profilers are never stacked, because each one distorts the others.

| Tool | What it answers | Overhead | Time on top of one plain run |
|---|---|---|---|
| `monitor` | Where does the time go per stage? Are all cores busy? How much memory? | ≈ 0 % | 1 × run |
| `pyspy` | Which functions are hot, including worker processes? | low (≈ 5 %) | ≈ 1.05 × run |
| `cprofile` | Exact call counts per function (main process only) | high | ≈ 1.5–3 × run |
| `uprof` | Is the code compute-bound or memory-bound? (IPC, L1 misses, branch misses) | low | ≈ 1.1 × run |
| `lines` | Which lines inside the descriptors are hot? | high, but on a few images only | seconds to minutes |

Default: `monitor,pyspy,lines`. `--tools all` runs all five.

**Rough total time**

| Dataset | Default tools | `--tools all` |
|---|---|---|
| Original (full) | ≈ 20 min | ≈ 50 min |
| Augmented (full) | ≈ 7 h | ≈ 15 h or more |
| Any data, `--train-subset 40 --test-subset 10` | ≈ 2–3 min | ≈ 5–8 min |

## 5. Recipes

**Is it still running?** While a tool runs, the bottom line of the console shows a live status:

```
⠼ 00:41:07 | tool 1/3 monitor | train.selection 00:23:12
⠸ 00:00:41 | tool 1/3 monitor | extract.train 00:00:39 [########----------------] 112/326 images  2.9/s  ETA 01:15
```

- The spinner keeps moving while the run is alive. If it stops for minutes, the process is hung.
- The first clock is the time since this tool started.
- Next come the tool number and the current pipeline stage with its own clock.
- During feature extraction there is also a bar with a counter, the rate and an ETA.

Stages such as RFE (`train.selection`) log nothing for a long time, and that is normal; the stage clock keeps counting.

The line is not written to `console.log` and does not affect any timing. When the output goes to a file instead of a
terminal, a `... still running: …` line is printed once a minute instead. `cricket-detector` itself shows the same line
when run directly in a terminal. To switch it off, use `--no-progress` or set `CRICKET_NO_PROGRESS=1`.

### 5.1 Quick check (run this first)
Confirms that every tool works on this machine, and gives a first picture in a few minutes.

```powershell
python tools/profiling/profile_run_all.py --name quick --tools all --train-subset 40 --test-subset 10
```

### 5.2 Baseline profile ("before")
The full dataset with low-overhead tools gives the stage times to quote. A subset run with all tools gives the
function-level and hardware detail.

```powershell
python tools/profiling/profile_run_all.py --name before_full
python tools/profiling/profile_run_all.py --name before_detail --tools all --train-subset 80 --test-subset 16
```

### 5.3 After an optimisation ("after")
Use the **same dataset, subset and tools** as the "before" run. Change only the config or code under test.
`configs/hpc.yaml` switches on every implemented optimisation. To profile one item at a time, use the baseline plus
`-o` overrides as in §5.5. [HPC_CONCEPTS_IN_CODE.md](HPC_CONCEPTS_IN_CODE.md) §3 lists which number should change for
each item. Check correctness with `tools/analysis/check_gate.py`.

```powershell
python tools/profiling/profile_run_all.py --name after_full   -c configs/hpc.yaml
python tools/profiling/profile_run_all.py --name after_detail -c configs/hpc.yaml --tools all --train-subset 80 --test-subset 16
```

Then build the per-stage before/after table and chart:

```powershell
python tools/analysis/stage_breakdown.py `
    results/profiles/runall/before_full/1_monitor/run.json `
    results/profiles/runall/after_full/1_monitor/run.json --plot --out results/analysis/before_after
```

### 5.4 Augmented dataset

```powershell
python tools/profiling/profile_run_all.py --name aug_full -c configs/experiments/augmented_baseline.yaml --tools monitor
```

### 5.5 Testing a single setting
`-o` is passed to every run, exactly as with `cricket-detector`:

```powershell
python tools/profiling/profile_run_all.py --name rfe_par --tools monitor,pyspy -o training.feature_selection.rfe_n_jobs=-1
```

### 5.6 Rebuild the summary only
If you change the summary code or delete a file by mistake, regenerate `README.md` without running anything again:

```powershell
python tools/profiling/profile_run_all.py --rebuild results/profiles/runall/before_full
```

### All options

| Option | Default | Meaning |
|---|---|---|
| `--name` | timestamp | output folder name; must not already exist |
| `-c`, `--config` | CLI default (`configs/default.yaml`) | pipeline config |
| `-o KEY=VALUE` | – | config override, repeatable |
| `--tools` | `monitor,pyspy,lines` | comma list, or `all` |
| `--train-subset N` / `--test-subset N` | all images | use only the first N images |
| `--rate` | 50 | py-spy samples per second |
| `--line-images` | 10 | images for line_profiler |
| `--keep-work` | off | keep the `work/` folder (features, model) |
| `--out` | `results/profiles/runall` | parent folder |
| `--rebuild FOLDER` | – | only regenerate the README |

## 6. What you get

```
results/profiles/runall/<name>/
├── README.md              ← open this first: the summary to present
├── meta.json              set-up, machine, dataset, exit code and time of every tool
├── 1_monitor/
│   ├── run.json           stage timers (the numbers to quote)
│   ├── stage_breakdown.png  bar chart of stage times          → slide
│   ├── stage_breakdown.md
│   ├── timeline.png       per-core CPU, cores busy, RSS over time → slide
│   ├── samples.csv, summary.json, console.log
├── 2_pyspy/
│   ├── runall.pyspy.json  flame graph: open at https://www.speedscope.app
│   ├── top_functions.md   self / inclusive share per function
│   └── run.json, console.log
├── 3_cprofile/
│   ├── runall.prof        open with: snakeviz results/profiles/runall/<name>/3_cprofile/runall.prof
│   ├── runall_tottime.txt, runall_cumulative.txt, top_functions.md
│   └── run.json, console.log
├── 4_uprof/
│   ├── report.csv         IPC, L1D miss %, branch mispredict % per module and function
│   ├── session/           open in the AMD uProf GUI
│   └── run.json, console.log, report.log
└── 5_lines/
    └── lines_extract.txt  per-line time of each descriptor
```

`results/` is git-ignored. To share a result, copy the PNGs and the `README.md` into the report folder.

## 7. How to read the results

| Question | Where to look | How to interpret it |
|---|---|---|
| Which stage should we optimise first? | README §1, "By group" | The biggest share `f` is the priority. The **Amdahl ceiling** `1/(1−f)` is the best end-to-end speed-up from that group alone. |
| Is a stage using several cores? | README §1, `CPU/wall` | ≈ 1: one core, so a candidate for parallelism. > 1: native multithreading. < 1: waiting on I/O, or work done in child processes that the timer cannot see. |
| Is the machine idle most of the time? | `timeline.png`, README §2 "mean cores busy" | One bright row in the heat map means serial work. Mean cores busy ≪ 12 means headroom for parallelism. |
| Which functions cost the time? | README §3 (py-spy) | **Self** shows where the CPU actually is. **Inclusive** shows which call tree is responsible. Use speedscope's *Left Heavy* view for a slide. |
| Is the cost many small calls? | README §4 (cProfile) | A large call count with a small time per call means Python overhead. Batch or vectorise the work. |
| Compute-bound or memory-bound? | `4_uprof/report.csv` | High IPC (> 2) with few L1 misses means compute-bound: add cores. A low IPC with many misses means memory-bound: improve locality or the data type, because more cores will not help. |
| Which line inside a descriptor? | `5_lines/lines_extract.txt` | `% Time` column per line. |
| Did the optimisation change results? | README §1, hold-out F1 | Must stay within ±0.01 of the "before" run on the same dataset. |

## 8. Using it in the presentation and report

Suggested slide order:

1. **Set-up.** Machine, dataset and power mode, from the README "Set-up" table.
2. **Where the time goes.** `stage_breakdown.png` plus the "By group" table with the Amdahl ceilings.
3. **The machine is mostly idle.** `timeline.png` from the "before" run (one busy core during RFE and CSV I/O).
4. **Why.** Speedscope flame graph (left-heavy), plus one line from uProf (IPC / L1 miss) for compute versus memory.
5. **After.** The `stage_breakdown.py` before/after chart (§5.3) and the "after" `timeline.png` showing all cores busy.

Rules for honest numbers:
- **Quote times only from `1_monitor`.** py-spy, cProfile and uProf timings include profiler overhead.
- **Treat profiles as single runs.** For the official speed-up table use repeated plain runs (1 warm-up + 3 repeats,
  report the median) with `tools/benchmarking/run_benchmark.py`.
- **Compare like with like:** same dataset, subset, tools, power mode and machine.

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `cricket_detector is not importable` | venv not active | `.\.venv\Scripts\Activate.ps1` |
| `… already exists; pick another --name` | folder from an earlier run | choose a new `--name`, or delete the old folder |
| `AnnotationError: … annotated twice` | the same image is in two CSVs in `data/annotations/` (e.g. `augmented.csv` and `batch_*.csv`) | keep exactly one set of annotation files |
| uProf row says `skipped: AMDuProfCLI not found` | uProf not installed in the default path | install it, or add its `bin` folder to `PATH` |
| uProf report has only `ntdll` samples | the venv launcher was profiled instead of Python | already handled by the script (base interpreter + `__PYVENV_LAUNCHER__`); make sure you run the script with the venv's `python` |
| py-spy "access denied" | Windows permissions | run the terminal as Administrator |
| Run very slow, disk busy, memory near 15 GB | augmented data with all tools | use `--train-subset`, or only `--tools monitor` for the full data |
| You stopped it with Ctrl+C | – | the script still writes `meta.json` and `README.md` for the finished tools; `work/` is cleaned up |
| A tool shows a non-zero exit code | the pipeline failed in that run | read `<tool folder>/console.log` |
