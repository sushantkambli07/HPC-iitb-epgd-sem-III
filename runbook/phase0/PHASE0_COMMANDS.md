# Phase 0: commands, step by step

Phase 0 of [HPC_TECHNIQUES_PLAN.md](HPC_TECHNIQUES_PLAN.md): **measure before changing anything**. Run the steps in
order, in **one PowerShell window**, from the repository root. Tick each box as you go.

| Part | What you get | Time |
|---|---|---|
| A. Prepare | machine in benchmark condition | 10 min |
| B. Baseline E0 (P0.1) | median time-to-solution, 1 warm-up + 3 repeats | **~70–80 min unattended** |
| C. Summarise E0 + Amdahl (P0.3) | stage table, spread, Amdahl ceilings | 10 min |
| D. Profiling (P0.2) | where the time goes: function, line, memory, cores | ~45–60 min |
| E. Write up | bottleneck memo + results log | 30 min |

---

## A. Prepare the machine

**A1. Laptop settings** (do these by hand):

- [ ] Plugged in, and stays plugged in until part D is finished
- [ ] *Settings → System → Power & battery → Power mode* = **Best performance**
- [ ] *Settings → System → Power & battery → Screen and sleep*: "when plugged in, put my device to sleep after" = **Never**
- [ ] Close VS Code, IntelliJ, Chrome, Edge, Teams/Zoom, Excel, and pause OneDrive sync

**A2. Open PowerShell and activate the environment**

```powershell
cd C:\Sushant\Repository\HPC-iitb-epgd-sem-III
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the script, first run `Set-ExecutionPolicy -Scope Process Bypass`.

**A3. Sanity checks**

```powershell
python tools/system/check_environment.py     # expect: 0 FAIL (a WARN for MS-MPI is fine)
cricket-detector verify-data                 # expect: Dataset matches the manifest
```

**A4. Benchmark-condition check**

```powershell
python runbook/scripts/preflight.py
```

- [ ] **No WARN lines.** If there is a WARN, fix what it names, for example plugging in or closing an app, then run it again.
  The INFO lines are fine.

**A5. Record the machine** (for the report's *Hardware Specifications* section)

```powershell
python tools/system/collect_system_info.py   # -> results\system\system_info.md
```

---

## B. Baseline E0 (P0.1)

**B1. See what will run** (prints the plan; runs nothing)

```powershell
python tools/benchmarking/run_benchmark.py --catalog E0 --dry-run
```

Expect 4 runs of `run-all`: 1 warm-up + 3 measured.

**B2. Run it**, then leave the laptop alone for about 70–80 minutes

```powershell
python tools/benchmarking/run_benchmark.py --catalog E0 --label "E0 plugged in, best performance, apps closed"
```

* Each run is a fresh `run-all`. The warm-up is saved but not used in the analysis.
* The results go to `results\benchmarks\benchmarks.csv`, with one row per stage plus a `TOTAL` row for each run.
* Do not type, browse or open apps while it runs. Anything you do changes the timings.

- [ ] B2 finished without an error

---

## C. Summarise E0 and compute the Amdahl ceilings (P0.3)

**C1. Median and spread of the total time**

```powershell
python runbook/scripts/perf_compare.py points --experiment E0 --stage TOTAL
```

- [ ] `spread_%` is **below 10 %**. If it is higher, something interfered. Rename the CSV so the noisy rows are not
  mixed in, then repeat A4 and B2:
  `Rename-Item results\benchmarks\benchmarks.csv benchmarks_E0_noisy.csv`

**C2. Medians of the big stages**

```powershell
python runbook/scripts/perf_compare.py points --experiment E0 --stage extract.train
python runbook/scripts/perf_compare.py points --experiment E0 --stage train.selection
python runbook/scripts/perf_compare.py points --experiment E0 --stage label.write
python runbook/scripts/perf_compare.py points --experiment E0 --stage extract.train.write
```

**C3. Pick the median run** (the one with the middle total time) and keep its path in `$run`

```powershell
$e0 = Import-Csv results\benchmarks\benchmarks.csv |
      Where-Object { $_.experiment -eq "E0" -and $_.stage -eq "TOTAL" -and $_.warmup -ne "True" -and $_.status -eq "success" } |
      Sort-Object { [double]$_.wall_s }
$e0 | Format-Table run_id, wall_s, f1_weighted
$run = "results\runs\$($e0[[int][math]::Floor($e0.Count / 2)].run_id)\run.json"
$run
```

`$run` only lasts while this PowerShell window is open. If you open a new window, run C3 again.

**C4. Stage breakdown and quality check of the median run**

```powershell
python tools/analysis/stage_breakdown.py $run --plot          # -> results\analysis\stage_breakdown.{md,png}
python runbook/scripts/check_run.py --run $run                # expect: F1 0.9014, [PASS], Result: OK
python runbook/scripts/check_run.py --run $run --save-reference   # stores the quality reference for later experiments
```

**C5. Amdahl ceilings: the best possible speedup before you change anything**

```powershell
# extraction only
python tools/analysis/amdahl_calculator.py --run $run --parallel extract.train,extract.test
# extraction + RFE
python tools/analysis/amdahl_calculator.py --run $run --parallel extract.train,extract.test,train.selection
```

Optional: the course's own script, using the parallel fraction f printed above (here, 0.65). It saves its plot in the
current folder, so run it from `results\analysis`:

```powershell
Push-Location results\analysis
python C:\Sushant\IITB-EPGD\Sem-III\HPC\week2\amdahl_gustafson.py --f 0.65    # -> amdahl_gustafson.png
Pop-Location
```

- [ ] Note both ceilings. The 21 Nov run gave 1.66× and 2.89×.

---

## D. Profiling (P0.2)

Profilers slow the program down, so **never report these times as benchmarks**. Stay plugged in.
The profiles run on the augmented images (`--augmented --img N`, [step 3.4](../03_run_pipeline.md#34-pick-the-dataset-and-size---default---augmented---img)).
Each size writes to its own folders (`data/processed/augmented_25`, `.../augmented_500`), so no command here touches the baseline files.
Every run, profiled or not, is recorded in [`final/RESULTS.md`](../../final/RESULTS.md) with its profiler label.

**D0. Reference runs without a profiler** (~20 min). They create the inputs of the `train` profiles and the reference times for the overhead.

```powershell
cricket-detector run-all --augmented --img 500     # 399 + 101 augmented images
cricket-detector extract --augmented --img 25      # 20 + 5
```

**D1. Cost of each descriptor per image** (~1 min). This uses plain timers, with no profiler overhead.

```powershell
python tools/profiling/descriptor_benchmark.py --images 4 --repeats 5 --augmented    # -> results\profiles\descriptor_benchmark.md
```

**D2. Which functions take the time: cProfile, an instrumentation profiler** (~1 min + ~7 min)

```powershell
python tools/profiling/profile_cprofile.py --name aug_extract25 -- extract --augmented --img 25
python tools/profiling/profile_cprofile.py --name aug_train500 -- train --augmented --img 500
snakeviz results/profiles/aug_extract25.prof     # opens in the browser; press Ctrl+C in PowerShell when you are done
```

Read `results\profiles\aug_train500_tottime.txt` and `aug_extract25_tottime.txt`: the top rows are the hotspots.

**D3. Whole-program view including worker processes: py-spy, a sampling profiler** (~8 min)

```powershell
.\tools\profiling\profile_pyspy.ps1 -Name aug_train500 -CliArgs "train --augmented --img 500"    # -> results\profiles\aug_train500.pyspy.svg
```

Open the `.svg` in a browser. The widest boxes are where the time goes.

**D4. Which lines inside the descriptors are slow: line_profiler** (~2 min)

```powershell
python tools/profiling/profile_lines.py --images 5 --augmented     # -> results\profiles\lines_extract.txt
```

**D5. Memory: where it is allocated and the peak** (~3 min)

```powershell
python tools/profiling/profile_memory.py --name aug_extract25 -- extract --augmented --img 25
cricket-detector extract --augmented --img 100
python tools/profiling/profile_memory.py --name aug_label100 -- label --augmented --img 100
```

**D6. Are the cores busy? CPU per core, threads and RAM over time** (~8 min)

```powershell
python tools/monitoring/resource_monitor.py --name aug_train500 -- python -m cricket_detector train --augmented --img 500
python tools/monitoring/resource_monitor.py --name aug_extract25 -- python -m cricket_detector extract --augmented --img 25
```

Open `results\monitoring\aug_train500\timeline.png`. During RFE, expect one core at 100 % and the rest idle.

**D7. Check the record.** Open `final/RESULTS.md`: section 4 lists every profiled run of D2–D6 with its overhead against D0, and
section 3 shows where the time goes. (The old step that restored the smoke folders is no longer needed.)

**D8 (optional): hardware counters with Intel VTune** (P0.4). VTune is a free download from Intel and must be installed first.

```powershell
vtune -collect hotspots -result-dir results\vtune\aug_extract25 -- .venv\Scripts\python.exe -m cricket_detector extract --augmented --img 25 --profiler vtune
```

Open the result in the VTune GUI.

---

## E. Write up

**E1. Bottleneck memo.** Create `docs/hpc/BOTTLENECK_MEMO.md` and fill this table from the files named in each column:

| Stage | Share of total (C4 `stage_breakdown.md`) | CPU/wall (C4) | Hot function / line (D2 `*_tottime.txt`, D3 `.svg`, D4 `lines_extract.txt`) | Busy cores (D6 `timeline.png`) | Bound: compute / memory / I/O | Planned fix |
|---|---:|---:|---|---|---|---|
| `extract.train` + `extract.test` | | | | | | E1c, then E2 |
| `*.write`, `label.write`, `*.read` | | | | | | E1b |
| `train.selection` | | | | | | E3a |
| `train.cv.*` + `train.fit.*` | | | | | | E3c, E4 |

Add three more lines below the table:

* the Amdahl ceilings from C5
* the descriptor shares from D1 (for example, LBP 26 %, HSV 18 %)
* the peak RSS (C4 output, or D6 `summary.json`)

**E2. Record the results.** In [RESULTS_LOG.md](RESULTS_LOG.md), fill in the **E0** row of the experiment tracker with the median from C1,
the F1 from C4, *PASS* and *controlled*. In [docs/hpc/BASELINE_RESULTS.md](../docs/hpc/BASELINE_RESULTS.md), replace the indicative numbers with the E0 medians.

---

## Phase 0 is done when

- [ ] `benchmarks.csv` has 3 measured E0 runs with a spread below 10 % (C1)
- [ ] The median run passes the F1 check and the reference is saved (C4)
- [ ] The Amdahl ceilings are noted (C5)
- [ ] The bottleneck memo is written (E1) and RESULTS_LOG is updated (E2)

Next: **Phase 1** (E1b, E1a, E1c, E3c) in [HPC_TECHNIQUES_PLAN.md](HPC_TECHNIQUES_PLAN.md#phase-1-optimise-the-serial-code-weeks-1-3).
If anything fails, see [07_troubleshooting.md](07_troubleshooting.md).
