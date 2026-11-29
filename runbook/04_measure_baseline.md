# Step 4: Measure the baseline (experiment E0)

**Time:** about 1.5 hours of machine time (unattended). **Done when:** `results/benchmarks/benchmarks.csv`
has E0 rows (1 warm-up + 3 repeats), and you have the median time-to-solution, the stage breakdown and the Amdahl ceilings.

Every speedup you report later is `T_baseline / T_new`. A noisy baseline therefore makes every later
number wrong. The 21 Nov run in [docs/hpc/BASELINE_RESULTS.md](../docs/hpc/BASELINE_RESULTS.md) is a single, uncontrolled run.
It is fine for planning, but not for reporting.

## 4.1 Put the machine in benchmark condition

Checklist (from [docs/hpc/BENCHMARKING_METHODOLOGY.md](../docs/hpc/BENCHMARKING_METHODOLOGY.md)):

- [ ] Laptop **plugged in**. Windows *Settings → System → Power → Power mode = Best performance*
- [ ] Close the IDE (IntelliJ/PyCharm/VS Code), browsers, Teams/Zoom, Excel, OneDrive sync
- [ ] At least **5 GB free RAM**: the full run peaks at about 3.2 GB in one process
- [ ] Sleep disabled while plugged in (long sweeps run unattended)
- [ ] Same machine, same `requirements-lock.txt`, `verify-data` passes
- [ ] Thread variables (`OMP_NUM_THREADS` …) unset, unless they are the variable under test

Check it:

```powershell
python runbook/scripts/preflight.py          # PASS/WARN per item; add --strict to fail on any WARN
```

Why this matters, measured on this laptop: the same smoke run took **85 s** on 21 Nov and **164 s** on 22 Nov,
when IDEs, browsers and other apps were open and only 2.6 GB of RAM was free. The F1 was identical to the last digit, but the run took twice as long.

## 4.2 Record the machine

```powershell
python tools/system/collect_system_info.py     # -> results/system/system_info.{json,md}
```

Paste `system_info.md` into the report's *Hardware Specifications* section. Reference machine: Intel Core i7-1355U
(2 P-cores + 8 E-cores = 10 cores, 12 threads, 15 W), 15.7 GB RAM, Windows 11, Python 3.13.5.

## 4.3 Run E0: 1 warm-up + 3 measured repeats of `run-all`

```powershell
python tools/benchmarking/run_benchmark.py --catalog E0 --dry-run     # shows the 4 planned runs
python tools/benchmarking/run_benchmark.py --catalog E0 --label "quiet machine, plugged in"
```

* Each repeat runs `python -m cricket_detector run-all` in a **fresh process**, then reads the `run.json` it wrote and
  appends one row per stage (plus a `TOTAL` row) to `results/benchmarks/benchmarks.csv`.
* The warm-up row is stored with `warmup=True` and ignored by the analysis tools.
* Takes about 4 × 17 min. Do not use the laptop meanwhile.

## 4.4 Summarise E0

Median and spread of the time-to-solution:

```powershell
python tools/analysis/scaling_analysis.py --experiment E0 --stage TOTAL
```

* Report the **median** and the spread `(max − min) / median`.
* **Spread above 10 %?** Something interfered (thermal throttling, a background task). Fix it and repeat before going on.

Median per stage (repeat for the stages that matter):

```powershell
python tools/analysis/scaling_analysis.py --experiment E0 --stage extract.train
python tools/analysis/scaling_analysis.py --experiment E0 --stage train.selection
```

Stage breakdown, with CPU/wall ratio and share of the total, for one representative (median) repeat:

```powershell
python tools/analysis/stage_breakdown.py results/runs/<E0 run_id>/run.json --plot
```

The `run_id` of each repeat is in the `run_id` column of `benchmarks.csv`. The `--plot` option writes `results/analysis/stage_breakdown.{md,png}`.

## 4.5 Amdahl ceilings: what is the best you can hope for?

Before you optimise anything, declare which stages you plan to parallelise and compute the ceiling:

```powershell
# extraction only
python tools/analysis/amdahl_calculator.py --run results/runs/<E0 run_id>/run.json --parallel extract.train,extract.test
# extraction + RFE feature selection
python tools/analysis/amdahl_calculator.py --run results/runs/<E0 run_id>/run.json --parallel extract.train,extract.test,train.selection
```

With the 21 Nov numbers: extraction only gives f = 0.40, so the ceiling is **1.66×** even with infinitely many cores. Extraction + RFE gives f = 0.65,
so the ceiling is **2.89×**. Removing the CSV text I/O first raises it to about 6–7×. This is why the work order in step 6 is
*remove serial waste first, then parallelise*.

## 4.6 Optional: how does time grow with the dataset? (E0-scale)

```powershell
python tools/benchmarking/run_benchmark.py --catalog E0-scale     # train_subset = 40, 80, 160, 326; 2 repeats
python runbook/scripts/perf_compare.py points --experiment E0-scale --stage extract.train
python runbook/scripts/perf_compare.py points --experiment E0-scale --stage train.selection
```

`perf_compare.py points` lists the points in sweep order (40, 80, 160, 326) with median, spread and F1. Here
the `speedup` column is `T(40) / T(N)`, so read the `median_s` column as the growth curve.

Linear growth in extraction (independent images) versus faster-than-linear growth in training is useful context for the report.

## 4.7 Record

* Add the E0 medians to [RESULTS_LOG.md](RESULTS_LOG.md) (experiment tracker).
* Replace the "indicative" tables in [docs/hpc/BASELINE_RESULTS.md](../docs/hpc/BASELINE_RESULTS.md) with the E0 medians.
* Save the quality reference once: `python runbook/scripts/check_run.py --save-reference`.

---
Next: [Step 5: Profiling](05_profiling.md)
