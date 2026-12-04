# HPC toolkit

Tools for **measuring, profiling and analysing** the pipeline. They never change
pipeline results; they run `cricket-detector` commands and read the
`results/runs/<run_id>/run.json` records every command writes.

Install once (inside the project venv):

```powershell
pip install -e ".[dev]"
pip install -r requirements-hpc.txt      # py-spy, line_profiler, snakeviz, mpi4py
```

Run every tool from the **repository root**. Outputs go to `results/` (git-ignored).

## Catalogue

| Folder | Tool | What it answers | Course link | Output |
|---|---|---|---|---|
| `system/` | `collect_system_info.py` | Hardware/software spec table for the report | Guidelines §3 "Hardware Specifications" | `results/system/system_info.{json,md}` |
| `system/` | `check_environment.py` | Is this machine ready (packages, data freeze, MPI, profilers)? | - | console PASS/WARN/FAIL |
| `profiling/` | `profile_cprofile.py` | Which **functions** take the time (exact call counts) | Wk 6 instrumentation profilers | `results/profiles/<name>.prof`, top-N txt |
| `profiling/` | `profile_pyspy.ps1` / `.sh` | Low-overhead **sampling** flame graph, follows worker processes | Wk 6 sampling profilers | `<name>.pyspy.svg` |
| `profiling/` | `profile_lines.py` | Which **lines** of the descriptors are hot | Wk 6 measure → optimise loop | `lines_extract.txt` |
| `profiling/` | `descriptor_benchmark.py` | Cost of each descriptor + decode/resize per image | Wk 2 hotspots, Amdahl input | `descriptor_benchmark.{csv,md}` |
| `profiling/` | `profile_memory.py` | Where memory is allocated, peak RSS | Wk 1-2 memory hierarchy | `<name>_memory.txt` |
| `monitoring/` | `resource_monitor.py` | Are all cores busy? RSS over time, thread count (oversubscription) | Wk 3-4 utilisation, P/E cores | `samples.csv`, `summary.json`, `timeline.png` |
| `benchmarking/` | `run_benchmark.py` | Repeatable timings: warm-up, repeats, sweeps, interleaving | Wk 12 benchmarking rules | `results/benchmarks/benchmarks.csv` |
| `benchmarking/` | `experiments.yaml` | Catalogue E0-E8 (ready vs needs-implementation) | Project plan | - |
| `analysis/` | `stage_breakdown.py` | Where does time go? before/after per stage | Wk 1 compute/memory/I-O bound | `stage_breakdown.{md,png}` |
| `analysis/` | `amdahl_calculator.py` | Best possible speedup from the measured serial fraction | Wk 2 Amdahl/Gustafson | console |
| `analysis/` | `scaling_analysis.py` | Speedup, efficiency, Karp-Flatt, Amdahl fit | Wk 12 scaling | `results/analysis/*.{csv,md,png}` |
| `mpi/` | `mpi_hello.py` | MPI works? collectives OK? latency/bandwidth | Wk 9-11 MPI, Wk 1 latency vs bandwidth | console |
| `analysis/` | `machine_roofs.py` | Roofs of this laptop: STREAM triad at L2/L3/DRAM, float64 GEMM 1/all threads | Wk 5 roofline | `results/profiling/A/machine_roofs.json` |
| `profiling/` | `pcm_run.py` | AMD uProf PCM core counters (GFLOP/s, DRAM-fill GB/s, IPC, top-down) during a run | Wk 6 hardware counters | `results/profiling/pcm/<name>/` |
| `profiling/` | `pcm_stage_join.py` | Counters per pipeline stage = one roofline point per stage | Wk 5 roofline | `stage_counters.{csv,md}` |
| `profiling/` | `uprof_attach_on_stage.ps1` | Attach uProf to a running pipeline when a given stage starts | Wk 6 sampling profilers | `results/profiling/manual/` |
| `profiling/` | `profile_suite.ps1` | Run profiling phases A-G of the plan unattended, timing every step | - | `results/profiling/suite_log.csv` |
| `analysis/` | `make_charts.py` | All charts C1-C17 of the profiling plan | - | `results/charts/`, `docs/submission/figures/` |
| `analysis/` | `uprof_charts.py` | Chart C12 (IPC, branch, L1D, top-down per library) from the uProf CLI `report.csv` files, no GUI needed | Wk 6 hardware counters | `results/charts/C12_*`, `results/profiling/D/uprof_modules.csv/.md` |
| `report/` | `build_pptx.py` | Presentation deck from the charts and measured numbers | Guidelines §1 PPT | `docs/submission/Group03_HPC_Profiling.pptx` |
| `report/` | `screenshot_page.mjs` | Headless-Chrome screenshot of a local page (PCM HTML report, snakeviz, speedscope), optionally clicking first | - | `docs/submission/figures/uprof_pcm_html_*.png`, `profiler_*.png` |

Every `cricket-detector` command also writes a **step log**: `results/runs/<id>/steps.csv` and the
history `results/timings/step_log.csv` (start/end time, wall, CPU, CPU/wall, memory, items/s per
stage), and shows a **live status line** in a terminal (stage, bar, rate, ETA; RFE steps; CV folds;
CSV size while writing). Plan: [`docs/hpc/PROFILING_PLAN.md`](../docs/hpc/PROFILING_PLAN.md).

## Typical workflow (maps to the report sections)

```powershell
# 0. Machine facts + readiness  (report: Hardware Specifications)
python tools/system/collect_system_info.py
python tools/system/check_environment.py

# 1. Baseline  (report: Starting Point / Baseline)
python tools/benchmarking/run_benchmark.py --catalog E0
python tools/analysis/stage_breakdown.py --latest run-all --plot

# 2. Find the bottleneck  (report: Performance Analysis - pre-analysis)
python tools/profiling/descriptor_benchmark.py --images 4
python tools/profiling/profile_cprofile.py --name extract20 -- extract --split train -o data.train_subset=20
.\tools\profiling\profile_pyspy.ps1 -Name train -CliArgs "train"
python tools/monitoring/resource_monitor.py --name e0_train -- cricket-detector train
python tools/analysis/amdahl_calculator.py --run results/runs/<baseline>/run.json --parallel "extract.train,extract.test,train.selection"

# 3. Try an approach, measure it  (report: Approaches Attempted / post-modification)
python tools/benchmarking/run_benchmark.py --catalog E3a
python tools/analysis/scaling_analysis.py --experiment E3a --stage train.selection `
    --param training.feature_selection.rfe_n_jobs --workers --plot
```

## Measurement hygiene (read before reporting numbers)

* Laptop **plugged in**, power mode "Best performance", background apps closed.
* Same machine for all numbers you compare; record it with `collect_system_info.py`.
* 1 warm-up + 3 repeats, report the **median** and the spread (`run_benchmark.py` does this).
* Interleave sweep points (default) so thermal throttling does not bias one setting.
* Profilers add overhead - never report a profiled run as a benchmark time.
* Experiments `E3*`/`E4` run the `train` command and need `data/processed/train_labeled.csv`
  (run `cricket-detector run-all` or `extract` + `label` once first).

Full method: [`docs/hpc/BENCHMARKING_METHODOLOGY.md`](../docs/hpc/BENCHMARKING_METHODOLOGY.md).
