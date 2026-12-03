# Runbook: rerun, profile and measure the Cricket Object Detector

Step-by-step instructions to **rerun the whole project** on a clean or existing machine, then **profile** it
and **measure HPC improvements**. Every step gives the exact commands, the expected time, what it writes and how
you know it worked.

This folder is the *how*. The *why* (architecture, bottleneck analysis, improvement catalogue, methodology) stays in
[`docs/`](../docs/) and is linked from each step.

## Steps

| # | Document | Time | Done when |
|---|---|---|---|
| 1 | [Set up the environment](01_setup_environment.md) | ~10 min | `check_environment.py`: `0 FAIL` |
| 2 | [Prepare and verify the data](02_prepare_and_verify_data.md) | ~2 min | `verify-data`: `Dataset matches the manifest` |
| 3 | [Run the pipeline: tests, smoke, full; `--default` / `--augmented` / `--img`](03_run_pipeline.md) | ~45 s + ~3 min + ~20 min | `check_run.py`: `Result: OK` |
| 4 | [Measure the baseline (E0)](04_measure_baseline.md) | ~1.5 h unattended | E0 median time-to-solution, stage breakdown, Amdahl ceilings |
| 5 | [Profiling (on the augmented images)](05_profiling.md) | 30–60 min + reference run | bottleneck memo: stage → function → line → bound |
| 5a | [Intel VTune Profiler (optional)](05a_vtune.md) | ~30 min install + ~1 h | native hotspots + compute- vs memory-bound evidence per core type |
| 5b | [cProfile, line_profiler and py-spy, step by step (end to end included)](05b_python_profilers.md) | ~45 min + ~40 min unattended | session folder with function, line and whole-pipeline profiles |
| – | [**final/RESULTS.md**](../final/RESULTS.md) | automatic | every run in one document: headline per dataset and size, scaling, profiler overheads, learnings |
| – | [final/PERFORMANCE_REPORT.md](../final/PERFORMANCE_REPORT.md) | `python tools/analysis/performance_report.py --runs ...` | chosen runs side by side with charts: time per part, method-by-method waterfall, VTune by thread and library |
| – | [final/HARDWARE.md](../final/HARDWARE.md) | by hand | the reference laptop (2 P + 8 E cores, caches, memory, disk) and what it means for speedups, memory and VTune |
| 6 | [HPC experiments and performance calculation](06_hpc_experiments_and_performance.md) | per experiment | speedup / efficiency / Karp–Flatt table + passed quality gate |
| 8 | [MPI across two laptops: setup, network (Wi-Fi works; no Ethernet port needed), runs, measurements](08_mpi_two_laptops.md) | ~2–3 h setup, then per run | `hello_world` then `mpi_hello` across both laptops: 2 hosts, `-> OK`, collectives OK, ping-pong table saved |
| 9 | [MPI on one laptop with Docker Desktop: Linux containers as nodes (Open MPI), hello world to distributed extraction](09_mpi_docker_desktop.md) | ~1 h setup, then per run | `hello_world` across 3 containers: `3 host(s) ... -> OK`; Docker MPI outputs identical to the one-container baseline |
| – | [HPC techniques plan (course week → technique → stage)](HPC_TECHNIQUES_PLAN.md) | | plan only |
| – | [Next optimisations for the full augmented run (28 Nov)](OPTIMISATION_PLAN_AUGMENTED.md) | | Phase A measured: 7,557 → 3,236 s (29 Nov); Phase B measured: 3,236 → 1,706 s, quality gate PASS (30 Nov); B5 to measure |
| – | [MPI plan: distributed memory, Phase D (1 Dec)](MPI_PLAN.md) | | plan only: D0–D10, tiers before and after the freeze, course concept map |
| – | [Phase 0 commands: step by step](PHASE0_COMMANDS.md) | ~3 h (80 min unattended) | E0 median + bottleneck memo |
| – | [Troubleshooting](07_troubleshooting.md) | | |
| – | [RESULTS_LOG.md](RESULTS_LOG.md) | | record of every rerun and experiment |

## Fastest path (machine already set up, images in place)

```powershell
.\.venv\Scripts\Activate.ps1
.\runbook\scripts\rerun_all.ps1          # preflight → env check → verify-data → tests → smoke → full run → reports
```

The same by hand:

```powershell
python runbook/scripts/preflight.py              # is the machine in benchmark condition?
python tools/system/check_environment.py         # 0 FAIL
cricket-detector verify-data                     # data freeze intact
python -m pytest -q                              # 57 passed
cricket-detector run-all -c configs/smoke.yaml   # ~2 min, separate output folders
python runbook/scripts/check_run.py -c configs/smoke.yaml
cricket-detector run-all                         # ~17-25 min, the baseline (same as --default)
python runbook/scripts/check_run.py              # time, slowest stages, F1 gate
python tools/analysis/stage_breakdown.py --latest run-all --plot
cricket-detector run-all --augmented --img 500   # ~15-20 min, 399 + 101 augmented images -> results/augmented_500
```

Every run writes `summary.md` next to its `run.json` and rebuilds [`final/RESULTS.md`](../final/RESULTS.md). That one document
holds all runs, the default vs augmented comparison, the profiler overheads and your learnings.

## Reference values (a correct rerun reproduces these)

| Run | Best model | Hold-out weighted F1 | Grid rows | Reference time (i7-1355U) |
|---|---|---|---|---|
| Smoke (`configs/smoke.yaml`, 60 + 6 images) | SVC-RBF | **0.8652** | 66 | 85 s (21 Nov) / 164 s (22 Nov, loaded machine) |
| Full (`configs/default.yaml`, 326 + 64 images) | SVC-RBF | **0.9014** | 390 | 16.8 min (21 Nov) / 19.7 min (22 Nov, loaded machine) |

The pipeline is deterministic (`random_state: 42`): the same data and code give the same F1 to every printed digit.
Times vary with machine state. Step 4 explains how to get comparable numbers.

## Helper scripts in this folder

| Script | Purpose |
|---|---|
| [`scripts/rerun_all.ps1`](scripts/rerun_all.ps1) / [`.sh`](scripts/rerun_all.sh) | The whole rerun in one command; stops at the first failure and prints a summary |
| [`scripts/preflight.py`](scripts/preflight.py) | Benchmark hygiene check: power, free RAM, background CPU, heavy apps, thread variables |
| [`scripts/check_run.py`](scripts/check_run.py) | Summary of the newest run + quality gate (F1 within ±0.01, optional identical grid); saves or compares a reference |
| [`scripts/perf_compare.py`](scripts/perf_compare.py) | Median tables from `benchmarks.csv`: every point of a sweep (also 2-D), and before/after across experiments |

They add to the existing toolkit in [`tools/`](../tools/README.md) (profilers, resource monitor, benchmark
runner, scaling and Amdahl analysis). They do not replace it.

## What is not part of the measured pipeline

* `streamlit_ui/`: the Sem-1 Streamlit demo app. It has its own `requirements.txt` and `.pkl` models and is not connected to the
  `cricket_detector` package.
* `processed_images/`: Sem-1 annotation overlays with the labels drawn on the photos. **Never use these for features**; see
  [docs/DATA.md](../docs/DATA.md).

## Where the next work goes

1. **E0**: controlled baseline (step 4). The 21 Nov baseline is a single uncontrolled run.
2. **Profiling memo** (step 5): confirm the three big blocks: serial extraction (≈ 40 %), RFE on one core (≈ 25 %), CSV text I/O (≈ 24 %).
3. **Ready sweeps** E3a → E3b/E3c-cost/E3d → E4 (step 6.2): no code needed.
4. **Code changes** in Amdahl order: E1c → E1a → E1b → E2 → E7 → E3c → E6a/E6b → E8 (step 6.3).
5. **E5**: best configuration end to end vs E0 (step 6.7). Report the speedup, the Amdahl ceiling and the quality gate.
