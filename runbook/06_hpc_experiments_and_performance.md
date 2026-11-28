# Step 6: HPC experiments and performance calculation

**Done when (per experiment):** a table of median times with speedup, efficiency and Karp–Flatt, a passed
quality gate, and a row in [RESULTS_LOG.md](RESULTS_LOG.md).

Why each improvement is worth trying (evidence, code location, sketch, risks) is in
[docs/hpc/HPC_IMPROVEMENTS.md](../docs/hpc/HPC_IMPROVEMENTS.md). This page is the procedure for running and measuring them.

## 6.1 The loop (same for every experiment)

```
 E0 baseline ──► profile ──► hypothesis ──► implement behind a config knob ──► correctness gate
      ▲                                     (default = baseline behaviour)          │
      │                                                                             ▼
 record in RESULTS_LOG ◄── analyse (speedup, efficiency, Karp–Flatt, Amdahl) ◄── benchmark
                                                                         (1 warm-up + 3 repeats, interleaved)
```

1. **Hypothesis.** Write down what you expect *before* measuring, e.g. "E3b: little or no gain, because the kernel already fits in the 200 MB cache".
   "Predicted not to help, measured to confirm" is a valid and well-regarded result.
2. **One change at a time.** Every experiment changes exactly one knob relative to its reference.
3. **The baseline value is always one of the sweep points** (e.g. `rfe_n_jobs=1`, `storage.format=csv`). The speedup is then measured
   inside the same experiment, on the same day, in the same machine state.
4. **Gate first, benchmark second.** A faster version that changes the results is a failed attempt. Report it as such.

## 6.2 Experiments that run today (no code change)

Prerequisite: the full run has been done once, so `data/processed/train_labeled.csv` exists. All of these run the `train` command.

| ID | Question | Run | Analyse |
|---|---|---|---|
| **E3a** | Parallel trees inside RFE: how much faster is feature selection? | `python tools/benchmarking/run_benchmark.py --catalog E3a` | `python tools/analysis/scaling_analysis.py --experiment E3a --stage train.selection --param training.feature_selection.rfe_n_jobs --workers --plot` |
| **E3b** | Does a larger SVC kernel cache help? | `python tools/benchmarking/run_benchmark.py --catalog E3b` | `python tools/analysis/scaling_analysis.py --experiment E3b --stage train.cv.SVC-RBF --param training.models.svc.cache_size --baseline 200 --plot` |
| **E3c-cost** | What does `probability=True` cost? | `python tools/benchmarking/run_benchmark.py --catalog E3c-cost` | `python tools/analysis/scaling_analysis.py --experiment E3c-cost --stage train.cv.SVC-RBF --baseline true` |
| **E3d** | Do BLAS/OpenMP threads matter? | `python tools/benchmarking/run_benchmark.py --catalog E3d` | `python tools/analysis/scaling_analysis.py --experiment E3d --stage TOTAL --param env:OMP_NUM_THREADS --workers --plot` |
| **E4** | Nested parallelism: outer CV jobs × inner RF threads (oversubscription) | `python tools/benchmarking/run_benchmark.py --catalog E4` | `python runbook/scripts/perf_compare.py points --experiment E4 --stage train.cv.RandomForest` (2-D grid, see 6.6) |

**Always pass `--baseline <value>` to `scaling_analysis.py` unless you use `--workers`.** Sweep values are stored as text,
so without `--workers` the reference is the alphabetically first value (`"1000"` sorts before `"200"`). With `--workers`
the points are sorted numerically and the smallest p is the reference.

Use `--dry-run` first to see how many runs a sweep makes. A `train` run takes about 6 minutes at baseline settings, and a sweep runs
`points × (1 warm-up + repeats)` of them. For example, E3a is 5 × 4 = 20 runs (about 1.5 h). E4 is 12 × 3 = 36 runs
(about 3.5 h at baseline settings, about 1.2 h with the time saver below), so run it overnight.

**Time saver after E3a.** RandomForest gives identical trees for a fixed `random_state` whatever `n_jobs` is, so the selected
features do not depend on `rfe_n_jobs`. Once E3a has shown this (identical F1 at every point), pass the best value as a fixed override
to the *other* training sweeps. This cuts each run from about 6 to about 2 minutes:

```powershell
python tools/benchmarking/run_benchmark.py --catalog E3b -o training.feature_selection.rfe_n_jobs=8
```

The stage of interest (`train.cv.*`) is unchanged by this. State the fixed override in the report.

## 6.3 Experiments that need code (work order)

Work order, driven by Amdahl's law (step 4.5): remove serial waste first, then parallelise.

| Order | ID | Change | Where | Gate |
|---|---|---|---|---|
| 1 | **E1c** | Hoist loop-invariant work in descriptors (Gabor kernels once, uint8 and HSV once per image) | `features/descriptors.py`, `features/extractor.py` | features **bit-identical** (`np.array_equal`) |
| 2 | **E1a** | Contiguous float32 feature matrix (**code ready**: `storage.dtype=float32`) | `features/extractor.py`, `data/io.py`, `modeling/trainer.py` | `np.allclose(rtol=1e-6)`, F1 within ±0.01 |
| 3 | **E1b** | Binary storage (`.npy` + small `.meta.npz`) instead of the 1.2 GB CSV (**code ready**: `storage.format=npy`) | `data/io.py`, `config.py`, `pipeline.py`, `data/labeling.py` | identical features after reload, identical grid |
| 4 | **E2** | Process-pool parallel extraction (workers, static/dynamic schedule, chunksize) | new `features/parallel.py`, `pipeline.run_extract` | features identical to serial |
| 5 | **E7** | Strong + weak scaling of the best extraction backend | uses E2 / E6a | – |
| 6 | **E3c** | `probability=True` only for the final SVC refit | `modeling/trainer.py` | identical CV scores, same bundle behaviour |
| 7 | **E6a / E6b** | MPI distributed extraction / hyper-parameter search (mpi4py) | new `features/mpi_backend.py` | features identical / same best params |
| 8 | **E8** | Inference throughput and latency | `inference/predictor.py` | identical predictions |

Implementation sketches for each are in [HPC_IMPROVEMENTS.md §2](../docs/hpc/HPC_IMPROVEMENTS.md#2-improvement-catalogue).

### How to make a code change measurable (recipe)

Every optimisation becomes a **config knob whose default reproduces the baseline**. Then it can be swept with
`run_benchmark.py`, and the baseline stays one `-o` away.

1. **Add the knob** to the right dataclass in `src/cricket_detector/config.py`, with the baseline value as the default.
   Unknown keys are rejected, so this step is required. Example for E2:
   ```python
   @dataclass
   class ExecutionConfig:
       backend: str = "serial"        # serial | process | mpi
       workers: int = 1
       schedule: str = "dynamic"      # static | dynamic
       chunksize: int = 1
   ```
   Then add `execution: ExecutionConfig = field(default_factory=ExecutionConfig)` to `AppConfig` and validation if needed.
2. **Add the same keys with baseline values** to `configs/default.yaml` and describe them in `docs/CONFIGURATION.md`.
3. **Implement the branch** in the code, and record the knob on the stage so `run.json` shows what ran:
   `with recorder.stage("extract.train", backend=cfg.execution.backend, workers=cfg.execution.workers) as st:`.
4. **Write the correctness test** (e.g. `tests/test_parallel.py`: parallel features `np.array_equal` serial features on the synthetic images from `tests/conftest.py`).
   Run `python -m pytest -q`.
5. **Register the experiment** in `tools/benchmarking/experiments.yaml` (`status: ready`):
   ```yaml
   E2-dynamic:
     title: Process-pool extraction, dynamic schedule - worker sweep
     status: ready
     command: extract --split train
     overrides: ["execution.backend=process", "execution.schedule=dynamic"]
     sweep: ["execution.workers=1,2,4,6,8,10,12"]
   ```
   Use **one experiment id per value of the second variable** (`E2-static`, `E2-dynamic`). `scaling_analysis.py` groups by a single
   parameter, and a 2-D sweep would mix both schedules into one curve.
6. **Gate, then benchmark, then analyse:**
   ```powershell
   cricket-detector run-all -o execution.backend=process -o execution.workers=8
   python runbook/scripts/check_run.py --compare-reference       # F1 within ±0.01 AND identical grid
   python tools/benchmarking/run_benchmark.py --catalog E2-dynamic
   python tools/analysis/scaling_analysis.py --experiment E2-dynamic --stage extract.train --param execution.workers --workers --plot
   ```
   While developing, add `-o paths.processed=data/processed/dev` so a buggy version cannot overwrite the baseline feature files.

## 6.4 The correctness (quality) gate

From [BENCHMARKING_METHODOLOGY.md §4](../docs/hpc/BENCHMARKING_METHODOLOGY.md):

| Check | Threshold | How |
|---|---|---|
| Features of the optimised path vs the serial path | float64: `np.array_equal`; float32: `np.allclose(rtol=1e-6)` | unit test (step 6.3 recipe, point 4) |
| Hold-out weighted F1 | within **±0.01** of 0.9014 | `python runbook/scripts/check_run.py` |
| Submission grid | identical for deterministic paths | `python runbook/scripts/check_run.py --compare-reference` |

Save the reference once after a trusted baseline run (`check_run.py --save-reference`). For sweeps that only run `train`, use
`check_run.py --command train`. The F1 of every benchmark repeat is also stored in the `f1_weighted` column of `benchmarks.csv`.

## 6.5 Performance metrics: definitions and worked examples

Notation: `T(1)` is the wall time of the **best serial** version (not the slow original), `T(p)` the wall time with `p` workers,
and `f` the fraction of the run that can be parallelised. All times are **medians of the measured repeats**.

| Metric | Formula | Meaning | Tool |
|---|---|---|---|
| Speedup | `S(p) = T(1) / T(p)` | how many times faster | `scaling_analysis.py`, `perf_compare.py` |
| Efficiency | `E(p) = S(p) / p` | how well the extra workers are used (1.0 = perfect) | `scaling_analysis.py --workers` |
| Karp–Flatt serial fraction | `e(p) = (1/S − 1/p) / (1 − 1/p)` | experimentally measured serial fraction. Constant e(p) points to a true serial part; growing e(p) points to overhead (spawn, pickling, imbalance, oversubscription) | `scaling_analysis.py --workers` |
| Amdahl (strong scaling) | `S(p) = 1 / ((1 − f) + f/p)`, ceiling `1 / (1 − f)` | best possible speedup at fixed problem size | `amdahl_calculator.py` |
| Gustafson (weak scaling) | `S(p) = p − (1 − f)(p − 1)` | scaled speedup when the problem grows with p | `amdahl_calculator.py` |
| Weak-scaling efficiency | `T(1, N) / T(p, p·N)` | 1.0 means time stays flat as work and workers grow together | `scaling_analysis.py` on `data.train_subset = 32 × p` |
| Throughput | `images / extract wall s`, `tiles / s` | work rate; the latency vs throughput view (E8) | `images_per_s` in `run.json` |
| Utilisation | `cpu_s / wall_s / p` | share of the allotted cores actually busy | `run.json`, `resource_monitor.py` |
| Load imbalance | `t_max / t_min` across workers or ranks | 1.0 = perfectly balanced; drives the static vs dynamic schedule choice | E2 / E6a timings |
| Memory cost of parallelism | peak RSS of the process tree vs p | each process holds its own copy of the data | `resource_monitor.py` |
| Time saved | `T_before − T_after` (per stage and total) | what the user actually gets | `perf_compare.py compare` |
| Spread (noise) | `(max − min) / median` | above 10 %: investigate before concluding | `scaling_analysis.py`, `perf_compare.py` |

**Worked example 1: Amdahl ceilings from the 21 Nov baseline** (total 1,010.4 s)

* Extraction: `317.6 + 85.8 = 403.4 s`, so `f = 403.4 / 1010.4 = 0.399`.
  The ceiling is `1 / (1 − 0.399) = 1.66×`. With 8 workers: `S(8) = 1 / (0.601 + 0.399/8) = 1.54×`.
* Extraction + RFE: `403.4 + 257.6 = 661.0 s`, so `f = 0.654`. The ceiling is `2.89×`, and `S(8) = 1 / (0.346 + 0.654/8) = 2.34×`.
* Gustafson for extraction with p = 8: `8 − 0.601 × 7 = 3.79×`. This is the scaled speedup if the dataset grew 8×.

**Worked example 2: stage speedup vs end-to-end speedup** (illustrative numbers, not a measurement)

Suppose E3a with `rfe_n_jobs = 8` brings `train.selection` from 257.6 s to 64.4 s:

* Stage: `S = 257.6 / 64.4 = 4.0×`, `E = 4.0 / 8 = 0.50`, `e = (1/4 − 1/8) / (1 − 1/8) = 0.143`.
* End to end: `T_new = 1010.4 − 257.6 + 64.4 = 817.2 s`, so `S_total = 1010.4 / 817.2 = 1.24×`.

A 4× faster stage gives only a 1.24× faster pipeline. That gap is Amdahl's law, and the report should show both numbers.

**Worked example 3: reading Karp–Flatt.** If `e(p)` is 0.10 at p = 2 and 0.10 at p = 8, a fixed serial part
(about 10 %) limits you. If it climbs from 0.05 to 0.25, overhead that grows with p is the limiter (process start-up, pickling
results, E-cores finishing last, the 15 W power limit). The fix then is scheduling or granularity, not more cores.

**Hardware context for interpreting curves.** The i7-1355U has 2 fast P-cores (4 threads) + 8 slower E-cores = 12
logical CPUs, sharing a 15 W budget. Expect near-linear scaling only for the first few workers, then flattening. Superlinear
speedup is not expected; if you see it, check the baseline.

## 6.6 Comparing results

| You want | Command |
|---|---|
| Speedup curve of one sweep (one parameter) | `python tools/analysis/scaling_analysis.py --experiment <ID> --stage <stage> --param <key> [--workers] --plot` |
| Median of every point of a sweep, including **2-D sweeps** (E4 heat map data) | `python runbook/scripts/perf_compare.py points --experiment E4 --stage train.cv.RandomForest` |
| Before vs after across **two experiments** (e.g. E0 baseline vs final best config), per stage | `python runbook/scripts/perf_compare.py compare --before E0 --after E5` |
| Before vs after of two single runs, per stage | `python tools/analysis/stage_breakdown.py results/runs/<A>/run.json results/runs/<B>/run.json --plot` |
| Best possible speedup for a planned change | `python tools/analysis/amdahl_calculator.py --run results/runs/<E0>/run.json --parallel <stages>` |

All outputs go to `results/analysis/` (git-ignored). Copy the plots you report into the report folder.

## 6.7 Final end-to-end comparison (E5)

When the individual improvements are done, combine the best settings and benchmark the whole pipeline against E0:

```powershell
python tools/benchmarking/run_benchmark.py --experiment E5 --command run-all --label "best single-node config" `
    -o execution.backend=process -o execution.workers=8 -o training.feature_selection.rfe_n_jobs=8 -o storage.format=npy
python runbook/scripts/perf_compare.py compare --before E0 --after E5
python runbook/scripts/check_run.py --compare-reference
```

The overrides above are examples. Use the knobs you actually implemented and the values your sweeps found best.

## 6.8 Recording an experiment

Add a row to the tracker in [RESULTS_LOG.md](RESULTS_LOG.md) and write the full entry in this format (from the methodology):

```
Experiment E3a - parallel RandomForest inside RFE
Question     : how much does tree-level parallelism shorten feature selection?
Hypothesis   : large gain up to ~P-core count, flattening on E-cores (RFE iterations are sequential)
Change       : training.feature_selection.rfe_n_jobs = 1, 2, 4, 8, 12   (no code change)
Machine      : <results/system/system_info.md row>      Dataset: verify-data passed
Method       : 1 warm-up + 3 repeats, interleaved, median [min-max]
Result       : table + speedup/efficiency plot (results/analysis/E3a_train-selection.png)
End to end   : total before/after and S_total (Amdahl)
Quality      : F1 <value> vs reference 0.9014 -> gate passed / failed
Explanation  : loop-carried dependency of RFE, tree-level granularity, P/E cores, power limit
```

---
Back to the [runbook index](README.md). Problems: [Troubleshooting](07_troubleshooting.md).
