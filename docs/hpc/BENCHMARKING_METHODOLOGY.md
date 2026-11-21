# Benchmarking methodology

The guidelines say the evaluation focuses on the **thoroughness and depth of analysis**, not absolute numbers,
and takes hardware differences into account. A defensible method is therefore worth more than a big speedup.
These are the rules every number in the report must follow.

## 1. What we measure

| Metric | Definition | Source |
|---|---|---|
| Time-to-solution | Wall time of `run-all` (images → trained bundle → predictions) | `run.json` → `total_wall_s` |
| Stage time | Wall time of each stage, e.g. `extract.train`, `train.selection` | `run.json` → `stages[].wall_s` |
| CPU time | Process CPU seconds. `cpu_s / wall_s` ≈ number of busy cores *in this process* | `stages[].cpu_s` |
| Throughput | images/s (extraction), tiles/s | `stages[].images_per_s` |
| Peak memory | Peak resident set size (process; tree with the monitor) | `peak_rss_mb`, `resource_monitor.py` |
| CPU utilisation | Mean busy cores of the process tree, per-core heat map | `resource_monitor.py` |
| Speedup | `S(p) = T_ref / T(p)`; T_ref = **best serial** version (not the slow one) | `scaling_analysis.py` |
| Efficiency | `E(p) = S(p) / p` | `scaling_analysis.py` |
| Karp–Flatt serial fraction | `e(p) = (1/S − 1/p) / (1 − 1/p)` | `scaling_analysis.py` |
| Amdahl ceiling | `S_max = 1 / (1 − f)`, f = parallelisable fraction measured from stage times | `amdahl_calculator.py` |
| Model quality | Hold-out weighted F1 + per-class recall | `run.json` → `metrics`, `training_report.json` |

## 2. Controls (keep constant unless they are the variable under test)

* Same machine (record `collect_system_info.py`), same `requirements-lock.txt`, same frozen dataset (`verify-data` passes).
* Same config except the knob under test. Use `-o` overrides; never edit `default.yaml`.
* Laptop **plugged in**, Windows power mode "Best performance", no other heavy programs, no video calls.
* Thread environment recorded (`run.json` → `environment.thread_env`). Leave it unset unless it is the variable.
* Same seeds (`random_state: 42`).

## 3. Repeats and statistics

* **1 warm-up run** (discarded: first-run effects such as the OS file cache and imports), then **3 measured repeats**.
* Report the **median** and the spread `(max − min) / median`. If the spread is above 10 %, investigate (thermal,
  background tasks) before drawing conclusions.
* Interleave the sweep points (`p1 p2 p3 p1 p2 p3 …`, the default in `run_benchmark.py`). On a 15 W laptop
  the CPU heats up over minutes; sequential sweeps would bias the later points.
* Long sweeps: run overnight, and check that the machine did not sleep (`outer_wall_s` vs `total_wall_s`).

## 4. Correctness gate (every optimisation)

1. Feature tables from the optimised path equal the serial path: `np.array_equal` for float64 paths,
   `np.allclose(rtol=1e-6)` for float32. Row order must be identical after sorting by `(image, tile_i, tile_j)`.
2. Hold-out weighted F1 within **±0.01** of the baseline (agree on this value before running experiments).
3. Same `group_03_output.csv` for deterministic paths (diff the files).

An optimisation that fails the gate is reported as a failed attempt, with the reason.

## 5. Scaling studies

| Study | Fixed | Varied | Law | Plot |
|---|---|---|---|---|
| Strong scaling | Problem (326 images) | workers p = 1, 2, 4, 6, 8, 10, 12 | Amdahl | speedup vs p (+ ideal line + Amdahl fit); efficiency vs p (linear y-axis 0–1) |
| Weak scaling | Work per worker (e.g. 32 images × p) | p | Gustafson | efficiency `T(1, N)/T(p, p·N)` vs p |
| Data-size scaling (baseline) | Code | `data.train_subset` = 40, 80, 160, 326 | complexity | time vs N per stage (`E0-scale`) |

Hardware note for interpretation: the i7-1355U has **2 P-cores (with Hyper-Threading) + 8 E-cores = 12 logical CPUs**.
Expect near-linear speedup only for the first few workers. After that, E-cores (slower), shared L3 / memory bandwidth
and the 15 W power limit flatten the curve. Superlinear speedup is not expected; if you see it, check
for cache effects or a broken baseline.

## 6. Reporting template (per experiment)

```
Experiment E3a - parallel RandomForest inside RFE
Question     : how much does tree-level parallelism shorten feature selection?
Change       : training.feature_selection.rfe_n_jobs = 1, 2, 4, 8, 12   (no code change)
Machine      : <system_info.md row>         Dataset: manifest <hash prefix>
Method       : 1 warm-up + 3 repeats, interleaved, median [min-max]
Result       : table + speedup/efficiency plot
Quality      : F1 <value> vs baseline <value>  -> gate passed / failed
Explanation  : link to concept (loop-carried dependency of RFE, Amdahl, P/E cores, ...)
```

## 7. Pitfalls to avoid (and mention in the viva)

* Comparing a parallel run against a *slow* serial run inflates speedup. Always use the best serial version.
* Reporting a run made under a profiler (cProfile adds 1.5–3× overhead).
* Nested parallelism: CV jobs × RF threads × BLAS threads can exceed 12 and slow everything down (oversubscription).
* Windows `spawn`: worker functions must live in importable modules (not notebooks), guarded by `if __name__ == "__main__":`.
* Results on different laptops are not comparable. Compare *relative* improvements, each on its own machine.
