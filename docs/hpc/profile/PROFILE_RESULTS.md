# Profile: Sem-1 baseline vs optimised pipeline

Smoke configuration (`configs/smoke.yaml`: 60 train / 6 test images), Ryzen 5 3500U laptop (4 cores / 8 threads,
15 W), Windows 11, run back-to-back on 2026-11-25.

| Run | Command overrides |
|---|---|
| Baseline (Sem-1) | none: Python descriptors, CSV tables, serial image loading |
| Optimised | `-o features.backend=cpp -o features.n_threads=6 -o features.prefetch=2 -o features.storage=npz` (C++ library v1.1.0, cache **off**) |

**Result: 359.2 s → 112.2 s (3.20× end-to-end).** CV F1, hold-out F1 and `group_03_output.csv` (byte-for-byte)
are identical. Peak RSS 701 → 588 MB.

## Per stage (from `run.json`, wall time)

![Stacked stage times](profile_stages.png)

![Per-stage before/after](profile_speedup.png)

| Stage group | Baseline (s) | Optimised (s) | Speed-up | Share of optimised run |
|---|---:|---:|---:|---:|
| Feature extraction | 192.0 | 37.8 | 5.08× | 34% |
| Table I/O (write + read) | 99.9 | 2.9 | 34.6× | 3% |
| Feature selection (RFE) | 22.0 | 22.3 | 0.99× | 20% |
| Model CV + fit | 33.6 | 35.7 | 0.94× | 32% |
| Predict + evaluate | 7.1 | 7.5 | 0.95× | 7% |
| Other (label, mark, save …) | 4.5 | 6.0 | 0.75× | 5% |
| **Total** | **359.2** | **112.2** | **3.20×** | 100% |

Stages whose code did not change vary by about ±10–30 % between runs on this laptop (turbo / thermal limits;
see finding 4 in `HPC_IMPROVEMENTS.md`), so their ratios are noise, not regressions.

## Where the optimised run spends its time (py-spy)

![py-spy hotspots](profile_hotspots.png)

`py-spy record --subprocesses --rate 100` (Python frames; 47,828 samples). Seconds are **busy time summed over all
threads and worker processes**, not wall time. C++ time appears as the main thread waiting in the ctypes call
(`core_features`); the OpenMP threads themselves are native and not sampled (`--native` cannot be combined with
`--subprocesses` on Windows and stalled the run). Per-descriptor C++ timings are in `cpp/README.md`.

| Step | Seconds | Share |
|---|---:|---:|
| CV worker processes re-importing sklearn (Windows spawn) | 202.6 | 42.3% |
| Random forest trees (CV, fit and inside RFE) | 92.3 | 19.3% |
| Resize + gray (skimage, prefetch threads) | 49.0 | 10.2% |
| Other (main process) | 27.9 | 5.8% |
| Edge + shape descriptors (OpenCV) | 21.9 | 4.6% |
| Main process imports (start-up) | 19.1 | 4.0% |
| C++ descriptors (hog, lbp, hsv, stats, gabor) | 17.6 | 3.7% |
| CV worker processes: start-up / scheduling | 17.2 | 3.6% |
| SVC (libsvm) | 10.9 | 2.3% |
| Plots + overlays (matplotlib, PIL draw) | 9.6 | 2.0% |
| Image decode (PIL, prefetch threads) | 5.8 | 1.2% |
| Table I/O (.npz) | 2.8 | 0.6% |
| Feature selection glue (RFE ranking, f_classif) | 1.3 | 0.3% |
| SMOTE / scaling / PCA | 0.5 | 0.1% |

## What it shows

1. The two targeted bottlenecks are gone: extraction + table I/O were 292 s (81 %) of the baseline and are 41 s now.
2. Model training (feature selection + CV + fit, ~58 s) is now the largest share (~52 %). Amdahl: even with
   zero-cost extraction the run would only drop from 112 s to ~74 s, so the next gains must come from training.
3. Most of the CV cost is **process start-up, not model maths**: with `cv_n_jobs: -1` every worker process
   re-imports scikit-learn under Windows spawn (~203 s of CPU) versus ~15 s of CV compute inside the workers.
4. Remaining extraction cost is the Python resize (now overlapped in prefetch threads) and OpenCV edge/shape;
   the C++ descriptors are a small part.

Next candidates: fewer / thread-based CV workers (E4, `training.cv_n_jobs`), parallel RFE forests (E3a,
`training.feature_selection.rfe_n_jobs`), resize in C++.

## Reproduce

```powershell
cricket-detector run-all -c configs/smoke.yaml -o paths.results=results/prof_base -o paths.processed=data/processed/prof_base -o paths.artifacts=artifacts/prof_base
cricket-detector run-all -c configs/smoke.yaml -o features.backend=cpp -o features.n_threads=6 -o features.prefetch=2 -o features.storage=npz -o paths.results=results/prof_opt -o paths.processed=data/processed/prof_opt -o paths.artifacts=artifacts/prof_opt
py-spy record --subprocesses --rate 100 --format raw -o results/profiles/smoke_opt.pyspy.raw -- python -m cricket_detector run-all -c configs/smoke.yaml <optimised overrides> -o paths.results=results/prof_spy ...
python tools/analysis/profile_charts.py results/prof_base/runs/<id>/run.json results/prof_opt/runs/<id>/run.json --pyspy results/profiles/smoke_opt.pyspy.raw --out docs/hpc/profile
```
