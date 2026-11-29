# Baseline results (v1.0, serial reference)

> **Status: indicative.** This is a single run made while the repository was being built (no warm-up, no repeats,
> light background activity). Use it to plan. Before reporting, re-run under controlled conditions:
> `python tools/benchmarking/run_benchmark.py --catalog E0` (1 warm-up + 3 repeats), then replace the tables below
> with the medians.

| Item | Value |
|---|---|
| Run id | `20261121-133522-run-all-06eca4` |
| Command | `cricket-detector run-all` (configs/default.yaml, no overrides) |
| Machine | Intel Core i7-1355U (10 cores = 2 P + 8 E, 12 threads), 15.7 GB RAM, Iris Xe, Windows 11 |
| Software | Python 3.13.5, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, scikit-image 0.26.0, OpenCV 5.1.0, OpenBLAS 0.3.34 (12 threads) |
| Data | 326 labelled train images (20,864 tiles), 64 test images; manifest `data/manifest.json` |
| **Time-to-solution** | **1,010 s (16.8 min)** |
| Peak RSS | 3.2 GB (while parsing the 1.2 GB training CSV) |

## Stage breakdown

| Stage | Wall (s) | Share | CPU/wall¹ | Notes |
|---|---:|---:|---:|---|
| `extract.train` | 317.6 | 31.4 % | 1.24 | 326 images, 1.03 img/s on average (1.63 → ~0.95 img/s over the run) |
| `extract.train.write` | 91.0 | 9.0 % | 0.95 | CSV 1,147 MiB (1.20 GB) |
| `extract.test` | 85.8 | 8.5 % | 1.16 | 64 images, 0.75 img/s (CPU already hot) |
| `extract.test.write` | 16.0 | 1.6 % | 0.96 | CSV 225 MiB |
| `label.read` | 13.2 | 1.3 % | 1.07 | parse 1.2 GB CSV |
| `label.merge` | 0.7 | 0.1 % | 0.89 | the actual labelling work |
| `label.write` | 85.8 | 8.5 % | 0.95 | rewrite 1.2 GB CSV with `y` |
| `train.read` | 12.6 | 1.2 % | 0.68 | parse 1.2 GB CSV (peak RSS 3.2 GB) |
| `train.selection` | 257.6 | 25.5 % | 0.96 | SelectKBest 500 → RFE (RF 50 trees, **1 core**) → 250 |
| `train.sampling` / `scaling` / `pca` / `split` | 0.5 | < 0.1 % | – | 9,084 balanced rows; PCA keeps 115 components |
| `train.cv.RandomForest` + `fit` | 14.0 + 2.5 | 1.6 % | ² | CV F1 0.851 ± 0.003 |
| `train.cv.SVC-RBF` + `fit` | 44.3 + 12.9 | 5.7 % | ² | CV F1 **0.885** ± 0.008 → best model |
| `train.evaluate` / `save` | 1.3 | 0.1 % | – | hold-out weighted F1 **0.901** (optimistic, see note) |
| `predict.train.read` / `infer` / `evaluate` | 19.2 + 23.6 + 1.6 | 4.4 % | – | 20,864 tiles; margin rule changed 2,191 tiles to Background |
| `predict.test.*` | 4.4 | 0.4 % | – | 4,096 tiles; margin rule changed 550 |
| `predict.grid` / `mark.test` | 0.1 + 5.0 | 0.5 % | – | 390 grid rows; 64 overlays |
| **Total** | **1,010.4** | 100 % | | |

¹ `cpu_s / wall_s` of the main process: ≈ 1 means one busy core; > 1 means native multithreading (OpenCV / BLAS);
< 1 means waiting (I/O).
² CV runs in joblib worker *processes*, whose CPU time is not counted in the main process. Use `resource_monitor.py` for those.

## Grouped view (Amdahl input)

| Group | Wall (s) | Share | Parallelisable? |
|---|---:|---:|---|
| Feature extraction (train + test) | 403.4 | 39.9 % | yes, embarrassingly parallel per image (E2, E6a) |
| RFE feature selection | 257.6 | 25.5 % | inside each forest only (E3a) |
| CSV text I/O (5 writes/parses + predict reads) | 238.9 | 23.6 % | remove rather than parallelise (E1b) |
| Model CV + fits | 73.7 | 7.3 % | partly parallel already (E3b, E3c, E4) |
| Prediction, evaluation, overlays, misc | 36.8 | 3.6 % | small (E8) |

Amdahl ceilings for the end-to-end run (`S_max = 1 / (1 − f)`):

| Parallelised part | f | Ceiling S_max |
|---|---:|---:|
| extraction only | 0.40 | **1.66×** |
| extraction + RFE | 0.65 | **2.89×** |
| extraction + RFE, with CSV I/O removed first (E1b: 239 s → ~10 s) | ≈ 0.85 of the new total | ≈ 6–7× |

This is the quantitative argument for the order in [HPC_IMPROVEMENTS.md §3](HPC_IMPROVEMENTS.md#3-recommended-order-amdahl-driven):
removing the I/O and the serial RFE matters more than adding cores to extraction alone.

## Model quality (baseline reference for the correctness gate)

| Metric | Value |
|---|---|
| Best model | SVC-RBF (C = 10, gamma = scale, probability) |
| CV weighted F1 (5-fold, train split) | 0.8847 ± 0.0080 |
| Hold-out weighted F1 / accuracy | **0.9014** / 0.9020 |
| Hold-out recall: Background / Ball / Bat / Stump | 0.80 / 0.97 / 0.89 / 0.95 |
| In-sample F1 on all 326 training images (with margin rule) | 0.954 |

The hold-out set contains SMOTE-generated samples and was used for feature selection (inherited from Sem-1),
so these numbers are optimistic. They are a **consistency reference** for the HPC work, not a generalisation
estimate. The correctness gate is "weighted F1 within ±0.01 of 0.9014 under identical settings".

## Observations that shape the HPC work

1. One core does almost everything: extraction and RFE together are 65 % of the time at CPU/wall ≈ 1.
2. A quarter of the run is text I/O of the same matrix. That is pure overhead, and it is CPU time spent
   formatting and parsing text (CPU/wall ≈ 0.95), not disk time.
   Classification per stage: [HPC_IMPROVEMENTS.md](HPC_IMPROVEMENTS.md#bound-classification-evidence).
3. **Thermal and power drift:** extraction throughput fell from 1.63 img/s (first 60 images) to ≈ 0.95 img/s
   (sustained), and to 0.75 img/s for the test split. The images are identical in size, so this is consistent with
   the 15 W CPU leaving turbo. Every benchmark needs warm-up and interleaving, and the report should mention it.
4. Peak memory (3.2 GB) is set by parsing the CSV, not by the models.
