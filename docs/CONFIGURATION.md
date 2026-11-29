# Configuration reference

Configuration is YAML, loaded into typed dataclasses (`src/cricket_detector/config.py`).

* **Unknown keys and wrong types are errors** (exit code 2), so typos never silently fall back to defaults.
* `extends: other.yaml` inherits from another file (deep merge).
* `-o dotted.key=value` overrides on the command line (repeatable). Values are parsed as YAML: `null`, `true`, `4`, `[test, train]`.
* Relative paths are resolved against `paths.root`, which is relative to the directory of the **top-level** config file.

HPC rule: **never edit `configs/default.yaml` for an experiment.** Use `-o`, or create
`configs/experiments/<id>.yaml` with `extends: ../default.yaml` and only the changed keys, so the baseline stays reproducible.

## Keys

### Top level

| Key | Default | Meaning |
|---|---|---|
| `random_state` | `42` | Seed for RFE forest, samplers, PCA, split, CV folds, models |

### `paths`

| Key | Default | Meaning |
|---|---|---|
| `root` | `..` | Repository root, relative to the config file |
| `train_images` | `data/raw/train` | Labelled training images |
| `test_images` | `data/raw/test` | Unlabelled test images |
| `annotations` | `data/annotations` | Folder of annotation CSVs (all merged) |
| `manifest` | `data/manifest.json` | SHA-256 data-freeze manifest |
| `processed` | `data/processed` | Feature tables |
| `artifacts` | `artifacts` | Model bundle, training report |
| `results` | `results` | Predictions, evaluation, grid CSV, `runs/` |
| `cache` | `data/cache` | Per-image feature cache (`features.cache: true`); safe to delete |
| `final` | `final` | `RESULTS.md` (the cumulative results document) and `run_history.jsonl` (one line per run). Committed. `RESULTS.md` links `HARDWARE.md` when that hand-written page is there |

The CLI options `--default` / `--augmented` replace `train_images`, `test_images` and `annotations` with the dataset's folders, and
`--img N|all` sets `data.train_subset` / `data.test_subset` (split in the dataset's train : test ratio). Every dataset + size except the
full default set appends `/<dataset>_<size>` (e.g. `augmented_500`) to `processed`, `artifacts` and `results`. `cricket-detector info --augmented --img 500`
shows the result without running anything. See [runbook/03_run_pipeline.md, 3.4](../runbook/03_run_pipeline.md#34-pick-the-dataset-and-size---default---augmented---img).

### `data`

| Key | Default | Meaning |
|---|---|---|
| `image_extensions` | `[.png, .jpg, .jpeg, .webp]` | Accepted image files |
| `train_subset` | `null` | Use only the first N labelled images (smoke tests, data-size scaling) |
| `test_subset` | `null` | Use only the first N test images |

### `storage`

How the feature tables (`features_train`, `features_test`, `train_labeled`) are kept on disk and in memory. The defaults
reproduce the baseline. `configs/experiments/e1_npy_float32.yaml` sets both HPC values.

| Key | Default (Sem-1) | Meaning / HPC relevance |
|---|---|---|
| `format` | `csv` | `csv`: one text table per file. `npy` (**E1b**): `<name>.npy` holds the feature matrix and `<name>.meta.npz` holds `image`, `tile_i`, `tile_j`, `y` and the feature names. No text conversion. `train_labeled.npy` is a hard link to `features_train.npy` when the label step drops no rows, so it costs no extra disk space. The extension of the file names follows this key |
| `dtype` | `float64` | Dtype of the feature matrix in memory and in the binary files (`npy`, and `npz` from `features.storage`). `float32` (**E1a = B4**) halves memory and disk. Results can change slightly, so check the F1 gate |

There are two binary formats for the same tables: `storage.format: npy` (above) and `features.storage: npz` (one `.npz`
file per table, see [`features`](#features)). Set at most one of them; setting both is a configuration error. With neither,
the tables are CSV. `cricket-detector info` shows the resulting file names.

Measured on the augmented images: CSV text takes 3.74 MB per image, float64 binary 1.68 MB, float32 binary 0.84 MB.
Predictions, grids and the submission file stay CSV in both formats.

### `training`

| Key | Default (Sem-1) | Meaning / HPC relevance |
|---|---|---|
| `test_size` | `0.2` | Hold-out fraction (stratified) |
| `cv_folds` | `5` | Stratified K-fold |
| `cv_scoring` | `f1_weighted` | CV metric used to pick the best model |
| `cv_n_jobs` | `-1` | Parallel CV folds (processes). **E3/E4 knob**; nests with RF `n_jobs`. With `schedule: concurrent`, the number of worker processes for all training tasks |
| `schedule` | `sequential` | `sequential`: each model's CV, then its final fit (Sem-1). `concurrent` (**A2**): every CV fold and the final fit of every model start together as one task list, and the loser's fit is discarded; one stage `train.models` replaces `train.cv.*` / `train.fit.*`. Same scores and model. [Plan](../runbook/OPTIMISATION_PLAN_AUGMENTED.md) |
| `use_pca` | `true` | Apply PCA after scaling |
| `pca_variance` | `0.95` | Fraction of variance kept |
| `feature_selection.method` | `hybrid` | `hybrid` (SelectKBest → RFE), `univariate`, `rfe`, `none` |
| `feature_selection.n_features` | `250` | Final number of features |
| `feature_selection.univariate_k` | `500` | SelectKBest size (hybrid) |
| `feature_selection.rfe_step` | `20` | Features removed per RFE iteration |
| `feature_selection.rfe_estimators` | `50` | Trees in the RFE forest |
| `feature_selection.rfe_n_jobs` | `null` | Threads for the RFE forest (Sem-1: 1 core). **E3a knob** |
| `feature_selection.rfe_background_sample` | `null` | **B3 (E11)**: the RFE forest is fitted on every object tile (ball, bat, stump) plus this many background tiles, drawn with the run's seed; `null` = all tiles (Sem-1). SelectKBest still scores all tiles. The selected features can change: gated |
| `sampling.strategy` | `borderline_smote` | `borderline_smote`, `smote`, `none` |
| `sampling.borderline_kind` | `borderline-2` | BorderlineSMOTE variant |
| `models.random_forest.enabled` | `true` | Include RandomForest |
| `models.random_forest.n_estimators` | `200` | Trees |
| `models.random_forest.max_depth` | `20` | Depth limit |
| `models.random_forest.min_samples_split` | `10` | |
| `models.random_forest.min_samples_leaf` | `4` | |
| `models.random_forest.class_weight` | `balanced` | |
| `models.random_forest.n_jobs` | `-1` | Threads per forest. **E3/E4 knob** |
| `models.svc.enabled` | `true` | Include SVC |
| `models.svc.kernel` / `C` / `gamma` | `rbf` / `10.0` / `scale` | |
| `models.svc.probability` | `true` | Needed for the margin rule; costs an internal 5-fold CV per fit. **E3c** |
| `models.svc.class_weight` | `balanced` | |
| `models.svc.cache_size` | `200` | Kernel cache in MB. **E3b knob** |
| `models.svc.cv_probability` | `true` | `false` (**A1 = E3c**): the CV folds skip libsvm's internal calibration, about 3–4× less work per fold. The CV scores use `predict`, so they stay identical; the final fit keeps `probability` |
| `models.svc.final_cache_size` | `null` | Kernel cache in MB for the final fit only (**A7**); `null` = `cache_size`. Speed only, same solution |
| `models.svc.calibration` | `libsvm` | **B1 (E9)**: `libsvm` = Sem-1 (every fit runs libsvm's internal 5-fold calibration). `cv_folds`: the model-selection CV folds also return their held-out one-vs-one decision values, pairwise Platt sigmoids are fitted on them and coupled like libsvm, and the final SVC is one plain fit. Same CV scores and `predict` labels; the probabilities move a little, so the margin rule can move tiles: gated. Also avoids scikit-learn's deprecated `probability=True` (removed in 1.11). [Plan](../runbook/OPTIMISATION_PLAN_AUGMENTED.md) |
| `models.svc.engine` | `libsvm` | **B5**: `sklearnex` uses the Intel Extension for Scikit-learn SVC (oneDAL, multi-threaded). Optional package: `pip install scikit-learn-intelex` (or `pip install -e .[intel]`). One call already uses all threads, so inference does not split it over processes; with `schedule: concurrent` each training task gets its thread share. Also try `schedule: sequential` with `cv_n_jobs: 1` (each fit on all threads). Different solver: gated |

`n_jobs` values: `null` = library default (1 for scikit-learn), `-1` = all logical cores, `k ≥ 1` = k workers. `0` is rejected.

### `features`

Feature extraction backend and its HPC options. Every default is the Sem-1 baseline; see
[runbook/RESULTS_LOG.md](../runbook/RESULTS_LOG.md) for measurements.

| Key | Default | Meaning |
|---|---|---|
| `backend` | `python` | `python` (Sem-1 descriptors) or `cpp` (C++/OpenMP library in `cpp/`, same features) |
| `n_threads` | `0` | `cpp` only: OpenMP threads per image. `N` = exactly N, `0` = all logical CPUs, `-k` = all but k. The presets use `-2` (leave two for the prefetch loaders), which suits any machine |
| `storage` | `csv` | Feature tables: `csv` or `npz` (binary, bit-exact, ~18× faster write). **E1b knob**. Not together with `storage.format: npy` (see [`storage`](#storage)); `storage.dtype` applies to it |
| `prefetch` | `0` | Images decoded and resized ahead in background threads; `0` = off, 2 is enough. **E1d knob** |
| `cache` | `false` | Reuse per-image features from `paths.cache` across runs. Keep off for benchmarks. **E1d knob** |
| `opencv_threads` | `null` | OpenCV's thread count during extraction (**A5**): `null` = OpenCV default, `0` = serial. Its per-tile calls are too small for its pool, whose threads then spin (VTune, 28 Nov). Same features |
| `overlap_python` | `false` | `cpp` only (**A6**): the edge and shape descriptors, which stay in Python, run in the prefetch loaders instead of on the main thread, overlapping the C++ core. Same features. Needs `prefetch` > 0 to overlap; choose `n_threads` / `prefetch` with `tools/profiling/extraction_split.py` |

Phase B presets (results change within the quality gate, outputs in their own folders):
`configs/experiments/augmented_phase_b.yaml` and `configs/experiments/smoke_phase_b.yaml` add B1–B4 to the Phase A
presets. Check a Phase B run against the Phase A run with `python tools/analysis/quality_gate.py`.

Ready-made presets with every adopted optimisation: `configs/experiments/optimised.yaml` (full data) and
`configs/experiments/smoke_optimised.yaml` (smoke subset, separate output folders).
`configs/experiments/augmented_optimised.yaml` extends `optimised.yaml`. Since 28 Nov they also set the Phase A keys
of the [plan](../runbook/OPTIMISATION_PLAN_AUGMENTED.md) (A1–A5, A7), except `overlap_python` (A6), which waits for its measurement.

### `inference`

| Key | Default | Meaning |
|---|---|---|
| `apply_margin_rule` | `true` | Enable the Sem-1 low-confidence rule |
| `min_confidence_margin` | `0.45` | If `P(top1) - P(top2) <= margin` → Background |
| `n_jobs` | `null` | Worker processes for inference (**A3**): the tiles are predicted in contiguous chunks and concatenated in order. `null` = one process. Same labels and probabilities. Models with their own thread pool (RandomForest) keep using it. Also used for the hold-out prediction in `train.evaluate` |
| `label_from` | `predict` | **B2**: `predict` = Sem-1 (raw label from the SVC's one-vs-one vote, then the probabilities: two passes over the support vectors). `proba`: the raw label is the most probable class, one pass. Also used in `train.evaluate`. The two rules disagree on a few tiles: gated |

### `marker`

| Key | Default | Meaning |
|---|---|---|
| `splits` | `[test]` | Splits that get overlay images |
| `alpha` | `140` | Fill transparency (0–255) |
| `font_size` | `40` | Cell-number font size |
| `draw_cell_numbers` | `true` | Draw 1–64 on cells |
| `n_jobs` | `null` | Worker processes, one overlay image per task (**A4**); `null` = one process. Same files |

### `runtime`

| Key | Default | Meaning |
|---|---|---|
| `log_level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` (`--log-level` overrides) |
| `record_runs` | `true` | Write `results/runs/<id>/run.json` and `run.log` |
| `progress_every` | `10` | Extraction progress log interval (images); `0` disables |
| `final_report` | `true` | After each recorded run, write `runs/<id>/summary.md`, add the run to `final/run_history.jsonl` and rebuild `final/RESULTS.md` |

## Environment variables

| Variable | Effect |
|---|---|
| `CRICKET_DETECTOR_CONFIG` | Default config path when `-c` is not given |
| `CRICKET_PROFILER` | Profiler label stored in `run.json` and `final/RESULTS.md` (`--profiler` overrides it). The wrappers in `tools/profiling/` and `tools/monitoring/` set it |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` | Native thread pools (BLAS / OpenMP). Unset means all cores. **Record them in every benchmark** (`run.json` does this automatically) |
| `LOKY_MAX_CPU_COUNT` | Upper bound for joblib/loky worker processes |
