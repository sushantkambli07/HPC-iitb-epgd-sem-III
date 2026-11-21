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

### `data`

| Key | Default | Meaning |
|---|---|---|
| `image_extensions` | `[.png, .jpg, .jpeg, .webp]` | Accepted image files |
| `train_subset` | `null` | Use only the first N labelled images (smoke tests, data-size scaling) |
| `test_subset` | `null` | Use only the first N test images |

### `training`

| Key | Default (Sem-1) | Meaning / HPC relevance |
|---|---|---|
| `test_size` | `0.2` | Hold-out fraction (stratified) |
| `cv_folds` | `5` | Stratified K-fold |
| `cv_scoring` | `f1_weighted` | CV metric used to pick the best model |
| `cv_n_jobs` | `-1` | Parallel CV folds (processes). **E3/E4 knob**; nests with RF `n_jobs` |
| `use_pca` | `true` | Apply PCA after scaling |
| `pca_variance` | `0.95` | Fraction of variance kept |
| `feature_selection.method` | `hybrid` | `hybrid` (SelectKBest → RFE), `univariate`, `rfe`, `none` |
| `feature_selection.n_features` | `250` | Final number of features |
| `feature_selection.univariate_k` | `500` | SelectKBest size (hybrid) |
| `feature_selection.rfe_step` | `20` | Features removed per RFE iteration |
| `feature_selection.rfe_estimators` | `50` | Trees in the RFE forest |
| `feature_selection.rfe_n_jobs` | `null` | Threads for the RFE forest (Sem-1: 1 core). **E3a knob** |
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

`n_jobs` values: `null` = library default (1 for scikit-learn), `-1` = all logical cores, `k ≥ 1` = k workers. `0` is rejected.

### `inference`

| Key | Default | Meaning |
|---|---|---|
| `apply_margin_rule` | `true` | Enable the Sem-1 low-confidence rule |
| `min_confidence_margin` | `0.45` | If `P(top1) - P(top2) <= margin` → Background |

### `marker`

| Key | Default | Meaning |
|---|---|---|
| `splits` | `[test]` | Splits that get overlay images |
| `alpha` | `140` | Fill transparency (0–255) |
| `font_size` | `40` | Cell-number font size |
| `draw_cell_numbers` | `true` | Draw 1–64 on cells |

### `runtime`

| Key | Default | Meaning |
|---|---|---|
| `log_level` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` (`--log-level` overrides) |
| `record_runs` | `true` | Write `results/runs/<id>/run.json` and `run.log` |
| `progress_every` | `10` | Extraction progress log interval (images); `0` disables |

## Environment variables

| Variable | Effect |
|---|---|
| `CRICKET_DETECTOR_CONFIG` | Default config path when `-c` is not given |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` | Native thread pools (BLAS / OpenMP). Unset means all cores. **Record them in every benchmark** (`run.json` does this automatically) |
| `LOKY_MAX_CPU_COUNT` | Upper bound for joblib/loky worker processes |
