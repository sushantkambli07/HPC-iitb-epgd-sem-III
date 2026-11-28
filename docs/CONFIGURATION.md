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
| `cv_n_jobs` | `-1` | Parallel CV folds (processes). **P7 knob**; nests with RF `n_jobs` |
| `cv_svc_calibration` | `true` | **P5.** `false`: CV fits use an SVC without the hidden Platt calibration (identical CV scores, ≈ 4× cheaper); the final model keeps `probability: true` |
| `cv_flat` | `false` | **P6.** `true`: one (model × fold) task list in a single pool instead of one CV run per model; one stage `train.cv` |
| `refit_only_best` | `false` | **P5b.** `true`: after CV, refit only the winning model |
| `use_pca` | `true` | Apply PCA after scaling |
| `pca_variance` | `0.95` | Fraction of variance kept |
| `feature_selection.method` | `hybrid` | `hybrid` (SelectKBest → RFE), `univariate`, `rfe`, `none` |
| `feature_selection.n_features` | `250` | Final number of features |
| `feature_selection.univariate_k` | `500` | SelectKBest size (hybrid) |
| `feature_selection.rfe_step` | `20` | Features removed per RFE iteration |
| `feature_selection.rfe_estimators` | `50` | Trees in the RFE forest |
| `feature_selection.rfe_n_jobs` | `null` | Threads for the RFE forest (Sem-1: 1 core). **P4 knob** |
| `sampling.strategy` | `borderline_smote` | `borderline_smote`, `smote`, `none` |
| `sampling.borderline_kind` | `borderline-2` | BorderlineSMOTE variant |
| `models.random_forest.enabled` | `true` | Include RandomForest |
| `models.random_forest.n_estimators` | `200` | Trees |
| `models.random_forest.max_depth` | `20` | Depth limit |
| `models.random_forest.min_samples_split` | `10` | |
| `models.random_forest.min_samples_leaf` | `4` | |
| `models.random_forest.class_weight` | `balanced` | |
| `models.random_forest.n_jobs` | `-1` | Threads per forest. **P7 knob** |
| `models.svc.enabled` | `true` | Include SVC |
| `models.svc.kernel` / `C` / `gamma` | `rbf` / `10.0` / `scale` | |
| `models.svc.probability` | `true` | Needed for the margin rule; costs an internal 5-fold CV per fit (see `cv_svc_calibration`, P5) |
| `models.svc.class_weight` | `balanced` | |
| `models.svc.cache_size` | `200` | Kernel cache in MB, per process. **S6 knob** |

`n_jobs` values: `null` = library default (1 for scikit-learn), `-1` = all logical cores, `k ≥ 1` = k workers. `0` is rejected.

### `inference`

| Key | Default | Meaning |
|---|---|---|
| `apply_margin_rule` | `true` | Enable the Sem-1 low-confidence rule |
| `min_confidence_margin` | `0.45` | If `P(top1) - P(top2) <= margin` → Background |
| `n_jobs` | `1` | **I1.** Threads for block-parallel `predict` / `predict_proba` (`-1` = all logical CPUs). libsvm releases the GIL |
| `block_size` | `4096` | **I1.** Tiles per block; capped at ⌈tiles / threads⌉ so every thread gets work |

### HPC sections: `features`, `execution`, `storage`

Defaults reproduce the Sem-1 baseline; `configs/hpc.yaml` switches everything on. IDs refer to
[`docs/hpc/HPC_OPTIMIZATION_PLAN.md`](hpc/HPC_OPTIMIZATION_PLAN.md); concepts and profiling evidence per key are in
[`docs/hpc/HPC_CONCEPTS_IN_CODE.md`](hpc/HPC_CONCEPTS_IN_CODE.md).

| Key | Default | Meaning |
|---|---|---|
| `features.lean` | `false` | **S1.** Gabor kernels built once per process; uint8 and HSV computed once per image (bit-identical) |
| `features.contiguous_tiles` | `false` | **S2.** Copy each tile into contiguous memory before the descriptors (bit-identical) |
| `execution.backend` | `serial` | `serial` (baseline) · `process` (**P1** process pool) · `mpi` (**M1**, run under `mpiexec`) |
| `execution.workers` | `null` | Pool size; `null`/`-1` = physical cores |
| `execution.schedule` | `dynamic` | `static` (p contiguous blocks) · `dynamic` (tasks of `chunksize`) · `guided` (decreasing tasks) |
| `execution.chunksize` | `1` | Images per task (dynamic) / minimum task size (guided) |
| `execution.shared_memory` | `true` | **P2.** Workers write rows into one shared matrix instead of pickling results back |
| `execution.inner_threads` | `1` | **P3.** OpenCV / BLAS threads per worker (`null` = library default, oversubscribes) |
| `execution.mpi_gather` | `gatherv` | **M2.** `gatherv` (contiguous buffers) or `pickle` (lowercase `gather`) |
| `storage.format` | `csv` | **S4.** `csv` (baseline text) or `npy` (binary matrix + `.meta.csv`; `label` writes `train_labeled.meta.csv` only) |
| `storage.dtype` | `float64` | **S3.** `float32` halves storage and memory (npy only; gated on F1) |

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
