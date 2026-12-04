# Architecture

![System architecture](diagrams/system_architecture.png)

Source: [`diagrams/system_architecture.svg`](diagrams/system_architecture.svg) (vector; edit this file and re-export the PNG, see [Diagram maintenance](#diagram-maintenance)).

## 1. Context

The system turns cricket photographs into an **8×8 grid of class labels**:
0 Background, 1 Ball, 2 Bat, 3 Stump. Every image is resized to 800×600 and cut into 64 tiles.
Each tile is described by 3,290 hand-crafted features and classified by a classical model.
CNNs are deliberately not used; that was a constraint of the Sem-1 assignment.

The code base has two roles:

1. **Product.** It is a reproducible, testable pipeline that replaces the 9 Sem-1 notebooks.
2. **HPC baseline.** It is a serial reference implementation that is instrumented per stage, so that
   the HPC improvements ([HPC_IMPROVEMENTS.md](../hpc/HPC_IMPROVEMENTS.md)) can be measured against it.

## 2. Layers and colour coding

| Layer (colour) | Components | Responsibility |
|---|---|---|
| Interface (slate) | `cli.py`, annotation GUI, `configs/*.yaml`, `scripts/` | How people and automation invoke the system |
| Inputs: data (blue) | Sem-1 folders (external, read-only), `data/raw/`, `data/annotations/` | Raw images and our labels |
| Inputs: domain contracts (rose) | `constants.py`, `features/descriptors.py` | Feature layout, class map, grid format. Changing these invalidates models |
| Processing pipeline (green) | `pipeline.py` stages 1–6 | Pure processing: files in, files out |
| Storage (purple / orange) | `data/processed/`, `artifacts/`, `results/` | Persisted intermediate state and deliverables |
| Observe (teal) | `observability.py`, `tools/`, `tests/` | Timing, logs, profiling, QA |

## 3. Stage contracts

Each stage is a CLI command. It only communicates with the others through files, so any stage can be
re-run, benchmarked or replaced (for example by a parallel backend) on its own.

| # | Stage / command | Reads | Writes | Module |
|---|---|---|---|---|
| 1 | `prepare-data` | external image folders, `data/annotations/` | `data/raw/{train,test}/`, `data/manifest.json` | `data/preparation.py` |
| – | `verify-data` | `data/raw/`, manifest | – (exit code) | `data/preparation.py` |
| 2 | `extract` | `data/raw/*`, annotations (train image list) | `data/processed/features_{train,test}.csv` | `features/` |
| 3 | `label` | `features_train.csv`, annotations | `data/processed/train_labeled.csv` | `data/labeling.py` |
| 4 | `train` | `train_labeled.csv` | `artifacts/model_bundle.joblib`, `training_report.json`, plots | `modeling/` |
| 5 | `predict` | `train_labeled.csv`, `features_test.csv`, bundle | `results/predictions/`, `results/evaluation/`, `results/group_03_output.csv` | `inference/` |
| 6 | `mark` | `group_03_output.csv`, images | `results/marked/<split>/` | `inference/marker.py` |

### Feature table schema

`image, tile_i, tile_j, [y], x_hog_0 … x_hog_3167, x_lbp_0 … x_lbp_27, x_hsv_color_0 … x_hsv_color_56,
x_edge_0 … x_edge_8, x_shape_0 … x_shape_4, x_stats_0 … x_stats_6, x_gabor_0 … x_gabor_15`

`tile_i` is the row (top to bottom) and `tile_j` the column (left to right). This is the same convention
as the annotation tool and the `c01…c64` grid (row-major).

### Training flow (stage 4)

```mermaid
flowchart LR
    A[train_labeled.csv<br/>N tiles x 3,290] --> B[SelectKBest f_classif<br/>k = 500]
    B --> C[RFE RandomForest 50 trees<br/>step 20 to 250 features]
    C --> D[RandomUnderSampler<br/>background = #objects]
    D --> E[BorderlineSMOTE<br/>borderline-2]
    E --> F[RobustScaler]
    F --> G[PCA 95% variance]
    G --> H[stratified 80/20 split]
    H --> I1[5-fold CV RandomForest]
    H --> I2[5-fold CV SVC-RBF]
    I1 --> J{best mean<br/>weighted F1}
    I2 --> J
    J --> K[model_bundle.joblib]
```

### Inference flow (stage 5)

```mermaid
flowchart LR
    F[features table] --> S[selector chain] --> SC[scaler] --> P[PCA] --> M[model.predict / predict_proba]
    M --> R{top1 - top2 <= 0.45?}
    R -- yes --> Z[Background 0]
    R -- no --> Y[predicted class]
    Z --> G[grid c01..c64]
    Y --> G
```

## 4. Cross-cutting design decisions

| Concern | Decision | Why |
|---|---|---|
| Reproducibility | Fixed `random_state` (42) everywhere, frozen dataset with SHA-256 manifest, config snapshot in every `run.json` | Benchmark comparisons are only meaningful on identical inputs |
| Configuration | Typed dataclasses from YAML, `extends`, `-o` overrides; unknown keys and wrong types fail fast | HPC experiments change one knob at a time without editing files |
| File safety | Every write is atomic (temporary file + `os.replace`) | An interrupted run never leaves a half-written 1 GB CSV |
| Data integrity | Annotation validation (unknown tags, out-of-grid cells, duplicate images, conflicting cells) | Silent label errors are the costliest ML bug |
| Unlabelled images | Never used for training (Sem-1 labelled them all-background) | Wrong labels would poison training |
| Model packaging | One bundle with feature columns, class map, feature-spec version, scikit-learn version | Detects mismatched models instead of silently mis-predicting |
| Inference input | Columns are re-ordered to the training order by name | Sem-1 relied on column position |
| Headless | Matplotlib `Agg`; tkinter imported only by `annotate` | Runs on servers and cluster nodes |
| Error handling | Typed exceptions; CLI exit codes 0 success / 1 runtime failure / 2 config error; failures recorded in `run.json` | Scriptable and debuggable |
| Observability | `RunRecorder` times every stage (wall, CPU, RSS) | Provides the baseline numbers for the HPC project |
| Parallelism | Baseline keeps Sem-1 settings (RF `n_jobs=-1`, CV `n_jobs=-1`, RFE serial, serial extraction) and exposes them as config knobs | The HPC work starts from a faithful reference |

## 5. Extension points (used by the HPC work)

| Extension | Where | Notes |
|---|---|---|
| Parallel extraction backend | `features/extractor.py::extract_dataset` | `extract_image_features(path)` is a pure function, the unit of work for pools and MPI ranks |
| Storage format | `data/io.py`, `AppConfig.features_file` | `storage.format`: CSV (baseline) or `.npy` + `.meta.npz` (E1b); `storage.dtype`: float64 or float32 (E1a) |
| Training parallelism | `config.training.*n_jobs*`, `svc.cache_size` | Already configurable, no code change needed |
| New experiments | `tools/benchmarking/experiments.yaml` | Each entry is a command + overrides + sweeps |

Target state: [docs/hpc/HPC_ARCHITECTURE.md](../hpc/HPC_ARCHITECTURE.md).

## 6. Security and compliance notes

* Images can be copyrighted (scraped). They are git-ignored, and the manifest stores names and hashes only, never paths.
* Pickle and joblib files can execute code when loaded. Only load bundles produced by this pipeline.
* No network access at run time; no credentials anywhere in the repo.
* `tools/` write anonymised machine IDs (SHA-256 prefix of the host name), not host names.

## Diagram maintenance

The SVGs are hand-authored, so they stay crisp at any zoom level and are easy to diff. To regenerate a PNG
(used in slides) after editing:

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless=new --disable-gpu `
  --hide-scrollbars --screenshot="$PWD\docs\architecture\diagrams\system_architecture.png" `
  --window-size=1560,1000 "file:///$PWD/docs/architecture/diagrams/system_architecture.svg"
```

Colour palette (consistent across both diagrams):

| Meaning | Fill | Stroke |
|---|---|---|
| Interface | `#ECEFF1` | `#546E7A` |
| Data input | `#E3F2FD` | `#1E88E5` |
| Domain contract | `#FCE4EC` | `#D81B60` |
| Compute stage | `#E8F5E9` | `#43A047` |
| Persisted artifact | `#F3E5F5` | `#8E24AA` |
| Result / deliverable | `#FFF3E0` | `#EF6C00` |
| Observability / measurement | `#E0F2F1` | `#00897B` |
| Distributed memory (HPC diagram) | `#EDE7F6` | `#5E35B1` |
| Unchanged baseline (HPC diagram) | `#F5F5F5` | `#9E9E9E` |
