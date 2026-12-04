# Cricket Object Detector — HPC Capstone (Group 03)

Tile-level detection of **ball, bat and stump** in cricket images using
hand-crafted features (HOG, LBP, HSV, edge, shape, statistics, Gabor) and
classical classifiers (RandomForest / SVC-RBF).

This repository is the **production refactor of our Sem-1 Jupyter notebooks**
and the **measured baseline** for the Sem-III *HPC for AI/ML* capstone. Our goal
in the capstone is to make model training faster using HPC techniques, while
keeping model quality the same.

![System architecture](docs/architecture/diagrams/system_architecture.png)

## Highlights

* **One command end to end:** `cricket-detector run-all` runs extract → label → train → predict → mark.
* **Features identical to Sem-1:** checked against the Sem-1 feature CSV (differences ≤ 1e-11, i.e. CSV round-off).
* **Data freeze:** `data/manifest.json` stores a SHA-256 hash for every image, and `verify-data` detects drift.
* **Observability built in:** every command writes `results/runs/<id>/run.json` with per-stage wall time, CPU time, peak RSS, environment and config.
* **HPC toolkit** in [`tools/`](tools/README.md): profilers, resource monitor, benchmark runner, scaling analysis, MPI checks.
* **C++/OpenMP feature backend** in [`cpp/`](cpp/README.md): same features as Python (verified), 2-3x faster
  extraction; build with `cpp\build.bat`, switch with `-o features.backend=cpp` or `run.bat smoke --cpp`.
* **Binary feature storage (E1b):** `-o features.storage=npz` stores the feature tables as `.npz` instead of CSV
  (much faster write/read, bit-exact). The submission grid stays CSV.
* **Prefetch + feature cache (E1d):** `-o features.prefetch=2` decodes/resizes the next images in background
  threads; `-o features.cache=true` reuses per-image features across runs (`data/cache/`). Both off by default.
* **Optimised presets:** `configs/experiments/smoke_optimised.yaml` (225 + 56 augmented images),
  `augmented_optimised.yaml` (full augmented set) and `optimised.yaml` (raw set) turn on every adopted optimisation
  (C++ backend, .npz, prefetch, parallel RFE trees) with the same model settings as their baselines.
* **Full benchmark on any laptop:** `.\tools\benchmarking\full_comparison.ps1 -Label <machine>`.
* **Tests:** 30 pytest tests, including a synthetic end-to-end run (+ tests for the C++ backend, storage,
  prefetch/cache).

## One-click runner with optimisation flags (Windows)

`run.bat <mode> [flags]`. The mode picks the images, and the flags pick which optimisations are on. 9eoAy-B26BG-LwMhF-T9518

| Mode | Images | Config |
|---|---|---|
| `smoke` | 225 train + 56 test augmented (~10 min baseline) | `configs/smoke.yaml` |
| `all` | 2,282 train + 576 test augmented (~3 h baseline) | `configs/experiments/augmented_baseline.yaml` |
| `full` | 326 train + 64 test original Sem-1 images | `configs/default.yaml` |

| Flag | Optimisation |
|---|---|
| *(none)* | unoptimised Python baseline |
| `--cpp` | C++/OpenMP feature extraction |
| `--npz` | binary `.npz` feature tables instead of CSV |
| `--prefetch` | load + resize the next 2 images in background threads |
| `--opt` | shortcut for `--cpp --npz --prefetch` |
| `--rfe` | feature-selection (RFE) forest on all cores |
| `--cache` | reuse per-image features across runs (development only, not for timings) |
| `--gprof` | after the pipeline, gprof report of the C++ feature code (needs MinGW `g++` + `gprof`; see `cpp/README.md`) |
| `--dry-run` | print the pipeline command and stop |

```bat
run.bat smoke            :: 1. Python baseline
run.bat smoke --cpp      :: 2. C++/OpenMP feature extraction only
run.bat smoke --opt      :: 3. C++/OpenMP + binary storage + prefetch
run.bat all --opt        :: any of the above on the full augmented set
run.bat smoke --opt train,predict -o training.cv_n_jobs=1   :: some stages, extra overrides
```

Each combination writes to its own folders (`results/<mode>_<flags>/`, e.g. `results/smoke_cpp_npz_prefetch/`),
so runs never overwrite each other. The stage timings are in `results/<tag>/runs/<run_id>/run.json`.
Step-by-step instructions, timing hygiene and troubleshooting: [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Quick start (Windows PowerShell)

```powershell
# 1. Environment (Python 3.11-3.13; 3.13 tested)
.\scripts\setup_env.ps1
.\.venv\Scripts\Activate.ps1

# 2. Data: copy the labelled Sem-1 images (read-only source) + write the manifest
cricket-detector prepare-data `
    --train-source <path-to-sem1>\group_03\input\train_images `
    --test-source  <path-to-sem1>\group_03\input\test_images
cricket-detector verify-data

# 3. Run everything (about 10-20 min on a laptop; configs/smoke.yaml (225 + 56 augmented images) takes about 10 min)
cricket-detector run-all
```

Linux / WSL / cluster: `scripts/setup_env.sh` then `scripts/run_pipeline.sh`.

### Outputs

| Path | Content |
|---|---|
| `results/group_03_output.csv` | Submission grid: `ImageFileName, TrainOrTest, c01…c64` (0 Background, 1 Ball, 2 Bat, 3 Stump) |
| `results/predictions/` | Per-tile predictions with class probabilities |
| `results/evaluation/<split>/` | Metrics, classification report, confusion matrices, ROC curves |
| `results/marked/test/` | Images with the predicted cells overlaid |
| `artifacts/model_bundle.joblib` | Selector + scaler + PCA + model (+ `training_report.json`) |
| `results/runs/<run_id>/run.json` | Stage timings and environment, used as input by the HPC tools |

## Commands

| Command | Purpose |
|---|---|
| `info` | Resolved config, dataset counts, environment |
| `prepare-data` / `verify-data` | Build the frozen dataset + manifest / check it |
| `extract --split train\|test\|all` | Hand-crafted features → `data/processed/features_<split>.csv` |
| `label` | Attach annotations → `train_labeled.csv` |
| `train` | Feature selection, rebalancing, PCA, 5-fold CV of RF and SVC, save the best |
| `predict --split …` | Predictions, evaluation (labelled splits), submission grid |
| `mark` | Overlay images |
| `run-all [--stages …]` | Run the stages in order |
| `report [--import-runs]` | Rebuild `final/RESULTS.md` from the run ledger (it is also rebuilt after every run) |
| `annotate` | 8×8 tagging GUI (tkinter) |

All commands accept `-c <config.yaml>` and repeatable `-o key=value` overrides, for example
`cricket-detector train -o training.feature_selection.rfe_n_jobs=4`.

Pipeline commands also pick the data and its size: `--default` (326 + 64 original photos) or `--augmented`
(2,282 + 576 augmented copies), and `--img N|all`, for example `cricket-detector run-all --augmented --img 500`.
Each dataset + size writes to its own folders (`results/augmented_500`, ...). Every run writes `summary.md` and
updates [`final/RESULTS.md`](final/RESULTS.md), the single document of all runs and learnings.

## Repository layout

```
configs/            default.yaml (Sem-1 baseline settings), smoke.yaml
data/annotations/   our tile labels (committed)        data/raw/ (images, git-ignored)
data/manifest.json  SHA-256 data freeze (committed)
src/cricket_detector/
    features/       tiling + 7 descriptors (feature contract)
    data/           annotations, labelling, preparation, atomic I/O
    modeling/       selection, sampling, models, trainer, bundle
    inference/      predictor, evaluation, grid output, overlays
    annotation/     tkinter tagger
    pipeline.py     stage orchestration     cli.py   command line
    observability.py logging + run records
tools/              HPC toolkit (system, profiling, monitoring, benchmarking, analysis, mpi)
scripts/            setup / run helpers (.ps1 and .sh)
tests/              pytest suite
docs/               architecture, user guide, HPC docs, submission guide
```

## Documentation

| Topic | Document |
|---|---|
| **Presenter app: the whole project as a guided walkthrough, with the deck and a live demo** | [presenter/README.md](presenter/README.md) |
| **Runbook: rerun, profile and measure, step by step** | [runbook/README.md](runbook/README.md) |
| Architecture (+ diagram, stage contracts) | [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md) |
| Running the project, troubleshooting | [docs/USER_GUIDE.md](docs/USER_GUIDE.md) |
| Every configuration key | [docs/CONFIGURATION.md](docs/CONFIGURATION.md) |
| Dataset, annotation format, data cautions | [docs/DATA.md](docs/DATA.md) |
| Notebook → module mapping, intentional differences | [docs/NOTEBOOK_MIGRATION.md](docs/NOTEBOOK_MIGRATION.md) |
| Development, tests, conventions | [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) |
| **HPC: what can be improved** | [docs/hpc/HPC_IMPROVEMENTS.md](docs/hpc/HPC_IMPROVEMENTS.md) |
| **HPC target architecture** (+ diagram) | [docs/hpc/HPC_ARCHITECTURE.md](docs/hpc/HPC_ARCHITECTURE.md) |
| Benchmarking methodology | [docs/hpc/BENCHMARKING_METHODOLOGY.md](docs/hpc/BENCHMARKING_METHODOLOGY.md) |
| Baseline measurements | [docs/hpc/BASELINE_RESULTS.md](docs/hpc/BASELINE_RESULTS.md) |
| 2-week project plan | [docs/hpc/PROJECT_PLAN.md](docs/hpc/PROJECT_PLAN.md) |
| HPC toolkit | [tools/README.md](tools/README.md) |
| **MPI plan** (distributed memory, Phase D) | [runbook/MPI_PLAN.md](runbook/MPI_PLAN.md) |
| **MPI across two laptops**, step by step (Wi-Fi works; no Ethernet needed) | [runbook/08_mpi_two_laptops.md](runbook/08_mpi_two_laptops.md) |
| **MPI on one laptop with Docker Desktop** (containers as nodes; correctness and communication cost, not speed) | [runbook/09_mpi_docker_desktop.md](runbook/09_mpi_docker_desktop.md) |
| **Submission and evaluation alignment** | [docs/submission/SUBMISSION_GUIDE.md](docs/submission/SUBMISSION_GUIDE.md) |

## Important cautions

* **Images are not in Git.** They were scraped from public sites (ESPNcricinfo, Pexels) and may be
  copyrighted, and GitHub rejects files larger than 100 MB. Share them through the course channel only.
* **Model bundles are pickles.** Load only bundles you produced yourself (pickle can execute code).
* **Hold-out metrics are optimistic.** Selection, SMOTE and PCA are fitted before the train/test split,
  exactly as in Sem-1. We kept this deliberately so the baseline stays comparable;
  see [docs/NOTEBOOK_MIGRATION.md](docs/NOTEBOOK_MIGRATION.md).
* **Benchmark rules.** Plug in the laptop, use one machine for numbers you compare, and run warm-up + 3 repeats
  ([methodology](docs/hpc/BENCHMARKING_METHODOLOGY.md)).

## Team

Group 03, IIT Bombay EPGD (Sem III, HPC for AI/ML). Team members and roles are listed in
[docs/hpc/PROJECT_PLAN.md](docs/hpc/PROJECT_PLAN.md#team-roles).
