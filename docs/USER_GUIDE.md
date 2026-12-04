# User Guide

## 1. Prerequisites

| Need | Version / note |
|---|---|
| Python | 3.11 – 3.13 (3.13.5 tested). The Sem-1 pins (`numpy 1.26.4`) do **not** install on 3.14 |
| OS | Windows 10/11 (primary), Linux, WSL2, macOS |
| RAM | 8 GB minimum, 16 GB recommended (the full feature table is ≈ 0.55 GB as float64 in memory) |
| Disk | ≈ 3 GB free (images 174 MB + feature CSVs + results) |
| Optional | Microsoft MPI / OpenMPI for MPI experiments ([tools/mpi/README.md](../tools/mpi/README.md)) |

## 2. Install

```powershell
.\scripts\setup_env.ps1            # creates .venv, installs package + dev + HPC extras
.\scripts\setup_env.ps1 -Locked    # same, with the exact tested versions (requirements-lock.txt)
.\.venv\Scripts\Activate.ps1
cricket-detector --version
python tools/system/check_environment.py
```

Manual alternative: `py -3.13 -m venv .venv`, then `pip install -e ".[dev]"`, then `pip install -r requirements-hpc.txt`.

## 3. Prepare the data (once per machine)

The images are **not** in Git (see [DATA.md](DATA.md)). Copy them from the Sem-1 project folders:

```powershell
cricket-detector prepare-data `
    --train-source "<sem1>\group_03\input\train_images" `
    --test-source  "<sem1>\group_03\input\test_images"
cricket-detector verify-data        # must print "Dataset matches the manifest"
```

* Only images listed in `data/annotations/*.csv` are copied for training (326). Add `--include-unlabelled`
  to copy the others too; they are still never used for training.
* The source folders are only read. Existing identical files are skipped; files with different content cause an error
  unless you pass `--overwrite`.
* `--dry-run` shows what would happen.

If `verify-data` fails on a teammate's machine, the datasets differ, so **do not compare benchmark numbers** until it passes.

## 4. Run

```powershell
cricket-detector run-all                          # full pipeline, baseline settings
cricket-detector run-all -c configs/smoke.yaml    # 225 train + 56 test augmented images, about 10 minutes, separate output folders
cricket-detector run-all --stages train,predict   # re-use existing features
cricket-detector run-all --augmented --img 500    # 500 augmented images (399 train + 101 test) -> results/augmented_500
cricket-detector run-all --augmented --img all    # all 2,282 + 576 augmented images (needs ~21 GB RAM, see the runbook)
cricket-detector run-all --default --img 100      # 100 of the original photos -> results/default_100
cricket-detector info --augmented --img 500       # what a selection means, without running anything
```

`--default` / `--augmented` pick the images, `--img N|all` the total number (split train : test in the dataset's ratio). Each dataset + size
has its own output folders; only the full default set uses the baseline folders. Every run writes `summary.md` next to its `run.json` and
updates **`final/RESULTS.md`**, the single document with all runs, comparisons and your learnings (`cricket-detector report` rebuilds it).

Individual stages:

```powershell
cricket-detector extract --split all
cricket-detector label
cricket-detector train
cricket-detector predict --split all
cricket-detector mark                 # test split (config marker.splits); add --split train for train
```

Change any setting without editing files:

```powershell
cricket-detector train -o training.cv_n_jobs=1 -o training.models.svc.cache_size=1000
```

## 5. Outputs

| File | Description |
|---|---|
| `data/processed/features_{train,test}.csv` | 64 rows per image, 3,290 feature columns |
| `data/processed/train_labeled.csv` | Training features + `y` |
| `artifacts/model_bundle.joblib` | Fitted selector, scaler, PCA and best model + metadata |
| `artifacts/training_report.json` | CV scores of each model, hold-out metrics, class distributions |
| `artifacts/confusion_matrix*.png`, `classification_report.txt` | Hold-out evaluation |
| `results/predictions/predictions_<split>.csv` | `image, tile_i, tile_j, prediction, prediction_raw, [true_label, correct], prob_class_0..3, confidence` |
| `results/evaluation/train/` | Metrics, per-class table, confusion matrices, ROC, distributions. **In-sample:** these images were used for training |
| `results/group_03_output.csv` | Submission grid (Train rows, then Test rows) |
| `results/marked/test/marked_*.png` | Overlays (green Ball, red Bat, blue Stump) |
| `results/runs/<run_id>/run.json`, `run.log` | Timings, environment, config snapshot, dataset + size, profiler label, log |
| `results/runs/<run_id>/summary.md` | One-page summary of the run |
| `final/RESULTS.md`, `final/run_history.jsonl` | All runs in one document (rebuilt after every run) and the one-line-per-run ledger. Committed |
| `final/HARDWARE.md` | The machine behind the numbers: cores, caches, memory, storage, and what they mean for the speedups. Written by hand, linked from `RESULTS.md` |

`prediction_raw` is the model output and `prediction` is the value after the confidence-margin rule
(if `top1 - top2 <= 0.45`, the tile is set to Background, as in Sem-1).

## 6. Annotating new images

```powershell
cricket-detector annotate --images data/raw/new --output data/annotations/batch_03.csv
```

* Pick a category and click cells. Clicking a cell again with the same category removes the tag.
* **Save & Next** appends one row and writes a preview to `results/annotated/`.
* Images already in the output CSV are skipped, so you can stop and resume.
* Every `*.csv` in `data/annotations/` is merged. The same image in two files is an error, so labels stay unambiguous.
* After adding labels, run `prepare-data` again (manifest) and re-run the pipeline.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `Configuration error: Unknown key(s)` | Typo in YAML / `-o` key; see [CONFIGURATION.md](CONFIGURATION.md) |
| `Image directory not found ... Run prepare-data` | Run step 3 |
| `Required file not found: ...features_train.csv` | Run `extract` (and `label`) before `train` |
| `Oversampling failed ... SMOTE neighbourhood` | Too few object tiles (tiny `train_subset`); use ≥ 40 images |
| `Bundle was trained with feature spec ...` | Model from an older feature definition; run `train` again |
| `FutureWarning: The probability parameter was deprecated in 1.9` | Harmless on scikit-learn 1.9/1.10; the dependency is capped below 1.11. Migration: `CalibratedClassifierCV(SVC(), ensemble=False)` |
| Very slow / laptop hot | Plug in; close other apps; use `configs/smoke.yaml` while developing |
| `MemoryError` while reading CSV | Close other programs; the CSV parse needs several × the 0.55 GB matrix. Or use the binary float32 storage: `-c configs/experiments/e1_npy_float32.yaml` (HPC items E1a + E1b) |
| `OSError: [Errno 28] No space left on device` | The disk is full. CSV feature files take 3.7 MB per image, and training images are written twice. Free space, use a smaller `--img`, or use `-c configs/experiments/e1_npy_float32.yaml` (about 4.4× smaller, no second copy) |
| PowerShell blocks `.ps1` | `Set-ExecutionPolicy -Scope Process Bypass` |

Exit codes: `0` success, `1` runtime failure (details in the log and in `run.json` → `error`), `2` configuration error.
