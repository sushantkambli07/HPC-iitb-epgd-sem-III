# Step 3: Run the pipeline (tests, then smoke, then the full run)

**Time:** tests about 40 s, smoke 1.5 to 3 min, full run 17 to 25 min.
**Done when:** the full run ends with `Run record: ...run.json` and `check_run.py` says `Result: OK`.

Always go in this order. Each step is a cheaper check of the next one.

## 3.0 One command for everything

```powershell
.\runbook\scripts\rerun_all.ps1                  # preflight, env check, verify-data, tests, smoke, full, reports
.\runbook\scripts\rerun_all.ps1 -SkipFull        # everything except the long full run (~5 min)
```

Linux/WSL: `runbook/scripts/rerun_all.sh [--skip-tests] [--skip-smoke] [--skip-full]`.
The script stops at the first failing step and prints a summary. The sections below do the same steps by hand.

## 3.1 Tests

```powershell
python -m pytest -q                  # 57 tests, ~45 s, includes a synthetic end-to-end run
python -m pytest -q -m "not slow"    # 55 tests, skips the two end-to-end tests (~12 s)
```

Expected: `57 passed`, with a few known scikit-learn warnings
(`FutureWarning: The probability parameter was deprecated in 1.9`). They are harmless, because the dependency is capped below 1.11.

## 3.2 Smoke run (60 training images, 6 test images)

```powershell
cricket-detector run-all -c configs/smoke.yaml
python runbook/scripts/check_run.py -c configs/smoke.yaml
```

* Writes to **separate folders** (`data/processed/smoke/`, `artifacts/smoke/`, `results/smoke/`), so it never touches the baseline outputs.
* Reference: best model **SVC-RBF**, hold-out weighted F1 **0.8652**. The pipeline is deterministic, so a correct
  rerun reproduces this value to all printed digits.

## 3.3 Full run (the baseline: 326 training images, 64 test images)

```powershell
cricket-detector run-all
python runbook/scripts/check_run.py
```

Progress you will see (times from the 21 Nov reference run on the i7-1355U laptop):

| Log line | Stage | Reference time |
|---|---|---:|
| `==== EXTRACT ====` then `Extracted 10/326 images (1.0 img/s)` … | serial feature extraction, train then test | about 7 min |
| `Stage extract.train.write` | write the 1.2 GB features CSV | about 1.5 min |
| `==== LABEL ====` | read the CSV, attach labels, write it again | about 1.7 min |
| `==== TRAIN ====` `Stage train.selection` | SelectKBest + RFE on **one core**. The log is quiet for about 4 min; this is normal | about 4.3 min |
| `RandomForest CV f1_weighted`, `SVC-RBF CV f1_weighted` | 5-fold CV of both models | about 1.2 min |
| `Hold-out weighted F1 0.9014` | evaluation of the best model | |
| `==== PREDICT ====`, `==== MARK ====` | predictions, metrics, grid CSV, overlays | about 1 min |
| `Run record: ...\results\runs\<run_id>\run.json` | done | **total ≈ 17 min** |

Reference values to check against:

| Item | Reference |
|---|---|
| Best model | SVC-RBF |
| CV weighted F1 | RandomForest 0.8507, SVC-RBF 0.8847 |
| Hold-out weighted F1 / accuracy | **0.9014** / 0.9020 |
| In-sample F1 on all training tiles (with the margin rule) | 0.9540 |
| `results/group_03_output.csv` | 390 data rows (326 Train + 64 Test) plus the header |

The hold-out score is optimistic (selection, SMOTE and PCA are fitted before the split, as in Sem-1). Treat it as a
**consistency reference** for the HPC work, not as a generalisation estimate.

`cricket-detector run-all --default` is the same run: `--default` names this dataset explicitly (3.4).

## 3.4 Pick the dataset and size: `--default`, `--augmented`, `--img`

Every pipeline command (`run-all`, `extract`, `label`, `train`, `predict`, `mark`, `info`) takes the same three options:

| Option | Meaning |
|---|---|
| `--default` | the original photos: `data/raw/train` (326 labelled) + `data/raw/test` (64), labels in `data/annotations` |
| `--augmented` | the augmented copies: `data/raw/augmented/train` (2,282 = 326 × 7) + `data/raw/augmented/test` (576 = 64 × 9). Their labels are derived from `data/annotations` (a horizontal flip mirrors the tile column) and rewritten to `data/raw/augmented/annotations/augmented.csv` on every run, so they never go stale |
| `--img N` | the **total** number of images, split between train and test in the dataset's own ratio, first images by file name (deterministic). `--img all` = every image. Without `--img`, the config's sizes are used (all images for `configs/default.yaml`) |

```powershell
cricket-detector info --augmented --img 500           # shows the split and the output folder; runs nothing
cricket-detector run-all --augmented --img 500        # 399 train + 101 test images
cricket-detector run-all --augmented --img all        # 2,282 + 576 (see the size table first)
cricket-detector run-all --default --img 100          # 84 + 16 of the original photos
python runbook/scripts/check_run.py --augmented --img 500
```

**Each dataset + size has its own output folders:** `data/processed/<tag>`, `artifacts/<tag>` and `results/<tag>`, where
`<tag>` is for example `augmented_500` or `default_100`. Only `--default` at full size uses the baseline folders
(`data/processed`, `artifacts`, `results`). A smaller or augmented run therefore never overwrites the baseline, and a
later `train --augmented --img 500` finds the features that `extract --augmented --img 500` wrote.

**What a size costs.** These are estimates scaled from the default runs on the reference laptop:

* extraction ≈ 0.63 s per image;
* ≈ 3.5 MB of feature CSV per image, written twice for training images (`features_train.csv` and `train_labeled.csv`);
* peak memory ≈ 0.3 GB + 9 MB per training image.

Training time grows faster than the data (SVC cross-validation roughly with the square of the tiles). Your first run at
each size gives the real numbers in `final/RESULTS.md`.

| `--augmented --img` | Train + test images | Training tiles | Feature CSVs on disk | Peak memory | Time without a profiler |
|---|---|---:|---:|---:|---|
| `25` | 20 + 5 | 1,280 | ≈ 0.2 GB | ≈ 0.5 GB | ≈ 1 min (`extract` alone: ≈ 20 s) |
| `100` | 80 + 20 | 5,120 | ≈ 0.6 GB | ≈ 1 GB | ≈ 3–4 min |
| `500` | 399 + 101 | 25,536 | ≈ 3.1 GB | ≈ 4 GB | ≈ 15–20 min |
| `1000` | 798 + 202 | 51,072 | ≈ 6.3 GB | ≈ 7.5 GB | ≈ 35–50 min |
| `all` | 2,282 + 576 | 146,048 | **19.3 GB (measured)** | **≈ 21 GB, more than the 15.7 GB of RAM** | Failed twice on 27 Nov: disk full. Use the `.npy` storage below |
| *(`--default`, for reference)* | 326 + 64 | 20,864 | 2.6 GB | 3.3 GB (measured) | 10–17 min (measured) |

**For `--img all` (and to save disk at any size), use the binary storage of HPC items E1a + E1b.** The matrix is stored as float32 `.npy`
instead of CSV text, 4.4× smaller. `train_labeled` becomes a hard link to the features instead of a second copy:

```powershell
cricket-detector run-all --augmented --img all -c configs/experiments/e1_npy_float32.yaml
```

With it, the full set needs about **2.4 GB** of feature files instead of 19.3 GB. The matrix in memory also halves, but whether
the peak then fits in 15.7 GB is still to be measured: run `--img 1000` with the same config first and read its peak memory in
`final/RESULTS.md`. The float32 runs appear as their own rows in `final/RESULTS.md` (settings `e1_npy_float32`). Check the
F1 gate on `--default` before you compare them with float64 runs. The learnings from the two failed attempts are in section 6
of `final/RESULTS.md`.

The augmented hold-out F1 is even more optimistic than the default one: the split is per tile, so copies of one photo
land on both sides. Augmented test images have no labels; they add prediction work and grid rows only.

## 3.5 Run only part of the pipeline

Every stage reads the previous stage's files, so you can resume:

```powershell
cricket-detector run-all --stages train,predict,mark     # reuse existing features
cricket-detector extract --split test
cricket-detector label
cricket-detector train
cricket-detector predict --split all
cricket-detector mark --split test
cricket-detector train --augmented --img 500             # same flags as the run that made the features
```

Change a setting without editing YAML (repeatable `-o`):

```powershell
cricket-detector train -o training.feature_selection.rfe_n_jobs=-1 -o training.cv_n_jobs=5
```

Never edit `configs/default.yaml` for an experiment. It *is* the baseline. Every key is described in [docs/CONFIGURATION.md](../docs/CONFIGURATION.md).

## 3.6 What a run writes

For `--augmented` or a smaller `--img`, read `data/processed/<tag>/`, `artifacts/<tag>/` and `results/<tag>/` instead (3.4).

| Path | Content | Overwritten by a rerun? |
|---|---|---|
| `data/processed/features_{train,test}.csv` | 64 rows per image × 3,290 features (1.2 GB + 0.24 GB) | yes |
| `data/processed/train_labeled.csv` | training features + label `y` (1.2 GB) | yes |
| `artifacts/model_bundle.joblib`, `training_report.json` | fitted selector + scaler + PCA + model; CV and hold-out metrics | yes |
| `results/predictions/`, `results/evaluation/train/` | per-tile predictions, metrics, confusion matrices, ROC | yes |
| `results/group_03_output.csv` | submission grid (`ImageFileName, TrainOrTest, c01…c64`) | yes |
| `results/marked/test/` | overlay images | yes |
| `results/runs/<run_id>/run.json`, `run.log` | per-stage wall/CPU time, peak memory, metrics, environment, config, dataset + size, profiler label | **no**: one folder per run |
| `results/runs/<run_id>/summary.md` | one-page summary of the run: dataset, images, profiler, time, where the time went, model quality | **no**: one per run |
| `final/run_history.jsonl` | one line per run, every command (committed: the durable record) | **no**: a line is added |
| `final/RESULTS.md` | the single results document: headline per dataset and size, scaling, stage breakdown, profiler overheads, observations, your learnings, full history | rebuilt after every run; the *Learnings* section is kept |

Everything except `final/` is git-ignored. To keep a previous result before rerunning, copy the files elsewhere first.
To freeze a trusted run as the quality reference for later experiments:

```powershell
python runbook/scripts/check_run.py --save-reference     # copies grid + F1 into results/reference/
python runbook/scripts/check_run.py --compare-reference  # later: F1 within ±0.01 AND identical grid
```

## 3.7 Check the run and record it

Recording is automatic. The end of every run logs `Run summary: ...summary.md` and `Results document updated: final/RESULTS.md`.
`cricket-detector report` rebuilds the document, and `cricket-detector report --import-runs` adds run records from before
this feature existed. Write your conclusions in section 6 (*Learnings*) of `final/RESULTS.md`; that section is kept when the file is rebuilt.
`-o runtime.final_report=false` turns the summary and the document update off for one run.

```powershell
python runbook/scripts/check_run.py                        # status, time, slowest stages, F1 gate
python tools/analysis/stage_breakdown.py --latest run-all  # full per-stage table with CPU/wall
python tools/system/collect_system_info.py                 # machine table -> results/system/system_info.md
```

How to read the `cpu/wall` column of `check_run.py` / `stage_breakdown.py`:

| cpu/wall | Meaning |
|---|---|
| ≈ 1.0 | one core busy: a serial stage, a parallelisation candidate |
| > 1 | native multi-threading (OpenCV, BLAS, RandomForest threads) |
| < 1 | the process waits (I/O), or the work runs in **worker processes** whose CPU is not counted (joblib CV shows ≈ 0.0) |

The numbers are already in `final/RESULTS.md`. Add a row to [RESULTS_LOG.md](RESULTS_LOG.md) for what the record cannot know: the machine state (plugged in? free RAM? other programs?) and why you ran it.

**A functional rerun is not a benchmark.** If `preflight.py` warned (on battery, background apps, low free RAM), the
times are only indicative. Step 4 explains how to produce numbers you can compare.

---
Next: [Step 4: Measure the baseline](04_measure_baseline.md)
