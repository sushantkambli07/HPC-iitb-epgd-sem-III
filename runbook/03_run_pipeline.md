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
python -m pytest -q                  # 30 tests, ~35 s, includes a synthetic end-to-end run
python -m pytest -q -m "not slow"    # skip the end-to-end test (~10 s)
```

Expected: `30 passed, 4 warnings`. The warnings are the known scikit-learn
`FutureWarning: The probability parameter was deprecated in 1.9`. They are harmless, because the dependency is capped below 1.11.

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

## 3.4 Run only part of the pipeline

Every stage reads the previous stage's files, so you can resume:

```powershell
cricket-detector run-all --stages train,predict,mark     # reuse existing features
cricket-detector extract --split test
cricket-detector label
cricket-detector train
cricket-detector predict --split all
cricket-detector mark --split test
```

Change a setting without editing YAML (repeatable `-o`):

```powershell
cricket-detector train -o training.feature_selection.rfe_n_jobs=-1 -o training.cv_n_jobs=5
```

Never edit `configs/default.yaml` for an experiment. It *is* the baseline. Every key is described in [docs/CONFIGURATION.md](../docs/CONFIGURATION.md).

## 3.5 What a run writes

| Path | Content | Overwritten by a rerun? |
|---|---|---|
| `data/processed/features_{train,test}.csv` | 64 rows per image × 3,290 features (1.2 GB + 0.24 GB) | yes |
| `data/processed/train_labeled.csv` | training features + label `y` (1.2 GB) | yes |
| `artifacts/model_bundle.joblib`, `training_report.json` | fitted selector + scaler + PCA + model; CV and hold-out metrics | yes |
| `results/predictions/`, `results/evaluation/train/` | per-tile predictions, metrics, confusion matrices, ROC | yes |
| `results/group_03_output.csv` | submission grid (`ImageFileName, TrainOrTest, c01…c64`) | yes |
| `results/marked/test/` | overlay images | yes |
| `results/runs/<run_id>/run.json`, `run.log` | per-stage wall/CPU time, peak memory, metrics, environment, config | **no**: one folder per run |

All of these are git-ignored. To keep a previous result before rerunning, copy the files elsewhere first.
To freeze a trusted run as the quality reference for later experiments:

```powershell
python runbook/scripts/check_run.py --save-reference     # copies grid + F1 into results/reference/
python runbook/scripts/check_run.py --compare-reference  # later: F1 within ±0.01 AND identical grid
```

## 3.6 Check the run and record it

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

Then add a row to [RESULTS_LOG.md](RESULTS_LOG.md): date, run id, total time, F1, machine state (plugged in? free RAM?).

**A functional rerun is not a benchmark.** If `preflight.py` warned (on battery, background apps, low free RAM), the
times are only indicative. Step 4 explains how to produce numbers you can compare.

---
Next: [Step 4: Measure the baseline](04_measure_baseline.md)
