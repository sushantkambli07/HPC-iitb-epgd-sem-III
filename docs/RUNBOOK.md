# Runbook: baseline vs optimised runs (Windows)

How to run the pipeline in each optimisation setup, in smoke and full-size modes, and how to get timings you can
compare. Everything goes through `run.bat` in the repository root.

## 1. One-time setup

| Step | Command / action | Notes |
|---|---|---|
| Python environment | none: `run.bat` creates `.conda-env\` (Python 3.13) on first use | needs Anaconda; ~10-15 min the first time |
| Original images | copy the Sem-1 `input\` folder into the repo root | `run.bat` copies it to `data\raw\` and checks it against `data\manifest.json` |
| Augmented images | none: created in `data\raw\augmented\` from `data\raw\` on the first `smoke` / `all` run | or run `python tools\data\augment_dataset.py` yourself (2,282 train + 576 test) |
| C++/OpenMP library | none: built on the first `--cpp` run | needs Visual Studio Build Tools ("Desktop development with C++") or MinGW g++; manual build: `cpp\build.bat` |

## 2. Run matrix

`run.bat <mode> [flags]`

| Setup | Smoke (225 train + 56 test) | All (2,282 train + 576 test) |
|---|---|---|
| 1. Python, unoptimised | `run.bat smoke` | `run.bat all` |
| 2. C++/OpenMP feature extraction only | `run.bat smoke --cpp` | `run.bat all --cpp` |
| 3. C++/OpenMP + binary `.npz` storage + prefetch | `run.bat smoke --opt` | `run.bat all --opt` |

Modes:

| Mode | Images | Config | Baseline time (Ryzen 5 3500U) |
|---|---|---|---|
| `smoke` | first 225 train + 56 test augmented images (80:20) | `configs\smoke.yaml` | ~10 min |
| `all` | all 2,282 train + 576 test augmented images | `configs\experiments\augmented_baseline.yaml` | ~3 h |
| `full` | original 326 train + 64 test Sem-1 images | `configs\default.yaml` | ~20 min |

Flags (combine freely):

| Flag | Effect | Config override it adds |
|---|---|---|
| `--cpp` | C++/OpenMP feature extraction | `features.backend=cpp` |
| `--npz` | binary feature tables instead of CSV | `features.storage=npz` |
| `--prefetch` | 2 background threads load + resize the next images | `features.prefetch=2` (+ `features.n_threads=-2` with `--cpp`) |
| `--opt` | `--cpp --npz --prefetch` | all of the above |
| `--rfe` | feature-selection (RFE) forest on all cores | `training.feature_selection.rfe_n_jobs=-1` |
| `--cache` | reuse per-image features across runs; **never use it for timings** | `features.cache=true` |
| `--gprof` | after the pipeline, gprof-profile the C++ feature code (separate `-pg` build of `cpp/tests/profile_driver.cpp`, 1 thread) → `results/<tag>/profiles/gprof/gprof_cpp.txt`. Needs MinGW `g++` + `gprof` on PATH; pipeline, timings and output folder are unchanged | none |
| `--dry-run` | print the pipeline command and stop | none |

More options:

```bat
run.bat smoke --cpp --npz                       :: any other combination
run.bat smoke --opt train,predict               :: only some stages (needs earlier stages' outputs)
run.bat smoke --opt -o training.cv_n_jobs=1     :: extra config overrides
run.bat all --opt --dry-run                     :: check what would run
```

## 3. Outputs

Every combination writes to its own folders, named `<mode>_<flags>`, so runs never overwrite each other:

| Tag example | Folders |
|---|---|
| `smoke_python`, `smoke_cpp`, `smoke_cpp_npz_prefetch`, `all_cpp_npz_prefetch` | `data\processed\<tag>\`, `artifacts\<tag>\`, `results\<tag>\` |

In `results\<tag>\`:

* `runs\<run_id>\run.json`: wall time, CPU time and peak memory for every stage, plus the full config and the
  environment. **This is the timing record to report.**
* `group_03_output.csv`: the submission grid.
* `evaluation\`, `marked\test\`: metrics and overlay images.

Per-stage summary of the newest run of a setup:

```bat
.conda-env\python.exe -c "import json,glob; r=json.load(open(sorted(glob.glob('results/smoke_cpp/runs/*/run.json'))[-1])); print(r['total_wall_s']); [print(f\"{s['name']:28s}{s['wall_s']:8.1f}\") for s in r['stages']]"
```

`run.bat compare` draws a chart of the newest Python run against the newest C++ run (two setups only).

## 4. Getting timings you can compare

The laptop's speed changes a lot with temperature and power settings: during development a Ryzen 5 3500U dropped
to about 20 % of its normal clock and every stage ran 3-7x slower. Before timed runs:

1. Charger plugged in. Windows power mode **Best performance** (Settings > System > Power & battery).
2. Close Chrome and other heavy apps. TortoiseGit's `TGitCache` can use about 2 cores right after many files change
   in the repo (for example after copying the images in); wait for it to settle or exit it from the tray icon.
3. Let the laptop cool on a hard surface for 10-15 min after heavy work.
4. Check the processor runs at full speed (should be close to 100 or above):
   `powershell -c "(Get-Counter '\Processor Information(_Total)\% Processor Performance').CounterSamples.CookedValue"`
5. Run the setups **back to back** in one sitting, without `--cache`, and with the same mode.
6. Check the results across setups. The C++ features equal the Python ones to rtol 1e-9 (1e-8 for Gabor), as checked by
   `cpp\tests\test_parity.py`, which `run.bat` runs before every `--cpp` run. That is close, but not bit for bit: on all
   augmented images the CV and hold-out F1 were identical, and 8 of 182,912 tiles changed label, all on a decision boundary.
   Compare a `--cpp` setup with the Python one through the F1 gate, and repeated runs of the same setup bit for bit.

## 5. Measurements so far

### All augmented images (2,282 train + 576 test), all under VTune

28–30 Nov 2026, one run each, so the times include the profiler and are indicative only. The optimised runs used
`configs\experiments\augmented_optimised.yaml`, which is `--opt` plus the RFE forest on all cores (`--rfe`). Since 29 Nov
the preset also turns on Phase A of [runbook/OPTIMISATION_PLAN_AUGMENTED.md](../runbook/OPTIMISATION_PLAN_AUGMENTED.md).
The Phase B run used `configs\experiments\augmented_phase_b.yaml` (Phase A plus B1–B4, own output folders).
Details: [runbook/RESULTS_LOG.md](../runbook/RESULTS_LOG.md#2026-11-28-vtune-hotspots-on-all-augmented-images-python-vs-copenmp)
and [the Phase A entry](../runbook/RESULTS_LOG.md#2026-11-29-phase-a-on-all-augmented-images-7557--3236-s-same-results).

| Measure | Python (baseline) | C++/OpenMP + npz + prefetch + RFE on all cores | + Phase A (29 Nov) | + Phase B (30 Nov) |
|---|---|---|---|---|
| Train feature extraction | 0.98 images/s (2,326 s) | 5.94 images/s (384 s) | 6.42 images/s (356 s) | 6.48 images/s (352 s) |
| Feature files, write + read | 1,637 s, CSV, 18.4 GB | 42 s, `.npz`, 8.3 GB | 55 s, `.npz`, 8.3 GB | 19 s, `.npz` float32, 4.2 GB |
| Feature selection (RFE) | 3,630 s, 1 core | 693 s, all cores | 695 s, all cores | 159 s, all cores, background sample |
| Model CV + fits | 5,635 s | 5,209 s | 1,652 s | 891 s |
| Predict, evaluate, mark | 1,014 s | 1,078 s | 331 s | 168 s |
| Whole run | 14,862 s (4.1 h) | **7,557 s (2.1 h), 1.97×** | **3,236 s (0.9 h), 4.59×** (2.34× against the C++ run) | **1,706 s (0.5 h), 8.71×** (1.90× against Phase A) |
| Hold-out F1 | 0.9692 | 0.9692 | 0.9692, bit-identical to the C++ run | 0.9759, quality gate PASS (±0.01) |

Before Phase A, training and prediction were 83 % of the optimised run. After it, the final SVC fit alone (1,616 s) is half of
the run, then RFE (21.5 %) and extraction (14.2 %). After Phase B the slowest SVC CV fold (852 s) sets the model stage, which
is 52 % of the run, then extraction (26 %). Phase B changes 3.0 % of the tile labels; details in
[the Phase B entry](../runbook/RESULTS_LOG.md#2026-11-30-phase-b-on-all-augmented-images-3236--1706-s-within-the-gate).

### Smoke size

| Measure | Python (baseline) | C++/OpenMP + npz + prefetch |
|---|---|---|
| Train feature extraction | 0.92 images/s (200/50 run, normal clock) | 4.6 images/s (225/56 run, throttled clock) |
| Train feature table write | 68.8 s, CSV, 729 MB (200 images) | 8.1 s, `.npz`, 381 MB (225 images) |
| Whole run | 531 s (200/50, normal clock) | 490 s (225/56, **throttled to ~20 % clock**) |

The whole-run totals are not comparable: the image counts and clock speeds differ. Clean back-to-back timings
for all three setups are still to be taken (section 4). The C++ work only speeds up feature extraction and storage;
training (feature selection, cross-validation, SVC fit) and the single-threaded predict / mark stages are
unchanged and become the largest share once extraction is fast.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `Unknown flag` / `Unknown mode` | see the tables above; flags start with `--` |
| `No images in data\raw\ and no input\ folder found` | copy the Sem-1 `input\` folder into the repo root |
| `Dataset does not match data\manifest.json` | the original images changed; see `docs\DATA.md` |
| `No C++ compiler found` | install Visual Studio Build Tools with "Desktop development with C++", then rerun |
| `Oversampling failed ... SMOTE neighbourhood size` | too few images in a class; raise `-o data.train_subset=300` |
| Runs much slower than the table above | the CPU is throttled: follow section 4 |
| conda warns about a space in the environment path | harmless: `run.bat` calls the environment's `python.exe` directly |
