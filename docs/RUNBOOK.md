# Runbook: baseline vs optimised runs (Windows)

How to run the pipeline in each optimisation setup, in smoke and full-size modes, and how to get timings you can
compare. Everything goes through `run.bat` in the repository root.

## 1. One-time setup

| Step | Command / action | Notes |
|---|---|---|
| Python environment | none: `run.bat` creates `.conda-env\` (Python 3.13) on first use | needs Anaconda; ~10-15 min the first time |
| Original images | copy the Sem-1 `input\` folder into the repo root | `run.bat` copies it to `data\raw\` and checks it against `data\manifest.json` |
| Augmented images | none: created from `data\raw\` on the first `smoke` / `all` run | or run `python tools\data\augment_dataset.py` yourself (2,282 train + 576 test) |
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
6. Check the predictions match across setups (the C++ features equal the Python ones, verified by
   `cpp\tests\test_parity.py`, which `run.bat` runs before every `--cpp` run).

## 5. Measurements so far (smoke size)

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
