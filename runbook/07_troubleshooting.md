# Troubleshooting

Exit codes of every `cricket-detector` command: `0` success, `1` runtime failure (details in
`results/runs/<run_id>/run.log` and in `run.json` → `error`), `2` configuration error.

## Setup

| Symptom | Cause / fix |
|---|---|
| PowerShell refuses to run `.ps1` scripts | `Set-ExecutionPolicy -Scope Process Bypass` (this terminal only) |
| `py -3.13` not found / only 3.14 installed | Install Python 3.13 (3.14 is not supported by the pinned stack). `py -0` lists installed versions |
| Git Bash: `source .venv/Scripts/activate` then `uname: command not found`, `tail: command not found` | Activation broke PATH in this shell. Do not activate; call `.venv/Scripts/python.exe` directly, or use PowerShell |
| `cricket-detector: command not found` | venv not active. Activate it, or use `python -m cricket_detector` |
| `ModuleNotFoundError: cricket_detector` after moving the folder | Editable install points to the old path: `pip install -e . --no-deps` |
| `check_environment.py`: `[WARN] mpi4py ... cannot load MPI library` | MS-MPI not installed. Fine until E6a/E6b ([tools/mpi/README.md](../tools/mpi/README.md)) |

## Data

| Symptom | Fix |
|---|---|
| `Image directory not found ... Run prepare-data` | [Step 2.3](02_prepare_and_verify_data.md#23-case-b-fresh-machine-copy-the-images-once) |
| `verify-data`: `Data freeze violation` | Your images differ from the team's. Copy the originals again; do not rewrite the manifest |
| `prepare-data` stops on a file with different content | The destination file was changed. Check it, then rerun with `--overwrite` only if you are sure |

## Running

| Symptom | Cause / fix |
|---|---|
| `Configuration error: Unknown key(s)` | Typo in the YAML or in a `-o key=value`. Valid keys: [docs/CONFIGURATION.md](../docs/CONFIGURATION.md) |
| `Required file not found: ...features_train.csv` | Run `extract` (and `label`) before `train`, or run `run-all` |
| `train` seems frozen for about 4 minutes | `train.selection` (RFE) runs on one core and logs nothing until it ends. Normal at baseline settings |
| `FutureWarning: The probability parameter was deprecated in 1.9` | Harmless on scikit-learn 1.9/1.10; the dependency is capped below 1.11 |
| `Oversampling failed ... SMOTE neighbourhood` | Too few object tiles (tiny `train_subset`). Use at least 40 images |
| `Bundle was trained with feature spec ...` | The model is from an older feature definition. Run `train` again |
| `MemoryError` while reading a CSV | Free RAM (close apps). Parsing the 1.2 GB CSV needs several times the 0.55 GB matrix (this is what E1b fixes) |
| Run much slower than the reference times | Run `python runbook/scripts/preflight.py`. Typical causes: on battery, IDE or browser open, under 5 GB free RAM (the run pages to disk), thermal throttling after a previous run |
| A profiled `extract` replaced the full `features_train.csv` with a few images | Profile `extract`/`label` with `-c configs/smoke.yaml` ([step 5.2](05_profiling.md#52-do-not-overwrite-the-baseline-outputs)). To repair: `cricket-detector run-all --stages extract,label` |

## Profiling and benchmarking

| Symptom | Cause / fix |
|---|---|
| py-spy: `Permission denied` / `access denied` | Run the terminal as Administrator (Windows), or `sudo` / `--nonblocking` on Linux |
| `snakeviz` does not open a browser | Open the URL it prints (`http://127.0.0.1:8080/...`) manually |
| `run_benchmark.py --catalog E2`: `is 'needs-implementation'` | The experiment needs code first ([step 6.3](06_hpc_experiments_and_performance.md#63-experiments-that-need-code-work-order)) |
| `benchmarks.csv` row with `status = no-record(exit 1)` | That run failed before writing `run.json`. Run the same command by hand to see the error |
| `scaling_analysis.py`: `Several swept keys ...; choose one with --param` | 2-D sweep. Pass `--param`, or use `perf_compare.py points` for the full grid |
| `scaling_analysis.py`: `No matching successful, non-warm-up rows` | Wrong `--experiment` / `--stage` name, or every run failed. Stage names are in `run.json` → `stages[].name` |
| Spread above 10 % between repeats | Background activity or thermal drift. Close apps, keep the default interleaved order, repeat |
| Speedup above p (superlinear) | Usually a broken or slow baseline. Compare against the **best serial** version |
| `perf_compare.py`: `mixes rows from N machines` | Rows from different laptops in one CSV. Compare only rows from the same machine |
