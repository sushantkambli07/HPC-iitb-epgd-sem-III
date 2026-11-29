# Development guide

## Setup

```powershell
.\scripts\setup_env.ps1
.\.venv\Scripts\Activate.ps1
```

## Tests

```powershell
pytest                       # all 57 tests (about 45 s; includes a synthetic end-to-end run)
pytest -m "not slow"         # unit tests only (a few seconds)
pytest tests/test_inference.py -k margin -v
```

| Test file | Covers |
|---|---|
| `test_descriptors.py` | Feature contract (3,290 columns, names, per-descriptor sizes), tiling order, determinism, RGBA/gray input |
| `test_data.py` | Annotation parsing and validation, labelling semantics, duplicate detection |
| `test_config.py` | Defaults equal Sem-1 values, `extends`, overrides, validation errors |
| `test_inference.py` | Vectorised margin rule equals the Sem-1 loop, grid layout, overlays |
| `test_end_to_end.py` | `run-all` through the CLI on synthetic images; failures recorded with exit code 1; bad config exits 2 |

**Rule for HPC changes:** a parallel or optimised path must produce the **same features** as the serial
path. Add a test that runs both on the synthetic images and asserts `np.array_equal` (or `allclose` with a
documented tolerance for float32).

## Lint

```powershell
ruff check src tests tools
ruff format --check src tests tools
```

## Conventions

* `src/` layout; the package is installed in editable mode (`pip install -e .`).
* Pure functions for computation (`extract_image_features`, descriptors, `apply_margin_rule`); I/O only in
  `data/io.py` and `pipeline.py`.
* Every new stage: add a `run_<stage>` function in `pipeline.py`, wrap each step in `recorder.stage(...)`,
  write outputs with `write_table`/`write_json` (atomic), and add a CLI sub-command in `cli.py`.
* Configuration: add a typed field to the dataclass in `config.py` (the default must reproduce current behaviour),
  validate it in `AppConfig.validate`, and document it in `docs/CONFIGURATION.md`.
* Logging through `logging.getLogger(__name__)`, never `print` (except in `info` and `tools/`).
* Never change `features/descriptors.py` without bumping `FEATURE_SPEC_VERSION` in `constants.py`.

## Reproducible environments

`requirements-lock.txt` is the `pip freeze` of the tested environment. Regenerate it after deliberate upgrades:

```powershell
pip freeze --exclude-editable > requirements-lock.txt
```

Record the lock file version in the report, because numbers from different library versions are not comparable.

## Git hygiene

* Never commit `data/raw/`, `data/processed/`, `artifacts/`, `results/` (already in `.gitignore`).
* Commit `data/annotations/` and `data/manifest.json`.
* One branch per HPC item (`hpc/e2-process-pool`, `hpc/e1b-npy-storage`, …) and merge only after the correctness gate passes.
