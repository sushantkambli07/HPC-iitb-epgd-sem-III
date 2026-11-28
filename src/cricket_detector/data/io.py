"""Reading and writing tabular files safely.

All writes are *atomic*: data goes to a temporary file in the same folder and
is then renamed over the target, so an interrupted run never leaves a
half-written feature file behind (the Sem-1 notebooks overwrote files in place).

Baseline storage format is CSV (as in Sem-1). The binary alternative for the feature
matrix (``storage.format: npy``, HPC item S4) lives in ``data/feature_store.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """Write ``df`` to CSV atomically and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV table written by :func:`write_table`."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path)


def write_json(data: Any, path: Path) -> Path:
    """Write JSON atomically (UTF-8, indented, stable key order)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=False, default=str), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
