"""Reading and writing tabular files safely.

All writes are *atomic*: data goes to a temporary file in the same folder and
is then renamed over the target, so an interrupted run never leaves a
half-written feature file behind (the Sem-1 notebooks overwrote files in place).

Baseline storage format is CSV (as in Sem-1). HPC improvement E1b (see
docs/hpc/HPC_IMPROVEMENTS.md) adds a binary format for the large feature
tables: the format is chosen by the file suffix (``.csv`` or ``.npz``), so
callers only pick the path (``config.features_file`` / ``labelled_train_file``,
driven by ``features.storage``).

``.npz`` layout (uncompressed NumPy zip, no pickle, NumPy is the only dependency):
    columns        all column names, in order
    float_block    every float64 column as ONE contiguous (rows, n_float) matrix
    float_index    positions of those columns in ``columns``
    col_<k>        any other column k (ints, bools, strings as fixed-width unicode)
Writing a 3,290-column feature table is then a raw memory dump instead of
formatting ~13 M numbers as text, and reading it needs no parsing. Values
round-trip bit-exactly (CSV text can be off by 1 ulp after parsing).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """Write ``df`` atomically as CSV or ``.npz`` (by suffix) and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        if path.suffix == ".npz":
            arrays = _npz_arrays(df)
            with open(tmp, "wb") as handle:  # file object: np.savez must not append ".npz"
                np.savez(handle, **arrays)
        else:
            df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def read_table(path: Path) -> pd.DataFrame:
    """Read a table written by :func:`write_table` (CSV or ``.npz``)."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    if path.suffix == ".npz":
        return _npz_frame(path)
    return pd.read_csv(path)


# --------------------------------------------------------------------------- npz codec
def _npz_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    columns = [str(c) for c in df.columns]
    if len(set(columns)) != len(columns):
        raise ValueError("npz tables need unique column names")
    float_pos = [k for k, dtype in enumerate(df.dtypes) if dtype == np.float64]
    arrays: dict[str, np.ndarray] = {
        "columns": np.asarray(columns, dtype=str),
        "float_index": np.asarray(float_pos, dtype=np.int64),
        "float_block": np.ascontiguousarray(
            df.iloc[:, float_pos].to_numpy(dtype=np.float64)
            if float_pos else np.empty((len(df), 0))
        ),
    }
    float_set = set(float_pos)
    for k, name in enumerate(columns):
        if k in float_set:
            continue
        series = df.iloc[:, k]
        if series.isna().any():
            raise ValueError(f"npz tables do not support missing values in column {name!r}")
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series) \
                or pd.api.types.is_float_dtype(series):
            arrays[f"col_{k}"] = series.to_numpy()
        elif pd.api.types.is_string_dtype(series):
            arrays[f"col_{k}"] = series.to_numpy(dtype=str)
        else:
            raise TypeError(f"npz tables do not support dtype {series.dtype} (column {name!r})")
    return arrays


def _npz_frame(path: Path) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as data:
        columns = data["columns"].tolist()
        float_pos = data["float_index"].tolist()
        block = data["float_block"]
        float_set = set(float_pos)
        others = {columns[k]: data[f"col_{k}"] for k in range(len(columns)) if k not in float_set}
    # Strings come back as fixed-width unicode; a list of Python str lets pandas
    # infer the same dtype read_csv gives (object on pandas 2, "str" on pandas 3).
    meta = pd.DataFrame({
        name: (pd.Series(values.tolist()) if values.dtype.kind == "U" else values)
        for name, values in others.items()
    })
    floats = pd.DataFrame(block, columns=[columns[k] for k in float_pos], copy=False)
    frame = pd.concat([meta, floats], axis=1) if len(meta.columns) else floats
    frame.index = pd.RangeIndex(len(block))
    if list(frame.columns) != columns:  # floats were not all after the other columns
        frame = frame[columns]
    return frame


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
