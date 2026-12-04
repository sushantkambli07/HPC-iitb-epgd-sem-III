"""Reading and writing tabular files safely.

All writes are *atomic*: data goes to a temporary file in the same folder and
is then renamed over the target, so an interrupted run never leaves a
half-written feature file behind (the Sem-1 notebooks overwrote files in place).

Feature tables (``features_*``, ``train_labeled``) have three storage formats, chosen by the file
suffix that ``config.features_file`` / ``labelled_train_file`` give (``config.table_format``; see
docs/hpc/HPC_IMPROVEMENTS.md, E1a / E1b). The pipeline reads and writes them with
:func:`read_features` / :func:`write_features`:

* ``.csv``: one text table, as in Sem-1 (the baseline).
* ``.npz`` (``features.storage=npz``): one uncompressed NumPy zip per table, no pickle::

      columns        all column names, in order
      float_block    the float columns as ONE contiguous (rows, n_float) matrix
                     (float64, or float32 when every float column is float32)
      float_index    positions of those columns in ``columns``
      col_<k>        any other column k (ints, bools, strings as fixed-width unicode)

  Writing a 3,290-column feature table is then a raw memory dump instead of formatting ~13 M
  numbers as text, and reading it needs no parsing. Values round-trip bit-exactly (CSV text
  can be off by 1 ulp after parsing).
* ``.npy`` (``storage.format=npy``): the feature values as one binary matrix
  (``features_train.npy``) plus a small ``features_train.meta.npz`` with the identifier columns
  (``image``, ``tile_i``, ``tile_j``, ``y``), the feature names and the matrix shape. About 2.2x
  smaller than CSV in float64 and 4.4x in float32. When the labelled table has the same rows as
  the features, its matrix is a *hard link* to the features matrix, so it costs no disk space.

Every other table (predictions, grids, the submission file) stays CSV (:func:`write_table`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cricket_detector.constants import LABEL_COLUMN, METADATA_COLUMNS

#: Columns that are not feature values (kept in the ``.meta.npz`` file in the npy format).
NON_FEATURE_COLUMNS: tuple[str, ...] = (*METADATA_COLUMNS, LABEL_COLUMN)


class FeatureFileError(RuntimeError):
    """Raised when a binary feature file and its metadata do not match."""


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


# --------------------------------------------------------------------------- feature tables
@dataclass(frozen=True)
class FeatureWrite:
    """Result of :func:`write_features`."""

    path: Path
    bytes: int  # size of the file(s) of this table
    linked: bool = False  # npy: the matrix is a hard link to an existing matrix (no new disk space)


def meta_path(path: Path) -> Path:
    """``features_train.npy`` -> ``features_train.meta.npz``."""
    return path.with_name(f"{path.stem}.meta.npz")


def feature_file_bytes(path: Path) -> int:
    """Disk size of a feature table: the CSV, or the matrix plus its metadata file."""
    if path.suffix == ".npy":
        return sum(p.stat().st_size for p in (path, meta_path(path)) if p.is_file())
    return path.stat().st_size if path.is_file() else 0


def _split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    meta = [c for c in df.columns if c in NON_FEATURE_COLUMNS]
    features = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    return meta, features


def _npy_header(path: Path) -> tuple[tuple[int, ...], np.dtype]:
    """Shape and dtype of a ``.npy`` file, read from its header only."""
    with path.open("rb") as handle:
        major, _ = np.lib.format.read_magic(handle)
        reader = (np.lib.format.read_array_header_1_0 if major == 1
                  else np.lib.format.read_array_header_2_0)
        shape, _, dtype = reader(handle)
    return tuple(shape), np.dtype(dtype)


def _read_meta(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as meta:
        meta_columns = meta["meta_columns"].tolist()
        return {
            "columns": meta["columns"].tolist(),
            "meta_columns": meta_columns,
            "shape": tuple(int(v) for v in meta["shape"]),
            "values": {c: meta[f"m_{c}"] for c in meta_columns},
        }


def _can_link(source: Path, n_rows: int, columns: list[str], dtype: np.dtype) -> bool:
    """True when ``source`` holds exactly the matrix that would be written."""
    try:
        shape, source_dtype = _npy_header(source)
        source_meta = _read_meta(meta_path(source))
    except (OSError, ValueError, KeyError):
        return False
    return (shape == (n_rows, len(columns)) == source_meta["shape"]
            and source_dtype == dtype and source_meta["columns"] == columns)


def write_features(df: pd.DataFrame, path: Path, *, same_matrix_as: Path | None = None) -> FeatureWrite:
    """Write a feature table atomically in the format given by the suffix of ``path``.

    ``same_matrix_as`` (npy only): the caller guarantees that the feature values of ``df`` are
    the rows of that file, unchanged and in order. If its shape, dtype and feature names match,
    the matrix is hard-linked instead of written again; otherwise it is written normally.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix in (".csv", ".npz"):
        write_table(df, path)
        return FeatureWrite(path, path.stat().st_size)
    if path.suffix != ".npy":
        raise ValueError(f"Unknown feature file format: {path.name} (expected .csv, .npz or .npy)")

    meta_cols, feature_cols = _split_columns(df)
    dtype = np.result_type(*set(df.dtypes[feature_cols])) if feature_cols else np.dtype("float64")
    meta = meta_path(path)
    tmp_matrix, tmp_meta = _tmp_path(path), _tmp_path(meta)
    linked = False
    try:
        if same_matrix_as is not None and _can_link(same_matrix_as, len(df), feature_cols, dtype):
            try:
                os.link(same_matrix_as, tmp_matrix)
                linked = True
            except OSError:  # file system without hard links: write the matrix
                linked = False
        if not linked:
            matrix = df[feature_cols].to_numpy(dtype=dtype)
            with tmp_matrix.open("wb") as handle:
                np.save(handle, np.ascontiguousarray(matrix), allow_pickle=False)
            del matrix
        arrays: dict[str, np.ndarray] = {
            "columns": np.asarray(feature_cols, dtype=str),
            "meta_columns": np.asarray(meta_cols, dtype=str),
            "shape": np.asarray((len(df), len(feature_cols)), dtype=np.int64),
        }
        for column in meta_cols:
            values = df[column].to_numpy()
            arrays[f"m_{column}"] = values.astype(str) if values.dtype.kind in "OSUT" else values
        with tmp_meta.open("wb") as handle:
            np.savez(handle, **arrays)
        os.replace(tmp_matrix, path)
        os.replace(tmp_meta, meta)
    finally:
        for tmp in (tmp_matrix, tmp_meta):
            if tmp.exists():
                tmp.unlink()
    return FeatureWrite(path, feature_file_bytes(path), linked)


def read_features(path: Path, dtype: str | None = None) -> pd.DataFrame:
    """Read a feature table written by :func:`write_features`.

    ``dtype`` converts the feature columns (``float32`` for E1a); ``None`` keeps them as stored.
    For CSV and ``float64`` this is exactly ``pd.read_csv``, so the baseline is unchanged.
    """
    if path.suffix == ".csv":
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")
        if dtype in (None, "float64"):
            return pd.read_csv(path)
        header = pd.read_csv(path, nrows=0).columns
        return pd.read_csv(path, dtype={c: dtype for c in header if c not in NON_FEATURE_COLUMNS})
    if path.suffix == ".npz":
        table = read_table(path)
        if dtype is None:
            return table
        convert = {c: dtype for c in table.columns
                   if c not in NON_FEATURE_COLUMNS and table[c].dtype != np.dtype(dtype)}
        return table.astype(convert) if convert else table
    if path.suffix != ".npy":
        raise ValueError(f"Unknown feature file format: {path.name} (expected .csv, .npz or .npy)")

    meta_file = meta_path(path)
    for required in (path, meta_file):
        if not required.is_file():
            raise FileNotFoundError(f"Required file not found: {required}")
    meta = _read_meta(meta_file)
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != meta["shape"]:
        raise FeatureFileError(
            f"{path.name} {matrix.shape} and {meta_file.name} {meta['shape']} do not belong together "
            "(a write was interrupted?); run the stage that writes them again"
        )
    if dtype is not None and matrix.dtype != np.dtype(dtype):
        matrix = matrix.astype(dtype)
    table = pd.DataFrame(matrix, columns=meta["columns"], copy=False)
    for position, column in enumerate(meta["meta_columns"]):
        table.insert(position, column, meta["values"][column])
    return table


# --------------------------------------------------------------------------- npz codec
def _npz_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    columns = [str(c) for c in df.columns]
    if len(set(columns)) != len(columns):
        raise ValueError("npz tables need unique column names")
    # One block for the float columns: float32 when all of them are float32 (E1a), else the
    # float64 ones (any float32 column in a mixed table is then stored as its own col_<k>).
    float_dtypes = {dtype for dtype in df.dtypes if isinstance(dtype, np.dtype) and dtype.kind == "f"}
    block_dtype = float_dtypes.pop() if len(float_dtypes) == 1 else np.dtype(np.float64)
    float_pos = [k for k, dtype in enumerate(df.dtypes) if dtype == block_dtype]
    arrays: dict[str, np.ndarray] = {
        "columns": np.asarray(columns, dtype=str),
        "float_index": np.asarray(float_pos, dtype=np.int64),
        "float_block": np.ascontiguousarray(
            df.iloc[:, float_pos].to_numpy(dtype=block_dtype)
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
