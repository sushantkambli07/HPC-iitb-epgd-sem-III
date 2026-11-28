"""Binary feature storage: S4 (remove the I/O-bound text work) and S3 (float32).

Why this exists, in the course's words [FUND, "three ways a machine runs out"]: the
baseline spends **24 % of `run-all`** (121.6 s; 1,943 s on the augmented data) turning
numbers into text and back. The CSV stages run at CPU/wall ≈ 1.0, so the time goes on
formatting and parsing, not on the disk. The profilers agree: py-spy shows ~19 % of an
extraction in ``to_csv``, and cProfile shows 134k ``astype`` calls, 98 % of them from
pandas CSV formatting. The course's rule for I/O-bound work is *remove it before you
parallelise it*. It also raises every later Amdahl ceiling (plan §5.3).

Layout with ``storage.format: npy``::

    features_train.npy             the (rows, 3290) matrix as raw bytes (NumPy .npy header)
    features_train.meta.csv        image, tile_i, tile_j            (3 small columns)
    train_labeled.meta.csv         image, tile_i, tile_j, y, row    (label stage output)

* Writing or reading a ``.npy`` file is a memory copy at GB/s, not ~100 ns of text
  formatting per number. ``np.load(..., mmap_mode="r")`` maps the file and reads only the
  pages that are touched.
* Binary is **bit-exact**. A decimal text round-trip is exact only if the parser rounds
  every one of the 69 M numbers correctly.
* The ``label`` stage no longer parses and rewrites the 1.2 GB matrix. It writes labels
  plus a ``row`` pointer into ``features_train.npy``.
* [HPC S3] ``storage.dtype: float32`` halves bytes on disk, in RAM and through the memory
  bus ("precision as a lever" [FUND]). The descriptors still compute in float64. Only
  the stored matrix is rounded, so the change is gated on F1 (±0.01).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_detector.constants import LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.data.io import read_table, write_table
from cricket_detector.features.descriptors import N_FEATURES, feature_columns
from cricket_detector.features.extractor import ExtractedFeatures, metadata_columns

ROW_COLUMN = "row"  # row index into features_<split>.npy


@dataclass
class FeatureTable:
    """Metadata rows plus the matching feature matrix (row k of ``meta`` = row k of ``X``)."""

    meta: pd.DataFrame  # image, tile_i, tile_j [, y]
    X: np.ndarray  # (len(meta), 3290), possibly a read-only memory map
    columns: list[str]

    def __len__(self) -> int:
        return len(self.meta)

    @property
    def has_labels(self) -> bool:
        return LABEL_COLUMN in self.meta.columns


def meta_path(npy_path: Path) -> Path:
    """``features_train.npy`` -> ``features_train.meta.csv``."""
    return npy_path.with_name(npy_path.name.removesuffix(".npy") + ".meta.csv")


def write_npy(extracted: ExtractedFeatures, path: Path, dtype: str) -> Path:
    """Write the matrix as ``.npy`` plus the metadata sidecar, both atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    try:
        # One contiguous binary write: no per-number formatting.
        np.save(tmp, np.ascontiguousarray(extracted.matrix, dtype=dtype))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    write_table(pd.DataFrame(metadata_columns(extracted.names)), meta_path(path))
    return path


def read_npy(path: Path, *, mmap: bool = True) -> FeatureTable:
    """Open ``features_<split>.npy`` (memory-mapped) plus its metadata sidecar."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    X = np.load(path, mmap_mode="r" if mmap else None)
    meta = read_table(meta_path(path))
    if X.ndim != 2 or X.shape[1] != N_FEATURES or X.shape[0] != len(meta):
        raise ValueError(f"{path}: matrix {X.shape} does not match {len(meta)} metadata rows "
                         f"x {N_FEATURES} features; re-run `extract`")
    return FeatureTable(meta=meta, X=X, columns=feature_columns())


def read_labelled(labelled_meta: Path, features_npy: Path) -> FeatureTable:
    """Labelled training rows: labels from the label stage + the matching matrix rows."""
    labels = read_table(labelled_meta)
    store = read_npy(features_npy)
    rows = labels[ROW_COLUMN].to_numpy(dtype=np.int64)
    if len(rows) == store.X.shape[0] and np.array_equal(rows, np.arange(len(rows))):
        X = np.asarray(store.X)  # every row is used: read the file sequentially
    else:
        X = store.X[rows]  # fancy indexing reads only the labelled rows
    meta = labels.drop(columns=[ROW_COLUMN])
    return FeatureTable(meta=meta, X=X, columns=store.columns)


def drop_nan_rows(table: FeatureTable) -> tuple[FeatureTable, int]:
    """Equivalent of the baseline's ``df.dropna()`` for the array layout."""
    bad = np.isnan(table.X).any(axis=1)
    if not bad.any():
        return table, 0
    keep = ~bad
    return (FeatureTable(table.meta.loc[keep].reset_index(drop=True), table.X[keep],
                         table.columns), int(bad.sum()))


def meta_with_row_index(meta: pd.DataFrame) -> pd.DataFrame:
    """Add the ``row`` pointer before labelling (labelling drops unannotated images)."""
    out = meta[list(METADATA_COLUMNS)].copy()
    out[ROW_COLUMN] = np.arange(len(out), dtype=np.int64)
    return out
