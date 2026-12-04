#!/usr/bin/env python3
"""Compare two feature tables written by the pipeline (.npz, .npy or .csv).

Prints "identical" when every column and every value match exactly (exit code 0). Otherwise it
prints what differs: the shape, the row identifiers (image / tile order) or the largest absolute
and relative difference of the feature values (exit code 1).

Used by the parity checks and MPI gates (runbook/08_mpi_two_laptops.md Part 6,
runbook/09_mpi_docker_desktop.md steps 8 and 11):

    python tools/analysis/compare_features.py <reference features_train.npz> <candidate features_train.npz>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cricket_detector.data.io import NON_FEATURE_COLUMNS, read_features  # noqa: E402


def compare(reference: Path, candidate: Path) -> tuple[bool, str]:
    """Return (identical, one-line report)."""
    a, b = read_features(reference), read_features(candidate)
    if a.equals(b):
        return True, f"identical: {len(a):,} rows x {a.shape[1]:,} columns"
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False, f"different shape or columns: {a.shape} vs {b.shape}"
    meta = [c for c in a.columns if c in NON_FEATURE_COLUMNS]
    if not a[meta].reset_index(drop=True).equals(b[meta].reset_index(drop=True)):
        return False, f"different row identifiers ({', '.join(meta)}): rows in another order or other images"
    features = [c for c in a.columns if c not in NON_FEATURE_COLUMNS]
    x = a[features].to_numpy(np.float64)
    y = b[features].to_numpy(np.float64)
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    if same.all():  # equal values, different dtypes (e.g. float32 vs float64 storage)
        return False, f"same values, different column dtypes: {a.dtypes.value_counts().to_dict()} vs " \
                      f"{b.dtypes.value_counts().to_dict()}"
    diff = np.where(same, 0.0, np.abs(x - y))
    scale = np.maximum(np.abs(x), np.abs(y))
    rel = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 0)
    return False, (f"different values: {int((~same).sum()):,} of {x.size:,} "
                   f"in {int((~same).any(axis=0).sum())} of {len(features)} feature columns; "
                   f"max abs diff {np.nanmax(diff):.3e}, max rel diff {np.nanmax(rel):.3e}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path, help="feature file of the reference run")
    parser.add_argument("candidate", type=Path, help="feature file of the run to check")
    args = parser.parse_args()
    identical, report = compare(args.reference, args.candidate)
    print(report)
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
