"""Submission grid file (Sem-1 ``generate_grid_csv_test``).

Format: ``ImageFileName, TrainOrTest, c01 ... c64`` - one row per image, cell
values 0-3 in row-major order (c01 = top-left tile, c08 = top-right tile).
Unlike Sem-1 (which *appended* to the file and could duplicate rows), the file
is rebuilt from the per-split grid files on every run.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_detector.constants import GRID_COLUMNS, GRID_ID_COLUMNS, GRID_SIZE


def build_grid(predictions: pd.DataFrame, split_label: str) -> pd.DataFrame:
    """Convert per-tile predictions into one 64-cell row per image."""
    rows = []
    for image, group in predictions.groupby("image", sort=False):
        grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        grid[group["tile_i"].to_numpy(int), group["tile_j"].to_numpy(int)] = group[
            "prediction"
        ].to_numpy(int)
        rows.append([image, split_label, *grid.ravel().tolist()])
    return pd.DataFrame(rows, columns=[*GRID_ID_COLUMNS, *GRID_COLUMNS])


def combine_grids(grid_files: Iterable[Path]) -> pd.DataFrame:
    """Concatenate existing per-split grid files (Train rows first, then Test)."""
    frames = [pd.read_csv(p) for p in grid_files if p.is_file()]
    if not frames:
        return pd.DataFrame(columns=[*GRID_ID_COLUMNS, *GRID_COLUMNS])
    return pd.concat(frames, ignore_index=True)
