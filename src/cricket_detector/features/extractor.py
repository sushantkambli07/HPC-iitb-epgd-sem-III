"""Feature extraction for whole images and datasets.

``extract_image_features`` is a *pure function* (path in, array out). That is
deliberate: it is the unit of work that the HPC backends (process pool, MPI)
distribute - see ``docs/hpc/HPC_IMPROVEMENTS.md`` (E2 / E6a). The baseline
``extract_dataset`` below runs it in a plain serial loop.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_detector.constants import GRID_SIZE, METADATA_COLUMNS, TILES_PER_IMAGE
from cricket_detector.features.descriptors import N_FEATURES, feature_columns, tile_feature_vector
from cricket_detector.features.tiling import ImageReadError, iter_tiles, load_rgb, preprocess

logger = logging.getLogger(__name__)


def extract_image_features(path: Path) -> np.ndarray:
    """Return the ``(64, 3290)`` float64 feature matrix of one image (row-major tiles)."""
    image_rgb, image_gray = preprocess(load_rgb(path))
    features = np.empty((TILES_PER_IMAGE, N_FEATURES), dtype=np.float64)
    for i, j, tile_gray, tile_rgb in iter_tiles(image_rgb, image_gray):
        features[i * GRID_SIZE + j] = tile_feature_vector(tile_gray, tile_rgb)
    return features


@dataclass
class ExtractionReport:
    """Summary of one dataset extraction run."""

    n_images_requested: int = 0
    n_images_ok: int = 0
    failed_images: list[str] = field(default_factory=list)
    wall_seconds: float = 0.0

    @property
    def images_per_second(self) -> float:
        return self.n_images_ok / self.wall_seconds if self.wall_seconds > 0 else 0.0


def extract_dataset(
    image_paths: Sequence[Path], *, progress_every: int = 10, dtype: str = "float64"
) -> tuple[pd.DataFrame, ExtractionReport]:
    """Extract features of all images **serially** (baseline backend).

    Returns a table with columns ``image, tile_i, tile_j, x_hog_0, ...``.
    Unreadable images are skipped and listed in the report (Sem-1 behaviour:
    print and continue).

    The descriptors are computed in float64; each image's block is copied into one
    preallocated matrix of ``dtype`` (E1a: ``float32`` halves it). This keeps a single copy of
    the matrix in memory instead of a list of blocks plus their stacked copy.
    """
    report = ExtractionReport(n_images_requested=len(image_paths))
    matrix = np.empty((len(image_paths) * TILES_PER_IMAGE, N_FEATURES), dtype=dtype)
    names: list[str] = []
    start = time.perf_counter()

    for index, path in enumerate(image_paths, start=1):
        try:
            block = extract_image_features(path)
        except ImageReadError as exc:
            logger.warning("Skipping image: %s", exc)
            report.failed_images.append(path.name)
            continue
        row = len(names) * TILES_PER_IMAGE
        matrix[row:row + TILES_PER_IMAGE] = block
        names.append(path.name)
        if progress_every and (index % progress_every == 0 or index == len(image_paths)):
            elapsed = time.perf_counter() - start
            logger.info(
                "Extracted %d/%d images (%.2f img/s)", index, len(image_paths), index / elapsed
            )

    report.wall_seconds = time.perf_counter() - start
    report.n_images_ok = len(names)
    return _to_table(names, matrix[: len(names) * TILES_PER_IMAGE]), report


def _to_table(names: list[str], matrix: np.ndarray) -> pd.DataFrame:
    """Wrap the matrix without copying it and put the identifier columns in front."""
    tile_i, tile_j = np.divmod(np.arange(TILES_PER_IMAGE), GRID_SIZE)
    table = pd.DataFrame(matrix, columns=feature_columns(), copy=False)
    table.insert(0, METADATA_COLUMNS[0], np.repeat(np.asarray(names, dtype=object), TILES_PER_IMAGE))
    table.insert(1, METADATA_COLUMNS[1], np.tile(tile_i, len(names)))
    table.insert(2, METADATA_COLUMNS[2], np.tile(tile_j, len(names)))
    return table
