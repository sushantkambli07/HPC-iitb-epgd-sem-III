"""Feature extraction for whole images and datasets.

``extract_image_features`` is a *pure function*: a path goes in, an array comes out.
That is deliberate, because it is the **unit of work** the HPC backends distribute
(``features/parallel.py`` process pool P1, ``features/mpi_backend.py`` MPI M1). Images
are independent of each other, which makes this an *embarrassingly parallel* loop [FUND].

``extract_dataset`` below is the serial backend: the baseline ``for path in paths`` loop
that P1 turns into a ``parallel for``.

[HPC S5, lazy imports] This module is imported by every pool worker and MPI rank. It
must therefore not import pandas, scikit-learn or matplotlib at module level. Each new
Windows process (``spawn``) would otherwise pay about 1.8 s of imports it never uses
(PROFILING_RESULTS.md). pandas is imported inside :func:`features_to_frame` only.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from cricket_detector import progress
from cricket_detector.constants import GRID_SIZE, METADATA_COLUMNS, TILES_PER_IMAGE
from cricket_detector.features.descriptors import (
    N_FEATURES,
    feature_columns,
    tile_feature_vector,
    tile_feature_vector_lean,
)
from cricket_detector.features.tiling import (
    ImageReadError,
    iter_tiles,
    load_rgb,
    preprocess,
    tile_slices,
)

if TYPE_CHECKING:  # type hints only; no import cost at run time
    import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FeatureOptions:
    """Serial-code switches of one extraction (picklable: sent to every worker)."""

    lean: bool = False  # S1
    contiguous_tiles: bool = False  # S2


def extract_image_features(path: Path, options: FeatureOptions | None = None) -> np.ndarray:
    """Return the ``(64, 3290)`` float64 feature matrix of one image (row-major tiles)."""
    opts = options or FeatureOptions()
    image_rgb, image_gray = preprocess(load_rgb(path))
    features = np.empty((TILES_PER_IMAGE, N_FEATURES), dtype=np.float64)

    if not opts.lean:
        # Baseline: every descriptor converts its own tile (see descriptors.py).
        for i, j, tile_gray, tile_rgb in iter_tiles(image_rgb, image_gray,
                                                    contiguous=opts.contiguous_tiles):
            features[i * GRID_SIZE + j] = tile_feature_vector(tile_gray, tile_rgb)
        return features

    # [HPC S1] Hoist the per-tile conversions out of the 64-tile loop. Both are pixel-wise,
    # so converting the whole image once and slicing gives exactly the per-tile values:
    #   * gray -> uint8 was done 4x per tile (LBP, edge, shape, Gabor): now 1x per image.
    #   * rgb2hsv was done per tile:                                   now 1x per image.
    from skimage.color import rgb2hsv  # already loaded by descriptors.py; no extra cost

    image_uint8 = (image_gray * 255).astype(np.uint8)  # same formula as descriptors._to_uint8
    image_hsv = rgb2hsv(image_rgb)
    for i, j, rows, cols in tile_slices(image_gray.shape):
        tile_gray, tile_uint8, tile_hsv = image_gray[rows, cols], image_uint8[rows, cols], \
            image_hsv[rows, cols]
        if opts.contiguous_tiles:  # [HPC S2] unit-stride copies (see tiling.iter_tiles)
            tile_gray = np.ascontiguousarray(tile_gray)
            tile_uint8 = np.ascontiguousarray(tile_uint8)
            tile_hsv = np.ascontiguousarray(tile_hsv)
        features[i * GRID_SIZE + j] = tile_feature_vector_lean(tile_gray, tile_uint8, tile_hsv)
    return features


@dataclass
class ExtractionReport:
    """Summary of one dataset extraction run (written into ``run.json``)."""

    n_images_requested: int = 0
    n_images_ok: int = 0
    failed_images: list[str] = field(default_factory=list)
    wall_seconds: float = 0.0
    # Parallel backends only: seconds each worker spent computing (load balance, F7).
    worker_busy_s: dict[str, float] = field(default_factory=dict)
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def images_per_second(self) -> float:
        return self.n_images_ok / self.wall_seconds if self.wall_seconds > 0 else 0.0

    def metrics(self) -> dict[str, object]:
        """Flat metrics for ``recorder.stage(...).update``."""
        out: dict[str, object] = {
            "n_images": self.n_images_ok,
            "n_failed": len(self.failed_images),
            "compute_s": round(self.wall_seconds, 4),
            "images_per_s": round(self.images_per_second, 4),
        }
        if self.worker_busy_s:
            busy = np.array(list(self.worker_busy_s.values()))
            # Load imbalance [PERF stragglers]: the slowest worker sets the stage time.
            # max/mean = 1.0 is perfect balance; 1.3 means 30 % of the stage is waiting.
            out.update(
                workers_used=len(busy),
                worker_busy_total_s=round(float(busy.sum()), 3),
                busy_s_per_image=round(float(busy.sum()) / max(self.n_images_ok, 1), 4),
                imbalance_max_over_mean=round(float(busy.max() / busy.mean()), 3),
            )
        out.update(self.extra)
        return out


@dataclass
class ExtractedFeatures:
    """Result of one dataset extraction: image names in order + one feature matrix."""

    names: list[str]
    matrix: np.ndarray  # (len(names) * 64, 3290), rows ordered (image, tile_i, tile_j)
    report: ExtractionReport


def extract_dataset(
    image_paths: Sequence[Path], *, progress_every: int = 10,
    options: FeatureOptions | None = None, dtype: str = "float64",
) -> ExtractedFeatures:
    """Extract features of all images **serially** (baseline backend).

    Unreadable images are skipped and listed in the report (Sem-1 behaviour: print and
    continue).
    """
    report = ExtractionReport(n_images_requested=len(image_paths))
    blocks: list[np.ndarray] = []
    names: list[str] = []
    start = time.perf_counter()

    # Serial loop: the "before" of P1. Each iteration is independent of the others.
    for index, path in enumerate(image_paths, start=1):
        try:
            blocks.append(extract_image_features(path, options))
            names.append(path.name)
        except ImageReadError as exc:
            logger.warning("Skipping image: %s", exc)
            report.failed_images.append(path.name)
            continue
        finally:
            progress.update(index, len(image_paths), "images")  # live status line only
        if progress_every and (index % progress_every == 0 or index == len(image_paths)):
            elapsed = time.perf_counter() - start
            logger.info(
                "Extracted %d/%d images (%.2f img/s)", index, len(image_paths), index / elapsed
            )

    report.wall_seconds = time.perf_counter() - start
    report.n_images_ok = len(names)
    matrix = np.vstack(blocks) if blocks else np.empty((0, N_FEATURES))
    return ExtractedFeatures(names, matrix.astype(dtype, copy=False), report)


def metadata_columns(names: Sequence[str]) -> dict[str, np.ndarray]:
    """The ``image, tile_i, tile_j`` columns for images in ``names`` (row-major tiles)."""
    tile_i, tile_j = np.divmod(np.arange(TILES_PER_IMAGE), GRID_SIZE)
    return {
        METADATA_COLUMNS[0]: np.repeat(np.asarray(names, dtype=object), TILES_PER_IMAGE),
        METADATA_COLUMNS[1]: np.tile(tile_i, len(names)),
        METADATA_COLUMNS[2]: np.tile(tile_j, len(names)),
    }


def features_to_frame(extracted: ExtractedFeatures) -> pd.DataFrame:
    """Baseline table layout: ``image, tile_i, tile_j, x_hog_0, ...`` (for CSV storage)."""
    import pandas as pd  # [HPC S5] lazy: only the parent process needs pandas

    meta = pd.DataFrame(metadata_columns(extracted.names))
    features = pd.DataFrame(extracted.matrix, columns=feature_columns())
    return pd.concat([meta, features], axis=1)
