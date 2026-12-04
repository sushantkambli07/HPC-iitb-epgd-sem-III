"""Feature extraction for whole images and datasets.

``extract_image_features`` is a *pure function* (path in, array out). That is
deliberate: it is the unit of work that the HPC backends (process pool, MPI)
distribute - see ``docs/hpc/HPC_IMPROVEMENTS.md`` (E2 / E6a).

``extract_dataset`` processes the images in order. Each image has two steps:

* **load**    read file -> decode -> resize + gray   (Python, I/O + NumPy)
* **compute** descriptors of the 64 tiles             (Python baseline or C++/OpenMP)

Two optional, opt-in optimisations (both off = Sem-1 baseline behaviour):

* **prefetch** (``features.prefetch = N``): N background threads run *load*
  for the next N images while the main thread runs *compute* on the current
  one, so per-image time tends to max(load, compute) instead of the sum. This
  overlaps well with the C++ backend because ctypes and OpenCV release the
  GIL; the Python backend holds the GIL for most of compute, so it gains less.
* **cache** (``features.cache = true``, see :mod:`.cache`): load first hashes
  the file; an image whose features were computed before (same bytes, same
  backend/versions) skips decode, resize and compute entirely.

Two more for the C++ backend (runbook/OPTIMISATION_PLAN_AUGMENTED.md, Phase A):

* **prepare** (``features.overlap_python``, A6): part of compute that runs in
  the load step instead. The C++ backend uses it for the edge and shape
  descriptors, which stay in Python: with prefetch they run in the loader
  threads while the main thread runs the C++ core of an earlier image.
* :func:`opencv_threads` (``features.opencv_threads``, A5): OpenCV's own thread
  pool for the duration of an extraction. Its per-tile calls are too small for
  the pool, whose threads then mostly spin.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from cricket_detector import progress
from cricket_detector.constants import GRID_SIZE, METADATA_COLUMNS, TILES_PER_IMAGE
from cricket_detector.features.cache import FeatureCache
from cricket_detector.features.descriptors import N_FEATURES, feature_columns, tile_feature_vector
from cricket_detector.features.tiling import (
    ImageReadError,
    decode_rgb,
    iter_tiles,
    load_rgb,
    preprocess,
)

logger = logging.getLogger(__name__)

#: compute step: (resized rgb, gray) -> (64, N_FEATURES) float64
ComputeFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
#: optional part of compute run in the load step: (resized rgb, gray) -> anything; its result
#: reaches compute as the keyword argument ``prepared``
PrepareFn = Callable[[np.ndarray, np.ndarray], Any]


@contextmanager
def opencv_threads(n_threads: int | None) -> Iterator[None]:
    """Run OpenCV with ``n_threads`` threads inside the block (A5).

    ``None`` leaves OpenCV as it is (baseline); ``0`` runs it serially. The previous setting is
    restored afterwards. The setting is process-wide, so it covers the prefetch threads too.
    """
    if n_threads is None:
        yield
        return
    previous = cv2.getNumThreads()
    cv2.setNumThreads(n_threads)
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


def features_from_arrays(image_rgb: np.ndarray, image_gray: np.ndarray) -> np.ndarray:
    """Python baseline compute step: all descriptors of the 64 tiles."""
    features = np.empty((TILES_PER_IMAGE, N_FEATURES), dtype=np.float64)
    for i, j, tile_gray, tile_rgb in iter_tiles(image_rgb, image_gray):
        features[i * GRID_SIZE + j] = tile_feature_vector(tile_gray, tile_rgb)
    return features


def extract_image_features(path: Path) -> np.ndarray:
    """Return the ``(64, 3290)`` float64 feature matrix of one image (row-major tiles)."""
    image_rgb, image_gray = preprocess(load_rgb(path))
    return features_from_arrays(image_rgb, image_gray)


@dataclass
class ExtractionReport:
    """Summary of one dataset extraction run."""

    n_images_requested: int = 0
    n_images_ok: int = 0
    failed_images: list[str] = field(default_factory=list)
    wall_seconds: float = 0.0
    #: main thread time spent waiting for load (decode + resize). Without
    #: prefetch this is the whole load time; with prefetch it is only the part
    #: that was not hidden behind compute.
    load_wait_seconds: float = 0.0
    compute_seconds: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0

    @property
    def images_per_second(self) -> float:
        return self.n_images_ok / self.wall_seconds if self.wall_seconds > 0 else 0.0


@dataclass
class _Loaded:
    """Result of the load step: cached features, or arrays still to compute."""

    features: np.ndarray | None = None
    arrays: tuple[np.ndarray, np.ndarray] | None = None
    cache_key: str | None = None
    prepared: Any = None  # result of the prepare step (A6), if any


def _load(path: Path, cache: FeatureCache | None, prepare: PrepareFn | None = None) -> _Loaded:
    if cache is None:
        loaded = _Loaded(arrays=preprocess(load_rgb(path)))  # unchanged baseline path
    else:
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ImageReadError(f"Cannot read image {path}: {exc}") from exc
        key = cache.key(data)
        cached = cache.get(key)
        if cached is not None:
            return _Loaded(features=cached, cache_key=key)
        loaded = _Loaded(arrays=preprocess(decode_rgb(data, path)), cache_key=key)
    if prepare is not None:
        loaded.prepared = prepare(*loaded.arrays)
    return loaded


def _loads_in_order(
    paths: Sequence[Path], load: Callable[[Path], _Loaded], prefetch: int
) -> Iterator[tuple[Path, Callable[[], _Loaded]]]:
    """Yield ``(path, get)`` in input order; ``get()`` returns (or raises) the load result.

    prefetch = 0: ``get`` loads synchronously (baseline). prefetch = N: up to N
    loads run ahead in a thread pool; the window slides by one per image, so
    at most N + 1 decoded images are in memory (~15 MB each).
    """
    if prefetch <= 0:
        for path in paths:
            yield path, (lambda p=path: load(p))
        return
    with ThreadPoolExecutor(max_workers=prefetch, thread_name_prefix="prefetch") as pool:
        upcoming = iter(paths)
        window = deque((p, pool.submit(load, p)) for p in itertools.islice(upcoming, prefetch))
        while window:
            path, future = window.popleft()
            nxt = next(upcoming, None)
            if nxt is not None:
                window.append((nxt, pool.submit(load, nxt)))
            yield path, future.result


def extract_dataset(
    image_paths: Sequence[Path],
    *,
    progress_every: int = 10,
    compute: ComputeFn = features_from_arrays,
    prefetch: int = 0,
    cache: FeatureCache | None = None,
    dtype: str = "float64",
    prepare: PrepareFn | None = None,
) -> tuple[pd.DataFrame, ExtractionReport]:
    """Extract features of all images (output order = input order).

    ``compute`` is the per-image descriptor step: the Python baseline by
    default, or the C++/OpenMP backend (``cpp_backend.features_from_arrays``).
    ``prefetch`` / ``cache`` / ``prepare``: see the module docstring (0 / None / None =
    baseline).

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

    def load(path: Path) -> _Loaded:
        return _load(path, cache, prepare)

    progress.update(0, len(image_paths), "images")
    for index, (path, get) in enumerate(_loads_in_order(image_paths, load, prefetch), start=1):
        t0 = time.perf_counter()
        try:
            loaded = get()
        except ImageReadError as exc:
            logger.warning("Skipping image: %s", exc)
            report.failed_images.append(path.name)
            progress.update(index, len(image_paths), "images")  # live status line only
            continue
        finally:
            report.load_wait_seconds += time.perf_counter() - t0

        if loaded.features is not None:
            report.cache_hits += 1
            features = loaded.features
        else:
            t1 = time.perf_counter()
            if loaded.prepared is None:
                features = compute(*loaded.arrays)
            else:
                features = compute(*loaded.arrays, prepared=loaded.prepared)
            report.compute_seconds += time.perf_counter() - t1
            if cache is not None:
                report.cache_misses += 1
                cache.put(loaded.cache_key, features)
        row = len(names) * TILES_PER_IMAGE
        matrix[row:row + TILES_PER_IMAGE] = features
        names.append(path.name)
        progress.update(index, len(image_paths), "images")  # live status line only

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
