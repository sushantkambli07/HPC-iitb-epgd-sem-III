"""On-disk cache of per-image feature matrices (``features.cache: true``).

Extraction is a pure function of (image bytes, feature definition, backend,
library versions), so its result can be reused across runs: re-running
``extract`` / ``run-all`` after a config change that does not touch the
features, growing ``train_subset``, or switching between smoke and full runs
only computes images that were never seen before.

Layout::

    <paths.cache>/features/<tag>/meta.json      what the tag stands for
    <paths.cache>/features/<tag>/ab/<sha256>.npy one (64, 3290) float64 matrix

* key  = SHA-256 of the image file *contents* (renaming/moving a file still
  hits; editing it misses), so stale results are impossible by construction.
* tag  = hash of everything else the numbers depend on: feature spec version,
  backend (python / cpp + library version), tile grid, resize shape and the
  versions of NumPy, scikit-image, OpenCV and Pillow. Changing any of them
  starts a fresh folder instead of reusing old values.
* writes are atomic (temp file + rename), so concurrent readers (prefetch
  threads) and interrupted runs never see a half-written entry; an unreadable
  entry is treated as a miss and recomputed.

Off by default: the baseline and every benchmark must measure real compute.
Delete the folder to clear it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from cricket_detector.constants import (
    FEATURE_SPEC_VERSION,
    GRID_SIZE,
    RESIZE_SHAPE,
    TILES_PER_IMAGE,
)
from cricket_detector.features.descriptors import N_FEATURES

logger = logging.getLogger(__name__)


def cache_tag_info(backend: str, library_version: str | None = None) -> dict[str, Any]:
    """Everything besides the image bytes that the cached features depend on."""
    import cv2
    import PIL
    import skimage

    return {
        "feature_spec": FEATURE_SPEC_VERSION,
        "backend": backend,
        "library": library_version,
        "grid": GRID_SIZE,
        "resize_shape": list(RESIZE_SHAPE),
        "n_features": N_FEATURES,
        "numpy": np.__version__,
        "scikit-image": skimage.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
    }


class FeatureCache:
    """Content-addressed store of ``(64, N_FEATURES)`` float64 feature matrices."""

    def __init__(self, root: Path, tag_info: dict[str, Any]) -> None:
        blob = json.dumps(tag_info, sort_keys=True).encode()
        self.tag = hashlib.sha256(blob).hexdigest()[:16]
        self.directory = Path(root) / "features" / self.tag
        self.directory.mkdir(parents=True, exist_ok=True)
        meta = self.directory / "meta.json"
        if not meta.is_file():
            _atomic_write_bytes(meta, json.dumps(tag_info, indent=2, sort_keys=True).encode())

    @staticmethod
    def key(data: bytes) -> str:
        """Cache key of an image file's contents."""
        return hashlib.sha256(data).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.npy"

    def get(self, key: str) -> np.ndarray | None:
        """Cached features for ``key``, or ``None`` (missing or unreadable entry)."""
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            features = np.load(path, allow_pickle=False)
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable cache entry %s: %s", path, exc)
            return None
        if features.shape != (TILES_PER_IMAGE, N_FEATURES) or features.dtype != np.float64:
            logger.warning("Ignoring cache entry %s with shape %s", path, features.shape)
            return None
        return features

    def put(self, key: str, features: np.ndarray) -> None:
        path = self._path(key)
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, "wb") as handle:
                np.save(handle, np.ascontiguousarray(features, dtype=np.float64))
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()

    def __len__(self) -> int:
        return sum(1 for _ in self.directory.glob("*/*.npy"))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
