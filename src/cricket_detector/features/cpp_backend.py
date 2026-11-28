"""C++/OpenMP feature backend (``cpp/``), loaded with ctypes.

The shared library computes hog, lbp, hsv_color, stats and gabor for all 64
tiles of an image in parallel (OpenMP). edge and shape (about 4 % of the tile
cost) stay in Python/OpenCV. The result has exactly the Sem-1 column layout
of :func:`cricket_detector.features.descriptors.tile_feature_vector`.

Library lookup order:
    1. ``$CRICKET_FEATURES_LIB`` (full path)
    2. ``<repo>/cpp/build/`` (cricket_features.dll / libcricket_features.so / .dylib)
Build it with ``cpp/build.bat`` (Windows) or ``cpp/build.sh`` (Linux/macOS).
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from cricket_detector.constants import GRID_SIZE, TILES_PER_IMAGE
from cricket_detector.features.descriptors import (
    DESCRIPTOR_SIZES,
    N_FEATURES,
    edge_density_features,
    shape_features,
)
from cricket_detector.features.tiling import iter_tiles, load_rgb, preprocess

logger = logging.getLogger(__name__)

#: Descriptors computed in C++, in the order the library writes them.
CPP_DESCRIPTORS: tuple[str, ...] = ("hog", "lbp", "hsv_color", "stats", "gabor")
CORE_WIDTH = sum(DESCRIPTOR_SIZES[name] for name in CPP_DESCRIPTORS)  # 3276

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LIB_NAMES = {
    "win32": ("cricket_features.dll", "libcricket_features.dll"),
    "darwin": ("libcricket_features.dylib",),
}.get(sys.platform, ("libcricket_features.so",))


class CppBackendError(RuntimeError):
    """The C++ library is missing or returned an error."""


def _candidates() -> list[Path]:
    env = os.environ.get("CRICKET_FEATURES_LIB")
    paths = [Path(env)] if env else []
    paths += [_REPO_ROOT / "cpp" / "build" / name for name in _LIB_NAMES]
    return paths


@lru_cache(maxsize=1)
def load_library() -> ctypes.CDLL:
    """Load (once) and type the shared library."""
    for path in _candidates():
        if path.is_file():
            if sys.platform == "win32":
                # MinGW runtime DLLs (libgomp, libstdc++) next to the library or on PATH
                os.add_dll_directory(str(path.parent))
            lib = ctypes.CDLL(str(path))
            break
    else:
        raise CppBackendError(
            "C++ feature library not found. Build it with cpp/build.bat (Windows) or "
            "cpp/build.sh, or set CRICKET_FEATURES_LIB. Looked in: "
            + ", ".join(str(p) for p in _candidates())
        )
    dbl_p = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.cf_extract_image.argtypes = [dbl_p, dbl_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, dbl_p, ctypes.c_int]
    lib.cf_extract_image.restype = ctypes.c_int
    lib.cf_core_width.restype = ctypes.c_int
    lib.cf_max_threads.restype = ctypes.c_int
    lib.cf_version.restype = ctypes.c_char_p
    if lib.cf_core_width() != CORE_WIDTH:
        raise CppBackendError(f"library core width {lib.cf_core_width()} != expected {CORE_WIDTH}")
    version = _parse_version(lib.cf_version().decode())
    if version < MIN_LIBRARY_VERSION:
        # Same features, only slower: v1.0 lacks the LBP / Gabor / stats optimisations.
        logger.warning(
            "C++ feature library %s is older than %s; rebuild it with cpp/build.bat (or cpp/build.sh) "
            "for the optimised descriptors", ".".join(map(str, version)),
            ".".join(map(str, MIN_LIBRARY_VERSION)),
        )
    return lib


#: Oldest library version with the v1.1 descriptor optimisations.
MIN_LIBRARY_VERSION: tuple[int, int, int] = (1, 1, 0)


def _parse_version(text: str) -> tuple[int, ...]:
    """``"cricket_features 1.1.0"`` -> ``(1, 1, 0)``; unknown formats sort as oldest."""
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(g) for g in match.groups()) if match else (0, 0, 0)


def resolve_threads(n_threads: int) -> int:
    """Turn ``features.n_threads`` into a concrete OpenMP thread count for this machine.

    * ``> 0``: exactly that many threads
    * ``0``: every logical CPU (OpenMP default)
    * ``< 0``: every logical CPU minus ``|n_threads|`` (at least 1); e.g. ``-2`` leaves two
      hardware threads for the prefetch loaders on any machine: 6 of 8 on a 4-core/8-thread
      Ryzen 5 3500U, 10 of 12 on a 10-core/12-thread i7-1355U.
    """
    available = load_library().cf_max_threads() or os.cpu_count() or 1
    if n_threads > 0:
        return n_threads
    return max(1, available + n_threads)


def library_info() -> dict[str, object]:
    lib = load_library()
    return {"version": lib.cf_version().decode(), "max_threads": lib.cf_max_threads(), "path": lib._name}


def core_features(image_rgb: np.ndarray, image_gray: np.ndarray, n_threads: int = 0) -> np.ndarray:
    """C++ part: ``(64, 3276)`` = hog | lbp | hsv_color | stats | gabor per tile."""
    lib = load_library()
    gray = np.ascontiguousarray(image_gray, dtype=np.float64)
    rgb = np.ascontiguousarray(image_rgb, dtype=np.float64)
    height, width = gray.shape
    out = np.empty((TILES_PER_IMAGE, CORE_WIDTH), dtype=np.float64)
    status = lib.cf_extract_image(gray, rgb, height, width, GRID_SIZE, out, int(n_threads))
    if status != 0:
        raise CppBackendError(f"cf_extract_image failed with status {status}")
    return out


def _offsets(names: tuple[str, ...]) -> dict[str, slice]:
    out, start = {}, 0
    for name in names:
        out[name] = slice(start, start + DESCRIPTOR_SIZES[name])
        start += DESCRIPTOR_SIZES[name]
    return out


_CORE = _offsets(CPP_DESCRIPTORS)
_FULL = _offsets(tuple(DESCRIPTOR_SIZES))
#: Descriptors computed in Python (OpenCV) for every tile, in this order.
PYTHON_DESCRIPTORS: tuple[str, ...] = ("edge", "shape")
_PY = _offsets(PYTHON_DESCRIPTORS)
PYTHON_WIDTH = sum(DESCRIPTOR_SIZES[name] for name in PYTHON_DESCRIPTORS)  # 14


def python_features(image_rgb: np.ndarray, image_gray: np.ndarray) -> np.ndarray:
    """Python part: ``(64, 14)`` = edge | shape per tile (OpenCV Canny, Sobel, contours).

    Needs only the pre-processed image, so it can run in a prefetch loader thread
    (``features.overlap_python``, A6) while the main thread runs the C++ core.
    """
    out = np.empty((TILES_PER_IMAGE, PYTHON_WIDTH), dtype=np.float64)
    for i, j, tile_gray, _tile_rgb in iter_tiles(image_rgb, image_gray):
        row = i * GRID_SIZE + j
        out[row, _PY["edge"]] = edge_density_features(tile_gray)
        out[row, _PY["shape"]] = shape_features(tile_gray)
    return out


def features_from_arrays(
    image_rgb: np.ndarray, image_gray: np.ndarray, n_threads: int = 0,
    prepared: np.ndarray | None = None,
) -> np.ndarray:
    """Full ``(64, 3290)`` Sem-1 feature matrix from a pre-processed image.

    ``prepared``: the :func:`python_features` of this image if they were computed already
    (in the load step); otherwise they are computed here, after the C++ core.
    """
    core = core_features(image_rgb, image_gray, n_threads)
    features = np.empty((TILES_PER_IMAGE, N_FEATURES), dtype=np.float64)
    for name in CPP_DESCRIPTORS:
        features[:, _FULL[name]] = core[:, _CORE[name]]
    python_part = prepared if prepared is not None else python_features(image_rgb, image_gray)
    for name in PYTHON_DESCRIPTORS:
        features[:, _FULL[name]] = python_part[:, _PY[name]]
    return features


def extract_image_features_cpp(path: Path, n_threads: int = 0) -> np.ndarray:
    """Drop-in replacement for ``extractor.extract_image_features`` (C++ backend)."""
    image_rgb, image_gray = preprocess(load_rgb(path))
    return features_from_arrays(image_rgb, image_gray, n_threads)
