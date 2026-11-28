"""Image loading, resizing and 8x8 tiling."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.transform import resize

from cricket_detector.constants import GRID_SIZE, RESIZE_SHAPE


class ImageReadError(RuntimeError):
    """Raised when an image file cannot be decoded."""


def load_rgb(path: Path) -> np.ndarray:
    """Load an image as a ``uint8`` array of shape (H, W, 3).

    Pillow's ``convert("RGB")`` is a no-op for RGB files (identical pixels to
    ``skimage.io.imread`` used in Sem-1) and additionally normalises RGBA,
    palette and grayscale files, which crashed the Sem-1 notebook.
    """
    try:
        with Image.open(path) as img:
            return np.asarray(img.convert("RGB"))
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise ImageReadError(f"Cannot read image {path}: {exc}") from exc


def preprocess(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resize to :data:`RESIZE_SHAPE` (float64, [0, 1]) and compute the gray image."""
    resized = resize(image_rgb, RESIZE_SHAPE, anti_aliasing=True)
    gray = rgb2gray(resized)
    return resized, gray


def tile_slices(
    shape: tuple[int, ...], grid_size: int = GRID_SIZE
) -> Iterator[tuple[int, int, slice, slice]]:
    """Yield ``(tile_i, tile_j, rows, cols)`` of the 8x8 grid in row-major order."""
    height, width = shape[:2]
    tile_h = height // grid_size
    tile_w = width // grid_size
    for i in range(grid_size):
        for j in range(grid_size):
            yield (i, j, slice(i * tile_h, (i + 1) * tile_h),
                   slice(j * tile_w, (j + 1) * tile_w))


def iter_tiles(
    image_rgb: np.ndarray, image_gray: np.ndarray, grid_size: int = GRID_SIZE,
    *, contiguous: bool = False,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(tile_i, tile_j, tile_gray, tile_rgb)`` in row-major order.

    ``tile_i`` is the row (top -> bottom), ``tile_j`` the column (left -> right),
    matching the (row, column) convention of the annotation tool.

    Memory layout [HPC S2, FUND memory hierarchy, lecture ``cache_locality.c``]:
    the baseline yields *views*. A 100 x 75 gray tile is 100 rows of 600 B that lie
    4,800 B apart in the 800 x 600 image (14,400 B for RGB), so every row starts a new
    cache line run. That is strided, not unit-stride, access. With
    ``contiguous=True`` each tile is copied once into its own dense block (60 KB gray +
    180 KB RGB, small enough for the 1 MB L2), and all 7 descriptors then read
    unit-stride memory. The values are identical. Profiling (L1D miss 2.5 %) predicts
    only a small gain, and S2 measures it.
    """
    for i, j, rows, cols in tile_slices(image_gray.shape, grid_size):
        tile_gray, tile_rgb = image_gray[rows, cols], image_rgb[rows, cols]
        if contiguous:
            tile_gray = np.ascontiguousarray(tile_gray)
            tile_rgb = np.ascontiguousarray(tile_rgb)
        yield i, j, tile_gray, tile_rgb
