"""Image loading, resizing and 8x8 tiling."""

from __future__ import annotations

import io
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


def decode_rgb(data: bytes, source: Path | str = "<bytes>") -> np.ndarray:
    """Same as :func:`load_rgb` for an already-read file (identical pixels).

    Used by the feature cache, which reads each file once to hash it and then
    decodes the same bytes instead of opening the file a second time.
    """
    try:
        with Image.open(io.BytesIO(data)) as img:
            return np.asarray(img.convert("RGB"))
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise ImageReadError(f"Cannot read image {source}: {exc}") from exc


def preprocess(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resize to :data:`RESIZE_SHAPE` (float64, [0, 1]) and compute the gray image."""
    resized = resize(image_rgb, RESIZE_SHAPE, anti_aliasing=True)
    gray = rgb2gray(resized)
    return resized, gray


def iter_tiles(
    image_rgb: np.ndarray, image_gray: np.ndarray, grid_size: int = GRID_SIZE
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(tile_i, tile_j, tile_gray, tile_rgb)`` in row-major order.

    ``tile_i`` is the row (top -> bottom), ``tile_j`` the column (left -> right),
    matching the (row, column) convention of the annotation tool.
    """
    height, width = image_gray.shape
    tile_h = height // grid_size
    tile_w = width // grid_size
    for i in range(grid_size):
        for j in range(grid_size):
            y0, y1 = i * tile_h, (i + 1) * tile_h
            x0, x1 = j * tile_w, (j + 1) * tile_w
            yield i, j, image_gray[y0:y1, x0:x1], image_rgb[y0:y1, x0:x1]
