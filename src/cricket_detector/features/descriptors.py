"""Hand-crafted per-tile descriptors.

Ported 1:1 from the Sem-1 notebook ``group_03_02_feature_extraction.ipynb``
(class ``EnhancedCricketFeatureExtractor``). The numerical behaviour is kept
identical on purpose: this module is the *baseline* that the HPC experiments
are measured against, and the trained model depends on the exact feature
layout.

Feature vector per tile (3,290 values, in this order):

=========  =====  ==========================================================
group      size   description
=========  =====  ==========================================================
hog        3168   HOG, 9 orientations, 8x8 px cells, 2x2 blocks, L2-Hys
lbp          28   uniform LBP histograms at (P=8, R=1) and (P=16, R=2)
hsv_color    57   16-bin H/S/V histograms (48) + mean/std/3rd moment (9)
edge          9   Canny edge density (1) + Sobel direction histogram (8)
shape         5   contour count, area ratio, circularity, aspect, solidity
stats         7   mean, std, median, p25, p75, min, max of gray levels
gabor        16   mean/std of 8 Gabor responses (4 orientations x 2 freqs)
=========  =====  ==========================================================

HPC note: known baseline inefficiencies (the same uint8 tile is recomputed in
four functions, Gabor kernels are rebuilt for every tile) are intentionally
left in place. They are documented in ``docs/hpc/HPC_IMPROVEMENTS.md`` (E1c)
so their effect can be measured.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np
from skimage.color import rgb2hsv
from skimage.feature import hog, local_binary_pattern

# --------------------------------------------------------------------------
# Parameters (part of the feature contract - see constants.FEATURE_SPEC_VERSION)
# --------------------------------------------------------------------------
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (8, 8)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"

LBP_SCALES: tuple[tuple[int, int], ...] = ((8, 1), (16, 2))
HSV_BINS = 16

CANNY_LOW, CANNY_HIGH = 50, 150
EDGE_DIRECTION_BINS = 8

GABOR_KSIZE = (21, 21)
GABOR_SIGMA = 5
GABOR_THETAS: tuple[float, ...] = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GABOR_FREQUENCIES: tuple[float, ...] = (0.1, 0.2)
GABOR_GAMMA = 0.5
GABOR_PSI = 0

_EPS = 1e-7


def _to_uint8(tile_gray: np.ndarray) -> np.ndarray:
    """Convert a [0, 1] float tile to uint8 exactly as Sem-1 did (truncation)."""
    return (tile_gray * 255).astype(np.uint8)


def hog_features(tile_gray: np.ndarray, tile_rgb: np.ndarray | None = None) -> np.ndarray:
    """Histogram of oriented gradients (shape/edge structure)."""
    return hog(
        tile_gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
    )


def lbp_features(tile_gray: np.ndarray, tile_rgb: np.ndarray | None = None) -> np.ndarray:
    """Multi-scale uniform local binary pattern histograms (texture)."""
    tile_uint8 = _to_uint8(tile_gray)
    histograms = []
    for points, radius in LBP_SCALES:
        lbp = local_binary_pattern(tile_uint8, P=points, R=radius, method="uniform")
        n_bins = points + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        hist = hist.astype("float") / (hist.sum() + _EPS)
        histograms.append(hist)
    return np.concatenate(histograms)


def hsv_color_features(tile_gray: np.ndarray | None, tile_rgb: np.ndarray) -> np.ndarray:
    """HSV histograms plus colour moments (ball / pitch separation)."""
    tile_hsv = rgb2hsv(tile_rgb)

    hist_h, _ = np.histogram(tile_hsv[:, :, 0], bins=HSV_BINS, range=(0, 1))
    hist_s, _ = np.histogram(tile_hsv[:, :, 1], bins=HSV_BINS, range=(0, 1))
    hist_v, _ = np.histogram(tile_hsv[:, :, 2], bins=HSV_BINS, range=(0, 1))
    hsv_hist = np.concatenate([hist_h, hist_s, hist_v]).astype("float")
    hsv_hist /= hsv_hist.sum() + _EPS

    moments: list[float] = []
    for channel_index in range(3):
        channel = tile_hsv[:, :, channel_index].ravel()
        moments.extend(
            [
                np.mean(channel),
                np.std(channel),
                np.mean((channel - np.mean(channel)) ** 3),  # 3rd central moment
            ]
        )
    return np.concatenate([hsv_hist, moments])


def edge_density_features(tile_gray: np.ndarray, tile_rgb: np.ndarray | None = None) -> np.ndarray:
    """Canny edge density and Sobel gradient-direction histogram (bat / stump edges)."""
    tile_uint8 = _to_uint8(tile_gray)
    edges = cv2.Canny(tile_uint8, CANNY_LOW, CANNY_HIGH)
    edge_density = np.sum(edges > 0) / edges.size

    sobel_x = cv2.Sobel(tile_uint8, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(tile_uint8, cv2.CV_64F, 0, 1, ksize=3)
    edge_angles = np.arctan2(sobel_y, sobel_x)
    edge_hist, _ = np.histogram(edge_angles, bins=EDGE_DIRECTION_BINS, range=(-np.pi, np.pi))
    edge_hist = edge_hist.astype("float") / (np.sum(edge_hist) + _EPS)
    return np.concatenate([[edge_density], edge_hist])


def shape_features(tile_gray: np.ndarray, tile_rgb: np.ndarray | None = None) -> np.ndarray:
    """Contour statistics of the Otsu-thresholded tile (ball circularity etc.)."""
    tile_uint8 = _to_uint8(tile_gray)
    _, thresh = cv2.threshold(tile_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return np.zeros(5)

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    circularity = 4 * np.pi * area / (perimeter**2 + _EPS)
    _, _, width, height = cv2.boundingRect(largest)
    aspect_ratio = width / (height + _EPS)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    solidity = area / (hull_area + _EPS)
    return np.array(
        [len(contours), area / (thresh.size + _EPS), circularity, aspect_ratio, solidity]
    )


def statistical_features(tile_gray: np.ndarray, tile_rgb: np.ndarray | None = None) -> np.ndarray:
    """Order statistics of the gray-level intensities."""
    pixels = tile_gray.ravel()
    return np.array(
        [
            np.mean(pixels),
            np.std(pixels),
            np.median(pixels),
            np.percentile(pixels, 25),
            np.percentile(pixels, 75),
            np.min(pixels),
            np.max(pixels),
        ]
    )


def gabor_features(tile_gray: np.ndarray, tile_rgb: np.ndarray | None = None) -> np.ndarray:
    """Mean / std of Gabor filter responses (texture and orientation)."""
    tile_uint8 = _to_uint8(tile_gray)
    values: list[float] = []
    for theta in GABOR_THETAS:
        for frequency in GABOR_FREQUENCIES:
            # Baseline behaviour: the kernel is rebuilt for every tile (see module docstring).
            kernel = cv2.getGaborKernel(
                GABOR_KSIZE, GABOR_SIGMA, theta, 10 / frequency, GABOR_GAMMA, GABOR_PSI
            )
            filtered = cv2.filter2D(tile_uint8, cv2.CV_64F, kernel)
            values.extend([np.mean(filtered), np.std(filtered)])
    return np.array(values)


Descriptor = Callable[[np.ndarray, np.ndarray], np.ndarray]

#: Ordered registry - the order defines the column order of the feature table.
DESCRIPTORS: dict[str, Descriptor] = {
    "hog": hog_features,
    "lbp": lbp_features,
    "hsv_color": hsv_color_features,
    "edge": edge_density_features,
    "shape": shape_features,
    "stats": statistical_features,
    "gabor": gabor_features,
}

#: Expected length of every descriptor for a 100 x 75 tile (validated in tests).
DESCRIPTOR_SIZES: dict[str, int] = {
    "hog": 3168,
    "lbp": 28,
    "hsv_color": 57,
    "edge": 9,
    "shape": 5,
    "stats": 7,
    "gabor": 16,
}

N_FEATURES: int = sum(DESCRIPTOR_SIZES.values())  # 3290


def feature_columns() -> list[str]:
    """Column names of the feature table, e.g. ``x_hog_0 ... x_gabor_15``."""
    return [f"x_{name}_{index}" for name, size in DESCRIPTOR_SIZES.items() for index in range(size)]


def tile_feature_vector(tile_gray: np.ndarray, tile_rgb: np.ndarray) -> np.ndarray:
    """Concatenate all descriptors of one tile into a single float64 vector."""
    return np.concatenate([fn(tile_gray, tile_rgb) for fn in DESCRIPTORS.values()]).astype(
        np.float64, copy=False
    )
