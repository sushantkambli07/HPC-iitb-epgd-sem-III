#!/usr/bin/env python3
"""Parity check: C++ features vs the Python baseline on real images.

Usage:  python cpp/tests/test_parity.py [--images 3] [--split train]
Exit code 0 only if every descriptor matches within the tolerance.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cricket_detector.constants import GRID_SIZE  # noqa: E402
from cricket_detector.features import cpp_backend  # noqa: E402
from cricket_detector.features.descriptors import DESCRIPTOR_SIZES, tile_feature_vector  # noqa: E402
from cricket_detector.features.tiling import iter_tiles, load_rgb, preprocess  # noqa: E402

RTOL, ATOL = 1e-9, 1e-11
# OpenCV's filter2D switches to a DFT for 21x21 kernels, which carries ~3e-9
# relative round-off; the C++ code does the exact direct convolution (it agrees
# with a NumPy direct convolution to ~3e-14). So Gabor gets a looser rtol.
RTOL_BY_DESCRIPTOR = {"gabor": 1e-8}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=3)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    print(cpp_backend.library_info())
    paths = sorted((ROOT / "data" / "raw" / args.split).glob("*.png"))[: args.images]
    if not paths:
        print("No images in data/raw - run prepare-data first")
        return 2
    worst = {name: 0.0 for name in DESCRIPTOR_SIZES}
    bad = {name: 0 for name in DESCRIPTOR_SIZES}
    for path in paths:
        rgb, gray = preprocess(load_rgb(path))
        ref = np.empty((GRID_SIZE * GRID_SIZE, sum(DESCRIPTOR_SIZES.values())))
        for i, j, tg, tr in iter_tiles(rgb, gray):
            ref[i * GRID_SIZE + j] = tile_feature_vector(tg, tr)
        got = cpp_backend.features_from_arrays(rgb, gray)
        start = 0
        for name, size in DESCRIPTOR_SIZES.items():
            r, g = ref[:, start:start + size], got[:, start:start + size]
            worst[name] = max(worst[name], float(np.max(np.abs(r - g))))
            bad[name] += int(np.sum(~np.isclose(g, r, rtol=RTOL_BY_DESCRIPTOR.get(name, RTOL), atol=ATOL)))
            start += size
        print(f"  checked {path.name}")
    ok = True
    print(f"\n{'descriptor':<10} {'max |diff|':>12} {'mismatches':>11}  (rtol)")
    for name in DESCRIPTOR_SIZES:
        flag = "OK" if bad[name] == 0 else "FAIL"
        ok &= bad[name] == 0
        print(f"{name:<10} {worst[name]:>12.3e} {bad[name]:>11}  {flag} ({RTOL_BY_DESCRIPTOR.get(name, RTOL):g})")
    print("\nPARITY OK" if ok else "\nPARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
