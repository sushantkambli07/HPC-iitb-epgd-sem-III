#!/usr/bin/env python3
"""Dump pre-processed images as raw float64 for cpp/tests/profile_driver.cpp.

Usage: python cpp/tests/dump_images.py [--images 4] [--out cpp/build/profile_input]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from cricket_detector.features.tiling import load_rgb, preprocess  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", type=int, default=4)
ap.add_argument("--out", type=Path, default=ROOT / "cpp" / "build" / "profile_input")
args = ap.parse_args()
paths = sorted((ROOT / "data" / "raw" / "train").glob("*.png"))[: args.images]
args.out.mkdir(parents=True, exist_ok=True)
for i, p in enumerate(paths):
    rgb, gray = preprocess(load_rgb(p))
    np.ascontiguousarray(gray, dtype=np.float64).tofile(args.out / f"gray_{i}.bin")
    np.ascontiguousarray(rgb, dtype=np.float64).tofile(args.out / f"rgb_{i}.bin")
h, w = gray.shape
(args.out / "meta.txt").write_text(f"{h} {w} {len(paths)}\n")
print(f"Wrote {len(paths)} image(s) ({h}x{w}) to {args.out}")
