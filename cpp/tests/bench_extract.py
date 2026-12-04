#!/usr/bin/env python3
"""Benchmark: per-image feature extraction, Python baseline vs C++/OpenMP.

Times the descriptor part (pre-processing excluded, it is identical for both)
and the full per-image call, for the C++ backend at several thread counts.

Usage:  python cpp/tests/bench_extract.py [--images 4] [--threads 1,2,4,8] [--repeats 3]
Writes: results/profiles/cpp_extract_benchmark.md
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from cricket_detector.constants import GRID_SIZE  # noqa: E402
from cricket_detector.features import cpp_backend  # noqa: E402
from cricket_detector.features.descriptors import tile_feature_vector  # noqa: E402
from cricket_detector.features.tiling import iter_tiles, load_rgb, preprocess  # noqa: E402


def python_features(rgb, gray):
    out = np.empty((GRID_SIZE * GRID_SIZE, 3290))
    for i, j, tg, tr in iter_tiles(rgb, gray):
        out[i * GRID_SIZE + j] = tile_feature_vector(tg, tr)
    return out


def median_time(fn, repeats):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    cores = os.cpu_count() or 1
    default_threads = ",".join(str(t) for t in sorted({1, 2, 4, 8, cores}) if t <= cores)
    ap.add_argument("--threads", default=default_threads)
    args = ap.parse_args()

    info = cpp_backend.library_info()
    paths = sorted((ROOT / "data" / "raw" / "train").glob("*.png"))[: args.images]
    if not paths:
        print("No images in data/raw/train - run prepare-data first")
        return 2
    images = [preprocess(load_rgb(p)) for p in paths]
    t_pre = median_time(lambda: preprocess(load_rgb(paths[0])), args.repeats)

    def per_image(fn):
        return statistics.mean(median_time(lambda im=im: fn(*im), args.repeats) for im in images)

    t_py = per_image(python_features)
    rows = [("Python baseline (serial)", 1, t_py)]
    for t in [int(x) for x in args.threads.split(",")]:
        rows.append(("C++ / OpenMP", t, per_image(lambda r, g, t=t: cpp_backend.features_from_arrays(r, g, t))))

    lines = [
        "# Feature extraction benchmark: Python vs C++/OpenMP",
        "",
        f"* Library: {info['version']}, OpenMP max threads {info['max_threads']}, logical cores {cores}",
        f"* {len(paths)} image(s) x {args.repeats} repeats (median), 64 tiles per image",
        f"* Pre-processing (decode + resize + gray, unchanged, Python): {t_pre * 1000:.0f} ms / image",
        "* C++ time includes edge + shape, which stay in Python/OpenCV",
        "",
        "| Backend | Threads | Descriptors ms / image | Speed-up vs Python | Efficiency |",
        "|---|---:|---:|---:|---:|",
    ]
    t1 = rows[1][2]
    for name, t, sec in rows:
        speed = t_py / sec
        eff = f"{(t1 / sec) / t * 100:.0f} %" if name.startswith("C++") else "-"
        lines.append(f"| {name} | {t} | {sec * 1000:.1f} | {speed:.1f}x | {eff} |")
    lines += [
        "",
        "Projected extraction for all 390 images (pre-processing + descriptors): "
        + ", ".join(f"{name.split()[0]} {t}t: {(t_pre + sec) * 390 / 60:.1f} min" for name, t, sec in rows),
    ]
    text = "\n".join(lines)
    print(text)
    out = ROOT / "results" / "profiles" / "cpp_extract_benchmark.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nWritten {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
