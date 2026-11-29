#!/usr/bin/env python3
"""Where the time of the C++ extraction goes per image, and which thread split is fastest (A6).

Plan item A6 (runbook/OPTIMISATION_PLAN_AUGMENTED.md): the C++ backend leaves the edge and shape
descriptors in Python, on the main thread, while the OpenMP workers wait. ``features.overlap_python``
moves them into the prefetch loaders. Whether that helps depends on the per-image costs and on how
the logical CPUs are split between OpenMP threads and loaders, so measure before choosing.

Part 1, per image, one step at a time (median over the images):
    load (decode + resize + gray), C++ core at each OpenMP thread count, Python edge + shape.
Part 2, end to end (``extract_dataset``, as the pipeline runs it) for each combination of
    ``n_threads`` x ``prefetch`` x ``overlap_python``: images per second. The features of every
    combination are compared with the first one, bit for bit.

Usage (C++ library built with cpp/build.bat; about 1-3 min for 25 images):
    python tools/profiling/extraction_split.py --images 25
    python tools/profiling/extraction_split.py --images 25 --combos -2:2:0 -2:2:1 -4:4:1 -3:3:1
Close other heavy programs first: the numbers are timings (runbook step 4.1).
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from cricket_detector.features import cpp_backend  # noqa: E402
from cricket_detector.features.extractor import extract_dataset, opencv_threads  # noqa: E402
from cricket_detector.features.tiling import load_rgb, preprocess  # noqa: E402

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def _seconds(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def _combo(text: str) -> tuple[int, int, bool]:
    n_threads, prefetch, overlap = (int(part) for part in text.split(":"))
    return n_threads, prefetch, bool(overlap)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data/raw/augmented/train")
    parser.add_argument("--images", type=int, default=25)
    parser.add_argument("--threads", type=int, nargs="+", default=[-2, -4, 0],
                        help="features.n_threads values for part 1")
    parser.add_argument("--combos", type=_combo, nargs="+",
                        default=[_combo(c) for c in ("-2:2:0", "-2:2:1", "-3:3:1", "-4:4:1")],
                        help="n_threads:prefetch:overlap_python for part 2")
    parser.add_argument("--opencv-threads", type=int, default=0,
                        help="features.opencv_threads during the measurement (-1 = OpenCV default)")
    args = parser.parse_args()

    paths = sorted(p for p in args.images_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    paths = paths[: args.images]
    if not paths:
        print(f"No images in {args.images_dir}")
        return 1
    info = cpp_backend.library_info()
    cv_threads = None if args.opencv_threads < 0 else args.opencv_threads
    print(f"{len(paths)} images from {args.images_dir}; {info['version']}; "
          f"{os.cpu_count()} logical CPUs; OpenCV threads: {cv_threads if cv_threads is not None else 'default'}")

    with opencv_threads(cv_threads):
        # ---- part 1: per-image cost of each step, serially
        load_s, python_s = [], []
        core_s: dict[int, list[float]] = {t: [] for t in args.threads}
        for path in paths:
            t0 = time.perf_counter()
            rgb, gray = preprocess(load_rgb(path))
            load_s.append(time.perf_counter() - t0)
            python_s.append(_seconds(partial(cpp_backend.python_features, rgb, gray)))
            for setting in args.threads:
                n = cpp_backend.resolve_threads(setting)
                core_s[setting].append(_seconds(partial(cpp_backend.core_features, rgb, gray, n)))

        print("\nPart 1: median seconds per image, one step at a time")
        print("| Step | s / image |\n|---|---:|")
        print(f"| load: decode + resize + gray | {statistics.median(load_s):.4f} |")
        print(f"| Python edge + shape (64 tiles) | {statistics.median(python_s):.4f} |")
        for setting, samples in core_s.items():
            n = cpp_backend.resolve_threads(setting)
            print(f"| C++ core, n_threads={setting} ({n} threads) | {statistics.median(samples):.4f} |")

        # ---- part 2: end to end, as the pipeline runs it
        print("\nPart 2: extract_dataset end to end")
        print("| n_threads | OpenMP threads | prefetch | overlap_python | images/s | main thread waited for loads (s) | features |")
        print("|---:|---:|---:|---|---:|---:|---|")
        reference = None
        for n_threads, prefetch, overlap in args.combos:
            n = cpp_backend.resolve_threads(n_threads)
            kwargs = {"compute": partial(cpp_backend.features_from_arrays, n_threads=n),
                      "prefetch": prefetch, "progress_every": 0}
            if overlap:
                kwargs["prepare"] = cpp_backend.python_features
            table, report = extract_dataset(paths, **kwargs)
            values = table.iloc[:, 3:].to_numpy()
            if reference is None:
                reference, same = values, "reference"
            else:
                same = "identical" if np.array_equal(values, reference) else "**DIFFERENT**"
            print(f"| {n_threads} | {n} | {prefetch} | {'yes' if overlap else 'no'} | "
                  f"{report.images_per_second:.2f} | {report.load_wait_seconds:.2f} | {same} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
