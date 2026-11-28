#!/usr/bin/env python3
"""Line-level profile of the feature-extraction hot path (line_profiler).

Instruments ``extract_image_features``, the tiling helpers and every
descriptor, runs them on N real images and reports time per *line*. Use this
after cProfile / py-spy have shown that extraction dominates, to see exactly
which statements (HOG call, Gabor filter2D, rgb2hsv, ...) cost the most.

Usage:
    python tools/profiling/profile_lines.py --images 5                 # original photos
    python tools/profiling/profile_lines.py --images 5 --augmented     # augmented images
Output: results/profiles/lines_extract.txt
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--images", type=int, default=5, help="number of training images")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--default", dest="dataset", action="store_const", const="default",
                      help="original photos (data/raw/train)")
    pick.add_argument("--augmented", dest="dataset", action="store_const", const="augmented",
                      help="augmented images (data/raw/augmented/train)")
    parser.add_argument("--out", type=Path, default=Path("results/profiles/lines_extract.txt"))
    args = parser.parse_args()

    try:
        from line_profiler import LineProfiler
    except ImportError:
        print("line_profiler missing: pip install -r requirements-hpc.txt")
        return 1

    from cricket_detector.data.annotations import load_annotations
    from cricket_detector.data.images import train_images
    from cricket_detector.datasets import load_run_config
    from cricket_detector.features import descriptors, extractor, tiling

    cfg = load_run_config(args.config, (), args.dataset)
    paths = train_images(cfg.paths.train_images, load_annotations(cfg.paths.annotations),
                         cfg.data.image_extensions, args.images)

    profiler = LineProfiler()
    for fn in (extractor.extract_image_features, tiling.load_rgb, tiling.preprocess,
               descriptors.tile_feature_vector, *descriptors.DESCRIPTORS.values()):
        profiler.add_function(fn)

    start = time.perf_counter()
    profiler.enable_by_count()
    try:
        for path in paths:
            extractor.extract_image_features(path)
    finally:
        profiler.disable_by_count()
    elapsed = time.perf_counter() - start

    buffer = io.StringIO()
    profiler.print_stats(stream=buffer, output_unit=1e-3, stripzeros=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"images={len(paths)} wall={elapsed:.2f}s (with instrumentation)\n"
                        f"unit: milliseconds\n\n{buffer.getvalue()}", encoding="utf-8")
    print(buffer.getvalue()[-3000:])
    print(f"\nFull report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
