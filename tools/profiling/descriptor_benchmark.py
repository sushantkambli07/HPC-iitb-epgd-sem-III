#!/usr/bin/env python3
"""Micro-benchmark: cost of each feature descriptor and of image pre-processing.

Answers "which part of feature extraction is the hotspot?" with clean numbers
(no profiler overhead): median time per call of every descriptor on real tiles,
its share of the per-tile cost, and the per-image pre-processing cost
(decode, resize, gray). This is the evidence for prioritising E1c (serial
fixes) vs E2 (parallelism) and for the Amdahl estimate.

Usage:
    python tools/profiling/descriptor_benchmark.py --images 4 --repeats 5               # original photos
    python tools/profiling/descriptor_benchmark.py --images 4 --repeats 5 --augmented   # augmented images
Outputs: results/profiles/descriptor_benchmark.csv and .md
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path


def _median_time(fn, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--default", dest="dataset", action="store_const", const="default",
                      help="original photos (data/raw/train)")
    pick.add_argument("--augmented", dest="dataset", action="store_const", const="augmented",
                      help="augmented images (data/raw/augmented/train)")
    parser.add_argument("--out", type=Path, default=Path("results/profiles/descriptor_benchmark"))
    args = parser.parse_args()

    import pandas as pd

    from cricket_detector.data.annotations import load_annotations
    from cricket_detector.data.images import train_images
    from cricket_detector.datasets import load_run_config
    from cricket_detector.features.descriptors import DESCRIPTORS
    from cricket_detector.features.tiling import iter_tiles, load_rgb, preprocess

    cfg = load_run_config(args.config, (), args.dataset)
    paths = train_images(cfg.paths.train_images, load_annotations(cfg.paths.annotations),
                         cfg.data.image_extensions, args.images)

    per_image = {"decode (PIL)": [], "resize 800x600 + gray": []}
    per_tile: dict[str, list[float]] = {name: [] for name in DESCRIPTORS}
    for path in paths:
        per_image["decode (PIL)"].append(_median_time(lambda p=path: load_rgb(p), args.repeats))
        rgb = load_rgb(path)
        per_image["resize 800x600 + gray"].append(
            _median_time(lambda r=rgb: preprocess(r), args.repeats))
        resized, gray = preprocess(rgb)
        for _, _, tile_gray, tile_rgb in iter_tiles(resized, gray):
            for name, fn in DESCRIPTORS.items():
                per_tile[name].append(
                    _median_time(lambda f=fn, g=tile_gray, c=tile_rgb: f(g, c), args.repeats))

    rows = []
    for name, values in per_image.items():
        rows.append({"step": name, "scope": "per image", "median_ms": statistics.median(values) * 1e3})
    for name, values in per_tile.items():
        median = statistics.median(values)
        rows.append({"step": f"descriptor: {name}", "scope": "per tile", "median_ms": median * 1e3})
    df = pd.DataFrame(rows)
    df["ms_per_image"] = df.apply(
        lambda r: r.median_ms * (64 if r.scope == "per tile" else 1), axis=1)
    total = df["ms_per_image"].sum()
    df["share_%"] = 100 * df["ms_per_image"] / total
    df = df.sort_values("ms_per_image", ascending=False).round(3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out.with_suffix(".csv"), index=False)
    md = df.to_markdown(index=False) if _has_tabulate() else df.to_string(index=False)
    args.out.with_suffix(".md").write_text(
        f"Images: {len(paths)}, repeats: {args.repeats}. Estimated serial cost per image: "
        f"{total:.0f} ms\n\n{md}\n", encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\nEstimated serial extraction cost: {total:.0f} ms / image "
          f"-> {total * 326 / 1000 / 60:.1f} min for 326 images")
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())
