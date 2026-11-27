#!/usr/bin/env python3
"""Summarise a py-spy ``--format raw`` profile by pipeline step.

py-spy's flame graph is great to look at; this turns the same samples into a
table for the report. Each sample is attributed to the innermost frame that
matches a known step (Python descriptor, C++ descriptor, resize, CSV write ...).
Works for Python-only profiles and for ``py-spy --native`` profiles of the C++
backend (C++ function names appear as native frames).

Usage:
    py-spy record --native --format raw -o extract.raw -- python -m cricket_detector extract ...
    python tools/profiling/pyspy_summary.py extract.raw [--top 15] [--md out.md]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

# (label, regex on a frame name), checked innermost frame first; first match wins.
STEPS: list[tuple[str, str]] = [
    ("C++ gabor (FFT)", r"\bgabor\b(?!_features)|fft2d|FFT::run"),
    ("C++ lbp", r"lbp_scale|(?<!_)\blbp\("),
    ("C++ hog", r"\bhog\("),
    ("C++ hsv_color", r"\bhsv_color\("),
    ("C++ stats", r"\bstats\(|np_percentile|pairwise_sum"),
    ("C++ other (tile copy, OpenMP)", r"cf_extract_image|libgomp|GOMP_|gomp_"),
    ("Py hog", r"^hog_features "),
    ("Py lbp", r"^lbp_features "),
    ("Py hsv_color", r"^hsv_color_features "),
    ("Py edge (OpenCV)", r"^edge_density_features "),
    ("Py shape (OpenCV)", r"^shape_features "),
    ("Py stats", r"^statistical_features "),
    ("Py gabor", r"^gabor_features "),
    ("Resize + gray (skimage)", r"^preprocess "),
    ("Image decode (PIL)", r"^(load_rgb|decode_rgb) "),
    ("Feature table / CSV write", r"^(write_table|_to_table|to_csv) "),
    ("Imports / start-up", r"_find_and_load|^<module> \(cricket_detector/cli"),
]
_COMPILED = [(label, re.compile(rx)) for label, rx in STEPS]


def classify(frames: list[str]) -> str:
    for frame in reversed(frames):  # innermost first
        for label, rx in _COMPILED:
            if rx.search(frame):
                return label
    return "Other"


def leaf_name(frames: list[str]) -> str:
    return re.sub(r" \(.*\)$", "", frames[-1]) if frames else "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--md", type=Path, help="also write the tables as markdown")
    args = ap.parse_args()

    steps: Counter[str] = Counter()
    leaves: Counter[str] = Counter()
    threads: Counter[str] = Counter()
    total = 0
    for line in args.raw.read_text(encoding="utf-8", errors="replace").splitlines():
        stack, _, count = line.rpartition(" ")
        if not stack or not count.isdigit():
            continue
        n = int(count)
        frames = stack.split(";")
        if frames and frames[0].startswith("thread ("):
            threads[frames[0]] += n
            frames = frames[1:]
        steps[classify(frames)] += n
        leaves[leaf_name(frames)] += n
        total += n

    out = [f"# py-spy summary: {args.raw.name}", "", f"{total} samples", "",
           "| Step | Samples | Share |", "|---|---:|---:|"]
    out += [f"| {k} | {v} | {v / total:.1%} |" for k, v in steps.most_common()]
    out += ["", f"Top {args.top} leaf functions (self time)", "",
            "| Function | Samples | Share |", "|---|---:|---:|"]
    out += [f"| `{k[:70]}` | {v} | {v / total:.1%} |" for k, v in leaves.most_common(args.top)]
    if len(threads) > 1:
        out += ["", "Samples per thread (busy threads only)", "",
                "| Thread | Samples |", "|---|---:|"]
        out += [f"| {k} | {v} |" for k, v in threads.most_common()]
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
