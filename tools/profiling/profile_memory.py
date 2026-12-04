#!/usr/bin/env python3
"""Memory profile of a cricket-detector command (tracemalloc + peak RSS).

tracemalloc tracks Python and NumPy allocations, so it shows *where* memory is
allocated (e.g. the 1+ GB CSV parse in ``read_csv`` or the float64 feature
matrix). Peak RSS is the operating-system view (what actually limits you on a
16 GB laptop). Use it to quantify the memory side of E1a/E1b (float32,
binary storage) and the cost of N worker processes.

Usage:
    python tools/profiling/profile_memory.py --name aug_extract25 -- extract --augmented --img 25
    python tools/profiling/profile_memory.py --name aug_label100 -- label --augmented --img 100
Output: results/profiles/<name>_memory.txt
The profiled run is labelled ``profiler=tracemalloc`` in its run.json, summary.md and final/RESULTS.md.

Note: tracemalloc slows allocation-heavy code a lot (the CSV parse in `label`
runs ~10x slower). Keep to small sizes (--img 25 to 100); `label` needs the
`extract` of the same dataset and size first.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import tracemalloc
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, default=Path("results/profiles"))
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--frames", type=int, default=1,
                        help="traceback depth per allocation (higher = slower)")
    parser.add_argument("cli_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cli_args = [a for a in args.cli_args if a != "--"]
    if not cli_args:
        parser.error("pass the cricket-detector command after --")

    from cricket_detector.cli import main as cli_main
    from cricket_detector.observability import peak_rss_mb

    os.environ.setdefault("CRICKET_PROFILER", "tracemalloc")  # recorded in run.json / RESULTS.md
    tracemalloc.start(args.frames)
    t0 = time.perf_counter()
    code = cli_main(cli_args)
    elapsed = time.perf_counter() - t0
    current, peak = tracemalloc.get_traced_memory()
    snapshot = tracemalloc.take_snapshot()
    tracemalloc.stop()

    lines = [
        f"command      : {' '.join(cli_args)}",
        f"exit code    : {code}",
        f"wall         : {elapsed:.1f} s (tracemalloc adds overhead)",
        f"traced peak  : {peak / 1024**2:.1f} MB (Python + NumPy allocations)",
        f"traced now   : {current / 1024**2:.1f} MB",
        f"process peak : {peak_rss_mb():.1f} MB RSS (operating system view)",
        "",
        f"Top {args.top} allocation sites still alive at the end (by size):",
    ]
    for stat in snapshot.statistics("lineno")[: args.top]:
        frame = stat.traceback[0]
        lines.append(f"{stat.size / 1024**2:9.2f} MB  {stat.count:8d} blocks  "
                     f"{Path(frame.filename).name}:{frame.lineno}")
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / f"{args.name}_memory.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"Report: {report}")
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
