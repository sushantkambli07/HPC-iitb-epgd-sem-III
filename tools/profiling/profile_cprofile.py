#!/usr/bin/env python3
"""Run any ``cricket-detector`` command under cProfile (instrumentation profiler).

cProfile records every Python function call (exact call counts, ~1.5-3x
overhead). Use it to find *which functions* dominate; use py-spy (sampling)
to confirm with low overhead and to see worker processes.

Usage (everything after ``--`` is passed to cricket-detector):
    python tools/profiling/profile_cprofile.py --name extract20 -- \
        extract --split train -o data.train_subset=20
    snakeviz results/profiles/extract20.prof          # interactive icicle view

Outputs in results/profiles/: <name>.prof, <name>_cumulative.txt, <name>_tottime.txt
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="output file stem")
    parser.add_argument("--out", type=Path, default=Path("results/profiles"))
    parser.add_argument("--top", type=int, default=40, help="rows in the text reports")
    parser.add_argument("cli_args", nargs=argparse.REMAINDER,
                        help="-- <cricket-detector arguments>")
    args = parser.parse_args()
    cli_args = [a for a in args.cli_args if a != "--"]
    if not cli_args:
        parser.error("pass the cricket-detector command after --")

    from cricket_detector.cli import main as cli_main

    args.out.mkdir(parents=True, exist_ok=True)
    prof_path = args.out / f"{args.name}.prof"
    profiler = cProfile.Profile()
    start = time.perf_counter()
    exit_code = profiler.runcall(cli_main, cli_args)
    elapsed = time.perf_counter() - start
    profiler.dump_stats(prof_path)

    for sort_key in ("cumulative", "tottime"):
        buffer = io.StringIO()
        stats = pstats.Stats(profiler, stream=buffer).strip_dirs().sort_stats(sort_key)
        stats.print_stats(args.top)
        report = args.out / f"{args.name}_{sort_key}.txt"
        report.write_text(f"command: {' '.join(cli_args)}\nwall: {elapsed:.2f}s "
                          f"(includes profiler overhead)\n\n{buffer.getvalue()}", encoding="utf-8")
    print(f"exit={exit_code} wall={elapsed:.1f}s")
    print(f"profile : {prof_path}\nreports : {args.out}/{args.name}_[cumulative|tottime].txt")
    print(f"view    : snakeviz {prof_path}")
    return int(exit_code)


if __name__ == "__main__":
    sys.exit(main())
