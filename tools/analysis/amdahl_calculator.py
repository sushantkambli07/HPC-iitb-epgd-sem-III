#!/usr/bin/env python3
"""Amdahl / Gustafson predictions - from a given fraction or from a measured run.

Amdahl (fixed problem size, strong scaling):  S(p) = 1 / ((1 - f) + f / p)
Gustafson (problem grows with p, weak scaling): S(p) = p - (1 - f)(p - 1)
where f is the fraction of the run that can be parallelised.

Use it BEFORE optimising: take a baseline run.json, declare which stages you
plan to parallelise, and get the best speedup you can hope for. Comparing that
ceiling with what you later measure is a strong report/viva talking point.

Usage:
    python tools/analysis/amdahl_calculator.py --fraction 0.8
    python tools/analysis/amdahl_calculator.py --run results/runs/<id>/run.json \
        --parallel extract.train,extract.test,train.selection,train.cv.*
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path


def amdahl(f: float, p: int) -> float:
    return 1.0 / ((1.0 - f) + f / p)


def gustafson(f: float, p: int) -> float:
    return p - (1.0 - f) * (p - 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fraction", type=float, help="parallel fraction f in [0, 1]")
    parser.add_argument("--run", type=Path, help="run.json of a baseline run")
    parser.add_argument("--parallel", default="",
                        help="comma-separated stage names or glob patterns (e.g. 'extract.*') "
                             "that you plan to parallelise")
    parser.add_argument("--workers", default="1,2,4,6,8,10,12,16,32,64")
    args = parser.parse_args()

    if args.run:
        record = json.loads(args.run.read_text(encoding="utf-8"))
        total = float(record["total_wall_s"])
        wanted = [s.strip() for s in args.parallel.split(",") if s.strip()]
        if not wanted:
            parser.error("--parallel is required with --run")
        chosen = [s for s in record["stages"]
                  if any(fnmatch.fnmatchcase(s["name"], w) for w in wanted)]
        parallel = sum(s["wall_s"] for s in chosen)
        f = parallel / total
        print(f"Run {record['run_id']}: total {total:.1f} s, parallelisable {parallel:.1f} s "
              f"-> f = {f:.3f}")
        print("Stages counted:", ", ".join(s["name"] for s in chosen) or "none - check names")
    elif args.fraction is not None:
        f = args.fraction
    else:
        parser.error("give --fraction or --run")
    if not 0.0 <= f <= 1.0:
        parser.error("fraction must be within [0, 1]")

    print(f"\nParallel fraction f = {f:.3f}; Amdahl ceiling 1/(1-f) = "
          f"{(1 / (1 - f)) if f < 1 else float('inf'):.1f}x\n")
    print(f"{'p':>5} {'Amdahl S':>10} {'efficiency':>11} {'Gustafson S':>12}")
    for p in (int(x) for x in args.workers.split(",")):
        s = amdahl(f, p)
        print(f"{p:>5} {s:>10.2f} {s / p:>11.2f} {gustafson(f, p):>12.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
