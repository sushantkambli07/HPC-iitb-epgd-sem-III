#!/usr/bin/env python3
"""Where does the time go? Stage breakdown of one run (or before/after of two runs).

Reads ``results/runs/<run_id>/run.json`` files written by every command and
prints each stage's wall time, CPU time, CPU/wall ratio (~1 = one busy core,
>1 = multi-threaded native code, <1 = waiting on I/O) and share of the total.
With two runs it shows the per-stage speedup - the "before vs after" table of
the report.

Usage:
    python tools/analysis/stage_breakdown.py --latest run-all
    python tools/analysis/stage_breakdown.py results/runs/<A>/run.json results/runs/<B>/run.json --plot
Outputs: printed table + results/analysis/stage_breakdown.{md,png} with --plot
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def load(path: Path) -> tuple[str, pd.DataFrame, float]:
    record = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(record["stages"])[["name", "wall_s", "cpu_s", "peak_rss_mb"]]
    df["cpu_per_wall"] = (df["cpu_s"] / df["wall_s"]).where(df["wall_s"] > 0)
    total = float(record.get("total_wall_s") or df["wall_s"].sum())
    df["share_%"] = 100 * df["wall_s"] / total
    return record["run_id"], df, total


def latest(runs_dir: Path, command: str) -> Path:
    candidates = sorted(runs_dir.glob(f"*-{command}-*/run.json"))
    if not candidates:
        raise SystemExit(f"No run.json for command {command!r} in {runs_dir}")
    return candidates[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, help="one or two run.json files")
    parser.add_argument("--latest", metavar="COMMAND", help="use the newest run of COMMAND")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args()

    paths = list(args.runs)
    if args.latest:
        paths.append(latest(args.runs_dir, args.latest))
    if not 1 <= len(paths) <= 2:
        parser.error("give one or two run.json files (or --latest COMMAND)")

    run_a, a, total_a = load(paths[0])
    if len(paths) == 1:
        table = a.sort_values("wall_s", ascending=False)
        header = f"Run {run_a}: total {total_a:.1f} s"
    else:
        run_b, b, total_b = load(paths[1])
        table = a.merge(b, on="name", how="outer", suffixes=("_before", "_after"))
        table["speedup"] = table["wall_s_before"] / table["wall_s_after"]
        table = table[["name", "wall_s_before", "wall_s_after", "speedup",
                       "peak_rss_mb_before", "peak_rss_mb_after"]].sort_values(
            "wall_s_before", ascending=False)
        header = (f"Before {run_a} ({total_a:.1f} s) vs after {run_b} ({total_b:.1f} s): "
                  f"end-to-end speedup {total_a / total_b:.2f}x")
    text = f"{header}\n\n{table.round(3).to_string(index=False)}\n"
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "stage_breakdown.md").write_text(text, encoding="utf-8")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        top = a.sort_values("wall_s", ascending=True).tail(15)
        fig, ax = plt.subplots(figsize=(9, 0.4 * len(top) + 1.5))
        ax.barh(top["name"], top["wall_s"], color="#43A047", label=f"before ({run_a[:15]})")
        if len(paths) == 2:
            after = b.set_index("name").reindex(top["name"])["wall_s"]
            ax.barh(top["name"], after.to_numpy(), color="#1E88E5", alpha=0.7,
                    label=f"after ({run_b[:15]})")
        ax.set_xlabel("wall time (s)")
        ax.legend()
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out / "stage_breakdown.png", dpi=140)
        print(f"Plot: {args.out / 'stage_breakdown.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
