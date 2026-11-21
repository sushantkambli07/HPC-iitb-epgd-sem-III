#!/usr/bin/env python3
"""Speedup, efficiency, Karp-Flatt and an Amdahl fit from benchmark results.

Reads results/benchmarks/benchmarks.csv (written by run_benchmark.py), keeps the
non-warm-up rows of one experiment and one stage, takes the MEDIAN wall time
per sweep point and computes:

    speedup     S(p) = T(baseline point) / T(p)
    efficiency  E(p) = S(p) / p                         (only if p = #workers)
    Karp-Flatt  e(p) = (1/S - 1/p) / (1 - 1/p)          (experimentally determined
                                                          serial fraction, p > 1)
    Amdahl fit  f    = argmin sum (S_i - 1/((1-f) + f/p_i))^2   (parallel fraction)

Interpretation: a roughly constant e(p) means a genuine serial part limits you;
an e(p) that GROWS with p means parallel overhead (process start-up, pickling,
communication, load imbalance, oversubscription) is the limiter.

Usage:
    python tools/analysis/scaling_analysis.py --experiment E3a --stage train.selection \
        --param training.feature_selection.rfe_n_jobs --workers --plot
    python tools/analysis/scaling_analysis.py --experiment E0 --stage TOTAL
Outputs: results/analysis/<experiment>_<stage>.{csv,md,png}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def amdahl(f: float, p: np.ndarray) -> np.ndarray:
    return 1.0 / ((1.0 - f) + f / p)


def fit_amdahl(p: np.ndarray, s: np.ndarray) -> float:
    grid = np.linspace(0.0, 1.0, 10001)
    errors = [np.sum((s - amdahl(f, p)) ** 2) for f in grid]
    return float(grid[int(np.argmin(errors))])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("results/benchmarks/benchmarks.csv"))
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--stage", default="TOTAL", help="stage name or TOTAL")
    parser.add_argument("--param", default=None,
                        help="sweep key to use as x-axis (default: the only swept key)")
    parser.add_argument("--workers", action="store_true",
                        help="the parameter is a worker/thread count -> efficiency, Karp-Flatt, Amdahl")
    parser.add_argument("--baseline", default=None, help="parameter value used as reference")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df = df[(df["experiment"] == args.experiment) & (df["stage"] == args.stage)]
    df = df[~df["warmup"].astype(str).str.lower().eq("true")]
    df = df[df["status"] == "success"]
    if df.empty:
        print("No matching successful, non-warm-up rows.")
        return 1

    params = df["params"].apply(json.loads)
    keys = sorted({k for p in params for k in p})
    if args.param is None:
        if len(keys) > 1:
            print(f"Several swept keys {keys}; choose one with --param")
            return 1
        args.param = keys[0] if keys else None
    df = df.assign(x=params.apply(lambda p: p.get(args.param, "baseline")) if args.param
                   else "baseline")

    summary = (df.groupby("x")["wall_s"].agg(["median", "min", "max", "count"])
                 .reset_index().rename(columns={"median": "median_s", "min": "min_s",
                                                "max": "max_s", "count": "n"}))
    if args.workers:
        summary["p"] = pd.to_numeric(summary["x"], errors="coerce")
        summary = summary.sort_values("p").reset_index(drop=True)
    base_value = args.baseline if args.baseline is not None else summary["x"].iloc[0]
    base_rows = summary[summary["x"].astype(str) == str(base_value)]
    if base_rows.empty:
        print(f"Baseline value {base_value!r} not found in {summary['x'].tolist()}")
        return 1
    t_base = float(base_rows["median_s"].iloc[0])
    summary["speedup"] = t_base / summary["median_s"]
    summary["spread_%"] = 100 * (summary["max_s"] - summary["min_s"]) / summary["median_s"]

    amdahl_f = None
    if args.workers:
        p = summary["p"].to_numpy(float)
        s = summary["speedup"].to_numpy(float)
        summary["efficiency"] = s / p
        with np.errstate(divide="ignore", invalid="ignore"):
            summary["karp_flatt_e"] = np.where(p > 1, (1 / s - 1 / p) / (1 - 1 / p), np.nan)
        amdahl_f = fit_amdahl(p, s)
        summary["amdahl_fit_S"] = amdahl(amdahl_f, p)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{args.experiment}_{args.stage.replace('.', '-')}"
    summary.round(4).to_csv(stem.with_suffix(".csv"), index=False)
    lines = [f"# {args.experiment} - stage `{args.stage}` vs `{args.param}`", "",
             f"Reference: {args.param} = {base_value} (median {t_base:.2f} s). "
             "Median of non-warm-up repeats; spread = (max-min)/median.", ""]
    if amdahl_f is not None:
        lines += [f"Amdahl fit: parallel fraction f = {amdahl_f:.3f} -> "
                  f"max speedup 1/(1-f) = {1 / max(1 - amdahl_f, 1e-9):.1f}x", ""]
    lines.append(summary.round(3).to_string(index=False))
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if args.plot:
        _plot(summary, args, amdahl_f, stem.with_suffix(".png"))
    return 0


def _plot(summary: pd.DataFrame, args, amdahl_f, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.workers:
        p = summary["p"].to_numpy(float)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(p, summary["speedup"], "o-", color="#1E88E5", label="measured")
        ax1.plot(p, p / p[0], "--", color="grey", label="ideal (linear)")
        if amdahl_f is not None:
            dense = np.linspace(p.min(), p.max(), 100)
            ax1.plot(dense, amdahl(amdahl_f, dense) / amdahl(amdahl_f, p[0]), ":",
                     color="#E53935", label=f"Amdahl f={amdahl_f:.2f}")
        ax1.set(xlabel=args.param, ylabel="speedup", title="Speedup")
        ax1.legend()
        ax2.plot(p, summary["efficiency"], "o-", color="#43A047")
        ax2.set(xlabel=args.param, ylabel="efficiency S/p", ylim=(0, 1.05), title="Efficiency")
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
    else:
        fig, ax1 = plt.subplots(figsize=(7, 4.2))
        ax1.bar(summary["x"].astype(str), summary["median_s"], color="#1E88E5",
                yerr=[summary["median_s"] - summary["min_s"], summary["max_s"] - summary["median_s"]],
                capsize=4)
        ax1.set(xlabel=args.param or "", ylabel="wall time (s), median [min-max]")
        ax1.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{args.experiment} - {args.stage}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"Plot: {path}")


if __name__ == "__main__":
    sys.exit(main())
