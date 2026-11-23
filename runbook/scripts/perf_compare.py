#!/usr/bin/env python3
"""Performance tables from results/benchmarks/benchmarks.csv (written by run_benchmark.py).

Two views that tools/analysis/scaling_analysis.py does not cover:

  points   median, spread and speedup of EVERY point of one experiment, including
           2-D sweeps (e.g. E4: cv_n_jobs x random_forest.n_jobs -> heat-map data)
  compare  per-stage before/after of two DIFFERENT experiments or points
           (e.g. E0 baseline vs E5 final configuration): speedup and time saved

Only measured repeats count (warm-up rows are ignored) and every time is the
MEDIAN over repeats, as required by docs/hpc/BENCHMARKING_METHODOLOGY.md.
Speedup = T_before / T_after (or T_reference_point / T_point).

Usage (from the repository root, venv active):
    python runbook/scripts/perf_compare.py points  --experiment E4 --stage train.cv.RandomForest
    python runbook/scripts/perf_compare.py compare --before E0 --after E5
    python runbook/scripts/perf_compare.py compare --before E3a:0 --after E3a:3 --stages train.selection,TOTAL
Outputs: printed Markdown + results/analysis/<name>.{md,csv}
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


def load(csv: Path) -> pd.DataFrame:
    if not csv.is_file():
        raise SystemExit(f"{csv} not found - run tools/benchmarking/run_benchmark.py first")
    df = pd.read_csv(csv)
    df = df[~df["warmup"].astype(str).str.lower().eq("true")]
    df = df[df["status"].astype(str) == "success"].copy()
    df["wall_s"] = pd.to_numeric(df["wall_s"], errors="coerce")
    df["f1_weighted"] = pd.to_numeric(df["f1_weighted"], errors="coerce")
    df["point"] = pd.to_numeric(df["point"], errors="coerce").astype("Int64")
    return df


def warn_machines(sub: pd.DataFrame, what: str) -> None:
    machines = sub["machine"].dropna().unique()
    if len(machines) > 1:
        print(f"WARNING: {what} mixes rows from {len(machines)} machines - numbers are not comparable.\n")


def f1_by_run(df: pd.DataFrame) -> pd.Series:
    totals = df[df["stage"] == "TOTAL"].set_index("run_id")["f1_weighted"]
    return totals[~totals.index.duplicated()]


def spread_pct(s: pd.Series) -> float:
    med = s.median()
    return float(100 * (s.max() - s.min()) / med) if med else float("nan")


def to_markdown(table: pd.DataFrame) -> str:
    cols = list(table.columns)
    rows = [[_fmt(v) for v in row] for row in table.itertuples(index=False)]
    widths = [max(len(str(c)), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True)) + " |"  # noqa: E731
    out = [line([str(c) for c in cols]), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    return "\n".join(out + [line(r) for r in rows])


def _fmt(v) -> str:
    if isinstance(v, float):
        return "" if pd.isna(v) else f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}"
    return str(v)


def save(name: str, table: pd.DataFrame, header: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # No dots in the stem: stage names contain them ("train.cv.SVC-RBF") and would read as a suffix.
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", name)
    md_path, csv_path = out_dir / f"{stem}.md", out_dir / f"{stem}.csv"
    table.to_csv(csv_path, index=False)
    text = "\n".join(header + ["", to_markdown(table), ""])
    md_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved {md_path} and {csv_path.name}")


# --------------------------------------------------------------------------- points
def cmd_points(df: pd.DataFrame, args) -> int:
    sub = df[(df["experiment"] == args.experiment) & (df["stage"] == args.stage)]
    if sub.empty:
        print(f"No measured rows for experiment {args.experiment!r}, stage {args.stage!r}.")
        return 1
    warn_machines(sub, args.experiment)
    f1 = f1_by_run(df[df["experiment"] == args.experiment])
    rows = []
    for (point, params), g in sub.groupby(["point", "params"], sort=True):
        f1_vals = f1.reindex(g["run_id"]).dropna()
        rows.append({"point": int(point), "params": params, "n": len(g),
                     "median_s": float(g["wall_s"].median()), "min_s": float(g["wall_s"].min()),
                     "max_s": float(g["wall_s"].max()), "spread_%": spread_pct(g["wall_s"]),
                     "f1": float(f1_vals.median()) if len(f1_vals) else float("nan")})
    table = pd.DataFrame(rows)
    ref = table[table["point"] == args.reference_point]
    if ref.empty:
        print(f"Reference point {args.reference_point} not found; points: {table['point'].tolist()}")
        return 1
    t_ref = float(ref["median_s"].iloc[0])
    table["speedup"] = t_ref / table["median_s"]
    header = [f"# {args.experiment} - stage `{args.stage}`: every sweep point",
              f"Reference: point {args.reference_point} {ref['params'].iloc[0]} (median {t_ref:.2f} s). "
              "Median of measured repeats; spread = (max-min)/median; f1 = hold-out weighted F1 (TOTAL row)."]
    save(f"{args.experiment}_{args.stage}_points", table, header, args.out)
    noisy = table[table["spread_%"] > 10]
    if not noisy.empty:
        print(f"\nNOTE: spread above 10 % at point(s) {noisy['point'].tolist()} - investigate before concluding.")
    return 0


# --------------------------------------------------------------------------- compare
def select(df: pd.DataFrame, spec: str) -> tuple[pd.DataFrame, str]:
    """``E0`` or ``E3a:2`` (experiment[:point index])."""
    exp, _, point = spec.partition(":")
    sub = df[df["experiment"] == exp]
    if sub.empty:
        raise SystemExit(f"No measured rows for experiment {exp!r}")
    if point:
        sub = sub[sub["point"] == int(point)]
        if sub.empty:
            raise SystemExit(f"Experiment {exp!r} has no point {point}")
    elif sub["point"].nunique() > 1:
        listing = sub.drop_duplicates("point")[["point", "params"]].to_string(index=False)
        raise SystemExit(f"{exp} has several sweep points - choose one as {exp}:<point>\n{listing}")
    params = sub["params"].iloc[0]
    label = spec if params in ("{}", "", None) or pd.isna(params) else f"{spec} {params}"
    return sub, label


def cmd_compare(df: pd.DataFrame, args) -> int:
    before, before_label = select(df, args.before)
    after, after_label = select(df, args.after)
    warn_machines(pd.concat([before, after]), "this comparison")
    stages = ([s.strip() for s in args.stages.split(",") if s.strip()] if args.stages
              else sorted(set(before["stage"]) & set(after["stage"])))
    rows = []
    for stage in stages:
        b = before.loc[before["stage"] == stage, "wall_s"]
        a = after.loc[after["stage"] == stage, "wall_s"]
        if b.empty or a.empty:
            print(f"(stage {stage!r} missing on one side - skipped)")
            continue
        rows.append({"stage": stage, "before_s": float(b.median()), "after_s": float(a.median()),
                     "speedup": float(b.median() / a.median()) if a.median() else float("nan"),
                     "saved_s": float(b.median() - a.median()),
                     "spread_before_%": spread_pct(b), "spread_after_%": spread_pct(a),
                     "n_before": len(b), "n_after": len(a)})
    if not rows:
        print("No common stages to compare.")
        return 1
    table = pd.DataFrame(rows)
    table["_total"] = table["stage"].eq("TOTAL")
    table = table.sort_values(["_total", "before_s"], ascending=[True, False]).drop(columns="_total")
    f1_b = f1_by_run(df).reindex(before["run_id"].unique()).dropna()
    f1_a = f1_by_run(df).reindex(after["run_id"].unique()).dropna()
    f1_line = "F1 (hold-out weighted, median): before " + (f"{f1_b.median():.4f}" if len(f1_b) else "n/a") + \
              ", after " + (f"{f1_a.median():.4f}" if len(f1_a) else "n/a")
    if len(f1_b) and len(f1_a):
        delta = f1_a.median() - f1_b.median()
        f1_line += f"  (dF1 {delta:+.4f} -> gate {'PASS' if abs(delta) <= 0.01 else 'FAIL'} at +/-0.01)"
    header = [f"# Before vs after: {before_label}  ->  {after_label}",
              "Median of measured repeats per stage; speedup = before / after; saved = before - after.",
              f1_line]
    save(f"compare_{args.before}_vs_{args.after}", table, header, args.out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("results/benchmarks/benchmarks.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("points", help="median / spread / speedup of every point of one experiment")
    p.add_argument("--experiment", required=True)
    p.add_argument("--stage", default="TOTAL")
    p.add_argument("--reference-point", type=int, default=0, help="point index used as reference")
    c = sub.add_parser("compare", help="per-stage before/after of two experiments or points")
    c.add_argument("--before", required=True, help="experiment[:point], e.g. E0 or E3a:0")
    c.add_argument("--after", required=True, help="experiment[:point], e.g. E5 or E3a:3")
    c.add_argument("--stages", default=None, help="comma-separated stages (default: all common)")
    args = parser.parse_args()

    df = load(args.csv)
    return cmd_points(df, args) if args.cmd == "points" else cmd_compare(df, args)


if __name__ == "__main__":
    sys.exit(main())
