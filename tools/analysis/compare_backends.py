#!/usr/bin/env python3
"""Python vs C++ feature backend: per-stage timing chart of two run-all runs.

Finds the newest *complete* ``run-all`` record for each backend (python / cpp)
under ``results/`` (any ``runs/`` folder, so smoke and full runs both work),
or takes two run.json files you pass explicitly, and writes:

  results/analysis/backend_comparison.png   grouped stages + every stage
  results/analysis/backend_comparison.md    table with speed-up per stage

Usage (from the repo root):
    python tools/analysis/compare_backends.py                 # newest runs, same profile
    python tools/analysis/compare_backends.py --profile full  # smoke | full
    python tools/analysis/compare_backends.py <python run.json> <cpp run.json>
Typical: run.bat smoke  then  run.bat smoke-cpp  then  run.bat compare
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# Validated categorical pair (light surface #fcfcfb): blue = Python, orange = C++.
COLORS = {"python": "#2a78d6", "cpp": "#eb6834"}
LABELS = {"python": "Python (baseline)", "cpp": "C++ / OpenMP features"}
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#1f1f1e", "#5f5e58", "#e4e3df"

# Stage-name prefix -> group shown in the summary panel (order = pipeline order).
GROUPS = [
    ("Extract (compute)", lambda n: n.startswith("extract.") and not n.endswith(".write")),
    ("Extract (CSV write)", lambda n: n.startswith("extract.") and n.endswith(".write")),
    ("Label", lambda n: n.startswith("label.")),
    ("Train: feature selection", lambda n: n == "train.selection"),
    ("Train: CV + fit", lambda n: n.startswith(("train.cv", "train.fit", "train.models"))),
    ("Train: other", lambda n: n.startswith("train.")),
    ("Predict", lambda n: n.startswith("predict.")),
    ("Mark", lambda n: n.startswith("mark.")),
]


def load(path: Path) -> dict:
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["_path"] = path
    cfg = rec.get("config", {})
    rec["_backend"] = (cfg.get("features") or {}).get("backend", "python")
    rec["_profile"] = Path(str(cfg.get("source_file") or "default")).stem
    ran = {s["name"].split(".")[0] for s in rec.get("stages", [])}
    # complete = every pipeline step ran in this one command (run.bat always passes --stages)
    rec["_complete"] = rec.get("status") == "success" and {"extract", "label", "train", "predict"} <= ran
    return rec


def find_runs(profile: str | None) -> tuple[dict, dict]:
    records = [load(p) for p in (ROOT / "results").rglob("runs/*-run-all-*/run.json")]
    records = [r for r in records if r["_complete"]]
    if profile:
        want = "default" if profile == "full" else profile
        records = [r for r in records if r["_profile"] == want]
    newest: dict[str, dict] = {}
    for r in sorted(records, key=lambda r: r["run_id"]):
        newest[r["_backend"]] = r
    missing = [b for b in ("python", "cpp") if b not in newest]
    if missing:
        raise SystemExit(
            f"No complete run-all record for backend(s) {missing}"
            + (f" with profile '{profile}'" if profile else "")
            + ". Run e.g. 'run.bat smoke' and 'run.bat smoke-cpp' first (all stages)."
        )
    py, cpp = newest["python"], newest["cpp"]
    if not profile and py["_profile"] != cpp["_profile"]:
        raise SystemExit(f"Newest runs use different configs ({py['_profile']} vs {cpp['_profile']}); "
                         "pass --profile smoke or --profile full.")
    return py, cpp


def stage_times(rec: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for s in rec["stages"]:
        out[s["name"]] = out.get(s["name"], 0.0) + float(s["wall_s"])
    return out


def grouped(times: dict[str, float]) -> dict[str, float]:
    out = {g: 0.0 for g, _ in GROUPS}
    for name, t in times.items():
        for g, match in GROUPS:
            if match(name):
                out[g] += t
                break
    return out


def speedup(a: float, b: float) -> str:
    return f"{a / b:.1f}x" if a > 0 and b > 0 else "-"


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbars(ax, names, py_vals, cpp_vals, title, annotate=True) -> None:
    import numpy as np

    y = np.arange(len(names))
    h = 0.38
    gap = 0.02  # 2px-ish surface gap between the paired bars
    ax.barh(y - h / 2 - gap, py_vals, height=h, color=COLORS["python"], label=LABELS["python"])
    ax.barh(y + h / 2 + gap, cpp_vals, height=h, color=COLORS["cpp"], label=LABELS["cpp"])
    ax.set_yticks(y, names, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Wall time (s)", color=INK_2, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    style(ax)
    if annotate:
        xmax = max(max(py_vals), max(cpp_vals))
        for i, (a, b) in enumerate(zip(py_vals, cpp_vals, strict=True)):
            if max(a, b) >= 0.02 * xmax:
                ax.text(max(a, b) + 0.01 * xmax, i, speedup(a, b), va="center", fontsize=8, color=INK_2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="python run.json and cpp run.json (optional)")
    ap.add_argument("--profile", choices=["smoke", "full"], help="config to compare (default: newest runs)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "analysis")
    args = ap.parse_args()

    if args.runs:
        if len(args.runs) != 2:
            ap.error("give exactly two run.json files: python then cpp")
        py, cpp = load(args.runs[0]), load(args.runs[1])
    else:
        py, cpp = find_runs(args.profile)

    tp, tc = stage_times(py), stage_times(cpp)
    gp, gc = grouped(tp), grouped(tc)
    groups = [g for g, _ in GROUPS if gp[g] + gc[g] > 0]
    total_p = float(py.get("total_wall_s") or sum(tp.values()))
    total_c = float(cpp.get("total_wall_s") or sum(tc.values()))
    stages = [s["name"] for s in py["stages"]] + [s["name"] for s in cpp["stages"] if s["name"] not in tp]
    stages = list(dict.fromkeys(stages))
    big = [s for s in stages if max(tp.get(s, 0), tc.get(s, 0)) >= 0.5]  # readable detail panel

    args.out.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(10, 3.2 + 0.32 * (len(groups) + len(big))),
        gridspec_kw={"height_ratios": [len(groups) + 1, len(big) + 1]}, facecolor=SURFACE,
    )
    hbars(a1, groups, [gp[g] for g in groups], [gc[g] for g in groups], "Time per pipeline step")
    hbars(a2, big, [tp.get(s, 0) for s in big], [tc.get(s, 0) for s in big],
          "Every stage (>= 0.5 s)")
    fig.suptitle(
        f"Python vs C++ feature backend - {py['_profile']} config   |   total "
        f"{total_p:.0f} s -> {total_c:.0f} s ({speedup(total_p, total_c)})",
        x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold",
    )
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncols=2,
               bbox_to_anchor=(0.99, 0.985), labelcolor=INK)
    fig.text(0.01, 0.005, f"python: {py['run_id']}   cpp: {cpp['run_id']}   "
             "(single runs - use run_benchmark.py repeats for reported numbers)",
             fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    png = args.out / "backend_comparison.png"
    fig.savefig(png, dpi=150, facecolor=SURFACE)

    lines = [
        f"# Python vs C++ feature backend ({py['_profile']} config)", "",
        f"* Python run: `{py['_path'].relative_to(ROOT) if py['_path'].is_relative_to(ROOT) else py['_path']}`",
        f"* C++ run: `{cpp['_path'].relative_to(ROOT) if cpp['_path'].is_relative_to(ROOT) else cpp['_path']}`",
        f"* Total: {total_p:.1f} s -> {total_c:.1f} s (**{speedup(total_p, total_c)}**)", "",
        "| Step | Python (s) | C++ (s) | Speed-up |", "|---|---:|---:|---:|",
    ]
    lines += [f"| {g} | {gp[g]:.2f} | {gc[g]:.2f} | {speedup(gp[g], gc[g])} |" for g in groups]
    lines += ["", "| Stage | Python (s) | C++ (s) | Speed-up |", "|---|---:|---:|---:|"]
    lines += [f"| {s} | {tp.get(s, 0):.2f} | {tc.get(s, 0):.2f} | {speedup(tp.get(s, 0), tc.get(s, 0))} |"
              for s in stages]
    lines += ["", f"![chart]({png.name})"]
    md = args.out / "backend_comparison.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:4 + 4 + len(groups)]))
    print(f"\nChart: {png}\nTable: {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
