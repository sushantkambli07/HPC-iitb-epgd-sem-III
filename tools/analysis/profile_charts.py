#!/usr/bin/env python3
"""Charts of a before/after profile: stage groups from two run.json files,
plus (optional) a py-spy hotspot chart of the "after" run.

Usage:
    python tools/analysis/profile_charts.py BEFORE/run.json AFTER/run.json \
        [--pyspy results/profiles/x.pyspy.raw] [--out results/analysis]
Writes profile_stages.png, profile_speedup.png, [profile_hotspots.png] and
profile_comparison.md (the same numbers as tables, for the report).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- design tokens (light surface; validated categorical order) ----------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
#: text colour on top of each fill (white or dark ink, whichever contrasts)
ON_FILL = {"#2a78d6": "#ffffff", "#eb6834": "#0b0b0b", "#1baf7a": "#0b0b0b",
           "#eda100": "#0b0b0b", "#e87ba4": "#0b0b0b", "#008300": "#ffffff"}

#: stage groups in fixed order: the colour follows the group, never its rank
GROUPS: list[tuple[str, str]] = [
    ("Feature extraction", r"^extract\.(train|test)$"),
    ("Table I/O (write + read)", r"\.write$|\.read$"),
    ("Feature selection (RFE)", r"^train\.selection$"),
    ("Model CV + fit", r"^train\.(cv|fit)\."),
    ("Predict + evaluate", r"^predict\."),
    ("Other (label, mark, save ...)", r".*"),
]


def group_of(stage: str) -> str:
    for label, rx in GROUPS:
        if re.search(rx, stage):
            return label
    return GROUPS[-1][0]


def load(path: Path) -> dict[str, float]:
    record = json.loads(path.read_text(encoding="utf-8"))
    sums: dict[str, float] = {g: 0.0 for g, _ in GROUPS}
    for stage in record["stages"]:
        sums[group_of(stage["name"])] += stage["wall_s"]
    return sums


def style(ax, xlabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)


def stacked_chart(before: dict, after: dict, out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=200, facecolor=SURFACE)
    rows = [("Optimised", after), ("Baseline\n(Sem-1)", before)]
    total_max = max(sum(before.values()), sum(after.values()))
    for y, (_, data) in enumerate(rows):
        left = 0.0
        for (label, _), color in zip(GROUPS, SERIES, strict=True):
            width = data[label]
            ax.barh(y, width, left=left, height=0.56, color=color,
                    edgecolor=SURFACE, linewidth=1.5)
            if width >= 0.055 * total_max:  # label only the segments the text fits in
                ax.text(left + width / 2, y, f"{width:.0f} s", ha="center", va="center",
                        fontsize=9, color=ON_FILL[color])
            left += width
        ax.text(left + total_max * 0.012, y, f"{left:.0f} s", va="center",
                fontsize=11, color=INK, fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK, fontsize=10)
    ax.set_xlim(0, total_max * 1.1)
    style(ax, "wall time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SERIES]
    ax.legend(handles, [g for g, _ in GROUPS], ncol=3, frameon=False, fontsize=9,
              labelcolor=INK2, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def _ratio_tag(b: float, a: float) -> str:
    ratio = b / a if a > 0 else float("inf")
    if ratio >= 10:
        return f"{ratio:.0f}x faster"
    if ratio >= 1.05:
        return f"{ratio:.1f}x faster"
    if ratio > 0.95:
        return "unchanged"
    return f"{1 / ratio:.1f}x slower"


DEFAULT_AFTER_LABEL = "Optimised (C++ v1.1 6 threads, prefetch 2, .npz)"


def speedup_chart(before: dict, after: dict, out: Path, after_label: str = DEFAULT_AFTER_LABEL) -> None:
    labels = [g for g, _ in GROUPS]
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=200, facecolor=SURFACE)
    h = 0.36
    top = len(labels) - 1
    xmax = max(before.values())
    for k, label in enumerate(labels):
        y = top - k
        b, a = before[label], after[label]
        ax.barh(y + h / 2 + 0.01, b, height=h, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
        ax.barh(y - h / 2 - 0.01, a, height=h, color=SERIES[1], edgecolor=SURFACE, linewidth=1)
        ax.text(b + xmax * 0.008, y + h / 2, f"{b:.1f} s", va="center", fontsize=9, color=INK2)
        ax.text(a + xmax * 0.008, y - h / 2, f"{a:.1f} s", va="center", fontsize=9, color=INK2)
    ticks = [f"{label}\n{_ratio_tag(before[label], after[label])}" for label in labels]
    ax.set_yticks([top - k for k in range(len(labels))], ticks, color=INK, fontsize=9.5)
    style(ax, "wall time (s)")
    ax.set_xlim(0, xmax * 1.12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0]),
               plt.Rectangle((0, 0), 1, 1, color=SERIES[1])]
    ax.legend(handles, ["Baseline (Python features, CSV, serial load)", after_label],
              frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    fig.suptitle("Per-stage wall time, baseline vs optimised", x=0.01, ha="left",
                 fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# --- py-spy (Python-level samples; C++ time shows up as the ctypes call) --------
_SEP = r"[\\/]"  # py-spy prints Windows paths with backslashes
PYSPY_STEPS: list[tuple[str, str]] = [
    ("C++ descriptors (hog, lbp, hsv, stats, gabor)", r"^core_features "),
    ("Edge + shape descriptors (OpenCV)", r"^(edge_density_features|shape_features) "),
    ("Resize + gray (skimage, prefetch threads)", r"^preprocess "),
    ("Image decode (PIL, prefetch threads)", r"^(load_rgb|decode_rgb) "),
    ("Feature selection glue (RFE ranking, f_classif)", rf"sklearn{_SEP}feature_selection"),
    ("SVC (libsvm)", rf"sklearn{_SEP}svm"),
    ("Random forest trees (CV, fit and inside RFE)", rf"sklearn{_SEP}(ensemble{_SEP}_forest|tree)"),
    ("SMOTE / scaling / PCA", rf"imblearn|sklearn{_SEP}(decomposition|preprocessing)"),
    ("Table I/O (.npz)", r"^(write_table|read_table) "),
    ("Plots + overlays (matplotlib, PIL draw)", r"matplotlib|seaborn|draw_prediction_overlay"),
]
WORKER_IMPORT = "CV worker processes re-importing sklearn (Windows spawn)"
WORKER_IDLE = "CV worker processes: start-up / scheduling"
MAIN_IMPORT = "Main process imports (start-up)"


def classify_stack(frames: list[str], compiled) -> str:
    in_worker = any("multiprocessing-fork" in f for f in frames)
    body = [f for f in frames if not f.startswith(("process ", "thread ("))]
    if any("_find_and_load" in f for f in body):
        return WORKER_IMPORT if in_worker else MAIN_IMPORT
    for frame in reversed(body):  # innermost matching frame wins
        for label, rx in compiled:
            if rx.search(frame):
                return label
    return WORKER_IDLE if in_worker else "Other (main process)"


def pyspy_steps(raw: Path) -> tuple[Counter, int]:
    compiled = [(label, re.compile(rx)) for label, rx in PYSPY_STEPS]
    steps: Counter[str] = Counter()
    total = 0
    for line in raw.read_text(encoding="utf-8", errors="replace").splitlines():
        stack, _, count = line.rpartition(" ")
        if not stack or not count.isdigit():
            continue
        steps[classify_stack(stack.split(";"), compiled)] += int(count)
        total += int(count)
    return steps, total


def hotspot_chart(steps: Counter, total: int, rate: int, out: Path) -> None:
    items = steps.most_common()
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(items) + 1.3), dpi=200, facecolor=SURFACE)
    xmax = items[0][1] / rate
    for k, (_label, n) in enumerate(items):
        y = len(items) - 1 - k
        ax.barh(y, n / rate, height=0.62, color=SERIES[0], edgecolor=SURFACE)
        ax.text(n / rate + xmax * 0.01, y, f"{n / rate:.0f} s  ({n / total:.0%})", va="center",
                fontsize=9, color=INK2)
    ax.set_yticks([len(items) - 1 - k for k in range(len(items))], [i[0] for i in items],
                  color=INK, fontsize=9.5)
    style(ax, "busy time sampled by py-spy (s, summed over threads and worker processes)")
    ax.set_xlim(0, xmax * 1.2)
    fig.suptitle("Where the optimised run spends its time (py-spy, 100 Hz)", x=0.01, ha="left",
                 fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--pyspy", type=Path, help="py-spy --format raw profile of the after run")
    ap.add_argument("--rate", type=int, default=100, help="py-spy sampling rate (Hz)")
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    ap.add_argument("--title", default="run-all", help="chart title prefix, e.g. \"Full data run-all\"")
    ap.add_argument("--after-label", default=DEFAULT_AFTER_LABEL, help="legend text of the optimised run")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    before, after = load(args.before), load(args.after)
    tb, ta = sum(before.values()), sum(after.values())
    stacked_chart(before, after, args.out / "profile_stages.png",
                  f"{args.title}: {tb:.0f} s -> {ta:.0f} s ({tb / ta:.2f}x faster)")
    speedup_chart(before, after, args.out / "profile_speedup.png", args.after_label)

    md = ["# Profile: baseline vs optimised", "",
          f"* before: `{args.before}`", f"* after: `{args.after}`", "",
          "| Stage group | Baseline (s) | Optimised (s) | Speed-up | Share of optimised run |",
          "|---|---:|---:|---:|---:|"]
    for label, _ in GROUPS:
        b, a = before[label], after[label]
        md.append(f"| {label} | {b:.1f} | {a:.1f} | {b / a:.2f}x | {a / ta:.0%} |")
    md.append(f"| **Total** | **{tb:.1f}** | **{ta:.1f}** | **{tb / ta:.2f}x** | 100% |")
    if args.pyspy:
        steps, total = pyspy_steps(args.pyspy)
        hotspot_chart(steps, total, args.rate, args.out / "profile_hotspots.png")
        md += ["", f"## py-spy hotspots (after run, {total} samples at {args.rate} Hz)", "",
               "| Step | Seconds | Share |", "|---|---:|---:|"]
        md += [f"| {k} | {v / args.rate:.1f} | {v / total:.1%} |" for k, v in steps.most_common()]
    (args.out / "profile_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
