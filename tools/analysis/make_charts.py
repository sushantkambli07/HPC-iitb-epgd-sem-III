#!/usr/bin/env python3
"""Make every profiling chart of docs/hpc/PROFILING_PLAN.md (section 8) from the files the tools write.

Each chart is drawn only when its input exists, so the script can be re-run as phases finish.
PNG at 200 dpi into ``results/charts/`` and copied to ``docs/submission/figures/``.

Inputs (all optional; the defaults find the newest files):

    --run LABEL=RUN            a run_id or run folder; default: newest successful run-all per
                               workload label in results/timings/step_log.csv
    --monitor LABEL=DIR        resource_monitor.py output (samples.csv, summary.json)
    --pcm DIR                  pcm_run.py folder with stage_counters.csv (pcm_stage_join.py)
    --roofs FILE               machine_roofs.json
    --benchmarks FILE          run_benchmark.py CSV (sweeps, repeats)
    --pyspy FILE / --cprofile FILE / --descriptors FILE
    --before RUN --after RUN   for the before/after chart (C17)

Charts: C1 stage times, C2 groups + Amdahl ceilings, C3 timeline, C4 per-core heatmap,
C5 memory + disk, C7 hot functions, C8 descriptor cost, C9 Amdahl/Gustafson, C10 roofline,
C11 top-down, C13 strong scaling, C14 Karp-Flatt + USL, C15 growth with data, C16 noise,
C17 before/after. C12 (uProf per library) is tools/analysis/uprof_charts.py; the C6 flame
graph and GUI-only uProf views are screenshots, section 9.2.

    python tools/analysis/make_charts.py
    python tools/analysis/make_charts.py --run W2=20261204-101500-run-all-ab12cd --pcm results/profiling/pcm/w2_run
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# --------------------------------------------------------------------------- style
# Reference palette (dataviz skill, light mode): categorical slots in fixed order, text inks,
# recessive solid hairline grid. Validated: all checks pass for the first six slots; the contrast
# WARN for slots 2-5 is relieved by direct value labels and a legend on every chart.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, SURFACE, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#ffffff", "#9c9c9c"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

GROUPS = ["Feature extraction", "CSV text I/O", "Feature selection (RFE)", "Model CV + fits",
          "Inference + evaluation", "Other"]
GROUP_COLOR = dict(zip(GROUPS, SERIES, strict=False))


def stage_group(stage: str) -> str:
    if stage in ("extract.train", "extract.test"):
        return "Feature extraction"
    if stage.endswith(".write") and not stage.startswith("predict") or stage in (
            "label.read", "train.read") or (stage.startswith("predict.") and stage.endswith(".read")):
        return "CSV text I/O"
    if stage == "train.selection":
        return "Feature selection (RFE)"
    if stage.startswith("train."):
        return "Model CV + fits" if stage != "train.save" else "Other"
    if stage.startswith("predict."):
        return "Inference + evaluation"
    return "Other"


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
        "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID, "axes.linewidth": 1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelcolor": TEXT_2,
        "ytick.labelcolor": TEXT_2, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": TEXT, "axes.titlelocation": "left", "legend.frameon": False,
        "legend.labelcolor": TEXT, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "axes.axisbelow": True, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    })


def fmt_s(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 120:
        return f"{seconds / 60:.0f} min"
    return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s"


def caption(fig, text: str) -> None:
    fig.text(0.01, 0.005, text, ha="left", va="bottom", fontsize=8, color=TEXT_2)


class Charts:
    def __init__(self, out: Path, copy_to: Path | None) -> None:
        self.out, self.copy_to = out, copy_to
        out.mkdir(parents=True, exist_ok=True)
        if copy_to:
            copy_to.mkdir(parents=True, exist_ok=True)
        self.made: list[str] = []
        self.skipped: list[str] = []

    def save(self, fig, name: str) -> None:
        path = self.out / f"{name}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        if self.copy_to:
            shutil.copy2(path, self.copy_to / path.name)
        self.made.append(path.name)

    def skip(self, name: str, why: str) -> None:
        self.skipped.append(f"{name}: {why}")


# --------------------------------------------------------------------------- inputs
def load_step_log(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def resolve_run(spec: str, log: pd.DataFrame) -> pd.DataFrame:
    """Steps of one run, from a run folder (steps.csv) or a run_id in the step log."""
    p = Path(spec)
    if (p / "steps.csv").is_file():
        return pd.read_csv(p / "steps.csv")
    if not log.empty and spec in set(log["run_id"]):
        return log[log["run_id"] == spec].copy()
    raise SystemExit(f"run not found: {spec}")


def default_runs(log: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Newest complete run-all per workload label (TOTAL row with status success)."""
    if log.empty:
        return {}
    done = log[(log["stage"] == "TOTAL") & (log["status"] == "success") & (log["command"] == "run-all")]
    runs = {}
    for label, grp in done.groupby(done["workload"].fillna("")):
        if not label:
            continue
        run_id = grp.sort_values("ended_epoch")["run_id"].iloc[-1]
        runs[str(label)] = log[log["run_id"] == run_id].copy()
    return dict(sorted(runs.items()))


def stages_only(steps: pd.DataFrame) -> pd.DataFrame:
    df = steps[steps["stage"] != "TOTAL"].copy()
    df["group"] = df["stage"].map(stage_group)
    return df


def total_wall(steps: pd.DataFrame) -> float:
    tot = steps[steps["stage"] == "TOTAL"]
    return float(tot["wall_s"].iloc[0]) if len(tot) else float(stages_only(steps)["wall_s"].sum())


def n_images(steps: pd.DataFrame) -> int | None:
    row = steps[steps["stage"] == "extract.train"]
    return int(row["n_items"].iloc[0]) if len(row) and pd.notna(row["n_items"].iloc[0]) else None


def groups_table(steps: pd.DataFrame) -> pd.DataFrame:
    df = stages_only(steps)
    g = df.groupby("group")["wall_s"].sum().reindex(GROUPS).fillna(0.0)
    total = total_wall(steps)
    out = pd.DataFrame({"wall_s": g, "share": g / total})
    out["ceiling"] = 1.0 / (1.0 - out["share"].clip(upper=0.999))
    return out


def bench_points(bench: pd.DataFrame, experiment: str, stage: str) -> pd.DataFrame:
    """Median wall time per sweep point (warm-ups excluded) for one stage."""
    df = bench[(bench["experiment"] == experiment) & (bench["stage"] == stage)].copy()
    if "warmup" in df:
        df = df[df["warmup"].astype(str).isin(["0", "False", "false"])]
    df["wall_s"] = pd.to_numeric(df["wall_s"], errors="coerce")
    df = df.dropna(subset=["wall_s"])
    return df


# --------------------------------------------------------------------------- charts
def c1_stage_times(ch: Charts, runs: dict[str, pd.DataFrame]) -> None:
    if not runs:
        return ch.skip("C1", "no runs in the step log")
    fig, axes = plt.subplots(1, len(runs), figsize=(6.2 * len(runs), 6.2), squeeze=False)
    for ax, (label, steps) in zip(axes[0], runs.items(), strict=False):
        df = stages_only(steps).sort_values("wall_s", ascending=False).head(14)[::-1]
        total = total_wall(steps)
        ax.barh(df["stage"], df["wall_s"], height=0.55, color=[GROUP_COLOR[g] for g in df["group"]])
        for y, (w, _s) in enumerate(zip(df["wall_s"], df["stage"], strict=False)):
            ax.text(w, y, f"  {fmt_s(w)}  ({w / total:.0%})", va="center", fontsize=8.5, color=TEXT)
        imgs = n_images(steps)
        ax.set_title(f"{label}: {imgs or '?'} training images, total {fmt_s(total)}")
        ax.set_xlabel("wall time (s)")
        ax.set_xlim(0, df["wall_s"].max() * 1.35)
        ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g]) for g in GROUPS]
    fig.legend(handles, GROUPS, loc="upper left", ncol=3, bbox_to_anchor=(0.01, 0.95), fontsize=9)
    fig.suptitle("C1. Where the time goes: the 14 longest stages", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    caption(fig, "Source: results/runs/<run_id>/steps.csv. One run per workload, no profiler attached.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.87))
    ch.save(fig, "C1_stage_times")


def c2_groups_amdahl(ch: Charts, runs: dict[str, pd.DataFrame]) -> None:
    if not runs:
        return ch.skip("C2", "no runs")
    fig, axes = plt.subplots(1, len(runs), figsize=(6.2 * len(runs), 3.8), squeeze=False)
    for ax, (label, steps) in zip(axes[0], runs.items(), strict=False):
        t = groups_table(steps)[::-1]
        ax.barh(t.index, t["share"] * 100, height=0.55, color=[GROUP_COLOR[g] for g in t.index])
        for y, (share, ceil, w) in enumerate(zip(t["share"], t["ceiling"], t["wall_s"], strict=False)):
            ax.text(share * 100, y, f"  {share:.1%} · {fmt_s(w)} · ceiling {ceil:.2f}×",
                    va="center", fontsize=8.5, color=TEXT)
        ax.set_xlim(0, max(t["share"]) * 100 * 1.9)
        ax.set_xlabel("share of the run (%)")
        ax.set_title(f"{label}: total {fmt_s(total_wall(steps))}")
        ax.grid(axis="y", visible=False)
    fig.suptitle("C2. Stage groups and their Amdahl ceiling 1 / (1 − f)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    caption(fig, "Ceiling = best possible whole-run speed-up if only that group became infinitely fast.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    ch.save(fig, "C2_groups_amdahl")


def c3_timeline(ch: Charts, runs: dict[str, pd.DataFrame]) -> None:
    for label, steps in runs.items():
        df = stages_only(steps)
        t0 = float(steps["started_epoch"].min())
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5.2), sharex=True,
                                      gridspec_kw={"height_ratios": [3, 1.3]})
        rows = {g: i for i, g in enumerate(GROUPS[::-1])}
        unit, scale = ("min", 60.0) if total_wall(steps) > 600 else ("s", 1.0)
        for _, r in df.iterrows():
            a, w = (r["started_epoch"] - t0) / scale, r["wall_s"] / scale
            ax.barh(rows[r["group"]], w, left=a, height=0.55, color=GROUP_COLOR[r["group"]],
                    edgecolor=SURFACE, linewidth=1)
        for _, r in df.sort_values("wall_s", ascending=False).head(4).iterrows():
            ax.text((r["started_epoch"] - t0 + r["wall_s"] / 2) / scale, rows[r["group"]] + 0.42,
                    r["stage"], ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_yticks(list(rows.values()), list(rows.keys()))
        ax.grid(axis="y", visible=False)
        ax.set_title(f"C3. {label}: the run as a timeline (total {fmt_s(total_wall(steps))})")
        x = [(e - t0) / scale for e in df["ended_epoch"]]
        ax2.step([0, *x], [df["rss_mb"].iloc[0] / 1024, *(df["rss_mb"] / 1024)], where="pre",
                 color=SERIES[0])
        ax2.plot(x, df["peak_rss_mb"] / 1024, color=NEUTRAL, linewidth=1.2)
        ax2.text(x[-1], float(df["peak_rss_mb"].max()) / 1024, " peak", color=TEXT_2, fontsize=8,
                 va="center")
        ax2.text(x[-1], float(df["rss_mb"].iloc[-1]) / 1024, " RSS at stage end", color=TEXT_2,
                 fontsize=8, va="center")
        ax2.set_ylabel("memory (GB)")
        ax2.set_xlabel(f"time since start ({unit})")
        caption(fig, "Source: steps.csv (started/ended epoch, RSS at the end of each stage, process peak).")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        ch.save(fig, f"C3_timeline_{label}")


def _shade_stages(ax, steps: pd.DataFrame, t0: float, scale: float, label_top: bool) -> None:
    for _, r in stages_only(steps).iterrows():
        if r["wall_s"] / max(total_wall(steps), 1) < 0.03:
            continue
        a = (r["started_epoch"] - t0) / scale
        ax.axvspan(a, a + r["wall_s"] / scale, color=GROUP_COLOR[r["group"]], alpha=0.10, lw=0)
        if label_top:
            ax.text(a + r["wall_s"] / scale / 2, 1.01, r["stage"], transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7, color=TEXT_2, rotation=0)


def c4_c5_monitor(ch: Charts, monitors: dict[str, Path], runs: dict[str, pd.DataFrame]) -> None:
    if not monitors:
        return ch.skip("C4/C5", "no --monitor folder")
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    for label, folder in monitors.items():
        s = pd.read_csv(folder / "samples.csv")
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        cores = [c for c in s.columns if c.startswith("core")]
        scale, unit = (60.0, "min") if s["t_s"].iloc[-1] > 600 else (1.0, "s")
        t = s["t_s"] / scale
        steps = runs.get(label)
        t0 = summary.get("started_epoch")
        # C4: per-core heatmap + cores busy
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True,
                                      gridspec_kw={"height_ratios": [2.3, 1]})
        im = ax.imshow(s[cores].T.values, aspect="auto", cmap=cmap, vmin=0, vmax=100,
                       extent=[t.iloc[0], t.iloc[-1], len(cores) - 0.5, -0.5], interpolation="nearest")
        ax.set_yticks(range(len(cores)), [str(i) for i in range(len(cores))])
        ax.set_ylabel("logical CPU")
        ax.grid(False)
        cb = fig.colorbar(im, ax=[ax, ax2], pad=0.01, fraction=0.025)
        cb.set_label("utilisation (%)", color=TEXT_2)
        busy = s["tree_cpu_pct"] / 100
        ax2.plot(t, busy, color=SERIES[0])
        ax2.set_ylim(0, len(cores))
        ax2.set_ylabel("cores busy\n(our processes)")
        ax2.set_xlabel(f"time ({unit})")
        ax2.axhline(summary["mean_cores_busy"], color=TEXT_2, linewidth=1)
        ax2.text(t.iloc[0], summary["mean_cores_busy"] + 0.4,
                 f"mean {summary['mean_cores_busy']:.2f} cores", color=TEXT, fontsize=9, va="bottom")
        if steps is not None and t0:
            _shade_stages(ax2, steps, t0, scale, label_top=False)
        ax.set_title(f"C4. {label}: is the machine busy?  Mean {summary['mean_cores_busy']:.2f} of "
                     f"{len(cores)} logical CPUs used by the pipeline")
        caption(fig, "Source: tools/monitoring/resource_monitor.py (psutil). Whole-machine per-core "
                     "utilisation (top); CPU of the pipeline's process tree (bottom).")
        ch.save(fig, f"C4_cores_{label}")
        # C5: memory and disk, two panels (never a dual axis)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        a1.plot(t, s["tree_rss_mb"] / 1024, color=SERIES[0])
        a1.set_ylabel("memory, RSS (GB)")
        a1.set_title(f"C5. {label}: memory and disk over the run "
                     f"(peak {summary['peak_tree_rss_mb'] / 1024:.1f} GB)", pad=20)
        if "tree_write_mbs" in s:
            a2.plot(t, s["tree_write_mbs"], color=SERIES[1], label="written by the pipeline")
            a2.plot(t, s["tree_read_mbs"], color=SERIES[2], label="read by the pipeline")
            a2.legend(loc="upper right", fontsize=8)
        a2.set_ylabel("disk (MB/s)")
        a2.set_xlabel(f"time ({unit})")
        if steps is not None and t0:
            _shade_stages(a1, steps, t0, scale, label_top=True)
            _shade_stages(a2, steps, t0, scale, label_top=False)
        caption(fig, "Shaded bands = stages longer than 3 % of the run, coloured by stage group (as C1).")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        ch.save(fig, f"C5_memory_disk_{label}")


def _pyspy_self(path: Path, top: int) -> pd.Series:
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data["shared"]["frames"]
    counts: dict[str, float] = defaultdict(float)
    total = 0.0
    for prof in data["profiles"]:
        for stack, weight in zip(prof.get("samples", []), prof.get("weights", []), strict=False):
            if stack:
                f = frames[stack[-1]]
                counts[f"{f['name']} ({Path(f.get('file') or '?').name})"] += weight
            total += weight
    s = pd.Series(counts).sort_values(ascending=False).head(top)
    return s / total * 100 if total else s


def c7_hot_functions(ch: Charts, pyspy: Path | None, cprof: Path | None) -> None:
    panels = []
    if pyspy and pyspy.is_file():
        panels.append(("py-spy (sampling): % of samples, self time", _pyspy_self(pyspy, 15), "%"))
    if cprof and cprof.is_file():
        import pstats
        st = pstats.Stats(str(cprof))
        rows = sorted(((v[2], f"{k[2]} ({Path(k[0]).name}:{k[1]})") for k, v in st.stats.items()),
                      reverse=True)[:15]
        panels.append(("cProfile (instrumentation): self seconds", pd.Series(
            {name: t for t, name in rows}), "s"))
    if not panels:
        return ch.skip("C7", "no --pyspy / --cprofile file")
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 6), squeeze=False)
    for ax, (title, ser, unit) in zip(axes[0], panels, strict=False):
        ser = ser[::-1]
        ax.barh([n[:48] for n in ser.index], ser.values, height=0.55, color=SERIES[0])
        for y, v in enumerate(ser.values):
            ax.text(v, y, f"  {v:.1f} {unit}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, ser.max() * 1.3)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("C7. Hot functions: sampling and instrumentation side by side", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    ch.save(fig, "C7_hot_functions")


def c8_descriptors(ch: Charts, path: Path | None) -> None:
    if not path or not path.is_file():
        return ch.skip("C8", "no descriptor_benchmark.csv")
    df = pd.read_csv(path)
    df["ms_per_image"] = np.where(df["scope"] == "per tile", df["median_ms"] * 64, df["median_ms"])
    df = df.sort_values("ms_per_image")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [SERIES[0] if s.startswith("descriptor") else SERIES[1] for s in df["step"]]
    ax.barh(df["step"].str.replace("descriptor: ", ""), df["ms_per_image"], height=0.55, color=colors)
    for y, v in enumerate(df["ms_per_image"]):
        ax.text(v, y, f"  {v:.0f} ms", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(0, df["ms_per_image"].max() * 1.25)
    ax.set_xlabel("milliseconds per image (per-tile cost × 64 tiles)")
    ax.grid(axis="y", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=SERIES[1])],
              ["descriptor (64 tiles)", "per-image step (decode, resize)"], loc="lower right", fontsize=8)
    ax.set_title("C8. Cost of each step of feature extraction, per image")
    caption(fig, "Source: tools/profiling/descriptor_benchmark.py (median of repeats).")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    ch.save(fig, "C8_descriptors")


PARALLEL_GROUPS = ("Feature extraction", "Feature selection (RFE)", "Model CV + fits",
                   "Inference + evaluation")


def c9_amdahl(ch: Charts, runs: dict[str, pd.DataFrame]) -> None:
    if not runs:
        return ch.skip("C9", "no runs")
    p = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(p, p, color=NEUTRAL, linewidth=1.2)
    ax.text(12, 12, " ideal", color=TEXT_2, va="center", fontsize=9)
    for i, (label, steps) in enumerate(runs.items()):
        t = groups_table(steps)
        f = float(t.loc[list(PARALLEL_GROUPS), "share"].sum())
        amdahl = 1 / ((1 - f) + f / p)
        gust = p - (1 - f) * (p - 1)
        color = SERIES[i % len(SERIES)]
        ax.plot(p, amdahl, color=color, marker="o", markersize=4, label=f"{label}: Amdahl, f = {f:.2f}")
        ax.plot(p, gust, color=color, linewidth=1.2, alpha=0.6, label=f"{label}: Gustafson, s = {1 - f:.2f}")
        ax.text(12, amdahl[-1], f" {amdahl[-1]:.2f}× (limit {1 / (1 - f):.2f}×)", color=TEXT, va="center",
                fontsize=9)
    ax.set_xlabel("workers p (6 cores / 12 threads on this laptop)")
    ax.set_ylabel("speed-up of the whole run")
    ax.set_xlim(1, 15.5)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("C9. Best possible speed-up from parallelising the compute stages")
    caption(fig, "f = share of extraction + RFE + model CV/fits + inference in the baseline run. "
                 "CSV I/O and the rest stay serial. Amdahl: fixed problem; Gustafson: problem grows with p.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    ch.save(fig, "C9_amdahl")


_LABEL_OFFSETS = [(8, 6, "left"), (8, -13, "left"), (-8, 6, "right"), (-8, -13, "right"),
                  (8, 18, "left"), (8, -25, "left"), (-8, 18, "right"), (-8, -25, "right")]


def _place_label(ax, text: str, x: float, y: float, boxes: list) -> None:
    """Annotate (x, y) at the first offset whose rendered box overlaps no earlier label."""
    renderer = ax.figure.canvas.get_renderer()
    ann = None
    for dx, dy, ha in _LABEL_OFFSETS:
        if ann is not None:
            ann.remove()
        ann = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                          fontsize=7.5, color=TEXT)
        box = ann.get_window_extent(renderer).expanded(1.02, 1.15)
        if not any(box.overlaps(b) for b in boxes):
            break
    boxes.append(ann.get_window_extent(renderer))


def c10_roofline(ch: Charts, roofs_path: Path | None, pcm_dir: Path | None) -> None:
    if not roofs_path or not roofs_path.is_file():
        return ch.skip("C10", "no machine_roofs.json")
    roofs = json.loads(roofs_path.read_text(encoding="utf-8"))
    pi1 = next(c for c in roofs["compute"] if c["threads"] == 1)["median_gflops"]
    pia = next(c for c in roofs["compute"] if c["threads"] != 1)["median_gflops"]
    bw = {(b["level"], b["threads"]): b["median_gbs"] for b in roofs["bandwidth"]}
    intensity = np.logspace(-3, 2, 200)
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for (level, thr), beta in sorted(bw.items(), key=lambda kv: -kv[1]):
        if level == "DRAM" and thr != 1:
            continue
        roof = np.minimum(pia, beta * intensity)
        ax.plot(intensity, roof, color=NEUTRAL if level != "DRAM" else TEXT_2,
                linewidth=1.2 if level != "DRAM" else 2)
        x_lab = {"L2": 0.0013, "L3": 0.006}.get(level, 0.0013)
        ax.text(x_lab, beta * x_lab * 1.3, f"{level} {beta:.0f} GB/s", color=TEXT_2, fontsize=8,
                rotation=29, rotation_mode="anchor")
    for pi, name in ((pia, f"all threads {pia:.0f} GFLOP/s"), (pi1, f"1 thread {pi1:.0f} GFLOP/s")):
        ax.plot([pi / bw[("DRAM", 1)], 100], [pi, pi], color=TEXT_2, linewidth=1.2)
        ax.text(100, pi * 1.08, name, ha="right", fontsize=8.5, color=TEXT_2)
    ridge = pi1 / bw[("DRAM", 1)]
    ax.axvline(ridge, color=GRID, linewidth=1)
    ax.text(ridge, 0.013, f" ridge {ridge:.1f} FLOP/B (1 thread)", fontsize=8, color=TEXT_2)
    plotted = False
    if pcm_dir and (pcm_dir / "stage_counters.csv").is_file():
        sc = pd.read_csv(pcm_dir / "stage_counters.csv")
        sc = sc[(~sc["low_confidence"].astype(bool)) & (sc["gflops"] > 0) & (sc["dram_gbs"] > 0)]
        sc = sc.sort_values("wall_s", ascending=False).head(10)
        labelled: list[tuple[float, float]] = []
        boxes: list = []  # rendered label boxes, for collision avoidance
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-3, 100)
        ax.set_ylim(1e-2, pia * 3)
        from matplotlib.transforms import Bbox
        for _, r in sc.iterrows():  # every point is an obstacle for every label
            px, py = ax.transData.transform((r["intensity_flop_per_byte"], r["gflops"]))
            boxes.append(Bbox([[px - 7, py - 7], [px + 7, py + 7]]))
        for _, r in sc.iterrows():
            g = stage_group(r["stage"])
            x, y = r["intensity_flop_per_byte"], r["gflops"]
            ax.scatter(x, y, s=70, color=GROUP_COLOR[g], edgecolor=SURFACE, linewidth=2, zorder=5)
            plotted = True
            # label only points that do not sit on top of an already-labelled (longer) stage
            if any(abs(math.log10(x / lx)) < 0.25 and abs(math.log10(y / ly)) < 0.25
                   for lx, ly in labelled):
                continue
            labelled.append((x, y))
            _place_label(ax, f"{r['stage']}  {y:.2f} GFLOP/s", x, y, boxes)
        present = [g for g in GROUPS if g in set(sc["stage"].map(stage_group))]
        ax.legend([plt.Line2D([], [], marker="o", linestyle="", color=GROUP_COLOR[g], markersize=7)
                   for g in present], present, loc="upper left", fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 100)
    ax.set_ylim(1e-2, pia * 3)
    ax.set_xlabel("arithmetic intensity I (FLOP per byte from DRAM)")
    ax.set_ylabel("performance (GFLOP/s)")
    ax.set_title("C10. Roofline of this laptop" + (" with the pipeline's stages" if plotted else ""))
    caption(fig, "Roofs measured with tools/analysis/machine_roofs.py (STREAM triad, float64 GEMM). Points: "
                 "AMD uProf PCM core counters per stage (pcm_stage_join.py), system-wide, float64.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    ch.save(fig, "C10_roofline")


def c11_topdown(ch: Charts, pcm_dir: Path | None) -> None:
    if not pcm_dir or not (pcm_dir / "stage_counters.csv").is_file():
        return ch.skip("C11", "no stage_counters.csv")
    sc = pd.read_csv(pcm_dir / "stage_counters.csv")
    cats = [("retiring", "Retiring (useful work)"), ("frontend", "Front-end bound"),
            ("bad_spec", "Bad speculation"), ("backend_mem", "Back-end: memory"),
            ("backend_cpu", "Back-end: core")]
    if not all(c in sc for c, _ in cats):
        return ch.skip("C11", "PCM run without pipeline_util")
    sc = sc[~sc["low_confidence"].astype(bool)].sort_values("wall_s", ascending=False).head(10)[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(sc) + 2))
    left = np.zeros(len(sc))
    for i, (col, name) in enumerate(cats):
        vals = sc[col].to_numpy()
        ax.barh(sc["stage"], vals, left=left, height=0.55, color=SERIES[i], label=name,
                edgecolor=SURFACE, linewidth=2)
        for y, (lft, v) in enumerate(zip(left, vals, strict=False)):
            if v >= 9:
                ax.text(lft + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color=TEXT)
        left += vals
    ax.set_xlabel("% of pipeline slots (system-wide)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax.set_title("C11. Where the CPU pipeline slots go, per stage (top-down analysis)", pad=28)
    caption(fig, "Source: AMDuProfPcm -m pipeline_util. Shares need not add to 100 % (SMT contention not shown).")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    ch.save(fig, "C11_topdown")


def _sweep(bench: pd.DataFrame, experiment: str, stage: str, param: str) -> pd.DataFrame | None:
    df = bench_points(bench, experiment, stage)
    if df.empty:
        return None
    df["p"] = df["params"].map(lambda s: json.loads(s).get(param) if isinstance(s, str) else None)
    df = df.dropna(subset=["p"])
    import os

    def as_workers(v) -> int:  # sweep values are stored as strings; -1 / null mean "all cores"
        n = -1 if v in (None, "null", "None") else int(v)
        return os.cpu_count() or 1 if n == -1 else n

    df["p"] = df["p"].map(as_workers)
    return df.groupby("p")["wall_s"].median().sort_index().to_frame("median_s")


def c13_c14_scaling(ch: Charts, bench: pd.DataFrame | None, experiment: str, stage: str, param: str) -> None:
    if bench is None or bench.empty:
        return ch.skip("C13/C14", "no benchmarks.csv")
    sw = _sweep(bench, experiment, stage, param)
    if sw is None or 1 not in sw.index or len(sw) < 3:
        return ch.skip("C13/C14", f"{experiment}: need p = 1 and >= 3 points")
    p = sw.index.to_numpy(dtype=float)
    S = sw.loc[1, "median_s"] / sw["median_s"].to_numpy()
    E = S / p
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    a1.plot(p, p, color=NEUTRAL, linewidth=1.2)
    a1.text(p[-1], p[-1], " ideal", color=TEXT_2, fontsize=9, va="center")
    a1.plot(p, S, color=SERIES[0], marker="o", markersize=5)
    for x, y in zip(p, S, strict=False):
        a1.text(x, y, f" {y:.2f}×", fontsize=8, color=TEXT, va="bottom")
    a1.set_xlabel(f"{param.split('.')[-1]} (threads)")
    a1.set_ylabel("speed-up S(p)")
    a1.set_title(f"Speed-up of {stage}")
    a2.plot(p, E, color=SERIES[0], marker="o", markersize=5)
    a2.set_ylim(0, 1.05)
    a2.set_xlabel(f"{param.split('.')[-1]} (threads)")
    a2.set_ylabel("efficiency E(p) = S / p")
    a2.set_title("Parallel efficiency")
    for x, y in zip(p, E, strict=False):
        a2.text(x, y, f" {y:.2f}", fontsize=8, color=TEXT, va="bottom")
    fig.suptitle(f"C13. Strong scaling of {stage} ({experiment}, median of repeats)", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    caption(fig, f"T(1) = {sw.loc[1, 'median_s']:.1f} s. Source: results/benchmarks/benchmarks.csv.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    ch.save(fig, "C13_strong_scaling")

    # C14: Karp-Flatt + USL fit
    mask = p > 1
    e = (1 / S[mask] - 1 / p[mask]) / (1 - 1 / p[mask])
    from scipy.optimize import curve_fit

    def usl(x, sigma, kappa):
        return x / (1 + sigma * (x - 1) + kappa * x * (x - 1))

    def amdahl(x, s):
        return 1 / (s + (1 - s) / x)

    (sig, kap), _ = curve_fit(usl, p, S, p0=(0.05, 0.001), bounds=([0, 0], [1, 1]))
    (s_fit,), _ = curve_fit(amdahl, p, S, p0=(0.1,), bounds=([0], [1]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    a1.plot(p[mask], e, color=SERIES[1], marker="o", markersize=5)
    for x, y in zip(p[mask], e, strict=False):
        a1.text(x, y, f" {y:.3f}", fontsize=8, color=TEXT, va="bottom")
    a1.set_ylim(0, max(e.max() * 1.4, 0.05))
    a1.set_xlabel("threads p")
    a1.set_ylabel("Karp–Flatt serial fraction e(p)")
    steps_up = np.diff(e) > 0
    if steps_up.all():
        trend = "rising: overhead grows with p"
    elif not steps_up.any():
        trend = "falling: cache effect / weak baseline"
    elif abs(e[-1] - e[0]) < 0.15 * e[0] and e.max() < 1.3 * e.min():
        trend = "flat: a fixed serial part"
    else:
        trend = f"not monotonic (peak at p = {int(p[mask][int(np.argmax(e))])})"
    a1.set_title(f"Karp–Flatt: {trend}", fontsize=11)
    xs = np.linspace(1, max(p.max(), 12) * 1.5, 200)
    a2.plot(xs, xs, color=NEUTRAL, linewidth=1.2)
    same = kap < 1e-4 and abs(sig - s_fit) < 0.01  # USL collapses to Amdahl when kappa = 0
    a2.plot(xs, amdahl(xs, s_fit), color=SERIES[2], linewidth=1.5,
            label=f"Amdahl fit, s = {s_fit:.3f}" + (" (same curve as USL: κ = 0)" if same else ""))
    a2.plot(xs, usl(xs, sig, kap), color=SERIES[0], label=f"USL fit, σ = {sig:.3f}, κ = {kap:.4f}")
    a2.scatter(p, S, s=60, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=5, label="measured")
    if kap > 0:
        p_star = math.sqrt((1 - sig) / kap)
        if p_star < xs.max():
            a2.axvline(p_star, color=GRID, linewidth=1)
            a2.text(p_star, 0.3, f" USL peak p* = {p_star:.0f}", fontsize=8, color=TEXT_2)
    a2.set_ylim(0, max(S.max() * 1.6, 2))
    a2.set_xlabel("threads p")
    a2.set_ylabel("speed-up")
    a2.legend(loc="upper left", fontsize=8)
    a2.set_title("Universal Scalability Law vs Amdahl")
    fig.suptitle("C14. Why the scaling stops: serial fraction and contention", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    ch.save(fig, "C14_karp_flatt_usl")


def c15_size_scaling(ch: Charts, bench: pd.DataFrame | None, experiment: str,
                     runs: dict[str, pd.DataFrame]) -> None:
    points: dict[str, dict[int, float]] = defaultdict(dict)
    if bench is not None and not bench.empty:
        df = bench[bench["experiment"] == experiment].copy()
        if "warmup" in df:
            df = df[df["warmup"].astype(str).isin(["0", "False", "false"])]
        df["n"] = df["params"].map(lambda s: json.loads(s).get("data.train_subset") if isinstance(s, str) else None)
        df["wall_s"] = pd.to_numeric(df["wall_s"], errors="coerce")
        df = df.dropna(subset=["n", "wall_s"])
        df = df[df["stage"] != "TOTAL"]
        df["group"] = df["stage"].map(stage_group)
        per_run = df.groupby(["n", "run_id", "group"])["wall_s"].sum().reset_index()
        for (n, g), v in per_run.groupby(["n", "group"])["wall_s"].median().items():
            points[g][int(n)] = float(v)
    for steps in runs.values():
        n = n_images(steps)
        if n:
            for g, w in groups_table(steps)["wall_s"].items():
                points[g].setdefault(n, float(w))
    usable = {g: v for g, v in points.items() if len(v) >= 2 and g != "Other"}
    if not usable:
        return ch.skip("C15", "need >= 2 data sizes (E0-scale sweep and/or W2 + W3 runs)")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for g in GROUPS:
        if g not in usable:
            continue
        xs = np.array(sorted(usable[g]))
        ys = np.array([usable[g][x] for x in xs])
        keep = ys > 0
        xs, ys = xs[keep], ys[keep]
        if len(xs) < 2:
            continue
        slope = np.polyfit(np.log(xs), np.log(ys), 1)[0]
        ax.plot(xs, ys, color=GROUP_COLOR[g], marker="o", markersize=5, label=f"{g}: slope {slope:.2f}")
        ax.text(xs[-1], ys[-1], f"  {fmt_s(ys[-1])}", fontsize=8, color=TEXT, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training images (log)")
    ax.set_ylabel("wall time (s, log)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("C15. How each stage grows with the data (slope 1 = linear)")
    caption(fig, "Slope > 1: grows faster than the data and becomes the bottleneck at 2,282 images. "
                 "Points: E0-scale sweep (medians) and the W2/W3 runs.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    ch.save(fig, "C15_size_scaling")


def c16_noise(ch: Charts, bench: pd.DataFrame | None) -> None:
    if bench is None or bench.empty:
        return ch.skip("C16", "no benchmarks.csv")
    df = bench[bench["stage"] == "TOTAL"].copy()
    if "warmup" in df:
        df = df[df["warmup"].astype(str).isin(["0", "False", "false"])]
    df["wall_s"] = pd.to_numeric(df["wall_s"], errors="coerce")
    df = df.dropna(subset=["wall_s"])
    def describe(params: str) -> str:  # '{"training.feature_selection.rfe_n_jobs": "4"}' -> 'rfe_n_jobs=4'
        try:
            items = json.loads(params).items() if isinstance(params, str) else []
        except json.JSONDecodeError:
            items = []
        return ", ".join(f"{k.split('.')[-1]}={v}" for k, v in items) or "baseline"

    df["key"] = df["experiment"].astype(str) + " · " + df["params"].map(describe)
    groups = [(k, g["wall_s"].to_numpy()) for k, g in df.groupby("key") if len(g) >= 2]
    if not groups:
        return ch.skip("C16", "no configuration with >= 2 repeats")
    groups = groups[:12]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(groups) + 2))
    for y, (_k, vals) in enumerate(groups):
        med = float(np.median(vals))
        ax.plot([vals.min(), vals.max()], [y, y], color=GRID, linewidth=6, solid_capstyle="round")
        ax.scatter(vals, [y] * len(vals), s=40, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.plot([med, med], [y - 0.25, y + 0.25], color=TEXT, linewidth=2)
        spread = (vals.max() - vals.min()) / med
        ax.text(vals.max(), y, f"  median {fmt_s(med)} · spread {spread:.0%}", va="center", fontsize=8,
                color=TEXT)
    ax.set_yticks(range(len(groups)), [k for k, _ in groups], fontsize=8)
    ax.set_xlabel("total wall time per repeat (s)")
    ax.grid(axis="y", visible=False)
    ax.set_title("C16. Run-to-run noise: only differences larger than the spread count")
    caption(fig, "Dots = repeats (warm-up excluded), black tick = median, gray band = min-max.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    ch.save(fig, "C16_noise")


def c17_before_after(ch: Charts, before: pd.DataFrame | None, after: pd.DataFrame | None) -> None:
    if before is None or after is None:
        return ch.skip("C17", "give --before and --after")
    b, a = groups_table(before)["wall_s"], groups_table(after)["wall_s"]
    order = [g for g in GROUPS if b[g] > 0 or a[g] > 0][::-1]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(y + 0.17, [b[g] for g in order], height=0.32, color=NEUTRAL, label="before (baseline)")
    ax.barh(y - 0.17, [a[g] for g in order], height=0.32, color=SERIES[0], label="after (optimised)")
    for i, g in enumerate(order):
        sp = b[g] / a[g] if a[g] > 0 else float("inf")
        ax.text(max(b[g], a[g]), i, f"  {fmt_s(b[g])} → {fmt_s(a[g])}  ({sp:.1f}×)", va="center",
                fontsize=8.5, color=TEXT)
    ax.set_yticks(y, order)
    ax.set_xlim(0, max(b.max(), a.max()) * 1.45)
    ax.set_xlabel("wall time (s)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8.5)
    tb, ta = total_wall(before), total_wall(after)
    ax.set_title(f"C17. Before and after: {fmt_s(tb)} → {fmt_s(ta)} ({tb / ta:.1f}× faster)")
    fig.tight_layout()
    ch.save(fig, "C17_before_after")


# --------------------------------------------------------------------------- main
def _pairs(values: list[str]) -> dict[str, str]:
    out = {}
    for v in values:
        if "=" not in v:
            raise SystemExit(f"expected LABEL=VALUE, got {v!r}")
        k, val = v.split("=", 1)
        out[k] = val
    return out


def _newest(pattern: str) -> Path | None:
    hits = sorted(Path(".").glob(pattern), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step-log", type=Path, default=Path("results/timings/step_log.csv"))
    ap.add_argument("--run", action="append", default=[], metavar="LABEL=RUN")
    ap.add_argument("--monitor", action="append", default=[], metavar="LABEL=DIR")
    ap.add_argument("--pcm", type=Path, default=None)
    ap.add_argument("--roofs", type=Path, default=Path("results/profiling/A/machine_roofs.json"))
    ap.add_argument("--benchmarks", type=Path, default=Path("results/benchmarks/benchmarks.csv"))
    ap.add_argument("--scaling-experiment", default="E3a")
    ap.add_argument("--scaling-stage", default="train.selection")
    ap.add_argument("--scaling-param", default="training.feature_selection.rfe_n_jobs")
    ap.add_argument("--size-experiment", default="E0-scale")
    ap.add_argument("--pyspy", type=Path, default=None)
    ap.add_argument("--cprofile", type=Path, default=None)
    ap.add_argument("--descriptors", type=Path, default=Path("results/profiles/descriptor_benchmark.csv"))
    ap.add_argument("--before", default=None)
    ap.add_argument("--after", default=None)
    ap.add_argument("--out", type=Path, default=Path("results/charts"))
    ap.add_argument("--copy-to", type=Path, default=Path("docs/submission/figures"))
    args = ap.parse_args()

    style()
    log = load_step_log(args.step_log)
    runs = {k: resolve_run(v, log) for k, v in _pairs(args.run).items()} or default_runs(log)
    monitors = {k: Path(v) for k, v in _pairs(args.monitor).items()}
    pcm = args.pcm or (_newest("results/profiling/pcm/*/stage_counters.csv") or Path()).parent
    pcm = pcm if (pcm / "stage_counters.csv").is_file() else None
    bench = pd.read_csv(args.benchmarks) if args.benchmarks.is_file() else None
    pyspy = args.pyspy or _newest("results/profiling/C/*.pyspy.json")
    cprof = args.cprofile or _newest("results/profiles/*.prof")

    ch = Charts(args.out, args.copy_to)
    print("runs:", {k: str(v["run_id"].iloc[0]) for k, v in runs.items()})
    c1_stage_times(ch, runs)
    c2_groups_amdahl(ch, runs)
    c3_timeline(ch, runs)
    c4_c5_monitor(ch, monitors, runs)
    c7_hot_functions(ch, pyspy, cprof)
    c8_descriptors(ch, args.descriptors)
    c9_amdahl(ch, runs)
    c10_roofline(ch, args.roofs, pcm)
    c11_topdown(ch, pcm)
    c13_c14_scaling(ch, bench, args.scaling_experiment, args.scaling_stage, args.scaling_param)
    c15_size_scaling(ch, bench, args.size_experiment, runs)
    c16_noise(ch, bench)
    c17_before_after(ch, resolve_run(args.before, log) if args.before else None,
                     resolve_run(args.after, log) if args.after else None)

    print(f"\nmade {len(ch.made)} chart(s) in {args.out}:")
    for name in ch.made:
        print("  ", name)
    if ch.skipped:
        print("skipped (input not there yet):")
        for s in ch.skipped:
            print("  ", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
