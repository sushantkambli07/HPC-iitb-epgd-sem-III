#!/usr/bin/env python3
"""Build the presentation deck from the profiling charts and the measured numbers.

docs/hpc/PROFILING_PLAN.md section 12.2: 7 minutes, 8 main slides + backup slides for the viva.
Every number on a slide is read from the measurement files (step log, monitor summary, PCM stage
counters, machine roofs, benchmarks). A number that is not measured yet is shown as a visible
"[pending: ...]" marker, never invented. Re-run the script after more phases finish.

Charts come from docs/submission/figures/ (tools/analysis/make_charts.py); uProf screenshots saved
there as uprof_*.png are added to the backup slides.

    pip install python-pptx
    python tools/report/build_pptx.py
    python tools/report/build_pptx.py --main-run W3 --out docs/submission/Group03_HPC_Profiling.pptx
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "analysis"))
from make_charts import PARALLEL_GROUPS, default_runs, groups_table, n_images, total_wall  # noqa: E402

INK, INK_2, ACCENT, RULE = RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66), \
    RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xE6, 0xE6, 0xE6)
W, H = Inches(13.333), Inches(7.5)


def read_csv(path: Path) -> pd.DataFrame | None:
    """A CSV, or None when it is missing, empty, or still being written by a running tool."""
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    return df if not df.empty else None


def pending(what: str) -> str:
    return f"[pending: {what}]"


def fmt_s(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 120:
        return f"{seconds / 60:.0f} min"
    return f"{seconds:.0f} s"


# --------------------------------------------------------------------------- facts
def gather(main_run: str, figures: Path) -> dict:
    facts: dict = {"figures": figures}
    log_path = ROOT / "results" / "timings" / "step_log.csv"
    log = read_csv(log_path)
    runs = default_runs(log) if log is not None else {}
    facts["runs"] = runs
    label = main_run if main_run in runs else ("W3" if "W3" in runs else ("W2" if "W2" in runs else None))
    facts["label"] = label
    if label:
        steps = runs[label]
        t = groups_table(steps)
        facts["total"] = total_wall(steps)
        facts["images"] = n_images(steps)
        facts["groups"] = t
        facts["top_group"] = t["share"].idxmax()
        facts["f"] = float(t.loc[list(PARALLEL_GROUPS), "share"].sum())
        util = steps.set_index("stage")["cpu_util"]
        facts["cpu_util"] = {k: float(util[k]) for k in ("train.selection", "extract.train.write",
                                                          "extract.train") if k in util.index}
    roofs = ROOT / "results" / "profiling" / "A" / "machine_roofs.json"
    if roofs.is_file():
        r = json.loads(roofs.read_text(encoding="utf-8"))
        facts["pi1"] = next(c for c in r["compute"] if c["threads"] == 1)["median_gflops"]
        facts["pia"] = next(c for c in r["compute"] if c["threads"] != 1)["median_gflops"]
        facts["beta"] = next(b for b in r["bandwidth"] if b["level"] == "DRAM" and b["threads"] == 1)["median_gbs"]
    for name in ("F/w3", "B/w2"):
        summ = ROOT / "results" / "profiling" / name / "summary.json"
        if summ.is_file():
            s = json.loads(summ.read_text(encoding="utf-8"))
            facts.setdefault("monitor", {})[name.split("/")[1].upper()] = s
    # W2 first: its PCM samples cover the whole run; on W3 PCM kept only the last 25 minutes
    for name in ("w2", "w3"):
        sc = ROOT / "results" / "profiling" / "pcm" / name / "stage_counters.csv"
        if read_csv(sc) is not None:
            facts.setdefault("pcm", read_csv(sc).set_index("stage"))
    if label:  # F1 of exactly this run, from its own run.json
        run_id = str(runs[label]["run_id"].iloc[0])
        record = next((ROOT / "results").glob(f"**/runs/{run_id}/run.json"), None)
        if record is not None:
            training = json.loads(record.read_text(encoding="utf-8")).get("metrics", {}).get("training", {})
            if "holdout_f1_weighted" in training:
                facts["f1"] = training["holdout_f1_weighted"]
                facts["best_model"] = training.get("best_model")
    # per-library uProf table written by tools/analysis/uprof_charts.py
    up = read_csv(ROOT / "results" / "profiling" / "D" / "uprof_modules.csv")
    if up is not None and {"library", "IPC", "cpu_time_s"} <= set(up.columns):
        facts["uprof"] = up
    bench = ROOT / "results" / "benchmarks" / "benchmarks.csv"
    b = read_csv(bench)
    if b is not None and {"experiment", "stage", "params", "warmup"} <= set(b.columns):
        e = b[(b["experiment"] == "E3a") & (b["stage"] == "train.selection")].copy()
        e = e[e["warmup"].astype(str).isin(["0", "False", "false"])]
        if not e.empty:
            e["p"] = e["params"].map(lambda s: int(json.loads(s)["training.feature_selection.rfe_n_jobs"]))
            med = e.groupby("p")["wall_s"].median()
            if 1 in med.index:
                facts["rfe_speedup"] = (int(med.index.max()), float(med.loc[1] / med.iloc[-1]))
    return facts


# --------------------------------------------------------------------------- slide helpers
def text_box(slide, x, y, w, h, lines, size=16, color=INK, bold_first=False, bullet=False):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("•  " if bullet else "") + line
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.bold = bold_first and i == 0
        p.space_after = Pt(6)
    return box


def title(slide, text: str, sub: str | None = None) -> None:
    text_box(slide, Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8), [text], size=28, bold_first=True)
    line = slide.shapes.add_shape(1, Inches(0.5), Inches(1.05), Inches(1.2), Emu(38000))
    line.fill.solid()
    line.fill.fore_color.rgb = ACCENT
    line.line.fill.background()
    if sub:
        text_box(slide, Inches(0.5), Inches(1.15), Inches(12.3), Inches(0.5), [sub], size=14, color=INK_2)


def picture(slide, path: Path, x, y, max_w, max_h) -> bool:
    if not path.is_file():
        text_box(slide, x, y + max_h / 2 - Inches(0.3), max_w, Inches(0.6),
                 [pending(f"chart {path.name} (run make_charts.py)")], size=14, color=INK_2)
        return False
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    slide.shapes.add_picture(str(path), x + (max_w - w) // 2, y + (max_h - h) // 2, w, h)
    return True


def notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def chart_slide(prs, heading, sub, fig: Path, takeaway: list[str], note: str) -> None:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, heading, sub)
    picture(s, fig, Inches(0.5), Inches(1.7), Inches(8.6), Inches(5.5))
    text_box(s, Inches(9.35), Inches(1.9), Inches(3.6), Inches(5.2), [t for t in takeaway if t],
             size=15, bullet=True)
    notes(s, note)


# --------------------------------------------------------------------------- deck
def build(facts: dict, out: Path) -> None:
    fig = facts["figures"]
    label = facts.get("label") or "W2"
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    # 1 title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text_box(s, Inches(0.8), Inches(2.2), Inches(11.5), Inches(1.5),
             ["Profiling a CPU-bound ML pipeline on a laptop"], size=40, bold_first=True)
    text_box(s, Inches(0.8), Inches(3.5), Inches(11.5), Inches(1.5),
             ["Cricket object detector (ball / bat / stump) · baseline before optimisation",
              f"Group 03 · IIT Bombay EPGD · HPC for AI/ML capstone · {date.today():%d %b %Y}"],
             size=18, color=INK_2)
    notes(s, "Goal: find where the time goes and why, with measurements, before changing any code.")

    # 2 problem and machine
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Problem and machine")
    imgs = facts.get("images")
    left = ["Tile-level detector: 8 × 8 tiles per image, 7 hand-made descriptors (3,290 features per tile)",
            "Pipeline: extract → label → feature selection (RFE) → SMOTE + PCA → RF / SVC with 5-fold CV → predict",
            f"Data: {imgs:,} training images" if imgs else "Data: 2,282 training + 576 test images (augmented ×7)",
            "Baseline = main branch, no optimisation; same code as the Sem-1 notebooks"]
    pi1, pia, beta = facts.get("pi1"), facts.get("pia"), facts.get("beta")
    right = ["AMD Ryzen AI 5 340 (Zen 5): 6 cores / 12 threads, L2 1 MB/core, L3 16 MB, 15.3 GB RAM",
             f"Measured roofs: {pi1:.0f} GFLOP/s (1 thread), {pia:.0f} GFLOP/s (all), {beta:.0f} GB/s DRAM"
             if pi1 else pending("machine roofs"),
             "Profilers: step timers, psutil monitor, py-spy, cProfile, line_profiler, AMD uProf (CLI + PCM)"]
    text_box(s, Inches(0.5), Inches(1.6), Inches(6.2), Inches(5.5), left, size=16, bullet=True)
    text_box(s, Inches(6.9), Inches(1.6), Inches(6.0), Inches(5.5), right, size=16, bullet=True)
    notes(s, "uProf's roofline needs data-fabric counters this laptop does not expose, so we measured "
             "the roofs ourselves (STREAM triad, GEMM) and used the core counters for the points.")

    # 3 baseline run
    total = facts.get("total")
    f1 = facts.get("f1")
    chart_slide(prs, "The baseline run", f"{label}: {imgs:,} training images" if imgs else label,
                fig / f"C3_timeline_{label}.png",
                [f"Total: {fmt_s(total)}" if total else pending("total time"),
                 f"Hold-out weighted F1: {f1:.4f} ({facts.get('best_model')})" if f1 else pending("F1"),
                 "Every stage timed: steps.csv + results/timings/step_log.csv",
                 "Live progress line: stage, bar, rate, ETA"],
                "Walk the timeline left to right: extraction, CSV writes, label, RFE, CV, predict, mark.")

    # 4 where the time goes
    g = facts.get("groups")
    take = [pending("stage groups")]
    if g is not None:
        top = g.sort_values("share", ascending=False).head(3)
        take = [f"{name}: {row.share:.0%} → ceiling {row.ceiling:.2f}×" for name, row in top.iterrows()]
        take.append(f"Parallel part f = {facts['f']:.2f} → Amdahl limit {1 / (1 - facts['f']):.1f}×")
    chart_slide(prs, "Where the time goes", "Stage groups and their Amdahl ceiling 1 / (1 − f)",
                fig / "C2_groups_amdahl.png", take,
                "Amdahl decides the order of work: a group's ceiling is the best whole-run speed-up "
                "if only that group became infinitely fast.")

    # 5 is the machine busy
    mon = facts.get("monitor", {}).get(label) or next(iter(facts.get("monitor", {}).values()), None)
    chart_slide(prs, "Is the machine busy?", "Per-core utilisation during the run",
                fig / f"C4_cores_{label}.png",
                [f"Mean {mon['mean_cores_busy']:.2f} of {mon['logical_cpus']} logical CPUs used"
                 if mon else pending("resource monitor"),
                 f"Peak memory {mon['peak_tree_rss_mb'] / 1024:.1f} GB" if mon else "",
                 ("RFE CPU/wall {:.2f}, CSV write CPU/wall {:.2f}: one busy core".format(
                     facts["cpu_util"]["train.selection"], facts["cpu_util"]["extract.train.write"])
                  if {"train.selection", "extract.train.write"} <= set(facts.get("cpu_util", {}))
                  else pending("CPU/wall per stage")),
                 ("CSV writes peak {:.0f} MB/s; the disk reached {:.0f} MB/s: text formatting, "
                  "not the disk".format(mon["peak_tree_write_mbs"], mon["peak_disk_write_mbs"])
                  if mon and "peak_tree_write_mbs" in mon else pending("disk rates"))],
                "USE method: utilisation is low, nothing is saturated except one core.")

    # 6 roofline
    pcm = facts.get("pcm")
    take = [pending("PCM stage counters")]
    if pcm is not None and "extract.train" in pcm.index and pi1:
        ex = pcm.loc["extract.train"]
        take = [f"Extraction: {ex.gflops:.1f} GFLOP/s = {ex.gflops / pi1:.0%} of the 1-thread roof",
                f"DRAM traffic {ex.dram_gbs:.1f} GB/s = {ex.dram_gbs / beta:.0%} of β: not memory-bound",
                f"Front-end bound {ex.frontend:.0f} % of slots: Python interpreter overhead"
                if "frontend" in pcm.columns else "",
                "Far below both roofs → parallelism and less Python work, not memory tricks"]
    chart_slide(prs, "Bound analysis: roofline",
                "Measured roofs; stage points from AMD uProf PCM counters on the 326-image run (full coverage)",
                fig / "C10_roofline.png", [t for t in take if t],
                "PCM's FLOP counter was checked against a GEMM of known speed (61 vs 61.4 GFLOP/s).")

    # 6b inside the CPU: AMD uProf per library
    up = facts.get("uprof")
    take = [pending("uProf per-library table (tools/analysis/uprof_charts.py)")]
    if up is not None:
        hot = up.dropna(subset=["cpu_time_s"]).sort_values("cpu_time_s", ascending=False)
        ipc = up.dropna(subset=["IPC", "cpu_time_s"])
        worst, best = ipc.loc[ipc["IPC"].idxmin()], ipc.loc[ipc["IPC"].idxmax()]
        take = [f"Most CPU time: {hot.iloc[0].library} ({hot.iloc[0].cpu_time_s:.1f} s) and "
                f"{hot.iloc[1].library} ({hot.iloc[1].cpu_time_s:.1f} s): per-tile Python and small-array calls",
                f"Lowest IPC: {worst.library}, {worst.IPC:.2f} with "
                f"{worst['%RETIRED_BR_INST_MISP']:.0f} % of branches mispredicted (tree building in RFE and RF)"
                if "%RETIRED_BR_INST_MISP" in up else "",
                f"Native kernels are efficient: {best.library} runs at IPC {best.IPC:.1f}",
                f"L1D misses at most {up['%L1_DC_MISSES'].max():.0f} %, DRAM refills near zero: "
                "the cost is overhead and branches, not memory" if "%L1_DC_MISSES" in up else ""]
    chart_slide(prs, "Inside the CPU: AMD uProf per library",
                "Hardware counters on the 40-image run (hotspots + assess configurations)",
                fig / "C12_uprof_modules.png", [t for t in take if t],
                "Charts come from AMDuProfCLI report.csv; the GUI screenshots are in the backup slides.")

    # 7 growth with data
    chart_slide(prs, "How the stages grow with the data", "40 → 2,282 training images, log–log",
                fig / "C15_size_scaling.png",
                ["How to read it: slope 1 = time grows like the data; slope > 1 = faster than the data",
                  "The steepest stage becomes the bottleneck at full size",
                  "Gustafson view: a bigger problem in the same time"],
                "The stage with the steepest slope becomes the bottleneck at 2,282 images.")

    # 8 scaling
    sp = facts.get("rfe_speedup")
    chart_slide(prs, "Scaling the feature selection", "RFE trees on 1 … 12 threads (library knob, no code change)",
                fig / "C13_strong_scaling.png",
                [f"Speed-up {sp[1]:.2f}× on {sp[0]} threads" if sp else pending("E3a sweep"),
                 "Karp–Flatt e(p) and USL fit: see backup",
                 "Why not linear: check IPC and effective clock per p (POP computational scaling)"],
                "Strong scaling on a laptop is limited by the power budget and the shared L3, not only by serial code.")

    # 9 lessons
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Lessons and next steps")
    csv_share = float(g.loc["CSV text I/O", "share"]) if g is not None else None
    text_box(s, Inches(0.5), Inches(1.6), Inches(12.3), Inches(5.5), [
        (f"Measure first: CSV text I/O alone was {csv_share:.0%} of the run" if csv_share is not None
         else pending("CSV share")),
        (f"The baseline uses {mon['mean_cores_busy']:.1f} of {mon['logical_cpus']} logical CPUs on average: "
         "the hardware was there, unused" if mon else pending("mean CPUs busy")),
        (f"Extraction runs at {pcm.loc['extract.train', 'gflops'] / pi1:.0%} of the 1-thread compute roof "
         f"and {pcm.loc['extract.train', 'dram_gbs'] / beta:.0%} of DRAM bandwidth: overhead, not memory"
         if pcm is not None and "extract.train" in pcm.index and pi1 else pending("roofline points")),
        ("Next, in Amdahl order at this data size: " + ", then ".join(
            g.sort_values("share", ascending=False).head(3).index) + "; re-profile after each change"
         if g is not None else "Next: attack the largest stage group first, re-profile after each change"),
        "Honest numbers: medians of repeats, noise shown, results checked bit-for-bit"], size=18, bullet=True)
    notes(s, "Close with the before/after slide if the optimised run is ready (backup C17).")

    # backup
    backups = [("Backup: the 14 longest stages", "C1_stage_times.png"),
               ("Backup: memory and disk", f"C5_memory_disk_{label}.png"),
               ("Backup: hot functions", "C7_hot_functions.png"),
               ("Backup: descriptor cost per image", "C8_descriptors.png"),
               ("Backup: Amdahl and Gustafson", "C9_amdahl.png"),
               ("Backup: top-down pipeline slots", "C11_topdown.png"),
               ("Backup: uProf top-down per library", "C12_uprof_topdown.png"),
               ("Backup: uProf where L1 misses are served from", "C12_uprof_l1_sources.png"),
               ("Backup: Karp–Flatt and USL", "C14_karp_flatt_usl.png"),
               ("Backup: run-to-run noise", "C16_noise.png"),
               ("Backup: before / after", "C17_before_after.png")]
    # screenshots: uprof_<config>_<view>.png (uProf GUI), uprof_pcm_html_<n>_<view>.png (PCM HTML
    # report, U8), profiler_<tool>_<run>_<view>.png (snakeviz, speedscope)
    def shot_title(stem: str) -> str:
        if stem.startswith("uprof_pcm_html_"):
            return "AMD uProf PCM report (W2) — " + stem.removeprefix("uprof_pcm_html_")[2:].replace("_", " ")
        if stem.startswith("uprof_"):
            return "AMD uProf GUI — " + stem.removeprefix("uprof_").replace("_", " ")
        tool, run, *rest = stem.removeprefix("profiler_").split("_")
        source = {"snakeviz": "cProfile", "speedscope": "py-spy"}.get(tool, "")
        view = " ".join(w for w in rest if not w.isdigit())
        return f"{tool} ({source}, {run.upper()}) — {view}"
    shots = [p for p in sorted(fig.glob("uprof_*.png")) if not p.stem.startswith("uprof_pcm_html_")]
    shots += sorted(fig.glob("uprof_pcm_html_*.png")) + sorted(fig.glob("profiler_*.png"))
    backups += [("Backup: " + shot_title(p.stem), p.name) for p in shots]
    for heading, name in backups:
        if not (fig / name).is_file():
            continue
        s = prs.slides.add_slide(prs.slide_layouts[6])
        title(s, heading)
        picture(s, fig / name, Inches(0.5), Inches(1.4), Inches(12.3), Inches(5.9))

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"written: {out} ({len(prs.slides)} slides)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main-run", default="W3", help="workload label shown on the main slides")
    ap.add_argument("--figures", type=Path, default=ROOT / "docs" / "submission" / "figures")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "submission" / "Group03_HPC_Profiling.pptx")
    args = ap.parse_args()
    build(gather(args.main_run, args.figures), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
