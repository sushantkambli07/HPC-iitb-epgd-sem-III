#!/usr/bin/env python3
"""Chart C12 (AMD uProf per-library view) from the uProf CLI reports, without the GUI.

``AMDuProfCLI report -i <session>`` writes ``report.csv`` next to each session collected in
Phase D (results/profiling/D/uprof_<config>/). Every report has "10 HOTTEST MODULES" and
"10 HOTTEST FUNCTIONS" tables with the same numbers the GUI shows (IPC, CPI, branch
mispredicts, L1 data-cache misses, top-down pipeline slots, where L1 refills come from).
This script reads those tables and draws them, so the uProf slides are reproducible:

    C12_uprof_modules       CPU time, IPC, % branches mispredicted, % L1D misses per library
    C12_uprof_topdown       top-down pipeline slots per library (pipeline_util)
    C12_uprof_l1_sources    where L1D demand refills come from: L2, L3, other CCX, DRAM (data_access)

It also writes the merged per-library table to results/profiling/D/uprof_modules.csv and .md
for the report. GUI-only views (call graph, thread timeline) stay screenshots (plan §9.2); the
PNGs here are named C12_* so they never overwrite the uprof_*.png screenshots.

    python tools/analysis/uprof_charts.py
    python tools/analysis/uprof_charts.py --sessions results/profiling/D --top 10
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_charts import NEUTRAL, SERIES, SURFACE, TEXT, Charts, caption, style  # noqa: E402

# What each native module is, for people who do not read DLL names.
FRIENDLY = {
    "python313.dll": "CPython interpreter",
    "_multiarray_umath": "NumPy core",
    "_sorting": "sklearn trees: sort",
    "_criterion": "sklearn trees: split criterion",
    "_partitioner": "sklearn trees: partitioner",
    "_splitter": "sklearn trees: splitter",
    "_tree": "sklearn trees: build",
    "cv2.pyd": "OpenCV",
    "_texture": "scikit-image texture (LBP)",
    "_hoghistogram": "scikit-image HOG",
    "_nd_image": "SciPy ndimage",
    "_imaging": "Pillow",
    "ucrtbase.dll": "C runtime (ucrtbase)",
    "vcruntime140.dll": "C runtime (vcruntime)",
    "ntdll.dll": "Windows kernel calls (ntdll)",
    "vcomp140.dll": "OpenMP runtime",
    "parsers": "pandas CSV parser",
}

# Same order and colours as C11 (PCM top-down per stage), so the two charts read alike.
TOPDOWN = [("Retiring", "Retiring (useful work)", SERIES[0]),
           ("Frontend_Bound", "Front-end bound", SERIES[1]),
           ("Bad_Speculation", "Bad speculation", SERIES[2]),
           ("Backend_Bound.Memory", "Back-end: memory", SERIES[3]),
           ("Backend_Bound.CPU", "Back-end: core", SERIES[4]),
           ("SMT_Disp_contention", "SMT contention", NEUTRAL)]

L1_SOURCES = [("L1_DEMAND_DC_REFILLS_LOCAL_L2 (PTI)", "L2", SERIES[0]),
              ("L1_DEMAND_DC_REFILLS_LOCAL_CACHE (PTI)", "L3 (same CCX)", SERIES[2]),
              ("L1_DEMAND_DC_REFILLS_EXTERNAL_CACHE_LOCAL (PTI)", "Other CCX's cache", SERIES[3]),
              ("L1_DEMAND_DC_REFILLS_LOCAL_DRAM (PTI)", "DRAM", SERIES[1])]

# Highlight thresholds (rules of thumb for this CPU, stated in the chart caption).
LOW_IPC, HIGH_MISP, HIGH_L1 = 1.5, 5.0, 3.0


def short_module(path: str) -> str:
    name = re.split(r"[\\/]", path.strip('"'))[-1]
    return re.sub(r"\.cp\d+-win_amd64\.pyd$", "", name)


def friendly(module: str) -> str:
    return FRIENDLY.get(module) or FRIENDLY.get(module.split(".")[0]) or module


def read_table(report: Path, kind: str) -> pd.DataFrame | None:
    """One "10 HOTTEST <KIND>" table of a uProf report.csv as a DataFrame (numbers as floats)."""
    if not report.is_file():
        return None
    lines = report.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(f'"10 HOTTEST {kind}')), None)
    if start is None:
        return None
    rows = []
    for ln in lines[start + 1:]:
        if not ln.strip():
            break
        rows.append(ln)
    parsed = list(csv.reader(rows))
    header = [h.replace(' (seconds)', '').strip('"') for h in parsed[0]]
    df = pd.DataFrame(parsed[1:], columns=header)
    for col in df.columns[1:]:
        conv = pd.to_numeric(df[col], errors="coerce")
        if conv.notna().all():
            df[col] = conv
    key = df.columns[0]
    df["module"] = df[key].map(short_module) if kind == "MODULES" else df["Module"].map(short_module)
    return df


def session_meta(report: Path) -> dict:
    meta = {}
    if report.is_file():
        for ln in report.read_text(encoding="utf-8-sig", errors="replace").splitlines()[:30]:
            m = re.match(r'([A-Za-z ]+):,"(.*)"', ln)
            if m:
                meta[m.group(1).strip()] = m.group(2)
    return meta


def cpu_name(meta: dict) -> str:
    """'Family(0x1a), Model(0x60), Number of Cores(12)' -> 'AMD family 1Ah (Zen 5), 12 cores'."""
    d = meta.get("CPU Details", "")
    fam = re.search(r"Family\(0x([0-9a-f]+)\)", d, re.I)
    cores = re.search(r"Cores\((\d+)\)", d)
    if not fam:
        return d or "AMD CPU"
    zen = {"17": "Zen 1/2", "19": "Zen 3/4", "1a": "Zen 5"}.get(fam.group(1).lower(), "")
    return (f"AMD family {fam.group(1).upper()}h" + (f" ({zen})" if zen else "")
            + (f", {cores.group(1)} cores" if cores else ""))


def merged_modules(root: Path) -> pd.DataFrame:
    """Per-library table from all sessions: CPU time (hotspots), core metrics (assess),
    top-down slots (pipeline_util), L1 refill sources and DTLB (data_access)."""
    parts = []
    hot = read_table(root / "uprof_hotspots" / "report.csv", "MODULES")
    if hot is not None:
        parts.append(hot[["module", "CPU_TIME"]].rename(columns={"CPU_TIME": "cpu_time_s"}))
    ass = read_table(root / "uprof_assess" / "report.csv", "MODULES")
    if ass is not None:
        ass["cycles_share_pct"] = 100 * ass["CYCLES_NOT_IN_HALT"] / ass["CYCLES_NOT_IN_HALT"].sum()
        parts.append(ass[["module", "cycles_share_pct", "IPC", "CPI", "%RETIRED_BR_INST_MISP",
                          "RETIRED_BR_INST_MISP (PTI)", "L1_DC_ACCESSES (PTI)", "%L1_DC_MISSES",
                          "L1_DC_MISSES (PTI)"]])
    pip = read_table(root / "uprof_pipeline_util" / "report.csv", "MODULES")
    if pip is not None:
        parts.append(pip[["module"] + [c for c, _, _ in TOPDOWN if c in pip]])
    dac = read_table(root / "uprof_data_access" / "report.csv", "MODULES")
    if dac is not None:
        parts.append(dac[["module"] + [c for c, _, _ in L1_SOURCES if c in dac]
                         + [c for c in ("L1_DTLB_MISSES (PTI)", "L2_DTLB_MISSES (PTI)") if c in dac]])
    if not parts:
        return pd.DataFrame()
    out = parts[0]
    for p in parts[1:]:
        out = out.merge(p, on="module", how="outer")
    out.insert(1, "library", out["module"].map(friendly))
    order = "cpu_time_s" if "cpu_time_s" in out else out.columns[2]
    return out.sort_values(order, ascending=False, na_position="last").reset_index(drop=True)


def label(row) -> str:
    return f"{row['library']}  ·  {row['module']}"


# --------------------------------------------------------------------------- charts
def c12_modules(ch: Charts, mods: pd.DataFrame, top: int, meta: dict) -> None:
    need = {"IPC", "%RETIRED_BR_INST_MISP", "%L1_DC_MISSES"}
    if not need <= set(mods.columns):
        return ch.skip("C12_uprof_modules", "no assess session")
    m = mods.dropna(subset=["IPC"]).head(top)[::-1]
    first = ("cpu_time_s", "CPU time (s)", "{:.1f}", None) if "cpu_time_s" in m else (
        "cycles_share_pct", "% of sampled cycles", "{:.0f}", None)
    panels = [first,
              ("IPC", "Instructions per cycle (IPC)", "{:.2f}", lambda v: v < LOW_IPC),
              ("%RETIRED_BR_INST_MISP", "% of branches mispredicted", "{:.1f}", lambda v: v > HIGH_MISP),
              ("%L1_DC_MISSES", "% of L1 data accesses that miss", "{:.1f}", lambda v: v > HIGH_L1)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.48 * len(m) + 2.2), sharey=True)
    y = np.arange(len(m))
    for ax, (col, xlabel, fmt, bad) in zip(axes, panels, strict=True):
        vals = m[col].to_numpy(dtype=float)
        colors = [SERIES[1] if bad and not np.isnan(v) and bad(v) else SERIES[0] for v in vals]
        ax.barh(y, np.nan_to_num(vals), height=0.6, color=colors)
        top_v = np.nanmax(vals) if np.isfinite(vals).any() else 1
        for yi, v in zip(y, vals, strict=True):
            if np.isfinite(v):
                ax.text(v + top_v * 0.02, yi, fmt.format(v), va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, top_v * 1.25)
        ax.set_title(xlabel, fontsize=9.5, loc="left", color=TEXT)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [label(r) for _, r in m.iterrows()], fontsize=8.5)
    fig.suptitle("C12. Which libraries burn the CPU, and how well they use it (AMD uProf, W1 run)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    dur = meta.get("Profile Duration", "")
    caption(fig, f"Source: AMDuProfCLI configs hotspots (CPU time) and assess (IPC, branch, L1D); "
                 f"{cpu_name(meta)}; session {dur}. Orange: IPC < {LOW_IPC}, "
                 f"mispredicts > {HIGH_MISP:.0f} %, L1D misses > {HIGH_L1:.0f} %.")
    fig.subplots_adjust(left=0.2, right=0.98, top=0.86, bottom=0.12, wspace=0.12)
    ch.save(fig, "C12_uprof_modules")


def _stacked(ch: Charts, m: pd.DataFrame, cats: list, name: str, title: str, xlabel: str,
             note: str, min_label: float) -> None:
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(m) + 2.2))
    left = np.zeros(len(m))
    for col, lab, color in cats:
        vals = m[col].fillna(0).to_numpy(dtype=float)
        ax.barh([label(r) for _, r in m.iterrows()], vals, left=left, height=0.6, color=color,
                label=lab, edgecolor=SURFACE, linewidth=1.5)
        for yi, (lft, v) in enumerate(zip(left, vals, strict=True)):
            if v >= min_label:
                ax.text(lft + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color=TEXT)
        left += vals
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    ax.legend(loc="lower left", ncol=len(cats), bbox_to_anchor=(0, 1.0), fontsize=8)
    ax.set_title(title, pad=26)
    caption(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    ch.save(fig, name)


def c12_topdown(ch: Charts, mods: pd.DataFrame, top: int) -> None:
    cats = [c for c in TOPDOWN if c[0] in mods]
    if len(cats) < 4:
        return ch.skip("C12_uprof_topdown", "no pipeline_util session")
    m = mods.dropna(subset=[cats[0][0]]).head(top)[::-1]
    _stacked(ch, m, cats, "C12_uprof_topdown",
             "C12b. Where each library's pipeline slots go (top-down, AMD uProf pipeline_util)",
             "% of dispatch slots",
             "Source: AMDuProfCLI --config pipeline_util on the W1 run. Retiring = slots that did useful "
             "work; front-end = waiting for instructions (interpreter, branchy code).", 8)


def c12_l1_sources(ch: Charts, mods: pd.DataFrame, top: int) -> None:
    # leave out sources that never occur (e.g. other CCX on a single-CCX run)
    cats = [c for c in L1_SOURCES if c[0] in mods and mods[c[0]].fillna(0).sum() > 0]
    if len(cats) < 2:
        return ch.skip("C12_uprof_l1_sources", "no data_access session")
    m = mods.dropna(subset=[cats[0][0]]).head(top)[::-1]
    _stacked(ch, m, cats, "C12_uprof_l1_sources",
             "C12c. Where L1 data-cache misses are served from (AMD uProf data_access)",
             "L1D demand refills per 1,000 instructions",
             "Source: AMDuProfCLI --config data_access on the W1 run. Most refills come from L2; DRAM refills "
             "are near zero: the misses are absorbed by L2/L3, nothing waits on DRAM.", 1.5)


def write_table(mods: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    mods.to_csv(out_dir / "uprof_modules.csv", index=False, float_format="%.4g")
    cols = [("library", "Library"), ("module", "Module"), ("cpu_time_s", "CPU s"),
            ("IPC", "IPC"), ("%RETIRED_BR_INST_MISP", "% br. mispred."), ("%L1_DC_MISSES", "% L1D miss"),
            ("Retiring", "Retiring %"), ("Frontend_Bound", "Front-end %"),
            ("Backend_Bound.Memory", "BE memory %"), ("L1_DEMAND_DC_REFILLS_LOCAL_DRAM (PTI)", "DRAM refills PTI")]
    cols = [(c, h) for c, h in cols if c in mods]
    lines = ["| " + " | ".join(h for _, h in cols) + " |",
             "|" + "|".join("---" if c in ("library", "module") else "---:" for c, _ in cols) + "|"]
    for _, r in mods.iterrows():
        cells = []
        for c, _ in cols:
            v = r[c]
            cells.append(str(v) if isinstance(v, str) else ("" if pd.isna(v) else f"{v:.2f}"))
        lines.append("| " + " | ".join(cells) + " |")
    (out_dir / "uprof_modules.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", type=Path, default=Path("results/profiling/D"),
                    help="folder with the uprof_<config> session folders (each with report.csv)")
    ap.add_argument("--top", type=int, default=10, help="libraries per chart")
    ap.add_argument("--out", type=Path, default=Path("results/charts"))
    ap.add_argument("--copy-to", type=Path, default=Path("docs/submission/figures"))
    args = ap.parse_args()

    reports = sorted(args.sessions.glob("uprof_*/report.csv"))
    if not reports:
        print(f"no uProf report.csv under {args.sessions}; run 'AMDuProfCLI report -i <session>' first",
              file=sys.stderr)
        return 1
    print("reports:", ", ".join(p.parent.name for p in reports))
    style()
    mods = merged_modules(args.sessions)
    write_table(mods, args.sessions)
    ch = Charts(args.out, args.copy_to)
    c12_modules(ch, mods, args.top, session_meta(args.sessions / "uprof_assess" / "report.csv"))
    c12_topdown(ch, mods, args.top)
    c12_l1_sources(ch, mods, args.top)
    print(f"table: {args.sessions / 'uprof_modules.csv'} (+ .md)")
    print(f"made {len(ch.made)} chart(s): {', '.join(ch.made)}")
    for s in ch.skipped:
        print("  skipped", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
