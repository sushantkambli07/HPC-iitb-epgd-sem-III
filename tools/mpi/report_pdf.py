#!/usr/bin/env python3
"""PDF version of the MPI run profile (tables + charts), built with matplotlib only.

Called by ``summarize_mpi_run.py`` after the Markdown report; can also be run alone:

    python3 tools/mpi/report_pdf.py --run results/mpi_docker/runs/<id>/run.json \
        --stats results/mpi_docker/docker_stats_<t>.csv --baseline <np1 run.json> --host-wall 312

Pages: 1 summary (time + stages, speedup/efficiency/Karp-Flatt with a baseline);
one page per MPI extract stage (time per rank split into load / descriptors / other, metrics);
containers (CPU % and memory over the run, summary table); hotspots per rank (cProfile).
"""
from __future__ import annotations

import argparse
import csv
import json
import pstats
import re
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

A4_LANDSCAPE = (11.69, 8.27)
INK, QUIET, GRID = "#1f2328", "#59636e", "#d0d7de"
C_LOAD, C_DESC, C_OTHER = "#4C78A8", "#F58518", "#BAB0AC"
UNITS = {"b": 1, "kb": 1e3, "kib": 1024, "mb": 1e6, "mib": 1024**2, "gb": 1e9, "gib": 1024**3}


def _bytes(text: str) -> float:
    m = re.match(r"\s*([\d.]+)\s*([a-zA-Z]+)", text or "")
    return float(m.group(1)) * UNITS.get(m.group(2).lower(), 1) if m else 0.0


def _page(pdf: PdfPages, title: str, subtitle: str = ""):
    fig = plt.figure(figsize=A4_LANDSCAPE)
    fig.text(0.04, 0.95, title, fontsize=16, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.04, 0.905, subtitle, fontsize=9.5, color=QUIET, va="top")
    return fig


def _table(fig, left, top, width, header, rows, col_widths=None, font=8.5, row_h=0.032):
    """Table whose top-left corner is (left, top) in figure coordinates; height = rows x row_h."""
    height = (len(rows) + 1) * row_h
    ax = fig.add_axes([left, top - height, width, height])
    ax.axis("off")
    if not rows:
        ax.text(0, 0.5, "no data", color=QUIET)
        return ax
    t = ax.table(cellText=[[("" if v is None else str(v)) for v in r] for r in rows],
                 colLabels=header, colWidths=col_widths, cellLoc="left", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(font)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(fontweight="bold", color=INK)
            cell.set_facecolor("#f6f8fa")
    return ax


def _summary_page(pdf, run, baseline, host_wall, mpirun_wall):
    env = run.get("environment", {})
    sub = "\n".join(textwrap.wrap(f"{run.get('cli', run.get('command'))}", 170)[:3])
    fig = _page(pdf, f"MPI run profile  -  {run['run_id']}",
                f"status {run.get('status')}  |  started {run.get('started_utc')} UTC  |  "
                f"Python {env.get('python')}  |  {env.get('platform')}\n{sub}")
    rows = []
    if host_wall:
        rows.append(["End to end, measured on the host", f"{host_wall:.2f} s"])
    if mpirun_wall:
        rows.append(["mpirun job (launch, all ranks, gather, write)", f"{mpirun_wall} s"])
    rows.append(["Rank 0 process, start to finish", f"{run.get('total_wall_s')} s"])
    rows.append(["Rank 0 peak memory", f"{run.get('peak_rss_mb')} MB"])
    fig.text(0.04, 0.79, "Time", fontsize=12, fontweight="bold", color=INK)
    _table(fig, 0.04, 0.77, 0.55, ["measure", "value"], rows, [0.75, 0.25], font=9.5)

    base = {s["name"]: s for s in (baseline or {}).get("stages", [])}
    hdr = ["stage", "backend", "wall s", "CPU s", "peak RSS MB", "images", "img/s"]
    widths = [0.2, 0.17, 0.09, 0.09, 0.11, 0.08, 0.08]
    if baseline:
        hdr += ["baseline s", "speedup", "efficiency", "Karp-Flatt"]
        widths = [0.15, 0.13, 0.07, 0.07, 0.09, 0.06, 0.06, 0.09, 0.08, 0.09, 0.09]
    rows = []
    for s in run["stages"]:
        r = [s["name"], s.get("backend", ""), s.get("wall_s"), s.get("cpu_s"),
             s.get("peak_rss_mb"), s.get("n_images", ""), s.get("images_per_s", "")]
        if baseline:
            b, p = base.get(s["name"]), s.get("mpi_ranks") or 1
            if b and s.get("wall_s"):
                sp = b["wall_s"] / s["wall_s"]
                kf = (1 / sp - 1 / p) / (1 - 1 / p) if p > 1 else None
                r += [b["wall_s"], f"{sp:.2f}x", f"{sp / p:.2f}", f"{kf:.3f}" if kf is not None else "-"]
            else:
                r += ["-", "-", "-", "-"]
        rows.append(r)
    fig.text(0.04, 0.52, "Stages (rank 0 process)", fontsize=12, fontweight="bold", color=INK)
    _table(fig, 0.04, 0.50, 0.92, hdr, rows, widths)
    if baseline:
        fig.text(0.04, 0.04, f"Baseline: run {baseline.get('run_id')}. Speedup = baseline wall / "
                 "this wall; efficiency = speedup / ranks; Karp-Flatt e = (1/S - 1/p) / (1 - 1/p): "
                 "rising e with p = overhead that grows with the number of ranks.",
                 fontsize=8, color=QUIET)
    pdf.savefig(fig)
    plt.close(fig)


def _mpi_pages(pdf, run, prefix: str = "MPI"):
    for s in run["stages"]:
        if "mpi_ranks" not in s:
            continue
        fields = s.get("per_rank_fields", ["rank", "images", "seconds", "host"])
        ranks = [dict(zip(fields, r)) for r in s["per_rank"]]
        fig = _page(pdf, f"{prefix}  -  {s['name']}",
                    f"{s['mpi_ranks']} ranks on {', '.join(s.get('mpi_hosts', []))}  |  "
                    f"backend {s.get('backend')}")
        ax = fig.add_axes([0.07, 0.12, 0.5, 0.7])
        labels = [f"rank {d['rank']}\n{d.get('host', '')}" for d in ranks]
        load = [float(d.get("load_wait_s", 0) or 0) for d in ranks]
        desc = [float(d.get("descriptor_s", 0) or 0) for d in ranks]
        total = [float(d.get("seconds", 0) or 0) for d in ranks]
        other = [max(t - a - b, 0) for t, a, b in zip(total, load, desc)]
        y = range(len(ranks))
        ax.barh(y, load, color=C_LOAD, label="image load (decode, resize)")
        ax.barh(y, desc, left=load, color=C_DESC, label="descriptors (HOG, LBP, ...)")
        ax.barh(y, other, left=[a + b for a, b in zip(load, desc)], color=C_OTHER, label="other")
        for i, (t, d) in enumerate(zip(total, ranks)):
            ax.text(t, i, f"  {t:.1f} s  ({d.get('images')} img)", va="center", fontsize=8.5,
                    color=INK)
        ax.set_yticks(list(y), labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("seconds per rank")
        ax.set_xlim(0, max(total + [1]) * 1.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.63, 0.27),
                   fontsize=8.5, frameon=False, title="time per rank is split into", title_fontsize=8.5)
        ax.set_title("Time per rank (the slowest rank sets the stage time)", fontsize=10,
                     loc="left", color=INK)

        bw = s["gather_mb"] / s["gather_s"] if s.get("gather_s") else 0
        overhead = (s.get("wall_s") or 0) - (s.get("rank_seconds_max") or 0)
        rows = [["ranks", s["mpi_ranks"]], ["slowest rank", f"{s['rank_seconds_max']} s"],
                ["fastest rank", f"{s['rank_seconds_min']} s"],
                ["load imbalance (max/min)", s["imbalance_max_min"]],
                ["gather size", f"{s['gather_mb']} MB"], ["gather time", f"{s['gather_s']} s"],
                ["gather speed", f"{bw:,.0f} MB/s"], ["stage wall (rank 0)", f"{s.get('wall_s')} s"],
                ["outside slowest rank's compute", f"{overhead:.2f} s"],
                ["images / s (stage)", s.get("images_per_s")]]
        _table(fig, 0.63, 0.82, 0.33, ["metric", "value"], rows, [0.62, 0.38], font=9)
        fig.text(0.63, 0.43, "'Outside' = listing images, broadcast, barrier, gather and\n"
                 "assembly on rank 0: the parallel overhead of this stage.",
                 fontsize=8, color=QUIET, va="top")
        pdf.savefig(fig)
        plt.close(fig)


def _container_page(pdf, stats_path: Path,
                    title: str = "Containers  -  docker stats during the run"):
    per: dict[str, list] = {}
    with stats_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("name") or "").strip()
            if not name:
                continue
            try:
                t = datetime.strptime(row["time"].strip(), "%H:%M:%S")
            except ValueError:
                continue
            mem, _, lim = row["mem_usage"].partition("/")
            per.setdefault(name, []).append(
                (t, float(row["cpu_pct"].strip().rstrip("%") or 0), _bytes(mem) / 1024**2,
                 _bytes(lim) / 1024**2, row))
    if not per:
        return
    t0 = min(v[0][0] for v in per.values())
    fig = _page(pdf, title,
                f"{stats_path.name}  |  CPU % is of one core (100 % = 1 CPU busy)")
    ax1 = fig.add_axes([0.07, 0.53, 0.55, 0.29])
    ax2 = fig.add_axes([0.07, 0.10, 0.55, 0.32])
    rows = []
    for name in sorted(per):
        pts = per[name]
        xs = [(p[0] - t0).total_seconds() for p in pts]
        short = name.replace("cricket-mpi-", "").replace("-1", "")
        ax1.plot(xs, [p[1] for p in pts], label=short, linewidth=1.4)
        line, = ax2.plot(xs, [p[2] for p in pts], label=short, linewidth=1.4)
        if pts[-1][3]:
            ax2.axhline(pts[-1][3], color=line.get_color(), linestyle=":", linewidth=0.9)
        busy = [p[1] for p in pts if p[1] > 1]
        n0, n1 = pts[0][4]["net_io"].split("/"), pts[-1][4]["net_io"].split("/")
        rows.append([short, f"{max(p[1] for p in pts):.0f}",
                     f"{sum(busy) / len(busy):.0f}" if busy else "0",
                     f"{max(p[2] for p in pts):,.0f}", f"{pts[-1][3]:,.0f}",
                     f"{(_bytes(n1[0]) - _bytes(n0[0])) / 1024**2:,.0f}",
                     f"{(_bytes(n1[1]) - _bytes(n0[1])) / 1024**2:,.0f}"])
    for ax, title, ylab in ((ax1, "CPU % per container", "CPU %"),
                            (ax2, "Memory per container (dotted = limit)", "MiB")):
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_ylabel(ylab)
        ax.grid(color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, ncol=4, loc="lower center", framealpha=0.9, edgecolor=GRID)
    ax2.set_xlabel("seconds since the first sample")
    _table(fig, 0.66, 0.82, 0.31,
           ["node", "peak\nCPU %", "mean\nbusy %", "peak\nMiB", "limit\nMiB", "net RX\nMiB",
            "net TX\nMiB"], rows, [0.16, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14], font=8, row_h=0.045)
    fig.text(0.66, 0.82 - (len(rows) + 1) * 0.045 - 0.02,
             f"{len(next(iter(per.values())))} samples per node. 'mean busy' averages the\n"
             "samples above 1 % CPU; network = change during the run.",
             fontsize=8, color=QUIET, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def _hotspot_pages(pdf, folder: Path, top: int = 12,
                   title: str = "Hotspots  -  cProfile, by own time"):
    profs = sorted(folder.glob("rank*.prof"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    for i in range(0, len(profs), 2):
        fig = _page(pdf, title,
                    "Deterministic profiling slows Python code: use it for where the time goes, "
                    "the timing pages for how long.")
        for j, prof in enumerate(profs[i:i + 2]):
            st = pstats.Stats(str(prof))
            total = st.total_tt or 1
            rows = []
            for (file, line, func), (_, nc, tt, ct, _) in sorted(
                    st.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:top]:
                name = f"{Path(file).name}:{line} {func}"
                rows.append([name[:58], nc, f"{tt:.2f}", f"{100 * tt / total:.1f}", f"{ct:.2f}"])
            top_y = 0.86 if j == 0 else 0.44
            fig.text(0.04, top_y, f"{prof.stem}  (total {total:.1f} s)", fontsize=11,
                     fontweight="bold", color=INK)
            _table(fig, 0.04, top_y - 0.015, 0.92,
                   ["function", "calls", "own s", "own %", "cumulative s"],
                   rows, [0.58, 0.1, 0.1, 0.1, 0.12], font=7.5, row_h=0.027)
        pdf.savefig(fig)
        plt.close(fig)


def write_pdf(run: dict, out: Path, baseline: dict | None = None, stats: Path | None = None,
              profiles: Path | None = None, host_wall: float | None = None,
              mpirun_wall: str | None = None) -> Path:
    with PdfPages(out) as pdf:
        _summary_page(pdf, run, baseline, host_wall, mpirun_wall)
        _mpi_pages(pdf, run)
        if stats and stats.exists():
            _container_page(pdf, stats)
        if profiles and profiles.exists():
            _hotspot_pages(pdf, profiles)
        info = pdf.infodict()
        info["Title"] = f"MPI run profile {run['run_id']}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--stats")
    ap.add_argument("--profiles", default="results/mpi_docker/profiles")
    ap.add_argument("--host-wall", type=float)
    ap.add_argument("--out")
    a = ap.parse_args()
    run = json.loads(Path(a.run).read_text(encoding="utf-8"))
    base = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
    out = Path(a.out or Path(a.run).parents[2] / f"profile_{run['run_id']}.pdf")
    write_pdf(run, out, base, Path(a.stats) if a.stats else None, Path(a.profiles), a.host_wall)
    print(f"PDF written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
