#!/usr/bin/env python3
"""One consolidated report for a serial vs MPI comparison (E6a): Markdown + PDF.

run_mpi_all.bat makes up to three runs; each also gets its own profile_<id> report.
This script puts them together in one place:

* serial run    (baseline: plain pipeline, 1 process, no MPI)
* MPI run       (N ranks, normal timing)            -> speedup, efficiency, Karp-Flatt
* cProfile run  (optional, N ranks under cProfile)  -> hotspots and profiling overhead

Per run it reads ``runs/<id>/run.json`` and ``runs/<id>/report_meta.json`` (host wall time,
mpirun wall time, docker stats CSV, written by summarize_mpi_run.py) and the cProfile files
copied to ``runs/<id>/profiles``. For runs made before report_meta.json existed, the host
wall time is read from ``profile_<id>.md`` and the stats CSV can be given with --*-stats.

    python3 tools/mpi/consolidated_report.py --serial results/mpi_docker/runs/<serial id> \\
        --mpi results/mpi_docker/runs/<mpi id> [--cprofile results/mpi_docker/runs/<cprofile id>]

Writes results/mpi_docker/report_<mpi id>.md and .pdf (or --out <path>.md).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_mpi_run import mpi_section, profile_section, stats_section, table  # noqa: E402


# ---------------------------------------------------------------- loading
class Run:
    def __init__(self, path: str, root: Path, stats_override: str | None = None):
        p = Path(path)
        self.dir = p.parent if p.suffix == ".json" else p
        self.data = json.loads((self.dir / "run.json").read_text(encoding="utf-8"))
        self.id = self.data["run_id"]
        meta_path = self.dir / "report_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.host_wall = meta.get("host_wall_s")
        self.mpirun_wall = meta.get("mpirun_wall_s")
        md = root / f"profile_{self.id}.md"
        if (self.host_wall is None or self.mpirun_wall is None) and md.exists():
            text = md.read_text(encoding="utf-8")
            m = re.search(r"end to end, measured on the host[^|]*\|\s*([\d.]+)", text)
            if m and self.host_wall is None:
                self.host_wall = float(m.group(1))
            m = re.search(r"mpirun job[^|]*\|\s*([\d.]+)", text)
            if m and self.mpirun_wall is None:
                self.mpirun_wall = float(m.group(1))
        stats = stats_override or meta.get("stats_csv")
        self.stats = None
        if stats:
            s = Path(stats)
            self.stats = s if s.exists() else root / s.name
            if not self.stats.exists():
                self.stats = None
        self.profiles = self.dir / "profiles"
        self.stages = {s["name"]: s for s in self.data["stages"]}

    @property
    def ranks(self) -> int:
        return max([s.get("mpi_ranks") or 1 for s in self.data["stages"]] + [1])

    @property
    def label(self) -> str:
        return f"MPI, {self.ranks} ranks" if self.ranks > 1 else "serial"


def metrics(serial: float | None, par: float | None, p: int):
    """speedup, efficiency, Karp-Flatt e (None where undefined)."""
    if not serial or not par:
        return None, None, None
    sp = serial / par
    kf = (1 / sp - 1 / p) / (1 - 1 / p) if p > 1 else None
    return sp, sp / p, kf


def f2(x, unit=""):
    return "-" if x is None else f"{x:,.2f}{unit}"


# ---------------------------------------------------------------- scaling laws
def scaling_laws(ser: Run, mpi: Run) -> dict | None:
    """Amdahl / Gustafson numbers from one serial + one MPI run.

    serial part (seconds) = MPI process total - sum over MPI stages of the slowest rank's compute:
    everything rank 0 does alone (start-up, listing, bcast, gather, assembly, file writes).
      Amdahl    f = serial part / serial run total     (fraction of the fixed problem)
      Gustafson s = serial part / MPI run total        (fraction of the parallel run)
      Karp-Flatt e = experimentally determined serial fraction from the measured speedup
    """
    t1, tp, p = ser.data.get("total_wall_s"), mpi.data.get("total_wall_s"), mpi.ranks
    if not t1 or not tp or p < 2:
        return None
    par = sum(s.get("rank_seconds_max") or 0 for s in mpi.data["stages"] if "mpi_ranks" in s)
    serial_part = max(tp - par, 0.0)
    f = serial_part / t1
    s = serial_part / tp
    S = t1 / tp
    e = (1 / S - 1 / p) / (1 - 1 / p)
    return {"p": p, "S": S, "e": e, "serial_part_s": serial_part, "parallel_s": par,
            "f": f, "s": s,
            "amdahl_p": 1 / (f + (1 - f) / p), "amdahl_inf": 1 / f if f > 0 else float("inf"),
            "amdahl_e_inf": 1 / e if e > 0 else float("inf"),
            "gustafson_p": p - s * (p - 1)}


def amdahl(f, n):
    return 1 / (f + (1 - f) / n)


def gustafson(s, n):
    return n - s * (n - 1)


def scaling_rows(law: dict) -> list[list]:
    p = law["p"]
    return [
        ["serial part of the MPI run (rank 0 alone)", f"{law['serial_part_s']:.1f} s",
         "process total - slowest rank's compute per MPI stage"],
        ["Amdahl serial fraction f (code)", f"{law['f']:.4f}", "serial part / serial run time"],
        [f"Amdahl predicted speedup on {p} ranks", f"{law['amdahl_p']:.2f}x", "1 / (f + (1-f)/p)"],
        ["Amdahl limit (infinite ranks)", f"{law['amdahl_inf']:.0f}x", "1 / f"],
        [f"measured speedup on {p} ranks", f"{law['S']:.2f}x", "serial time / MPI time"],
        ["Karp-Flatt e (measured)", f"{law['e']:.3f}", "(1/S - 1/p) / (1 - 1/p)"],
        ["limit if e stayed the same", f"{law['amdahl_e_inf']:.1f}x",
         "1 / e: code + hardware contention"],
        ["Gustafson serial fraction s", f"{law['s']:.4f}", "serial part / MPI run time"],
        [f"Gustafson scaled speedup on {p} ranks", f"{law['gustafson_p']:.2f}x",
         "p - s (p-1): work grows with p"],
    ]


# ---------------------------------------------------------------- content shared by MD and PDF
def headline_rows(ser: Run, mpi: Run):
    p = mpi.ranks
    rows = []

    def add(name, a, b, kind="time"):
        if kind == "rate":
            sp = b / a if a and b else None
            rows.append([name, f2(a), f2(b), f2(sp, "x"), f2(sp / p if sp else None), "-"])
            return
        sp, eff, kf = metrics(a, b, p)
        rows.append([name, f2(a), f2(b), f2(sp, "x"), f2(eff), "-" if kf is None else f"{kf:.3f}"])

    add("end to end on the host, s", ser.host_wall, mpi.host_wall)
    add("job inside node1 (mpirun / serial), s", ser.mpirun_wall, mpi.mpirun_wall)
    add("pipeline process total, s", ser.data.get("total_wall_s"), mpi.data.get("total_wall_s"))
    for name, s in mpi.stages.items():
        b = ser.stages.get(name, {})
        if "mpi_ranks" in s:
            add(f"{name}, s", b.get("wall_s"), s.get("wall_s"))
        else:  # done by rank 0 alone (e.g. writing the file): ratio only, no parallel metrics
            a, c = b.get("wall_s"), s.get("wall_s")
            rows.append([f"{name}, s (rank 0 only)", f2(a), f2(c), f2(a / c if a and c else None, "x"),
                         "-", "-"])
    for name, s in mpi.stages.items():
        if s.get("images_per_s"):
            add(f"{name} throughput, img/s", ser.stages.get(name, {}).get("images_per_s"),
                s.get("images_per_s"), kind="rate")
    rows.append(["peak memory of process / rank 0, MB", f2(ser.data.get("peak_rss_mb")),
                 f2(mpi.data.get("peak_rss_mb")), "", "", ""])
    return rows


def cprofile_rows(mpi: Run, cp: Run):
    rows = []
    for label, a, b in [("pipeline process total", mpi.data.get("total_wall_s"), cp.data.get("total_wall_s"))] + \
            [(n, s.get("wall_s"), cp.stages.get(n, {}).get("wall_s")) for n, s in mpi.stages.items()
             if "write" not in n]:
        over = (b / a - 1) * 100 if a and b else None
        rows.append([label, f2(a), f2(b), "-" if over is None else f"+{over:.0f} %"])
    return rows


def findings(ser: Run, mpi: Run, cp: Run | None) -> list[str]:
    p = mpi.ranks
    env = mpi.data.get("environment", {})
    phys, logi = env.get("cpu_physical_cores"), env.get("cpu_logical_cores")
    out = []
    main_stage = max((s for s in mpi.stages.values() if "mpi_ranks" in s),
                     key=lambda s: s.get("wall_s") or 0, default=None)
    tot_sp, tot_eff, tot_kf = metrics(ser.data.get("total_wall_s"), mpi.data.get("total_wall_s"), p)
    if tot_sp:
        out.append(f"Overall: {p} ranks run the pipeline {tot_sp:.2f}x faster than serial "
                   f"({ser.data['total_wall_s']:.0f} s -> {mpi.data['total_wall_s']:.0f} s), "
                   f"parallel efficiency {tot_eff:.2f}.")
    if main_stage:
        n = main_stage["name"]
        sp, eff, kf = metrics(ser.stages.get(n, {}).get("wall_s"), main_stage.get("wall_s"), p)
        if sp:
            line = f"Main stage {n}: speedup {sp:.2f}x, efficiency {eff:.2f}"
            if kf is not None and kf > 0:
                line += (f", Karp-Flatt e = {kf:.3f} (as if {kf * 100:.0f} % of the work were serial; "
                         f"Amdahl limit for that fraction ~{1 / kf:.1f}x)")
            out.append(line + ".")
        out.append(f"Load balance in {n}: slowest rank {main_stage['rank_seconds_max']} s, fastest "
                   f"{main_stage['rank_seconds_min']} s, imbalance {main_stage['imbalance_max_min']} "
                   "(1.00 = perfect).")
        over = (main_stage.get("wall_s") or 0) - (main_stage.get("rank_seconds_max") or 0)
        bw = main_stage["gather_mb"] / main_stage["gather_s"] if main_stage.get("gather_s") else 0
        out.append(f"MPI overhead in {n}: {over:.1f} s of {main_stage['wall_s']:.0f} s "
                   f"({100 * over / main_stage['wall_s']:.1f} %) outside the ranks' compute; gather of "
                   f"{main_stage['gather_mb']} MB took {main_stage['gather_s']} s ({bw:,.0f} MB/s).")
    if phys and p > phys:
        line = (f"Hardware: {p} ranks on {phys} physical cores ({logi} logical): ranks beyond {phys} "
                "run on hyperthreads that share a core's execution units")
        if tot_sp and tot_sp > phys:
            line += (f"; the measured {tot_sp:.2f}x is above {phys}x, so the hyperthreads still add "
                     "useful work, but less than a full core each")
        elif tot_sp:
            line += f"; the measured {tot_sp:.2f}x is close to the {phys} physical cores"
        out.append(line + ".")
    elif phys:
        out.append(f"Hardware: {p} ranks on {phys} physical cores ({logi} logical).")
    law = scaling_laws(ser, mpi)
    if law:
        out.append(f"Amdahl: the code itself leaves {law['f'] * 100:.1f} % of the serial time "
                   f"un-parallelised, so it could reach {law['amdahl_p']:.2f}x on {p} ranks "
                   f"(limit {law['amdahl_inf']:.0f}x); the measured {law['S']:.2f}x is below that "
                   "because the ranks share cores and memory bandwidth (see Scaling laws).")
    if cp:
        a, b = mpi.data.get("total_wall_s"), cp.data.get("total_wall_s")
        if a and b:
            out.append(f"cProfile run: {b:.0f} s vs {a:.0f} s without profiling (+{(b / a - 1) * 100:.0f} % "
                       "overhead); its timings are not used for speedup, only its hotspots.")
    return out


def setup_lines(ser: Run, mpi: Run, cp: Run | None) -> list[list]:
    env = mpi.data.get("environment", {})
    imgs = ", ".join(f"{n.split('.')[-1]} {s.get('n_images')}" for n, s in mpi.stages.items()
                     if s.get("n_images"))
    hosts = next((s.get("mpi_hosts") for s in mpi.data["stages"] if s.get("mpi_hosts")), [])
    rows = [["images", imgs],
            ["MPI ranks / nodes", f"{mpi.ranks} on {', '.join(hosts)}"],
            ["CPU visible to node1", f"{env.get('cpu_physical_cores')} physical / "
             f"{env.get('cpu_logical_cores')} logical cores, {env.get('ram_total_gb')} GB RAM"],
            ["software", f"Python {env.get('python')}, {env.get('platform')}"],
            ["serial run", f"{ser.id}  ({ser.data.get('status')})"],
            ["MPI run", f"{mpi.id}  ({mpi.data.get('status')})"]]
    if cp:
        rows.append(["cProfile run", f"{cp.id}  ({cp.data.get('status')})"])
    return rows


# ---------------------------------------------------------------- Markdown
def write_md(ser: Run, mpi: Run, cp: Run | None, out: Path) -> str:
    p = mpi.ranks
    L = [f"# Serial vs MPI: consolidated report ({mpi.id})", "",
         table(["", ""], setup_lines(ser, mpi, cp)), "",
         "## Findings", ""] + [f"- {x}" for x in findings(ser, mpi, cp)] + [
        "", f"## Serial vs MPI ({p} ranks)", "",
        "Speedup = serial / MPI; efficiency = speedup / ranks; Karp-Flatt e = (1/S - 1/p)/(1 - 1/p).",
        "",
        table(["measure", "serial", f"MPI {p} ranks", "speedup", "efficiency", "Karp-Flatt e"],
              headline_rows(ser, mpi)), ""]
    if cp:
        L += ["## Profiling overhead (MPI vs MPI + cProfile)", "",
              table(["measure, s", "MPI", "MPI + cProfile", "overhead"], cprofile_rows(mpi, cp)), ""]
    law = scaling_laws(ser, mpi)
    if law:
        L += ["## Scaling laws (Amdahl, Gustafson)", "",
              "- **Amdahl** (strong scaling, fixed problem): S(n) = 1 / (f + (1 - f)/n).",
              "- **Gustafson** (weak scaling, problem grows with n): S(n) = n - s (n - 1).",
              "- The gap between Amdahl's prediction from the code and the measured speedup is "
              "hardware contention (shared physical cores, memory bandwidth), captured by Karp-Flatt e.",
              "",
              table(["quantity", "value", "how"], scaling_rows(law)), "",
              table(["ranks n", "ideal", "Amdahl (f)", "Amdahl (e, measured)", "Gustafson (s)"],
                    [[n, f"{n}x", f"{amdahl(law['f'], n):.2f}x", f"{amdahl(law['e'], n):.2f}x",
                      f"{gustafson(law['s'], n):.2f}x"] for n in (1, 2, 4, 8, 16, 32, 64)]), ""]
    L += [re.sub(r"^## MPI: ", "## MPI per rank: ", x) for x in mpi_section(mpi.data)]
    for run, name in ((ser, "serial run (only node1 works: no MPI)"), (mpi, f"MPI run ({p} ranks)")):
        if run.stats:
            L += [re.sub(r"^## Containers \(docker stats\)", f"## Containers during the {name}", x)
                  for x in stats_section(run.stats)]
    if cp and cp.profiles.exists():
        L += [x.replace("## Hotspots (cProfile, by own time)",
                        f"## Hotspots (cProfile run {cp.id}, by own time)")
              for x in profile_section(cp.profiles)]
    md = "\n".join(L) + "\n"
    out.write_text(md, encoding="utf-8")
    return md


# ---------------------------------------------------------------- PDF
def _scaling_page(pdf, law, mpi, plt, _page, _table, INK, QUIET, GRID):
    p = law["p"]
    phys = mpi.data.get("environment", {}).get("cpu_physical_cores")
    fig = _page(pdf, "Scaling laws  -  Amdahl and Gustafson",
                "Amdahl: fixed problem, S(n) = 1/(f + (1-f)/n).   Gustafson: problem grows with n, "
                "S(n) = n - s(n-1).   Dots = measured.")
    ns = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    ax = fig.add_axes([0.06, 0.40, 0.42, 0.44])
    ax.plot(ns, ns, color=QUIET, linestyle="--", linewidth=1, label="ideal (linear)")
    ax.plot(ns, [amdahl(law["f"], n) for n in ns], color="#4C78A8", linewidth=2,
            label=f"Amdahl, f = {law['f']:.3f} (code)")
    ax.plot(ns, [amdahl(law["e"], n) for n in ns], color="#E45756", linewidth=2,
            label=f"Amdahl, e = {law['e']:.3f} (measured, Karp-Flatt)")
    for ref in (0.05, 0.25):
        ax.plot(ns, [amdahl(ref, n) for n in ns], color=GRID, linewidth=1)
        ax.text(ns[-1], amdahl(ref, ns[-1]), f" f={ref}", fontsize=7, color=QUIET, va="center")
    ax.scatter([1, p], [1, law["S"]], color=INK, zorder=5, label="measured")
    ax.annotate(f"{law['S']:.2f}x on {p} ranks", (p, law["S"]), textcoords="offset points",
                xytext=(8, -12), fontsize=8.5)
    if phys:
        ax.axvline(phys, color="#F58518", linestyle=":", linewidth=1)
        ax.text(phys, 1.15, f" {phys} physical cores", fontsize=7.5, color="#F58518")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(ns[::1], [str(n) for n in ns], fontsize=7.5)
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"], fontsize=7.5)
    ax.set_xlabel("ranks / processors n")
    ax.set_ylabel("speedup")
    ax.set_title("Amdahl's law (strong scaling)", fontsize=10, loc="left", color=INK)
    ax.grid(color=GRID, linewidth=0.5)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)

    ax = fig.add_axes([0.55, 0.40, 0.42, 0.44])
    lin = list(range(1, 65))
    ax.plot(lin, lin, color=QUIET, linestyle="--", linewidth=1, label="ideal (linear)")
    ax.plot(lin, [gustafson(law["s"], n) for n in lin], color="#54A24B", linewidth=2,
            label=f"Gustafson, s = {law['s']:.3f}")
    ax.plot(lin, [amdahl(law["f"], n) for n in lin], color="#4C78A8", linewidth=2,
            label=f"Amdahl, f = {law['f']:.3f}  (for contrast)")
    ax.scatter([p], [law["gustafson_p"]], color="#54A24B", zorder=5)
    ax.annotate(f"{law['gustafson_p']:.2f}x scaled on {p} ranks", (p, law["gustafson_p"]),
                textcoords="offset points", xytext=(8, 4), fontsize=8.5)
    ax.set_xlabel("ranks / processors n")
    ax.set_ylabel("scaled speedup")
    ax.set_title("Gustafson's law (weak scaling)", fontsize=10, loc="left", color=INK)
    ax.grid(color=GRID, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)

    _table(fig, 0.06, 0.30, 0.6, ["quantity", "value", "how"], scaling_rows(law),
           [0.42, 0.14, 0.44], font=7.5, row_h=0.025)
    fig.text(0.69, 0.30,
             "\n".join(textwrap.wrap(
                 "Reading: Amdahl (blue) is what the code allows on a fixed problem: only "
                 f"{law['f'] * 100:.1f} % runs on rank 0 alone, so up to {law['amdahl_inf']:.0f}x. "
                 f"The measured point sits on the red curve (e = {law['e']:.3f}): extra loss from "
                 "ranks sharing physical cores and memory, not from the MPI code. Gustafson (green) "
                 "assumes each rank gets its own share of a bigger image set (weak scaling); "
                 "then the serial part shrinks relative to the work and the speedup stays near-linear. "
                 "Our runs are strong scaling (same 390 images), so the green point is a projection.",
                 52)), fontsize=8, color=INK, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def write_pdf(ser: Run, mpi: Run, cp: Run | None, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from report_pdf import (GRID, INK, QUIET, _container_page, _hotspot_pages, _mpi_pages,
                            _page, _table)

    p = mpi.ranks
    with PdfPages(out) as pdf:
        # page 1: setup + findings
        fig = _page(pdf, "Serial vs MPI  -  consolidated report",
                    f"Cricket detector feature extraction  |  MPI run {mpi.id}")
        fig.text(0.04, 0.84, "Setup", fontsize=12, fontweight="bold", color=INK)
        rows = setup_lines(ser, mpi, cp)
        _table(fig, 0.04, 0.82, 0.92, ["item", "value"], rows, [0.22, 0.78], font=9)
        y = 0.82 - (len(rows) + 1) * 0.032 - 0.06
        fig.text(0.04, y, "Findings", fontsize=12, fontweight="bold", color=INK)
        y -= 0.035
        for f in findings(ser, mpi, cp):
            wrapped = textwrap.wrap(f, 150)
            fig.text(0.05, y, "- " + "\n  ".join(wrapped), fontsize=9.5, color=INK, va="top")
            y -= 0.03 * len(wrapped) + 0.012
        pdf.savefig(fig)
        plt.close(fig)

        # page 2: comparison table + chart
        fig = _page(pdf, f"Serial vs MPI ({p} ranks)",
                    "Speedup = serial / MPI;  efficiency = speedup / ranks;  "
                    "Karp-Flatt e = (1/S - 1/p) / (1 - 1/p)")
        rows = headline_rows(ser, mpi)
        _table(fig, 0.04, 0.85, 0.92,
               ["measure", "serial", f"MPI {p} ranks", "speedup", "efficiency", "Karp-Flatt e"],
               rows, [0.36, 0.12, 0.13, 0.12, 0.13, 0.14], font=8.5, row_h=0.03)
        names = [n for n in mpi.stages if "write" not in n]
        ax = fig.add_axes([0.08, 0.07, 0.5, 0.85 - (len(rows) + 1) * 0.03 - 0.14])
        xs = range(len(names) + 1)
        sv = [ser.stages.get(n, {}).get("wall_s") or 0 for n in names] + [ser.data.get("total_wall_s") or 0]
        mv = [mpi.stages[n].get("wall_s") or 0 for n in names] + [mpi.data.get("total_wall_s") or 0]
        w = 0.38
        ax.bar([x - w / 2 for x in xs], sv, w, label="serial", color="#BAB0AC")
        ax.bar([x + w / 2 for x in xs], mv, w, label=f"MPI {p} ranks", color="#4C78A8")
        for x, a, b in zip(xs, sv, mv):
            ax.text(x - w / 2, a, f"{a:.0f}", ha="center", va="bottom", fontsize=8)
            ax.text(x + w / 2, b, f"{b:.0f}\n{a / b:.2f}x" if b else "", ha="center", va="bottom",
                    fontsize=8, color=INK)
        ax.set_xticks(list(xs), names + ["process total"], fontsize=8.5)
        ax.set_ylabel("wall seconds")
        ax.set_ylim(0, max(sv + mv + [1]) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.legend(fontsize=8.5, frameon=False)
        ax.set_title("Wall time per stage (label on MPI bar = speedup)", fontsize=10, loc="left",
                     color=INK)
        if cp:
            fig.text(0.63, 0.85 - (len(rows) + 1) * 0.03 - 0.07,
                     "Profiling overhead (MPI vs MPI + cProfile)", fontsize=10, fontweight="bold",
                     color=INK)
            crow = cprofile_rows(mpi, cp)
            _table(fig, 0.63, 0.85 - (len(rows) + 1) * 0.03 - 0.09, 0.33,
                   ["measure, s", "MPI", "+cProfile", "overhead"], crow,
                   [0.4, 0.2, 0.2, 0.2], font=8, row_h=0.03)
        pdf.savefig(fig)
        plt.close(fig)

        law = scaling_laws(ser, mpi)
        if law:
            _scaling_page(pdf, law, mpi, plt, _page, _table, INK, QUIET, GRID)
        _mpi_pages(pdf, mpi.data, prefix=f"MPI per rank ({mpi.ranks} ranks)")
        if ser.stats:
            _container_page(pdf, ser.stats,
                            "Containers  -  SERIAL baseline (no MPI: only node1 is expected to work)")
        if mpi.stats:
            _container_page(pdf, mpi.stats, f"Containers  -  MPI run ({p} ranks)")
        if cp and cp.profiles.exists():
            _hotspot_pages(pdf, cp.profiles, title=f"Hotspots  -  cProfile run {cp.id}")
        pdf.infodict()["Title"] = f"Serial vs MPI consolidated report {mpi.id}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="results/mpi_docker")
    ap.add_argument("--serial", required=True, help="serial run folder (or its run.json)")
    ap.add_argument("--mpi", required=True, help="MPI run folder (or its run.json)")
    ap.add_argument("--cprofile", help="cProfile run folder (or its run.json), optional")
    ap.add_argument("--serial-stats", help="docker stats CSV of the serial run (old runs only)")
    ap.add_argument("--mpi-stats", help="docker stats CSV of the MPI run (old runs only)")
    ap.add_argument("--out", help="Markdown path (default ROOT/report_<mpi id>.md); PDF beside it")
    a = ap.parse_args()
    root = Path(a.root)
    ser = Run(a.serial, root, a.serial_stats)
    mpi = Run(a.mpi, root, a.mpi_stats)
    cp = Run(a.cprofile, root) if a.cprofile else None
    if cp and not cp.profiles.exists() and (root / "profiles").exists():
        cp.profiles = root / "profiles"  # runs made before profiles were copied into the run folder
    out = Path(a.out) if a.out else root / f"report_{mpi.id}.md"
    print(write_md(ser, mpi, cp, out))
    print(f"report written: {out}")
    try:
        print(f"PDF written:    {write_pdf(ser, mpi, cp, out.with_suffix('.pdf'))}")
    except Exception as exc:  # noqa: BLE001
        print(f"PDF not written: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
