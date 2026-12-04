#!/usr/bin/env python3
"""Profile report for one MPI run of the pipeline (E6a): time, per-rank, containers, hotspots.

Combines what a run leaves behind into one Markdown report:

* ``runs/<id>/run.json``   stage wall/CPU time, peak RSS, MPI stats per extract stage
                           (ranks, hosts, slowest/fastest rank, imbalance, gather, per rank)
* ``last_mpirun_wall_s.txt`` end-to-end time of the mpirun job (written by run_pipeline_mpi.sh)
* ``--stats CSV``          ``docker stats`` samples per container (written by profile_run.ps1)
* ``profiles/rank<r>.prof`` cProfile per rank (PROFILE=1)
* ``--baseline run.json``  an earlier run (e.g. NP=1) -> speedup, efficiency, Karp-Flatt

    python3 tools/mpi/summarize_mpi_run.py                       # newest run in results/mpi_docker
    python3 tools/mpi/summarize_mpi_run.py --stats results/mpi_docker/docker_stats_<t>.csv \
        --baseline results/mpi_docker/runs/<np1 run>/run.json --host-wall 312.4
"""
from __future__ import annotations

import argparse
import csv
import json
import pstats
import re
import shutil
from pathlib import Path

UNITS = {"b": 1, "kb": 1e3, "kib": 1024, "mb": 1e6, "mib": 1024**2, "gb": 1e9, "gib": 1024**3,
         "tb": 1e12, "tib": 1024**4}


def to_bytes(text: str) -> float:
    m = re.match(r"\s*([\d.]+)\s*([a-zA-Z]+)", text or "")
    return float(m.group(1)) * UNITS.get(m.group(2).lower(), 1) if m else 0.0


def mib(x: float) -> str:
    return f"{x / 1024**2:,.0f}"


def newest_run(root: Path) -> Path:
    runs = sorted((root / "runs").glob("*/run.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"No run.json under {root / 'runs'}")
    return runs[-1]


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    out += ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def stage_section(run: dict, baseline: dict | None) -> list[str]:
    lines = ["## Stages (rank 0 process)", ""]
    base = {s["name"]: s for s in (baseline or {}).get("stages", [])}
    hdr = ["stage", "backend", "wall s", "CPU s", "peak RSS MB", "images", "img/s"]
    if baseline:
        hdr += ["baseline wall s", "speedup", "efficiency", "Karp-Flatt e"]
    rows = []
    for s in run["stages"]:
        row = [s["name"], s.get("backend", ""), s.get("wall_s"), s.get("cpu_s"),
               s.get("peak_rss_mb"), s.get("n_images", ""), s.get("images_per_s", "")]
        b = base.get(s["name"])
        if baseline:
            if b and s.get("wall_s"):
                sp = b["wall_s"] / s["wall_s"]
                p = s.get("mpi_ranks") or 1
                eff = sp / p
                kf = ((1 / sp - 1 / p) / (1 - 1 / p)) if p > 1 else None
                row += [b["wall_s"], f"{sp:.2f}x", f"{eff:.2f}", f"{kf:.3f}" if kf is not None else "-"]
            else:
                row += ["-", "-", "-", "-"]
        rows.append(row)
    lines += [table(hdr, rows), ""]
    return lines


def mpi_section(run: dict) -> list[str]:
    lines = []
    for s in run["stages"]:
        if "mpi_ranks" not in s:
            continue
        fields = s.get("per_rank_fields", ["rank", "images", "seconds", "host"])
        lines += [f"## MPI: {s['name']}", ""]
        overhead = (s.get("wall_s") or 0) - (s.get("rank_seconds_max") or 0)
        bw = s["gather_mb"] / s["gather_s"] if s.get("gather_s") else 0
        lines += [
            f"- **{s['mpi_ranks']} ranks** on {', '.join(s.get('mpi_hosts', []))}",
            f"- slowest rank **{s['rank_seconds_max']} s**, fastest {s['rank_seconds_min']} s, "
            f"load imbalance (max/min) **{s['imbalance_max_min']}**",
            f"- gather: {s['gather_mb']} MB in {s['gather_s']} s ({bw:,.0f} MB/s)",
            f"- stage wall {s.get('wall_s')} s; time outside the slowest rank's compute "
            f"(listing images, bcast, barrier, gather, assembly): {overhead:.2f} s",
            "",
        ]
        rows = []
        for r in s["per_rank"]:
            d = dict(zip(fields, r))
            ips = d["images"] / d["seconds"] if d.get("seconds") else 0
            rows.append([d.get("rank"), d.get("host"), d.get("images"), d.get("seconds"),
                         f"{ips:.2f}", d.get("load_wait_s", ""), d.get("descriptor_s", ""),
                         d.get("peak_rss_mb", "")])
        lines += [table(["rank", "host", "images", "seconds", "img/s", "load wait s",
                         "descriptor s", "peak RSS MB"], rows), ""]
    return lines


def stats_section(path: Path) -> list[str]:
    per: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("name") or "").strip()
            if name:
                per.setdefault(name, []).append(row)
    if not per:
        return ["## Containers", "", f"No samples in {path}", ""]
    rows = []
    for name in sorted(per):
        samples = per[name]
        cpu = [float(r["cpu_pct"].strip().rstrip("%") or 0) for r in samples]
        mem = [to_bytes(r["mem_usage"].split("/")[0]) for r in samples]
        limit = to_bytes(samples[-1]["mem_usage"].split("/")[1]) if "/" in samples[-1]["mem_usage"] else 0
        net0, net1 = samples[0]["net_io"].split("/"), samples[-1]["net_io"].split("/")
        blk0, blk1 = samples[0]["block_io"].split("/"), samples[-1]["block_io"].split("/")
        busy = [c for c in cpu if c > 1.0]
        rows.append([
            name, len(samples), f"{max(cpu):.0f}", f"{sum(busy) / len(busy):.0f}" if busy else "0",
            mib(max(mem)), mib(limit),
            mib(to_bytes(net1[0]) - to_bytes(net0[0])), mib(to_bytes(net1[1]) - to_bytes(net0[1])),
            mib(to_bytes(blk1[0]) - to_bytes(blk0[0])), mib(to_bytes(blk1[1]) - to_bytes(blk0[1])),
        ])
    first, last = next(iter(per.values()))[0]["time"], next(iter(per.values()))[-1]["time"]
    return ["## Containers (docker stats)", "",
            f"Samples from {first} to {last}. CPU % is of one core (100 % = 1 CPU busy); "
            "'mean busy' averages the samples above 1 %. Network and disk are the change during the run.",
            "",
            table(["container", "samples", "peak CPU %", "mean busy CPU %", "peak mem MiB",
                   "limit MiB", "net RX MiB", "net TX MiB", "disk read MiB", "disk write MiB"], rows),
            ""]


def profile_section(folder: Path, top: int = 12) -> list[str]:
    profs = sorted(folder.glob("rank*.prof"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    if not profs:
        return []
    lines = ["## Hotspots (cProfile, by own time)", "",
             "Deterministic profiling slows Python code; use these for *where*, the timings above "
             "for *how long*.", ""]
    for prof in profs:
        st = pstats.Stats(str(prof))
        total = st.total_tt
        rows = []
        for (file, line, func), (cc, nc, tt, ct, _) in sorted(
                st.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:top]:
            rows.append([f"{Path(file).name}:{line} {func}", nc, f"{tt:.2f}",
                         f"{100 * tt / total:.1f}", f"{ct:.2f}"])
        lines += [f"### {prof.stem} (total {total:.1f} s)", "",
                  table(["function", "calls", "own s", "own %", "cumulative s"], rows), ""]
    return lines


def save_run_meta(run_path: Path, root: Path, a, mpirun_wall: Path) -> None:
    """Keep what only this moment knows next to the run, for consolidated_report.py later.

    host wall time, mpirun wall (last_mpirun_wall_s.txt is overwritten by the next run),
    docker stats CSV, baseline; and a copy of the cProfile files (profiles/ is wiped by the
    next run).
    """
    run_dir = run_path.parent
    meta = {"host_wall_s": a.host_wall,
            "mpirun_wall_s": float(mpirun_wall.read_text().strip()) if mpirun_wall.exists() else None,
            "stats_csv": Path(a.stats).name if a.stats else None,
            "baseline": a.baseline}
    (run_dir / "report_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    profs = list((root / "profiles").glob("rank*.prof"))
    if profs:
        dest = run_dir / "profiles"
        dest.mkdir(exist_ok=True)
        for f in (root / "profiles").glob("rank*"):
            shutil.copy2(f, dest / f.name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="results/mpi_docker")
    ap.add_argument("--run", help="run.json (default: newest under ROOT/runs)")
    ap.add_argument("--baseline", help="run.json of a reference run (e.g. NP=1) for speedup")
    ap.add_argument("--stats", help="docker stats CSV from profile_run.ps1")
    ap.add_argument("--host-wall", type=float, help="end-to-end seconds measured on the host")
    ap.add_argument("--out", help="report path (default: ROOT/profile_<run id>.md)")
    a = ap.parse_args()

    root = Path(a.root)
    run_path = Path(a.run) if a.run else newest_run(root)
    run = json.loads(run_path.read_text(encoding="utf-8"))
    baseline = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
    env = run.get("environment", {})
    mpirun_wall = root / "last_mpirun_wall_s.txt"

    lines = [f"# MPI run profile: {run['run_id']}", "",
             f"- command: `{run.get('cli', run.get('command'))}`",
             f"- status: **{run.get('status')}**, started {run.get('started_utc')} UTC",
             f"- rank 0 environment: Python {env.get('python')}, {env.get('platform')}, "
             f"{env.get('cpu_logical_cores')} logical CPU(s) visible to rank 0's container",
             "", "## Time", ""]
    trows = []
    if a.host_wall:
        trows.append(["end to end, measured on the host (docker exec + mpirun + all ranks)",
                      f"{a.host_wall:.2f}"])
    if mpirun_wall.exists():
        trows.append(["mpirun job (launch, all ranks, gather, write)", mpirun_wall.read_text().strip()])
    trows.append(["rank 0 process, start to finish (run.json total_wall_s)", run.get("total_wall_s")])
    trows.append(["rank 0 peak memory MB", run.get("peak_rss_mb")])
    lines += [table(["measure", "seconds"], trows), ""]
    lines += stage_section(run, baseline)
    lines += mpi_section(run)
    if a.stats:
        lines += stats_section(Path(a.stats))
    lines += profile_section(root / "profiles")

    save_run_meta(run_path, root, a, mpirun_wall)

    report = "\n".join(lines) + "\n"
    out = Path(a.out) if a.out else root / f"profile_{run['run_id']}.md"
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"report written: {out}")
    try:  # PDF with charts next to the Markdown report; never fail the summary because of it
        from report_pdf import write_pdf

        pdf = write_pdf(run, out.with_suffix(".pdf"), baseline, Path(a.stats) if a.stats else None,
                        root / "profiles", a.host_wall,
                        mpirun_wall.read_text().strip() if mpirun_wall.exists() else None)
        print(f"PDF written:    {pdf}")
    except Exception as exc:  # noqa: BLE001
        print(f"PDF not written: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
