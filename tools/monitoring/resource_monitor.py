#!/usr/bin/env python3
"""Run a command and sample CPU (per core) and memory while it runs.

This is the "is the machine actually busy?" tool. It shows:
* per-core utilisation  -> are all 12 logical CPUs used, or only one?
  (on hybrid CPUs you can see P-cores vs E-cores doing the work)
* process-tree CPU %    -> includes worker processes (pool / MPI ranks)
* process-tree RSS      -> memory cost of parallelism and of big CSV loads
* thread count          -> detects oversubscription (threads >> cores)
* disk MB/s             -> process-tree and whole-disk read/write rates: is a CSV stage
                           waiting for the disk, or busy formatting text (USE method)?

Every sample also carries ``epoch`` (wall-clock seconds), so samples can be lined up with the
stages of ``results/runs/<id>/steps.csv`` (docs/hpc/PROFILING_PLAN.md, charts C4/C5).

Usage (everything after -- is the command to run):
    python tools/monitoring/resource_monitor.py --name aug_train500 -- \
        cricket-detector train --augmented --img 500
    python tools/monitoring/resource_monitor.py --name hello -- mpiexec -n 4 python tools/mpi/mpi_hello.py

Outputs in results/monitoring/<name>/: samples.csv, summary.json, timeline.png
"""

from __future__ import annotations

import argparse
import atexit
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil


def _tree(proc: psutil.Process) -> list[psutil.Process]:
    try:
        return [proc, *proc.children(recursive=True)]
    except (psutil.Error, OSError):
        return [proc]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between samples")
    parser.add_argument("--out", type=Path, default=Path("results/monitoring"))
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    # strip only the separator in front of the command: a nested command (e.g. pcm_run.py ...
    # -- cricket-detector ...) keeps its own "--"
    command = args.command[1:] if args.command[:1] == ["--"] else list(args.command)
    if not command:
        parser.error("pass the command to monitor after --")
    exe = shutil.which(command[0])
    if exe:
        command[0] = exe

    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    n_cpu = psutil.cpu_count()
    psutil.cpu_percent(percpu=True)  # prime the per-core counters

    start = time.perf_counter()
    start_epoch = time.time()
    disk0 = psutil.disk_io_counters()
    io_prev: dict[int, tuple[int, int]] = {}
    t_prev = start
    # A monitored cricket-detector run records profiler=resource-monitor (unless already labelled).
    env = {**os.environ, "CRICKET_PROFILER": os.environ.get("CRICKET_PROFILER") or "resource-monitor"}
    child = subprocess.Popen(command, env=env)
    root = psutil.Process(child.pid)
    cpu_seen: dict[int, psutil.Process] = {}
    rows = []
    skipped = 0

    def _stop_orphan() -> None:
        """If the monitor exits while the command still runs, stop it: never leave an orphan
        pipeline running next to the next measurement."""
        if child.poll() is None:
            for p in reversed(_tree(root)):
                try:
                    p.kill()
                except (psutil.Error, OSError):
                    pass

    atexit.register(_stop_orphan)
    while child.poll() is None:
        time.sleep(args.interval)
        try:
            procs = _tree(root)
            proc_cpu = rss = threads = 0.0
            read_b = write_b = 0
            for p in procs:
                try:
                    io = p.io_counters()
                    last = io_prev.get(p.pid, (io.read_bytes, io.write_bytes))
                    read_b += io.read_bytes - last[0]
                    write_b += io.write_bytes - last[1]
                    io_prev[p.pid] = (io.read_bytes, io.write_bytes)
                except (psutil.Error, AttributeError):
                    pass
                try:
                    if p.pid not in cpu_seen:
                        cpu_seen[p.pid] = p
                        p.cpu_percent(None)  # first call primes the counter
                        continue
                    proc_cpu += cpu_seen[p.pid].cpu_percent(None)
                    mem = p.memory_info()
                    rss += mem.rss
                    threads += p.num_threads()
                except (psutil.Error, OSError):
                    continue
            per_core = psutil.cpu_percent(percpu=True)
            now = time.perf_counter()
            dt = max(now - t_prev, 1e-6)
            t_prev = now
            disk1 = psutil.disk_io_counters()
            disk_r = (disk1.read_bytes - disk0.read_bytes) / dt / 1e6 if disk0 and disk1 else 0.0
            disk_w = (disk1.write_bytes - disk0.write_bytes) / dt / 1e6 if disk0 and disk1 else 0.0
            disk0 = disk1
            rows.append({
                "t_s": round(now - start, 2),
                "epoch": round(start_epoch + (now - start), 3),
                "tree_read_mbs": round(read_b / dt / 1e6, 2),
                "tree_write_mbs": round(write_b / dt / 1e6, 2),
                "disk_read_mbs": round(disk_r, 2),
                "disk_write_mbs": round(disk_w, 2),
                "processes": len(procs),
                "threads": int(threads),
                "tree_cpu_pct": round(proc_cpu, 1),          # 100 = one full core
                "tree_rss_mb": round(rss / 1024**2, 1),
                "system_cpu_pct": round(sum(per_core) / len(per_core), 1),
                **{f"core{i}": v for i, v in enumerate(per_core)},
            })
        except (psutil.Error, OSError) as exc:
            # e.g. WinError 1455 (commit limit reached) while the pipeline loads a big CSV:
            # skip this sample, never let the monitor die and orphan the pipeline
            skipped += 1
            if skipped <= 3:
                print(f"[monitor] sample skipped: {exc}", file=sys.stderr)
    wall = time.perf_counter() - start

    with (out_dir / "samples.csv").open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _mean(key):
        return round(sum(r[key] for r in rows) / len(rows), 1) if rows else 0.0

    summary = {
        "command": command,
        "started_epoch": round(start_epoch, 3),
        "exit_code": child.returncode,
        "wall_s": round(wall, 2),
        "samples": len(rows),
        "logical_cpus": n_cpu,
        "mean_tree_cpu_pct": _mean("tree_cpu_pct"),
        "mean_cores_busy": round(_mean("tree_cpu_pct") / 100, 2),
        "peak_tree_cpu_pct": max((r["tree_cpu_pct"] for r in rows), default=0),
        "peak_tree_rss_mb": max((r["tree_rss_mb"] for r in rows), default=0),
        "peak_processes": max((r["processes"] for r in rows), default=0),
        "peak_threads": max((r["threads"] for r in rows), default=0),
        "mean_system_cpu_pct": _mean("system_cpu_pct"),
        "peak_tree_write_mbs": max((r["tree_write_mbs"] for r in rows), default=0),
        "peak_disk_write_mbs": max((r["disk_write_mbs"] for r in rows), default=0),
        "skipped_samples": skipped,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    if rows and not args.no_plot:
        _plot(rows, n_cpu, out_dir / "timeline.png", " ".join(command)[:90])
    print(f"Samples: {out_dir / 'samples.csv'}")
    return child.returncode


def _plot(rows, n_cpu, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    t = [r["t_s"] for r in rows]
    cores = np.array([[r[f"core{i}"] for r in rows] for i in range(n_cpu)])
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                                        gridspec_kw={"height_ratios": [2, 1, 1]})
    im = ax1.imshow(cores, aspect="auto", cmap="viridis", vmin=0, vmax=100,
                    extent=[t[0], t[-1], n_cpu - 0.5, -0.5], interpolation="nearest")
    ax1.set_ylabel("logical core")
    ax1.set_title(f"Per-core utilisation (%) - {title}", fontsize=10)
    fig.colorbar(im, ax=ax1, pad=0.01)
    ax2.plot(t, [r["tree_cpu_pct"] / 100 for r in rows], color="#00897B")
    ax2.axhline(n_cpu, ls="--", color="grey", lw=1)
    ax2.set_ylabel("cores busy\n(process tree)")
    ax3.plot(t, [r["tree_rss_mb"] for r in rows], color="#8E24AA")
    ax3.set_ylabel("RSS (MB)")
    ax3.set_xlabel("time (s)")
    for ax in (ax2, ax3):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Timeline: {path}")


if __name__ == "__main__":
    sys.exit(main())
