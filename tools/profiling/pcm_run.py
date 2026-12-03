#!/usr/bin/env python3
"""Record AMD uProf PCM core counters while a command runs (or for a fixed time).

PCM writes a time series (one row per sample interval) of system-wide core counters:
Retired SSE/AVX FLOPs (GFLOP/s), IPC, effective clock, top-down pipeline slots and
"L2 fills from local DRAM" (GB/s). The rows carry no timestamps, so this wrapper records the
wall-clock start and end next to them (``meta.json``). ``pcm_stage_join.py`` then lines the
samples up with the stages in ``steps.csv`` -> one roofline point per stage
(docs/hpc/PROFILING_PLAN.md, sections 6 Phase D and 7.5).

Checked on this laptop (3 Dec 2026, uProf 6.0): the FLOP counter reads 61-63 GFLOP/s on a
single-threaded GEMM measured at 61.4 GFLOP/s; the data-fabric (memory controller) counters are
not available, so DRAM traffic comes from the core-side "L2 fills from local DRAM" metric.

    # launch mode: PCM starts the command and stops when it exits
    python tools/profiling/pcm_run.py --name w2_run -- cricket-detector run-all --workload W2 ...
    # duration mode: record N seconds of whatever is running (e.g. during a long W3 stage)
    python tools/profiling/pcm_run.py --name w3_selection --duration 120

Outputs in results/profiling/pcm/<name>/: pcm-timeseries.csv, meta.json, pcm.log

Long runs: on a 2 h 20 min run PCM (uProf 6.0) kept only the last 1,332 samples (25 min) at a
1,120 ms interval. For runs longer than ~20 min pass a larger interval, e.g. --interval 8000
(about 1,000 samples over 2 h 20 min), so the whole run is covered.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PCM = Path(r"C:\Program Files\AMD\AMDuProf\bin\AMDuProfPcm.exe")
DEFAULT_METRICS = "ipc,fp,cache_fills,pipeline_util"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--metrics", default=DEFAULT_METRICS,
                    help=f"PCM metric groups (default {DEFAULT_METRICS})")
    ap.add_argument("--interval", type=int, default=1024,
                    help="sample interval in ms; PCM rounds it to a multiple of its base period")
    ap.add_argument("--duration", type=int, default=None, help="seconds (duration mode)")
    ap.add_argument("--out", type=Path, default=Path("results/profiling/pcm"))
    ap.add_argument("--pcm", type=Path, default=PCM)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = [a for a in args.command if a != "--"]
    if not command and not args.duration:
        ap.error("give a command after -- or --duration SECONDS")
    if not args.pcm.is_file():
        ap.error(f"AMDuProfPcm not found at {args.pcm}")
    if command:
        # PCM needs an absolute program path; also look next to this Python (venv not activated)
        exe = shutil.which(command[0]) or shutil.which(command[0], path=str(Path(sys.executable).parent))
        if exe is None:
            ap.error(f"program not found: {command[0]}")
        command[0] = str(Path(exe).resolve())

    out_dir = (args.out / args.name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "pcm.csv"
    pcm_cmd = [str(args.pcm), "-m", args.metrics, "-I", str(args.interval), "-o", str(stem)]
    if args.duration:
        pcm_cmd += ["-d", str(args.duration)]
    pcm_cmd += command

    print("PCM:", " ".join(pcm_cmd), flush=True)
    start = time.time()
    with (out_dir / "pcm.log").open("w", encoding="utf-8") as log:
        # PCM's own messages go to the log; the command's output still reaches the console
        # because PCM starts it with inherited handles.
        code = subprocess.call(pcm_cmd, stderr=log)
    end = time.time()

    series = out_dir / "pcm.csv-timeseries.csv"
    if series.is_file():
        series.replace(out_dir / "pcm-timeseries.csv")
    meta = {
        "name": args.name, "metrics": args.metrics, "requested_interval_ms": args.interval,
        "command": command, "duration_s": args.duration, "exit_code": code,
        "start_epoch": round(start, 3), "end_epoch": round(end, 3),
        "wall_s": round(end - start, 2),
        "note": "system-wide core counters; rows are consecutive sample intervals from start_epoch",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not (out_dir / "pcm-timeseries.csv").is_file():
        print(f"PCM wrote no time series; see {out_dir / 'pcm.log'}", file=sys.stderr)
        return code or 1
    print(f"PCM time series: {out_dir / 'pcm-timeseries.csv'}  ({meta['wall_s']} s)")
    return code


if __name__ == "__main__":
    sys.exit(main())
