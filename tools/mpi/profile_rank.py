#!/usr/bin/env python3
"""Run the cricket-detector CLI under cProfile on EVERY MPI rank (one profile per rank).

Used by ``docker/mpi/run_pipeline_mpi.sh`` when ``PROFILE=1``; works with any launcher:

    mpiexec -n 4 python tools/mpi/profile_rank.py extract -o features.distributed=mpi

Writes ``<PROFILE_DIR>/rank<r>.prof`` (open with ``snakeviz`` or ``python -m pstats``) and
``rank<r>_top.txt`` (top functions by cumulative and by own time). cProfile is a deterministic
(instrumenting) profiler: it slows Python-heavy code down, so take timings from a run WITHOUT
profiling and use the profile only to see where the time goes.
"""
from __future__ import annotations

import cProfile
import io
import os
import pstats
import sys
from pathlib import Path

from mpi4py import MPI

rank = MPI.COMM_WORLD.Get_rank()
out = Path(os.environ.get("PROFILE_DIR", "results/mpi_docker/profiles"))
out.mkdir(parents=True, exist_ok=True)

from cricket_detector.cli import main  # noqa: E402  (after MPI init, like the normal entry point)

profiler = cProfile.Profile()
profiler.enable()
code = 1
try:
    code = main(sys.argv[1:])
finally:
    profiler.disable()
    profiler.dump_stats(out / f"rank{rank}.prof")
    text = io.StringIO()
    stats = pstats.Stats(profiler, stream=text).strip_dirs()
    text.write(f"rank {rank} on {MPI.Get_processor_name()}\n\n== top 25 by cumulative time ==\n")
    stats.sort_stats("cumulative").print_stats(25)
    text.write("\n== top 25 by own (tottime) ==\n")
    stats.sort_stats("tottime").print_stats(25)
    (out / f"rank{rank}_top.txt").write_text(text.getvalue(), encoding="utf-8")
sys.exit(code)
