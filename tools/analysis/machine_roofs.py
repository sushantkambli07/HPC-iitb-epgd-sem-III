#!/usr/bin/env python3
"""Measure the roofs of this machine's roofline: memory bandwidth per level (beta) and peak compute (pi).

Course basis (week 5 "Performance analysis", roofline segment): P <= min(pi, beta * I) with the
ridge point I* = pi / beta. The lecture asks to *measure your own roofs* (a STREAM-like kernel for
beta, a large GEMM for pi) instead of using datasheet peaks. This laptop does not expose the
data-fabric counters that ``AMDuProfPcm roofline`` needs, so this script is how we get the roofs
(docs/hpc/PROFILING_PLAN.md, section 7.5).

Hierarchical roofline (one bandwidth per memory level):

* STREAM triad ``a = b + s*c`` on float64 arrays sized to live in L2, L3 or DRAM.
  NumPy evaluates the triad as two passes (``a = s*c`` then ``a += b``), so 5 array traversals
  x 8 bytes per element are counted (2 + 3). Small (L2) arrays include Python call overhead,
  so the L2 figure is a lower bound.
* DRAM is measured on 1 thread and on all physical cores (one thread per core on its own
  arrays; NumPy releases the GIL inside large ufuncs).
* pi: float64 GEMM (2 n^3 FLOPs) through NumPy's BLAS on 1 thread and on all threads.

Rules from the lecture: warm up, repeat, report the median and the best.

    python tools/analysis/machine_roofs.py
    python tools/analysis/machine_roofs.py --repeats 7 --out results/profiling/A/machine_roofs.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

#: bytes per element counted for one NumPy triad (two passes, see the module docstring)
TRIAD_BYTES_PER_ELEMENT = 5 * 8

#: working-set targets (3 arrays together). L1 is not measured: a NumPy call on an
#: L1-sized array is dominated by Python overhead, which would understate the roof badly.
LEVELS = {
    "L2": 0.6e6,     # 0.6 MB < 1 MB L2 per core
    "L3": 6e6,       # 6 MB  < 16 MB shared L3, > L2
    "DRAM": 1.2e9,   # 1.2 GB >> L3
}


def _time(fn, repeats: int, inner: int = 1) -> list[float]:
    fn()  # warm-up: page faults, BLAS thread start-up, cache fill
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        out.append((time.perf_counter() - t0) / inner)
    return out


def _arrays(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return np.empty(n), rng.random(n), rng.random(n)


def _triad(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: float = 3.0) -> None:
    np.multiply(c, s, out=a)
    np.add(a, b, out=a)


def triad_level(level: str, working_set: float, repeats: int) -> dict:
    n = int(working_set / (3 * 8))
    a, b, c = _arrays(n, 0)
    inner = max(1, int(2e8 // (n * 8)))  # keep each timed block >= ~20 ms
    times = _time(lambda: _triad(a, b, c), repeats, inner)
    moved = TRIAD_BYTES_PER_ELEMENT * n
    return {"level": level, "threads": 1, "working_set_mb": round(3 * n * 8 / 1e6, 2),
            "median_gbs": moved / statistics.median(times) / 1e9,
            "best_gbs": moved / min(times) / 1e9}


def triad_dram_parallel(threads: int, working_set: float, repeats: int) -> dict:
    n = int(working_set / (3 * 8) / threads)
    sets = [_arrays(n, i) for i in range(threads)]
    pool = ThreadPoolExecutor(max_workers=threads)

    def run() -> None:
        list(pool.map(lambda abc: _triad(*abc), sets))

    try:
        times = _time(run, repeats)
    finally:
        pool.shutdown()
    moved = TRIAD_BYTES_PER_ELEMENT * n * threads
    return {"level": "DRAM", "threads": threads, "working_set_mb": round(3 * n * 8 * threads / 1e6, 1),
            "median_gbs": moved / statistics.median(times) / 1e9,
            "best_gbs": moved / min(times) / 1e9}


def gemm(n: int, repeats: int, threads: int | None) -> dict:
    rng = np.random.default_rng(2)
    A, B = rng.random((n, n)), rng.random((n, n))
    with threadpool_limits(threads):
        times = _time(lambda: A @ B, repeats)
    flops = 2 * n**3
    return {"n": n, "threads": threads or "all",
            "median_gflops": flops / statistics.median(times) / 1e9,
            "best_gflops": flops / min(times) / 1e9}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-gemm", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results/profiling/A/machine_roofs.json"))
    args = ap.parse_args()
    cores = psutil.cpu_count(logical=False) or 1

    print("measuring memory bandwidth (STREAM triad) ...", flush=True)
    bandwidth = [triad_level(level, ws, args.repeats) for level, ws in LEVELS.items()]
    bandwidth.append(triad_dram_parallel(cores, LEVELS["DRAM"], args.repeats))
    print("measuring peak compute (float64 GEMM) ...", flush=True)
    compute = [gemm(args.n_gemm, args.repeats, 1), gemm(args.n_gemm, args.repeats, None)]

    dram_1 = next(b for b in bandwidth if b["level"] == "DRAM" and b["threads"] == 1)
    dram_p = next(b for b in bandwidth if b["level"] == "DRAM" and b["threads"] == cores)
    res = {
        "machine": {"physical_cores": cores, "logical_cpus": psutil.cpu_count()},
        "bandwidth": bandwidth,
        "compute": compute,
        # ridge points: single core against single-core DRAM, all cores against all-core DRAM
        "ridge_1_thread": compute[0]["median_gflops"] / dram_1["median_gbs"],
        "ridge_all_threads": compute[1]["median_gflops"] / dram_p["median_gbs"],
        "method": f"medians of {args.repeats} repeats after 1 warm-up; triad counts 40 B/element",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    for b in bandwidth:
        print(f"beta {b['level']:4s} {b['threads']:>2} thr  ({b['working_set_mb']:>8} MB): "
              f"{b['median_gbs']:6.1f} GB/s median, {b['best_gbs']:6.1f} best")
    for g in compute:
        print(f"pi   GEMM n={g['n']} {str(g['threads']):>3} thr: {g['median_gflops']:6.1f} GFLOP/s median, "
              f"{g['best_gflops']:6.1f} best")
    print(f"ridge I* = {res['ridge_1_thread']:.2f} FLOP/byte (1 thread), "
          f"{res['ridge_all_threads']:.2f} FLOP/byte (all threads)")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
