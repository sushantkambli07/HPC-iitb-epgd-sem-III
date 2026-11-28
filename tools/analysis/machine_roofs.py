"""Measure the two roofs of the CPU roofline: memory bandwidth (beta) and peak compute (pi).

Lecture basis (week 2 / week 5 roofline segments): P = min(pi, beta * I), ridge I* = pi / beta.

* beta: STREAM-style triad ``a = b + s * c`` on float64 arrays far larger than L3
  (3 arrays x 8 B x n moved per pass; NumPy evaluates it as two passes, see note).
* pi:   large float64 GEMM through NumPy's BLAS (2 n^3 FLOPs), single- and all-thread.

Rules from the lecture: warm up, repeat, report the median and the best.

    python tools/analysis/machine_roofs.py
    python tools/analysis/machine_roofs.py --n-stream 50000000 --n-gemm 4096 --repeats 7
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


def _time(fn, repeats: int) -> list[float]:
    fn()  # warm-up (page faults, BLAS thread start-up)
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def stream_triad(n: int, repeats: int) -> dict:
    b = np.random.default_rng(0).random(n)
    c = np.random.default_rng(1).random(n)
    a = np.empty_like(b)
    s = 3.0

    def triad():
        # Two NumPy passes: tmp(a) = s*c  (read c, write a), a += b (read a, read b, write a)
        np.multiply(c, s, out=a)
        np.add(a, b, out=a)

    times = _time(triad, repeats)
    bytes_moved = 5 * 8 * n  # 2 + 3 array traversals of 8-byte elements
    return {
        "n": n,
        "array_mb": n * 8 / 1e6,
        "median_gbs": bytes_moved / statistics.median(times) / 1e9,
        "best_gbs": bytes_moved / min(times) / 1e9,
    }


def gemm(n: int, repeats: int, threads: int | None) -> dict:
    rng = np.random.default_rng(2)
    A = rng.random((n, n))
    B = rng.random((n, n))
    with threadpool_limits(threads):
        times = _time(lambda: A @ B, repeats)
    flops = 2 * n**3
    return {
        "n": n,
        "threads": threads or "all",
        "median_gflops": flops / statistics.median(times) / 1e9,
        "best_gflops": flops / min(times) / 1e9,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-stream", type=int, default=50_000_000, help="elements per array (default 400 MB/array)")
    ap.add_argument("--n-gemm", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("results/profiles/machine_roofs.json"))
    args = ap.parse_args()

    res = {
        "stream_triad": stream_triad(args.n_stream, args.repeats),
        "gemm_1_thread": gemm(args.n_gemm, args.repeats, 1),
        "gemm_all_threads": gemm(args.n_gemm, args.repeats, None),
    }
    beta = res["stream_triad"]["best_gbs"]
    for key in ("gemm_1_thread", "gemm_all_threads"):
        pi = res[key]["best_gflops"]
        res[key]["ridge_flop_per_byte"] = pi / beta

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    s = res["stream_triad"]
    print(f"memory bandwidth beta : {s['best_gbs']:.1f} GB/s best, {s['median_gbs']:.1f} median")
    for key in ("gemm_1_thread", "gemm_all_threads"):
        g = res[key]
        print(f"peak compute pi ({g['threads']:>3} thr): {g['best_gflops']:.1f} GFLOP/s best, "
              f"{g['median_gflops']:.1f} median -> ridge I* = {g['ridge_flop_per_byte']:.1f} FLOP/byte")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
