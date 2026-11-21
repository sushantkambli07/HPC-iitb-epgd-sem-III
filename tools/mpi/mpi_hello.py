#!/usr/bin/env python3
"""MPI installation check + collective/latency micro-benchmark (mpi4py).

1. Every rank reports rank / size / host (proves the launcher works).
2. Collectives used by the planned HPC changes are exercised and checked:
   bcast (work list), scatter (cyclic split), gather (results), reduce(MAX)
   (slowest rank = parallel time), allreduce.
3. Ping-pong between rank 0 and 1 for growing message sizes -> latency (small
   messages) and bandwidth (large messages): the Week-1 latency-vs-bandwidth
   lesson measured on your own machine.

Usage:
    mpiexec -n 4 python tools/mpi/mpi_hello.py
    mpiexec -n 2 python tools/mpi/mpi_hello.py --quick      # used by check_environment.py
"""

from __future__ import annotations

import argparse
import socket
import sys

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="skip the ping-pong benchmark")
    args = parser.parse_args()
    try:
        from mpi4py import MPI
    except Exception as exc:  # noqa: BLE001
        print(f"mpi4py unavailable: {exc}. See tools/mpi/README.md")
        return 1

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    host = socket.gethostname()
    print(f"rank={rank} size={size} host={host}", flush=True)
    comm.Barrier()

    # --- collectives sanity check --------------------------------------------
    items = list(range(100)) if rank == 0 else None
    items = comm.bcast(items, root=0)
    t0 = MPI.Wtime()
    mine = items[rank::size]                                  # cyclic decomposition
    partial = sum(x * x for x in mine)
    elapsed = MPI.Wtime() - t0
    gathered = comm.gather(partial, root=0)
    total = comm.allreduce(partial, op=MPI.SUM)
    t_max = comm.reduce(elapsed, op=MPI.MAX, root=0)          # parallel time = slowest rank
    t_min = comm.reduce(elapsed, op=MPI.MIN, root=0)
    expected = sum(x * x for x in range(100))
    if rank == 0:
        ok = sum(gathered) == expected == total
        print(f"collectives: bcast/cyclic split/gather/allreduce/reduce(MAX,MIN) "
              f"{'OK' if ok else 'MISMATCH'} (sum={total}, expected={expected}); "
              f"rank time max/min = {t_max * 1e6:.1f}/{t_min * 1e6:.1f} us; "
              f"library: {MPI.Get_library_version().splitlines()[0][:60]}", flush=True)

    if args.quick or size < 2:
        return 0

    # --- ping-pong latency / bandwidth between rank 0 and 1 -------------------
    comm.Barrier()
    if rank == 0:
        print(f"\n{'bytes':>10} {'latency_us':>12} {'bandwidth_MB/s':>15}")
    for n_bytes in (8, 1024, 64 * 1024, 1024**2, 16 * 1024**2):
        buf = np.zeros(n_bytes, dtype=np.uint8)
        reps = 200 if n_bytes <= 64 * 1024 else 20
        comm.Barrier()
        if rank in (0, 1):
            t0 = MPI.Wtime()
            for _ in range(reps):
                if rank == 0:
                    comm.Send([buf, MPI.BYTE], dest=1)
                    comm.Recv([buf, MPI.BYTE], source=1)
                else:
                    comm.Recv([buf, MPI.BYTE], source=0)
                    comm.Send([buf, MPI.BYTE], dest=0)
            one_way = (MPI.Wtime() - t0) / (2 * reps)
            if rank == 0:
                print(f"{n_bytes:>10} {one_way * 1e6:>12.1f} {n_bytes / one_way / 1e6:>15.1f}",
                      flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
