#!/usr/bin/env python3
r"""MPI hello world: the first program to run, on one laptop and then across two.

Run it before mpi_hello.py and before any application run. It checks one thing at a time:

1. every rank prints its rank, the number of ranks and its host  (Get_rank, Get_size,
   Get_processor_name) -> mpiexec, and smpd on the other laptop, can start Python everywhere;
2. rank 0 sends a greeting to every rank                          (bcast)
3. every rank answers and rank 0 collects the answers             (gather)
   -> the ranks can send data to each other: the firewall and the network are right.

If the "Hello world" lines appear but the job then hangs, the processes started but cannot
talk to each other: check the firewall rule for the base python.exe and MPICH_NETMASK
(runbook/08_mpi_two_laptops.md, 4.4 and 4.5).

Usage (Windows, from the repository folder):
    mpiexec -n 4 .venv\Scripts\python.exe tools\mpi\hello_world.py
    mpiexec -hosts 2 LAPTOP-A 1 LAPTOP-B 1 -wdir <repo> -lines -timeout 60 <repo>\.venv\Scripts\python.exe tools\mpi\hello_world.py

Rank 0 ends with one summary line ("... -> OK") and the job exits with 0; "MISMATCH" exits with 1.
Next: tools/mpi/mpi_hello.py (collectives, then the latency / bandwidth ping-pong).
"""

from __future__ import annotations

import os
import sys
from collections import Counter


def main() -> int:
    try:
        from mpi4py import MPI
    except Exception as exc:  # noqa: BLE001 - a missing msmpi.dll raises ImportError or OSError
        print(f"mpi4py unavailable: {exc}. See tools/mpi/README.md")
        return 1

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    host = MPI.Get_processor_name()

    # 1. every rank speaks for itself
    print(f"Hello world from rank {rank} of {size} on {host} (pid {os.getpid()})", flush=True)

    # 2. rank 0 -> every rank
    greeting = comm.bcast(f"hello from rank 0 on {host}" if rank == 0 else None, root=0)

    # 3. every rank -> rank 0
    replies = comm.gather((rank, host, greeting), root=0)

    if rank != 0:
        return 0
    per_host = Counter(h for _, h, _ in replies)
    ok = sorted(r for r, _, _ in replies) == list(range(size)) and all(g == greeting for _, _, g in replies)
    layout = ", ".join(f"{h}: {n} rank(s)" for h, n in sorted(per_host.items()))
    print(f"rank 0: {len(replies)} of {size} ranks replied, {len(per_host)} host(s) [{layout}] "
          f"-> {'OK' if ok else 'MISMATCH'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
