#!/usr/bin/env python3
"""Hello world for the Docker MPI cluster.

Every rank says which container (hostname) it runs in, then the ranks do one
broadcast and one reduction so you can see them actually talk to each other.

    docker compose exec -u mpiuser node1 \
        mpirun --hostfile docker/mpi/hostfile -np 4 --map-by node python3 docker/mpi/hello_mpi.py
"""
import socket

from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()          # my id: 0 .. size-1
size = comm.Get_size()          # total number of ranks
host = socket.gethostname()     # container name: node1, node2, ...

print(f"Hello from rank {rank} of {size} on {host}", flush=True)

# rank 0 sends a message to everyone (broadcast)
msg = comm.bcast("greetings from rank 0" if rank == 0 else None, root=0)

# everyone sends its rank number back; rank 0 receives the sum (reduce)
total = comm.reduce(rank, op=MPI.SUM, root=0)

# rank 0 collects every rank's hostname (gather)
hosts = comm.gather(host, root=0)

if rank == 0:
    print(f"\nbroadcast received by all {size} ranks: '{msg}'")
    print(f"sum of ranks = {total} (expected {size * (size - 1) // 2})")
    print(f"ranks per container: { {h: hosts.count(h) for h in sorted(set(hosts))} }")
