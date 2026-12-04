#!/usr/bin/env python3
"""Point-to-point MPI: send and receive (Week-4 MPI lecture).

Three small demos, run with at least 2 ranks:
  1. Send / receive a Python object       rank 0 -> rank 1   (lowercase send/recv: pickled)
  2. Send / receive a NumPy array         rank 1 -> rank 0   (uppercase Send/Recv: raw buffer)
  3. Ring exchange with Sendrecv          every rank -> right neighbour (no deadlock)

Windows (MS-MPI), from the repo root:
    & "C:\\Program Files\\Microsoft MPI\\Bin\\mpiexec.exe" -n 4 .\\.conda-env\\python.exe tools\\mpi\\send_recv.py
Linux / Docker:
    mpiexec -n 4 python3 tools/mpi/send_recv.py
"""
import socket
import sys

import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
host = socket.gethostname()

if size < 2:
    if rank == 0:
        print("Run with at least 2 ranks, e.g. mpiexec -n 4 ...")
    sys.exit(0)

# --- 1. Python object: rank 0 sends, rank 1 receives (tag identifies the message) -----------
if rank == 0:
    msg = {"from": rank, "host": host, "text": "hello rank 1", "images": [3000, 3001, 3002]}
    comm.send(msg, dest=1, tag=11)
    print(f"[1] rank 0 sent a dict to rank 1", flush=True)
elif rank == 1:
    msg = comm.recv(source=0, tag=11)
    print(f"[1] rank 1 received from rank {msg['from']} on {msg['host']}: {msg}", flush=True)

comm.Barrier()

# --- 2. NumPy array: rank 1 sends a (64 x 3290) feature block to rank 0 as a raw buffer -----
shape = (64, 3290)                      # one image's tile features in our project
if rank == 1:
    block = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    t0 = MPI.Wtime()
    comm.Send([block, MPI.DOUBLE], dest=0, tag=22)
    print(f"[2] rank 1 sent {block.nbytes / 1e6:.2f} MB array to rank 0", flush=True)
elif rank == 0:
    block = np.empty(shape, dtype=np.float64)          # receiver must allocate the buffer
    status = MPI.Status()
    t0 = MPI.Wtime()
    comm.Recv([block, MPI.DOUBLE], source=1, tag=22, status=status)
    dt = MPI.Wtime() - t0
    ok = block[-1, -1] == np.prod(shape) - 1
    print(f"[2] rank 0 received {status.Get_count(MPI.DOUBLE)} doubles from rank "
          f"{status.Get_source()} in {dt * 1e3:.2f} ms, data correct: {ok}", flush=True)

comm.Barrier()

# --- 3. Ring: send my rank to the right, receive from the left, in ONE call -----------------
# If every rank did a blocking send() first and recv() afterwards, large messages could
# deadlock (everyone waits to send, nobody receives). Sendrecv pairs the two safely.
right, left = (rank + 1) % size, (rank - 1) % size
got = comm.sendrecv(sendobj=rank, dest=right, source=left)
print(f"[3] rank {rank} on {host}: sent {rank} to rank {right}, received {got} from rank {left}",
      flush=True)

ring = comm.gather(got, root=0)
if rank == 0:
    expected = [(r - 1) % size for r in range(size)]
    print(f"\nring check: {'OK' if ring == expected else 'MISMATCH'} (received {ring})")
