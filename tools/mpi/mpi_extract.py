#!/usr/bin/env python3
"""E6a: MPI-distributed feature extraction (distributed-memory version of the extract stage).

Each rank extracts features for a cyclic slice of the images with the SAME function as the
serial pipeline (``extract_image_features``), and rank 0 assembles the full matrix.

Collectives used (Week-4 MPI lecture):
  * bcast        rank 0 sends the sorted image list to every rank
  * cyclic split rank r takes images r, r+p, r+2p, ...  (balances uneven image costs)
  * Gatherv      variable-size NumPy blocks to rank 0 as raw buffers (no pickling)
  * reduce       MAX = parallel time (slowest rank), MIN -> load imbalance t_max / t_min
  * Allreduce    global per-feature mean/std on every rank (a StandardScaler fitted in parallel)

Usage (one BLAS/OpenCV thread per rank so ranks x threads <= cores):
    # Windows (MS-MPI), from the project venv:
    set OMP_NUM_THREADS=1 && mpiexec -n 4 python tools/mpi/mpi_extract.py --limit 32 --check
    # Linux / WSL2 (OpenMPI or MPICH):
    OMP_NUM_THREADS=1 mpiexec -n 4 python tools/mpi/mpi_extract.py --limit 32 --check

Options:
    --split train|test   which image folder under data/raw (default train)
    --limit N            only the first N images (quick runs; omit for all 326)
    --check              rank 0 also runs the serial extraction and compares (np.array_equal)
    --out DIR            write features_mpi.npy + timing JSON (rank 0 only)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mpi4py import MPI  # noqa: E402

from cricket_detector.features.descriptors import N_FEATURES  # noqa: E402
from cricket_detector.features.extractor import extract_image_features  # noqa: E402

TILES = 64
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    # 1. rank 0 builds the work list, everyone receives it (MPI_Bcast)
    paths = None
    if rank == 0:
        folder = ROOT / "data" / "raw" / args.split
        paths = sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in EXTS)
        if args.limit:
            paths = paths[: args.limit]
    paths = comm.bcast(paths, root=0)
    n = len(paths)

    # 2. cyclic decomposition
    mine = list(range(rank, n, size))

    comm.Barrier()                                   # common start for the timing
    t0 = MPI.Wtime()
    local = np.empty((len(mine), TILES, N_FEATURES), dtype=np.float64)
    for k, i in enumerate(mine):
        local[k] = extract_image_features(Path(paths[i]))
    t_compute = MPI.Wtime() - t0

    # 3. Gatherv: raw buffers, per-rank counts (n rarely divides evenly by p)
    t1 = MPI.Wtime()
    counts = comm.gather(local.size, root=0)
    recv = None
    if rank == 0:
        recv = np.empty(sum(counts), dtype=np.float64)
        displs = np.insert(np.cumsum(counts), 0, 0)[:-1]
        comm.Gatherv(local.ravel(), [recv, counts, displs, MPI.DOUBLE], root=0)
    else:
        comm.Gatherv(local.ravel(), None, root=0)
    t_gather = MPI.Wtime() - t1

    # 4. Allreduce: global mean/std per feature over all tiles, available on every rank
    s1 = np.zeros(N_FEATURES)
    s2 = np.zeros(N_FEATURES)
    flat = local.reshape(-1, N_FEATURES)
    comm.Allreduce(flat.sum(axis=0), s1, op=MPI.SUM)
    comm.Allreduce((flat ** 2).sum(axis=0), s2, op=MPI.SUM)
    n_rows = n * TILES
    mean = s1 / n_rows
    std = np.sqrt(np.maximum(s2 / n_rows - mean ** 2, 0.0))
    t_total = MPI.Wtime() - t0

    # 5. timing reductions
    t_max = comm.reduce(t_compute, op=MPI.MAX, root=0)
    t_min = comm.reduce(t_compute, op=MPI.MIN, root=0)
    tot_max = comm.reduce(t_total, op=MPI.MAX, root=0)
    per_rank = comm.gather((rank, len(mine), round(t_compute, 3)), root=0)

    if rank != 0:
        return 0

    # assemble in original image order: rank r's block holds images r, r+p, ...
    X = np.empty((n, TILES, N_FEATURES))
    for r, block in enumerate(np.split(recv, np.cumsum(counts)[:-1])):
        X[r::size] = block.reshape(-1, TILES, N_FEATURES)

    print(f"MPI extract: {n} images, p={size}, library={MPI.Get_library_version().splitlines()[0][:40]}")
    for r, cnt, t in sorted(per_rank):
        print(f"  rank {r:2d}: {cnt:3d} images  {t:8.2f} s")
    print(f"compute (slowest rank) {t_max:.2f} s | imbalance max/min {t_max / t_min:.2f} | "
          f"gather {t_gather * 1e3:.1f} ms | total {tot_max:.2f} s | {n / tot_max:.2f} img/s")

    result = {"n_images": n, "ranks": size, "t_compute_max": t_max, "t_compute_min": t_min,
              "t_gather": t_gather, "t_total": tot_max, "img_per_s": n / tot_max,
              "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "per_rank": per_rank}

    if args.check:
        ts = time.perf_counter()
        X_serial = np.stack([extract_image_features(Path(p)) for p in paths])
        t_serial = time.perf_counter() - ts
        flat_s = X_serial.reshape(-1, N_FEATURES)
        same = bool(np.array_equal(X, X_serial))
        scaler_ok = bool(np.allclose(mean, flat_s.mean(axis=0)) and np.allclose(std, flat_s.std(axis=0)))
        print(f"serial {t_serial:.2f} s -> speedup {t_serial / tot_max:.2f}x, "
              f"efficiency {t_serial / tot_max / size:.2f}")
        print(f"features identical to serial: {same} | Allreduce mean/std match: {scaler_ok}")
        result.update({"t_serial": t_serial, "speedup": t_serial / tot_max, "identical": same,
                       "allreduce_ok": scaler_ok})

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / f"features_mpi_p{size}.npy", X.astype(np.float32))
        (out / f"mpi_extract_p{size}.json").write_text(json.dumps(result, indent=2))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
