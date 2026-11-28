"""Distributed-memory feature extraction with MPI (Phase 3: M1 + M2).

Run with an MPI launcher. Every rank runs the same program, which is the SPMD model [MPI]:

    mpiexec -n 6 python -m cricket_detector extract -c configs/hpc.yaml -o execution.backend=mpi

What each lecture pattern looks like here:

* **SPMD, rank / size** (M1): all ranks run the CLI. Rank 0 alone reads annotations,
  writes files and records ``run.json``.
* **Bcast** (``broadcast.c``) (M1): rank 0 broadcasts the image list, so all ranks agree
  on the work.
* **Cyclic decomposition** (M1): rank r takes images r, r + P, r + 2P, ... Neighbouring
  images often have similar cost, so a cyclic split balances better than contiguous
  blocks.
* **Gather** (``scatter_gather.c``):
  * ``mpi_gather: pickle`` uses lowercase ``comm.gather``. It pickles every NumPy block
    and is simple, but it makes extra copies.
  * ``mpi_gather: gatherv`` (M2) uses uppercase ``comm.Gatherv`` on contiguous float
    buffers, with counts and displacements. There is no pickling, and data moves at the
    α–β model's bandwidth.
* **Reduce(MAX / MIN) + Wtime** (``mpi_reduce.c``) (M1): the slowest and fastest rank's
  compute time. t_max / t_min is the load imbalance, and t_max sets the stage time
  (stragglers [PERF]).

Communication estimate (α–β model [MPI, PERF]): one image costs ≈ 0.4–0.6 s of compute
and returns 64 × 3,290 × 8 B = 1.68 MB. Even at 1 GB/s that is ≈ 2 ms, so
T_comm / T_comp < 1 %. Extraction stays compute-bound across nodes.

On one laptop MPI uses the same 6 cores as the process pool, plus message costs. It is
therefore **not expected to beat P1**. Its value is a backend that runs unchanged on a
cluster, and communication costs we can predict and then measure.

Status: written against mpi4py 4; it needs an MPI runtime (MS-MPI on Windows, or OpenMPI
on WSL2). That runtime is not installed on the benchmark laptop yet (plan §4), so this
backend has not been run there.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cricket_detector.constants import TILES_PER_IMAGE
from cricket_detector.features.descriptors import N_FEATURES
from cricket_detector.features.extractor import (
    ExtractedFeatures,
    ExtractionReport,
    FeatureOptions,
    extract_image_features,
)
from cricket_detector.features.tiling import ImageReadError

logger = logging.getLogger(__name__)


def comm_world() -> Any:
    """``MPI.COMM_WORLD``, imported lazily so the other backends never need mpi4py."""
    try:
        from mpi4py import MPI
    except Exception as exc:  # ImportError, or the runtime DLL (msmpi.dll) is missing
        raise RuntimeError(
            "execution.backend=mpi needs mpi4py and an MPI runtime (MS-MPI or OpenMPI). "
            f"Import failed: {exc}"
        ) from exc
    return MPI.COMM_WORLD


def rank_and_size() -> tuple[int, int]:
    comm = comm_world()
    return comm.Get_rank(), comm.Get_size()


def extract_mpi(image_paths: Sequence[Path] | None, *, options: FeatureOptions | None = None,
                dtype: str = "float64", gather: str = "gatherv") -> ExtractedFeatures | None:
    """Extract features on all ranks. Returns the result on rank 0 and ``None`` elsewhere.

    ``image_paths`` only needs to be valid on rank 0; it is broadcast to the others.
    """
    from mpi4py import MPI

    comm = comm_world()
    rank, size = comm.Get_rank(), comm.Get_size()

    # ---- M1: Bcast the work list (strings are small, so the pickled bcast is fine)
    paths = comm.bcast([str(p) for p in image_paths] if rank == 0 else None, root=0)
    n = len(paths)

    # ---- M1: cyclic decomposition. Rank r owns images r, r+P, r+2P, ...
    mine = list(range(rank, n, size))
    local = np.empty((len(mine) * TILES_PER_IMAGE, N_FEATURES), dtype=dtype)
    local_ok = np.zeros(len(mine), dtype=bool)
    errors: list[tuple[int, str]] = []

    comm.Barrier()  # all ranks start the clock together
    t0 = MPI.Wtime()
    for k, index in enumerate(mine):
        try:
            local[k * TILES_PER_IMAGE:(k + 1) * TILES_PER_IMAGE] = extract_image_features(
                Path(paths[index]), options)
            local_ok[k] = True
        except ImageReadError as exc:
            errors.append((index, str(exc)))
    t_compute = MPI.Wtime() - t0

    # ---- M1: Reduce(MAX / MIN) of the compute time = straggler and imbalance
    t_max = comm.reduce(t_compute, op=MPI.MAX, root=0)
    t_min = comm.reduce(t_compute, op=MPI.MIN, root=0)

    # Small metadata (which images succeeded) always goes via the pickled gather.
    meta = comm.gather((mine, local_ok.tolist(), errors, t_compute), root=0)

    t1 = MPI.Wtime()
    if gather == "pickle":
        # Lowercase gather: each block is pickled into a byte stream (extra copies).
        blocks = comm.gather(local, root=0)
        recv = None
    else:
        # ---- M2: Gatherv of contiguous buffers. Rank 0 states how many values arrive from
        # every rank (counts) and where they go (displacements). No pickling.
        counts = comm.gather(local.size, root=0)
        recv = None
        if rank == 0:
            displs = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
            recv = np.empty(int(sum(counts)), dtype=dtype)
            recv_spec = [recv, (np.asarray(counts, dtype=np.int64), displs),
                         MPI.DOUBLE if dtype == "float64" else MPI.FLOAT]
        else:
            recv_spec = None
        comm.Gatherv(np.ascontiguousarray(local), recv_spec, root=0)
        blocks = None
    t_gather = MPI.Wtime() - t1

    if rank != 0:
        return None

    # ---- rank 0: undo the cyclic order -> rows ordered by image index, as in serial
    ok = np.zeros(n, dtype=bool)
    rank_rows: list[np.ndarray] = []
    offset = 0
    for r, (indices, ok_list, _errs, _t) in enumerate(meta):
        n_rows = len(indices) * TILES_PER_IMAGE
        if gather == "pickle":
            rank_rows.append(blocks[r])
        else:
            rank_rows.append(recv[offset:offset + n_rows * N_FEATURES].reshape(n_rows, N_FEATURES))
            offset += n_rows * N_FEATURES
        for idx, good in zip(indices, ok_list, strict=True):
            ok[idx] = good
    matrix = np.empty((n * TILES_PER_IMAGE, N_FEATURES), dtype=dtype)
    for (indices, _ok, _e, _t), rows in zip(meta, rank_rows, strict=True):
        for k, idx in enumerate(indices):
            matrix[idx * TILES_PER_IMAGE:(idx + 1) * TILES_PER_IMAGE] = \
                rows[k * TILES_PER_IMAGE:(k + 1) * TILES_PER_IMAGE]
    keep = np.repeat(ok, TILES_PER_IMAGE)
    if not keep.all():
        matrix = matrix[keep]

    report = ExtractionReport(n_images_requested=n, n_images_ok=int(ok.sum()))
    report.failed_images = [Path(paths[i]).name for i in range(n) if not ok[i]]
    report.wall_seconds = t_max + t_gather
    report.worker_busy_s = {f"rank{r}": m[3] for r, m in enumerate(meta)}
    report.extra = {
        "backend": "mpi", "ranks": size, "gather": gather,
        "t_compute_max_s": round(t_max, 4), "t_compute_min_s": round(t_min, 4),
        "imbalance_max_over_min": round(t_max / t_min, 3) if t_min > 0 else None,
        "t_gather_s": round(t_gather, 4),
        "gathered_mb": round(n * TILES_PER_IMAGE * N_FEATURES * np.dtype(dtype).itemsize
                             / 1024**2, 1),
    }
    logger.info("MPI extraction: %d ranks, compute max %.2f s / min %.2f s, %s %.3f s",
                size, t_max, t_min, gather, t_gather)
    names = [Path(paths[i]).name for i in range(n) if ok[i]]
    return ExtractedFeatures(names, matrix, report)
