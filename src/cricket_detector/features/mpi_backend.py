"""E6a: feature extraction distributed over MPI ranks (``features.distributed = mpi``).

Distributed-memory version of the extract stage. Every rank runs the SAME per-image code as
the serial pipeline (``extract_dataset`` with the configured ``features.backend``: Python, or
C++/OpenMP for a hybrid MPI x OpenMP run), on its own block of images:

1. ``bcast``     rank 0 lists the images, every rank receives the list
2. block split   rank r takes the contiguous block ``[start_r, stop_r)`` (sizes differ by <= 1)
3. compute       each rank extracts its block into its own matrix (its own memory)
4. ``Gatherv``   blocks land on rank 0 as raw buffers, already in input order (block split =
                 rank order = image order), so rank 0 needs no reordering copy
5. ``reduce``    MAX of the per-rank times = parallel time; MAX / MIN = load imbalance

Only rank 0 returns the feature table; the pipeline then writes it and continues with the
later stages (label, train, predict) on rank 0 alone. Launch with ``mpiexec`` / ``mpirun``:

    mpiexec -n 4 python -m cricket_detector extract -o features.distributed=mpi
    mpirun --hostfile docker/mpi/hostfile -np 4 --map-by node \
        python3 -m cricket_detector run-all -o features.distributed=mpi   # Docker cluster

A failure on any rank aborts the whole MPI job (``Abort``) instead of leaving the others
blocked in a collective.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cricket_detector.constants import METADATA_COLUMNS, TILES_PER_IMAGE
from cricket_detector.features.descriptors import N_FEATURES
from cricket_detector.features.extractor import ExtractionReport, _to_table, extract_dataset
from cricket_detector.observability import peak_rss_mb

logger = logging.getLogger(__name__)


def _mpi():
    try:
        from mpi4py import MPI
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "features.distributed=mpi needs mpi4py and an MPI runtime (see tools/mpi/README.md)"
        ) from exc
    return MPI


def comm_world():
    """``MPI.COMM_WORLD`` (imports mpi4py lazily: serial runs never need it)."""
    return _mpi().COMM_WORLD


def rank_and_size(comm=None) -> tuple[int, int]:
    comm = comm or comm_world()
    return comm.Get_rank(), comm.Get_size()


def block_range(n_items: int, size: int, rank: int) -> tuple[int, int]:
    """Contiguous block of ``n_items`` owned by ``rank`` out of ``size`` (balanced to +-1)."""
    base, extra = divmod(n_items, size)
    start = rank * base + min(rank, extra)
    return start, start + base + (1 if rank < extra else 0)


def extract_dataset_mpi(image_paths: Sequence[Path] | None, comm=None, **extract_kwargs):
    """Distributed ``extract_dataset``. Call it on EVERY rank, in the same order.

    ``image_paths`` is only read on rank 0 (other ranks may pass ``None``).
    Returns ``(table, report, stats)`` on rank 0 and ``(None, local_report, None)`` elsewhere.
    ``report.wall_seconds`` on rank 0 covers compute + gather; ``load_wait_seconds`` and
    ``compute_seconds`` are summed over the ranks (CPU-side totals, not wall time).
    """
    MPI = _mpi()
    comm = comm or MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    paths = comm.bcast([str(p) for p in image_paths] if rank == 0 else None, root=0)
    start, stop = block_range(len(paths), size, rank)
    mine = [Path(p) for p in paths[start:stop]]

    comm.Barrier()
    t0 = MPI.Wtime()
    try:
        table, report = extract_dataset(mine, **extract_kwargs)
        names = table[METADATA_COLUMNS[0]].iloc[::TILES_PER_IMAGE].tolist() if len(table) else []
        local = np.ascontiguousarray(table.iloc[:, len(METADATA_COLUMNS):].to_numpy())
        del table
    except Exception:  # noqa: BLE001 - never leave the other ranks blocked in a collective
        logger.exception("Rank %d failed during extraction; aborting the MPI job", rank)
        comm.Abort(1)
        raise
    t_local = MPI.Wtime() - t0

    # --- Gatherv: per-rank row blocks -> rank 0, raw buffers, input order -----------------
    t1 = MPI.Wtime()
    counts = comm.gather(local.size, root=0)
    all_names = comm.gather(names, root=0)
    mpi_type = MPI.FLOAT if local.dtype == np.float32 else MPI.DOUBLE
    matrix = None
    if rank == 0:
        matrix = np.empty((sum(counts) // N_FEATURES, N_FEATURES), dtype=local.dtype)
        displs = np.insert(np.cumsum(counts), 0, 0)[:-1].tolist()
        comm.Gatherv(local, [matrix, counts, displs, mpi_type], root=0)
    else:
        comm.Gatherv(local, None, root=0)
    del local
    t_gather = MPI.Wtime() - t1

    t_max = comm.reduce(t_local, op=MPI.MAX, root=0)
    t_min = comm.reduce(t_local, op=MPI.MIN, root=0)
    reports = comm.gather(asdict(report), root=0)
    # per rank: rank, images, seconds, host, load wait s, descriptor s, peak RSS MB
    per_rank = comm.gather(
        (rank, len(mine), round(t_local, 3), MPI.Get_processor_name(),
         round(report.load_wait_seconds, 3), round(report.compute_seconds, 3), peak_rss_mb()),
        root=0,
    )

    if rank != 0:
        return None, report, None

    flat_names = [n for block in all_names for n in block]
    merged = ExtractionReport(
        n_images_requested=len(paths),
        n_images_ok=len(flat_names),
        failed_images=[f for r in reports for f in r["failed_images"]],
        wall_seconds=MPI.Wtime() - t0,
        load_wait_seconds=sum(r["load_wait_seconds"] for r in reports),
        compute_seconds=sum(r["compute_seconds"] for r in reports),
        cache_hits=sum(r["cache_hits"] for r in reports),
        cache_misses=sum(r["cache_misses"] for r in reports),
    )
    stats = {
        "mpi_ranks": size,
        "mpi_hosts": sorted({p[3] for p in per_rank}),
        "rank_seconds_max": round(t_max, 4),
        "rank_seconds_min": round(t_min, 4),
        "imbalance_max_min": round(t_max / t_min, 3) if t_min > 0 else None,
        "gather_s": round(t_gather, 4),
        "gather_mb": round(matrix.nbytes / 1024**2, 1),
        "per_rank_fields": ["rank", "images", "seconds", "host", "load_wait_s", "descriptor_s",
                            "peak_rss_mb"],
        "per_rank": [list(p) for p in sorted(per_rank)],
    }
    logger.info(
        "MPI extract: %d ranks on %s | slowest rank %.2fs, fastest %.2fs (imbalance %.2f) | "
        "gather %.1f MB in %.3fs", size, ",".join(stats["mpi_hosts"]), t_max, t_min,
        stats["imbalance_max_min"] or 0.0, stats["gather_mb"], t_gather,
    )
    return _to_table(flat_names, matrix), merged, stats
