"""Shared-memory parallel feature extraction on one node (Phase 2: P1, P2, P3 + S5).

Python cannot use OpenMP pragmas directly, so every OpenMP idea used here is mapped to
its Python equivalent [OMP]. The mapping is the core of the Phase 2 explanation:

==============================  =========================================================
OpenMP construct                What this module does
==============================  =========================================================
``#pragma omp parallel for``    a ``multiprocessing`` pool maps ``extract_image_features``
                                over the images (P1). Processes, not threads: 26 % of
                                the cycles are in the Python interpreter (uProf), which
                                holds the GIL
``schedule(static)``            :func:`make_tasks` cuts the images into p contiguous
                                blocks, one per worker
``schedule(dynamic, c)``        tasks of ``c`` images; an idle worker pulls the next one
``schedule(guided, c)``         decreasing task sizes: ceil(remaining / p), at least ``c``
``shared(A)``                   P2: one ``multiprocessing.shared_memory`` matrix that every
                                worker writes its rows into, in place
``private(tmp)``                automatic: each process has its own memory (scratch arrays)
``num_threads`` / nested        P3: each worker limits OpenCV and BLAS to
                                ``inner_threads`` (default 1), so 6 workers x 24 library
                                threads do not oversubscribe 12 hardware threads
thread-team start-up cost       S5: the pool is created **once** (train and test reuse
                                it). Its start-up time is measured as ``extract.pool_start``
                                (the c(p) term of "Amdahl with overhead" [PERF])
==============================  =========================================================

Correctness: every result is tagged with its image index and written to row
``index * 64``, so the matrix is in the same order as the serial loop for any worker
count and any schedule. That is a deterministic reduction, tested in tests/test_hpc.py.
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from multiprocessing import shared_memory
from pathlib import Path
from threading import BrokenBarrierError
from typing import Any

import numpy as np

from cricket_detector import progress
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

#: Environment variables read by the native thread pools when they start (P3).
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS")

#: Modules a worker should NOT have loaded (S5). Reported per worker in run.json.
HEAVY_MODULES = ("pandas", "sklearn", "matplotlib", "imblearn", "seaborn")


def resolve_workers(workers: int | None) -> int:
    """``None`` or ``-1`` -> physical cores (p = 6 here: SMT adds little, prediction 1 in §4)."""
    if workers is None or workers == -1:
        try:
            import psutil

            return psutil.cpu_count(logical=False) or os.cpu_count() or 1
        except ImportError:  # pragma: no cover
            return os.cpu_count() or 1
    return max(1, int(workers))


# =========================================================================== scheduling
def make_tasks(n_items: int, workers: int, schedule: str, chunksize: int = 1) -> list[range]:
    """Split ``range(n_items)`` into tasks like OpenMP's ``schedule`` clause.

    * ``static``: p contiguous blocks of ceil(n/p). Lowest overhead, but the slowest worker
      decides the finish time (stragglers; slower Zen 5c cores) [PERF].
    * ``dynamic``: tasks of ``chunksize`` images, handed to whichever worker is idle.
      Balances heterogeneous cores and uneven image costs; costs one message per task.
    * ``guided``: big tasks first, smaller towards the end. Size ceil(remaining / p), never
      below ``chunksize``. Few messages early, fine-grained balancing at the end.
    """
    if n_items <= 0:
        return []
    if schedule == "static":
        size = math.ceil(n_items / workers)
        return [range(s, min(s + size, n_items)) for s in range(0, n_items, size)]
    if schedule == "dynamic":
        return [range(s, min(s + chunksize, n_items)) for s in range(0, n_items, chunksize)]
    if schedule == "guided":
        tasks, start = [], 0
        while start < n_items:
            size = max(chunksize, math.ceil((n_items - start) / workers))
            tasks.append(range(start, min(start + size, n_items)))
            start += size
        return tasks
    raise ValueError(f"unknown schedule {schedule!r}")


# =========================================================================== worker side
# Per-process state. Every worker is a separate process, so this is "private" data.
_WORKER: dict[str, Any] = {"shm": None, "shm_name": None, "view": None}


def _init_worker(inner_threads: int | None, barrier: Any) -> None:
    """Pool initializer: runs once in every worker process (P3 + S5 measurement)."""
    _WORKER["barrier"] = barrier
    if inner_threads is not None:
        # [HPC P3] Avoid nested oversubscription [OMP nested parallelism]. Without this,
        # every worker starts OpenCV (12 threads) and OpenBLAS (12 threads) pools: with 6
        # workers that is ~150 threads competing for 12 hardware threads (173 were seen in
        # the `quick` profile). The env vars set by the parent already keep BLAS at 1
        # thread from start-up; threadpoolctl covers libraries that ignore them.
        import cv2

        cv2.setNumThreads(inner_threads)
        try:
            from threadpoolctl import threadpool_limits

            _WORKER["limits"] = threadpool_limits(limits=inner_threads)  # keep a reference
        except ImportError:  # pragma: no cover
            pass
    _WORKER["ready_wall"] = time.time()


def _ping(_: int) -> dict[str, Any]:
    """Start-up probe: blocks until *all* workers are up, so each worker answers once."""
    barrier = _WORKER.get("barrier")
    if barrier is not None:
        try:
            barrier.wait(timeout=120)
        except BrokenBarrierError:  # pragma: no cover - a worker died during start-up
            pass
    import cv2

    return {
        "pid": os.getpid(),
        "ready_wall": _WORKER.get("ready_wall"),
        "heavy_modules_loaded": [m for m in HEAVY_MODULES if m in sys.modules],
        "cv2_threads": cv2.getNumThreads(),
    }


def _attach(name: str, shape: tuple[int, int], dtype: str) -> np.ndarray:
    """Map the parent's shared matrix into this worker (once per extraction call)."""
    if _WORKER["shm_name"] != name:
        _detach()
        try:  # Python >= 3.13: the parent owns the block, so do not track it here
            shm = shared_memory.SharedMemory(name=name, track=False)
        except TypeError:  # pragma: no cover - Python 3.11/3.12
            shm = shared_memory.SharedMemory(name=name)
        _WORKER.update(shm=shm, shm_name=name,
                       view=np.ndarray(shape, dtype=dtype, buffer=shm.buf))
    return _WORKER["view"]


def _detach() -> None:
    _WORKER["view"] = None  # drop the NumPy view first, or close() raises BufferError
    if _WORKER["shm"] is not None:
        _WORKER["shm"].close()
    _WORKER.update(shm=None, shm_name=None)


def _run_task(task: tuple) -> tuple[int, float, list[tuple]]:
    """Extract one task (a chunk of images). Returns (pid, busy seconds, per-image results)."""
    shm_name, shape, dtype, options, items = task
    view = _attach(shm_name, shape, dtype) if shm_name else None
    results: list[tuple] = []
    t0 = time.perf_counter()
    for index, path in items:
        try:
            features = extract_image_features(Path(path), options)
        except ImageReadError as exc:
            results.append((index, False, str(exc), None))
            continue
        if view is not None:
            # [HPC P2] shared output: write the 64 rows straight into the parent's matrix.
            # Rows of different images never overlap, so no lock is needed (no race).
            view[index * TILES_PER_IMAGE:(index + 1) * TILES_PER_IMAGE] = features
            results.append((index, True, None, None))
        else:
            # P1 without P2: the 1.68 MB block is pickled and sent back through a pipe.
            results.append((index, True, None, features.astype(dtype, copy=False)))
    return os.getpid(), time.perf_counter() - t0, results


# =========================================================================== parent side
class ProcessPoolExtractor:
    """A persistent process pool for feature extraction (use as a context manager)."""

    def __init__(self, *, workers: int | None = None, schedule: str = "dynamic",
                 chunksize: int = 1, shared_memory: bool = True,
                 inner_threads: int | None = 1, options: FeatureOptions | None = None,
                 progress_every: int = 10) -> None:
        self.workers = resolve_workers(workers)
        self.schedule = schedule
        self.chunksize = chunksize
        self.shared_memory = shared_memory
        self.inner_threads = inner_threads
        self.options = options or FeatureOptions()
        self.progress_every = progress_every
        self.pool: Any = None
        self.startup: dict[str, Any] = {}

    # ------------------------------------------------------------------ pool lifetime
    def __enter__(self) -> ProcessPoolExtractor:
        # Windows has no fork(): every worker is a fresh interpreter ("spawn"). We use
        # spawn on every OS so the measured start-up cost is the same everywhere.
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(self.workers)
        saved = {k: os.environ.get(k) for k in THREAD_ENV_VARS}
        t0 = time.perf_counter()
        try:
            if self.inner_threads is not None:  # [P3] children inherit these at spawn
                for key in THREAD_ENV_VARS:
                    os.environ[key] = str(self.inner_threads)
            self.pool = ctx.Pool(self.workers, initializer=_init_worker,
                                 initargs=(self.inner_threads, barrier))
        finally:
            for key, value in saved.items():  # the parent keeps its own thread settings
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        # One ping per worker: each blocks on the barrier, so the call returns when the
        # LAST worker has finished its imports. That is the fixed overhead c(p) [S5].
        pings = self.pool.map(_ping, range(self.workers), chunksize=1)
        self.startup = {
            "workers": self.workers,
            "pool_start_s": round(time.perf_counter() - t0, 3),
            "distinct_worker_pids": len({p["pid"] for p in pings}),
            "worker_heavy_modules": sorted({m for p in pings for m in p["heavy_modules_loaded"]}),
            "worker_cv2_threads": sorted({p["cv2_threads"] for p in pings}),
        }
        logger.info("Process pool: %d workers ready in %.2f s (schedule=%s, chunksize=%d, "
                    "shared_memory=%s, inner_threads=%s)", self.workers,
                    self.startup["pool_start_s"], self.schedule, self.chunksize,
                    self.shared_memory, self.inner_threads)
        return self

    def __exit__(self, exc_type, *_: Any) -> None:
        if self.pool is None:
            return
        if exc_type is None:
            self.pool.close()
        else:
            self.pool.terminate()
        self.pool.join()
        self.pool = None

    # ------------------------------------------------------------------ one dataset
    def extract(self, image_paths: Sequence[Path], dtype: str = "float64") -> ExtractedFeatures:
        """Extract all images in parallel. The rows come back in input order."""
        if self.pool is None:
            raise RuntimeError("use ProcessPoolExtractor as a context manager")
        n = len(image_paths)
        shape = (n * TILES_PER_IMAGE, N_FEATURES)
        report = ExtractionReport(n_images_requested=n)
        shm = None
        view = None
        if self.shared_memory and n:
            # [HPC P2] one shared matrix for the whole split (549 MB float64 for 326 images,
            # half that in float32). The workers fill it; the parent never stacks blocks.
            nbytes = shape[0] * shape[1] * np.dtype(dtype).itemsize
            shm = shared_memory.SharedMemory(create=True, size=nbytes)
            view = np.ndarray(shape, dtype=dtype, buffer=shm.buf)

        tasks = [(shm.name if shm else None, shape, dtype, self.options,
                  [(i, str(image_paths[i])) for i in chunk])
                 for chunk in make_tasks(n, self.workers, self.schedule, self.chunksize)]
        ok = np.zeros(n, dtype=bool)
        blocks: dict[int, np.ndarray] = {}
        busy: dict[str, float] = defaultdict(float)
        done = 0
        start = time.perf_counter()
        try:
            # imap_unordered + chunksize=1: an idle worker takes the next task from the
            # queue. That gives dynamic scheduling. "static" uses p tasks, one per worker.
            for pid, busy_s, results in self.pool.imap_unordered(_run_task, tasks, chunksize=1):
                busy[str(pid)] += busy_s
                for index, success, error, block in results:
                    done += 1
                    if not success:
                        logger.warning("Skipping image: %s", error)
                        report.failed_images.append(image_paths[index].name)
                        continue
                    ok[index] = True
                    if block is not None:
                        blocks[index] = block
                progress.update(done, n, "images")  # live status line (main process only)
                if self.progress_every and (done % self.progress_every < len(results)
                                            or done == n):
                    elapsed = time.perf_counter() - start
                    logger.info("Extracted %d/%d images (%.2f img/s, %d workers)", done, n,
                                done / elapsed, self.workers)
            report.wall_seconds = time.perf_counter() - start

            if view is not None:
                keep = np.repeat(ok, TILES_PER_IMAGE)
                # One memcpy out of the shared block (~0.1 s for 549 MB) replaces the
                # baseline's pickle -> unpickle -> vstack of 326 separate blocks.
                matrix = view.copy() if keep.all() else view[keep]
            else:
                matrix = (np.vstack([blocks[i] for i in range(n) if ok[i]]) if ok.any()
                          else np.empty((0, N_FEATURES), dtype=dtype))
        finally:
            view = None
            if shm is not None:
                shm.close()
                shm.unlink()

        report.n_images_ok = int(ok.sum())
        report.worker_busy_s = dict(busy)
        report.extra = {"backend": "process", "workers": self.workers,
                        "schedule": self.schedule, "chunksize": self.chunksize,
                        "n_tasks": len(tasks), "shared_memory": self.shared_memory,
                        "inner_threads": self.inner_threads}
        names = [image_paths[i].name for i in range(n) if ok[i]]
        return ExtractedFeatures(names, matrix, report)
