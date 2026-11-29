"""Logging setup and run recording (stage timings, memory, environment).

Every CLI command creates a :class:`RunRecorder`. Each pipeline stage is
wrapped in ``recorder.stage(name)``, which measures:

* ``wall_s``      - elapsed wall-clock time (``time.perf_counter``)
* ``cpu_s``       - CPU time of *this* process (``time.process_time``); work done
                    in child processes/threads of native libraries is only partly
                    visible here - use tools/monitoring for whole-system CPU.
* ``rss_mb``      - resident memory at the end of the stage
* ``peak_rss_mb`` - process peak resident memory so far (monotonic)

plus any metrics the stage adds (e.g. ``n_images``, ``images_per_s``).
The record is written to ``results/runs/<run_id>/run.json`` and is the input of
the HPC benchmarking/analysis tools in ``tools/``. It also carries the command line,
the profiler label and the dataset selection (``--default``/``--augmented``/``--img``).
The CLI then writes ``summary.md`` next to it and updates ``final/RESULTS.md``
(:mod:`cricket_detector.reporting`).
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import psutil

from cricket_detector import __version__

LOGGER_NAME = "cricket_detector"
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"

_TRACKED_PACKAGES = (
    "numpy", "pandas", "scikit-learn", "scikit-image", "opencv-python-headless",
    "opencv-python", "imbalanced-learn", "joblib", "threadpoolctl", "scipy",
    "scikit-learn-intelex", "dal",  # optional: Intel oneDAL SVC (training.models.svc.engine, B5)
)
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Configure the package logger (console + optional file)."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level.upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
    logger.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(file_handler)


def add_log_file(log_file: Path) -> None:
    """Attach an extra file handler (used once the run directory is known)."""
    logger = logging.getLogger(LOGGER_NAME)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    logger.addHandler(handler)


def _mb(n_bytes: float) -> float:
    return round(n_bytes / (1024 * 1024), 1)


def peak_rss_mb() -> float:
    """Peak resident set size of this process (MB)."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)  # Windows
    if peak is None:
        try:
            import resource  # POSIX only

            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = maxrss if sys.platform == "darwin" else maxrss * 1024
        except ImportError:  # pragma: no cover
            peak = info.rss
    return _mb(peak)


def environment_snapshot() -> dict[str, Any]:
    """Hardware/software facts needed to interpret benchmark numbers."""
    packages = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    try:
        from threadpoolctl import threadpool_info

        pools = [
            {k: p.get(k) for k in ("internal_api", "num_threads", "version")}
            for p in threadpool_info()
        ]
    except Exception:  # noqa: BLE001 - informational only
        pools = []
    freq = psutil.cpu_freq()
    return {
        "package_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_max_mhz": round(freq.max, 0) if freq else None,
        "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "thread_env": {k: os.environ.get(k) for k in _THREAD_ENV_VARS if os.environ.get(k)},
        "threadpools": pools,
        "packages": packages,
        "git_commit": _git_commit(),
    }


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
            cwd=Path(__file__).resolve().parent,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class RunRecorder:
    """Collects stage measurements of one CLI invocation and writes ``run.json``."""

    def __init__(
        self,
        command: str,
        runs_dir: Path,
        config_snapshot: dict[str, Any] | None = None,
        enabled: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}-{command}-{uuid.uuid4().hex[:6]}"
        self.command = command
        self.enabled = enabled
        self.run_dir = runs_dir / self.run_id
        self.stages: list[dict[str, Any]] = []
        self.metrics: dict[str, Any] = {}
        # cli, profiler, dataset, config_file, overrides: top-level keys of run.json
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.record: dict[str, Any] | None = None  # the payload written by finalize()
        self._config = config_snapshot or {}
        self._started_utc = datetime.now(UTC).isoformat(timespec="seconds")
        self._t0 = time.perf_counter()
        self._process = psutil.Process()

    @contextmanager
    def stage(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        """Measure a stage. The yielded dict can be filled with extra metrics."""
        record: dict[str, Any] = {"name": name, **attributes}
        logger = logging.getLogger(LOGGER_NAME)
        logger.info("Stage %s: started", name)
        wall0, cpu0 = time.perf_counter(), time.process_time()
        status = "success"
        try:
            yield record
        except BaseException:
            status = "failed"
            raise
        finally:
            record["status"] = status
            record["wall_s"] = round(time.perf_counter() - wall0, 4)
            record["cpu_s"] = round(time.process_time() - cpu0, 4)
            record["rss_mb"] = _mb(self._process.memory_info().rss)
            record["peak_rss_mb"] = peak_rss_mb()
            self.stages.append(record)
            logger.info("Stage %s: %s in %.2f s", name, status, record["wall_s"])

    def finalize(self, status: str, error: str | None = None) -> Path | None:
        """Write ``run.json``; returns its path (``None`` when recording is disabled)."""
        if not self.enabled:
            return None
        payload = {
            "run_id": self.run_id,
            "command": self.command,
            "argv": sys.argv,
            **self.metadata,
            "status": status,
            "error": error,
            "started_utc": self._started_utc,
            "total_wall_s": round(time.perf_counter() - self._t0, 4),
            "peak_rss_mb": peak_rss_mb(),
            "stages": self.stages,
            "metrics": self.metrics,
            "environment": environment_snapshot(),
            "config": self._config,
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "run.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        self.record = json.loads(json.dumps(payload, default=str))  # JSON-normalised copy
        return path
