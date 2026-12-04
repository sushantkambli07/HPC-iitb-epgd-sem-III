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

Step log (docs/hpc/PROFILING_PLAN.md section 10.2): when a stage ends, one row is appended to

* ``results/runs/<run_id>/steps.csv``  - this run only, written as the run goes (an
  interrupted run keeps every finished stage);
* ``results/timings/step_log.csv``     - the history of every run, for charts and for
  lining up uProf / PCM / monitor samples with stages (``started_epoch`` / ``ended_epoch``).

Neither file changes any pipeline result.
"""

from __future__ import annotations

import csv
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

from cricket_detector import __version__, progress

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


def attach_status_line(line: progress.StatusLine) -> None:
    """Route console log lines through ``line`` so they print above the live status line."""
    for handler in logging.getLogger(LOGGER_NAME).handlers:
        if type(handler) is logging.StreamHandler and handler.stream is line.stream:
            handler.setStream(line)  # type: ignore[arg-type]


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
        *,
        workload: str = "",
        overrides: tuple[str, ...] | list[str] = (),
        timings_file: Path | None = None,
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
        self._t0_epoch = time.time()
        self._process = psutil.Process()
        self.workload = workload
        self.overrides = " ".join(overrides or self.metadata.get("overrides", ()))
        self.git_commit = _git_commit() if enabled else None
        # One history for all workloads, even when paths.results is redirected per workload.
        self.timings_file = timings_file or runs_dir.parent / "timings" / "step_log.csv"

    @contextmanager
    def stage(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        """Measure a stage. The yielded dict can be filled with extra metrics."""
        record: dict[str, Any] = {"name": name, **attributes}
        logger = logging.getLogger(LOGGER_NAME)
        logger.info("Stage %s: started", name)
        progress.stage_enter(name)  # live status line (no-op unless the CLI enabled it)
        started = time.time()
        wall0, cpu0 = time.perf_counter(), time.process_time()
        status = "success"
        try:
            yield record
        except BaseException:
            status = "failed"
            raise
        finally:
            progress.stage_exit(name)
            record["status"] = status
            record["wall_s"] = round(time.perf_counter() - wall0, 4)
            record["cpu_s"] = round(time.process_time() - cpu0, 4)
            record["rss_mb"] = _mb(self._process.memory_info().rss)
            record["peak_rss_mb"] = peak_rss_mb()
            record["started_at"] = _iso(started)
            record["ended_at"] = _iso(started + record["wall_s"])
            self.stages.append(record)
            logger.info("Stage %s: %s in %.2f s", name, status, record["wall_s"])
            self._log_step(record, started)

    def _log_step(self, record: dict[str, Any], started: float) -> None:
        """Append one row to ``steps.csv`` and ``results/timings/step_log.csv``."""
        _log_step_impl(self, record, started)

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
        self._log_step({"name": "TOTAL", "status": status, "wall_s": payload["total_wall_s"],
                        "cpu_s": round(time.process_time(), 4),
                        "rss_mb": _mb(self._process.memory_info().rss),
                        "peak_rss_mb": payload["peak_rss_mb"]}, self._t0_epoch)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "run.json"
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        self.record = json.loads(json.dumps(payload, default=str))  # JSON-normalised copy
        return path


# ---------------------------------------------------------------------------- step log
STEP_LOG_COLUMNS = (
    "run_id", "command", "workload", "git_commit", "overrides", "stage", "status",
    "started_at", "ended_at", "started_epoch", "ended_epoch", "wall_s", "cpu_s", "cpu_util",
    "rss_mb", "peak_rss_mb", "n_items", "items_per_s",
)
_ITEM_KEYS = ("n_images", "images", "rows", "tiles", "rows_out")


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).isoformat(timespec="milliseconds")


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=STEP_LOG_COLUMNS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def _step_row(recorder: RunRecorder, record: dict[str, Any], started: float) -> dict[str, Any]:
    wall = float(record.get("wall_s") or 0.0)
    cpu = float(record.get("cpu_s") or 0.0)
    n_items = next((record[k] for k in _ITEM_KEYS if isinstance(record.get(k), int | float)), None)
    rate = record.get("images_per_s")
    if rate is None and n_items and wall > 0:
        rate = round(n_items / wall, 4)
    return {
        "run_id": recorder.run_id, "command": recorder.command, "workload": recorder.workload,
        "git_commit": recorder.git_commit, "overrides": recorder.overrides,
        "stage": record["name"], "status": record.get("status"),
        "started_at": _iso(started), "ended_at": _iso(started + wall),
        "started_epoch": round(started, 3), "ended_epoch": round(started + wall, 3),
        "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
        "cpu_util": round(cpu / wall, 3) if wall > 0 else None,
        "rss_mb": record.get("rss_mb"), "peak_rss_mb": record.get("peak_rss_mb"),
        "n_items": n_items, "items_per_s": rate,
    }


def _log_step_impl(recorder: RunRecorder, record: dict[str, Any], started: float) -> None:
    if not recorder.enabled:
        return
    row = _step_row(recorder, record, started)
    try:
        _append_csv(recorder.run_dir / "steps.csv", row)
        _append_csv(recorder.timings_file, row)
    except OSError as exc:  # never let bookkeeping break a run
        logging.getLogger(LOGGER_NAME).warning("Could not write step log: %s", exc)

