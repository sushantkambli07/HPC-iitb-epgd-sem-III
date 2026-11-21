#!/usr/bin/env python3
"""Pre-flight check: is this machine ready to run the pipeline and the HPC tools?

Checks Python, packages, dataset + manifest, thread settings, profilers and MPI.
Prints PASS / WARN / FAIL per item and exits with 1 if anything FAILs.

Usage:
    python tools/system/check_environment.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

RESULTS: list[tuple[str, str, str]] = []


def record(status: str, item: str, detail: str = "") -> None:
    RESULTS.append((status, item, detail))


def check_python() -> None:
    v = sys.version_info
    if (3, 11) <= (v.major, v.minor) <= (3, 13):
        record("PASS", "Python", sys.version.split()[0])
    else:
        record("WARN", "Python", f"{sys.version.split()[0]} (tested on 3.11-3.13)")


def check_packages() -> None:
    required = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn",
                "skimage": "scikit-image", "cv2": "opencv", "imblearn": "imbalanced-learn",
                "yaml": "pyyaml", "psutil": "psutil", "threadpoolctl": "threadpoolctl",
                "cricket_detector": "cricket-detector (pip install -e .)"}
    for module, label in required.items():
        try:
            mod = importlib.import_module(module)
            record("PASS", f"package {label}", getattr(mod, "__version__", ""))
        except Exception as exc:  # noqa: BLE001
            record("FAIL", f"package {label}", str(exc))
    for module, label in {"line_profiler": "line_profiler", "snakeviz": "snakeviz"}.items():
        try:
            importlib.import_module(module)
            record("PASS", f"tool {label}")
        except ImportError:
            record("WARN", f"tool {label}", "pip install -r requirements-hpc.txt")


def check_data(config_path: Path) -> None:
    try:
        from cricket_detector.config import load_config
        from cricket_detector.data.annotations import load_annotations
        from cricket_detector.data.preparation import verify_manifest

        cfg = load_config(config_path)
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "config", str(exc))
        return
    record("PASS", "config", str(cfg.source_file))
    try:
        ann = load_annotations(cfg.paths.annotations)
        record("PASS", "annotations", f"{ann.n_images} labelled images")
    except Exception as exc:  # noqa: BLE001
        record("FAIL", "annotations", str(exc))
    problems = verify_manifest(cfg)
    if not problems:
        record("PASS", "dataset vs manifest", "data freeze intact")
    else:
        record("FAIL", "dataset vs manifest", f"{len(problems)} problem(s), e.g. {problems[0]}")
    free_gb = psutil.disk_usage(str(cfg.paths.root)).free / 1024**3
    record("PASS" if free_gb > 5 else "WARN", "disk free", f"{free_gb:.1f} GB (features ~1.3 GB/run)")


def check_resources() -> None:
    ram = psutil.virtual_memory().total / 1024**3
    record("PASS" if ram >= 8 else "WARN", "RAM", f"{ram:.1f} GB")
    record("PASS", "CPU cores", f"{psutil.cpu_count(logical=False)} physical / "
           f"{psutil.cpu_count()} logical")
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    if battery is not None and not battery.power_plugged:
        record("WARN", "power", "on battery - plug in before benchmarking (CPU throttles)")
    thread_env = {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                             "OPENBLAS_NUM_THREADS") if k in os.environ}
    record("PASS", "thread env vars", str(thread_env) if thread_env else
           "unset (libraries use all cores) - record this in the report")


def check_profilers() -> None:
    scripts = Path(sys.executable).parent
    found = shutil.which("py-spy") or next(
        (str(p) for p in (scripts / "py-spy.exe", scripts / "py-spy") if p.is_file()), None)
    record("PASS" if found else "WARN", "py-spy", found or "pip install -r requirements-hpc.txt")


def check_mpi() -> None:
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    if not launcher:
        record("WARN", "MPI launcher", "mpiexec not found - see tools/mpi/README.md")
    else:
        record("PASS", "MPI launcher", launcher)
    try:
        from mpi4py import MPI

        record("PASS", "mpi4py", MPI.Get_library_version().splitlines()[0][:80])
    except Exception as exc:  # noqa: BLE001
        reason = " ".join(str(exc).split())
        record("WARN", "mpi4py", f"{type(exc).__name__}: {reason}"[:110] + " (install MS-MPI)")
        return
    if launcher:
        script = Path(__file__).resolve().parents[1] / "mpi" / "mpi_hello.py"
        try:
            out = subprocess.run([launcher, "-n", "2", sys.executable, str(script), "--quick"],
                                 capture_output=True, text=True, timeout=60, check=False)
            ok = out.returncode == 0 and "size=2" in out.stdout
            record("PASS" if ok else "WARN", "mpiexec -n 2 smoke test",
                   "ok" if ok else (out.stderr or out.stdout)[-200:])
        except (OSError, subprocess.SubprocessError) as exc:
            record("WARN", "mpiexec -n 2 smoke test", str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--skip-mpi", action="store_true")
    args = parser.parse_args()
    check_python()
    check_packages()
    check_data(args.config)
    check_resources()
    check_profilers()
    if not args.skip_mpi:
        check_mpi()
    width = max(len(item) for _, item, _ in RESULTS)
    for status, item, detail in RESULTS:
        print(f"[{status:4}] {item:<{width}}  {detail}")
    failed = sum(1 for s, *_ in RESULTS if s == "FAIL")
    print(f"\n{len(RESULTS)} checks, {failed} FAIL, "
          f"{sum(1 for s, *_ in RESULTS if s == 'WARN')} WARN")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
