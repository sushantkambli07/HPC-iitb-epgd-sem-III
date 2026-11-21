#!/usr/bin/env python3
"""Collect hardware / software specifications for the project report.

The submission guidelines require a "Hardware Specifications" section and say
results are judged *relative to each group's hardware*. Run this on every
machine that produces reported numbers and paste the Markdown table into the
report.

Usage:
    python tools/system/collect_system_info.py                 # -> results/system/
    python tools/system/collect_system_info.py --out results/system/laptop_m1

Outputs: system_info.json (machine-readable) and system_info.md (report table).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _run(cmd: list[str], timeout: int = 15) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return platform.processor()


def gpus() -> list[str]:
    names: list[str] = []
    if shutil.which("nvidia-smi"):
        names += [n for n in _run(["nvidia-smi", "--query-gpu=name,memory.total",
                                   "--format=csv,noheader"]).splitlines() if n]
    if sys.platform == "win32":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_VideoController).Name"])
        names += [n.strip() for n in out.splitlines() if n.strip() and n.strip() not in names]
    elif sys.platform.startswith("linux") and shutil.which("lspci"):
        names += [line.split(": ", 1)[-1] for line in _run(["lspci"]).splitlines()
                  if "VGA" in line or "3D controller" in line]
    return names or ["none detected"]


def cache_info() -> str:
    if sys.platform.startswith("linux") and shutil.which("lscpu"):
        return "; ".join(line.strip() for line in _run(["lscpu"]).splitlines()
                         if "cache" in line.lower())
    if sys.platform == "win32":
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Processor | Select-Object L2CacheSize,L3CacheSize "
                    "| ConvertTo-Json"])
        try:
            data = json.loads(out)
            return f"L2 {data.get('L2CacheSize')} KB, L3 {data.get('L3CacheSize')} KB"
        except (json.JSONDecodeError, AttributeError):
            return ""
    return ""


def power_plan() -> str:
    if sys.platform == "win32":
        return _run(["powercfg", "/getactivescheme"])
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return governor.read_text().strip() if governor.exists() else ""


def package_versions() -> dict[str, str]:
    from importlib import metadata

    names = ("numpy", "pandas", "scipy", "scikit-learn", "scikit-image", "opencv-python-headless",
             "imbalanced-learn", "joblib", "threadpoolctl", "mpi4py", "py-spy", "line_profiler",
             "cricket-detector")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def blas_info() -> list[dict]:
    try:
        import numpy  # noqa: F401  - threadpoolctl only sees libraries that are loaded
        from threadpoolctl import threadpool_info

        return [{k: p.get(k) for k in ("internal_api", "num_threads", "version", "architecture")}
                for p in threadpool_info()]
    except Exception:  # noqa: BLE001
        return []


def collect() -> dict:
    freq = psutil.cpu_freq()
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path.cwd()))
    return {
        "collected_at": datetime.now().isoformat(timespec="seconds"),
        # Stable, anonymous machine id (lets you tell machines apart without publishing names)
        "machine_id": hashlib.sha256(platform.node().encode()).hexdigest()[:10],
        "os": platform.platform(),
        "cpu_model": cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "cpu_base_or_max_mhz": round(freq.max, 0) if freq else None,
        "cpu_current_mhz": round(freq.current, 0) if freq else None,
        "cache": cache_info(),
        "ram_total_gb": round(mem.total / 1024**3, 1),
        "ram_available_gb": round(mem.available / 1024**3, 1),
        "disk_free_gb": round(disk.free / 1024**3, 1),
        "gpus": gpus(),
        "power_plan": power_plan(),
        "on_battery": (lambda b: None if b is None else not b.power_plugged)(
            psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None),
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "blas_threadpools": blas_info(),
        "thread_env": {k: os.environ.get(k) for k in THREAD_VARS},
        "mpiexec": shutil.which("mpiexec") or shutil.which("mpirun"),
    }


def to_markdown(info: dict) -> str:
    rows = [
        ("Operating system", info["os"]),
        ("CPU model", info["cpu_model"]),
        ("Cores (physical / logical)", f"{info['physical_cores']} / {info['logical_cores']}"),
        ("Clock reported by OS (MHz)", f"{info['cpu_base_or_max_mhz']} (add turbo from spec sheet)"),
        ("Cache", info["cache"] or "n/a"),
        ("RAM (total)", f"{info['ram_total_gb']} GB"),
        ("GPU(s)", ", ".join(info["gpus"])),
        ("Power plan / governor", info["power_plan"] or "n/a"),
        ("On battery during collection", info["on_battery"]),
        ("Python", info["python"]),
        ("Key packages", ", ".join(f"{k} {v}" for k, v in info["packages"].items())),
        ("BLAS", ", ".join(f"{p['internal_api']} {p['version']} ({p['num_threads']} thr)"
                           for p in info["blas_threadpools"]) or "n/a"),
        ("MPI launcher", info["mpiexec"] or "not found"),
    ]
    lines = ["| Item | Value |", "|---|---|"]
    lines += [f"| {k} | {str(v).replace('|', '/')} |" for k, v in rows]
    lines.append("")
    lines.append("> Hybrid CPUs (e.g. Intel 12th/13th gen U/P series) mix Performance and "
                 "Efficient cores; add the P/E split from the vendor spec sheet manually.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/system"))
    args = parser.parse_args()
    info = collect()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "system_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (args.out / "system_info.md").write_text(to_markdown(info), encoding="utf-8")
    print(to_markdown(info))
    print(f"Written: {args.out / 'system_info.json'} and system_info.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
