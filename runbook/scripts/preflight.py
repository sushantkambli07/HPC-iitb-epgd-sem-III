#!/usr/bin/env python3
"""Benchmark pre-flight: is this machine in a fit state to produce numbers you will compare?

Checks the power source, free RAM, background CPU load, thread environment
variables and heavy background applications. It changes nothing; it prints
PASS / WARN / INFO per item.

A WARN does not stop you from running the pipeline (a functional rerun is fine),
but numbers measured under a WARN should not be compared with other runs or go
into the report. See runbook/04_measure_baseline.md.

Usage (from the repository root, venv active):
    python runbook/scripts/preflight.py            # before a benchmark
    python runbook/scripts/preflight.py --strict   # exit 1 on any WARN (for scripts)
"""

from __future__ import annotations

import argparse
import collections
import os
import platform
import subprocess
import sys

import psutil

# Applications that commonly hold GBs of RAM or wake the CPU while a benchmark runs.
HEAVY_APPS = {
    "idea64.exe": "IntelliJ / PyCharm",
    "pycharm64.exe": "PyCharm",
    "code.exe": "VS Code",
    "chrome.exe": "Chrome",
    "msedge.exe": "Edge",
    "firefox.exe": "Firefox",
    "teams.exe": "Teams",
    "ms-teams.exe": "Teams",
    "zoom.exe": "Zoom",
    "excel.exe": "Excel",
    "winword.exe": "Word",
    "onedrive.exe": "OneDrive (file sync)",
}
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
MIN_FREE_GB = 5.0        # the full run peaks at ~3.2 GB RSS; leave headroom so nothing pages
MAX_BACKGROUND_CPU = 15.0  # % of all CPUs busy before we even start
HEAVY_APP_MIN_GB = 0.3   # only report apps holding at least this much RAM

results: list[tuple[str, str, str]] = []


def record(status: str, item: str, detail: str) -> None:
    results.append((status, item, detail))


def check_power() -> None:
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    if battery is None:
        record("PASS", "power", "no battery detected (desktop / server)")
    elif battery.power_plugged:
        record("PASS", "power", f"plugged in ({battery.percent:.0f} %)")
    else:
        record("WARN", "power", f"ON BATTERY ({battery.percent:.0f} %) - clocks are capped, plug in")


def check_power_plan() -> None:
    if platform.system() != "Windows":
        return
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True,
                             timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return
    if not out:
        return
    name = out.split("(", 1)[-1].rstrip(")") if "(" in out else out
    status = "WARN" if "saver" in name.lower() else "INFO"
    record(status, "power plan", f"{name} (also set Settings > Power mode = Best performance)")


def check_memory() -> None:
    vm = psutil.virtual_memory()
    free_gb = vm.available / 1024**3
    total_gb = vm.total / 1024**3
    detail = f"{free_gb:.1f} GB free of {total_gb:.1f} GB"
    if free_gb < MIN_FREE_GB:
        record("WARN", "free RAM", f"{detail} - below {MIN_FREE_GB:.0f} GB, the run may page to disk")
    else:
        record("PASS", "free RAM", detail)


def check_cpu_load(sample_s: float) -> None:
    load = psutil.cpu_percent(interval=sample_s)
    detail = f"{load:.0f} % busy over {sample_s:.0f} s (run this before starting the pipeline)"
    if load > MAX_BACKGROUND_CPU:
        record("WARN", "background CPU", f"{detail} - close other programs")
    else:
        record("PASS", "background CPU", detail)


def check_heavy_apps() -> None:
    rss = collections.Counter()
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info["name"] or "").lower()
            if name in HEAVY_APPS and proc.info["memory_info"] is not None:
                rss[name] += proc.info["memory_info"].rss
        except (psutil.Error, KeyError):
            continue
    heavy = [(HEAVY_APPS[n], b / 1024**3) for n, b in rss.most_common()
             if b / 1024**3 >= HEAVY_APP_MIN_GB]
    if heavy:
        listing = ", ".join(f"{label} {gb:.1f} GB" for label, gb in heavy)
        record("WARN", "background apps", f"{listing} - close them for benchmark runs")
    else:
        record("PASS", "background apps", "no heavy IDE / browser / meeting apps found")


def check_thread_env() -> None:
    set_vars = {k: os.environ[k] for k in THREAD_VARS if os.environ.get(k)}
    if set_vars:
        record("INFO", "thread env vars", f"{set_vars} - fine if this is the variable under test")
    else:
        record("INFO", "thread env vars", "unset (libraries use all cores) - record this in the report")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strict", action="store_true", help="exit 1 if any check WARNs")
    parser.add_argument("--sample", type=float, default=3.0, help="seconds to sample CPU load")
    args = parser.parse_args()

    check_power()
    check_power_plan()
    check_memory()
    check_cpu_load(args.sample)
    check_heavy_apps()
    check_thread_env()

    width = max(len(item) for _, item, _ in results)
    for status, item, detail in results:
        print(f"[{status:4}] {item:<{width}}  {detail}")
    warns = sum(1 for s, _, _ in results if s == "WARN")
    if warns:
        print(f"\n{warns} WARN: fine for a functional rerun, NOT for numbers you will compare.")
    else:
        print("\nMachine is in benchmark condition.")
    return 1 if (args.strict and warns) else 0


if __name__ == "__main__":
    sys.exit(main())
