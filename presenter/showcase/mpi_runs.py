"""MPI on Docker: the project's pipeline run on four containers (results/mpi_docker/), read and summarised.

Sources, all written by ``docker/mpi/run_pipeline_mpi.sh`` / ``run_mpi_all.bat`` and ``tools/mpi/``:

* ``results/mpi_docker/runs/<run id>/run.json``   the pipeline's own run record (stages, per-rank MPI numbers)
* ``results/mpi_docker/runs/<run id>/report_meta.json``   host and mpirun wall times, the docker stats file
* ``results/mpi_docker/docker_stats_<time>.csv``   one ``docker stats`` sample per container per second
* ``results/mpi_docker/runs/<run id>/profiles/rank<r>.prof``   cProfile of every rank (profiling runs only)

``results/`` is git-ignored, so a compact copy of the same numbers is committed as
``presenter/evidence/mpi_docker.json``. The app reads the live folder when it exists and the copy otherwise.
Refresh the copy after new runs (from ``presenter/``)::

    ..\\.venv\\Scripts\\python.exe -m showcase.mpi_runs
"""

from __future__ import annotations

import csv
import json
import pstats
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import streamlit as st

from . import paths

RESULTS_DIR = paths.RESULTS / "mpi_docker"
SNAPSHOT = paths.APP_DIR / "evidence" / "mpi_docker.json"
IST = timezone(timedelta(hours=5, minutes=30))

MODE_LABEL = {"serial": "Serial (1 process)", "mpi": "MPI, 4 ranks", "mpi_cprofile": "MPI, 4 ranks + cProfile"}
_UNITS = {"b": 1, "kb": 1e3, "kib": 1024, "mb": 1e6, "mib": 1024**2, "gb": 1e9, "gib": 1024**3}
_MIB = 1024**2


# --------------------------------------------------------------------------------------------------------------
# Reading the files
# --------------------------------------------------------------------------------------------------------------


def _bytes(text: str) -> float:
    m = re.match(r"\s*([\d.]+)\s*([a-zA-Z]+)", text or "")
    return float(m.group(1)) * _UNITS.get(m.group(2).lower(), 1) if m else 0.0


def _stats(path: Path) -> dict | None:
    """docker stats CSV -> per container: time series (time, CPU %, memory MiB) and the run's summary, computed the
    same way as tools/mpi/summarize_mpi_run.py (CPU % of one core; 'mean busy' = mean of the samples above 1 %;
    network and disk = change during the run)."""
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        return stats_from_rows(list(csv.DictReader(f)))


def stats_from_rows(rows_in: list[dict]) -> dict | None:
    """The same summary as :func:`_stats`, from rows already in memory (the live MPI page samples them itself)."""
    per: dict[str, list[dict]] = {}
    for row in rows_in:
        name = (row.get("name") or "").strip()
        if name:
            per.setdefault(name, []).append(row)
    if not per:
        return None
    out = {}
    for name in sorted(per):
        rows = per[name]
        short = re.sub(r"^.*-(node\d+)-\d+$", r"\1", name)
        cpu = [float(r["cpu_pct"].strip().rstrip("%") or 0) for r in rows]
        mem = [_bytes(r["mem_usage"].split("/")[0]) / _MIB for r in rows]
        limit = _bytes(rows[-1]["mem_usage"].split("/")[1]) / _MIB if "/" in rows[-1]["mem_usage"] else None
        net0, net1 = rows[0]["net_io"].split("/"), rows[-1]["net_io"].split("/")
        blk0, blk1 = rows[0]["block_io"].split("/"), rows[-1]["block_io"].split("/")
        busy = [c for c in cpu if c > 1.0]
        out[short] = {
            "series": [[r["time"], round(c, 2), round(m, 1)] for r, c, m in zip(rows, cpu, mem)],
            "samples": len(rows), "peak_cpu": max(cpu), "mean_busy_cpu": sum(busy) / len(busy) if busy else 0.0,
            "peak_mem_mib": max(mem), "limit_mib": limit,
            "net_rx_mib": (_bytes(net1[0]) - _bytes(net0[0])) / _MIB,
            "net_tx_mib": (_bytes(net1[1]) - _bytes(net0[1])) / _MIB,
            "disk_read_mib": (_bytes(blk1[0]) - _bytes(blk0[0])) / _MIB,
            "disk_write_mib": (_bytes(blk1[1]) - _bytes(blk0[1])) / _MIB,
        }
    return out


def _hotspots(folder: Path, top: int = 15) -> dict | None:
    """cProfile of every rank: the ``top`` functions by own time."""
    profs = sorted(folder.glob("rank*.prof"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    if not profs:
        return None
    out = {}
    for prof in profs:
        stats = pstats.Stats(str(prof))
        rows = []
        for (file, line, func), (_cc, nc, tt, ct, _callers) in sorted(
                stats.stats.items(), key=lambda kv: kv[1][2], reverse=True)[:top]:
            rows.append([f"{Path(file).name}:{line} {func}", nc, round(tt, 3), round(ct, 3)])
        out[prof.stem] = {"total_s": round(stats.total_tt, 3), "rows": rows}
    return out


def _mode(run: dict) -> str:
    if (run.get("config", {}).get("features", {}).get("distributed") or "none") == "none":
        return "serial"
    argv0 = (run.get("argv") or [""])[0]
    return "mpi_cprofile" if argv0.endswith("profile_rank.py") else "mpi"


def build() -> dict:
    """Every run under results/mpi_docker/runs/, oldest first, in the form the page uses."""
    runs = []
    for run_json in sorted((RESULTS_DIR / "runs").glob("*/run.json")):
        r = json.loads(run_json.read_text(encoding="utf-8"))
        meta_path = run_json.parent / "report_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        cfg, ds, env = r.get("config", {}), r.get("dataset") or {}, r.get("environment") or {}
        mpi_stage = next((s for s in r.get("stages", []) if s.get("mpi_ranks")), {})
        stats_csv = meta.get("stats_csv")
        runs.append({
            "run_id": r["run_id"], "started_utc": r.get("started_utc"), "status": r.get("status"),
            "error": r.get("error"), "mode": _mode(r), "ranks": mpi_stage.get("mpi_ranks") or 1,
            "hosts": mpi_stage.get("mpi_hosts") or ["node1"],
            "train_images": cfg.get("paths", {}).get("train_images", "").replace("/work/", ""),
            "dataset": ds.get("name"), "n_train": ds.get("n_train"), "n_test": ds.get("n_test"),
            "available_train": ds.get("available_train"),
            "backend": cfg.get("features", {}).get("backend"), "dtype": cfg.get("storage", {}).get("dtype"),
            "total_wall_s": r.get("total_wall_s"), "peak_rss_mb": r.get("peak_rss_mb"),
            "host_wall_s": meta.get("host_wall_s"), "mpirun_wall_s": meta.get("mpirun_wall_s"),
            "stats_csv": stats_csv, "cli": r.get("cli"),
            "stages": r.get("stages", []),
            "environment": {k: env.get(k) for k in ("python", "platform", "cpu_physical_cores", "cpu_logical_cores",
                                                    "ram_total_gb", "thread_env")},
            "stats": _stats(RESULTS_DIR / stats_csv) if stats_csv else None,
            "hotspots": _hotspots(run_json.parent / "profiles"),
        })
    reports = sorted(p.name for p in RESULTS_DIR.glob("report_*.md"))
    return {"built": datetime.now(IST).strftime("%Y-%m-%d %H:%M"), "runs": runs, "reports": reports}


@st.cache_data(show_spinner=False)
def load() -> dict | None:
    """The live folder when present, else the committed copy; ``source`` says which."""
    if any((RESULTS_DIR / "runs").glob("*/run.json")):
        d = build()
        d["source"] = "results/mpi_docker"
        return d
    if SNAPSHOT.is_file():
        d = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        d["source"] = paths.rel(SNAPSHOT)
        return d
    return None


# --------------------------------------------------------------------------------------------------------------
# Derived numbers (the same formulas as tools/mpi/consolidated_report.py)
# --------------------------------------------------------------------------------------------------------------


def started_ist(run: dict) -> datetime:
    return datetime.fromisoformat(run["started_utc"]).astimezone(IST).replace(tzinfo=None)


def stage(run: dict, name: str) -> dict:
    return next((s for s in run.get("stages", []) if s.get("name") == name), {})


def per_rank(st_: dict) -> list[dict]:
    fields = st_.get("per_rank_fields", ["rank", "images", "seconds", "host"])
    return [dict(zip(fields, row)) for row in st_.get("per_rank", [])]


def dataset_label(run: dict) -> str:
    kind = "augmented" if "augmented" in (run.get("train_images") or "") else "original-set"
    if run.get("n_train") is None:  # a run that stopped before it counted its images
        return f"{kind} images (not counted: the run stopped first)"
    return f"{run['n_train']:,} + {run['n_test']:,} {kind} images"


def experiments(d: dict) -> list[dict]:
    """Serial / MPI / MPI + cProfile runs on the same images, smallest first (latest successful run of each mode)."""
    groups: dict[tuple, dict] = {}
    for r in d["runs"]:
        if r["status"] != "success":
            continue
        key = (r["train_images"], r["n_train"], r["n_test"])
        groups.setdefault(key, {})[r["mode"]] = r
    out = []
    for (_, n_train, n_test), modes in groups.items():
        if "serial" in modes and "mpi" in modes:
            out.append({"label": dataset_label(modes["mpi"]), "n_images": n_train + n_test, "serial": modes["serial"],
                        "mpi": modes["mpi"], "cprofile": modes.get("mpi_cprofile")})
    return sorted(out, key=lambda e: e["n_images"])


def metrics(serial: float | None, par: float | None, p: int) -> tuple[float | None, float | None, float | None]:
    """speedup, efficiency, Karp-Flatt e."""
    if not serial or not par:
        return None, None, None
    sp = serial / par
    return sp, sp / p, ((1 / sp - 1 / p) / (1 - 1 / p) if p > 1 else None)


def scaling_laws(ser: dict, mpi: dict) -> dict | None:
    """Serial part = MPI process total - sum over MPI stages of the slowest rank's compute (rank 0 alone).
    Amdahl f = serial part / serial total; Gustafson s = serial part / MPI total; Karp-Flatt e from the speedup."""
    t1, tp, p = ser.get("total_wall_s"), mpi.get("total_wall_s"), mpi.get("ranks") or 1
    if not t1 or not tp or p < 2:
        return None
    par = sum(s.get("rank_seconds_max") or 0 for s in mpi["stages"] if s.get("mpi_ranks"))
    serial_part = max(tp - par, 0.0)
    f, s, S = serial_part / t1, serial_part / tp, t1 / tp
    e = (1 / S - 1 / p) / (1 - 1 / p)
    return {"p": p, "S": S, "e": e, "f": f, "s": s, "serial_part_s": serial_part,
            "amdahl_p": amdahl(f, p), "amdahl_inf": 1 / f if f > 0 else float("inf"),
            "amdahl_e_inf": 1 / e if e > 0 else float("inf"), "gustafson_p": gustafson(s, p)}


def amdahl(f: float, n: float) -> float:
    return 1 / (f + (1 - f) / n)


def gustafson(s: float, n: float) -> float:
    return n - s * (n - 1)


# --------------------------------------------------------------------------------------------------------------
# Refresh the committed copy
# --------------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    if not any((RESULTS_DIR / "runs").glob("*/run.json")):
        raise SystemExit(f"No runs under {RESULTS_DIR / 'runs'}")
    snapshot = build()
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
    print(f"{len(snapshot['runs'])} runs -> {SNAPSHOT} ({SNAPSHOT.stat().st_size / 1024:,.0f} KB)")
