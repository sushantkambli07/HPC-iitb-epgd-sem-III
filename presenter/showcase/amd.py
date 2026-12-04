"""The alternate journey: the same pipeline profiled on a second laptop (AMD Ryzen AI 5 340, Zen 5) with AMD uProf.

Everything here is read from the measurement files of the baseline-profiling work (docs/hpc/PROFILING_PLAN.md,
docs/hpc/PROFILING_OUTPUTS.md). They are committed, so a plain clone shows every page:

* ``results/timings/step_log.csv``          every stage of every run, labelled by workload (W1, W2, W3, W3-phaseB, ...)
* ``results/benchmarks/benchmarks.csv``     W2 repeats, the RFE thread sweep (E3a) and the data-size sweep (E0-scale)
* ``results/profiling/A/machine_roofs.json`` measured bandwidth and GFLOP/s roofs
* ``results/profiling/pcm/<run>/stage_counters.csv``  AMD uProf PCM counters per stage
* ``results/profiling/D/uprof_modules.csv``  AMD uProf counters per library
* ``results/profiling/{B,F,G}/<run>/``        resource monitor samples and summary
* ``presenter/evidence/amd_runs.json``        scores and run facts of the two full AMD runs (their run.json files
  live in git-ignored ``results/``). Refresh it after a new full run (from ``presenter/``)::

      ..\\.venv\\Scripts\\python.exe -m showcase.amd

None of this touches the team's run ledger (``final/run_history.jsonl``) or any number on the other pages.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import data, paths

STEP_LOG = paths.RESULTS / "timings" / "step_log.csv"
BENCH = paths.RESULTS / "benchmarks" / "benchmarks.csv"
PROFILING = paths.RESULTS / "profiling"
FIGURES = paths.REPO / "docs" / "submission" / "figures"
SNAPSHOT = paths.APP_DIR / "evidence" / "amd_runs.json"
PROFILING_DECK = "docs/submission/Group03_HPC_Profiling.pptx"
PLAN_DOC = "docs/hpc/PROFILING_PLAN.md"
OUTPUTS_DOC = "docs/hpc/PROFILING_OUTPUTS.md"

# Colours, checked with the dataviz validator: AMD teal vs the team's indigo passes every categorical check
# (CVD dE 22, normal 26); the two AMD runs are a single-hue ordinal ramp (light = before, dark = after).
ALT = "#0E9384"
INTEL = "#444CE7"
AMD_BEFORE, AMD_AFTER = "#5EC2B5", "#0B6E63"


@dataclass(frozen=True)
class AmdRun:
    key: str
    short: str
    label: str
    workload: str        # label in results/timings/step_log.csv
    colour: str
    date: str
    code: str
    monitor: str         # resource monitor folder under results/profiling/
    pcm: str             # PCM folder under results/profiling/pcm/


AMD_RUNS: tuple[AmdRun, ...] = (
    AmdRun("amd_base", "AMD baseline", "AMD · Semester-1 code", "W3", AMD_BEFORE, "3 Dec",
           "main (Semester-1 pipeline, every switch off)", "F/w3", "w3"),
    AmdRun("amd_phaseB", "AMD Phase B", "AMD · Phase B code", "W3-phaseB", AMD_AFTER, "4 Dec",
           "develop (Step 1 + Phase A + Phase B, configs/experiments/augmented_phase_b.yaml)", "G/w3_phase_b",
           "w3_phase_b"),
)
AMD = {r.key: r for r in AMD_RUNS}

MACHINE = {
    "cpu": "AMD Ryzen AI 5 340 (Zen 5)",
    "cores": "6 cores / 12 threads, one CCX",
    "clock": "2.0 GHz base, 4.16 GHz effective under load (PCM)",
    "caches": "L1D 48 KB and L2 1 MB per core, L3 16 MB shared",
    "ram": "15.3 GB",
    "gpu": "Radeon 840M (integrated, not used)",
    "profilers": "AMD uProf 6.0 (CLI, GUI, PCM), py-spy, cProfile, line_profiler, snakeviz",
}
INTEL_MACHINE = {
    "cpu": "Intel Core i7-1355U (Raptor Lake-U)",
    "cores": "2 P-cores + 8 E-cores / 12 threads",
    "clock": "up to 5.0 GHz (P), 3.7 GHz (E), 15 W base",
    "caches": "L2 1.25 MB per P-core, 2 MB per E-cluster, L3 12 MB",
    "ram": "15.7 GB DDR4-2667",
    "gpu": "Iris Xe (not used)",
    "profilers": "Intel VTune (Hotspots), cProfile, line_profiler, py-spy, tracemalloc",
}


# --------------------------------------------------------------------------------------------------------------
# Stage groups: the pipeline's own mapping (cricket_detector.reporting.stage_group), copied so the app does not
# import the pipeline. The parts are therefore identical to the team's parts on the other pages.
# --------------------------------------------------------------------------------------------------------------


def stage_group(name: str) -> str:
    if name in ("extract.train", "extract.test"):
        return "Feature extraction"
    if name.endswith((".write", ".read")) or name.startswith("label."):
        return "File write / read"
    if name == "train.selection":
        return "Feature selection"
    if name.startswith(("train.cv.", "train.fit.")) or name == "train.models":
        return "Model CV + fits"
    if name.startswith(("predict.", "mark.")):
        return "Predict, evaluate, mark"
    return "Other"


# --------------------------------------------------------------------------------------------------------------
# Step log
# --------------------------------------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def step_log() -> pd.DataFrame:
    if not STEP_LOG.is_file():
        return pd.DataFrame()
    df = pd.read_csv(STEP_LOG, dtype={"run_id": str, "workload": str, "stage": str, "status": str})
    for col in ("wall_s", "cpu_s", "rss_mb", "peak_rss_mb", "n_items", "items_per_s"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def run_id(workload: str) -> str | None:
    """The newest run with this workload label that finished successfully."""
    log = step_log()
    if log.empty:
        return None
    done = log[(log["workload"] == workload) & (log["stage"] == "TOTAL") & (log["status"] == "success")]
    return None if done.empty else str(done.iloc[-1]["run_id"])


def available(key: str) -> bool:
    return run_id(AMD[key].workload) is not None


def stages(workload: str) -> pd.DataFrame:
    """stage, wall_s, cpu_s, cpu_per_wall, rss_mb (same shape as data.stages())."""
    rid = run_id(workload)
    if rid is None:
        return pd.DataFrame(columns=["stage", "wall_s", "cpu_s", "cpu_per_wall", "rss_mb"])
    log = step_log()
    df = log[(log["run_id"] == rid) & (log["stage"] != "TOTAL")][["stage", "wall_s", "cpu_s", "rss_mb"]].copy()
    df["cpu_per_wall"] = df["cpu_s"] / df["wall_s"].where(df["wall_s"] > 0)
    return df.reset_index(drop=True)


def total(workload: str) -> dict | None:
    rid = run_id(workload)
    if rid is None:
        return None
    log = step_log()
    row = log[(log["run_id"] == rid) & (log["stage"] == "TOTAL")].iloc[-1]
    return {"run_id": rid, "total_wall_s": float(row["wall_s"]), "cpu_s": float(row["cpu_s"]),
            "peak_rss_mb": float(row["peak_rss_mb"]), "commit": str(row.get("git_commit", ""))}


def parts(workload: str) -> dict[str, float]:
    df = stages(workload)
    out = dict.fromkeys(data.PARTS, 0.0)
    for name, wall in zip(df["stage"], df["wall_s"], strict=True):
        out[stage_group(name)] += float(wall)
    return out


def stage_wall(workload: str, names: list[str]) -> float:
    df = stages(workload)
    return float(df.loc[df["stage"].isin(names), "wall_s"].sum())


def stage_at(workload: str, epoch: float) -> str | None:
    """The stage that was running at a wall-clock time (step log start / end epochs)."""
    rid = run_id(workload)
    log = step_log()
    if rid is None or "started_epoch" not in log:
        return None
    rows = log[(log["run_id"] == rid) & (log["stage"] != "TOTAL")]
    hit = rows[(pd.to_numeric(rows["started_epoch"]) <= epoch) & (pd.to_numeric(rows["ended_epoch"]) >= epoch)]
    return None if hit.empty else str(hit.iloc[-1]["stage"])


def memory_peak(workload: str) -> dict | None:
    """Where the main process's peak memory was reached. ``peak_rss_mb`` in the step log is the process peak so
    far, so the first stage at >= 95 % of the final peak is where the high-water mark was set."""
    rid = run_id(workload)
    if rid is None:
        return None
    log = step_log()
    df = log[(log["run_id"] == rid) & (log["stage"] != "TOTAL")].dropna(subset=["peak_rss_mb"])
    if df.empty:
        return None
    top = float(df["peak_rss_mb"].max())
    first = df[df["peak_rss_mb"] >= 0.95 * top].iloc[0]
    last = df[df["peak_rss_mb"] >= top].iloc[0]
    return {"first_stage": str(first["stage"]), "first_mb": float(first["peak_rss_mb"]),
            "max_stage": str(last["stage"]), "max_mb": top}


def parts_vs_intel(intel_key: str, amd_key: str) -> pd.DataFrame:
    """Per part: Intel seconds (team ledger), AMD seconds (step log), Intel ÷ AMD."""
    intel = data.key_run(intel_key)
    amd_parts = parts(AMD[amd_key].workload)
    rows = []
    for part in data.PARTS:
        i, a = float(intel["groups"].get(part, 0.0)), amd_parts.get(part, 0.0)
        rows.append({"Part": part, "Intel (s)": i, "AMD (s)": a, "Intel ÷ AMD": i / a if a else None})
    tot_a = total(AMD[amd_key].workload)
    rows.append({"Part": "Whole run", "Intel (s)": intel["total_wall_s"], "AMD (s)": tot_a["total_wall_s"],
                 "Intel ÷ AMD": intel["total_wall_s"] / tot_a["total_wall_s"]})
    return pd.DataFrame(rows)


def stages_vs_intel(intel_key: str, amd_key: str, min_s: float = 20.0) -> pd.DataFrame:
    intel = data.stages(data.KEY[intel_key].run_id).set_index("stage")["wall_s"]
    amd = stages(AMD[amd_key].workload).set_index("stage")["wall_s"]
    names = [s for s in intel.index.union(amd.index) if max(intel.get(s, 0), amd.get(s, 0)) >= min_s]
    rows = [{"Stage": s, "Part": stage_group(s), "Intel (s)": intel.get(s), "AMD (s)": amd.get(s),
             "Intel ÷ AMD": (intel.get(s) / amd.get(s)) if intel.get(s) and amd.get(s) else None} for s in names]
    return pd.DataFrame(rows).sort_values("Intel (s)", ascending=False, na_position="last")


# --------------------------------------------------------------------------------------------------------------
# Run facts (scores) of the two full runs: snapshot of their run.json, which lives in git-ignored results/
# --------------------------------------------------------------------------------------------------------------


def _run_json(rid: str) -> Path | None:
    for path in paths.RESULTS.glob(f"**/runs/{rid}/run.json"):
        return path
    return None


def build_snapshot() -> dict:
    """{key: compact ledger entry} for the AMD runs whose run.json is on this machine."""
    from cricket_detector.reporting import (
        ledger_entry,  # the pipeline's own compact record (f1, groups, ...)
    )

    out = {}
    for r in AMD_RUNS:
        rid = run_id(r.workload)
        path = _run_json(rid) if rid else None
        if path is None:
            continue
        entry = ledger_entry(json.loads(path.read_text(encoding="utf-8")), paths.REPO, path)
        out[r.key] = {k: entry.get(k) for k in ("run_id", "command", "status", "total_wall_s", "f1", "best_model",
                                                 "cv_f1", "peak_rss_mb", "images", "config", "cli")}
    return out


@st.cache_data(show_spinner=False)
def run_facts() -> dict:
    """Scores per AMD run key: the committed snapshot, updated from run.json files when they are newer."""
    facts = json.loads(SNAPSHOT.read_text(encoding="utf-8")) if SNAPSHOT.is_file() else {}
    try:
        facts.update(build_snapshot())
    except Exception:  # noqa: BLE001 - the snapshot is enough to show the page
        pass
    return facts


# --------------------------------------------------------------------------------------------------------------
# Machine roofs, PCM counters, uProf per library, resource monitor
# --------------------------------------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def roofs() -> dict | None:
    path = PROFILING / "A" / "machine_roofs.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    bw = {f"{b['level']} · {b['threads']} thread{'s' if b['threads'] != 1 else ''}": b["median_gbs"]
          for b in raw["bandwidth"]}
    comp = {("1 thread" if c["threads"] == 1 else "all threads"): c["median_gflops"] for c in raw["compute"]}
    dram = next(b["median_gbs"] for b in raw["bandwidth"] if b["level"] == "DRAM" and b["threads"] == 1)
    return {"bandwidth": bw, "compute": comp, "dram": dram, "pi_1": comp.get("1 thread"),
            "pi_all": comp.get("all threads"), "ridge_1": raw.get("ridge_1_thread"),
            "ridge_all": raw.get("ridge_all_threads"), "method": raw.get("method", "")}


@st.cache_data(show_spinner=False)
def stage_counters(name: str) -> pd.DataFrame:
    path = PROFILING / "pcm" / name / "stage_counters.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "low_confidence" in df:
        df["low_confidence"] = df["low_confidence"].astype(str).str.lower() == "true"
    return df


def pcm_meta(name: str) -> dict | None:
    path = PROFILING / "pcm" / name / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


@st.cache_data(show_spinner=False)
def uprof_modules() -> pd.DataFrame:
    path = PROFILING / "D" / "uprof_modules.csv"
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def monitor(folder: str) -> tuple[dict | None, pd.DataFrame]:
    base = PROFILING / folder
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8")) if (base / "summary.json").is_file() \
        else None
    samples = pd.read_csv(base / "samples.csv") if (base / "samples.csv").is_file() else pd.DataFrame()
    return summary, samples


def figure(name: str) -> Path:
    return FIGURES / f"{name}.png"


# --------------------------------------------------------------------------------------------------------------
# Benchmarks: noise, strong scaling (E3a), data-size scaling (E0-scale)
# --------------------------------------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def bench() -> pd.DataFrame:
    if not BENCH.is_file():
        return pd.DataFrame()
    df = pd.read_csv(BENCH, dtype={"params": str, "warmup": str})
    df["wall_s"] = pd.to_numeric(df["wall_s"], errors="coerce")
    df["is_warmup"] = df["warmup"].astype(str).str.lower().isin(["true", "1"])
    return df


def _param(params: str, key: str):
    try:
        return json.loads(params).get(key)
    except (TypeError, ValueError):
        return None


def noise() -> pd.DataFrame:
    """B0-W2: the timed W2 baseline, one row per repeat (warm-up excluded)."""
    df = bench()
    if df.empty:
        return df
    t = df[(df["experiment"] == "B0-W2") & (df["stage"] == "TOTAL") & (~df["is_warmup"])]
    return t[["run_id", "wall_s"]].reset_index(drop=True)


def strong_scaling(stage: str = "train.selection", param: str = "training.feature_selection.rfe_n_jobs") -> dict | None:
    """E3a: RFE on 1..12 threads (W2). Speedup, efficiency, Karp-Flatt and the Amdahl / USL fits."""
    df = bench()
    if df.empty:
        return None
    s = df[(df["experiment"] == "E3a") & (df["stage"] == stage)].copy()
    s["p"] = s["params"].map(lambda v: _param(v, param))
    s = s.dropna(subset=["p"])
    s["p"] = s["p"].map(lambda v: 12 if str(v) in ("-1", "null", "None") else int(v))
    med = s.groupby("p")["wall_s"].median().sort_index()
    if 1 not in med.index or len(med) < 3:
        return None
    p = med.index.to_numpy(dtype=float)
    speedup = med.loc[1] / med.to_numpy()
    eff = speedup / p
    mask = p > 1
    kf = (1 / speedup[mask] - 1 / p[mask]) / (1 - 1 / p[mask])

    def usl(x, sigma, kappa):
        return x / (1 + sigma * (x - 1) + kappa * x * (x - 1))

    def amdahl(x, serial):
        return 1 / (serial + (1 - serial) / x)

    try:
        from scipy.optimize import curve_fit

        (sigma, kappa), _ = curve_fit(usl, p, speedup, p0=(0.05, 0.001), bounds=([0, 0], [1, 1]))
        (serial,), _ = curve_fit(amdahl, p, speedup, p0=(0.1,), bounds=([0], [1]))
    except Exception:  # noqa: BLE001 - scipy missing or no fit: show the measurements only
        sigma = kappa = serial = float("nan")
    return {"p": p, "seconds": med.to_numpy(), "speedup": speedup, "efficiency": eff, "kf_p": p[mask],
            "karp_flatt": kf, "sigma": sigma, "kappa": kappa, "serial": serial, "t1": float(med.loc[1]),
            "usl": usl, "amdahl": amdahl}


def size_scaling() -> tuple[pd.DataFrame, dict[str, float]]:
    """Seconds per part against training images (E0-scale medians + the full W3 run) and the log-log slopes."""
    points: dict[str, dict[int, float]] = {}
    df = bench()
    if not df.empty:
        e = df[(df["experiment"] == "E0-scale") & (~df["is_warmup"]) & (df["stage"] != "TOTAL")].copy()
        e["n"] = e["params"].map(lambda v: _param(v, "data.train_subset"))
        e = e.dropna(subset=["n", "wall_s"])
        e["part"] = e["stage"].map(stage_group)
        per_run = e.groupby(["n", "run_id", "part"])["wall_s"].sum().reset_index()
        for (n, part), v in per_run.groupby(["n", "part"])["wall_s"].median().items():
            points.setdefault(part, {})[int(n)] = float(v)
    if available("amd_base"):
        for part, v in parts("W3").items():
            points.setdefault(part, {}).setdefault(data.N_TRAIN_AUG, v)
    rows, slopes = [], {}
    for part in data.PARTS:
        if part == "Other" or part not in points or len(points[part]) < 2:
            continue
        xs = np.array(sorted(points[part]))
        ys = np.array([points[part][x] for x in xs])
        keep = ys > 0
        if keep.sum() >= 2:
            slopes[part] = float(np.polyfit(np.log(xs[keep]), np.log(ys[keep]), 1)[0])
        rows += [{"part": part, "images": int(x), "seconds": float(y)} for x, y in zip(xs, ys, strict=True)]
    return pd.DataFrame(rows), slopes


# --------------------------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------------------------


def amdahl_limit(groups: dict[str, float], total_s: float,
                 parallel=("Feature extraction", "Feature selection", "Model CV + fits",
                           "Predict, evaluate, mark")) -> tuple[float, float]:
    f = sum(groups.get(p, 0.0) for p in parallel) / total_s
    return f, (1 / (1 - f) if f < 1 else math.inf)


if __name__ == "__main__":  # refresh presenter/evidence/amd_runs.json
    snap = build_snapshot()
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(SNAPSHOT.read_text(encoding="utf-8")) if SNAPSHOT.is_file() else {}
    old.update(snap)
    SNAPSHOT.write_text(json.dumps(old, indent=2), encoding="utf-8")
    print(f"{SNAPSHOT}: {', '.join(old) or 'nothing found'}")
