"""Loaders and derived numbers. Every figure in the app comes from a file in the repository.

Main source: ``final/run_history.jsonl`` (committed; one line per recorded run, with every stage's wall and CPU
time). Optional sources (git-ignored, present on the machine that ran the pipeline): ``results/``, ``artifacts/``
and ``data/raw/``. Pages check :func:`exists` and say so when an optional file is missing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from . import paths

# --------------------------------------------------------------------------------------------------------------
# The runs the story is built on
# --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyRun:
    key: str
    short: str
    label: str
    run_id: str
    colour: str
    date: str
    preset: str          # results/ and artifacts/ sub-folder of its outputs
    config: str


# Baseline grey is a neutral reference; the three optimisation steps are one indigo ramp (light -> dark),
# validated as an ordinal ramp (monotone lightness, single hue, light end >= 2:1 on white).
KEY_RUNS: tuple[KeyRun, ...] = (
    KeyRun("base", "Baseline", "Python baseline", "20261128-122021-run-all-fd91de", "#8C96AE", "28 Nov",
           "augmented_all", "configs/default.yaml + --augmented"),
    KeyRun("step1", "Step 1", "Step 1 · C++/OpenMP + .npz + parallel RFE", "20261128-193125-run-all-318c09",
           "#A3AAFF", "28 Nov", "augmented_optimised/augmented_all", "configs/experiments/augmented_optimised.yaml"),
    KeyRun("phaseA", "Phase A", "Step 2 · Phase A", "20261129-000422-run-all-928c00", "#6172F3", "29 Nov",
           "augmented_optimised/augmented_all", "configs/experiments/augmented_optimised.yaml"),
    KeyRun("phaseB", "Phase B", "Step 3 · Phase B", "20261130-165147-run-all-497ea9", "#3538CD", "30 Nov",
           "augmented_phase_b/augmented_all", "configs/experiments/augmented_phase_b.yaml"),
)
KEY = {r.key: r for r in KEY_RUNS}

PHASE_B_REPEATS = (
    ("+ Phase B (first)", "20261130-165147-run-all-497ea9", "Hotspots"),
    ("repeat 1", "20261130-174207-run-all-c19f24", "HPC Performance Characterization"),
    ("repeat 2", "20261130-183028-run-all-670e54", "Microarchitecture Exploration"),
    ("repeat 3", "20261130-194354-run-all-e49a36", "Performance Snapshot"),
)
PHASE_A_RERUN = "20261129-022921-run-all-a667dc"

PARTS = ("Feature extraction", "File write / read", "Feature selection", "Model CV + fits",
         "Predict, evaluate, mark", "Other")
# Reference categorical order (validated: adjacent CVD dE >= 11.8, normal-vision >= 20.5 on white).
PART_COLOURS = dict(zip(PARTS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")))

N_TRAIN_AUG, N_TEST_AUG = 2282, 576
TILES_TRAIN_AUG, TILES_TEST_AUG = N_TRAIN_AUG * 64, N_TEST_AUG * 64

# --------------------------------------------------------------------------------------------------------------
# Optimisation steps: which method acts on which stages (same mapping as tools/analysis/performance_report.py)
# --------------------------------------------------------------------------------------------------------------

_IO = ["extract.train.write", "extract.test.write", "label.read", "label.merge", "label.write", "train.read",
       "predict.train.read", "predict.train.write", "predict.test.read", "predict.test.write"]
_MODEL = ["train.cv.RandomForest", "train.fit.RandomForest", "train.cv.SVC-RBF", "train.fit.SVC-RBF", "train.models"]
_INFER = ["train.evaluate", "predict.train.infer", "predict.test.infer"]
_EXTRACT = ["extract.train", "extract.test"]

STEP_METHODS: dict[str, list[tuple[str, str, list[str]]]] = {
    "step1": [
        ("C++/OpenMP descriptors + prefetch",
         "HOG, LBP, colour, statistics and Gabor in a C++ library; the 64 tiles of an image on OpenMP threads; "
         "the next images decoded and resized in background threads", _EXTRACT),
        (".npz feature tables", "binary feature tables instead of CSV text", _IO),
        ("RFE on all cores", "the random forest inside RFE uses every logical CPU", ["train.selection"]),
    ],
    "phaseA": [
        ("A5 · OpenCV serial", "OpenCV runs serially during extraction, so its idle thread pool stops spinning",
         _EXTRACT),
        ("A1 + A2 + A7 · leaner SVC CV, one task list",
         "SVC folds without libsvm's internal calibration; all folds and both final fits as one task list; "
         "2 GB kernel cache for the final SVC fit", _MODEL),
        ("A3 · parallel inference", "tiles predicted in chunks on worker processes", _INFER),
        ("A4 · parallel overlays", "one overlay image per worker task", ["mark.test"]),
    ],
    "phaseB": [
        ("B4 · float32 tables", "float32 feature matrix instead of float64", _EXTRACT + _IO),
        ("B3 (+B4) · RFE on a background sample",
         "RFE fitted on every object tile plus 35,000 of the 130,151 background tiles", ["train.selection"]),
        ("B1 (+B4) · calibrate from the CV folds",
         "SVC probabilities from the CV folds' decision values; the final SVC is one plain fit instead of six",
         ["train.models"]),
        ("B1 + B2 (+B4) · one kernel pass",
         "label = most probable class, so prediction needs one pass over the support vectors instead of two",
         _INFER),
    ],
}
PREVIOUS = {"step1": "base", "phaseA": "step1", "phaseB": "phaseA"}

# Methods switched on per run (PERFORMANCE_REPORT.md section 2, read from each run's configuration).
METHOD_MATRIX = [
    ("CPP", "C++/OpenMP descriptors, 64 tiles of an image over OpenMP threads", "features.backend: cpp",
     ("step1", "phaseA", "phaseB")),
    ("PF", "next images decoded and resized in background threads", "features.prefetch: 2", ("step1", "phaseA", "phaseB")),
    ("E1b", "binary feature tables instead of CSV text", "features.storage: npz", ("step1", "phaseA", "phaseB")),
    ("E3a", "RFE's random forest on every logical CPU", "training.feature_selection.rfe_n_jobs: -1",
     ("step1", "phaseA", "phaseB")),
    ("A1", "SVC cross-validation without libsvm's internal calibration", "training.models.svc.cv_probability: false",
     ("phaseA", "phaseB")),
    ("A2", "all CV folds and both final fits as one task list on a process pool", "training.schedule: concurrent",
     ("phaseA", "phaseB")),
    ("A7", "2 GB libsvm kernel cache for the final SVC fit", "training.models.svc.final_cache_size",
     ("phaseA", "phaseB")),
    ("A3", "tiles predicted in chunks on worker processes", "inference.n_jobs: -1", ("phaseA", "phaseB")),
    ("A4", "one overlay image per worker task", "marker.n_jobs: -1", ("phaseA", "phaseB")),
    ("A5", "OpenCV serial during extraction (stops an idle pool spinning)", "features.opencv_threads: 0",
     ("phaseA", "phaseB")),
    ("A6", "edge + shape descriptors in the loader threads (implemented, off)", "features.overlap_python: true", ()),
    ("B1", "SVC probabilities from the CV folds; final SVC is one plain fit", "training.models.svc.calibration: cv_folds",
     ("phaseB",)),
    ("B2", "label = most probable class; one kernel pass instead of two", "inference.label_from: proba", ("phaseB",)),
    ("B3", "RFE on every object tile + a sample of background tiles",
     "training.feature_selection.rfe_background_sample: 35000", ("phaseB",)),
    ("B4", "float32 feature matrix instead of float64", "storage.dtype: float32", ("phaseB",)),
    ("B5", "Intel oneDAL SVC (scikit-learn-intelex), multi-threaded (installed, not yet measured)",
     "training.models.svc.engine: sklearnex", ()),
]

# --------------------------------------------------------------------------------------------------------------
# Generic file helpers
# --------------------------------------------------------------------------------------------------------------


def exists(rel: str | Path) -> bool:
    return paths.repo_path(rel).exists()


@st.cache_data(show_spinner=False)
def read_text(rel: str) -> str | None:
    path = paths.repo_path(rel)
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8-sig", errors="replace")


@st.cache_data(show_spinner=False)
def read_json(rel: str) -> dict | None:
    text = read_text(rel)
    return json.loads(text) if text else None


def md_section(rel: str, heading: str, after: str | None = None) -> str | None:
    """The markdown under ``heading`` (exact heading line, e.g. '### 4.1 CPU time by thread') up to the next
    heading of the same or a higher level. ``after``: start looking below the first line starting with it (for
    headings that repeat, e.g. '### Each change' under each dated log entry)."""
    text = read_text(rel)
    if text is None:
        return None
    lines = text.splitlines()
    first = 0
    if after:
        first = next((i for i, line in enumerate(lines) if line.strip().startswith(after.strip())), None)
        if first is None:
            return None
    level = len(heading) - len(heading.lstrip("#"))
    start = next((i for i, line in enumerate(lines) if i >= first and line.strip() == heading.strip()), None)
    if start is None:
        start = next((i for i, line in enumerate(lines) if i >= first and line.strip().startswith(heading.strip())),
                     None)
    if start is None:
        return None
    out = [lines[start]]
    for line in lines[start + 1:]:
        m = re.match(r"^(#{1,6})\s", line)
        if m and len(m.group(1)) <= level:
            break
        out.append(line)
    return "\n".join(out)


def md_table(text: str | None, index: int = 0) -> pd.DataFrame:
    """The ``index``-th pipe table in a markdown text, as strings (backticks and bold markers removed)."""
    if not text:
        return pd.DataFrame()
    tables, current = [], []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            current.append(line.strip())
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    if index >= len(tables):
        return pd.DataFrame()
    rows = [[c.strip().replace("`", "").replace("**", "") for c in ln.strip("|").split("|")] for ln in tables[index]]
    header, body = rows[0], [r for r in rows[1:] if not all(set(c) <= set("-: ") for c in r)]
    # Repeated headers ('spin (s)' after each run's 'CPU (s)') take the prefix of the column before them.
    repeated = {h for h in header if header.count(h) > 1}
    header = [f"{header[i - 1].split(':')[0]}: {h}" if h in repeated and i > 0 else h for i, h in enumerate(header)]
    header = [h if header.count(h) == 1 else f"{h} ({i})" for i, h in enumerate(header)]
    return pd.DataFrame([(r + [""] * len(header))[:len(header)] for r in body], columns=header)


def num(value: str) -> float:
    """'1,746' / '19 %' / '0.9692' -> float (nan if not a number)."""
    m = re.search(r"-?[\d,]*\.?\d+", str(value))
    return float(m.group(0).replace(",", "")) if m else float("nan")


# --------------------------------------------------------------------------------------------------------------
# Run ledger
# --------------------------------------------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def history() -> list[dict]:
    if not paths.RUN_HISTORY.is_file():
        return []
    rows = []
    for line in paths.RUN_HISTORY.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def run(run_id: str) -> dict | None:
    return next((r for r in history() if r["run_id"] == run_id), None)


def key_run(key: str) -> dict | None:
    return run(KEY[key].run_id)


def started_local(run_id: str) -> datetime:
    """Run ids start with the local start time (yyyymmdd-HHMMSS)."""
    return datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S")


@st.cache_data(show_spinner=False)
def runs_table() -> pd.DataFrame:
    rows = []
    for r in history():
        images = r.get("images") or {}
        status = r.get("status", "")
        rows.append({
            "Started": started_local(r["run_id"]),
            "Command": r.get("command", ""),
            "Dataset": r.get("dataset", ""),
            "Train images": images.get("train"),
            "Test images": images.get("test"),
            "Profiler": r.get("profiler") or "not recorded",
            "Status": "success" if status == "success" else "failed",
            "Error": (r.get("error") or "")[:120],
            "Wall (s)": r.get("total_wall_s"),
            "Hold-out F1": r.get("f1"),
            "Best model": r.get("best_model"),
            "Peak RSS (GB)": (r.get("peak_rss_mb") or 0) / 1000 or None,
            "Config": r.get("config") or "configs/default.yaml",
            "CLI": r.get("cli", ""),
            "Commit": (r.get("machine") or {}).get("git_commit"),
            "Run id": r["run_id"],
        })
    return pd.DataFrame(rows)


def stages(run_id: str) -> pd.DataFrame:
    r = run(run_id)
    if not r:
        return pd.DataFrame(columns=["stage", "wall_s", "cpu_s"])
    rows = [{"stage": s[0], "wall_s": float(s[1]), "cpu_s": float(s[2]) if len(s) > 2 and s[2] is not None else None}
            for s in r.get("stages", [])]
    df = pd.DataFrame(rows)
    df["cpu_per_wall"] = df["cpu_s"] / df["wall_s"].where(df["wall_s"] > 0)
    return df


def stage_wall(run_id: str, names: list[str]) -> float:
    df = stages(run_id)
    return float(df.loc[df["stage"].isin(names), "wall_s"].sum())


def stage_cpu(run_id: str, names: list[str]) -> float:
    df = stages(run_id)
    return float(df.loc[df["stage"].isin(names), "cpu_s"].sum())


def parts_frame(keys: tuple[str, ...] = ("base", "step1", "phaseA", "phaseB")) -> pd.DataFrame:
    """Long table: run, part, seconds."""
    rows = []
    for k in keys:
        r = key_run(k)
        if not r:
            continue
        for part in PARTS:
            rows.append({"key": k, "run": KEY[k].short, "label": KEY[k].label, "part": part,
                         "seconds": float(r["groups"].get(part, 0.0))})
    return pd.DataFrame(rows)


def reading(cpu_per_wall: float | None) -> str:
    """How many cores a stage kept busy, from its CPU/wall ratio (main process only)."""
    if cpu_per_wall is None or pd.isna(cpu_per_wall):
        return "not recorded"
    if cpu_per_wall < 0.5:
        return "waiting, or work in worker processes"
    if cpu_per_wall < 0.9:
        return "partly waiting"
    if cpu_per_wall < 1.6:
        return "one core busy (serial)"
    return f"multi-threaded (≈ {cpu_per_wall:.1f} CPUs)"


def method_credits(step: str) -> pd.DataFrame:
    """Before/after seconds of the stages each method of ``step`` acts on, plus the unexplained rest (noise)."""
    after_id, before_id = KEY[step].run_id, KEY[PREVIOUS[step]].run_id
    rows, credited = [], 0.0
    for name, what, stage_names in STEP_METHODS[step]:
        before, after = stage_wall(before_id, stage_names), stage_wall(after_id, stage_names)
        credited += after - before
        rows.append({"Method": name, "What it changes": what, "Before (s)": before, "After (s)": after,
                     "Saved (s)": before - after, "Speedup": before / after if after else None})
    total_before, total_after = key_run(PREVIOUS[step])["total_wall_s"], key_run(step)["total_wall_s"]
    noise = (total_after - total_before) - credited
    rows.append({"Method": "unchanged stages (noise)", "What it changes": "nothing changed here: run-to-run variation",
                 "Before (s)": None, "After (s)": None, "Saved (s)": -noise, "Speedup": None})
    return pd.DataFrame(rows)


def throughput(key: str) -> dict[str, float]:
    rid = KEY[key].run_id
    out = {}
    w = stage_wall(rid, ["extract.train"])
    out["Train extraction (images/s)"] = N_TRAIN_AUG / w if w else float("nan")
    w = stage_wall(rid, ["extract.test"])
    out["Test extraction (images/s)"] = N_TEST_AUG / w if w else float("nan")
    cpu = stage_cpu(rid, _EXTRACT)
    out["Extraction CPU time per image (s)"] = cpu / (N_TRAIN_AUG + N_TEST_AUG)
    w, c = stage_wall(rid, ["train.selection"]), stage_cpu(rid, ["train.selection"])
    out["RFE: logical CPUs busy"] = c / w if w else float("nan")
    w = stage_wall(rid, ["predict.train.infer"])
    out["Train inference (tiles/s)"] = TILES_TRAIN_AUG / w if w else float("nan")
    w = stage_wall(rid, ["predict.test.infer"])
    out["Test inference (tiles/s)"] = TILES_TEST_AUG / w if w else float("nan")
    w = stage_wall(rid, ["mark.test"])
    out["Overlays (images/s)"] = N_TEST_AUG / w if w else float("nan")
    out["Peak memory, main process (GB)"] = key_run(key)["peak_rss_mb"] / 1000
    return out


# --------------------------------------------------------------------------------------------------------------
# Model outputs (optional files)
# --------------------------------------------------------------------------------------------------------------


def training_report(key: str) -> dict | None:
    return read_json(f"artifacts/{KEY[key].preset}/training_report.json")


def artifact_file(key: str, name: str) -> Path:
    return paths.ARTIFACTS / KEY[key].preset / name


def results_dir(key: str) -> Path:
    return paths.RESULTS / KEY[key].preset


# --------------------------------------------------------------------------------------------------------------
# MPI ping-pong
# --------------------------------------------------------------------------------------------------------------

# The same numbers as on the MPI slide, used when results/system is not on this machine.
_PINGPONG_FALLBACK = {
    "shm": [(8, 0.7, 11.8), (1024, 0.8, 1271.2), (65536, 8.3, 7893.7), (1048576, 92.1, 11382.1),
            (16777216, 2116.8, 7925.9)],
    "tcp": [(8, 7.7, 1.0), (1024, 7.7, 132.8), (65536, 45.8, 1432.2), (1048576, 252.3, 4155.5),
            (16777216, 3643.4, 4604.9)],
}


@st.cache_data(show_spinner=False)
def pingpong() -> tuple[pd.DataFrame, dict[str, str], bool]:
    """(table, collectives line per transport, read_from_files)."""
    rows, notes, from_files = [], {}, True
    for transport in ("shm", "tcp"):
        text = read_text(f"results/system/pingpong_docker_{transport}.txt")
        points = []
        if text:
            for line in text.splitlines():
                if line.startswith("collectives:"):
                    notes[transport] = line
                m = re.match(r"^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
                if m:
                    points.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
        if not points:
            points, from_files = _PINGPONG_FALLBACK[transport], False
        for size, lat, bw in points:
            rows.append({"transport": transport, "bytes": size, "latency_us": lat, "bandwidth_MBps": bw})
    return pd.DataFrame(rows), notes, from_files


# --------------------------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------------------------


def fs(seconds: float | None, digits: int = 0) -> str:
    if seconds is None or pd.isna(seconds):
        return "–"
    return f"{seconds:,.{digits}f} s"


def fh(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.2f} h"
    return f"{seconds / 60:.0f} min"


def fx(ratio: float | None) -> str:
    if ratio is None or pd.isna(ratio):
        return "–"
    return f"{ratio:.2f}×"
