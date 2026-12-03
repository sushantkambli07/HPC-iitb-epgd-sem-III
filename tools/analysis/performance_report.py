#!/usr/bin/env python3
"""Performance report over several recorded runs: what a run does, what each method gained, and what VTune saw.

Writes one Markdown report with tables and PNG charts (default ``final/PERFORMANCE_REPORT.md`` and
``final/figures/``). The first run is the baseline; every later run is compared with the run before it
and with the baseline. The methods switched on in each run are read from the configuration stored in
its ``run.json``, so each change in time is attributed to the methods that changed between two runs.

Sources: ``final/run_history.jsonl``, each run's ``run.json`` and ``run.log``, and, for runs made with
``--profiler vtune``, the VTune exports next to the result (``<result>_summary.txt``, ``_threads.csv``,
``_modules.csv``; export loop in runbook/05a_vtune.md). A VTune result is matched to a run by its
collection start time. The export prefix names the analysis (``hs_`` Hotspots, ``hpc_`` HPC Performance
Characterization, ``ue_`` Microarchitecture Exploration, ``ps_`` Performance Snapshot); for the hardware
analyses the summary metrics and ``<prefix>_collection_log.txt`` (key lines of the result's perfrun log) are read.

``--repeats`` adds runs of the latest configuration: they get their own section (spread, median) and do not
enter the step-by-step comparison.

Usage:
    python tools/analysis/performance_report.py          # Python, C++/OpenMP, Phase A, Phase B + 3 repeats (28-30 Nov 2026)
    python tools/analysis/performance_report.py --runs <run_id> <run_id> ... --labels "Before" "After" ...
    python tools/analysis/performance_report.py --runs ... --repeats <run_id> ... --out final/PERFORMANCE_REPORT_x.md

Sections 1-5 are rebuilt each time. Section 6 (learnings) is kept between its markers.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from cricket_detector.reporting import GROUPS, stage_group  # noqa: E402

HISTORY = ROOT / "final" / "run_history.jsonl"
PROFILING = ROOT / "results" / "profiling"
# The Phase A rerun (20261129-022921-run-all-a667dc, 2x slower from machine state alone) is left out on purpose:
# runs are compared with the run before them, so it would credit Phase B with the rerun's slowness.
DEFAULT_RUNS = ("20261128-122021-run-all-fd91de", "20261128-193125-run-all-318c09",
                "20261129-000422-run-all-928c00", "20261130-165147-run-all-497ea9")
DEFAULT_LABELS = ("Python baseline", "C++/OpenMP + npz + RFE on all cores", "+ Phase A", "+ Phase B")
# The same Phase B preset and commit, launched from the VTune GUI under three hardware analyses (30 Nov 2026).
DEFAULT_REPEATS = ("20261130-174207-run-all-c19f24", "20261130-183028-run-all-670e54",
                   "20261130-194354-run-all-e49a36")
NOTES_START, NOTES_END = "<!-- learnings:start -->", "<!-- learnings:end -->"

# Reference palette of the dataviz method (light mode), categorical slots in their validated order.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
OTHER, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e7e7e7"
TOTAL_C, SAVED_C, ADDED_C = "#1757ac", "#6aabf1", "#ec4647"
DARK_LABEL_ON = {SERIES[3]}  # yellow takes a near-black inside label, every other fill white


# --------------------------------------------------------------------------- methods

def cfg(config: dict, dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


@dataclass(frozen=True)
class Method:
    key: str
    short: str
    what: str
    setting: str
    families: tuple[str, ...]
    on: Callable[[dict], bool]
    results: str


METHODS: tuple[Method, ...] = (
    Method("CPP", "C++/OpenMP descriptors",
           "HOG, LBP, colour, statistics and Gabor in a C++ library; the 64 tiles of an image spread over OpenMP threads",
           "`features.backend: cpp`", ("extraction",), lambda c: cfg(c, "features.backend") == "cpp",
           "features match Python to rtol 1e-9"),
    Method("PF", "prefetch", "the next images are decoded and resized in background threads",
           "`features.prefetch` > 0", ("extraction",), lambda c: (cfg(c, "features.prefetch") or 0) > 0,
           "identical"),
    Method("E1b", ".npz feature tables", "binary feature tables instead of CSV text",
           "`features.storage: npz` or `storage.format: npy`", ("file",),
           lambda c: (cfg(c, "features.storage") or "csv") != "csv" or (cfg(c, "storage.format") or "csv") != "csv",
           "identical"),
    Method("E3a", "RFE on all cores", "the random forest inside RFE uses every logical CPU",
           "`training.feature_selection.rfe_n_jobs: -1`", ("selection",),
           lambda c: cfg(c, "training.feature_selection.rfe_n_jobs") not in (None, 1),
           "identical selected features"),
    Method("A1", "A1", "SVC cross-validation without libsvm's internal calibration",
           "`training.models.svc.cv_probability: false`", ("models",),
           lambda c: cfg(c, "training.models.svc.cv_probability") is False, "bit-identical"),
    Method("A2", "A2", "all CV folds and both final fits start together as one task list",
           "`training.schedule: concurrent`", ("models",),
           lambda c: cfg(c, "training.schedule") == "concurrent", "bit-identical"),
    Method("A7", "A7", "2 GB libsvm kernel cache for the single final SVC fit",
           "`training.models.svc.final_cache_size`", ("models",),
           lambda c: cfg(c, "training.models.svc.final_cache_size") is not None, "bit-identical"),
    Method("A3", "A3", "tiles predicted in chunks on worker processes (also the hold-out evaluation)",
           "`inference.n_jobs: -1`", ("inference",),
           lambda c: cfg(c, "inference.n_jobs") not in (None, 1), "bit-identical"),
    Method("A4", "A4", "one overlay image per worker task", "`marker.n_jobs: -1`", ("mark",),
           lambda c: cfg(c, "marker.n_jobs") not in (None, 1), "bit-identical"),
    Method("A5", "A5", "OpenCV runs serially during extraction, so its idle thread pool stops spinning",
           "`features.opencv_threads: 0`", ("extraction",),
           lambda c: cfg(c, "features.opencv_threads") == 0, "bit-identical"),
    Method("A6", "A6", "edge and shape descriptors computed in the image-loader threads",
           "`features.overlap_python: true`", ("extraction",),
           lambda c: bool(cfg(c, "features.overlap_python")), "bit-identical"),
    Method("B1", "B1", "SVC probabilities from the CV folds (libsvm's pairwise method); the final SVC is one plain fit",
           "`training.models.svc.calibration: cv_folds`", ("models", "inference"),
           lambda c: cfg(c, "training.models.svc.calibration") == "cv_folds", "within the quality gate"),
    Method("B2", "B2", "raw label = most probable class; one kernel pass instead of two",
           "`inference.label_from: proba`", ("inference",),
           lambda c: cfg(c, "inference.label_from") == "proba", "within the quality gate"),
    Method("B3", "B3", "RFE fitted on every object tile plus a sample of the background tiles",
           "`training.feature_selection.rfe_background_sample`", ("selection",),
           lambda c: cfg(c, "training.feature_selection.rfe_background_sample") is not None,
           "within the quality gate"),
    Method("B4", "B4 float32", "float32 feature matrix instead of float64 (E1a)", "`storage.dtype: float32`",
           ("file", "extraction", "selection", "models", "inference"),
           lambda c: cfg(c, "storage.dtype") == "float32", "within the quality gate"),
    Method("B5", "B5 oneDAL SVC", "Intel Extension for Scikit-learn SVC (oneDAL, multi-threaded)",
           "`training.models.svc.engine: sklearnex`", ("models", "inference"),
           lambda c: cfg(c, "training.models.svc.engine") == "sklearnex", "within the quality gate"),
)

FAMILIES = {
    "extraction": "feature extraction", "file": "feature file write / read", "selection": "feature selection (RFE)",
    "models": "model CV + fits", "inference": "inference + hold-out evaluation", "mark": "overlays",
    "other": "other stages",
}


def family(name: str) -> str:
    if name in ("extract.train", "extract.test"):
        return "extraction"
    if name.endswith((".write", ".read")) or name.startswith("label."):
        return "file"
    if name == "train.selection":
        return "selection"
    if name.startswith(("train.cv.", "train.fit.")) or name == "train.models":
        return "models"
    if (name.startswith("predict.") and name.endswith(".infer")) or name == "train.evaluate":
        return "inference"
    if name.startswith("mark."):
        return "mark"
    return "other"


STAGE_INFO = {
    "extract.train": "Load each training image, resize it, cut it into 8 × 8 = 64 tiles and compute 3,290 descriptors per tile "
                     "(HOG, LBP, HSV colour, statistics, Gabor, edge density, shape)",
    "extract.train.write": "Write the training feature table (CSV or `.npz`)",
    "extract.test": "The same for the test images",
    "extract.test.write": "Write the test feature table",
    "label.read": "Read the training feature table",
    "label.merge": "Attach the class of every tile from the annotations",
    "label.write": "Write the labelled training table",
    "train.read": "Read the labelled table",
    "train.prepare": "Drop rows with missing values; split metadata, features and labels",
    "train.selection": "Feature selection: SelectKBest to 500, then RFE with a 50-tree random forest to 250 features",
    "train.sampling": "Rebalance the classes: undersample the background, BorderlineSMOTE the rest",
    "train.scaling": "RobustScaler",
    "train.pca": "PCA keeping 95 % of the variance",
    "train.split": "Stratified 80 / 20 split into training and hold-out sets",
    "train.cv.": "5-fold stratified cross-validation (weighted F1) of one model",
    "train.fit.": "Final fit of one model on the training split",
    "train.models": "All CV folds and both final fits as one task list on a process pool (A2)",
    "train.evaluate": "Hold-out metrics of the best model",
    "train.save": "Save the model bundle and the training report",
    "predict.load_model": "Load the model bundle",
    "predict.train.read": "Read the training features",
    "predict.train.infer": "Label every training tile: `predict` + `predict_proba`, then the confidence-margin rule",
    "predict.train.write": "Write the training predictions",
    "predict.train.evaluate": "In-sample metrics",
    "predict.test.read": "Read the test features",
    "predict.test.infer": "Label every test tile",
    "predict.test.write": "Write the test predictions",
    "predict.grid": "Write the 8 × 8 label grid of every image (`group_03_output.csv`)",
    "mark.test": "Draw the predicted labels on the test images",
}


def stage_info(name: str) -> str:
    if name in STAGE_INFO:
        return STAGE_INFO[name]
    for prefix in ("train.cv.", "train.fit."):
        if name.startswith(prefix):
            return f"{STAGE_INFO[prefix]} ({name[len(prefix):]})"
    return ""


# --------------------------------------------------------------------------- data

SUMMARY_START = re.compile(r"Collection start time:\s*(\d\d:\d\d:\d\d) (\d\d/\d\d/\d{4}) UTC")
SUMMARY_STOP = re.compile(r"Collection stop time:\s*(\d\d:\d\d:\d\d) (\d\d/\d\d/\d{4}) UTC")
# First part of an export's name -> VTune analysis (hs_aug_all, ue_aug_extract25, ...); anything else counts as Hotspots
ANALYSES = {"hs": "Hotspots", "hpc": "HPC Performance Characterization", "ue": "Microarchitecture Exploration",
            "ps": "Performance Snapshot", "ma": "Memory Access", "tr": "Threading"}
# Columns of the hardware-analysis table: (column, summary labels in order of preference)
HW_METRICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Physical core utilisation", ("Effective Physical Core Utilization", "Physical Core Utilization")),
    ("Logical core utilisation", ("Effective Logical Core Utilization", "Logical Core Utilization")),
    ("CPI", ("CPI Rate",)),
    ("Avg CPU frequency", ("Average CPU Frequency",)),
    ("Memory bound", ("Memory Bound",)),
    ("DRAM bandwidth (GB/s)", ("Average DRAM Bandwidth, GB/s",)),
    ("GPU busy", ("GPU Active Time", "GPU Stack Utilization")),
)
CORE_METRICS = ("Physical core utilisation", "Logical core utilisation", "CPI", "Avg CPU frequency", "Memory bound")
LOG_STAGE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d+) \|.*\| Stage (\S+): (started|success|failed)")
LOG_TIME = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d+) \|")

THREAD_KINDS = ("Main thread", "Python threads (prefetch, joblib)", "OpenMP workers", "OpenCV thread pool",
                "Worker processes", "Other threads")
MODULE_CATS: tuple[tuple[str, Callable[[str], bool]], ...] = (
    ("scikit-learn trees (RFE)", lambda m: m.startswith(("_sorting.", "_criterion.", "_partitioner.",
                                                          "_splitter.", "_tree."))),
    ("C++ descriptors", lambda m: m.lower().startswith("cricket_features")),
    ("OS waits + OpenMP runtime", lambda m: m.lower() in ("ntdll.dll", "kernelbase.dll", "kernel32.dll",
                                                            "vcomp140.dll")),
    ("scikit-image + scipy.ndimage", lambda m: m.startswith(("_texture.", "_nd_image.", "_hoghistogram."))),
    ("NumPy, BLAS, C runtime", lambda m: m.startswith(("_multiarray_umath.", "libscipy_openblas",
                                                        "_umath_linalg."))
     or m.lower() in ("ucrtbase.dll", "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")),
    ("OpenCV", lambda m: m.lower().startswith(("cv2", "opencv"))),
    ("Python interpreter", lambda m: m.lower().startswith("python3")),
)


@dataclass
class VTune:
    prefix: Path
    start: datetime
    elapsed: float
    cpu: float
    effective: float
    spin: float
    hotspots: list[tuple[str, str, float, str]]
    threads: pd.DataFrame | None
    modules: pd.DataFrame | None
    window: float = 0.0  # seconds of the run inside the collection
    analysis: str = "Hotspots"
    metrics: dict[str, str] = field(default_factory=dict)  # every "label: value" line of the summary, first wins
    log: list[str] = field(default_factory=list)  # key lines of the collection log, if exported

    @property
    def name(self) -> str:
        return self.prefix.name

    def metric(self, labels: tuple[str, ...]) -> str | None:
        return next((self.metrics[lab] for lab in labels if lab in self.metrics), None)

    @property
    def core_counters_zero(self) -> bool:
        """True when every core-counter metric in the summary reads 0 (no samples from the cores' own counters)."""
        vals = [lead_number(self.metric(labels)) for col, labels in HW_METRICS if col in CORE_METRICS]
        vals = [v for v in vals if v is not None]
        return bool(vals) and all(v == 0 for v in vals)

    def ended(self) -> str:
        """How the collection ended, from the exported log lines."""
        for pattern, text in ((r"data limit of (\d+) MB is reached", "data limit ({0} MB) reached after {1:,.0f} s"),
                              (r"Stopping collection by RPC request()", "stopped by hand after {1:,.0f} s")):
            for line in self.log:
                m = re.search(r":\s*(\d+) \[\d+\].*" + pattern, line)
                if m:
                    return text.format(m.group(2), int(m.group(1)) / 1000)
        return "with the program" if self.log else "–"

    def by_kind(self) -> pd.DataFrame:
        if self.threads is None:
            return pd.DataFrame()
        t = self.threads
        main_pid = t.groupby("PID")["CPU Time"].sum().idxmax() if "PID" in t else None
        kinds = [thread_kind(str(n), p, main_pid) for n, p in zip(t["Thread"], t.get("PID", [None] * len(t)),
                                                                  strict=True)]
        out = t.assign(kind=kinds).groupby("kind").agg(
            threads=("Thread", "size"), cpu=("CPU Time", "sum"),
            effective=("CPU Time:Effective Time", "sum"), spin=("CPU Time:Spin Time", "sum"))
        return out.reindex([k for k in THREAD_KINDS if k in out.index])

    def by_module_cat(self) -> pd.Series:
        if self.modules is None:
            return pd.Series(dtype=float)
        cats = [module_cat(str(m)) for m in self.modules["Module"]]
        s = self.modules.assign(cat=cats).groupby("cat")["CPU Time"].sum()
        order = [c for c, _ in MODULE_CATS] + ["Other"]
        return s.reindex([c for c in order if c in s.index])


def thread_kind(name: str, pid: Any, main_pid: Any) -> str:
    if main_pid is not None and pid != main_pid:
        return "Worker processes"
    if name.startswith("func@0x1400012a0"):
        return "Main thread"
    if name.startswith("func@0x18002cd00"):
        return "Python threads (prefetch, joblib)"
    if name.startswith("func@0x184060af4"):
        return "OpenCV thread pool"
    if name.startswith("Thread ("):
        return "OpenMP workers"
    return "Other threads"


def module_cat(module: str) -> str:
    for name, test in MODULE_CATS:
        if test(module):
            return name
    return "Other"


def lead_number(value: str | None) -> float | None:
    m = re.match(r"\s*([\d.]+)", value or "")
    return float(m.group(1)) if m else None


def parse_vtune(summary: Path) -> VTune | None:
    text = summary.read_text(encoding="utf-8", errors="replace")
    start = SUMMARY_START.search(text)
    if not start:
        return None

    def first(label: str) -> float:
        m = re.search(rf"^\s*{label}:\s*([\d.]+)s", text, re.M)
        return float(m.group(1)) if m else 0.0

    hotspots: list[tuple[str, str, float, str]] = []
    lines = text.splitlines()
    metrics: dict[str, str] = {}
    for line in lines:
        m = re.match(r"^\s*([A-Za-z][^:|]*?):\s+(\S.*)$", line)
        if m:
            metrics.setdefault(m.group(1).strip(), m.group(2).strip())
    for i, line in enumerate(lines):
        if line.strip() == "Top Hotspots":
            for row in lines[i + 3:]:
                if not row.strip():
                    break
                parts = re.split(r"\s{2,}", row.strip())
                if len(parts) >= 4 and parts[2].endswith("s"):
                    hotspots.append((parts[0], parts[1], float(parts[2][:-1]), parts[3]))
            break
    prefix = Path(str(summary)[: -len("_summary.txt")])

    def csv(kind: str) -> pd.DataFrame | None:
        path = Path(f"{prefix}_{kind}.csv")
        return pd.read_csv(path) if path.exists() else None

    log = Path(f"{prefix}_collection_log.txt")
    return VTune(prefix=prefix,
                 start=datetime.strptime(f"{start.group(1)} {start.group(2)}", "%H:%M:%S %d/%m/%Y").replace(tzinfo=UTC),
                 elapsed=first("Elapsed Time"), cpu=first("CPU Time"), effective=first("Effective Time"),
                 spin=first("Spin Time"), hotspots=hotspots, threads=csv("threads"), modules=csv("modules"),
                 analysis=ANALYSES.get(prefix.name.split("_")[0].lower(), "Hotspots"), metrics=metrics,
                 log=log.read_text(encoding="utf-8", errors="replace").splitlines()[1:] if log.exists() else [])


@dataclass
class Run:
    label: str
    run_id: str
    entry: dict
    record: dict
    run_dir: Path
    stages: dict[str, dict]
    vtune: VTune | None = None  # the Hotspots result (sections 4.1-4.3)
    hw: list[VTune] = field(default_factory=list)  # hardware-analysis results (section 4.4)
    preflight: list[str] = field(default_factory=list)
    stage_times: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (start, end) offsets

    @property
    def total(self) -> float:
        return float(self.entry["total_wall_s"])

    @property
    def config(self) -> dict:
        return self.record.get("config", {})

    @property
    def methods(self) -> list[Method]:
        return [m for m in METHODS if m.on(self.config)]

    @property
    def started(self) -> datetime:
        return datetime.fromisoformat(self.entry["started_utc"])

    def wall(self, name: str) -> float:
        return float(self.stages.get(name, {}).get("wall_s", 0.0))

    def group(self, g: str) -> float:
        return sum(float(s["wall_s"]) for n, s in self.stages.items() if stage_group(n) == g)

    def fam(self, f: str) -> float:
        return sum(float(s["wall_s"]) for n, s in self.stages.items() if family(n) == f)

    def detail(self, stage: str, key: str) -> Any:
        return self.stages.get(stage, {}).get(key)


def load_runs(run_ids: list[str], labels: list[str]) -> list[Run]:
    history = {}
    for line in HISTORY.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            history[row["run_id"]] = row
    summaries = [p for p in PROFILING.glob("*/08_vtune/*_summary.txt")]
    vtunes = [v for v in (parse_vtune(p) for p in summaries) if v is not None]
    runs = []
    for run_id, label in zip(run_ids, labels, strict=True):
        if run_id not in history:
            raise SystemExit(f"run {run_id} is not in {HISTORY}")
        entry = history[run_id]
        run_dir = ROOT / entry["run_dir"]
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        run = Run(label, run_id, entry, record, run_dir, {s["name"]: s for s in record["stages"]})
        for v in vtunes:
            lead = (run.started - v.start).total_seconds()
            if 0 <= lead <= 300:
                v.window = max(0.0, v.elapsed - lead)
                if v.analysis != "Hotspots":
                    run.hw.append(v)
                    continue
                run.vtune = v
                pre = v.prefix.parent / "preflight.txt"
                if pre.exists():
                    run.preflight = pre.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        log = run_dir / "run.log"
        if log.exists():
            run.stage_times = stage_offsets(log.read_text(encoding="utf-8", errors="replace").splitlines())
        runs.append(run)
    return runs


def stage_offsets(lines: list[str]) -> dict[str, tuple[float, float]]:
    t0 = None
    starts: dict[str, float] = {}
    out: dict[str, tuple[float, float]] = {}
    for line in lines:
        m = LOG_TIME.match(line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + int(m.group(2)) / 1000
        t0 = t if t0 is None else t0
        s = LOG_STAGE.match(line)
        if s:
            if s.group(4) == "started":
                starts[s.group(3)] = t - t0
            elif s.group(3) in starts:
                out[s.group(3)] = (starts[s.group(3)], t - t0)
    return out


# --------------------------------------------------------------------------- formatting

def num(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}".replace("-", "−")


def pct(new: float, old: float) -> str:
    return "–" if not old else f"{100 * (new / old - 1):+.1f} %".replace("-", "−")


def speed(old: float, new: float) -> str:
    return "–" if not new or not old else f"{old / new:.2f}×"


def hours(s: float) -> str:
    return f"{s / 3600:.2f} h"


def short_id(run: Run) -> str:
    return f"`{run.run_id}`"


def preflight_state(run: Run) -> str:
    if not run.preflight:
        return "not recorded"
    warns = [re.sub(r"\s+", " ", ln.split("]", 1)[1]).strip() for ln in run.preflight if ln.startswith("[WARN]")]
    if not warns:
        return "clean"
    cut = [w.split(" - ")[0].split(" (run this")[0] for w in warns]
    return f"{len(warns)} WARN: " + "; ".join(cut)


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> list[str]:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"] + [
        "| " + " | ".join(r) + " |" for r in rows]


# --------------------------------------------------------------------------- charts

def _style(ax, value_axis: str = "x") -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT2, length=0, labelsize=9)
    ax.grid(axis=value_axis, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_color(TEXT)


def _wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width)) or text


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def chart_totals(runs: list[Run], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(runs) + 1.1))
    ys = list(range(len(runs)))[::-1]
    xmax = max(r.total for r in runs)
    for y, run in zip(ys, runs, strict=True):
        ax.barh(y, run.total, height=0.42, color=SERIES[0])
        note = "" if run is runs[0] else f"   {speed(runs[0].total, run.total)} faster than the baseline"
        ax.text(run.total + xmax * 0.01, y, f"{num(run.total, 0)} s ({hours(run.total)}){note}", va="center",
                fontsize=9, color=TEXT)
    ax.set_yticks(ys, [_wrap(r.label, 26) for r in runs])
    ax.set_xlim(0, xmax * 1.55)
    ax.set_xlabel("Wall time of the whole run (s)", color=TEXT2, fontsize=9)
    ax.set_title("Time to solution per run", loc="left", fontsize=11, color=TEXT)
    _style(ax)
    _save(fig, path)


def _group_color(i: int, g: str) -> str:
    return OTHER if g == "Other" else SERIES[i]


def chart_parts(runs: list[Run], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(runs) + 1.7))
    ys = list(range(len(runs)))[::-1]
    xmax = max(r.total for r in runs) * 1.12
    for y, run in zip(ys, runs, strict=True):
        left = 0.0
        for i, g in enumerate(GROUPS):
            w = run.group(g)
            color = _group_color(i, g)
            ax.barh(y, w, left=left, height=0.46, color=color, edgecolor="white", linewidth=1.5)
            if w >= 0.055 * xmax:
                ax.text(left + w / 2, y, f"{100 * w / run.total:.0f} %", ha="center", va="center", fontsize=8.5,
                        color="#0b0b0b" if color in DARK_LABEL_ON else "white")
            left += w
        ax.text(run.total + xmax * 0.008, y, f"{num(run.total, 0)} s", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(ys, [_wrap(r.label, 26) for r in runs])
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Wall time (s); labels: share of that run", color=TEXT2, fontsize=9)
    handles = [Patch(color=_group_color(i, g), label=g) for i, g in enumerate(GROUPS)]
    ax.legend(handles=handles, ncol=3, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("Where the time goes in each run", loc="left", fontsize=11, color=TEXT, pad=46)
    _style(ax)
    _save(fig, path)


def chart_waterfall(steps: list[tuple[str, float, str]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(8.5, 1.1 * len(steps) + 1.5), 5.4))
    top = max(v for _, v, k in steps if k == "total")
    running = 0.0
    for i, (_label, value, kind) in enumerate(steps):
        if kind == "total":
            ax.bar(i, value, width=0.5, color=TOTAL_C)
            running = value
            ax.text(i, value + top * 0.012, f"{num(value, 0)} s", ha="center", va="bottom", fontsize=8.5, color=TEXT)
        else:
            bottom = running + min(value, 0.0)
            ax.bar(i, abs(value), bottom=bottom, width=0.5, color=SAVED_C if value < 0 else ADDED_C)
            ax.text(i, max(running, running + value) + top * 0.012, num(value, 0) if value < 0 else f"+{num(value, 0)}",
                    ha="center", va="bottom", fontsize=8.5, color=TEXT)
            running += value
        if i + 1 < len(steps):
            ax.plot([i + 0.25, i + 0.75], [running, running], color=TEXT2, linewidth=0.6)
    ax.set_xticks(range(len(steps)), [_wrap(s[0], 12) for s in steps], fontsize=8)
    ax.set_ylim(0, top * 1.1)
    ax.set_ylabel("Wall time (s)", color=TEXT2, fontsize=9)
    handles = [Patch(color=TOTAL_C, label="run total"), Patch(color=SAVED_C, label="time saved"),
               Patch(color=ADDED_C, label="time added")]
    ax.legend(handles=handles, ncol=3, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("From the baseline to the latest run, method by method", loc="left", fontsize=11, color=TEXT, pad=26)
    _style(ax, "y")
    _save(fig, path)


def chart_speedup(runs: list[Run], path: Path) -> None:
    groups = [g for g in GROUPS if g != "Other"]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(groups) + 1.6))
    ys = list(range(len(groups)))[::-1]
    base = runs[0]
    later = runs[1:]
    for k, run in enumerate(later):
        color = SERIES[k % len(SERIES)]
        offset = 0.14 * ((len(later) - 1) / 2 - k)  # dodge the series so equal speedups do not hide each other
        xs = [base.group(g) / run.group(g) if run.group(g) else float("nan") for g in groups]
        dodged = [y + offset for y in ys]
        ax.scatter(xs, dodged, s=70, color=color, edgecolor="white", linewidth=2, zorder=3, label=run.label)
        if run is runs[-1]:
            for x, y in zip(xs, dodged, strict=True):
                ax.text(x * 1.1, y, f"{x:.2f}×", fontsize=8.5, color=TEXT, va="center")
    ax.axvline(1, color=TEXT2, linewidth=0.8)
    ax.set_xscale("log")
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100)]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.set_xlim(0.5, 100)
    ax.set_yticks(ys, groups)
    ax.set_ylim(-0.6, len(groups) - 0.2)
    ax.set_xlabel(f"Speedup against “{base.label}” (log scale; 1× = unchanged)", color=TEXT2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("Speedup of each part of the pipeline", loc="left", fontsize=11, color=TEXT, pad=26)
    _style(ax)
    _save(fig, path)


def _vtune_label(run: Run) -> str:
    return f"{_wrap(run.label, 24)}\n(first {num(run.vtune.window, 0)} s)"


def chart_vtune_threads(runs: list[Run], path: Path) -> bool:
    prof = [r for r in runs if r.vtune is not None and r.vtune.threads is not None]
    if not prof:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.8 * len(prof) + 1.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ys = list(range(len(prof)))[::-1]
    colors = {k: (OTHER if k == "Other threads" else SERIES[i]) for i, k in enumerate(THREAD_KINDS)}
    for ax, col, title in ((axes[0], "cpu", "CPU time (s)"), (axes[1], "spin", "of which spin-waiting (s)")):
        for y, run in zip(ys, prof, strict=True):
            kinds = run.vtune.by_kind()
            left = 0.0
            for k in THREAD_KINDS:
                if k in kinds.index:
                    w = float(kinds.loc[k, col])
                    ax.barh(y, w, left=left, height=0.46, color=colors[k], edgecolor="white", linewidth=1.5)
                    left += w
            ax.text(left, y, f"  {num(left, 0)}", va="center", fontsize=8.5, color=TEXT)
        ax.set_xlabel(title, color=TEXT2, fontsize=9)
        ax.margins(x=0.16)
        _style(ax)
    axes[0].set_yticks(ys, [_vtune_label(r) for r in prof])
    present = [k for k in THREAD_KINDS if any(k in r.vtune.by_kind().index for r in prof)]
    axes[0].legend(handles=[Patch(color=colors[k], label=k) for k in present], ncol=3, frameon=False, fontsize=8.5,
                   loc="lower left", bbox_to_anchor=(0, 1.0))
    axes[0].set_title("VTune: CPU time by thread (profiled window only)", loc="left", fontsize=11, color=TEXT, pad=46)
    _save(fig, path)
    return True


def chart_vtune_modules(runs: list[Run], path: Path) -> bool:
    prof = [r for r in runs if r.vtune is not None and r.vtune.modules is not None]
    if not prof:
        return False
    cats = [c for c, _ in MODULE_CATS] + ["Other"]
    colors = {c: (OTHER if c == "Other" else SERIES[i]) for i, c in enumerate(cats)}
    fig, ax = plt.subplots(figsize=(10.5, 0.8 * len(prof) + 2.1))
    ys = list(range(len(prof)))[::-1]
    xmax = max(float(r.vtune.by_module_cat().sum()) for r in prof) * 1.1
    for y, run in zip(ys, prof, strict=True):
        s = run.vtune.by_module_cat()
        left = 0.0
        for c in cats:
            if c in s.index:
                w = float(s[c])
                ax.barh(y, w, left=left, height=0.46, color=colors[c], edgecolor="white", linewidth=1.5)
                if w >= 0.07 * xmax:
                    ax.text(left + w / 2, y, f"{100 * w / s.sum():.0f} %", ha="center", va="center", fontsize=8.5,
                            color="#0b0b0b" if colors[c] in DARK_LABEL_ON else "white")
                left += w
        ax.text(left, y, f"  {num(left, 0)} s", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(ys, [_vtune_label(r) for r in prof])
    ax.set_xlim(0, xmax)
    ax.set_xlabel("CPU time (s); labels: share of that profile", color=TEXT2, fontsize=9)
    present = [c for c in cats if any(c in r.vtune.by_module_cat().index for r in prof)]
    ax.legend(handles=[Patch(color=colors[c], label=c) for c in present], ncol=3, frameon=False, fontsize=8.5,
              loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("VTune: CPU time by library (profiled window only)", loc="left", fontsize=11, color=TEXT, pad=60)
    _style(ax)
    _save(fig, path)
    return True


# --------------------------------------------------------------------------- attribution

@dataclass
class Bucket:
    step: str
    methods: list[Method]
    families: list[str]
    stages: list[str]
    before: float
    after: float

    @property
    def label(self) -> str:
        if not self.methods:
            return "unchanged stages (noise)"
        return " + ".join(m.short for m in self.methods)


def attribute(prev: Run, cur: Run, step: str) -> list[Bucket]:
    """Split the change between two runs into one bucket per set of methods that changed."""
    changed = [m for m in METHODS if m.on(prev.config) != m.on(cur.config)]
    by_set: dict[tuple[str, ...], list[str]] = {}
    for fam in FAMILIES:
        keys = tuple(m.key for m in changed if fam in m.families)
        by_set.setdefault(keys, []).append(fam)
    buckets = []
    for keys, fams in by_set.items():
        names = [n for n in dict.fromkeys([*prev.stages, *cur.stages]) if family(n) in fams]
        before = sum(prev.wall(n) for n in names)
        after = sum(cur.wall(n) for n in names)
        buckets.append(Bucket(step, [m for m in changed if m.key in keys], fams, names, before, after))
    with_methods = [b for b in buckets if b.methods]
    # the noise bucket also absorbs the time outside any stage, so the waterfall closes on the run totals
    noise = next((b for b in buckets if not b.methods), None) or Bucket(step, [], [], [], 0.0, 0.0)
    noise.after = noise.before + (cur.total - prev.total) - sum(b.after - b.before for b in with_methods)
    return [*with_methods, noise]


# --------------------------------------------------------------------------- report

def default_learnings() -> str:
    return """### 6.1 What the three full augmented runs of 28–29 Nov 2026 taught us

* **4.59× in two steps, with the same answers.** The baseline took 14,862 s (4.1 h). The C++/OpenMP extraction,
  binary feature tables and RFE on all cores halved it to 7,557 s (1.97×). Phase A halved it again to 3,236 s (2.34×). The
  CV and hold-out F1 are the same in all three runs. The first step changes the features within rtol 1e-9 (8 of 182,912
  tiles differ); Phase A is bit-identical to the run before it.
* **Every speedup moves the bottleneck.** In the baseline the time was spread over the model (38 %), RFE (24 %),
  extraction (20 %) and the CSV files (11 %). After the first step the untouched SVC was 67 % of the run. After Phase A the
  final SVC fit alone is half of it, then RFE (21.5 %) and extraction (14 %).
* **Removing work beat adding workers.** Without libsvm's internal calibration, each CV fold costs 3.2× less (A1). On
  this laptop 12 parallel workers give only about 3–3.4× (2 P-cores + 8 E-cores sharing a 15 W limit), so removing work gains
  more than spreading it.
* **Storage was a performance problem, not only a disk problem.** Writing and reading the CSV feature tables took 1,637 s;
  the `.npz` tables took 42 s (39×).
* **The critical path is now one serial libsvm fit.** The final SVC fit took 1,616 s of the 1,652 s model stage, and for its
  last 650 s or so it ran alone while 11 workers sat idle. B1 (calibrate from the CV folds) is the next lever.
* **VTune shows that spin moved rather than disappeared.** With OpenCV serial (A5), the 922 s its idle pool spun are gone,
  but the OpenMP workers' spin rose from 804 s to 1,711 s, so the total spin did not change. Both pools were waiting for
  the serial Python step (edge and shape) on the main thread. A6 targets that step.
* **The Python baseline was bound to one core.** VTune: 1.2 CPUs busy on average, the main thread doing all the work in
  NumPy, scikit-image, the interpreter and OpenCV. The optimised runs keep 8.1–8.2 CPUs busy in their profiled
  windows (extraction and RFE).
* **What changed at each step, technical and functional,** including Phase B (implemented, not measured yet):
  [RESULTS.md, section 6.4](RESULTS.md).
* **Caveats.** One run each, all under VTune, on an uncontrolled laptop. Controlled timings without the profiler are still
  to do.
"""


def build(runs: list[Run], out: Path, repeats: list[Run] | None = None) -> str:
    repeats = repeats or []
    figdir = out.parent / "figures"
    stem = out.stem.lower()
    fig = {k: figdir / f"{stem}_{k}.png" for k in ("totals", "parts", "waterfall", "speedup", "vtune_threads",
                                                   "vtune_modules")}
    rel = {k: f"figures/{p.name}" for k, p in fig.items()}
    base, last = runs[0], runs[-1]
    dataset = base.entry.get("dataset", "?")
    images = base.entry.get("images", {})
    L: list[str] = []
    add = L.append

    add(f"# Performance report: {dataset} images ({num(images.get('train') or 0, 0)} train + "
        f"{num(images.get('test') or 0, 0)} test), {len(runs)} runs")
    add("")
    add(f"> Generated by `tools/analysis/performance_report.py` on {datetime.now():%Y-%m-%d %H:%M} from "
        "`final/run_history.jsonl`, each run's `run.json` and `run.log`, and the VTune exports next to each profiled run. "
        "Rebuild with `python tools/analysis/performance_report.py --runs <run_id> ... --labels <label> ...` "
        "(the first run is the baseline). Sections 1–5 are overwritten; section 6, **Learnings**, is kept.")
    add("")

    # ---- headline
    add("## Summary")
    add("")
    same = last.entry.get("f1") == base.entry.get("f1") and last.entry.get("cv") == base.entry.get("cv")
    rows = [
        ["Run", f"{base.label} ({short_id(base)})", f"{last.label} ({short_id(last)})", ""],
        ["Wall time", f"{num(base.total, 0)} s ({hours(base.total)})", f"{num(last.total, 0)} s ({hours(last.total)})",
         f"**{pct(last.total, base.total)} ({speed(base.total, last.total)} faster)**"],
        ["Hold-out F1", f"{base.entry.get('f1', 0):.4f}", f"{last.entry.get('f1', 0):.4f}",
         "identical" if base.entry.get("f1") == last.entry.get("f1") else
         f"{last.entry.get('f1', 0) - base.entry.get('f1', 0):+.4f}"],
        ["Peak memory (main process)", f"{base.entry.get('peak_rss_mb', 0) / 1000:.1f} GB",
         f"{last.entry.get('peak_rss_mb', 0) / 1000:.1f} GB", ""],
    ]
    L += md_table(["", "Baseline", "Latest", "Change"], rows, "llll")
    add("")
    steps_txt = "; ".join(f"{r.label}: {num(r.total, 0)} s ({speed(prev.total, r.total)} against the run before)"
                          for prev, r in zip(runs, runs[1:], strict=False))
    add(f"Each step: {steps_txt}. CV and hold-out F1 {'are the same in the baseline and the latest run' if same else 'changed; see 3.6'}.")
    add("")
    if repeats:
        walls = [last.total] + [r.total for r in repeats]
        med = statistics.median(walls)
        add(f"The latest configuration ran {len(walls)} times: {num(min(walls), 0)}–{num(max(walls), 0)} s, median "
            f"{num(med, 0)} s ({speed(base.total, med)} against the baseline); the tables use the first run (see 3.7).")
        add("")
    chart_totals(runs, fig["totals"])
    add(f"![Wall time per run]({rel['totals']})")
    add("")

    # ---- 1. runs considered
    add("## 1. Runs considered")
    add("")
    rows = []
    for i, r in enumerate(runs):
        imgs = r.entry.get("images", {})
        rows.append([str(i + 1), f"**{r.label}**", short_id(r), f"{r.started.astimezone():%d %b %H:%M}",
                     f"`{Path(str(r.entry.get('config', ''))).as_posix()}`", r.entry.get("profiler", "none"),
                     f"{num(imgs.get('train') or 0, 0)} + {num(imgs.get('test') or 0, 0)}", num(r.total),
                     "–" if i == 0 else pct(r.total, runs[i - 1].total), "–" if i == 0 else speed(base.total, r.total),
                     f"{r.entry.get('f1', 0):.4f}", f"{r.entry.get('peak_rss_mb', 0) / 1000:.1f}",
                     f"`{r.entry.get('machine', {}).get('git_commit', '?')}`", preflight_state(r)])
    L += md_table(["#", "Label", "Run", "Started", "Config", "Profiler", "Images", "Wall (s)", "vs previous",
                   "Speedup vs baseline", "Hold-out F1", "Peak RSS (GB)", "Commit", "Machine state (preflight)"],
                  rows, "llllllrrrrrrll")
    add("")
    add("### Summary of each run")
    add("")
    for i, r in enumerate(runs):
        shares = sorted(((r.group(g), g) for g in GROUPS), reverse=True)[:3]
        slowest = max(r.stages.values(), key=lambda s: float(s["wall_s"]))
        methods = ", ".join(f"{m.key} ({m.short})" if m.short != m.key else m.key for m in r.methods) or "none"
        cv = r.entry.get("cv") or {}
        prof = ""
        if r.vtune is not None:
            prof = (f" VTune result `{r.vtune.name}` covers the first {num(r.vtune.window, 0)} s "
                    f"({100 * r.vtune.window / r.total:.0f} % of the run).")
        change = "" if i == 0 else (f" Against the run before: {pct(r.total, runs[i - 1].total)} "
                                    f"({speed(runs[i - 1].total, r.total)}).")
        add(f"* **{i + 1}. {r.label}** ({short_id(r)}, profiler: {r.entry.get('profiler') or 'none'}): "
            f"**{num(r.total, 0)} s ({hours(r.total)})**.{change} Largest parts: "
            + ", ".join(f"{g} {100 * w / r.total:.1f} %" for w, g in shares)
            + f". Slowest stage: `{slowest['name']}` {num(float(slowest['wall_s']), 0)} s. Methods on: {methods}. "
            f"Hold-out F1 {r.entry.get('f1', 0):.4f}; CV "
            + ", ".join(f"{k} {v:.4f}" for k, v in cv.items())
            + f". Peak memory {r.entry.get('peak_rss_mb', 0) / 1000:.1f} GB.{prof}")
    add("")

    # ---- 2. what every run does
    add("## 2. What every run does")
    add("")
    add("Every `run-all` runs five commands in order on the same images. Each command is split into stages, and every stage "
        "is timed (wall and CPU time, peak memory) and written to the run's `run.json`. The methods in section 3 change *how* "
        "a stage runs, never *what* it computes.")
    add("")
    add("```mermaid")
    add("flowchart LR")
    add('  A["extract<br/>images → 64 tiles × 3,290 features"] --> B["label<br/>class of every tile"]')
    add('  B --> C["train<br/>selection → sampling → scaling → PCA → CV + fits → evaluate"]')
    add('  C --> D["predict<br/>label every tile + margin rule → 8 × 8 grid"]')
    add('  D --> E["mark<br/>overlays on the test images"]')
    add("```")
    add("")
    names = merged_stage_order(runs)
    rows = [[f"`{n}`", n.split(".")[0], stage_info(n), stage_group(n)] for n in names]
    L += md_table(["Stage", "Command", "What it does", "Part of the pipeline (sections 3–4)"], rows, "llll")
    add("")
    add("**What each run leaves behind:** `run.json` (every stage with its details), `run.log`, `summary.md` in "
        "`results/<preset>/<dataset>/runs/<run_id>/`; one line in `final/run_history.jsonl`; the rebuilt `final/RESULTS.md`; "
        "the outputs (`group_03_output.csv`, predictions, overlays, model bundle). With `--profiler vtune` also a VTune "
        "result in `results/profiling/<session>/08_vtune/`.")
    add("")
    add("**Methods switched on in each run** (read from the configuration in each `run.json`):")
    add("")
    # every implemented method, so the ones not used in these runs show as –
    rows = [[f"**{m.key}**", m.what, m.setting] + ["✓" if m.on(r.config) else "–" for r in runs]
            for m in METHODS]
    L += md_table(["Method", "What it changes", "Setting"] + [f"{i + 1}. {r.label}" for i, r in enumerate(runs)],
                  rows, "lll" + "c" * len(runs))
    add("")

    # ---- 3. improvements
    add("## 3. How each method improved the run")
    add("")
    add("### 3.1 Time by part of the pipeline")
    add("")
    header = ["Part"]
    for i, r in enumerate(runs):
        header += [f"{i + 1}. {r.label} (s)", "Share"]
    header += [f"{i + 1} vs {i}" for i in range(1, len(runs))]
    rows = []
    for g in GROUPS:
        row = [g]
        for r in runs:
            row += [num(r.group(g)), f"{100 * r.group(g) / r.total:.1f} %"]
        row += [f"{pct(cur.group(g), prev.group(g))} ({speed(prev.group(g), cur.group(g))})"
                for prev, cur in zip(runs, runs[1:], strict=False)]
        rows.append(row)
    row = ["**Total**"]
    for r in runs:
        row += [f"**{num(r.total)}**", ""]
    row += [f"**{pct(cur.total, prev.total)} ({speed(prev.total, cur.total)})**"
            for prev, cur in zip(runs, runs[1:], strict=False)]
    rows.append(row)
    L += md_table(header, rows)
    add("")
    chart_parts(runs, fig["parts"])
    add(f"![Time by part of the pipeline]({rel['parts']})")
    add("")

    add("### 3.2 Step by step: which method saved how much")
    add("")
    add("Between two runs, each stage is credited to the methods that changed and act on it. Stages no changed method "
        "touches, and the time outside any stage, form the *unchanged stages (noise)* bar: that is the run-to-run "
        "variation of an uncontrolled machine.")
    add("")
    steps: list[tuple[str, float, str]] = [(f"1. {base.label}", base.total, "total")]
    rows = []
    for i, (prev, cur) in enumerate(zip(runs, runs[1:], strict=False), start=1):
        for b in attribute(prev, cur, f"{i} → {i + 1}"):
            steps.append((b.label, b.after - b.before, "delta"))
            what = "; ".join(m.what for m in b.methods) or "nothing changed here"
            stages = ", ".join(f"`{n}`" for n in b.stages) if b.methods else ", ".join(FAMILIES[f] for f in b.families) + ", time outside stages"
            res = "; ".join(dict.fromkeys(m.results for m in b.methods)) or "–"
            saved = b.after - b.before
            rows.append([b.step, f"**{b.label}**", what, stages, num(b.before), num(b.after),
                         num(saved) if saved < 0 else f"+{num(saved)}",
                         pct(b.after, b.before), speed(b.before, b.after), res])
        steps.append((f"{i + 1}. {cur.label}", cur.total, "total"))
    chart_waterfall(steps, fig["waterfall"])
    add(f"![Waterfall from the baseline to the latest run]({rel['waterfall']})")
    add("")
    L += md_table(["Step", "Method", "What it changes", "Stages", "Before (s)", "After (s)", "Saved (s)", "Change",
                   "Speedup", "Results"], rows, "llllrrrrrl")
    add("")

    if len(runs) > 1:
        add("### 3.3 Speedup of each part against the baseline")
        add("")
        chart_speedup(runs, fig["speedup"])
        add(f"![Speedup of each part]({rel['speedup']})")
        add("")
        rows = [[g] + [speed(base.group(g), r.group(g)) for r in runs[1:]] for g in GROUPS if g != "Other"]
        rows.append(["**Whole run**"] + [f"**{speed(base.total, r.total)}**" for r in runs[1:]])
        L += md_table(["Part"] + [f"{i + 2}. {r.label}" for i, r in enumerate(runs[1:])], rows)
        add("")

    add("### 3.4 Every stage")
    add("")
    rows = []
    for n in names:
        vals = [r.wall(n) if n in r.stages else None for r in runs]
        prev_v, last_v = (vals[-2] if len(vals) > 1 else None), vals[-1]
        rows.append([f"`{n}`"] + ["–" if v is None else num(v) for v in vals]
                    + ["–" if prev_v is None or last_v is None else pct(last_v, prev_v)])
    L += md_table(["Stage"] + [f"{i + 1}. {r.label} (s)" for i, r in enumerate(runs)]
                  + [f"{len(runs)} vs {len(runs) - 1}"], rows)
    add("")
    add("A stage that is missing in one run was renamed by a method: with A2, `train.models` replaces "
        "`train.cv.*` and `train.fit.*`.")
    add("")

    add("### 3.5 Throughput and parallelism")
    add("")
    add(throughput_table(runs))
    add("")

    add("### 3.6 Results check")
    add("")
    rows = []
    keys = list(dict.fromkeys(k for r in runs for k in (r.entry.get("cv") or {})))
    for i, r in enumerate(runs):
        cv = r.entry.get("cv") or {}
        prev = runs[i - 1] if i else None
        same_prev = "–" if prev is None else compare_scores(prev, r)
        rows.append([f"{i + 1}. {r.label}", str(r.entry.get("best_model", "?"))]
                    + [f"{cv[k]:.10f}" if k in cv else "–" for k in keys]
                    + [f"{r.entry.get('f1', 0):.10f}", f"{(r.entry.get('in_sample') or {}).get('f1_weighted', 0):.10f}",
                       same_prev])
    L += md_table(["Run", "Best model"] + [f"CV F1 {k}" for k in keys] + ["Hold-out F1", "In-sample F1",
                                                                         "Same as the run before?"], rows,
                  "ll" + "r" * (len(keys) + 2) + "l")
    add("")
    add("The record keeps F1 scores, not the predictions. Bit-identical outputs (`group_03_output.csv`, predictions, "
        "overlays) were checked separately; see `runbook/RESULTS_LOG.md`.")
    add("")

    if repeats:
        add("### 3.7 Repeats of the latest configuration")
        add("")
        add(repeats_section(runs, repeats))
        add("")

    # ---- 4. VTune
    add("## 4. What VTune shows")
    add("")
    prof = [r for r in runs if r.vtune is not None]
    hw_runs = [r for r in runs + repeats if r.hw]
    if not prof and not hw_runs:
        add("None of these runs was made with `--profiler vtune`.")
        add("")
    elif prof:
        add("VTune (Hotspots, software sampling) records which thread and which library used the CPU. Each profile below "
            "covers only the start of its run, because VTune stops collecting at 1,000 MB of data by default; the stage "
            "times in section 3 cover the whole run. CPU-time totals of different profiles cover different stages, so "
            "compare shares and per-thread patterns, not totals.")
        add("")
        rows = []
        for r in prof:
            v = r.vtune
            rows.append([r.label, f"`{v.prefix.relative_to(ROOT).as_posix()}`", num(v.window, 0),
                         f"{100 * v.window / r.total:.0f} %", coverage(r), num(v.cpu, 0), num(v.effective, 0),
                         num(v.spin, 0), f"{100 * v.spin / v.cpu:.0f} %" if v.cpu else "–",
                         f"{v.cpu / v.elapsed:.1f}" if v.elapsed else "–"])
        L += md_table(["Run", "VTune result", "Covered (s)", "Of the run", "Stages covered", "CPU time (s)",
                       "Effective (s)", "Spin (s)", "Spin share", "CPUs busy (avg)"], rows, "llrrlrrrrr")
        add("")
        add("### 4.1 CPU time by thread")
        add("")
        if chart_vtune_threads(runs, fig["vtune_threads"]):
            add(f"![VTune CPU time by thread]({rel['vtune_threads']})")
        else:
            add("No `_threads.csv` export next to these VTune results (export loop: runbook/05a_vtune.md).")
        add("")
        header = ["Threads"]
        for r in prof:
            header += [f"{r.label}: CPU (s)", "spin (s)"]
        rows = []
        kinds = {r.run_id: r.vtune.by_kind() for r in prof}
        for k in THREAD_KINDS:
            if not any(k in kinds[r.run_id].index for r in prof):
                continue
            row = [k]
            for r in prof:
                t = kinds[r.run_id]
                row += ([num(float(t.loc[k, "cpu"]), 0), num(float(t.loc[k, "spin"]), 0)] if k in t.index
                        else ["–", "–"])
            rows.append(row)
        L += md_table(header, rows)
        add("")
        add("Thread names come from VTune: `func@0x1400012a0` is the Python main thread, `func@0x18002cd00` Python "
            "`threading` threads (image prefetch, joblib threads of the RFE forest), `func@0x184060af4` OpenCV's pool, and "
            "the unnamed `Thread (TID …)` the OpenMP workers. *Worker processes* are child `python.exe` processes "
            "(the process pools of A2 and A3).")
        add("")
        add("### 4.2 CPU time by library")
        add("")
        if chart_vtune_modules(runs, fig["vtune_modules"]):
            add(f"![VTune CPU time by library]({rel['vtune_modules']})")
        else:
            add("No `_modules.csv` export next to these VTune results.")
        add("")
        cats = [c for c, _ in MODULE_CATS] + ["Other"]
        rows = []
        mods = {r.run_id: r.vtune.by_module_cat() for r in prof}
        for c in cats:
            if any(c in mods[r.run_id].index for r in prof):
                row = [c]
                for r in prof:
                    s = mods[r.run_id]
                    row += [f"{num(float(s[c]), 0)} ({100 * float(s[c]) / float(s.sum()):.0f} %)" if c in s.index else "–"]
                rows.append(row)
        L += md_table(["Library group"] + [f"{r.label} (s)" for r in prof], rows)
        add("")
        add("### 4.3 Top hotspots")
        add("")
        for r in prof:
            if not r.vtune.hotspots:
                continue
            add(f"**{r.label}** (`{r.vtune.name}`):")
            add("")
            L += md_table(["Function", "Module", "CPU (s)", "Share"],
                          [[f"`{f}`", f"`{m}`", num(c, 0), p.replace("%", " %")] for f, m, c, p in r.vtune.hotspots], "llrr")
            add("")
        add(vtune_notes(prof))
        add("")
    if hw_runs:
        add("### 4.4 Hardware-event analyses")
        add("")
        add(hw_section(hw_runs))
        add("")

    # ---- 5. caveats
    add("## 5. How far to trust these numbers")
    add("")
    profilers = {r.entry.get("profiler", "none") for r in runs}
    if profilers - {"none", None}:
        add(f"* **Profiler overhead:** runs made under {', '.join(sorted(p for p in profilers if p and p != 'none'))} "
            "include the profiler's cost. They compare with each other, not with unprofiled runs.")
    add("* **One run each:** single timings on this laptop vary by up to about 20 % for unchanged stages "
        "(`runbook/RESULTS_LOG.md`). Speedups far above that are real; small ones need repeated, controlled runs "
        "(1 warm-up + 3 repeats, median, `preflight.py` clean).")
    if repeats:
        walls = [last.total] + [r.total for r in repeats]
        add(f"* **Repeats:** the latest configuration ran {len(walls)} times, {num(min(walls), 0)}–{num(max(walls), 0)} s "
            f"(the slowest {pct(max(walls), min(walls))} against the fastest), each under a different VTune analysis. "
            "The spread mixes the cost of each analysis with the machine state (3.7).")
    states = [f"{r.label}: {preflight_state(r)}" for r in runs]
    add("* **Machine state:** " + "; ".join(states) + ".")
    add("* **Memory:** peak RSS covers the main process only; the worker processes of A2 / A3 are not counted.")
    add("")
    return "\n".join(L) + "\n"


def merged_stage_order(runs: list[Run]) -> list[str]:
    """Every stage of every run in pipeline order: a stage new in a later run goes before its successor there."""
    merged: list[str] = []
    for run in runs:
        names = list(run.stages)
        for i, name in enumerate(names):
            if name in merged:
                continue
            nxt = next((n for n in names[i + 1:] if n in merged), None)
            merged.insert(merged.index(nxt) if nxt else len(merged), name)
    return merged


def compare_scores(prev: Run, cur: Run) -> str:
    def scores(r: Run) -> dict[str, float]:
        out = {f"CV {k}": v for k, v in (r.entry.get("cv") or {}).items()}
        out["hold-out"] = r.entry.get("f1")
        out["in-sample"] = (r.entry.get("in_sample") or {}).get("f1_weighted")
        return out

    a, b = scores(prev), scores(cur)
    diff = [k for k in b if a.get(k) != b.get(k)]
    if not diff:
        return "identical (every digit)"
    same = [k for k in b if k not in diff]
    text = "; ".join(f"{k} {b[k] - a[k]:+.1e}" if a.get(k) is not None and b.get(k) is not None else f"{k} changed"
                     for k in diff)
    return (f"{', '.join(same)} identical; " if same else "") + text


def coverage(run: Run) -> str:
    v = run.vtune
    if v is None or not run.stage_times:
        return "–"
    full = [n for n, (s, e) in run.stage_times.items() if e <= v.window]
    part = [(n, s, e) for n, (s, e) in run.stage_times.items() if s < v.window < e]
    text = f"`{full[0]}` … `{full[-1]}`" if full else ""
    if part:
        n, s, e = part[0]
        text += ("; then " if text else "") + f"`{n}` for {num(v.window - s, 0)} of {num(e - s, 0)} s"
    return text or "–"


def throughput_table(runs: list[Run]) -> str:
    def per(r: Run, stage: str, count_key: str) -> str:
        n, w = r.detail(stage, count_key), r.wall(stage)
        return f"{n / w:,.1f}" if n and w else "–"

    def cpu_per_image(r: Run) -> str:
        v = extraction_cpu_per_image(r)
        return f"{v:.2f}" if v else "–"

    def busy(r: Run, stage: str) -> str:
        s = r.stages.get(stage)
        return f"{float(s['cpu_s']) / float(s['wall_s']):.1f}" if s and float(s["wall_s"]) else "–"

    def model_busy(r: Run) -> str:
        s = r.stages.get("train.models")
        if s and s.get("worker_cpu_s"):
            return f"{float(s['worker_cpu_s']) / float(s['wall_s']):.1f}"
        return "not recorded (worker processes)"

    rows = [
        ["Train extraction (images/s)"] + [per(r, "extract.train", "n_images") for r in runs],
        ["Test extraction (images/s)"] + [per(r, "extract.test", "n_images") for r in runs],
        ["Extraction CPU time per image (s)"] + [cpu_per_image(r) for r in runs],
        ["RFE: logical CPUs busy (CPU / wall)"] + [busy(r, "train.selection") for r in runs],
        ["Model stage: logical CPUs busy"] + [model_busy(r) for r in runs],
        ["Train inference (tiles/s)"] + [per(r, "predict.train.infer", "tiles") for r in runs],
        ["Test inference (tiles/s)"] + [per(r, "predict.test.infer", "tiles") for r in runs],
        ["Overlays (images/s)"] + [per(r, "mark.test", "images") for r in runs],
        ["Peak memory, main process (GB)"] + [f"{r.entry.get('peak_rss_mb', 0) / 1000:.1f}" for r in runs],
    ]
    out = md_table(["Measure"] + [f"{i + 1}. {r.label}" for i, r in enumerate(runs)], rows)
    out.append("")
    out.append("Out of 12 logical CPUs (2 P-cores with 2 threads each + 8 E-cores). CPU time of work in worker "
               "processes is not in the stage CPU time; `train.models` records its own (`worker_cpu_s`).")
    return "\n".join(out)


def extraction_cpu_per_image(r: Run) -> float | None:
    n = sum((r.detail(s, "n_images") or 0) for s in ("extract.train", "extract.test"))
    c = sum(float(r.stages.get(s, {}).get("cpu_s", 0)) for s in ("extract.train", "extract.test"))
    return c / n if n else None


def analyses(r: Run) -> str:
    names = (["Hotspots"] if r.vtune is not None else []) + [v.analysis for v in r.hw]
    return ", ".join(names) or (r.entry.get("profiler") or "none")


def repeats_section(runs: list[Run], repeats: list[Run]) -> str:
    base, last = runs[0], runs[-1]
    prev = runs[-2] if len(runs) > 1 else None
    group = [last] + repeats
    parts = [g for g in GROUPS if g not in ("File write / read", "Other")]

    def same_setup(r: Run) -> bool:
        def key(x: Run) -> tuple:
            return ([m.key for m in x.methods], Path(str(x.entry.get("config", ""))).name,
                    x.entry.get("machine", {}).get("git_commit"))
        return key(r) == key(last)

    lines = [f"The latest configuration ({last.label}) was run {len(repeats)} more time{'s' if len(repeats) > 1 else ''}. "
             "Sections 1 to 3.6 use the first run; the repeats show how far one timing can move. Extraction is the "
             "machine-state control, because its code is the same in every run: more CPU time per image means slower "
             "cores (a lower clock), fewer CPUs busy means the pipeline got fewer cores.", ""]
    rows = []
    for r in group:
        cpi = extraction_cpu_per_image(r)
        ext = [r.stages.get(s, {}) for s in ("extract.train", "extract.test")]
        ext_wall = sum(float(s.get("wall_s", 0)) for s in ext)
        busy = sum(float(s.get("cpu_s", 0)) for s in ext) / ext_wall if ext_wall else None
        fold = r.detail("train.models", "slowest_fold_wall_s")  # {model: seconds}
        fold = max(fold.values()) if isinstance(fold, dict) and fold else fold
        rows.append([f"**{r.label}**" if r is last else r.label, short_id(r), f"{r.started.astimezone():%d %b %H:%M}",
                     analyses(r), num(r.total), "–" if r is last else pct(r.total, last.total)]
                    + [num(r.group(g)) for g in parts]
                    + [num(float(fold)) if fold else "–", f"{cpi:.2f}" if cpi else "–",
                       f"{busy:.1f}" if busy else "–", f"{r.entry.get('peak_rss_mb', 0) / 1000:.1f}",
                       "–" if r is last else compare_scores(last, r),
                       "–" if r is last else ("yes" if same_setup(r) else "**no**")])
    lines += md_table(["Run", "Run id", "Started", "VTune analysis", "Wall (s)", "vs first"] + [f"{g} (s)" for g in parts]
                      + ["Slowest CV fold (s)", "Extraction CPU per image (s)", "Extraction CPUs busy", "Peak RSS (GB)",
                         "Scores vs first", "Same preset, methods, commit"], rows, "llll" + "r" * (len(parts) + 6) + "ll")
    walls = [r.total for r in group]
    med = statistics.median(walls)
    text = (f"Wall time {num(min(walls), 0)}–{num(max(walls), 0)} s (the slowest {pct(max(walls), min(walls))} against "
            f"the fastest), median {num(med, 0)} s.")
    if len(runs) > 1:
        tail = (f" and {speed(prev.total, med)} against the run before ({prev.label})"
                if prev is not None and prev is not base else "")
        text += f" With the median instead of the first run, the latest configuration is {speed(base.total, med)} " \
                f"against the baseline{tail}."
    lines += ["", text]
    return "\n".join(lines)


def hw_section(hw_runs: list[Run]) -> str:
    lines = ["These analyses read the CPU's hardware performance counters through VTune's sampling driver, instead of "
             "sampling call stacks in software like Hotspots. Values are copied from each result's summary "
             "(`<prefix>_summary.txt`); how the collection ended comes from its log (`<prefix>_collection_log.txt`).", ""]
    rows = []
    for r in hw_runs:
        for v in r.hw:
            lead = (r.started - v.start).total_seconds()
            covered = min(v.window, r.total)
            after = v.elapsed - lead - r.total
            ended = v.ended() + (f"; ran {num(after, 0)} s past the end of the run" if after > 60 else "")
            rows.append([r.label, v.analysis, f"`{v.prefix.relative_to(ROOT).as_posix()}`", num(covered, 0),
                         f"{100 * covered / r.total:.0f} %", ended]
                        + [(v.metric(labels) or "–").replace("%", " %") for _, labels in HW_METRICS]
                        + [v.metrics.get("Result Size", "–")])
    lines += md_table(["Run", "Analysis", "Export", "Covered (s)", "Of the run", "Collection ended"]
                      + [c for c, _ in HW_METRICS] + ["Result size"], rows, "lllrrl" + "l" * (len(HW_METRICS) + 1))
    results = [(r, v) for r in hw_runs for v in r.hw]
    zero = [(r, v) for r, v in results if v.core_counters_zero]
    if zero:
        who = ("**None of these results has data from the CPU cores' own counters.**" if len(zero) == len(results) else
               "**No data from the CPU cores' own counters in** " + ", ".join(f"{r.label} ({v.analysis})" for r, v in zero)
               + ".")
        lines += ["", f"{who} Every core metric (utilisation, CPI, frequency, memory bound) reads 0. Values that do not "
                  "come from the cores' counters (DRAM bandwidth, GPU) are kept where the summary has them. Hardware event "
                  "sampling needs Memory Integrity (HVCI) off; see `runbook/05a_vtune.md`, 5a.5."]
    return "\n".join(lines)


def vtune_notes(prof: list[Run]) -> str:
    lines = ["**Reading the profiles:**", ""]
    for r in prof:
        kinds = r.vtune.by_kind()
        if kinds.empty:
            continue
        top = kinds["cpu"].idxmax()
        spin_top = kinds["spin"].idxmax()
        lines.append(f"* **{r.label}:** {r.vtune.cpu / r.vtune.elapsed:.1f} logical CPUs busy on average; the most CPU "
                     f"time went to *{top}* ({num(float(kinds.loc[top, 'cpu']), 0)} s). Spin {num(r.vtune.spin, 0)} s "
                     f"({100 * r.vtune.spin / r.vtune.cpu:.0f} %), most of it in *{spin_top}* "
                     f"({num(float(kinds.loc[spin_top, 'spin']), 0)} s).")
    return "\n".join(lines)


def keep_learnings(out: Path, runs: list[Run]) -> str:
    if out.exists():
        text = out.read_text(encoding="utf-8")
        if NOTES_START in text and NOTES_END in text:
            return text[text.index(NOTES_START): text.index(NOTES_END) + len(NOTES_END)]
    first = default_learnings() if [r.run_id for r in runs] == list(DEFAULT_RUNS) else ""
    return (f"{NOTES_START}\n{first}\n_Add your own learnings here. This section is kept when the "
            f"report is rebuilt; everything outside the two markers is overwritten._\n{NOTES_END}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), help="run ids, baseline first")
    parser.add_argument("--labels", nargs="+", help="one short label per run (default: the run ids)")
    parser.add_argument("--repeats", nargs="*", help="more runs of the latest configuration, shown in 3.7 (default with "
                        "the default runs: the three Phase B repeats of 30 Nov 2026; give it without ids for none)")
    parser.add_argument("--out", type=Path, default=ROOT / "final" / "PERFORMANCE_REPORT.md")
    args = parser.parse_args()
    if args.labels and len(args.labels) != len(args.runs):
        parser.error("give one label per run")
    labels = args.labels or (list(DEFAULT_LABELS) if args.runs == list(DEFAULT_RUNS) else list(args.runs))
    out = args.out if args.out.is_absolute() else ROOT / args.out
    runs = load_runs(args.runs, labels)
    repeat_ids = (args.repeats if args.repeats is not None
                  else list(DEFAULT_REPEATS) if args.runs == list(DEFAULT_RUNS) else [])
    repeats = load_runs(repeat_ids, [f"{labels[-1]}, repeat {i}" for i in range(1, len(repeat_ids) + 1)])
    body = build(runs, out, repeats)
    text = body + "## 6. Learnings\n\n" + keep_learnings(out, runs) +"\n"
    out.write_text(text, encoding="utf-8")
    figures = sorted((out.parent / "figures").glob(out.stem.lower() + "_*.png"))
    print(f"wrote {out} and {len(figures)} figures in {out.parent / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
