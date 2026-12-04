"""Run summaries and the cumulative results document.

After every recorded CLI run (``runtime.final_report: true``, the default):

1. ``<results>/runs/<run_id>/summary.md``: one page about that run: dataset and image counts,
   profiler, time-to-solution, where the time went, model quality, throughput.
2. ``final/run_history.jsonl``: one compact line per run. This is the durable ledger: ``results/``
   is git-ignored, ``final/`` is committed.
3. ``final/RESULTS.md``: rebuilt from the ledger. Headline numbers per dataset and size, how the
   cost grows with the data, where the time goes, profiler overheads, observations computed from
   the runs, a hand-written *Learnings* section that is kept across rebuilds, and the run history.
   Its header names the machine and links ``final/HARDWARE.md`` (hand-written, never rebuilt) when it exists.

``cricket-detector report`` rebuilds the document; ``--import-runs`` first adds every ``run.json``
under ``results/`` that is not in the ledger yet (runs from before this module existed).
"""

from __future__ import annotations

import json
import logging
import os
import re
import statistics
import sys
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROFILER_ENV = "CRICKET_PROFILER"
LEDGER_NAME = "run_history.jsonl"
REPORT_NAME = "RESULTS.md"
SUMMARY_NAME = "summary.md"
HARDWARE_NAME = "HARDWARE.md"  # hand-written description of the machine; linked when present
PIPELINE_STAGES = ("extract", "label", "train", "predict", "mark")
LEARNINGS_START = "<!-- learnings:start -->"
LEARNINGS_END = "<!-- learnings:end -->"
NOT_RECORDED = "not recorded"
UNPROFILED = ("none", NOT_RECORDED)
GROUPS = (
    "Feature extraction",
    "File write / read",
    "Feature selection",
    "Model CV + fits",
    "Predict, evaluate, mark",
    "Other",
)
# script stem -> profiler, for wrappers that call the CLI in-process
_WRAPPER_PROFILERS = {"profile_cprofile": "cprofile", "profile_memory": "tracemalloc"}
_DATASET_ORDER = {"default": 0, "augmented": 1}
# group names used by older ledger lines -> current name (the I/O group is not only CSV since E1b)
_RENAMED_GROUPS = {"CSV write / read": "File write / read"}
_DEFAULT_LEARNINGS = (
    "_Write here what the runs taught you, in your own words: which stage dominates and why,\n"
    "how the cost grew from the default to the augmented data, what each profiler showed and\n"
    "what it cost, and what you would change first. This section is kept when the document is\n"
    "rebuilt; everything outside the two markers is overwritten._"
)


# --------------------------------------------------------------------------- small helpers
def detect_profiler(explicit: str | None = None, argv0: str | None = None) -> str:
    """``--profiler`` value, else ``$CRICKET_PROFILER``, else the in-process wrapper, else ``none``."""
    for value in (explicit, os.environ.get(PROFILER_ENV)):
        if value and value.strip():
            return value.strip().lower()
    if argv0 is None:
        argv0 = sys.argv[0] if sys.argv else ""
    return _WRAPPER_PROFILERS.get(_stem(argv0), "none")


def stage_group(name: str) -> str:
    """Map a stage name to one of :data:`GROUPS` (the Amdahl view of the pipeline)."""
    if name in ("extract.train", "extract.test"):
        return "Feature extraction"
    if name.endswith((".write", ".read")) or name.startswith("label."):
        return "File write / read"
    if name == "train.selection":
        return "Feature selection"
    if name.startswith(("train.cv.", "train.fit.")) or name == "train.models":
        return "Model CV + fits"  # train.models: CV + fits as one task list (schedule: concurrent)
    if name.startswith(("predict.", "mark.")):
        return "Predict, evaluate, mark"
    return "Other"


def _stem(path: str) -> str:
    return Path(str(path).replace("\\", "/")).stem


def _n(value: Any) -> str:
    return "–" if value is None else f"{int(value):,}"


def _s(value: Any, digits: int = 1) -> str:
    return "–" if value is None else f"{float(value):,.{digits}f}"


def _f1(value: Any) -> str:
    return "–" if value is None else f"{float(value):.4f}"


def _pct(part: float | None, total: float | None) -> str:
    return "–" if not total or part is None else f"{100 * part / total:.1f} %"


def _md(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _ratio(cpu: float | None, wall: float | None) -> float | None:
    return None if cpu is None or not wall else cpu / wall


def _reading(ratio: float | None) -> str:
    if ratio is None:
        return ""
    if ratio >= 1.5:
        return "multi-threaded native code"
    if ratio >= 0.8:
        return "one core busy (serial)"
    if ratio >= 0.5:
        return "partly waiting"
    return "waiting, or work in worker processes"


def _is_serial(ratio: float | None) -> bool:
    return ratio is not None and 0.8 <= ratio < 1.5


def _when(entry: dict) -> str:
    """Start time in the local time zone (run ids use local time too)."""
    started = entry.get("started_utc") or ""
    if not started:
        return "–"
    try:
        return datetime.fromisoformat(started).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return started[:16].replace("T", " ")


def _portable_cli(cli: str, root: Path | None) -> str:
    """Paths inside the repository become relative, others ``…/last/two``: no machine paths in final/."""
    prefix = (root.resolve().as_posix().rstrip("/") + "/").lower() if root is not None else None

    def fix(value: str) -> str:
        path = value.replace("\\", "/")
        if not re.match(r"^(?:[A-Za-z]:/|/)", path):
            return value
        if prefix and path.lower().startswith(prefix):
            return path[len(prefix):] or "."
        return "…/" + "/".join([p for p in path.split("/") if p][-2:])

    tokens = []
    for token in cli.split(" "):
        if "=" in token and not token.startswith("-"):
            key, _, value = token.partition("=")
            tokens.append(f"{key}={fix(value)}")
        else:
            tokens.append(fix(token))
    return " ".join(tokens)


def _cli_cell(entry: dict, limit: int = 110) -> str:
    text = str(entry.get("cli") or "")
    return f"`{_md(text if len(text) <= limit else text[:limit - 1] + '…')}`"


def _rel(path: Path | str | None, root: Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if root is not None:
        try:
            return p.resolve().relative_to(root.resolve()).as_posix()
        except (ValueError, OSError):
            pass
    return p.as_posix()


def _median(values: Iterable[float | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return statistics.median(clean) if clean else None


# --------------------------------------------------------------------------- ledger entries
def _cli_from_argv(argv: Sequence[str]) -> str:
    if not argv:
        return ""
    args = list(argv[1:])
    if _stem(argv[0]) in _WRAPPER_PROFILERS and "--" in args:
        args = args[args.index("--") + 1:]
    return " ".join(["cricket-detector", *args])


def _dataset_info(record: dict, processed: dict[str, int]) -> dict[str, Any]:
    """Dataset block of a run: from the record (new runs) or inferred from its config (old runs)."""
    for candidate in (record.get("dataset"), (record.get("config") or {}).get("dataset")):
        if isinstance(candidate, dict) and candidate.get("name"):
            return dict(candidate)
    config = record.get("config") or {}
    paths, data = config.get("paths") or {}, config.get("data") or {}
    train_dir = str(paths.get("train_images", "")).replace("\\", "/").rstrip("/")
    if train_dir.endswith(("data/raw/augmented/train", "data/augmented/train")):
        name = "augmented"
    elif train_dir.endswith("data/raw/train"):
        name = "default"
    else:
        name = "custom" if train_dir else "unknown"
    train_subset, test_subset = data.get("train_subset"), data.get("test_subset")
    n_train = processed.get("train", train_subset)
    n_test = processed.get("test", test_subset)
    is_all = train_subset is None and test_subset is None
    size = "all" if is_all else (str(n_train + n_test) if n_train and n_test else "?")
    return {"name": name, "img": size, "n_train": n_train, "n_test": n_test,
            "available_train": None, "available_test": None, "selected_by": "config (inferred)"}


def ledger_entry(record: dict, root: Path | None = None, run_json: Path | None = None) -> dict:
    """One compact, JSON-friendly line of ``run_history.jsonl`` for a ``run.json`` record."""
    config = record.get("config") or {}
    stages = [s for s in record.get("stages") or [] if isinstance(s, dict) and s.get("name")]
    processed: dict[str, int] = {}
    for st in stages:
        if st["name"] in ("extract.train", "extract.test") and st.get("n_images") is not None:
            processed[st["name"].split(".")[1]] = int(st["n_images"])
    dataset = _dataset_info(record, processed)
    if processed:
        images = {"train": processed.get("train"), "test": processed.get("test")}
    else:
        images = {"train": dataset.get("n_train"), "test": dataset.get("n_test")}

    groups = {g: 0.0 for g in GROUPS}
    for st in stages:
        groups[stage_group(st["name"])] += float(st.get("wall_s") or 0.0)
    stages_run: list[str] = []
    for st in stages:
        head = st["name"].split(".")[0]
        if head in PIPELINE_STAGES and head not in stages_run:
            stages_run.append(head)

    metrics = record.get("metrics") or {}
    training = metrics.get("training") or {}
    env = record.get("environment") or {}
    argv = record.get("argv") or []
    if record.get("profiler"):
        profiler = str(record["profiler"])
    else:  # records written before profilers were recorded
        profiler = _WRAPPER_PROFILERS.get(_stem(argv[0]) if argv else "", NOT_RECORDED)
    run_dir = run_json.parent if run_json is not None else None
    return {
        "run_id": record.get("run_id"),
        "started_utc": record.get("started_utc"),
        "command": record.get("command"),
        "cli": _portable_cli(record.get("cli") or _cli_from_argv(argv), root),
        "status": record.get("status"),
        "error": record.get("error"),
        "dataset": dataset.get("name"),
        "img": dataset.get("img"),
        "images": images,
        "available": {"train": dataset.get("available_train"), "test": dataset.get("available_test")},
        "profiler": profiler,
        "config": _rel(record.get("config_file") or config.get("source_file"), root),
        "overrides": [_portable_cli(str(o), root)
                      for o in record.get("overrides", config.get("overrides")) or []],
        "stages_run": stages_run,
        "total_wall_s": record.get("total_wall_s"),
        "peak_rss_mb": record.get("peak_rss_mb"),
        "groups": {g: round(v, 3) for g, v in groups.items() if v},
        "stages": [[s["name"], s.get("wall_s"), s.get("cpu_s")] for s in stages],
        "best_model": training.get("best_model"),
        "f1": training.get("holdout_f1_weighted"),
        "cv": training.get("cv"),
        "in_sample": metrics.get("train_metrics"),
        "machine": {
            "processor": env.get("processor"),
            "physical_cores": env.get("cpu_physical_cores"),
            "logical_cores": env.get("cpu_logical_cores"),
            "ram_gb": env.get("ram_total_gb"),
            "python": env.get("python"),
            "git_commit": env.get("git_commit"),
        },
        "run_dir": _rel(run_dir, root),
    }


def read_ledger(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    entries = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("%s:%d: unreadable line skipped", path, line_no)
            continue
        groups = entry.get("groups")
        if isinstance(groups, dict):
            entry["groups"] = {_RENAMED_GROUPS.get(k, k): v for k, v in groups.items()}
        entries.append(entry)
    return entries


def _sort_key(entry: dict) -> tuple[str, str]:
    return entry.get("started_utc") or "", entry.get("run_id") or ""


def upsert_ledger(path: Path, new_entries: Iterable[dict]) -> list[dict]:
    """Add or replace entries (by ``run_id``); the file stays sorted by start time."""
    by_id = {e.get("run_id"): e for e in read_ledger(path)}
    for entry in new_entries:
        by_id[entry.get("run_id")] = entry
    entries = sorted(by_id.values(), key=_sort_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(e, separators=(",", ":"), default=str) + "\n" for e in entries),
                   encoding="utf-8", newline="\n")
    tmp.replace(path)
    return entries


# --------------------------------------------------------------------------- run summary
def _dataset_text(entry: dict) -> str:
    images, available = entry.get("images") or {}, entry.get("available") or {}
    text = f"{entry.get('dataset')} · {_n(images.get('train'))} train + {_n(images.get('test'))} test images"
    if available.get("train") is not None and available.get("test") is not None:
        text += f" (of {_n(available['train'])} + {_n(available['test'])} available)"
    return text


def render_run_summary(record: dict, entry: dict) -> str:
    """Markdown page for one run (``summary.md`` next to its ``run.json``)."""
    total = float(entry.get("total_wall_s") or 0.0)
    machine = entry.get("machine") or {}
    profiler = entry.get("profiler") or "none"
    status = str(entry.get("status")) + (f" ({entry['error']})" if entry.get("error") else "")
    profiler_text = profiler if profiler in UNPROFILED else (
        f"**{profiler}**: the times include the profiler's overhead, so they are not benchmark times")
    config_text = f"`{entry.get('config')}`"
    if entry.get("overrides"):
        config_text += " with " + ", ".join(f"`{o}`" for o in entry["overrides"])
    rows = [
        ("Command", f"`{_md(entry.get('cli'))}`"),
        ("Status", _md(status)),
        ("Dataset", _dataset_text(entry)),
        ("Profiler", profiler_text),
        ("Config", _md(config_text)),
        ("Started", _when(entry)),
        ("Time-to-solution", f"**{total:,.1f} s** ({total / 60:.1f} min)"),
        ("Peak memory (main process)", f"{_s(entry.get('peak_rss_mb'), 0)} MB"),
        ("Machine", _md(f"{machine.get('processor')}, {machine.get('physical_cores')} cores / "
                        f"{machine.get('logical_cores')} threads, {machine.get('ram_gb')} GB RAM, "
                        f"Python {machine.get('python')}, commit {machine.get('git_commit')}")),
        ("Run folder", f"`{entry.get('run_dir')}`"),
    ]
    out = [f"# Run `{entry.get('run_id')}`", "", "| | |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in rows]

    groups = entry.get("groups") or {}
    if groups:
        out += ["", "## Where the time went", "", "| Part of the pipeline | Wall (s) | Share |",
                "|---|---:|---:|"]
        for g in GROUPS:
            if g in groups:
                out.append(f"| {g} | {_s(groups[g])} | {_pct(groups[g], total)} |")

    stages = sorted(record.get("stages") or [], key=lambda s: s.get("wall_s") or 0, reverse=True)
    if stages:
        skip = {"name", "status", "wall_s", "cpu_s", "rss_mb", "peak_rss_mb"}
        out += ["", "## Stages, slowest first", "",
                "| Stage | Wall (s) | Share | CPU/wall | Reading | Details |",
                "|---|---:|---:|---:|---|---|"]
        for st in stages:
            ratio = _ratio(st.get("cpu_s"), st.get("wall_s"))
            details = ", ".join(f"{k}={v}" for k, v in st.items() if k not in skip)
            if st.get("status") not in (None, "success"):
                details = f"**{st.get('status')}** " + details
            out.append(f"| `{st['name']}` | {_s(st.get('wall_s'), 2)} | {_pct(st.get('wall_s'), total)} | "
                       f"{'–' if ratio is None else f'{ratio:.2f}'} | {_reading(ratio)} | {_md(details)} |")
        out += ["", "CPU/wall counts this process only: ≈ 1 is one busy core, above 1 is native threads, "
                "below 1 is waiting or work done in worker processes (the joblib CV)."]

    extract = [s for s in record.get("stages") or [] if s.get("name") in ("extract.train", "extract.test")]
    if extract:
        out += ["", "## Feature extraction throughput", "",
                "| Split | Images | Compute (s) | Images/s | Seconds per image |", "|---|---:|---:|---:|---:|"]
        for st in extract:
            n, secs = st.get("n_images"), st.get("compute_s") or st.get("wall_s")
            per = f"{secs / n:.3f}" if n and secs else "–"
            out.append(f"| {st['name'].split('.')[1]} | {_n(n)} | {_s(secs)} | {_s(st.get('images_per_s'), 2)} | {per} |")

    if entry.get("best_model") or entry.get("in_sample"):
        out += ["", "## Model quality", ""]
        if entry.get("best_model"):
            cv = ", ".join(f"{k} {v:.4f}" for k, v in (entry.get("cv") or {}).items())
            out += [f"* Best model: **{entry['best_model']}**", f"* CV weighted F1: {cv or '–'}",
                    f"* Hold-out weighted F1: **{_f1(entry.get('f1'))}** (optimistic: selection, SMOTE and "
                    "PCA are fitted before the split, as in Sem-1; copies of one augmented photo can land "
                    "on both sides)"]
        if entry.get("in_sample"):
            m = entry["in_sample"]
            out.append(f"* In-sample, all training tiles: accuracy {_f1(m.get('accuracy'))}, weighted F1 "
                       f"{_f1(m.get('f1_weighted'))}, macro F1 {_f1(m.get('f1_macro'))}")
    out += ["", "_Written by `cricket-detector` at the end of the run. All runs: `final/RESULTS.md`._", ""]
    return "\n".join(out)


def write_run_summary(record: dict, entry: dict, run_dir: Path) -> Path:
    path = run_dir / SUMMARY_NAME
    path.write_text(render_run_summary(record, entry), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- the results document
def _is_full(entry: dict) -> bool:
    return (entry.get("command") == "run-all" and entry.get("status") == "success"
            and set(PIPELINE_STAGES) <= set(entry.get("stages_run") or []))


def _unprofiled(entry: dict) -> bool:
    return (entry.get("profiler") or "none") in UNPROFILED


def _settings(entry: dict) -> str:
    """Config file + the overrides that change the computation (not paths, sizes or logging)."""
    config = _stem(entry.get("config") or "default.yaml")
    extra = [o for o in entry.get("overrides") or []
             if not o.startswith(("paths.", "runtime.", "data.train_subset", "data.test_subset"))]
    return ", ".join([config, *extra])


def _images(entry: dict) -> tuple[int | None, int | None]:
    images = entry.get("images") or {}
    return images.get("train"), images.get("test")


def _total_images(entry: dict) -> int | None:
    train, test = _images(entry)
    return None if train is None and test is None else (train or 0) + (test or 0)


def _size(entry: dict) -> str:
    train, test = _images(entry)
    return f"{_n(train)} + {_n(test)}"


def _label(entry: dict) -> str:
    settings = _settings(entry)
    text = f"{entry.get('dataset')}, {_size(entry)} images"
    return text if settings == "default" else f"{text} ({settings})"


def _group_key(entry: dict) -> tuple:
    return (entry.get("dataset"), *_images(entry), _settings(entry))


def _workload_key(entry: dict) -> tuple:
    return (entry.get("command"), tuple(entry.get("stages_run") or []), *_group_key(entry))


def _order(key: tuple) -> tuple:
    dataset, train, test, settings = key
    return (_DATASET_ORDER.get(dataset, 9), settings != "default", settings, (train or 0) + (test or 0))


def _full_groups(entries: list[dict]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for e in sorted((e for e in entries if _is_full(e) and _unprofiled(e)), key=_sort_key):
        groups.setdefault(_group_key(e), []).append(e)
    return dict(sorted(groups.items(), key=lambda kv: _order(kv[0])))


def _scaling_bullets(groups: dict[tuple, list[dict]]) -> list[str]:
    """Compare the smallest and largest size per dataset, and default vs augmented."""
    def point(runs: list[dict]) -> dict[str, Any]:
        last = runs[-1]
        return {"label": f"{last.get('dataset')} {_size(last)}", "total_n": _total_images(last),
                "train_n": _images(last)[0], "wall": _median(r.get("total_wall_s") for r in runs),
                "groups": {g: _median((r.get("groups") or {}).get(g) for r in runs) for g in GROUPS}}

    def compare(a: dict, b: dict) -> str | None:
        if not (a["total_n"] and b["total_n"] and a["wall"] and b["wall"]) or a["total_n"] == b["total_n"]:
            return None
        rn = b["total_n"] / a["total_n"]
        rt = (b["train_n"] / a["train_n"]) if a["train_n"] and b["train_n"] else rn
        parts = [f"{a['label']} → {b['label']} images (×{rn:.1f}, training images ×{rt:.1f}): "
                 f"total time ×{b['wall'] / a['wall']:.1f}"]
        for g, basis in (("Feature extraction", rn), ("File write / read", rn),
                         ("Feature selection", rt), ("Model CV + fits", rt)):
            ga, gb = a["groups"].get(g), b["groups"].get(g)
            if ga and gb:
                q = (gb / ga) / basis
                trend = ("in step with the data" if 0.8 <= q <= 1.25 else
                         "faster than the data" if q > 1.25 else "slower than the data (fixed costs)")
                parts.append(f"{g.lower()} ×{gb / ga:.1f} ({trend})")
        return "; ".join(parts) + "."

    by_settings: dict[tuple[str, str], list[dict]] = {}
    for key, runs in groups.items():
        by_settings.setdefault((key[0], key[3]), []).append(point(runs))
    bullets = []
    for (dataset, settings), points in by_settings.items():
        if len(points) >= 2:
            points.sort(key=lambda p: p["total_n"] or 0)
            text = compare(points[0], points[-1])
            if text:
                bullets.append(f"**{dataset}** ({settings}): {text}")
    for settings in sorted({s for _, s in by_settings}):
        d, a = by_settings.get(("default", settings)), by_settings.get(("augmented", settings))
        if d and a:
            text = compare(max(d, key=lambda p: p["total_n"] or 0), max(a, key=lambda p: p["total_n"] or 0))
            if text:
                bullets.append(f"**default vs augmented** ({settings}): {text}")
    return bullets


def _newest_full_per_dataset(entries: list[dict]) -> dict[str, dict]:
    """Newest complete run per dataset; one without a profiler wins over a profiled one."""
    newest: dict[str, dict] = {}
    for e in sorted(entries, key=_sort_key):  # oldest first, so later runs replace earlier ones
        if not _is_full(e):
            continue
        current = newest.get(e.get("dataset"))
        if current is None or _unprofiled(e) or not _unprofiled(current):
            newest[e.get("dataset")] = e
    return dict(sorted(newest.items(), key=lambda kv: _DATASET_ORDER.get(kv[0], 9)))


def _profiled_rows(entries: list[dict]) -> list[tuple[dict, float | None]]:
    baselines: dict[tuple, list[float]] = {}
    for e in entries:
        if _unprofiled(e) and e.get("status") == "success" and e.get("total_wall_s"):
            baselines.setdefault(_workload_key(e), []).append(float(e["total_wall_s"]))
    rows = []
    for e in sorted(entries, key=_sort_key, reverse=True):
        if not _unprofiled(e):
            rows.append((e, _median(baselines.get(_workload_key(e), []))))
    return rows


def _observations(entries: list[dict], groups: dict[tuple, list[dict]]) -> list[str]:
    notes: list[str] = []
    # 1. single-core share and the Amdahl ceiling of parallelising it
    for e in _newest_full_per_dataset(entries).values():
        total = float(e.get("total_wall_s") or 0)
        if not total:
            continue
        serial = [(name, wall) for name, wall, cpu in e.get("stages") or []
                  if wall and wall / total >= 0.05 and _is_serial(_ratio(cpu, wall))]
        if not serial:
            continue
        f = sum(w for _, w in serial) / total
        listed = ", ".join(f"`{n}` {100 * w / total:.0f} %" for n, w in sorted(serial, key=lambda x: -x[1]))
        text = (f"**{_label(e)}** (run `{e.get('run_id')}`): {100 * f:.0f} % of the time is single-core "
                f"work (CPU/wall ≈ 1): {listed}.")
        cores = (e.get("machine") or {}).get("logical_cores")
        if cores:
            text += (f" Parallelising exactly these stages perfectly on {cores} logical cores would cap the "
                     f"end-to-end speedup at **{1 / ((1 - f) + f / cores):.2f}×** (Amdahl's law).")
        notes.append(text)
    # 2. reproducibility and run-to-run spread
    for runs in groups.values():
        if len(runs) < 2:
            continue
        f1s = [float(r["f1"]) for r in runs if r.get("f1") is not None]
        walls = [float(r["total_wall_s"]) for r in runs if r.get("total_wall_s")]
        bits = []
        if len(f1s) >= 2:
            if max(f1s) - min(f1s) < 1e-12:
                bits.append(f"hold-out F1 identical in all {len(f1s)} runs ({f1s[0]:.4f}), so the pipeline is "
                            "deterministic and any F1 change comes from a code or setting change")
            else:
                bits.append(f"hold-out F1 between {min(f1s):.4f} and {max(f1s):.4f}")
        if len(walls) >= 2:
            med = statistics.median(walls)
            bits.append(f"time-to-solution {min(walls):,.0f}–{max(walls):,.0f} s around a median of "
                        f"{med:,.0f} s (spread {100 * (max(walls) - min(walls)) / med:.0f} % of the median), "
                        "so compare medians of repeated runs, not single runs")
        if bits:
            notes.append(f"**{_label(runs[-1])}, {len(runs)} runs:** " + "; ".join(bits) + ".")
    # 3. memory per training image, extrapolated to the largest dataset seen
    points: dict[str, list[tuple[int, float]]] = {}
    for key, runs in groups.items():
        train, rss = key[1], _median(r.get("peak_rss_mb") for r in runs)
        if train and rss:
            points.setdefault(key[3], []).append((int(train), rss))
    targets = [(e.get("available") or {}).get("train") for e in entries if e.get("dataset") == "augmented"]
    target = max((t for t in targets if t), default=None)
    ram = next(((e.get("machine") or {}).get("ram_gb") for e in reversed(entries)
                if (e.get("machine") or {}).get("ram_gb")), None)
    for settings, pts in points.items():
        pts = sorted(set(pts))
        if len({n for n, _ in pts}) < 2:
            continue
        xs, ys = [n for n, _ in pts], [r for _, r in pts]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
                 / sum((x - mx) ** 2 for x in xs))
        intercept = my - slope * mx
        text = (f"**Memory ({settings}):** peak memory grows by about {slope:,.1f} MB per training image "
                f"(linear fit over {len(pts)} sizes, {xs[0]:,}–{xs[-1]:,} training images).")
        if target and target > xs[-1] and slope > 0:
            need = (intercept + slope * target) / 1024
            text += f" At that rate all {target:,} augmented training images would need about **{need:,.1f} GB**"
            text += f" (this machine: {ram} GB RAM)." if ram else "."
        notes.append(text)
    # 4. profiler overhead
    overheads: dict[str, list[float]] = {}
    for e, base in _profiled_rows(entries):
        if base and e.get("status") == "success" and e.get("total_wall_s"):
            overheads.setdefault(e["profiler"], []).append(float(e["total_wall_s"]) / base)
    for profiler, values in sorted(overheads.items()):
        notes.append(f"**{profiler}** made the profiled command ×{statistics.median(values):.2f} slower than the "
                     f"same workload without a profiler (median of {len(values)} run(s)).")
    return notes


def _existing_learnings(path: Path) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    start, end = text.find(LEARNINGS_START), text.find(LEARNINGS_END)
    if start == -1 or end == -1 or end < start:
        return None
    return text[start + len(LEARNINGS_START):end].strip("\n")


def _machine_line(entries: list[dict], hardware_link: str | None) -> str | None:
    """One line naming the machine of the newest run, how many machines the runs came from, and HARDWARE.md."""
    keys = ("processor", "physical_cores", "logical_cores", "ram_gb")
    machines = {tuple(m.get(k) for k in keys) for e in entries if (m := e.get("machine"))}
    newest = next((e["machine"] for e in reversed(entries) if e.get("machine")), None)
    if newest is None and not hardware_link:
        return None
    parts = []
    if newest:
        parts.append(f"**Machine:** {newest.get('physical_cores')} cores / {newest.get('logical_cores')} threads, "
                     f"{newest.get('ram_gb')} GB RAM, Python {newest.get('python')}")
        if len(machines) > 1:
            parts.append(f"the runs come from {len(machines)} different machines (each run's `summary.md` names its own)")
    if hardware_link:
        parts.append(f"what the hardware means for these numbers: [{HARDWARE_NAME}]({hardware_link})")
    return " · ".join(parts)


def render_report(
    entries: list[dict],
    learnings: str | None = None,
    link: Callable[[dict], str | None] | None = None,
    now: datetime | None = None,
    hardware_link: str | None = None,
) -> str:
    """Markdown of ``final/RESULTS.md``. ``link(entry)`` returns a relative link to a run summary;
    ``hardware_link`` is the relative link to ``HARDWARE.md`` when that page exists."""
    now = now or datetime.now()
    entries = sorted(entries, key=_sort_key)
    groups = _full_groups(entries)
    n_runall = sum(1 for e in entries if e.get("command") == "run-all")
    out: list[str] = []
    add = out.append

    add("# Results and learnings: every run of the cricket detector")
    add("")
    add("> Rebuilt automatically at the end of every recorded `cricket-detector` run, and by "
        "`cricket-detector report`, from [`run_history.jsonl`](run_history.jsonl) (one line per run). "
        "Only section 6, **Learnings**, is written by hand. It is kept when the document is rebuilt, "
        "and everything else is overwritten.")
    add("")
    newest = entries[-1] if entries else None
    line = f"**Last update:** {now:%Y-%m-%d %H:%M} · **Runs recorded:** {len(entries)} ({n_runall} × `run-all`)"
    if newest:
        line += f" · **Newest:** `{newest.get('run_id')}` ({newest.get('status')})"
    add(line)
    add("")
    machine = _machine_line(entries, hardware_link)
    if machine:
        add(machine)
        add("")
    add("Sections: 1 Headline · 2 How the cost grows with the data · 3 Where the time goes · "
        "4 Profiled runs · 5 Observations computed from the runs · 6 Learnings · 7 Run history")

    # 1 ----------------------------------------------------------------------------------------
    add("")
    add("## 1. Headline: one row per dataset and size")
    add("")
    add("Complete pipeline runs (`run-all`, all five stages) that succeeded without a profiler. The median "
        "is over every such run of the same dataset, size and settings. Single runs vary with the machine "
        "state, so compare medians.")
    add("")
    if groups:
        add("| Dataset | Settings | Images (train + test) | Runs | Median time (s) | Fastest (s) | "
            "Per image (s) | Hold-out F1 | Best model | Peak memory (MB) | Newest run |")
        add("|---|---|---|---:|---:|---:|---:|---:|---|---:|---|")
        for (dataset, _, _, settings), runs in groups.items():
            last = runs[-1]
            med = _median(r.get("total_wall_s") for r in runs)
            fastest = min((float(r["total_wall_s"]) for r in runs if r.get("total_wall_s")), default=None)
            n = _total_images(last)
            per = f"{med / n:.2f}" if med and n else "–"
            add(f"| **{dataset}** | {_md(settings)} | {_size(last)} | {len(runs)} | {_s(med)} | {_s(fastest)} | "
                f"{per} | {_f1(last.get('f1'))} | {last.get('best_model') or '–'} | "
                f"{_s(_median(r.get('peak_rss_mb') for r in runs), 0)} | `{last.get('run_id')}` |")
    else:
        add("_No complete run yet. Start with `cricket-detector run-all --default` (the 326 + 64 original "
            "images) or `cricket-detector run-all --augmented --img 500`._")

    # 2 ----------------------------------------------------------------------------------------
    add("")
    add("## 2. How the cost grows with the data")
    add("")
    add("Median seconds per part of the pipeline, same runs as section 1. Feature extraction and the feature "
        "files grow with the number of images, feature selection and model fitting with the number of "
        "training tiles (64 per image).")
    add("")
    if groups:
        add("| Dataset | Settings | Images | " + " | ".join(GROUPS) + " | Total | Extraction per image (s) |")
        add("|---|---|---|" + "---:|" * (len(GROUPS) + 2))
        for (dataset, _, _, settings), runs in groups.items():
            last = runs[-1]
            cells = [_s(_median((r.get("groups") or {}).get(g) for r in runs)) for g in GROUPS]
            extract = _median((r.get("groups") or {}).get("Feature extraction") for r in runs)
            n = _total_images(last)
            per = f"{extract / n:.3f}" if extract and n else "–"
            add(f"| {dataset} | {_md(settings)} | {_size(last)} | " + " | ".join(cells) +
                f" | {_s(_median(r.get('total_wall_s') for r in runs))} | {per} |")
        bullets = _scaling_bullets(groups)
        add("")
        if bullets:
            add("Scaling between sizes (*in step* means the part grew by the same factor as the data it depends on):")
            add("")
            out.extend(f"* {b}" for b in bullets)
        else:
            add("_Scaling needs at least two sizes, for example `--augmented --img 500` and `--img 1000`._")
    else:
        add("_No complete run yet._")

    # 3 ----------------------------------------------------------------------------------------
    add("")
    add("## 3. Where the time goes (newest complete run of each dataset)")
    newest_full = _newest_full_per_dataset(entries)
    if not newest_full:
        add("")
        add("_No complete run yet._")
    for e in newest_full.values():
        total = float(e.get("total_wall_s") or 0)
        prof = "" if _unprofiled(e) else f", under **{e.get('profiler')}**"
        add("")
        add(f"### {_label(e)}: run `{e.get('run_id')}`, {total:,.1f} s{prof}")
        add("")
        shares = [f"{g.lower()} {_pct(v, total)}" for g, v in
                  sorted((e.get("groups") or {}).items(), key=lambda kv: -kv[1])]
        add("Share of the time: " + ", ".join(shares) + ".")
        add("")
        add("| Stage | Wall (s) | Share | CPU/wall | Reading |")
        add("|---|---:|---:|---:|---|")
        for name, wall, cpu in sorted(e.get("stages") or [], key=lambda s: -(s[1] or 0))[:10]:
            ratio = _ratio(cpu, wall)
            add(f"| `{name}` | {_s(wall)} | {_pct(wall, total)} | {'–' if ratio is None else f'{ratio:.2f}'} | "
                f"{_reading(ratio)} |")

    # 4 ----------------------------------------------------------------------------------------
    add("")
    add("## 4. Profiled runs")
    add("")
    add("Profiler times are **not** benchmark times. *Overhead* is the profiled time divided by the median "
        "time of successful runs without a profiler that had the same command, stages, dataset, image counts "
        "and settings.")
    add("")
    rows = _profiled_rows(entries)
    if rows:
        add("| Started | Profiler | Command | Dataset | Images | Status | Wall (s) | "
            "Same workload, no profiler (s) | Overhead | Run |")
        add("|---|---|---|---|---|---|---:|---:|---:|---|")
        for e, base in rows:
            wall = e.get("total_wall_s")
            over = f"×{float(wall) / base:.2f}" if base and wall and e.get("status") == "success" else "–"
            add(f"| {_when(e)} | **{_md(e.get('profiler'))}** | {_cli_cell(e)} | {e.get('dataset')} | "
                f"{_size(e)} | {e.get('status')} | {_s(wall)} | {_s(base)} | {over} | {_run_cell(e, link)} |")
    else:
        add("_No profiled run recorded yet. The wrappers in `tools/profiling/` label their runs "
            "automatically; for VTune add `--profiler vtune` to the command._")

    # 5 ----------------------------------------------------------------------------------------
    add("")
    add("## 5. Observations computed from the runs")
    add("")
    notes = _observations(entries, groups)
    if notes:
        out.extend(f"* {n}" for n in notes)
    else:
        add("_Not enough runs yet._")
    if any(e.get("profiler") == NOT_RECORDED for e in entries):
        add("")
        add(f"_Runs imported from before profilers were recorded show **{NOT_RECORDED}**. Runs started "
            "through `profile_cprofile.py` or `profile_memory.py` are recognised from their command line. "
            "The others are counted as runs without a profiler, which is wrong for any of them that ran "
            "under py-spy or VTune._")

    # 6 ----------------------------------------------------------------------------------------
    add("")
    add("## 6. Learnings")
    add("")
    add(LEARNINGS_START)
    add(learnings if learnings is not None and learnings.strip() else _DEFAULT_LEARNINGS)
    add(LEARNINGS_END)

    # 7 ----------------------------------------------------------------------------------------
    add("")
    add("## 7. Run history (newest first)")
    add("")
    if entries:
        add("| Started | Command | Dataset | Images (train + test) | Profiler | Status | Wall (s) | "
            "Hold-out F1 | Run |")
        add("|---|---|---|---|---|---|---:|---:|---|")
        for e in reversed(entries):
            status = e.get("status") or "–"
            if status != "success" and e.get("error"):
                status = f"{status}: {str(e['error'])[:60]}"
            add(f"| {_when(e)} | {_cli_cell(e)} | {e.get('dataset')} | {_size(e)} | {_md(e.get('profiler'))} | "
                f"{_md(status)} | {_s(e.get('total_wall_s'))} | {_f1(e.get('f1'))} | {_run_cell(e, link)} |")
    else:
        add("_No runs recorded yet._")

    add("")
    add("---")
    add("")
    add("**Add runs:** every `cricket-detector` pipeline command updates this file, for example "
        "`cricket-detector run-all --default` or `cricket-detector run-all --augmented --img 500`. "
        "**Rebuild it:** `cricket-detector report`. **Import older run records:** "
        "`cricket-detector report --import-runs`. Each run's own page is `summary.md` in its run folder "
        "(the *Run* links; `results/` is not committed, so they work only on the machine that ran it).")
    add("")
    return "\n".join(out)


def _run_cell(entry: dict, link: Callable[[dict], str | None] | None) -> str:
    target = link(entry) if link else None
    run_id = entry.get("run_id")
    return f"[`{run_id}`]({target})" if target else f"`{run_id}`"


def rebuild_report(final_dir: Path, root: Path | None = None, entries: list[dict] | None = None) -> Path:
    """Rewrite ``final/RESULTS.md`` from the ledger, keeping the hand-written learnings."""
    report = final_dir / REPORT_NAME
    if entries is None:
        entries = read_ledger(final_dir / LEDGER_NAME)
    learnings = _existing_learnings(report)
    if learnings is None and report.is_file():
        backup = report.with_name(REPORT_NAME + ".bak")
        backup.write_text(report.read_text(encoding="utf-8"), encoding="utf-8")
        logger.warning("%s had no learnings markers; the old file is kept as %s", report, backup)

    def link(entry: dict) -> str | None:
        if not entry.get("run_dir"):
            return None
        target = Path(entry["run_dir"])
        if not target.is_absolute() and root is not None:
            target = root / target
        summary = target / SUMMARY_NAME
        if not summary.is_file():
            return None
        try:
            return Path(os.path.relpath(summary, final_dir)).as_posix()
        except ValueError:  # another drive on Windows
            return summary.as_posix()

    final_dir.mkdir(parents=True, exist_ok=True)
    hardware = HARDWARE_NAME if (final_dir / HARDWARE_NAME).is_file() else None
    tmp = report.with_name(REPORT_NAME + ".tmp")
    tmp.write_text(render_report(entries, learnings, link, hardware_link=hardware), encoding="utf-8", newline="\n")
    tmp.replace(report)
    return report


# --------------------------------------------------------------------------- entry points
def after_run(record: dict, run_json: Path, root: Path, final_dir: Path) -> dict[str, Path]:
    """Called by the CLI after ``run.json`` was written: summary + ledger + results document."""
    entry = ledger_entry(record, root, run_json)
    summary = write_run_summary(record, entry, run_json.parent)
    entries = upsert_ledger(final_dir / LEDGER_NAME, [entry])
    report = rebuild_report(final_dir, root, entries)
    return {"summary": summary, "ledger": final_dir / LEDGER_NAME, "report": report}


def import_runs(results_dir: Path, root: Path, final_dir: Path, write_summaries: bool = True) -> int:
    """Add every ``runs/<id>/run.json`` under ``results_dir`` that is not in the ledger yet."""
    known = {e.get("run_id") for e in read_ledger(final_dir / LEDGER_NAME)}
    new = []
    for run_json in sorted(results_dir.rglob("run.json")):
        if run_json.parent.parent.name != "runs":
            continue
        try:
            record = json.loads(run_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipped %s: %s", run_json, exc)
            continue
        if record.get("run_id") in known:
            continue
        entry = ledger_entry(record, root, run_json)
        if write_summaries and not (run_json.parent / SUMMARY_NAME).is_file():
            write_run_summary(record, entry, run_json.parent)
        new.append(entry)
        known.add(record.get("run_id"))
    if new:
        upsert_ledger(final_dir / LEDGER_NAME, new)
    return len(new)
