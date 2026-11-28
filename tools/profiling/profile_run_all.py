#!/usr/bin/env python3
"""Profile the whole ``cricket-detector run-all`` pipeline and keep everything for the report.

Each profiler runs ``run-all`` **once, on its own**: profilers are never stacked, because each one
distorts the others. Each run writes its pipeline outputs (features, model, predictions) into a
private ``work/`` folder, so ``data/processed``, ``artifacts/`` and ``results/`` are not touched.

Tools (choose with ``--tools``; default ``monitor,pyspy,lines``)

    monitor   plain run-all + resource monitor (per-core CPU, RSS, threads). Lowest overhead:
              its stage timers (run.json) are the numbers to quote for "where the time goes".
    pyspy     py-spy sampling profiler, follows worker processes -> which functions are hot.
    cprofile  cProfile instrumentation, exact call counts (main process only, ~1.5-3x slower).
    uprof     AMD uProf ``assess`` hardware counters: IPC, L1 misses, branch mispredictions.
    lines     line_profiler on the descriptors for ``--line-images`` images (minutes, not a run-all).
    all       every tool above.

Usage (from the repository root, with the project venv active)

    python tools/profiling/profile_run_all.py --train-subset 40 --test-subset 10   # quick look
    python tools/profiling/profile_run_all.py --tools all                          # full data
    python tools/profiling/profile_run_all.py --name before -c configs/default.yaml --tools monitor,pyspy
    python tools/profiling/profile_run_all.py --name after  -c configs/hpc.yaml    --tools monitor,pyspy

Output: ``results/profiles/runall/<name>/``, with a ``README.md`` that summarises every result
(stage table, Amdahl ceilings, CPU use, hottest functions) and lists the files to show.

Profiled timings include profiler overhead: they explain *where* the time goes. Official benchmark
numbers come from repeated plain runs (``tools/benchmarking/run_benchmark.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import pstats
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALL_TOOLS = ("monitor", "pyspy", "cprofile", "uprof", "lines")
DEFAULT_TOOLS = "monitor,pyspy,lines"
UPROF_DEFAULT = Path(r"C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe")

# Stage name prefix -> group shown in the report (first match wins; order matters).
STAGE_GROUPS = (
    # "Feature storage I/O" = CSV text in the baseline, .npy binary with storage.format=npy (S4)
    ("train.selection", "Feature selection (RFE)"),
    ("extract.train.write", "Feature storage I/O"),
    ("extract.test.write", "Feature storage I/O"),
    ("extract.", "Feature extraction"),  # includes extract.pool_start (S5 start-up cost)
    ("label.write", "Feature storage I/O"),
    ("label.read", "Feature storage I/O"),
    ("train.read", "Feature storage I/O"),
    ("train.cv", "Model CV + fits"),  # train.cv.<model> (baseline) and train.cv (P6 flat)
    ("train.fit.", "Model CV + fits"),
    ("predict.", "Inference"),
)


# --------------------------------------------------------------------------- helpers

def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def shell_text(cmd: list[str]) -> str:
    return " ".join(f'"{c}"' if " " in c else c for c in cmd)


# Live progress. The child run-all writes to a pipe, so it draws no status line of its own;
# this script rebuilds one from the child's log lines. "Stage X: started" / "Stage X: ... in"
# come from RunRecorder.stage, "Extracted n/N images" from the feature extractors.
_STAGE_START = re.compile(r"Stage (\S+): started")
_STAGE_END = re.compile(r"Stage (\S+): (?:success|failed|interrupted) in")
_EXTRACTED = re.compile(r"Extracted (\d+)/(\d+) images")
HEARTBEAT_S = 60.0  # when stdout is not a terminal: one "still running" line per minute
_current_tool = ""  # e.g. "tool 2/3 pyspy", set by main()


def _status_line():
    """A live status line, or None when progress display is unavailable or switched off."""
    try:
        from cricket_detector.progress import DISABLE_ENV, StatusLine, enabled_for
    except ImportError:
        return None
    if os.environ.get(DISABLE_ENV, "").strip() not in ("", "0"):
        return None
    animate = enabled_for(sys.stdout)
    return StatusLine(sys.stdout, label=_current_tool, animate=animate,
                      heartbeat_s=None if animate else HEARTBEAT_S)


def run(cmd: list[str], log_file: Path, env: dict | None = None) -> tuple[int, float]:
    """Run ``cmd``; its output goes to the console and to ``log_file``. Returns (exit code, wall s).

    While it runs, a live status line (spinner, elapsed time, current pipeline stage and an
    extraction progress bar) is kept at the bottom of the console; when stdout is not a
    terminal a "still running" line is printed every minute instead. ``log_file`` receives
    only the child's own output.
    """
    log(f"$ {shell_text(cmd)}")
    t0 = time.perf_counter()
    status = _status_line()
    out = status if status is not None else sys.stdout
    with log_file.open("w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"$ {shell_text(cmd)}\n\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        assert proc.stdout is not None
        if status is not None:
            status.start()
        try:
            for line in proc.stdout:
                out.write("    " + line)
                fh.write(line)
                if status is not None:
                    if m := _STAGE_START.search(line):
                        status.stage_enter(m.group(1))
                    elif m := _STAGE_END.search(line):
                        status.stage_exit(m.group(1))
                    elif m := _EXTRACTED.search(line):
                        status.update(int(m.group(1)), int(m.group(2)), "images")
            code = proc.wait()
        finally:
            if status is not None:
                status.stop()
    return code, time.perf_counter() - t0


def capture(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def work_overrides(work: Path) -> list[str]:
    """Send every pipeline output of a profiled run into its own work folder."""
    out = []
    for key in ("processed", "artifacts", "results"):
        out += ["-o", f"paths.{key}={(work / key).as_posix()}"]
    return out


def find_run_json(work: Path) -> Path | None:
    found = sorted((work / "results" / "runs").glob("*-run-all-*/run.json"))
    return found[-1] if found else None


def md_table(header: list[str], rows: list[list]) -> str:
    """Markdown table; a column is right-aligned when every cell in it is a number."""
    def numeric(col: int) -> bool:
        cells = [str(r[col]).strip() for r in rows]
        return bool(cells) and all(re.fullmatch(r"[-+]?[\d.,]+ ?(%|×|s)?|∞|–|None", c) for c in cells)

    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---:" if numeric(i) else "---" for i in range(len(header))) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


# --------------------------------------------------------------------------- summaries

def stage_summary(run_json: Path) -> str:
    rec = json.loads(run_json.read_text(encoding="utf-8"))
    total = float(rec.get("total_wall_s") or sum(s["wall_s"] for s in rec["stages"]))
    stages = sorted(rec["stages"], key=lambda s: -s["wall_s"])

    rows = []
    for s in stages[:20]:
        ratio = s["cpu_s"] / s["wall_s"] if s["wall_s"] > 0 else 0
        rows.append([s["name"], f"{s['wall_s']:.1f}", f"{s['cpu_s']:.1f}", f"{ratio:.2f}",
                     f"{100 * s['wall_s'] / total:.1f} %", f"{s.get('peak_rss_mb', 0):.0f}"])

    groups: dict[str, float] = defaultdict(float)
    for s in rec["stages"]:
        name = next((g for prefix, g in STAGE_GROUPS if s["name"].startswith(prefix)), "Other")
        groups[name] += s["wall_s"]
    group_rows = []
    for name, wall in sorted(groups.items(), key=lambda kv: -kv[1]):
        f = wall / total
        ceiling = "∞" if f >= 0.999 else f"{1 / (1 - f):.2f}×"
        group_rows.append([name, f"{wall:.1f}", f"{100 * f:.1f} %", ceiling])

    metrics = rec.get("metrics", {}).get("training", {})
    parts = [
        f"Run `{rec['run_id']}`, status **{rec['status']}**, total **{total:.1f} s**, "
        f"peak RSS **{rec.get('peak_rss_mb', 0):.0f} MB**.",
    ]
    if metrics:
        parts.append(f"Best model {metrics.get('best_model')}, hold-out weighted F1 "
                     f"**{metrics.get('holdout_f1_weighted', float('nan')):.4f}** (correctness reference).")
    parts += [
        "",
        "**By group.** The Amdahl ceiling is the best end-to-end speed-up if only that group were made "
        "infinitely fast: 1 / (1 − f).",
        "",
        md_table(["Group", "Wall (s)", "Share f", "Amdahl ceiling"], group_rows),
        "",
        "**Top stages.** CPU/wall ≈ 1 means one busy core; > 1 means multi-threaded native code; "
        "< 1 means waiting (I/O, or work done in child processes that the timer does not count).",
        "",
        md_table(["Stage", "Wall (s)", "CPU (s)", "CPU/wall", "Share", "Peak RSS (MB)"], rows),
    ]
    return "\n".join(parts)


def monitor_summary(summary_json: Path) -> str:
    s = json.loads(summary_json.read_text(encoding="utf-8"))
    rows = [
        ["Wall time (incl. start-up)", f"{s['wall_s']:.1f} s"],
        ["Mean cores busy (process tree)", f"{s['mean_cores_busy']:.2f} of {s['logical_cpus']}"],
        ["Peak CPU (process tree)", f"{s['peak_tree_cpu_pct'] / 100:.1f} cores"],
        ["Mean whole-machine CPU", f"{s['mean_system_cpu_pct']:.1f} %"],
        ["Peak RSS (process tree)", f"{s['peak_tree_rss_mb']:.0f} MB"],
        ["Peak processes / threads", f"{s['peak_processes']} / {s['peak_threads']}"],
    ]
    return md_table(["Measure", "Value"], rows)


def speedscope_top(path: Path, out_md: Path, top: int = 25) -> str:
    """Inclusive and self share of samples per function, from a py-spy speedscope file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data["shared"]["frames"]

    def label(i: int) -> str:
        f = frames[i]
        name = f["name"]
        if name.startswith("process "):  # py-spy's root frame per process: name it by its role
            return "[joblib/loky worker process]" if "loky" in name else "[process root]"
        return f"{name} ({Path(f.get('file') or '?').name})"

    incl: dict[str, float] = defaultdict(float)
    self_: dict[str, float] = defaultdict(float)
    total = 0.0  # py-spy weights are seconds (1 / rate per sample)
    n_samples = 0
    pids = set()
    for prof in data["profiles"]:
        if prof.get("type") != "sampled":
            continue
        pids.add(prof.get("name", "").split(" Thread")[0])
        for stack, w in zip(prof["samples"], prof["weights"], strict=True):
            if not stack:
                continue
            total += w
            n_samples += 1
            for name in {label(i) for i in stack}:
                incl[name] += w
            self_[label(stack[-1])] += w
    if total == 0:
        return "_No samples recorded._"

    def table(d: dict[str, float]) -> str:
        best = sorted(d.items(), key=lambda kv: -kv[1])[:top]
        return md_table(["Function", "Share of samples"], [[n, f"{100 * v / total:.1f} %"] for n, v in best])

    text = (f"{n_samples:,} samples = {total:.1f} s of sampled CPU time over {len(pids)} processes "
            f"(main process + worker pools) and all their threads.\n\n"
            f"**Self time** (the function itself is on the CPU):\n\n{table(self_)}\n\n"
            f"**Inclusive time** (the function or anything it calls):\n\n{table(incl)}\n")
    out_md.write_text(text, encoding="utf-8")
    return text


def cprofile_top(prof: Path, out_md: Path, top: int = 25) -> str:
    stats = pstats.Stats(str(prof)).strip_dirs()
    total = stats.total_tt or 1.0
    rows = []
    for (file, line, fn), (_cc, nc, tt, ct, _) in sorted(stats.stats.items(), key=lambda kv: -kv[1][2])[:top]:
        rows.append([f"{fn} ({file}:{line})", f"{nc:,}", f"{tt:.2f}", f"{100 * tt / total:.1f} %", f"{ct:.2f}"])
    text = (f"Main process only (joblib/loky workers are not seen by cProfile). "
            f"Total profiled time {total:.1f} s.\n\n"
            + md_table(["Function", "Calls", "Self (s)", "Self share", "Cumulative (s)"], rows) + "\n")
    out_md.write_text(text, encoding="utf-8")
    return text


# --------------------------------------------------------------------------- the tools

def tool_monitor(ctx: dict, d: Path) -> dict:
    work = ctx["work"] / "monitor"
    # resource_monitor writes samples.csv, summary.json and timeline.png into <out>/<name> = d
    cmd = [ctx["py"], str(ROOT / "tools/monitoring/resource_monitor.py"), "--name", d.name,
           "--out", str(d.parent), "--", ctx["py"], "-m", "cricket_detector", "run-all",
           *ctx["cli"], *work_overrides(work)]
    code, wall = run(cmd, d / "console.log")
    res = {"exit_code": code, "wall_s": round(wall, 1)}
    rj = find_run_json(work)
    if rj:
        shutil.copy2(rj, d / "run.json")
        run([ctx["py"], str(ROOT / "tools/analysis/stage_breakdown.py"), str(d / "run.json"),
             "--plot", "--out", str(d)], d / "stage_breakdown.log")
    return res


def tool_pyspy(ctx: dict, d: Path) -> dict:
    pyspy = shutil.which("py-spy") or str(Path(ctx["py"]).parent / "py-spy.exe")
    work = ctx["work"] / "pyspy"
    out = d / "runall.pyspy.json"
    cmd = [pyspy, "record", "--rate", str(ctx["rate"]), "--subprocesses", "--format", "speedscope",
           "--output", str(out), "--", ctx["py"], "-m", "cricket_detector", "run-all",
           *ctx["cli"], *work_overrides(work)]
    code, wall = run(cmd, d / "console.log")
    res = {"exit_code": code, "wall_s": round(wall, 1)}
    if (rj := find_run_json(work)):
        shutil.copy2(rj, d / "run.json")
    if out.exists():
        speedscope_top(out, d / "top_functions.md")
    return res


def tool_cprofile(ctx: dict, d: Path) -> dict:
    work = ctx["work"] / "cprofile"
    cmd = [ctx["py"], str(ROOT / "tools/profiling/profile_cprofile.py"), "--name", "runall",
           "--out", str(d), "--", "run-all", *ctx["cli"], *work_overrides(work)]
    code, wall = run(cmd, d / "console.log")
    res = {"exit_code": code, "wall_s": round(wall, 1)}
    if (rj := find_run_json(work)):
        shutil.copy2(rj, d / "run.json")
    if (d / "runall.prof").exists():
        cprofile_top(d / "runall.prof", d / "top_functions.md")
    return res


def tool_uprof(ctx: dict, d: Path) -> dict:
    cli = shutil.which("AMDuProfCLI") or (str(UPROF_DEFAULT) if UPROF_DEFAULT.exists() else None)
    if not cli:
        return {"exit_code": None, "skipped": "AMDuProfCLI not found"}
    # .venv\Scripts\python.exe is only a launcher that starts the real interpreter as a child, so
    # uProf would sample a waiting process. Profile the base interpreter and activate the venv
    # through the same variable the launcher sets.
    base = getattr(sys, "_base_executable", sys.executable)
    env = dict(os.environ)
    if Path(base).resolve() != Path(sys.executable).resolve():
        env["__PYVENV_LAUNCHER__"] = sys.executable
    work = ctx["work"] / "uprof"
    raw = d / "session"
    cmd = [cli, "collect", "--config", "assess", "-o", str(raw), base, "-m", "cricket_detector",
           "run-all", *ctx["cli"], *work_overrides(work)]
    code, wall = run(cmd, d / "console.log", env=env)
    res = {"exit_code": code, "wall_s": round(wall, 1)}
    if (rj := find_run_json(work)):
        shutil.copy2(rj, d / "run.json")
    if raw.exists():
        run([cli, "report", "-i", str(raw)], d / "report.log")
        reports = sorted(raw.rglob("report.csv"))
        if reports:
            shutil.copy2(reports[-1], d / "report.csv")
    return res


def tool_lines(ctx: dict, d: Path) -> dict:
    cmd = [ctx["py"], str(ROOT / "tools/profiling/profile_lines.py"), "--images", str(ctx["line_images"]),
           "--out", str(d / "lines_extract.txt")]
    if ctx["config"]:
        cmd += ["--config", ctx["config"]]
    code, wall = run(cmd, d / "console.log")
    return {"exit_code": code, "wall_s": round(wall, 1)}


TOOLS = {"monitor": tool_monitor, "pyspy": tool_pyspy, "cprofile": tool_cprofile,
         "uprof": tool_uprof, "lines": tool_lines}
FOLDERS = {"monitor": "1_monitor", "pyspy": "2_pyspy", "cprofile": "3_cprofile",
           "uprof": "4_uprof", "lines": "5_lines"}


# --------------------------------------------------------------------------- context + README

def dataset_size(config: str | None, overrides: list[str]) -> dict:
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from cricket_detector.cli import _default_config
        from cricket_detector.config import load_config
        from cricket_detector.data.annotations import load_annotations
        from cricket_detector.data.images import test_images, train_images

        cfg = load_config(config or _default_config(), overrides)
        exts = cfg.data.image_extensions
        n_train = len(train_images(cfg.paths.train_images, load_annotations(cfg.paths.annotations),
                                   exts, cfg.data.train_subset))
        n_test = len(test_images(cfg.paths.test_images, exts, cfg.data.test_subset))
        return {"config_file": str(cfg.source_file), "train_images": n_train, "test_images": n_test,
                "train_dir": str(cfg.paths.train_images), "annotations": str(cfg.paths.annotations)}
    except Exception as exc:  # the summary must never stop the profiling
        return {"error": f"{type(exc).__name__}: {exc}"}


def machine_context() -> dict:
    ctx = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "git_commit": capture(["git", "rev-parse", "--short", "HEAD"]),
        "git_branch": capture(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty_files": len([ln for ln in capture(["git", "status", "--porcelain", "-uno"]).splitlines() if ln]),
    }
    try:
        import psutil
        ctx["logical_cpus"] = psutil.cpu_count()
        ctx["physical_cores"] = psutil.cpu_count(logical=False)
        ctx["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
        battery = psutil.sensors_battery()
        ctx["on_ac_power"] = None if battery is None else bool(battery.power_plugged)
    except Exception:
        pass
    if os.name == "nt":
        ctx["power_scheme"] = capture(["powercfg", "/getactivescheme"])
    return ctx


def write_readme(out: Path, meta: dict) -> Path:
    ds, mc = meta["dataset"], meta["machine"]
    lines = [
        f"# Profile of `cricket-detector run-all`: {meta['name']}",
        "",
        f"Started {meta['started']}, finished {meta.get('finished', '–')}.",
        "",
        "## Set-up",
        "",
        md_table(["Item", "Value"], [
            ["Config", f"`{ds.get('config_file', meta['config'] or 'default')}`"],
            ["Extra overrides", "`" + " ".join(meta["overrides"]) + "`" if meta["overrides"] else "none"],
            ["Images (train / test)", f"{ds.get('train_images', '?')} / {ds.get('test_images', '?')}"],
            ["Git", f"{mc.get('git_branch')} @ {mc.get('git_commit')} "
                    f"({mc.get('git_dirty_files', 0)} modified tracked files)"],
            ["Python", mc.get("python")],
            ["CPU", f"{mc.get('processor')}: {mc.get('physical_cores')} cores / "
                    f"{mc.get('logical_cpus')} threads, {mc.get('ram_gb')} GB RAM"],
            ["Power", f"{mc.get('power_scheme', '?')}; on AC: {mc.get('on_ac_power')}"],
        ]),
        "",
        "Every tool ran `run-all` separately, with its outputs in `work/`. Profiled timings include "
        "profiler overhead, so quote the **monitor** run's stage times, not the profiled ones.",
        "",
        "## Tool runs",
        "",
        md_table(["Tool", "Folder", "Exit code", "Wall (s)", "Note"], [
            [t, f"`{FOLDERS[t]}/`", r.get("exit_code"), r.get("wall_s", "–"), r.get("skipped", r.get("error", ""))]
            for t, r in meta["tools"].items()
        ]),
    ]

    def add(title: str, body: str, files: list[str]) -> None:
        lines.extend(["", f"## {title}", ""])
        existing = [f for f in files if (out / f).exists()]
        if existing:
            lines.append("Files: " + ", ".join(f"[`{f}`]({f})" for f in existing))
            lines.append("")
        lines.append(body)

    m = out / FOLDERS["monitor"]
    if (m / "run.json").exists():
        add("1. Where the time goes (stage timers, monitor run)", stage_summary(m / "run.json"),
            [f"{FOLDERS['monitor']}/stage_breakdown.png", f"{FOLDERS['monitor']}/run.json"])
    if (m / "summary.json").exists():
        add("2. Is the machine busy? (resource monitor)",
            monitor_summary(m / "summary.json")
            + "\n\n`timeline.png` shows per-core use over time: one bright row means one busy core.",
            [f"{FOLDERS['monitor']}/timeline.png", f"{FOLDERS['monitor']}/samples.csv"])
    p = out / FOLDERS["pyspy"]
    if (p / "top_functions.md").exists():
        add("3. Hot functions (py-spy, sampling)", (p / "top_functions.md").read_text(encoding="utf-8")
            + "\nOpen `runall.pyspy.json` at https://www.speedscope.app for the interactive flame graph "
              "(*Left Heavy* view for the presentation).",
            [f"{FOLDERS['pyspy']}/runall.pyspy.json"])
    c = out / FOLDERS["cprofile"]
    if (c / "top_functions.md").exists():
        add("4. Exact call counts (cProfile)", (c / "top_functions.md").read_text(encoding="utf-8")
            + "\nInteractive view: `snakeviz " + os.path.relpath(c / "runall.prof", ROOT).replace(os.sep, "/") + "`",
            [f"{FOLDERS['cprofile']}/runall_tottime.txt", f"{FOLDERS['cprofile']}/runall_cumulative.txt"])
    u = out / FOLDERS["uprof"]
    if (u / "report.csv").exists() or (u / "session").exists():
        add("5. Hardware counters (AMD uProf assess)",
            "IPC, L1D miss %, branch-mispredict % per module and function. High IPC with few misses means "
            "compute-bound (roofline: below the compute roof); many misses mean memory-bound. "
            "Open the session in the AMD uProf GUI for the full view.",
            [f"{FOLDERS['uprof']}/report.csv", f"{FOLDERS['uprof']}/session"])
    li = out / FOLDERS["lines"]
    if (li / "lines_extract.txt").exists():
        add("6. Hot lines in the descriptors (line_profiler)",
            f"Per-line time of every descriptor on {meta['line_images']} images: see `lines_extract.txt`.",
            [f"{FOLDERS['lines']}/lines_extract.txt"])

    readme = out / "README.md"
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return readme


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None, help="output folder name (default: timestamp)")
    ap.add_argument("-c", "--config", default=None, help="pipeline config (default: the CLI default)")
    ap.add_argument("-o", "--override", action="append", default=[], metavar="KEY=VALUE",
                    help="pipeline config override, passed to every run (repeatable)")
    ap.add_argument("--tools", default=DEFAULT_TOOLS, help=f"comma list of {', '.join(ALL_TOOLS)}, or all")
    ap.add_argument("--train-subset", type=int, default=None, help="use only the first N training images")
    ap.add_argument("--test-subset", type=int, default=None, help="use only the first N test images")
    ap.add_argument("--rate", type=int, default=50, help="py-spy samples per second")
    ap.add_argument("--line-images", type=int, default=10, help="images for line_profiler")
    ap.add_argument("--out", type=Path, default=ROOT / "results/profiles/runall")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep the work/ folder (features, model) instead of deleting it")
    ap.add_argument("--rebuild", type=Path, metavar="FOLDER",
                    help="only regenerate README.md (and top_functions.md) of an existing profile folder")
    args = ap.parse_args()

    if args.rebuild:
        meta = json.loads((args.rebuild / "meta.json").read_text(encoding="utf-8"))
        if (f := args.rebuild / FOLDERS["pyspy"] / "runall.pyspy.json").exists():
            speedscope_top(f, f.parent / "top_functions.md")
        if (f := args.rebuild / FOLDERS["cprofile"] / "runall.prof").exists():
            cprofile_top(f, f.parent / "top_functions.md")
        log(f"summary : {write_readme(args.rebuild.resolve(), meta)}")
        return 0

    tools = list(ALL_TOOLS) if args.tools.strip() == "all" else [t.strip() for t in args.tools.split(",") if t.strip()]
    unknown = [t for t in tools if t not in TOOLS]
    if unknown:
        ap.error(f"unknown tools {unknown}; choose from {', '.join(ALL_TOOLS)} or all")

    try:
        import cricket_detector  # noqa: F401
    except ImportError:
        ap.error("cricket_detector is not importable: activate the project venv (.venv) first")

    overrides = list(args.override)
    if args.train_subset:
        overrides.append(f"data.train_subset={args.train_subset}")
    if args.test_subset:
        overrides.append(f"data.test_subset={args.test_subset}")
    cli = (["-c", args.config] if args.config else []) + [x for o in overrides for x in ("-o", o)]

    name = args.name or datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out / name
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} already exists; pick another --name")
    out.mkdir(parents=True, exist_ok=True)

    meta = {
        "name": name, "started": datetime.now().isoformat(timespec="seconds"),
        "config": args.config, "overrides": overrides, "tools_requested": tools,
        "line_images": args.line_images, "pyspy_rate": args.rate,
        "dataset": dataset_size(args.config, overrides), "machine": machine_context(), "tools": {},
    }
    ds = meta["dataset"]
    log(f"output  : {out}")
    log(f"dataset : {ds.get('train_images', '?')} train / {ds.get('test_images', '?')} test images "
        f"({ds.get('config_file', ds.get('error'))})")
    log(f"tools   : {', '.join(tools)}  (each runs run-all once, one after the other)")
    if "Balanced" in meta["machine"].get("power_scheme", ""):
        log("note    : Windows power plan is 'Balanced'; 'Best performance' gives steadier numbers")

    ctx = {"py": sys.executable, "cli": cli, "config": args.config, "out": out,
           "work": out / "work", "rate": args.rate, "line_images": args.line_images}

    def save_meta() -> None:
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    save_meta()
    global _current_tool
    try:
        for i, tool in enumerate(tools, start=1):
            _current_tool = f"tool {i}/{len(tools)} {tool}"
            d = out / FOLDERS[tool]
            d.mkdir(exist_ok=True)
            log(f"=== {tool} ===")
            try:
                res = TOOLS[tool](ctx, d)
            except Exception as exc:
                res = {"exit_code": None, "error": f"{type(exc).__name__}: {exc}"}
            meta["tools"][tool] = res
            log(f"{tool}: {res}")
            save_meta()
    except KeyboardInterrupt:
        log("interrupted: writing what we have")
        meta["interrupted"] = True
    finally:
        meta["finished"] = datetime.now().isoformat(timespec="seconds")
        save_meta()
        if not args.keep_work and ctx["work"].exists():
            shutil.rmtree(ctx["work"], ignore_errors=True)
        readme = write_readme(out, meta)
        log(f"summary : {readme}")
    return 0 if all(r.get("exit_code") == 0 for r in meta["tools"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
