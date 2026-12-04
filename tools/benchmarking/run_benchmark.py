#!/usr/bin/env python3
"""Repeatable benchmark runner (warm-up, repeats, parameter sweeps, CSV log).

Each measurement runs ``python -m cricket_detector <command>`` in a *fresh
process* (no warm caches inside Python), then reads the ``run.json`` the
command wrote and appends one row per stage to the benchmark CSV. This
implements the measurement rules in docs/hpc/BENCHMARKING_METHODOLOGY.md:
warm-up runs are recorded but flagged, every point is repeated, and sweep
points can be interleaved so thermal throttling does not bias one setting.

Examples:
    # E0 - baseline, 1 warm-up + 3 repeats
    python tools/benchmarking/run_benchmark.py --experiment E0 --command run-all

    # Sweep a config knob (one value per point)
    python tools/benchmarking/run_benchmark.py --experiment E3a --command train \
        --sweep training.feature_selection.rfe_n_jobs=1,2,4,8,12

    # 2-D sweep (cartesian product) and an environment variable sweep
    python tools/benchmarking/run_benchmark.py --experiment E4 --command train \
        --sweep training.cv_n_jobs=1,5 --sweep training.models.random_forest.n_jobs=1,6,12
    python tools/benchmarking/run_benchmark.py --experiment E3d --command train \
        --sweep env:OMP_NUM_THREADS=1,2,4,8

    # Run a catalogued experiment from experiments.yaml
    python tools/benchmarking/run_benchmark.py --catalog E3a

    # On the augmented data (dataset flags go inside --command)
    python tools/benchmarking/run_benchmark.py --experiment E0-aug500 \
        --command "run-all --augmented --img 500" --repeats 3

Output: results/benchmarks/benchmarks.csv (appended; one row per stage + TOTAL)
Every measured run is also added to final/run_history.jsonl and final/RESULTS.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

CATALOG = Path(__file__).with_name("experiments.yaml")
FIELDS = ["timestamp", "experiment", "label", "point", "params", "repeat", "warmup", "stage",
          "wall_s", "cpu_s", "peak_rss_mb", "outer_wall_s", "status", "images_per_s",
          "f1_weighted", "run_id", "machine"]


def parse_sweep(spec: str) -> tuple[str, list[str]]:
    if "=" not in spec:
        raise SystemExit(f"--sweep must look like key=v1,v2 (got {spec!r})")
    key, values = spec.split("=", 1)
    return key.strip(), [v.strip() for v in values.split(",") if v.strip()]


def runs_dir_for(config: str | None, overrides: list[str], command: list[str] | None = None) -> Path:
    """Runs folder of the command, including --default/--augmented/--img (own output folders)."""
    from cricket_detector.datasets import dataset_args_from_tokens, load_run_config

    dataset, img = dataset_args_from_tokens(command or [])
    return load_run_config(config or "configs/default.yaml", overrides, dataset, img).runs_dir


def run_once(command: list[str], config: str | None, overrides: list[str], env_vars: dict,
             runs_dir: Path) -> tuple[float, int, Path | None]:
    before = set(runs_dir.glob("*/run.json")) if runs_dir.exists() else set()
    argv = [sys.executable, "-m", "cricket_detector", *command]
    if config:
        argv += ["-c", config]
    for override in overrides:
        argv += ["-o", override]
    env = {**os.environ, **env_vars}
    t0 = time.perf_counter()
    proc = subprocess.run(argv, env=env, check=False)
    outer = time.perf_counter() - t0
    after = set(runs_dir.glob("*/run.json")) if runs_dir.exists() else set()
    new = sorted(after - before, key=lambda p: p.stat().st_mtime)
    return outer, proc.returncode, (new[-1] if new else None)


def rows_from_record(record: dict, base: dict, outer: float) -> list[dict]:
    rows = []
    for stage in record.get("stages", []):
        rows.append({**base, "stage": stage["name"], "wall_s": stage.get("wall_s"),
                     "cpu_s": stage.get("cpu_s"), "peak_rss_mb": stage.get("peak_rss_mb"),
                     "status": stage.get("status"), "images_per_s": stage.get("images_per_s", ""),
                     "f1_weighted": stage.get("f1_weighted", "")})
    training = record.get("metrics", {}).get("training", {})
    rows.append({**base, "stage": "TOTAL", "wall_s": record.get("total_wall_s"),
                 "cpu_s": "", "peak_rss_mb": record.get("peak_rss_mb"), "outer_wall_s": round(outer, 3),
                 "status": record.get("status"), "images_per_s": "",
                 "f1_weighted": training.get("holdout_f1_weighted", "")})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", metavar="ID", help="load settings from experiments.yaml")
    parser.add_argument("--experiment", help="experiment id, e.g. E0, E3a")
    parser.add_argument("--label", default="", help="free-text label stored with every row")
    parser.add_argument("--command", help="cricket-detector command, e.g. 'run-all' or 'train'")
    parser.add_argument("-c", "--config", default=None)
    parser.add_argument("-o", "--override", action="append", default=[], help="fixed override")
    parser.add_argument("--env", action="append", default=[], help="fixed env var KEY=VALUE")
    parser.add_argument("--sweep", action="append", default=[],
                        help="key=v1,v2,... (config key) or env:VAR=v1,v2 (repeatable)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--order", choices=["interleaved", "sequential", "shuffled"],
                        default="interleaved",
                        help="interleaved: p1 p2 p3 p1 p2 p3 ... (spreads thermal drift)")
    parser.add_argument("--out", type=Path, default=Path("results/benchmarks/benchmarks.csv"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.catalog:
        entry = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))["experiments"].get(args.catalog)
        if entry is None:
            raise SystemExit(f"{args.catalog} not in {CATALOG}")
        if entry.get("status") != "ready":
            raise SystemExit(f"{args.catalog} is '{entry.get('status')}': {entry.get('notes', '')}")
        args.experiment = args.experiment or args.catalog
        args.command = args.command or entry["command"]
        args.override = entry.get("overrides", []) + args.override
        args.sweep = entry.get("sweep", []) + args.sweep
        args.env = entry.get("env", []) + args.env
        args.repeats = entry.get("repeats", args.repeats)
    if not args.experiment or not args.command:
        parser.error("--experiment and --command are required (or use --catalog)")

    command = args.command.split()
    fixed_env = dict(e.split("=", 1) for e in args.env)
    sweeps = [parse_sweep(s) for s in args.sweep]
    points = [dict(zip([k for k, _ in sweeps], combo, strict=True))
              for combo in itertools.product(*[v for _, v in sweeps])] or [{}]

    schedule = []  # (point_index, repeat, warmup?)
    for point_index in range(len(points)):
        schedule += [(point_index, -(w + 1), True) for w in range(args.warmup)]
    measured = [(p, r, False) for r in range(args.repeats) for p in range(len(points))]
    if args.order == "sequential":
        measured.sort(key=lambda x: (x[0], x[1]))
    elif args.order == "shuffled":
        random.Random(0).shuffle(measured)
    schedule += measured

    print(f"{args.experiment}: {len(points)} point(s) x ({args.warmup} warm-up + {args.repeats} "
          f"repeats) = {len(schedule)} runs of `cricket-detector {args.command}`")
    if args.dry_run:
        for p, r, w in schedule:
            print(f"  point {p} {points[p]} repeat {r} {'(warm-up)' if w else ''}")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.out.exists()
    machine = hashlib.sha256(platform.node().encode()).hexdigest()[:10]  # anonymous id
    with args.out.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for n, (p, repeat, warm) in enumerate(schedule, start=1):
            params = points[p]
            overrides = list(args.override) + [f"{k}={v}" for k, v in params.items()
                                               if not k.startswith("env:")]
            env_vars = {**fixed_env, **{k[4:]: v for k, v in params.items() if k.startswith("env:")}}
            runs_dir = runs_dir_for(args.config, overrides, command)
            print(f"[{n}/{len(schedule)}] point={p} {params} repeat={repeat}"
                  f"{' warm-up' if warm else ''}", flush=True)
            outer, code, record_path = run_once(command, args.config, overrides, env_vars, runs_dir)
            base = {"timestamp": datetime.now().isoformat(timespec="seconds"),
                    "experiment": args.experiment, "label": args.label, "point": p,
                    "params": json.dumps(params), "repeat": repeat, "warmup": warm,
                    "outer_wall_s": round(outer, 3), "machine": machine, "run_id": ""}
            if record_path is None:
                writer.writerow({**base, "stage": "TOTAL", "status": f"no-record(exit {code})"})
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            base["run_id"] = record.get("run_id", "")
            writer.writerows(rows_from_record(record, base, outer))
            handle.flush()
    print(f"Appended to {args.out}. Analyse with tools/analysis/scaling_analysis.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
