#!/usr/bin/env python3
"""Summarise a pipeline run and apply the correctness (quality) gate.

Reads the newest ``run.json`` of a command (or the one you pass) and prints the
status, time-to-solution, peak memory, slowest stages and model quality. Then it
applies the gate from docs/hpc/BENCHMARKING_METHODOLOGY.md section 4:

  1. hold-out weighted F1 within --tolerance (default 0.01) of the reference F1
  2. with --compare-reference: results grid (group_03_output.csv) identical to
     the saved reference copy (cell-by-cell)

The reference is either saved by you (``--save-reference`` after a trusted
baseline run, stored in <results>/reference/) or the built-in baseline value
for the config (default.yaml 0.9014, smoke.yaml 0.8652). Augmented runs and
other sizes have no built-in value: the F1 gate is skipped until you save one.

Usage (from the repository root, venv active):
    python runbook/scripts/check_run.py                          # newest run-all, default config
    python runbook/scripts/check_run.py -c configs/smoke.yaml    # newest smoke run-all
    python runbook/scripts/check_run.py --augmented --img 500    # newest run-all --augmented --img 500
    python runbook/scripts/check_run.py --command train          # newest `train` run (E3/E4 sweeps)
    python runbook/scripts/check_run.py --run results/runs/<id>/run.json
    python runbook/scripts/check_run.py --save-reference         # freeze this run as the reference
    python runbook/scripts/check_run.py --compare-reference      # gate an optimised run

Exit code: 0 = run succeeded and the gate passed (or had nothing to check), 1 = otherwise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from cricket_detector.datasets import load_run_config, parse_img

# Hold-out weighted F1 of the reference runs (full precision in runbook/RESULTS_LOG.md).
BUILTIN_REFERENCE_F1 = {"default": 0.9014058134159993, "smoke": 0.8651806759603959}
GRID_KEYS = ["ImageFileName", "TrainOrTest"]


def newest_run(runs_dir: Path, command: str) -> Path:
    candidates = sorted(runs_dir.glob(f"*-{command}-*/run.json"))
    if not candidates:
        raise SystemExit(f"No run.json for command {command!r} in {runs_dir}")
    return candidates[-1]


def summarise(record: dict, top: int) -> None:
    print(f"Run id           : {record['run_id']}")
    print(f"Command          : {' '.join(record.get('argv', [])[1:]) or record['command']}")
    print(f"Status           : {record['status']}" + (f"  ({record['error']})" if record.get("error") else ""))
    total = float(record.get("total_wall_s") or 0)
    print(f"Time-to-solution : {total:,.1f} s ({total / 60:.1f} min)")
    print(f"Peak RSS         : {record.get('peak_rss_mb', 0):,.0f} MB (main process)")
    stages = sorted(record.get("stages", []), key=lambda s: s.get("wall_s") or 0, reverse=True)
    if stages:
        print(f"\nSlowest {min(top, len(stages))} stages:")
        print(f"  {'stage':<28}{'wall s':>9}{'share':>8}{'cpu/wall':>10}")
        for st in stages[:top]:
            wall = st.get("wall_s") or 0
            cpu = st.get("cpu_s")
            ratio = f"{cpu / wall:.2f}" if cpu is not None and wall > 0 else "-"
            share = f"{100 * wall / total:.1f}%" if total else "-"
            print(f"  {st['name']:<28}{wall:>9.1f}{share:>8}{ratio:>10}")


def reference_dir(config) -> Path:
    return config.paths.results / "reference"


def load_reference_f1(config, config_path: str) -> tuple[float | None, str]:
    saved = reference_dir(config) / "reference.json"
    if saved.is_file():
        data = json.loads(saved.read_text(encoding="utf-8"))
        return float(data["holdout_f1_weighted"]), f"saved reference ({data.get('run_id')})"
    dataset = config.dataset or {}
    if dataset.get("output_suffix"):  # --augmented, or a size other than the config's own
        return None, (f"no reference for {dataset.get('tag')} yet: run once with --save-reference "
                      "after a trusted run")
    stem = Path(config_path).stem
    if stem in BUILTIN_REFERENCE_F1 and dataset.get("name", "default") == "default":
        return BUILTIN_REFERENCE_F1[stem], f"built-in {stem} baseline"
    return None, "no built-in reference for this config: run once with --save-reference"


def compare_grids(current: Path, reference: Path) -> tuple[bool, str]:
    if not reference.is_file():
        return False, f"no reference grid at {reference} (run once with --save-reference)"
    if not current.is_file():
        return False, f"no current grid at {current}"
    a = pd.read_csv(current).sort_values(GRID_KEYS).reset_index(drop=True)
    b = pd.read_csv(reference).sort_values(GRID_KEYS).reset_index(drop=True)
    if list(a.columns) != list(b.columns):
        return False, "column layout differs"
    if len(a) != len(b) or not a[GRID_KEYS].equals(b[GRID_KEYS]):
        return False, f"different images/rows ({len(a)} vs {len(b)})"
    cells = [c for c in a.columns if c not in GRID_KEYS]
    diff = int((a[cells].to_numpy() != b[cells].to_numpy()).sum())
    total = a[cells].size
    if diff == 0:
        return True, f"identical ({len(a)} rows x {len(cells)} cells)"
    return False, f"{diff} of {total} cells differ ({100 * diff / total:.2f} %)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", default="configs/default.yaml")
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--default", dest="dataset", action="store_const", const="default",
                      help="same meaning as for cricket-detector (selects the matching results folder)")
    pick.add_argument("--augmented", dest="dataset", action="store_const", const="augmented")
    parser.add_argument("--img", type=parse_img, default=None, metavar="N|all")
    parser.add_argument("--command", default="run-all", help="command whose newest run to read")
    parser.add_argument("--run", type=Path, help="explicit run.json (overrides --command)")
    parser.add_argument("--reference-f1", type=float, help="override the reference F1")
    parser.add_argument("--tolerance", type=float, default=0.01, help="allowed |dF1| (default 0.01)")
    parser.add_argument("--save-reference", action="store_true",
                        help="store this run's F1 and grid CSV as the reference")
    parser.add_argument("--compare-reference", action="store_true",
                        help="also require the grid CSV to equal the saved reference")
    parser.add_argument("--top", type=int, default=8, help="slowest stages to list")
    args = parser.parse_args()

    config = load_run_config(args.config, (), args.dataset, args.img)
    run_path = args.run or newest_run(config.runs_dir, args.command)
    if run_path.is_dir():  # accept the run folder as well as its run.json
        run_path = run_path / "run.json"
    record = json.loads(run_path.read_text(encoding="utf-8"))
    summarise(record, args.top)

    ok = record["status"] == "success"
    training = record.get("metrics", {}).get("training")
    print("\nModel quality:")
    if not training:
        print("  (this run did not include the train stage - no hold-out F1 to check)")
    else:
        f1 = float(training["holdout_f1_weighted"])
        cv = ", ".join(f"{k} {v:.4f}" for k, v in training.get("cv", {}).items())
        print(f"  best model          : {training['best_model']}")
        print(f"  CV weighted F1      : {cv}")
        print(f"  hold-out weighted F1: {f1:.4f}")
        if args.reference_f1 is not None:
            ref, source = args.reference_f1, "--reference-f1"
        else:
            ref, source = load_reference_f1(config, args.config)
        if ref is None:
            print(f"  [SKIP] F1 gate: {source}")
        else:
            delta = f1 - ref
            passed = abs(delta) <= args.tolerance
            ok &= passed
            print(f"  reference           : {ref:.4f} ({source})")
            print(f"  [{'PASS' if passed else 'FAIL'}] F1 gate: dF1 = {delta:+.4f} "
                  f"(tolerance +/-{args.tolerance})")

    if args.compare_reference:
        same, detail = compare_grids(config.output_grid_file, reference_dir(config) / config.output_grid_file.name)
        ok &= same
        print(f"  [{'PASS' if same else 'FAIL'}] grid gate: {detail}")

    if args.save_reference:
        if not (ok and training):
            print("\nNot saving a reference: the run failed, the gate failed, or it had no train stage.")
            return 1
        out = reference_dir(config)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config.output_grid_file, out / config.output_grid_file.name)
        (out / "reference.json").write_text(json.dumps({
            "run_id": record["run_id"],
            "holdout_f1_weighted": training["holdout_f1_weighted"],
            "best_model": training["best_model"],
            "total_wall_s": record.get("total_wall_s"),
        }, indent=2), encoding="utf-8")
        print(f"\nReference saved to {out}")

    print(f"\nResult: {'OK' if ok else 'NOT OK'}  ({run_path})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
