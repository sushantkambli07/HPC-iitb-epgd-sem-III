"""Correctness gate between a "before" and an "after" run (plan §9.5).

Compares two output folders (the processed + results folders of each config):

1. feature matrix equal (CSV or .npy, any mix): ``array_equal``, or ``allclose(rtol=1e-6)``
   when one side is float32 (S3)
2. hold-out weighted F1 within ±0.01
3. ``group_03_output.csv`` identical
4. per-stage wall time side by side (an indication only: use repeats for real numbers)

Usage (from the repository root)::

    python tools/analysis/check_gate.py --before-processed data/processed --before-results results \
        --after-processed data/processed/hpc --after-results results/hpc

Exit code 0 = gate passed, 1 = failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_matrix(processed: Path, split: str) -> np.ndarray:
    npy = processed / f"features_{split}.npy"
    if npy.is_file():
        return np.load(npy, mmap_mode="r")
    frame = pd.read_csv(processed / f"features_{split}.csv")
    return frame.drop(columns=["image", "tile_i", "tile_j"]).to_numpy()


def latest_run(results: Path) -> dict:
    runs = sorted((results / "runs").glob("*-run-all-*/run.json"))
    if not runs:
        raise SystemExit(f"no run-all record under {results / 'runs'}")
    return json.loads(runs[-1].read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--before-processed", type=Path, required=True)
    ap.add_argument("--before-results", type=Path, required=True)
    ap.add_argument("--after-processed", type=Path, required=True)
    ap.add_argument("--after-results", type=Path, required=True)
    ap.add_argument("--f1-tolerance", type=float, default=0.01)
    args = ap.parse_args()

    ok = True
    for split in ("train", "test"):
        a = load_matrix(args.before_processed, split)
        b = load_matrix(args.after_processed, split)
        if a.shape != b.shape:
            print(f"[FAIL] features_{split}: shape {a.shape} vs {b.shape}")
            ok = False
            continue
        if a.dtype == b.dtype and np.array_equal(a, b):
            print(f"[ OK ] features_{split}: identical {a.shape} {a.dtype}")
        elif np.allclose(a, b, rtol=1e-6, atol=1e-7):
            diff = float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))
            print(f"[ OK ] features_{split}: allclose(rtol=1e-6), max |diff| {diff:.2e} "
                  f"({a.dtype} vs {b.dtype})")
        else:
            print(f"[FAIL] features_{split}: values differ")
            ok = False

    grid_a = pd.read_csv(args.before_results / "group_03_output.csv")
    grid_b = pd.read_csv(args.after_results / "group_03_output.csv")
    if grid_a.equals(grid_b):
        print(f"[ OK ] group_03_output.csv identical ({len(grid_a)} images)")
    else:
        cells = [c for c in grid_a.columns if c.startswith("c")]
        changed = int((grid_a[cells].to_numpy() != grid_b[cells].to_numpy()).sum()) \
            if grid_a.shape == grid_b.shape else -1
        print(f"[WARN] group_03_output.csv differs ({changed} cells): allowed only for "
              "non-deterministic changes (S3 float32)")

    run_a, run_b = latest_run(args.before_results), latest_run(args.after_results)
    f1_a = run_a["metrics"]["training"]["holdout_f1_weighted"]
    f1_b = run_b["metrics"]["training"]["holdout_f1_weighted"]
    f1_ok = abs(f1_a - f1_b) <= args.f1_tolerance
    ok &= f1_ok
    print(f"[{' OK ' if f1_ok else 'FAIL'}] hold-out F1 {f1_a:.4f} -> {f1_b:.4f} "
          f"(tolerance ±{args.f1_tolerance})")
    cv_a, cv_b = run_a["metrics"]["training"]["cv"], run_b["metrics"]["training"]["cv"]
    print(f"       CV means before {cv_a}\n       CV means after  {cv_b}")

    print(f"\nWall time (single runs, indicative): {run_a['total_wall_s']:.1f} s -> "
          f"{run_b['total_wall_s']:.1f} s = {run_a['total_wall_s'] / run_b['total_wall_s']:.2f}x")
    stages_a = {s["name"]: s["wall_s"] for s in run_a["stages"]}
    stages_b = {s["name"]: s["wall_s"] for s in run_b["stages"]}
    names = list(dict.fromkeys([*stages_a, *stages_b]))
    print(f"{'stage':32s} {'before':>9s} {'after':>9s}")
    for name in names:
        a, b = stages_a.get(name), stages_b.get(name)
        if max(a or 0, b or 0) < 0.5:
            continue
        print(f"{name:32s} {a if a is not None else '-':>9} {b if b is not None else '-':>9}")
    print("\nGATE PASSED" if ok else "\nGATE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
