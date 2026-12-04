#!/usr/bin/env python3
"""Quality gate for optimisations that change the results (Phase B of OPTIMISATION_PLAN_AUGMENTED.md).

Compares a candidate run with a reference run (normally the Phase A run, which is bit-identical
to the run before it) and checks the gate of the plan, section 4:

* CV F1 of every model, hold-out F1 and in-sample F1 within ``--tolerance`` (default 0.01);

and reports, without a threshold:

* how many tiles change label in ``group_03_output.csv`` (train and test), and between which classes;
* how many raw labels change (``prediction_raw``) and how many tiles the margin rule moves;
* how far the class probabilities move;
* how many of the selected features are the same (from the two model bundles).

Each argument is a results folder (``results/<preset>/<dataset>``); the newest successful
``run-all`` record in its ``runs/`` folder gives the scores and the bundle location.

Usage:
    python tools/analysis/quality_gate.py --reference results/augmented_optimised/augmented_all \\
        --candidate results/augmented_phase_b/augmented_all
    ... --out results/augmented_phase_b/augmented_all/quality_gate.md
Exit code 0 = PASS, 1 = FAIL, 2 = missing inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cricket_detector.constants import CLASS_NAMES  # noqa: E402

KEYS = ["image", "tile_i", "tile_j"]


class GateInputError(RuntimeError):
    """A results folder lacks the files the gate needs."""


def latest_run(results: Path) -> dict:
    """The newest successful run-all record under ``results/runs``."""
    for run_json in sorted((results / "runs").glob("*/run.json"), reverse=True):
        record = json.loads(run_json.read_text(encoding="utf-8"))
        if record.get("command") == "run-all" and record.get("status") == "success":
            record["_path"] = run_json
            return record
    raise GateInputError(f"no successful run-all record in {results / 'runs'}")


def scores(record: dict) -> dict[str, float]:
    metrics = record.get("metrics", {})
    training = metrics.get("training", {})
    out = {f"CV F1 {name}": float(v) for name, v in (training.get("cv") or {}).items()}
    out["hold-out F1"] = float(training.get("holdout_f1_weighted", float("nan")))
    out["in-sample F1"] = float(metrics.get("train_metrics", {}).get("f1_weighted", float("nan")))
    return out


def grid_changes(ref: Path, cand: Path) -> tuple[dict[str, int], pd.DataFrame]:
    """Tiles whose label differs in ``group_03_output.csv``, per split, and the class transitions."""
    a, b = pd.read_csv(ref), pd.read_csv(cand)
    key = ["ImageFileName", "TrainOrTest"]
    merged = a.merge(b, on=key, suffixes=("_ref", "_new"), how="inner", validate="one_to_one")
    if len(merged) != len(a) or len(merged) != len(b):
        raise GateInputError(f"the two grids cover different images ({len(a)} vs {len(b)} rows)")
    cells = [c for c in a.columns if c not in key]
    old = merged[[f"{c}_ref" for c in cells]].to_numpy()
    new = merged[[f"{c}_new" for c in cells]].to_numpy()
    changed = old != new
    per_split = {split: int(changed[merged["TrainOrTest"].to_numpy() == split].sum())
                 for split in sorted(merged["TrainOrTest"].unique())}
    per_split["total tiles"] = int(old.size)
    transitions = pd.crosstab(pd.Series(old[changed], name="reference"),
                              pd.Series(new[changed], name="candidate"))
    return per_split, transitions


def prediction_changes(ref: Path, cand: Path) -> dict[str, float]:
    a, b = pd.read_csv(ref), pd.read_csv(cand)
    m = a.merge(b, on=KEYS, suffixes=("_ref", "_new"), validate="one_to_one")
    probs = [c for c in a.columns if c.startswith("prob_class_")]
    diff = np.abs(m[[f"{c}_new" for c in probs]].to_numpy() - m[[f"{c}_ref" for c in probs]].to_numpy())
    return {
        "tiles": len(m),
        "raw label changed": int((m["prediction_raw_ref"] != m["prediction_raw_new"]).sum()),
        "final label changed": int((m["prediction_ref"] != m["prediction_new"]).sum()),
        "moved by margin rule (reference)": int((m["prediction_ref"] != m["prediction_raw_ref"]).sum()),
        "moved by margin rule (candidate)": int((m["prediction_new"] != m["prediction_raw_new"]).sum()),
        "probability change, max": float(diff.max()) if diff.size else 0.0,
        "probability change, median": float(np.median(diff)) if diff.size else 0.0,
    }


def selected_features(record: dict) -> list[str] | None:
    """Names of the features the bundle's selector keeps (None if the bundle is unavailable)."""
    artifacts = Path(record.get("config", {}).get("paths", {}).get("artifacts", ""))
    bundle_file = artifacts / "model_bundle.joblib"
    if not bundle_file.is_file():
        return None
    from cricket_detector.modeling.artifacts import ModelBundle  # noqa: PLC0415 - heavy import

    bundle = ModelBundle.load(bundle_file)
    names = np.asarray(bundle.feature_columns)
    steps = bundle.selector if isinstance(bundle.selector, tuple) else (bundle.selector,)
    for step in steps:
        if step is not None:
            names = names[step.get_support()]
    return list(names)


def gate(reference: Path, candidate: Path, tolerance: float) -> tuple[bool, str]:
    ref_run, cand_run = latest_run(reference), latest_run(candidate)
    s_ref, s_new = scores(ref_run), scores(cand_run)
    lines = [f"# Quality gate: `{candidate.relative_to(ROOT) if candidate.is_relative_to(ROOT) else candidate}`",
             "",
             f"Reference run `{ref_run['run_id']}`, candidate run `{cand_run['run_id']}`, tolerance ±{tolerance}.",
             "", "| Score | Reference | Candidate | Difference | Within tolerance |", "|---|---:|---:|---:|---|"]
    passed = True
    for name in s_ref:
        if name not in s_new:
            continue
        delta = s_new[name] - s_ref[name]
        ok = bool(abs(delta) <= tolerance)
        passed &= ok
        lines.append(f"| {name} | {s_ref[name]:.6f} | {s_new[name]:.6f} | {delta:+.6f} | {'yes' if ok else '**no**'} |")
    lines += ["", f"**Gate: {'PASS' if passed else 'FAIL'}**", ""]

    per_split, transitions = grid_changes(reference / "group_03_output.csv", candidate / "group_03_output.csv")
    total = per_split.pop("total tiles")
    changed = sum(per_split.values())
    lines += ["## Tiles that change label (`group_03_output.csv`)", "",
              f"{changed:,} of {total:,} tiles ({100 * changed / total:.3f} %): "
              + ", ".join(f"{split} {n:,}" for split, n in per_split.items()) + ".", ""]
    if changed:
        table = transitions.rename(index=CLASS_NAMES, columns=CLASS_NAMES)
        lines += ["| Reference → candidate | " + " | ".join(map(str, table.columns)) + " |",
                  "|---|" + "---:|" * len(table.columns)]
        lines += [f"| {idx} | " + " | ".join(f"{int(v):,}" for v in row) + " |" for idx, row in table.iterrows()]
        lines.append("")

    lines += ["## Predictions", "", "| | " + " | ".join(("train", "test")) + " |", "|---|---:|---:|"]
    stats = {}
    for split in ("train", "test"):
        ref_file = reference / "predictions" / f"predictions_{split}.csv"
        new_file = candidate / "predictions" / f"predictions_{split}.csv"
        if ref_file.is_file() and new_file.is_file():
            stats[split] = prediction_changes(ref_file, new_file)
    if stats:
        for key in next(iter(stats.values())):
            cells = []
            for split in ("train", "test"):
                v = stats.get(split, {}).get(key)
                cells.append("–" if v is None else (f"{v:.4f}" if isinstance(v, float) else f"{v:,}"))
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines.append("")

    f_ref, f_new = selected_features(ref_run), selected_features(cand_run)
    lines += ["## Selected features", ""]
    if f_ref is None or f_new is None:
        lines.append("A model bundle is missing, so the selected features were not compared.")
    else:
        common = len(set(f_ref) & set(f_new))
        lines.append(f"{common} of {len(f_ref)} selected features are the same "
                     f"({len(set(f_new) - set(f_ref))} new, {len(set(f_ref) - set(f_new))} dropped).")
    lines.append("")
    return passed, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True, help="results folder of the reference run")
    parser.add_argument("--candidate", type=Path, required=True, help="results folder of the candidate run")
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--out", type=Path, help="also write the report to this Markdown file")
    args = parser.parse_args(argv)
    reference = args.reference if args.reference.is_absolute() else ROOT / args.reference
    candidate = args.candidate if args.candidate.is_absolute() else ROOT / args.candidate
    try:
        passed, report = gate(reference, candidate, args.tolerance)
    except (GateInputError, FileNotFoundError) as exc:
        print(f"quality gate: {exc}", file=sys.stderr)
        return 2
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
