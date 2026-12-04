#!/usr/bin/env python3
"""Line up a PCM counter time series with the stages of a run: one roofline point per stage.

Inputs
    a PCM folder written by ``pcm_run.py`` (``pcm-timeseries.csv`` + ``meta.json``) and
    the ``steps.csv`` of the run (``results/runs/<run_id>/steps.csv``).

For every stage, each PCM sample is weighted by how many seconds of it fall inside the stage, and
the stage gets the weighted means of:

    GFLOP/s   (Retired SSE/AVX Flops)        -> achieved performance P
    DRAM GB/s (L2 fills from local DRAM)     -> memory traffic
    I = GFLOP/s / DRAM GB/s                  -> arithmetic intensity (FLOP/byte)
    IPC, effective clock, utilisation, top-down slots (Retiring, Frontend, Bad spec., Backend)

Caveats (put them in the report): PCM counts the whole machine, so keep it idle; the DRAM figure
counts reads that fill L2 (not write-backs); "SSE/AVX FLOPs" also counts the scalar float maths of
the Python interpreter. Stages shorter than two samples are marked ``low_confidence``.

    python tools/profiling/pcm_stage_join.py results/profiling/pcm/w2_run results/w2/runs/<run_id>

Writes ``stage_counters.csv`` and ``stage_counters.md`` into the PCM folder.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = {
    "gflops": "Retired SSE/AVX Flops(GFLOPs)",
    "dram_gbs": "L2 fills from local DRAM (GB/s)",
    "dram_demand_gbs": "Dmd fills from local DRAM (GB/s)",
    "ipc": "IPC (Sys + User)",
    "eff_mhz": "Eff Freq (MHz)",
    "util_pct": "Utilization (%)",
    "retiring": "Retiring",
    "frontend": "Frontend_Bound",
    "bad_spec": "Bad_Speculation",
    "backend_mem": "Backend_Bound.Memory",
    "backend_cpu": "Backend_Bound.CPU",
}


def read_pcm(folder: Path) -> tuple[pd.DataFrame, dict]:
    """Return the PCM samples with ``t0``/``t1`` epoch columns, plus the meta data."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    lines = (folder / "pcm-timeseries.csv").read_text(encoding="utf-8", errors="replace").splitlines()
    interval_ms = next((float(ln.split(",")[1]) for ln in lines if ln.startswith("Sample interval (ms)")),
                       float(meta.get("requested_interval_ms", 1024)))
    start = next(i for i, ln in enumerate(lines) if ln.startswith("System (Aggregated)"))
    header, rows = lines[start + 1], []
    for line in lines[start + 2:]:
        if not line.strip() or not (line[0].isdigit() or line[0] in "-."):
            break
        rows.append(line)
    df = pd.read_csv(io.StringIO("\n".join([header, *rows])))
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    step = interval_ms / 1000.0
    # PCM starts sampling a few ms after launch; anchor the last sample to the recorded end
    # when the counts disagree by more than one interval, else to the start.
    # Seen on 3 Dec (uProf 6.0): on a 2 h 20 min run PCM wrote only the LAST 1,332 samples
    # (25 min). Anchoring to the end keeps those samples on the right stages; the earlier stages
    # get covered_s = 0. For long runs use a larger --interval in pcm_run.py.
    t0 = meta["start_epoch"]
    span = meta["end_epoch"] - t0
    meta["coverage"] = min(1.0, len(df) * step / span) if span > 0 else 1.0
    if abs(span - len(df) * step) > step:
        t0 = meta["end_epoch"] - len(df) * step
    if meta["coverage"] < 0.9:
        print(f"WARNING: PCM samples cover only {meta['coverage']:.0%} of the run "
              f"(the last {len(df) * step / 60:.0f} min of {span / 60:.0f} min); "
              "stages before that have no counters.", file=sys.stderr)
    df["t0"] = t0 + np.arange(len(df)) * step
    df["t1"] = df["t0"] + step
    meta["interval_s"] = step
    return df, meta


def join(pcm: pd.DataFrame, steps: pd.DataFrame, interval_s: float) -> pd.DataFrame:
    out = []
    for _, st in steps.iterrows():
        if st["stage"] == "TOTAL":
            continue
        a, b = float(st["started_epoch"]), float(st["ended_epoch"])
        overlap = (np.minimum(pcm["t1"], b) - np.maximum(pcm["t0"], a)).clip(lower=0)
        covered = float(overlap.sum())
        row = {"stage": st["stage"], "wall_s": float(st["wall_s"]), "covered_s": round(covered, 2),
               "low_confidence": covered < 2 * interval_s}
        if covered > 0:
            w = overlap / covered
            for key, col in COLUMNS.items():
                if col in pcm.columns:
                    row[key] = float((pcm[col] * w).sum())
            if row.get("dram_gbs"):
                row["intensity_flop_per_byte"] = row["gflops"] / row["dram_gbs"]
        out.append(row)
    return pd.DataFrame(out)


def markdown_table(df: pd.DataFrame) -> str:
    """A plain Markdown table (no extra dependency)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pcm_dir", type=Path)
    ap.add_argument("run_dir", type=Path, help="results/<...>/runs/<run_id> (with steps.csv)")
    args = ap.parse_args()
    pcm, meta = read_pcm(args.pcm_dir)
    steps = pd.read_csv(args.run_dir / "steps.csv")
    table = join(pcm, steps, meta["interval_s"])
    table.to_csv(args.pcm_dir / "stage_counters.csv", index=False)

    show = table[table["covered_s"] > 0].copy()
    cols = [c for c in ("stage", "wall_s", "gflops", "dram_gbs", "intensity_flop_per_byte", "ipc",
                        "eff_mhz", "util_pct", "retiring", "frontend", "bad_spec", "backend_mem",
                        "backend_cpu", "low_confidence") if c in show.columns]
    md = ["# PCM counters per stage", "",
          f"PCM folder `{args.pcm_dir}`, run `{args.run_dir.name}`, sample interval "
          f"{meta['interval_s']:.3f} s, samples cover {meta['coverage']:.0%} of the run. "
          "System-wide counters; see the caveats in pcm_stage_join.py.", "",
          markdown_table(show[cols].round(3))]
    (args.pcm_dir / "stage_counters.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(show[cols].round(2).to_string(index=False))
    print(f"written: {args.pcm_dir / 'stage_counters.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
