#!/usr/bin/env python3
"""Helper checks for full_comparison.ps1 (kept in a file: PowerShell 5.1 mangles quotes in `python -c`).

    python tools/benchmarking/full_comparison_check.py library
        exit 0 if the C++ library is built and >= v1.1, else 3 (prints what it found)
    python tools/benchmarking/full_comparison_check.py verify BASE/run.json OPT/run.json BASE_GRID OPT_GRID
        prints the speed-up and correctness; exit 0 if the project quality gate passes
"""
from __future__ import annotations

import csv
import filecmp
import json
import sys


def library() -> int:
    from cricket_detector.features import cpp_backend as cb

    try:
        info = cb.library_info()
    except cb.CppBackendError as exc:
        print(f"[build] {exc}")
        return 3
    version = cb._parse_version(info["version"])
    print(f"[build] {info['version']}, {info['max_threads']} OpenMP threads available")
    return 0 if version >= cb.MIN_LIBRARY_VERSION else 3


#: Project quality gate (docs/submission/SUBMISSION_GUIDE.md): weighted F1 within +-0.01. The C++ Gabor
#: features are within 1.3e-4 absolute (4e-9 relative) of OpenCV's DFT-based filter2D, so a tile whose
#: confidence margin sits exactly on the 0.45 threshold can flip; allow a handful (0.1 %) of grid cells.
F1_TOLERANCE = 0.01
MAX_CELL_SHARE = 0.001


def _grid_cells(path: str) -> tuple[list[tuple[str, str]], list[list[str]], list[str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    cells = [i for i, name in enumerate(header) if name.startswith("c") and name[1:].isdigit()]
    keys = [(row[0], row[1]) for row in body]
    return keys, [[row[i] for i in cells] for row in body], [header[i] for i in cells]


def verify(base_json: str, opt_json: str, base_grid: str, opt_grid: str) -> int:
    base, opt = (json.load(open(p, encoding="utf-8")) for p in (base_json, opt_json))
    f1_base, f1_opt = (r["metrics"]["training"]["holdout_f1_weighted"] for r in (base, opt))
    tb, to = base["total_wall_s"], opt["total_wall_s"]
    print(f"[check] total {tb:.1f} s -> {to:.1f} s ({tb / to:.2f}x)")
    print(f"[check] hold-out F1 {f1_base:.4f} -> {f1_opt:.4f} (gate: within +-{F1_TOLERANCE})")

    if filecmp.cmp(base_grid, opt_grid, shallow=False):
        print("[check] group_03_output.csv: byte-identical")
        n_diff, n_cells = 0, 1
    else:
        keys_b, cells_b, names = _grid_cells(base_grid)
        keys_o, cells_o, _ = _grid_cells(opt_grid)
        if keys_b != keys_o:
            print("[check] group_03_output.csv: different images or row order -> FAIL")
            return 1
        diffs = [(k, names[j], a, b) for k, rb, ro in zip(keys_b, cells_b, cells_o, strict=True)
                 for j, (a, b) in enumerate(zip(rb, ro, strict=True)) if a != b]
        n_diff, n_cells = len(diffs), len(cells_b) * len(names)
        print(f"[check] group_03_output.csv: {n_diff} of {n_cells} cells differ ({n_diff / n_cells:.3%}):")
        for (image, split), cell, a, b in diffs[:10]:
            print(f"          {image} ({split}) {cell}: {a} -> {b}")
    ok = abs(f1_base - f1_opt) <= F1_TOLERANCE and n_diff / n_cells <= MAX_CELL_SHARE
    print(f"[check] quality gate: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "library":
        sys.exit(library())
    if len(sys.argv) == 6 and sys.argv[1] == "verify":
        sys.exit(verify(*sys.argv[2:]))
    print(__doc__)
    sys.exit(2)
