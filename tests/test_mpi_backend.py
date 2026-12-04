"""E6a MPI backend: block split, single-rank equality, and a real multi-rank run (if mpiexec)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cricket_detector.features.mpi_backend import block_range

pytest.importorskip("mpi4py")


@pytest.mark.parametrize("n,size", [(0, 4), (3, 4), (12, 4), (13, 4), (326, 4), (326, 10)])
def test_block_range_covers_every_item_once(n: int, size: int) -> None:
    blocks = [block_range(n, size, r) for r in range(size)]
    assert blocks[0][0] == 0 and blocks[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(blocks, blocks[1:]))          # contiguous
    lengths = [stop - start for start, stop in blocks]
    assert max(lengths) - min(lengths) <= 1                                # balanced


def test_single_rank_matches_serial(synthetic_project: Path) -> None:
    from cricket_detector.features.extractor import extract_dataset
    from cricket_detector.features.mpi_backend import extract_dataset_mpi

    paths = sorted((synthetic_project / "data/raw/train").glob("img*.png"))[:4]
    serial, _ = extract_dataset(paths, progress_every=0)
    table, report, stats = extract_dataset_mpi(paths, progress_every=0)
    assert stats["mpi_ranks"] == 1 and report.n_images_ok == 4
    assert table.equals(serial)


MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")


@pytest.mark.skipif(MPIEXEC is None, reason="no mpiexec on PATH")
def test_cli_extract_with_two_ranks_matches_serial(synthetic_project: Path) -> None:
    """``mpiexec -n 2 ... extract -o features.distributed=mpi`` writes the serial table."""
    from cricket_detector.data.io import read_features

    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src), "OMP_NUM_THREADS": "1"}
    base = [sys.executable, "-m", "cricket_detector", "extract", "--split", "train",
            "-c", str(synthetic_project / "configs/test.yaml"),
            "-o", "runtime.record_runs=false", "-o", "runtime.final_report=false"]
    serial_dir, mpi_dir = synthetic_project / "out_serial", synthetic_project / "out_mpi"
    subprocess.run([*base, "-o", f"paths.processed={serial_dir}"], check=True, env=env,
                   timeout=300)
    subprocess.run([MPIEXEC, "-n", "2", *base, "-o", f"paths.processed={mpi_dir}",
                    "-o", "features.distributed=mpi"], check=True, env=env, timeout=300)
    a = read_features(serial_dir / "features_train.csv")
    b = read_features(mpi_dir / "features_train.csv")
    assert list(a.columns) == list(b.columns)
    assert np.array_equal(a.iloc[:, 3:].to_numpy(), b.iloc[:, 3:].to_numpy())
    assert a.iloc[:, 0].tolist() == b.iloc[:, 0].tolist()
