"""Full pipeline on synthetic images through the public CLI."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from cricket_detector.cli import main
from cricket_detector.data.io import read_features


@pytest.mark.slow
def test_run_all_produces_every_artifact(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    assert main(["run-all", "-c", cfg]) == 0

    processed = synthetic_project / "data/processed"
    labelled = pd.read_csv(processed / "train_labeled.csv")
    assert labelled["image"].nunique() == 12          # unlabelled.png ignored
    assert set(labelled["y"].unique()) == {0, 1, 2, 3}
    assert (synthetic_project / "artifacts/model_bundle.joblib").is_file()

    grid = pd.read_csv(synthetic_project / "results/group_03_output.csv")
    assert grid["TrainOrTest"].value_counts().to_dict() == {"Train": 12, "Test": 3}
    assert grid.filter(like="c").isin([0, 1, 2, 3]).all().all()

    marked = list((synthetic_project / "results/marked/test").glob("marked_*.png"))
    assert len(marked) == 3

    runs = sorted((synthetic_project / "results/runs").glob("*/run.json"))
    record = json.loads(runs[-1].read_text())
    assert record["status"] == "success"
    names = [s["name"] for s in record["stages"]]
    assert {"extract.train", "label.merge", "train.selection", "predict.test.infer"} <= set(names)
    assert all(s["wall_s"] >= 0 for s in record["stages"])
    assert record["dataset"]["name"] == "default" and "profiler" in record

    # every run gets its own summary and updates the cumulative results document
    assert (runs[-1].parent / "summary.md").is_file()
    report = (synthetic_project / "final/RESULTS.md").read_text(encoding="utf-8")
    assert record["run_id"] in report and "| **default** |" in report
    ledger = (synthetic_project / "final/run_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(ledger[-1])["run_id"] == record["run_id"]


@pytest.mark.slow
def test_run_all_with_npy_float32_storage(synthetic_project):
    """E1a + E1b: no CSV feature files, labelled matrix hard-linked, same deliverables."""
    cfg = str(synthetic_project / "configs/test.yaml")
    assert main(["run-all", "-c", cfg, "-o", "storage.format=npy", "-o", "storage.dtype=float32"]) == 0

    processed = synthetic_project / "data/processed"
    assert not list(processed.glob("*.csv"))
    labelled = read_features(processed / "train_labeled.npy")
    assert labelled["image"].nunique() == 12 and labelled["x_hog_0"].dtype == np.float32
    assert set(labelled["y"].unique()) == {0, 1, 2, 3}
    assert os.path.samefile(processed / "features_train.npy", processed / "train_labeled.npy")

    record = json.loads(sorted((synthetic_project / "results/runs").glob("*/run.json"))[-1].read_text())
    assert record["status"] == "success"
    label_write = next(s for s in record["stages"] if s["name"] == "label.write")
    assert label_write["format"] == "npy" and label_write["linked"] is True
    grid = pd.read_csv(synthetic_project / "results/group_03_output.csv")
    assert grid["TrainOrTest"].value_counts().to_dict() == {"Train": 12, "Test": 3}


@pytest.mark.slow
def test_failure_is_recorded_and_returns_1(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    assert main(["train", "-c", cfg]) == 1  # no features yet
    record = json.loads(next((synthetic_project / "results/runs").glob("*/run.json")).read_text())
    assert record["status"] == "failed" and "FileNotFoundError" in record["error"]


def test_bad_override_returns_2(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    assert main(["info", "-c", cfg, "-o", "training.nope=1"]) == 2


@pytest.mark.slow
def test_run_all_with_binary_storage(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    assert main(["run-all", "-c", cfg, "-o", "features.storage=npz"]) == 0

    processed = synthetic_project / "data/processed"
    assert sorted(p.name for p in processed.iterdir()) == [
        "features_test.npz", "features_train.npz", "train_labeled.npz"]
    grid = pd.read_csv(synthetic_project / "results/group_03_output.csv")  # submission stays CSV
    assert grid["TrainOrTest"].value_counts().to_dict() == {"Train": 12, "Test": 3}
    record = json.loads(sorted((synthetic_project / "results/runs").glob("*/run.json"))[-1].read_text())
    writes = [s for s in record["stages"] if s["name"].endswith(".write") and "format" in s]
    assert writes and all(s["format"] == "npz" for s in writes)
