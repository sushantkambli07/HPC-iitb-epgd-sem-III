"""Correctness gate for the HPC changes (plan §9.5): every optimised path must give the
same result as the baseline path. Speed is measured elsewhere (tools/); here we only prove
that nothing changed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cricket_detector.cli import main
from cricket_detector.features.extractor import (
    FeatureOptions,
    extract_dataset,
    extract_image_features,
)
from cricket_detector.features.parallel import ProcessPoolExtractor, make_tasks
from tests.conftest import draw_synthetic_image


@pytest.fixture(scope="module")
def image_paths(tmp_path_factory) -> list[Path]:
    folder = tmp_path_factory.mktemp("imgs")
    paths = []
    for i in range(5):
        path = folder / f"img{i}.png"
        draw_synthetic_image(path, seed=i)
        paths.append(path)
    (folder / "broken.png").write_bytes(b"not an image")  # must be skipped, not crash
    paths.insert(2, folder / "broken.png")
    return paths


# --------------------------------------------------------------------------- S1 / S2
@pytest.mark.parametrize("lean,contiguous", [(True, False), (False, True), (True, True)])
def test_lean_and_contiguous_descriptors_are_bit_identical(image_paths, lean, contiguous):
    baseline = extract_image_features(image_paths[0])
    optimised = extract_image_features(image_paths[0], FeatureOptions(lean, contiguous))
    assert np.array_equal(baseline, optimised)


# --------------------------------------------------------------------------- P1 scheduling
@pytest.mark.parametrize("schedule", ["static", "dynamic", "guided"])
def test_make_tasks_covers_every_item_once(schedule):
    for n, p, c in [(326, 6, 1), (326, 6, 4), (7, 3, 2), (1, 6, 1), (0, 4, 1)]:
        tasks = make_tasks(n, p, schedule, c)
        flat = [i for t in tasks for i in t]
        assert flat == list(range(n))
    assert len(make_tasks(326, 6, "static")) == 6  # one contiguous block per worker
    guided = [len(t) for t in make_tasks(326, 6, "guided", 2)]
    assert guided == sorted(guided, reverse=True)  # decreasing chunk sizes


# --------------------------------------------------------------------------- P1 / P2 / P3 / S5
@pytest.mark.slow
@pytest.mark.parametrize("schedule,shared,dtype", [
    ("dynamic", True, "float64"),
    ("static", False, "float64"),
    ("guided", True, "float32"),
])
def test_process_pool_matches_serial(image_paths, schedule, shared, dtype):
    serial = extract_dataset(image_paths, progress_every=0, dtype=dtype)
    with ProcessPoolExtractor(workers=2, schedule=schedule, chunksize=1,
                              shared_memory=shared, progress_every=0,
                              options=FeatureOptions(lean=True)) as pool:
        parallel = pool.extract(image_paths, dtype)
        startup = pool.startup
    assert parallel.names == serial.names  # same order, broken image skipped in both
    assert parallel.report.failed_images == serial.report.failed_images == ["broken.png"]
    assert parallel.matrix.dtype == np.dtype(dtype)
    assert np.array_equal(parallel.matrix, serial.matrix)
    # S5: workers never load the heavy training/plotting libraries
    assert startup["worker_heavy_modules"] == []
    assert startup["distinct_worker_pids"] == 2
    assert startup["worker_cv2_threads"] == [1]  # P3


@pytest.mark.slow
def test_pool_is_reused_across_calls(image_paths):
    with ProcessPoolExtractor(workers=2, progress_every=0) as pool:
        first = pool.extract(image_paths[:2])
        second = pool.extract(image_paths[3:])
    assert first.names == ["img0.png", "img1.png"]
    assert second.names == ["img2.png", "img3.png", "img4.png"]


# --------------------------------------------------------------------------- P5 / P6 / I1
@pytest.fixture(scope="module")
def small_problem():
    from sklearn.datasets import make_classification

    X, y = make_classification(n_samples=400, n_features=12, n_informative=6, n_classes=4,
                               random_state=0)
    return X, y


def test_p5_cv_scores_identical_without_calibration(small_problem):
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.svm import SVC

    from cricket_detector.config import TrainingConfig
    from cricket_detector.modeling.trainer import _estimator_for_cv

    X, y = small_problem
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)
    model = SVC(C=10, probability=True, random_state=0)
    fast = _estimator_for_cv(model, TrainingConfig(cv_svc_calibration=False))
    assert fast is not model and model.probability is True  # final model untouched
    baseline = cross_val_score(model, X, y, cv=skf, scoring="f1_weighted")
    optimised = cross_val_score(fast, X, y, cv=skf, scoring="f1_weighted")
    assert np.array_equal(baseline, optimised)


def test_p6_flat_cv_matches_cross_val_score(small_problem):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.svm import SVC

    from cricket_detector.config import TrainingConfig
    from cricket_detector.modeling.trainer import _flat_cross_val_scores

    X, y = small_problem
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)
    models = {"RF": RandomForestClassifier(n_estimators=20, random_state=0, n_jobs=1),
              "SVC": SVC(C=10, random_state=0)}
    flat = _flat_cross_val_scores(models, X, y, skf, TrainingConfig(cv_n_jobs=2))
    for name, model in models.items():
        expected = cross_val_score(model, X, y, cv=skf, scoring="f1_weighted")
        assert np.array_equal(flat[name], expected)


def test_i1_block_parallel_prediction_is_identical(small_problem):
    from sklearn.preprocessing import RobustScaler
    from sklearn.svm import SVC

    from cricket_detector.inference.predictor import Predictor
    from cricket_detector.modeling.artifacts import ModelBundle

    X, y = small_problem
    model = SVC(probability=True, random_state=0).fit(X, y)
    cols = [f"f{i}" for i in range(X.shape[1])]
    bundle = ModelBundle(model=model, model_name="SVC", selector=None,
                         scaler=RobustScaler().fit(X), pca=None, feature_columns=cols)
    table = pd.DataFrame(X, columns=cols)
    serial = Predictor(bundle).predict(table)
    parallel = Predictor(bundle, n_jobs=3, block_size=50).predict(table)
    assert np.array_equal(serial.y_pred, parallel.y_pred)
    assert np.array_equal(serial.proba, parallel.proba)


# --------------------------------------------------------------------------- S4 / whole pipeline
def _run(project: Path, results: str, *overrides: str) -> dict:
    cfg = str(project / "configs/test.yaml")
    args = ["run-all", "-c", cfg, "-o", f"paths.results={results}"]
    for o in overrides:
        args += ["-o", o]
    assert main(args) == 0
    runs = sorted((project / results / "runs").glob("*/run.json"))
    return json.loads(runs[-1].read_text())


@pytest.mark.slow
def test_hpc_pipeline_gives_the_same_predictions_as_the_baseline(synthetic_project):
    baseline = _run(synthetic_project, "results")
    base_grid = pd.read_csv(synthetic_project / "results/group_03_output.csv")
    base_features = pd.read_csv(synthetic_project / "data/processed/features_train.csv")

    optimised = _run(
        synthetic_project, "results_hpc",
        "features.lean=true", "storage.format=npy",
        "execution.backend=process", "execution.workers=2", "execution.schedule=dynamic",
        "training.cv_svc_calibration=false", "training.cv_flat=true",
        "training.refit_only_best=true", "training.feature_selection.rfe_n_jobs=2",
        "inference.n_jobs=2", "inference.block_size=64",
    )
    hpc_grid = pd.read_csv(synthetic_project / "results_hpc/group_03_output.csv")
    processed = synthetic_project / "data/processed"

    # S4 files: binary matrix + small sidecars, no 3,293-column CSV rewrite by `label`.
    matrix = np.load(processed / "features_train.npy")
    meta = pd.read_csv(processed / "features_train.meta.csv")
    labelled = pd.read_csv(processed / "train_labeled.meta.csv")
    assert list(labelled.columns) == ["image", "tile_i", "tile_j", "y", "row"]
    assert matrix.shape == (len(meta), 3290)
    # CSV text vs binary: equal to the last bit (pandas writes round-trip digits).
    assert np.array_equal(matrix, base_features.iloc[:, 3:].to_numpy())

    pd.testing.assert_frame_equal(hpc_grid, base_grid)
    assert (optimised["metrics"]["training"]["cv"] == baseline["metrics"]["training"]["cv"])
    assert (optimised["metrics"]["training"]["holdout_f1_weighted"]
            == baseline["metrics"]["training"]["holdout_f1_weighted"])
    names = {s["name"] for s in optimised["stages"]}
    assert {"extract.pool_start", "train.cv", "predict.test.infer"} <= names
    extract = next(s for s in optimised["stages"] if s["name"] == "extract.train")
    assert extract["workers_used"] >= 1 and "imbalance_max_over_mean" in extract


def test_config_rejects_bad_hpc_values(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    assert main(["info", "-c", cfg, "-o", "execution.schedule=random"]) == 2
    assert main(["info", "-c", cfg, "-o", "storage.dtype=float32"]) == 2  # needs npy


def test_shipped_configs_load():
    from cricket_detector.config import load_config

    root = Path(__file__).resolve().parents[1] / "configs"
    hpc = load_config(root / "hpc.yaml")
    assert hpc.execution.backend == "process" and hpc.storage.format == "npy"
    aug = load_config(root / "experiments/augmented_hpc.yaml")
    assert aug.paths.train_images.name == "train" and "augmented" in str(aug.paths.train_images)
    default = load_config(root / "default.yaml")
    assert default.execution.backend == "serial" and default.storage.format == "csv"
    assert default.features.lean is False and default.training.cv_svc_calibration is True


@pytest.mark.skipif(shutil.which("mpiexec") is None, reason="no MPI runtime (plan §4)")
def test_mpi_backend_matches_serial(image_paths, tmp_path):  # pragma: no cover
    import subprocess
    import sys

    script = tmp_path / "run_mpi.py"
    out = tmp_path / "mpi.npy"
    script.write_text(
        "import sys, numpy as np\n"
        "from pathlib import Path\n"
        "from cricket_detector.features.mpi_backend import extract_mpi\n"
        "paths=[Path(p) for p in sys.argv[2:]]\n"
        "res=extract_mpi(paths, gather='gatherv')\n"
        "if res is not None: np.save(sys.argv[1], res.matrix)\n", encoding="utf-8")
    subprocess.run(["mpiexec", "-n", "2", sys.executable, str(script), str(out),
                    *map(str, image_paths)], check=True)
    serial = extract_dataset(image_paths, progress_every=0)
    assert np.array_equal(np.load(out), serial.matrix)
