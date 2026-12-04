"""Phase A of runbook/OPTIMISATION_PLAN_AUGMENTED.md: every switch must leave the results bit-identical.

A1 cv_probability, A2 concurrent schedule, A3 parallel inference, A4 parallel overlays,
A5 OpenCV threads, A6 edge + shape in the load step, A7 final-fit kernel cache.
"""

from __future__ import annotations

from functools import partial

import cv2
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC

from cricket_detector.cli import main
from cricket_detector.config import ConfigError, load_config
from cricket_detector.features import cpp_backend
from cricket_detector.features.extractor import extract_dataset, opencv_threads
from cricket_detector.inference.marker import draw_overlays
from cricket_detector.inference.predictor import parallel_predict
from cricket_detector.modeling.trainer import train_model
from cricket_detector.observability import RunRecorder

from .conftest import draw_synthetic_image

PHASE_A = [
    "training.schedule=concurrent", "training.cv_n_jobs=2",
    "training.models.svc.cv_probability=false", "training.models.svc.final_cache_size=64",
    "inference.n_jobs=2", "marker.n_jobs=2", "features.opencv_threads=0",
]


def _data(n=480, seed=0):
    return make_classification(n_samples=n, n_features=12, n_informative=8, n_classes=4,
                               n_clusters_per_class=1, random_state=seed)


def _config(tmp_path, overrides=()):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("paths: {root: .}\n", encoding="utf-8")
    base = ["training.cv_folds=3", "training.cv_n_jobs=1", "training.feature_selection.method=none",
            "training.sampling.strategy=none", "training.models.random_forest.n_estimators=15"]
    return load_config(cfg, [*base, *overrides])


def _table(X, y) -> pd.DataFrame:
    df = pd.DataFrame(X, columns=[f"x_f_{k}" for k in range(X.shape[1])])
    df.insert(0, "image", [f"img{i // 64}.png" for i in range(len(df))])
    df.insert(1, "tile_i", (np.arange(len(df)) % 64) // 8)
    df.insert(2, "tile_j", np.arange(len(df)) % 8)
    df["y"] = y
    return df


def test_cv_without_probability_gives_the_same_scores():  # A1
    X, y = _data()
    svc = SVC(C=10.0, probability=True, class_weight="balanced", random_state=42)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    with_calibration = cross_val_score(svc, X, y, cv=skf, scoring="f1_weighted")
    without = cross_val_score(clone(svc).set_params(probability=False), X, y, cv=skf,
                              scoring="f1_weighted")
    np.testing.assert_array_equal(with_calibration, without)


def test_concurrent_schedule_matches_the_sequential_one(tmp_path):  # A1 + A2 + A7
    X, y = _data()
    df = _table(X, y)
    recorder = RunRecorder("train", tmp_path / "runs", enabled=False)
    sequential = train_model(df, _config(tmp_path), recorder)
    concurrent = train_model(df, _config(tmp_path, PHASE_A), recorder)

    assert concurrent.cv_results == sequential.cv_results  # every fold score, bit for bit
    assert concurrent.holdout_metrics["f1_weighted"] == sequential.holdout_metrics["f1_weighted"]
    a, b = sequential.bundle.model, concurrent.bundle.model
    assert concurrent.bundle.model_name == sequential.bundle.model_name
    assert a.get_params() == b.get_params()  # n_jobs, cache_size and probability restored
    features = df.filter(like="x_f_").to_numpy()
    Z = sequential.bundle.pca.transform(sequential.bundle.scaler.transform(features))
    np.testing.assert_array_equal(a.predict(Z), b.predict(Z))
    np.testing.assert_array_equal(a.predict_proba(Z), b.predict_proba(Z))

    names = [s["name"] for s in recorder.stages]
    assert "train.models" in names and "train.cv.SVC-RBF" in names
    stage = next(s for s in recorder.stages if s["name"] == "train.models")
    assert stage["tasks"] == 2 * (3 + 1) and set(stage["fit_wall_s"]) == {"RandomForest", "SVC-RBF"}


def test_parallel_prediction_matches_one_call():  # A3
    X, y = _data(400)
    model = SVC(probability=True, random_state=0).fit(X, y)
    X_new, _ = _data(1000, seed=1)
    labels, proba = parallel_predict(model, X_new, n_jobs=2, min_chunk=50)
    np.testing.assert_array_equal(labels, model.predict(X_new))
    np.testing.assert_array_equal(proba, model.predict_proba(X_new))
    only_labels, none = parallel_predict(model, X_new, n_jobs=2, proba=False, min_chunk=50)
    assert none is None and np.array_equal(only_labels, labels)
    forest = RandomForestClassifier(n_estimators=5, n_jobs=-1, random_state=0).fit(X, y)
    np.testing.assert_array_equal(parallel_predict(forest, X_new, n_jobs=2)[1],
                                  forest.predict_proba(X_new))  # own thread pool: one call


def test_parallel_overlays_are_the_same_files(tmp_path):  # A4
    sources = []
    for k in range(3):
        sources.append(tmp_path / f"img{k}.png")
        draw_synthetic_image(sources[-1], seed=k)
    cells = [[(k + i) % 4 for i in range(64)] for k in range(3)]
    serial = draw_overlays([(s, tmp_path / "a" / s.name, c) for s, c in zip(sources, cells, strict=True)])
    parallel = draw_overlays([(s, tmp_path / "b" / s.name, c) for s, c in zip(sources, cells, strict=True)],
                             n_jobs=2)
    assert [p.name for p in parallel] == [p.name for p in serial]
    for one, two in zip(serial, parallel, strict=True):
        assert one.read_bytes() == two.read_bytes()


def test_opencv_threads_change_nothing_and_are_restored(synthetic_project):  # A5
    images = sorted((synthetic_project / "data/raw/test").glob("*.png"))[:2]
    before = cv2.getNumThreads()
    default, _ = extract_dataset(images, progress_every=0)
    with opencv_threads(0):
        serial, _ = extract_dataset(images, progress_every=0)
    assert cv2.getNumThreads() == before
    np.testing.assert_array_equal(serial.iloc[:, 3:].to_numpy(), default.iloc[:, 3:].to_numpy())


def test_edge_and_shape_in_the_load_step_give_the_same_features(synthetic_project):  # A6
    try:
        cpp_backend.load_library()
    except cpp_backend.CppBackendError:
        pytest.skip("C++ feature library not built")
    images = sorted((synthetic_project / "data/raw/train").glob("img*.png"))[:4]
    compute = partial(cpp_backend.features_from_arrays, n_threads=2)
    inline, _ = extract_dataset(images, progress_every=0, compute=compute, prefetch=2)
    overlapped, _ = extract_dataset(images, progress_every=0, compute=compute, prefetch=2,
                                    prepare=cpp_backend.python_features)
    np.testing.assert_array_equal(overlapped.iloc[:, 3:].to_numpy(), inline.iloc[:, 3:].to_numpy())


def test_phase_a_keys_are_validated(tmp_path):
    config = _config(tmp_path, PHASE_A + ["features.overlap_python=true"])
    assert config.training.schedule == "concurrent" and config.features.overlap_python
    for bad in ("training.schedule=parallel", "inference.n_jobs=0", "marker.n_jobs=0",
                "features.opencv_threads=-1", "training.models.svc.final_cache_size=0"):
        with pytest.raises(ConfigError):
            _config(tmp_path, [bad])


@pytest.mark.slow
def test_run_all_with_phase_a_writes_the_same_outputs(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    results = synthetic_project / "results"
    outputs = ("group_03_output.csv", "predictions/predictions_train.csv",
               "predictions/predictions_test.csv")
    assert main(["run-all", "-c", cfg]) == 0
    baseline = {name: (results / name).read_bytes() for name in outputs}
    marked = {p.name: p.read_bytes() for p in (results / "marked/test").glob("*.png")}

    overrides = [arg for o in PHASE_A for arg in ("-o", o)]
    assert main(["run-all", "-c", cfg, *overrides]) == 0
    for name in outputs:
        assert (results / name).read_bytes() == baseline[name], name
    assert {p.name: p.read_bytes() for p in (results / "marked/test").glob("*.png")} == marked
