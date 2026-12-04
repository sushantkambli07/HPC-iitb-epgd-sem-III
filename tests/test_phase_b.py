"""Phase B of runbook/OPTIMISATION_PLAN_AUGMENTED.md: faster, with results inside the quality gate.

B1 probabilities from the CV folds, B2 label from the probabilities, B3 RFE on a background
sample, B4 float32 (storage.dtype, tested in test_storage.py), B5 optional oneDAL SVC.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.svm import SVC

from cricket_detector.cli import main
from cricket_detector.config import ConfigError, FeatureSelectionConfig, SVCConfig
from cricket_detector.inference.predictor import Predictor, parallel_predict
from cricket_detector.modeling.artifacts import ModelBundle
from cricket_detector.modeling.calibration import (
    FoldCalibratedSVC,
    coupled_proba,
    fit_platt,
)
from cricket_detector.modeling.models import EngineError, svc_class
from cricket_detector.modeling.selection import BACKGROUND, rfe_rows, select_features
from cricket_detector.modeling.trainer import train_model
from cricket_detector.observability import RunRecorder

from .test_phase_a import PHASE_A, _config, _data, _table

B1 = ["training.models.svc.calibration=cv_folds"]
PHASE_B = [*B1, "inference.label_from=proba", "training.feature_selection.rfe_background_sample=40"]
pytestmark = pytest.mark.filterwarnings("ignore:.*probab.*deprecated:FutureWarning")


def _features(df):
    return df.filter(like="x_f_").to_numpy()


def test_pairwise_coupling_reproduces_libsvm():  # B1 uses libsvm's own method
    X, y = _data(600)
    model = SVC(probability=True, random_state=0, decision_function_shape="ovo").fit(X, y)
    X_new, _ = _data(1500, seed=1)
    params = np.column_stack([model.probA_, model.probB_])
    np.testing.assert_allclose(coupled_proba(model.decision_function(X_new), params, 4),
                               model.predict_proba(X_new), rtol=0, atol=1e-12)


def test_platt_fit_recovers_a_known_sigmoid():
    rng = np.random.default_rng(0)
    f = rng.normal(size=20000)
    positive = rng.random(f.size) < 1 / (1 + np.exp(-2.0 * f + 0.5))
    a, b = fit_platt(f, positive)
    assert a == pytest.approx(-2.0, abs=0.1) and b == pytest.approx(0.5, abs=0.1)


def test_fold_calibration_keeps_scores_and_labels(tmp_path):  # B1
    X, y = _data()
    df = _table(X, y)
    recorder = RunRecorder("train", tmp_path / "runs", enabled=False)
    phase_a = train_model(df, _config(tmp_path, PHASE_A), recorder)
    b1 = train_model(df, _config(tmp_path, PHASE_A + B1), recorder)

    assert b1.cv_results == phase_a.cv_results  # the same folds, the same scores
    model = b1.bundle.model
    assert isinstance(model, FoldCalibratedSVC) and model.svc.probability is False
    Z = phase_a.bundle.pca.transform(phase_a.bundle.scaler.transform(_features(df)))
    np.testing.assert_array_equal(model.predict(Z), phase_a.bundle.model.predict(Z))
    proba, libsvm = model.predict_proba(Z), phase_a.bundle.model.predict_proba(Z)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.abs(proba - libsvm).max() < 0.15  # libsvm's method on other folds: close, not equal


def test_fold_calibration_is_the_same_in_both_schedules(tmp_path):  # B1 with and without A2
    X, y = _data()
    df = _table(X, y)
    recorder = RunRecorder("train", tmp_path / "runs", enabled=False)
    sequential = train_model(df, _config(tmp_path, B1), recorder)
    concurrent = train_model(df, _config(tmp_path, PHASE_A + B1), recorder)
    np.testing.assert_array_equal(sequential.bundle.model.calibrators, concurrent.bundle.model.calibrators)
    assert sequential.cv_results == concurrent.cv_results


def test_fold_calibrated_bundle_round_trips(tmp_path):  # the saved model predicts the same
    X, y = _data()
    df = _table(X, y)
    result = train_model(df, _config(tmp_path, PHASE_A + B1),
                         RunRecorder("train", tmp_path / "runs", enabled=False))
    loaded = ModelBundle.load(result.bundle.save(tmp_path / "bundle.joblib"))
    features = df.drop(columns=["y"])
    a = Predictor(result.bundle).predict(features)
    b = Predictor(loaded, n_jobs=2).predict(features)
    np.testing.assert_array_equal(a.y_pred, b.y_pred)
    np.testing.assert_array_equal(a.proba, b.proba)


def test_label_from_probabilities():  # B2
    X, y = _data(400)
    model = SVC(probability=True, random_state=0).fit(X, y)
    X_new, _ = _data(1000, seed=1)
    labels, proba = parallel_predict(model, X_new, label_from="proba")
    np.testing.assert_array_equal(labels, model.classes_[np.argmax(model.predict_proba(X_new), axis=1)])
    chunked, chunked_proba = parallel_predict(model, X_new, n_jobs=2, min_chunk=50, label_from="proba")
    np.testing.assert_array_equal(chunked, labels)
    np.testing.assert_array_equal(chunked_proba, proba)
    plain = SVC(random_state=0).fit(X, y)  # no probabilities: falls back to predict
    np.testing.assert_array_equal(parallel_predict(plain, X_new, label_from="proba")[0], plain.predict(X_new))


def test_rfe_background_sample():  # B3
    y = np.array([0] * 90 + [1] * 4 + [2] * 3 + [3] * 3)
    rows = rfe_rows(y, 20, random_state=7)
    assert np.all(np.diff(rows) > 0)
    assert (y[rows] == BACKGROUND).sum() == 20 and (y[rows] != BACKGROUND).sum() == 10
    np.testing.assert_array_equal(rows, rfe_rows(y, 20, random_state=7))
    assert rfe_rows(y, None, 7) is None and rfe_rows(y, 90, 7) is None  # all background: no sampling

    X, labels = make_classification(n_samples=400, n_features=30, n_informative=10, n_classes=4,
                                     n_clusters_per_class=1, weights=[0.85, 0.05, 0.05, 0.05], random_state=0)
    df = _table(X, labels).filter(like="x_f_")
    cfg = FeatureSelectionConfig(univariate_k=20, n_features=10, rfe_estimators=5, rfe_background_sample=50)
    X_sel, (univariate, rfe) = select_features(df, labels, cfg, random_state=0)
    assert X_sel.shape == (400, 10) and rfe.get_support().sum() == 10


def test_engine_switch():  # B5: optional package
    assert svc_class(SVCConfig()) is SVC
    if importlib.util.find_spec("sklearnex") is None:
        with pytest.raises(EngineError, match="scikit-learn-intelex"):
            svc_class(SVCConfig(engine="sklearnex"))
    else:
        assert issubclass(svc_class(SVCConfig(engine="sklearnex")), SVC)


@pytest.mark.skipif(importlib.util.find_spec("sklearnex") is None, reason="scikit-learn-intelex not installed")
@pytest.mark.parametrize("overrides", [[], PHASE_A, PHASE_A + B1], ids=["sequential", "phase-a", "phase-a+b1"])
def test_onedal_engine_trains_and_predicts(tmp_path, overrides):  # B5
    X, y = _data()
    df = _table(X, y)
    recorder = RunRecorder("train", tmp_path / "runs", enabled=False)
    libsvm = train_model(df, _config(tmp_path, overrides), recorder)
    onedal = train_model(df, _config(tmp_path, [*overrides, "training.models.svc.engine=sklearnex"]), recorder)
    svc = getattr(onedal.bundle.model, "svc", onedal.bundle.model)
    assert type(svc).__module__.startswith("sklearnex")
    assert svc.get_params()["n_jobs"] is None  # the thread share of the A2 task is not kept
    assert onedal.cv_results["SVC-RBF"]["mean"] == pytest.approx(libsvm.cv_results["SVC-RBF"]["mean"], abs=0.02)
    result = Predictor(onedal.bundle, n_jobs=2).predict(df.drop(columns=["y"]))  # one threaded call, no chunks
    np.testing.assert_allclose(result.proba.sum(axis=1), 1.0)


def test_threaded_models_are_not_split_over_processes():
    from cricket_detector.inference.predictor import uses_own_threads  # noqa: PLC0415

    X, y = _data(200)
    assert not uses_own_threads(SVC().fit(X, y))
    assert not uses_own_threads(FoldCalibratedSVC(svc=SVC().fit(X, y)))
    if importlib.util.find_spec("sklearnex") is not None:
        from sklearnex.svm import SVC as OneDalSVC  # noqa: PLC0415

        assert uses_own_threads(OneDalSVC().fit(X, y))
        assert uses_own_threads(FoldCalibratedSVC(svc=OneDalSVC().fit(X, y)))


def test_phase_b_keys_are_validated(tmp_path):
    config = _config(tmp_path, PHASE_B + ["training.models.svc.engine=sklearnex"])
    assert config.training.models.svc.calibration == "cv_folds" and config.inference.label_from == "proba"
    for bad in ("training.models.svc.calibration=platt", "inference.label_from=vote",
                "training.models.svc.engine=gpu", "training.feature_selection.rfe_background_sample=0"):
        with pytest.raises(ConfigError):
            _config(tmp_path, [bad])


@pytest.mark.slow
def test_run_all_with_phase_b_passes_through_the_gate(synthetic_project):
    spec = importlib.util.spec_from_file_location(
        "quality_gate", Path(__file__).resolve().parents[1] / "tools/analysis/quality_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

    cfg = str(synthetic_project / "configs/test.yaml")
    assert main(["run-all", "-c", cfg, *[a for o in PHASE_A for a in ("-o", o)]]) == 0
    overrides = [*PHASE_A, *PHASE_B, "storage.dtype=float32", "paths.results=results_b",
                 "paths.artifacts=artifacts_b", "paths.processed=data/processed_b"]
    assert main(["run-all", "-c", cfg, *[a for o in overrides for a in ("-o", o)]]) == 0
    report = synthetic_project / "gate.md"
    code = gate.main(["--reference", str(synthetic_project / "results"),
                      "--candidate", str(synthetic_project / "results_b"), "--out", str(report)])
    assert code in (0, 1)  # PASS or FAIL is the data's verdict; 2 would be missing inputs
    text = report.read_text(encoding="utf-8")
    assert "**Gate:" in text and "selected features are the same" in text
