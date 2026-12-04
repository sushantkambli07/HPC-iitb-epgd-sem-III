"""Model training pipeline (Sem-1 notebook 04 ``ImprovedCricketModel.full_pipeline``).

Steps (each timed separately so the HPC analysis can see which one dominates):

1. ``train.prepare``      - drop NaN rows, split metadata / features / target
2. ``train.selection``    - SelectKBest(500) -> RFE(RandomForest 50 trees) -> 250 features
3. ``train.sampling``     - RandomUnderSampler + BorderlineSMOTE (borderline-2)
4. ``train.scaling``      - RobustScaler
5. ``train.pca``          - PCA keeping 95 % variance
6. ``train.split``        - stratified 80/20 split
7. ``train.cv.<model>``   - 5-fold stratified CV (weighted F1) per candidate model
8. ``train.fit.<model>``  - refit on the full training split
9. ``train.evaluate``     - hold-out metrics of the best (highest mean CV) model

With ``training.models.svc.calibration: cv_folds`` (B1), the SVC folds also return the
one-vs-one decision values of their held-out rows; pairwise Platt sigmoids fitted on them
replace libsvm's internal calibration, and the final SVC is a plain fit
(``modeling/calibration.py``).

With ``training.schedule: concurrent`` (A2), steps 7 and 8 become one stage,
``train.models``: every CV fold and every final fit of every model is one task
on one process pool, so the longest task (the final SVC fit) no longer waits
for the CV. The tasks are the same fits with the same seeds, so the scores and
the fitted model are identical to the sequential schedule.

Known limitation kept for baseline comparability: selection, resampling,
scaling and PCA are fitted *before* the train/test split (as in Sem-1), so the
hold-out metrics are optimistic. See docs/NOTEBOOK_MIGRATION.md.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import check_scoring
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from cricket_detector import progress
from cricket_detector.config import AppConfig, SVCConfig
from cricket_detector.constants import CLASS_NAMES, LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.inference.evaluation import compute_metrics
from cricket_detector.inference.predictor import parallel_predict
from cricket_detector.modeling.artifacts import ModelBundle
from cricket_detector.modeling.calibration import FoldCalibratedSVC, fit_pairwise_platt
from cricket_detector.modeling.models import build_candidate_models
from cricket_detector.modeling.sampling import class_distribution, rebalance
from cricket_detector.modeling.selection import select_features
from cricket_detector.observability import RunRecorder

logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """Raised when the training data is unusable."""


@dataclass
class TrainingResult:
    bundle: ModelBundle
    cv_results: dict[str, dict[str, Any]]
    holdout_metrics: dict[str, Any]
    summary: dict[str, Any] = field(default_factory=dict)


def train_model(df: pd.DataFrame, config: AppConfig, recorder: RunRecorder) -> TrainingResult:
    """Train all candidate models and return the best one as a :class:`ModelBundle`."""
    tcfg = config.training
    seed = config.random_state

    with recorder.stage("train.prepare") as st:
        if LABEL_COLUMN not in df.columns:
            raise TrainingError(f"Training table has no '{LABEL_COLUMN}' column; run `label` first")
        n_rows = len(df)
        df = df.dropna()
        feature_cols = [c for c in df.columns if c not in (*METADATA_COLUMNS, LABEL_COLUMN)]
        X = df[feature_cols]
        y = df[LABEL_COLUMN].astype(int)
        if y.nunique() < 2:
            raise TrainingError("Training data contains a single class")
        st.update(rows=len(df), dropped_nan_rows=n_rows - len(df), n_features_in=len(feature_cols),
                  images=int(df["image"].nunique()) if "image" in df else None)
        logger.info("Training matrix %s, classes %s", X.shape, class_distribution(y))

    with recorder.stage("train.selection", method=tcfg.feature_selection.method,
                        rfe_background_sample=tcfg.feature_selection.rfe_background_sample) as st:
        X_sel, selector = select_features(X, y, tcfg.feature_selection, seed)
        st["n_features_out"] = int(X_sel.shape[1])

    with recorder.stage("train.sampling", strategy=tcfg.sampling.strategy) as st:
        before = class_distribution(y)
        X_bal, y_bal = rebalance(X_sel, y, tcfg.sampling, seed)
        st.update(before=before, after=class_distribution(y_bal), rows_out=int(len(y_bal)))

    with recorder.stage("train.scaling"):
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X_bal)

    pca = None
    X_final = X_scaled
    if tcfg.use_pca:
        with recorder.stage("train.pca") as st:
            pca = PCA(n_components=tcfg.pca_variance, random_state=seed)
            X_final = pca.fit_transform(X_scaled)
            st["n_components"] = int(pca.n_components_)
            logger.info("PCA: %d components (%.0f%% variance)",
                        pca.n_components_, tcfg.pca_variance * 100)

    with recorder.stage("train.split") as st:
        X_train, X_test, y_train, y_test = train_test_split(
            X_final, y_bal, test_size=tcfg.test_size, random_state=seed, stratify=y_bal
        )
        st.update(train_rows=int(len(y_train)), test_rows=int(len(y_test)))

    models = build_candidate_models(tcfg.models, seed)
    skf = StratifiedKFold(n_splits=tcfg.cv_folds, shuffle=True, random_state=seed)
    if tcfg.schedule == "concurrent":
        cv_results, fitted = _cv_and_fit_concurrently(models, X_train, y_train, skf, config,
                                                      recorder)
    else:
        cv_results, fitted = _cv_and_fit_sequentially(models, X_train, y_train, skf, config,
                                                      recorder)

    best_name = max(cv_results, key=lambda n: cv_results[n]["mean"])
    best_model = fitted[best_name]
    logger.info("Best model: %s (CV %s %.4f)", best_name, tcfg.cv_scoring,
                cv_results[best_name]["mean"])

    with recorder.stage("train.evaluate", n_jobs=config.inference.n_jobs,
                        label_from=config.inference.label_from) as st:
        y_pred, _ = parallel_predict(best_model, X_test, config.inference.n_jobs, proba=False,
                                     label_from=config.inference.label_from)
        holdout = compute_metrics(np.asarray(y_test), y_pred, CLASS_NAMES)
        st.update(f1_weighted=holdout["f1_weighted"], accuracy=holdout["accuracy"])
    logger.info("Hold-out weighted F1 %.4f, accuracy %.4f",
                holdout["f1_weighted"], holdout["accuracy"])

    summary = {
        "best_model": best_name,
        "rows_in": int(len(y)),
        "class_distribution_in": class_distribution(y),
        "class_distribution_balanced": class_distribution(y_bal),
        "n_selected_features": int(X_sel.shape[1]),
        "n_pca_components": int(pca.n_components_) if pca is not None else None,
    }
    bundle = ModelBundle(
        model=best_model,
        model_name=best_name,
        selector=selector,
        scaler=scaler,
        pca=pca,
        feature_columns=feature_cols,
        class_names=dict(CLASS_NAMES),
        metadata={"cv_results": cv_results, "holdout_metrics": _without_report(holdout),
                  "summary": summary, "random_state": seed},
    )
    return TrainingResult(bundle=bundle, cv_results=cv_results, holdout_metrics=holdout,
                          summary=summary)


def _without_report(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "classification_report"}


# --------------------------------------------------------------------------- CV + final fits
def _cv_summary(scores) -> dict[str, Any]:
    return {"scores": [float(s) for s in scores], "mean": float(np.mean(scores)),
            "std": float(np.std(scores))}


def _cv_estimator(model, svc: SVCConfig):
    """The estimator the CV folds fit (A1 = E3c).

    ``cross_val_score`` scores with ``predict``, which libsvm computes from the decision
    function, not from the probability calibration. With ``svc.cv_probability: false`` the
    folds skip libsvm's internal 5-fold calibration; the scores stay identical.
    """
    if _fold_calibrated(model, svc):  # B1: plain folds that also report one-vs-one decision values
        return clone(model).set_params(probability=False, decision_function_shape="ovo")
    if isinstance(model, SVC) and model.probability and not svc.cv_probability:
        return clone(model).set_params(probability=False)
    return model


def _fold_calibrated(model, svc: SVCConfig) -> bool:
    """B1: this model's probabilities come from its CV folds instead of libsvm's internal CV."""
    return isinstance(model, SVC) and model.probability and svc.calibration == "cv_folds"


def _final_estimator(model, svc: SVCConfig):
    """The estimator of the final fit: with B1 a plain SVC (``probability=False``), one libsvm fit.

    ``decision_function_shape="ovo"`` only changes what ``decision_function`` returns (one value
    per class pair, which the calibration needs), not the fit or ``predict``.
    """
    if _fold_calibrated(model, svc):
        return clone(model).set_params(probability=False, decision_function_shape="ovo")
    return model


def _calibrated(model, final, oof: np.ndarray, y) -> FoldCalibratedSVC:
    """Wrap the plain final SVC with pairwise Platt sigmoids fitted on the out-of-fold decision values."""
    calibrators = fit_pairwise_platt(oof, np.asarray(y), final.classes_)
    logger.info("Calibrated %s from its CV folds (B1): sigmoid slope A per class pair %s",
                type(model).__name__, np.round(calibrators[:, 0], 3).tolist())
    return FoldCalibratedSVC(svc=final, calibrators=calibrators)


def _fit_final(model, X, y, final_cache_size: float | None):
    """Fit ``model`` in place on the whole training split; returns it.

    ``final_cache_size`` (A7 = E3b): kernel cache in MB for this fit only. The cache changes
    how often libsvm recomputes kernel values, not the solution; the configured value is
    restored afterwards so the saved model carries the usual parameters.
    """
    if final_cache_size is not None and isinstance(model, SVC):
        configured = model.cache_size
        model.set_params(cache_size=final_cache_size)
        try:
            model.fit(X, y)
        finally:
            model.set_params(cache_size=configured)
        return model
    return model.fit(X, y)


def _cv_and_fit_sequentially(models, X, y, skf, config: AppConfig, recorder: RunRecorder):
    """Sem-1 order: for each model, its CV (folds on ``cv_n_jobs`` processes), then its fit."""
    tcfg = config.training
    svc = tcfg.models.svc
    cv_results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Any] = {}
    for name, model in models.items():
        calibrate = _fold_calibrated(model, svc)
        oof = None
        with recorder.stage(f"train.cv.{name}", cv_n_jobs=tcfg.cv_n_jobs,
                            calibration="cv_folds" if calibrate else None) as st:
            if calibrate:  # B1: the folds also return their held-out decision values
                scores, oof = _cv_with_decisions(_cv_estimator(model, svc), X, y, skf,
                                                 tcfg.cv_scoring, tcfg.cv_n_jobs)
            else:
                # joblib's verbose messages only feed the live status line (fold counter); the
                # folds and scores are unchanged. Without a status line verbose stays 0.
                # verbose=1: joblib reports finished folds; verbose >= 2 would make every
                # worker process print "[CV] END" lines straight to the console.
                with progress.joblib_progress(tcfg.cv_folds, "CV folds"):
                    progress.note(f"folds run in parallel (cv_n_jobs={tcfg.cv_n_jobs})")
                    scores = cross_val_score(
                        _cv_estimator(model, svc), X, y, cv=skf, scoring=tcfg.cv_scoring,
                        n_jobs=tcfg.cv_n_jobs, verbose=1 if progress.is_active() else 0,
                    )
            st.update(cv_mean=float(np.mean(scores)), cv_std=float(np.std(scores)))
        logger.info("%s CV %s: %.4f (+/- %.4f)", name, tcfg.cv_scoring,
                    np.mean(scores), np.std(scores))
        with recorder.stage(f"train.fit.{name}"):
            final = _fit_final(_final_estimator(model, svc), X, y, svc.final_cache_size)
            fitted[name] = _calibrated(model, final, oof, y) if calibrate else final
        cv_results[name] = _cv_summary(scores)
    return cv_results, fitted


def _cv_with_decisions(estimator, X, y, skf, scoring: str, n_jobs):
    """The CV of ``cross_val_score``, plus each held-out row's decision values (B1)."""
    X = np.asarray(X)
    y = np.asarray(y)
    splits = list(skf.split(X, y))
    outputs = Parallel(n_jobs=n_jobs)(
        delayed(_run_training_task)(clone(estimator), X, y, train_idx, test_idx, scoring, None, True)
        for train_idx, test_idx in splits
    )
    oof = None
    scores = []
    for (_, test_idx), ((score, decision), _, _) in zip(splits, outputs, strict=True):
        scores.append(score)
        if oof is None:
            oof = np.empty((len(y), decision.shape[1]))
        oof[test_idx] = decision
    return np.asarray(scores), oof


def _run_training_task(estimator, X, y, train_idx, test_idx, scoring: str,
                       final_cache_size: float | None, with_decision: bool = False):
    """One task of the concurrent schedule: a final fit (no indices) or one CV fold.

    A fold does what ``cross_val_score`` does for it: fit a clone on the training rows and
    score the held-out rows with the same scorer. With ``with_decision`` (B1) a fold returns
    ``(score, decision values of the held-out rows)``. Returns (result, wall, cpu).
    """
    t0, c0 = time.perf_counter(), time.process_time()
    if train_idx is None:
        result = _fit_final(estimator, X, y, final_cache_size)
    else:
        estimator.fit(X[train_idx], y[train_idx])
        result = check_scoring(estimator, scoring=scoring)(estimator, X[test_idx], y[test_idx])
        if with_decision:
            result = (result, estimator.decision_function(X[test_idx]))
    return result, time.perf_counter() - t0, time.process_time() - c0


def _cv_and_fit_concurrently(models, X, y, skf, config: AppConfig, recorder: RunRecorder):
    """A2 (E4b): every CV fold and every final fit of every model as one task list.

    The final fits are speculative: all models are fitted while the CV runs, and only the
    winner is kept. They are submitted first because the final SVC fit is the longest task
    (the critical path). Models with their own thread pool (RandomForest ``n_jobs``) get
    ``cpu_count // concurrent tasks`` threads per task so the pool does not oversubscribe the
    CPU; ``n_jobs`` does not change a forest's trees, and the configured value is restored on
    the returned model.
    """
    tcfg = config.training
    svc = tcfg.models.svc
    X = np.asarray(X)
    y = np.asarray(y)
    splits = list(skf.split(X, y))
    workers = effective_n_jobs(tcfg.cv_n_jobs)
    n_tasks = len(models) * (len(splits) + 1)
    threads = max(1, (os.cpu_count() or 1) // max(1, min(workers, n_tasks)))

    def with_threads(estimator):
        if "n_jobs" in estimator.get_params():
            estimator.set_params(n_jobs=threads)
        return estimator

    tasks = [(name, None, with_threads(clone(_final_estimator(model, svc))), None, None)
             for name, model in models.items()]
    for name, model in models.items():
        cv_model = _cv_estimator(model, svc)
        tasks += [(name, k, with_threads(clone(cv_model)), train_idx, test_idx)
                  for k, (train_idx, test_idx) in enumerate(splits)]

    with recorder.stage("train.models", schedule="concurrent", workers=workers, tasks=n_tasks,
                        threads_per_task=threads) as st:
        logger.info("Training %d model(s): %d tasks (CV folds + final fits) on %d worker(s), "
                    "%d thread(s) per task", len(models), n_tasks, workers, threads)
        calibrate = {name: _fold_calibrated(model, svc) for name, model in models.items()}
        outputs = Parallel(n_jobs=workers)(
            delayed(_run_training_task)(estimator, X, y, train_idx, test_idx, tcfg.cv_scoring,
                                        svc.final_cache_size, calibrate[name])
            for name, _, estimator, train_idx, test_idx in tasks
        )
        oof: dict[str, np.ndarray] = {}
        scores: dict[str, list[float]] = {name: [0.0] * len(splits) for name in models}
        fitted: dict[str, Any] = {}
        fit_wall: dict[str, float] = {}
        fold_wall: dict[str, float] = {name: 0.0 for name in models}
        worker_cpu = 0.0
        for (name, fold, _, _, _), (result, wall, cpu) in zip(tasks, outputs, strict=True):
            worker_cpu += cpu
            if fold is None:
                configured = models[name].get_params().get("n_jobs")
                if "n_jobs" in result.get_params():
                    result.set_params(n_jobs=configured)
                fitted[name] = result
                fit_wall[name] = round(wall, 2)
            else:
                if calibrate[name]:
                    result, decision = result
                    test_idx = splits[fold][1]
                    oof.setdefault(name, np.empty((len(y), decision.shape[1])))[test_idx] = decision
                scores[name][fold] = result
                fold_wall[name] = max(fold_wall[name], round(wall, 2))
        for name, decisions in oof.items():
            fitted[name] = _calibrated(models[name], fitted[name], decisions, y)
        cv_results = {name: _cv_summary(scores[name]) for name in models}
        st.update(cv={n: round(r["mean"], 6) for n, r in cv_results.items()},
                  fit_wall_s=fit_wall, slowest_fold_wall_s=fold_wall,
                  worker_cpu_s=round(worker_cpu, 1),
                  calibration={n: "cv_folds" if c else "libsvm" for n, c in calibrate.items()
                               if isinstance(models[n], SVC)})
    for name, result in cv_results.items():
        logger.info("%s CV %s: %.4f (+/- %.4f); fit %.1f s, slowest fold %.1f s", name,
                    tcfg.cv_scoring, result["mean"], result["std"], fit_wall[name],
                    fold_wall[name])
    return cv_results, fitted
