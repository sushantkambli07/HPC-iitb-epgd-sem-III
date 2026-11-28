"""Model training pipeline (Sem-1 notebook 04 ``ImprovedCricketModel.full_pipeline``).

Steps (each timed separately so the HPC analysis can see which one dominates):

1. ``train.prepare``      - drop NaN rows, split metadata / features / target
2. ``train.selection``    - SelectKBest(500) -> RFE(RandomForest 50 trees) -> 250 features
3. ``train.sampling``     - RandomUnderSampler + BorderlineSMOTE (borderline-2)
4. ``train.scaling``      - RobustScaler
5. ``train.pca``          - PCA keeping 95 % variance
6. ``train.split``        - stratified 80/20 split
7. ``train.cv.<model>``   - 5-fold stratified CV (weighted F1) per candidate model
                            (``train.cv`` when the flat task list P6 is used)
8. ``train.fit.<model>``  - refit on the full training split
9. ``train.evaluate``     - hold-out metrics of the best (highest mean CV) model

HPC changes in this module (IDs from docs/hpc/HPC_OPTIMIZATION_PLAN.md):

* **P4** (parallel trees inside each RFE step) lives in ``selection.py`` and is driven by
  ``training.feature_selection.rfe_n_jobs``.
* **P5, calibrate the SVC only once** (``training.cv_svc_calibration: false``): remove
  redundant work [OMP optimisation checklist]. See :func:`_estimator_for_cv`.
* **P5b, refit only the CV winner** (``training.refit_only_best: true``): the losing
  model's final fit was never used.
* **P6, flat (model x fold) task list** (``training.cv_flat: true``): OpenMP ``sections`` /
  ``collapse(2)``. See :func:`_flat_cross_val_scores`.
* **S3 / S4**: :func:`train_model_arrays` takes the NumPy matrix from ``.npy`` storage
  directly, instead of a 3,293-column DataFrame parsed from CSV.

Known limitation kept for baseline comparability: selection, resampling,
scaling and PCA are fitted *before* the train/test split (as in Sem-1), so the
hold-out metrics are optimistic. See docs/NOTEBOOK_MIGRATION.md.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from cricket_detector.config import AppConfig, TrainingConfig
from cricket_detector.constants import CLASS_NAMES, LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.inference.evaluation import compute_metrics
from cricket_detector.modeling.artifacts import ModelBundle
from cricket_detector.modeling.models import build_candidate_models
from cricket_detector.modeling.sampling import class_distribution, rebalance
from cricket_detector.modeling.selection import select_features
from cricket_detector.observability import RunRecorder

if TYPE_CHECKING:
    from cricket_detector.data.feature_store import FeatureTable

logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """Raised when the training data is unusable."""


@dataclass
class TrainingResult:
    bundle: ModelBundle
    cv_results: dict[str, dict[str, Any]]
    holdout_metrics: dict[str, Any]
    summary: dict[str, Any] = field(default_factory=dict)


# =========================================================================== entry points
def train_model(df: pd.DataFrame, config: AppConfig, recorder: RunRecorder) -> TrainingResult:
    """Train from the baseline CSV table (``storage.format: csv``)."""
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
    return _train(X, y, feature_cols, config, recorder)


def train_model_arrays(table: FeatureTable, config: AppConfig,
                       recorder: RunRecorder) -> TrainingResult:
    """[HPC S3/S4] Train from ``.npy`` storage: a NumPy matrix and a small label table.

    The baseline parses 1.2 GB of CSV into a 3,293-column DataFrame and then copies the
    feature columns out of it. Here the matrix arrives as one contiguous array, optionally
    float32, and goes to scikit-learn as is.
    """
    from cricket_detector.data.feature_store import drop_nan_rows

    with recorder.stage("train.prepare") as st:
        if not table.has_labels:
            raise TrainingError(f"Training table has no '{LABEL_COLUMN}' column; run `label` first")
        table, dropped = drop_nan_rows(table)
        y = table.meta[LABEL_COLUMN].astype(int)
        if y.nunique() < 2:
            raise TrainingError("Training data contains a single class")
        st.update(rows=len(table), dropped_nan_rows=dropped, n_features_in=len(table.columns),
                  images=int(table.meta["image"].nunique()), dtype=str(table.X.dtype))
        logger.info("Training matrix %s %s, classes %s", table.X.shape, table.X.dtype,
                    class_distribution(y))
    return _train(table.X, y, table.columns, config, recorder)


# =========================================================================== HPC helpers
def _estimator_for_cv(model: Any, tcfg: TrainingConfig) -> Any:
    """[HPC P5] The estimator used *inside* cross-validation.

    ``SVC(probability=True)`` runs a hidden 5-fold CV in every ``fit`` to learn the Platt
    scaling (5 extra SVC fits on 80 % of the data). Cross-validation only scores with
    ``predict``, and ``SVC.predict`` uses the decision function, never the probabilities.
    Since SVC training costs ∝ n² … n³, one calibrated fit ≈ 1 + 5 × (0.8² … 0.8³) = 3.6–4.2
    plain fits. Dropping the calibration here gives the **same CV scores** (tested) at
    roughly a quarter of the cost. The final model keeps ``probability=True``, because the
    margin rule in ``inference/predictor.py`` needs ``predict_proba``.
    """
    if tcfg.cv_svc_calibration or not isinstance(model, SVC):
        return model
    no_calibration = SVC().get_params()["probability"]  # False, or "deprecated" in sklearn 1.9+
    return clone(model).set_params(probability=no_calibration)


def _fit_and_score(estimator: Any, X: np.ndarray, y: np.ndarray, train: np.ndarray,
                   test: np.ndarray, scorer: Any) -> float:
    """One (model, fold) task: what ``cross_val_score`` does for each fold."""
    estimator.fit(X[train], y[train])
    return float(scorer(estimator, X[test], y[test]))


def _flat_cross_val_scores(models: dict[str, Any], X: np.ndarray, y: np.ndarray,
                           skf: StratifiedKFold, tcfg: TrainingConfig) -> dict[str, list[float]]:
    """[HPC P6] One flat task list of (model x fold) fits in ONE pool.

    Baseline: ``cross_val_score(RF)`` (5 tasks on a pool), then ``cross_val_score(SVC)``
    (5 more tasks on a new pool). Each phase uses 5 workers, so 7 of the 12 hardware
    threads sit idle and the pool starts twice. Flattening both loops into one list of 10
    independent tasks is OpenMP ``sections`` / ``collapse(2)`` [OMP]: more parallel slack
    for the scheduler and a single pool start-up. Each task is the same clone + fit +
    score as ``cross_val_score`` performs, so the scores are identical (tested).
    """
    from joblib import Parallel, delayed
    from sklearn.metrics import get_scorer

    scorer = get_scorer(tcfg.cv_scoring)
    y = np.asarray(y)
    folds = list(skf.split(X, y))
    jobs = [(name, train, test) for name in models for train, test in folds]
    scores = Parallel(n_jobs=tcfg.cv_n_jobs)(
        delayed(_fit_and_score)(clone(models[name]), X, y, train, test, scorer)
        for name, train, test in jobs
    )
    out: dict[str, list[float]] = {name: [] for name in models}
    for (name, _, _), score in zip(jobs, scores, strict=True):
        out[name].append(score)
    return out


# =========================================================================== shared core
def _train(X: Any, y: pd.Series, feature_cols: list[str], config: AppConfig,
           recorder: RunRecorder) -> TrainingResult:
    tcfg = config.training
    seed = config.random_state

    # Largest stage of the baseline (34.5 %, one core). P4 parallelises the trees inside
    # each RFE step; see selection.py for why the steps themselves must stay sequential.
    with recorder.stage("train.selection", method=tcfg.feature_selection.method,
                        rfe_n_jobs=tcfg.feature_selection.rfe_n_jobs) as st:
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
    cv_models = {name: _estimator_for_cv(model, tcfg) for name, model in models.items()}
    skf = StratifiedKFold(n_splits=tcfg.cv_folds, shuffle=True, random_state=seed)
    cv_results: dict[str, dict[str, Any]] = {}
    fit_now = not (tcfg.cv_flat or tcfg.refit_only_best)  # baseline order: cv, fit, cv, fit

    def _record(name: str, scores: list[float]) -> None:
        cv_results[name] = {"scores": [float(s) for s in scores],
                            "mean": float(np.mean(scores)), "std": float(np.std(scores))}
        logger.info("%s CV %s: %.4f (+/- %.4f)", name, tcfg.cv_scoring,
                    np.mean(scores), np.std(scores))

    if tcfg.cv_flat:
        with recorder.stage("train.cv", cv_n_jobs=tcfg.cv_n_jobs, flat=True,
                            svc_calibration=tcfg.cv_svc_calibration,
                            tasks=len(models) * tcfg.cv_folds) as st:
            all_scores = _flat_cross_val_scores(cv_models, X_train, y_train, skf, tcfg)
            st["cv_mean"] = {n: float(np.mean(s)) for n, s in all_scores.items()}
        for name, scores in all_scores.items():
            _record(name, scores)
    else:
        for name in models:
            with recorder.stage(f"train.cv.{name}", cv_n_jobs=tcfg.cv_n_jobs,
                                svc_calibration=tcfg.cv_svc_calibration) as st:
                scores = cross_val_score(cv_models[name], X_train, y_train, cv=skf,
                                         scoring=tcfg.cv_scoring, n_jobs=tcfg.cv_n_jobs)
                st.update(cv_mean=float(np.mean(scores)), cv_std=float(np.std(scores)))
            _record(name, list(scores))
            if fit_now:
                with recorder.stage(f"train.fit.{name}"):
                    models[name].fit(X_train, y_train)

    best_name = max(cv_results, key=lambda n: cv_results[n]["mean"])
    best_model = models[best_name]
    logger.info("Best model: %s (CV %s %.4f)", best_name, tcfg.cv_scoring,
                cv_results[best_name]["mean"])

    if not fit_now:
        # [HPC P5b] With refit_only_best only the winner is refitted. The final SVC fit
        # (probability=True, serial inside libsvm) stays: it is the remaining Amdahl term
        # (plan §5.5, §8).
        to_fit = [best_name] if tcfg.refit_only_best else list(models)
        for name in to_fit:
            with recorder.stage(f"train.fit.{name}"):
                models[name].fit(X_train, y_train)

    with recorder.stage("train.evaluate") as st:
        y_pred = best_model.predict(X_test)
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
        feature_columns=list(feature_cols),
        class_names=dict(CLASS_NAMES),
        metadata={"cv_results": cv_results, "holdout_metrics": _without_report(holdout),
                  "summary": summary, "random_state": seed},
    )
    return TrainingResult(bundle=bundle, cv_results=cv_results, holdout_metrics=holdout,
                          summary=summary)


def _without_report(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "classification_report"}
