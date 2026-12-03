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

Known limitation kept for baseline comparability: selection, resampling,
scaling and PCA are fitted *before* the train/test split (as in Sem-1), so the
hold-out metrics are optimistic. See docs/NOTEBOOK_MIGRATION.md.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import RobustScaler

from cricket_detector import progress
from cricket_detector.config import AppConfig
from cricket_detector.constants import CLASS_NAMES, LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.inference.evaluation import compute_metrics
from cricket_detector.modeling.artifacts import ModelBundle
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

    with recorder.stage("train.selection", method=tcfg.feature_selection.method) as st:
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
    cv_results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        with recorder.stage(f"train.cv.{name}", cv_n_jobs=tcfg.cv_n_jobs) as st:
            # joblib's verbose messages only feed the live status line (fold counter); the folds
            # and scores are unchanged. Without a status line verbose stays 0 (baseline).
            # verbose=1: joblib reports finished folds; verbose >= 2 would make every worker
            # process print "[CV] END" lines straight to the console.
            with progress.joblib_progress(tcfg.cv_folds, "CV folds"):
                progress.note(f"folds run in parallel (cv_n_jobs={tcfg.cv_n_jobs})")
                scores = cross_val_score(
                    model, X_train, y_train, cv=skf, scoring=tcfg.cv_scoring,
                    n_jobs=tcfg.cv_n_jobs, verbose=1 if progress.is_active() else 0,
                )
            st.update(cv_mean=float(np.mean(scores)), cv_std=float(np.std(scores)))
        logger.info("%s CV %s: %.4f (+/- %.4f)", name, tcfg.cv_scoring,
                    np.mean(scores), np.std(scores))
        with recorder.stage(f"train.fit.{name}"):
            model.fit(X_train, y_train)
        cv_results[name] = {
            "scores": [float(s) for s in scores],
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
        }

    best_name = max(cv_results, key=lambda n: cv_results[n]["mean"])
    best_model = models[best_name]
    logger.info("Best model: %s (CV %s %.4f)", best_name, tcfg.cv_scoring,
                cv_results[best_name]["mean"])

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
        feature_columns=feature_cols,
        class_names=dict(CLASS_NAMES),
        metadata={"cv_results": cv_results, "holdout_metrics": _without_report(holdout),
                  "summary": summary, "random_state": seed},
    )
    return TrainingResult(bundle=bundle, cv_results=cv_results, holdout_metrics=holdout,
                          summary=summary)


def _without_report(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "classification_report"}
