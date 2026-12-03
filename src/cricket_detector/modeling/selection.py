"""Feature selection (Sem-1 ``advanced_feature_selection``)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif

from cricket_detector import progress
from cricket_detector.config import FeatureSelectionConfig

logger = logging.getLogger(__name__)

#: A fitted selector: one transformer, or a tuple applied in sequence (hybrid).
Selector = object | tuple[object, ...] | None


def _rfe(n_features: int, cfg: FeatureSelectionConfig, step: int, random_state: int) -> RFE:
    estimator = RandomForestClassifier(
        n_estimators=cfg.rfe_estimators,
        random_state=random_state,
        n_jobs=cfg.rfe_n_jobs,  # baseline: None -> one core (HPC improvement E3a)
    )
    # verbose=1 only feeds the live status line (one message per elimination step); it does
    # not change the fit. Without a status line the baseline object is built unchanged.
    return RFE(estimator, n_features_to_select=n_features, step=step,
               verbose=1 if progress.is_active() else 0)


def select_features(
    X: pd.DataFrame, y: pd.Series, cfg: FeatureSelectionConfig, random_state: int
) -> tuple[np.ndarray, Selector]:
    """Fit the configured selector and return ``(X_selected, selector)``.

    * ``hybrid`` (default): SelectKBest(f_classif, k=univariate_k) followed by
      RFE(RandomForest(rfe_estimators)) down to ``n_features`` with ``rfe_step``.
    * ``univariate``: SelectKBest only (k = n_features).
    * ``rfe``: RFE only, step 50 (Sem-1 value).
    * ``none``: no selection.
    """
    n_features = min(cfg.n_features, X.shape[1])
    with warnings.catch_warnings():
        # Constant HOG/LBP columns make f_classif divide by zero; harmless here.
        warnings.filterwarnings("ignore", message="Features .* are constant", category=UserWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

        if cfg.method == "none":
            return X.to_numpy(), None

        if cfg.method == "univariate":
            selector = SelectKBest(f_classif, k=n_features)
            X_selected = selector.fit_transform(X, y)
            logger.info("Selected %d features (univariate)", n_features)
            return X_selected, selector

        if cfg.method == "rfe":
            selector = _rfe(n_features, cfg, step=50, random_state=random_state)
            with progress.rfe_progress(X.shape[1], n_features, 50):
                X_selected = selector.fit_transform(X, y)
            logger.info("Selected %d features (RFE)", n_features)
            return X_selected, selector

        # hybrid
        k = min(cfg.univariate_k, X.shape[1])
        univariate = SelectKBest(f_classif, k=k)
        X_temp = univariate.fit_transform(X, y)
        n_features = min(n_features, X_temp.shape[1])
        rfe = _rfe(n_features, cfg, step=cfg.rfe_step, random_state=random_state)
        with progress.rfe_progress(X_temp.shape[1], n_features, cfg.rfe_step):
            X_selected = rfe.fit_transform(X_temp, y)
        logger.info("Selected %d features (hybrid: k=%d -> RFE)", n_features, k)
        return X_selected, (univariate, rfe)


def apply_selector(X, selector: Selector):
    """Transform ``X`` with a fitted selector (single or hybrid tuple)."""
    if selector is None:
        return X.to_numpy() if isinstance(X, pd.DataFrame) else X
    steps = selector if isinstance(selector, tuple) else (selector,)
    out = X
    for step in steps:
        out = step.transform(out)
    return out
