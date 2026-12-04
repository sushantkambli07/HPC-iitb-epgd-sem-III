"""Feature selection (Sem-1 ``advanced_feature_selection``).

``feature_selection.rfe_background_sample`` (Phase B, item B3): RFE refits a random forest
13 times on every training tile, and 89 % of the tiles are background. With a value N, the RFE
forest sees every object tile (ball, bat, stump) plus N background tiles drawn at random
(seeded). SelectKBest still scores all tiles, and the fitted RFE then transforms all tiles. The
selected features can differ from the Sem-1 ones, so B3 is gated.
"""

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

#: The class that ``rfe_background_sample`` thins out (CLASS_NAMES[0]).
BACKGROUND = 0


def rfe_rows(y: pd.Series | np.ndarray, background_sample: int | None, random_state: int) -> np.ndarray | None:
    """Row positions the RFE forest is fitted on (B3), or ``None`` for all rows.

    All non-background rows, plus ``background_sample`` background rows drawn without
    replacement with a seeded generator, in their original order.
    """
    if background_sample is None:
        return None
    labels = np.asarray(y)
    background = np.flatnonzero(labels == BACKGROUND)
    if background_sample >= len(background):
        return None
    rng = np.random.default_rng(random_state)
    kept = rng.choice(background, size=background_sample, replace=False)
    return np.sort(np.concatenate([np.flatnonzero(labels != BACKGROUND), kept]))


def _fit_rfe(rfe: RFE, X, y, rows: np.ndarray | None):
    """Fit ``rfe`` on ``rows`` (all rows when None) and transform every row."""
    if rows is None:
        return rfe.fit_transform(X, y)
    X_fit = X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]
    y_fit = y.iloc[rows] if isinstance(y, pd.Series) else np.asarray(y)[rows]
    rfe.fit(X_fit, y_fit)
    return rfe.transform(X)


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
    rows = rfe_rows(y, cfg.rfe_background_sample, random_state)
    if rows is not None:
        logger.info("RFE fitted on %d of %d tiles (all object tiles + %d background, B3)",
                    len(rows), len(y), cfg.rfe_background_sample)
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
                X_selected = _fit_rfe(selector, X, y, rows)
            logger.info("Selected %d features (RFE)", n_features)
            return X_selected, selector

        # hybrid
        k = min(cfg.univariate_k, X.shape[1])
        univariate = SelectKBest(f_classif, k=k)
        X_temp = univariate.fit_transform(X, y)
        n_features = min(n_features, X_temp.shape[1])
        rfe = _rfe(n_features, cfg, step=cfg.rfe_step, random_state=random_state)
        with progress.rfe_progress(X_temp.shape[1], n_features, cfg.rfe_step):
            X_selected = _fit_rfe(rfe, X_temp, y, rows)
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
