"""Feature selection (Sem-1 ``advanced_feature_selection``)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif

from cricket_detector.config import FeatureSelectionConfig

logger = logging.getLogger(__name__)

#: A fitted selector: one transformer, or a tuple applied in sequence (hybrid).
Selector = object | tuple[object, ...] | None


def _rfe(n_features: int, cfg: FeatureSelectionConfig, step: int, random_state: int) -> RFE:
    """RFE driven by a RandomForest.

    [HPC P4] Loop-carried dependency, so parallelise *inside* each step [OMP].
    RFE 500 -> 250 features in steps of 20 is a chain of 14 forest fits. Step k needs the
    importances from step k-1 to decide which 20 features to drop, so the steps cannot
    run concurrently. That is the classic loop-carried dependency. Each step's forest,
    however, is 50 independent trees, each grown on its own bootstrap sample, which is a
    ``parallel for`` over trees. ``n_jobs`` makes scikit-learn grow them in threads. The
    tree builder releases the GIL, so the threads run truly in parallel and share
    one copy of the 20,864 x 500 matrix (no copies, unlike processes).

    * Baseline ``rfe_n_jobs: null`` uses 1 core. The stage is 34.5 % of ``run-all`` at
      CPU/wall 1.0, and tree building is 80.6 % of the training samples in py-spy.
    * Determinism: the per-tree seeds are drawn from ``random_state`` *before* the trees
      are distributed, so the forest, the ranking and the selected features are identical
      for every ``n_jobs``.
    * Expected ceiling: 50 trees over 6 workers is ceil(50/6) = 9 rounds instead of 8.33,
      so at most 93 % efficiency (granularity), and lower still under the laptop's power
      limit. Hypothesis ≈ 3.5x at p = 6.
    """
    estimator = RandomForestClassifier(
        n_estimators=cfg.rfe_estimators,
        random_state=random_state,
        n_jobs=cfg.rfe_n_jobs,  # [HPC P4] baseline None = 1 core; configs/hpc.yaml: 6
    )
    return RFE(estimator, n_features_to_select=n_features, step=step)


def select_features(
    X: pd.DataFrame | np.ndarray, y: pd.Series, cfg: FeatureSelectionConfig, random_state: int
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
            return (X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)), None

        if cfg.method == "univariate":
            selector = SelectKBest(f_classif, k=n_features)
            X_selected = selector.fit_transform(X, y)
            logger.info("Selected %d features (univariate)", n_features)
            return X_selected, selector

        if cfg.method == "rfe":
            selector = _rfe(n_features, cfg, step=50, random_state=random_state)
            X_selected = selector.fit_transform(X, y)
            logger.info("Selected %d features (RFE)", n_features)
            return X_selected, selector

        # hybrid
        k = min(cfg.univariate_k, X.shape[1])
        univariate = SelectKBest(f_classif, k=k)
        X_temp = univariate.fit_transform(X, y)
        n_features = min(n_features, X_temp.shape[1])
        rfe = _rfe(n_features, cfg, step=cfg.rfe_step, random_state=random_state)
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
