"""Batch prediction with the Sem-1 confidence-margin rule (notebook 06 ``predict``).

Margin rule: if ``P(top-1) - P(top-2) <= min_confidence_margin`` the tile is
reported as Background (0). Sem-1 used 0.45 (the in-code comment said 0.3; the
code used 0.45, which is what is kept here). The notebook applied the rule in
a Python loop; here it is vectorised - the result is identical (unit-tested).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cricket_detector.constants import LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.modeling.artifacts import BundleError, ModelBundle
from cricket_detector.modeling.selection import apply_selector

logger = logging.getLogger(__name__)


def apply_margin_rule(
    y_pred: np.ndarray, proba: np.ndarray, margin: float, fallback_class: int = 0
) -> np.ndarray:
    """Replace low-confidence predictions with ``fallback_class``."""
    ordered = np.sort(proba, axis=1)
    top1 = ordered[:, -1]
    top2 = ordered[:, -2] if ordered.shape[1] > 1 else np.zeros_like(top1)
    return np.where(top1 - top2 <= margin, fallback_class, y_pred)


@dataclass
class PredictionResult:
    y_pred: np.ndarray  # after the margin rule
    y_raw: np.ndarray  # model output before the rule
    proba: np.ndarray | None
    classes: np.ndarray

    @property
    def n_adjusted(self) -> int:
        return int(np.sum(self.y_pred != self.y_raw))


class Predictor:
    """Apply the fitted selector -> scaler -> PCA -> model chain to a feature table."""

    def __init__(self, bundle: ModelBundle, *, apply_rule: bool = True, margin: float = 0.45):
        self.bundle = bundle
        self.apply_rule = apply_rule
        self.margin = margin

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.bundle.feature_columns if c not in features.columns]
        if missing:
            raise BundleError(
                f"Feature table lacks {len(missing)} column(s) the model was trained on "
                f"(e.g. {missing[:3]}); re-run `extract` with the current code"
            )
        X = features[self.bundle.feature_columns]  # enforce training column order
        X = apply_selector(X, self.bundle.selector)
        X = self.bundle.scaler.transform(X)
        if self.bundle.pca is not None:
            X = self.bundle.pca.transform(X)
        return X

    def predict(self, features: pd.DataFrame) -> PredictionResult:
        model = self.bundle.model
        Z = self.transform(features)
        y_raw = model.predict(Z)
        proba = model.predict_proba(Z) if hasattr(model, "predict_proba") else None
        if proba is not None and self.apply_rule:
            y_pred = apply_margin_rule(y_raw, proba, self.margin)
        else:
            y_pred = y_raw.copy()
        result = PredictionResult(y_pred=y_pred, y_raw=y_raw, proba=proba,
                                  classes=np.asarray(model.classes_))
        logger.info("Predicted %d tiles; %d (%.1f%%) set to Background by the margin rule",
                    len(y_pred), result.n_adjusted, 100 * result.n_adjusted / max(len(y_pred), 1))
        return result


def predictions_table(features: pd.DataFrame, result: PredictionResult) -> pd.DataFrame:
    """Per-tile prediction table (Sem-1 ``predictions.csv`` layout + ``prediction_raw``)."""
    out = features[list(METADATA_COLUMNS)].copy()
    out["prediction"] = result.y_pred.astype(int)
    out["prediction_raw"] = result.y_raw.astype(int)
    if LABEL_COLUMN in features.columns:
        y_true = features[LABEL_COLUMN].to_numpy(dtype=int)
        out["true_label"] = y_true
        out["correct"] = y_true == out["prediction"].to_numpy()
    if result.proba is not None:
        for idx, cls in enumerate(result.classes):
            out[f"prob_class_{int(cls)}"] = result.proba[:, idx]
        out["confidence"] = result.proba.max(axis=1)
    return out.reset_index(drop=True)
