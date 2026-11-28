"""Batch prediction with the Sem-1 confidence-margin rule (notebook 06 ``predict``).

Margin rule: if ``P(top-1) - P(top-2) <= min_confidence_margin`` the tile is
reported as Background (0). Sem-1 used 0.45 (the in-code comment said 0.3; the
code used 0.45, which is what is kept here). The notebook applied the rule in
a Python loop; here it is vectorised - the result is identical (unit-tested).

[HPC I1] Offline batch inference = shard + parallel tasks [INF]. Predicting a tile
needs the RBF kernel between that tile and every support vector, independently of every
other tile. The tiles can therefore be cut into blocks and predicted in parallel with no
change to any result: prediction is row-wise, so concatenating the per-block results
equals one big call (tested). Threads, not processes: libsvm's predict releases the GIL
(measured: 6 threads = 4.4x, identical probabilities), so all threads share ONE copy of
the model and nothing is pickled. Baseline ``inference.n_jobs: 1`` uses 1 core (CPU/wall
0.99). That is 12.5 s on the original data but 647 s on the augmented data, because the
cost grows with support vectors x tiles.
"""

from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from cricket_detector.constants import LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.modeling.artifacts import BundleError, ModelBundle
from cricket_detector.modeling.selection import apply_selector

if TYPE_CHECKING:
    from cricket_detector.data.feature_store import FeatureTable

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

    def __init__(self, bundle: ModelBundle, *, apply_rule: bool = True, margin: float = 0.45,
                 n_jobs: int | None = 1, block_size: int = 4096):
        self.bundle = bundle
        self.apply_rule = apply_rule
        self.margin = margin
        self.n_jobs = n_jobs
        self.block_size = block_size

    def transform(self, features: pd.DataFrame | FeatureTable) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            missing = [c for c in self.bundle.feature_columns if c not in features.columns]
            if missing:
                raise BundleError(
                    f"Feature table lacks {len(missing)} column(s) the model was trained on "
                    f"(e.g. {missing[:3]}); re-run `extract` with the current code"
                )
            X = features[self.bundle.feature_columns]  # enforce training column order
        else:
            # [HPC S4] .npy storage: the matrix columns are fixed by the feature spec;
            # check that they match the bundle instead of selecting them by name.
            if list(features.columns) != list(self.bundle.feature_columns):
                raise BundleError("Feature matrix columns differ from the bundle's training "
                                  "columns; re-run `extract` with the current code")
            X = np.asarray(features.X)
        X = apply_selector(X, self.bundle.selector)
        X = self.bundle.scaler.transform(X)
        if self.bundle.pca is not None:
            X = self.bundle.pca.transform(X)
        return X

    def _workers(self) -> int:
        if self.n_jobs is None or self.n_jobs == 1:
            return 1
        if self.n_jobs == -1:
            return os.cpu_count() or 1
        return max(1, self.n_jobs)

    def _model_outputs(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """``predict`` and ``predict_proba`` of all rows, serial or in parallel blocks."""
        model = self.bundle.model
        has_proba = hasattr(model, "predict_proba")

        def run(block: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
            # Both calls evaluate the SVC kernel. Deriving the label from argmax(proba)
            # would halve the work but can change labels (I2-note in the plan), so it stays.
            return model.predict(block), (model.predict_proba(block) if has_proba else None)

        workers = self._workers()
        if workers == 1 or len(Z) < 2:
            return run(Z)  # baseline: one call on one core
        # Granularity: never fewer blocks than threads. With block_size 4096, 5,120 tiles
        # would give only 2 blocks, so only 2 of 6 threads would work. Cap the block size
        # at ceil(n / workers) so every thread gets at least one block.
        block = min(self.block_size, math.ceil(len(Z) / workers))
        # [HPC I1] shard -> parallel tasks -> concatenate in the original order.
        # map() returns results in submission order, so the rows stay in place.
        blocks = [Z[s:s + block] for s in range(0, len(Z), block)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(run, blocks))
        y = np.concatenate([p[0] for p in parts])
        proba = np.vstack([p[1] for p in parts]) if has_proba else None
        return y, proba

    def predict(self, features: pd.DataFrame | FeatureTable) -> PredictionResult:
        model = self.bundle.model
        Z = self.transform(features)
        y_raw, proba = self._model_outputs(Z)
        if proba is not None and self.apply_rule:
            y_pred = apply_margin_rule(y_raw, proba, self.margin)
        else:
            y_pred = y_raw.copy()
        result = PredictionResult(y_pred=y_pred, y_raw=y_raw, proba=proba,
                                  classes=np.asarray(model.classes_))
        logger.info("Predicted %d tiles; %d (%.1f%%) set to Background by the margin rule",
                    len(y_pred), result.n_adjusted, 100 * result.n_adjusted / max(len(y_pred), 1))
        return result


def predictions_table(features: pd.DataFrame | FeatureTable,
                      result: PredictionResult) -> pd.DataFrame:
    """Per-tile prediction table (Sem-1 ``predictions.csv`` layout + ``prediction_raw``)."""
    if not isinstance(features, pd.DataFrame):
        features = features.meta  # .npy storage: metadata (+ labels) live in a small table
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
