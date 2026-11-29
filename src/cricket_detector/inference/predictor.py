"""Batch prediction with the Sem-1 confidence-margin rule (notebook 06 ``predict``).

Margin rule: if ``P(top-1) - P(top-2) <= min_confidence_margin`` the tile is
reported as Background (0). Sem-1 used 0.45 (the in-code comment said 0.3; the
code used 0.45, which is what is kept here). The notebook applied the rule in
a Python loop; here it is vectorised - the result is identical (unit-tested).

``inference.n_jobs`` (A3): the tiles are split into contiguous chunks that worker
processes predict in parallel. libsvm predicts every row on its own, so the
labels and probabilities are identical to one call on the whole matrix.

``inference.label_from`` (Phase B, item B2): ``predict`` (Sem-1) takes the raw label from the
SVC's one-vs-one vote and then computes the probabilities, two passes over all support vectors.
``proba`` computes only the probabilities and takes the most probable class as the raw label:
one pass. The two disagree on a few tiles, so B2 is gated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, effective_n_jobs

from cricket_detector.constants import LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.modeling.artifacts import BundleError, ModelBundle
from cricket_detector.modeling.selection import apply_selector

logger = logging.getLogger(__name__)

#: Smallest chunk worth a task: below this, process overhead outweighs the work.
MIN_CHUNK_ROWS = 256
#: Chunks per worker, so the fast and slow cores (P / E) even out at the end.
CHUNKS_PER_WORKER = 4


def _predict_chunk(model, X: np.ndarray, proba: bool, label_from: str = "predict"):
    if label_from == "proba":
        p = model.predict_proba(X)
        return np.asarray(model.classes_)[np.argmax(p, axis=1)], (p if proba else None)
    return model.predict(X), (model.predict_proba(X) if proba else None)


def uses_own_threads(model) -> bool:
    """True if one call of the model already runs on several threads, so splitting the rows over
    processes would oversubscribe the CPU: a RandomForest with ``n_jobs`` other than 1, or an
    Intel oneDAL model (B5), alone or inside a ``FoldCalibratedSVC`` (B1)."""
    inner = getattr(model, "svc", None) or model
    if type(inner).__module__.startswith(("sklearnex", "daal4py", "onedal")):
        return True
    return inner.get_params().get("n_jobs") not in (None, 1)


def parallel_predict(
    model, X: np.ndarray, n_jobs: int | None = None, *, proba: bool = True,
    min_chunk: int = MIN_CHUNK_ROWS, label_from: str = "predict",
) -> tuple[np.ndarray, np.ndarray | None]:
    """``model.predict(X)`` and, when ``proba`` and available, ``model.predict_proba(X)``.

    With ``n_jobs`` (> 1 or -1) the rows are predicted in contiguous chunks on worker
    processes and concatenated in order. Models with their own thread pool
    (:func:`uses_own_threads`) are left to it. ``label_from="proba"`` (B2)
    takes the label as the argmax of ``predict_proba`` instead of calling ``predict``.
    """
    if not hasattr(model, "predict_proba"):
        proba, label_from = False, "predict"

    workers = effective_n_jobs(n_jobs) if n_jobs is not None else 1
    own_pool = uses_own_threads(model)
    n_chunks = min(workers * CHUNKS_PER_WORKER, len(X) // max(1, min_chunk))
    if workers <= 1 or own_pool or n_chunks < 2:
        return _predict_chunk(model, X, proba, label_from)
    bounds = np.linspace(0, len(X), n_chunks + 1).astype(int)
    parts = Parallel(n_jobs=workers)(
        delayed(_predict_chunk)(model, X[a:b], proba, label_from)
        for a, b in zip(bounds[:-1], bounds[1:], strict=True)
    )
    y = np.concatenate([part[0] for part in parts])
    return y, (np.concatenate([part[1] for part in parts]) if proba else None)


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
                 n_jobs: int | None = None, label_from: str = "predict"):
        self.bundle = bundle
        self.apply_rule = apply_rule
        self.margin = margin
        self.n_jobs = n_jobs  # inference.n_jobs (A3); None = one process
        self.label_from = label_from  # inference.label_from (B2)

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
        y_raw, proba = parallel_predict(model, Z, self.n_jobs, label_from=self.label_from)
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
