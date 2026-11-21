"""Class rebalancing (Sem-1 ``improved_sampling``)."""

from __future__ import annotations

import logging

import numpy as np
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler

from cricket_detector.config import SamplingConfig

logger = logging.getLogger(__name__)


class SamplingError(RuntimeError):
    """Raised when the data cannot be rebalanced (e.g. too few object tiles)."""


def class_distribution(y) -> dict[int, int]:
    values, counts = np.unique(np.asarray(y), return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts, strict=True)}


def rebalance(X: np.ndarray, y, cfg: SamplingConfig, random_state: int):
    """Undersample Background to the number of object tiles, then oversample objects.

    Step 1 - RandomUnderSampler: keep ``#object tiles`` background tiles.
    Step 2 - BorderlineSMOTE (kind ``borderline-2``) or SMOTE up to the majority size.
    """
    y = np.asarray(y)
    if cfg.strategy == "none":
        return X, y

    n_objects = int(np.sum(y != 0))
    n_background = int(np.sum(y == 0))
    if n_objects == 0:
        raise SamplingError("No object tiles (classes 1-3) in the training data")

    X_res, y_res = X, y
    if n_background > 0:
        target = min(n_background, n_objects)
        rus = RandomUnderSampler(sampling_strategy={0: target}, random_state=random_state)
        X_res, y_res = rus.fit_resample(X_res, y_res)
    logger.info("After undersampling: %s", class_distribution(y_res))

    if cfg.strategy == "borderline_smote":
        oversampler = BorderlineSMOTE(random_state=random_state, kind=cfg.borderline_kind)
    else:
        oversampler = SMOTE(random_state=random_state)
    try:
        X_res, y_res = oversampler.fit_resample(X_res, y_res)
    except ValueError as exc:
        raise SamplingError(
            f"Oversampling failed ({exc}). Every object class needs more tiles than the "
            "SMOTE neighbourhood size - add labelled images or increase data.train_subset."
        ) from exc
    logger.info("After oversampling: %s", class_distribution(y_res))
    return X_res, y_res
