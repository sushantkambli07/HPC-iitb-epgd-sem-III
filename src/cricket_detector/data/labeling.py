"""Attach ground-truth labels to the training feature table (Sem-1 notebook 03)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cricket_detector.constants import LABEL_COLUMN, METADATA_COLUMNS
from cricket_detector.data.annotations import AnnotationSet

logger = logging.getLogger(__name__)


class LabelingError(RuntimeError):
    """Raised when features and annotations cannot be joined."""


def attach_labels(features: pd.DataFrame, annotations: AnnotationSet) -> pd.DataFrame:
    """Return ``features`` with a ``y`` column inserted after ``tile_j``.

    * Tiles listed in the annotations get their class id (1 Ball, 2 Bat, 3 Stump).
    * Every other tile of an annotated image is Background (0).
    * Rows of images that are *not* annotated are dropped (never guessed).
    """
    missing_cols = [c for c in METADATA_COLUMNS if c not in features.columns]
    if missing_cols:
        raise LabelingError(f"Feature table lacks metadata columns {missing_cols}")
    if LABEL_COLUMN in features.columns:
        raise LabelingError(f"Feature table already contains a '{LABEL_COLUMN}' column")

    keys = list(METADATA_COLUMNS)
    if features.duplicated(subset=keys).any():
        raise LabelingError("Duplicate (image, tile_i, tile_j) rows in the feature table")

    annotated = features["image"].isin(set(annotations.images))
    n_dropped = int((~annotated).sum())
    if n_dropped:
        logger.warning(
            "Dropping %d tile(s) of %d image(s) without annotations",
            n_dropped, features.loc[~annotated, "image"].nunique(),
        )
        features = features.loc[annotated].reset_index(drop=True)
    if features.empty:
        raise LabelingError("No annotated images in the feature table")

    lookup = annotations.labels.set_index(keys)["label"]
    row_keys = pd.MultiIndex.from_frame(features[keys])
    labels = lookup.reindex(row_keys).fillna(0).to_numpy(dtype=np.int64)

    labelled = features.copy()
    labelled.insert(len(keys), LABEL_COLUMN, labels)

    unmatched = len(annotations.labels) - int((labels != 0).sum())
    if unmatched > 0:
        logger.info(
            "%d annotated object tile(s) belong to images not present in this feature table",
            unmatched,
        )
    return labelled
