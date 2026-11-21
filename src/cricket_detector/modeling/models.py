"""Candidate classifiers (Sem-1 ``create_ensemble_models``)."""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from cricket_detector.config import ModelsConfig


def build_candidate_models(cfg: ModelsConfig, random_state: int) -> dict[str, ClassifierMixin]:
    """Return the enabled models keyed by their report name."""
    models: dict[str, ClassifierMixin] = {}
    rf = cfg.random_forest
    if rf.enabled:
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=rf.n_estimators,
            max_depth=rf.max_depth,
            min_samples_split=rf.min_samples_split,
            min_samples_leaf=rf.min_samples_leaf,
            class_weight=rf.class_weight,
            random_state=random_state,
            n_jobs=rf.n_jobs,
        )
    svc = cfg.svc
    if svc.enabled:
        models["SVC-RBF"] = SVC(
            kernel=svc.kernel,
            C=svc.C,
            gamma=svc.gamma,
            probability=svc.probability,
            class_weight=svc.class_weight,
            cache_size=svc.cache_size,
            random_state=random_state,
        )
    return models
