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
            # Needed by the margin rule at inference. The cost of the hidden calibration
            # inside CV is removed by P5 (trainer._estimator_for_cv).
            probability=svc.probability,
            class_weight=svc.class_weight,
            # [HPC S6] Memory hierarchy: a cache trades memory for recomputation [FUND].
            # libsvm's SMO solver keeps needing kernel rows K(x_i, .), each costing
            # n x d multiply-adds. Cached rows are reused; evicted rows are recomputed.
            # One row holds n float32 values: ~36 KB on the original data, so 200 MB holds
            # most rows; ~250 KB on the augmented data, so 200 MB holds only ~800 of ~64,000
            # rows (~1 %): a working set far larger than the cache. Raising cache_size
            # does not change the model, only how often values are recomputed. The cache
            # is per process, so the size must be chosen together with cv_n_jobs, as 5
            # parallel folds x cache_size must fit in RAM.
            cache_size=svc.cache_size,
            random_state=random_state,
        )
    return models
