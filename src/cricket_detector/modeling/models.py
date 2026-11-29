"""Candidate classifiers (Sem-1 ``create_ensemble_models``).

``training.models.svc.engine: sklearnex`` (Phase B, item B5) swaps scikit-learn's libsvm SVC for
the Intel Extension for Scikit-learn (oneDAL), whose SVC trains and predicts on several threads.
It is an optional package (``pip install scikit-learn-intelex``) and a different solver, so the
fitted model and its probabilities differ slightly: gated, not bit-identical.
"""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from cricket_detector.config import ModelsConfig, SVCConfig


class EngineError(RuntimeError):
    """Raised when the configured SVC engine is not installed."""


def svc_class(cfg: SVCConfig) -> type[SVC]:
    """The SVC implementation for ``training.models.svc.engine``."""
    if cfg.engine == "sklearnex":
        try:
            from sklearnex.svm import SVC as OneDalSVC  # noqa: PLC0415 - optional dependency
        except ImportError as exc:
            raise EngineError(
                "training.models.svc.engine=sklearnex needs the Intel Extension for Scikit-learn: "
                "pip install scikit-learn-intelex"
            ) from exc
        return OneDalSVC
    return SVC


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
        models["SVC-RBF"] = svc_class(svc)(
            kernel=svc.kernel,
            C=svc.C,
            gamma=svc.gamma,
            probability=svc.probability,
            class_weight=svc.class_weight,
            cache_size=svc.cache_size,
            # oneDAL ignores the seed (and warns on every fit); its results are deterministic anyway
            random_state=None if svc.engine == "sklearnex" else random_state,
        )
    return models
