"""Model bundle: everything inference needs, saved as one file.

Sem-1 wrote four loose pickles (model, scaler, PCA, selector). A single bundle
keeps them consistent and adds metadata (feature columns, class names,
library versions) so a mismatched bundle is detected instead of silently
producing garbage.

Security: joblib/pickle files execute code when loaded. Only load bundles you
produced yourself.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib

from cricket_detector.constants import CLASS_NAMES, FEATURE_SPEC_VERSION

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = 1


class BundleError(RuntimeError):
    """Raised when a model bundle is missing or incompatible."""


@dataclass
class ModelBundle:
    model: Any
    model_name: str
    selector: Any
    scaler: Any
    pca: Any
    feature_columns: list[str]
    class_names: dict[int, str] = field(default_factory=lambda: dict(CLASS_NAMES))
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bundle_format": BUNDLE_FORMAT,
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "sklearn_version": metadata.version("scikit-learn"),
            "model": self.model,
            "model_name": self.model_name,
            "selector": self.selector,
            "scaler": self.scaler,
            "pca": self.pca,
            "feature_columns": list(self.feature_columns),
            "class_names": dict(self.class_names),
            "metadata": self.metadata,
        }
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            joblib.dump(payload, tmp)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return path

    @classmethod
    def load(cls, path: Path) -> ModelBundle:
        if not path.is_file():
            raise BundleError(f"Model bundle not found: {path}. Run `cricket-detector train`.")
        payload = joblib.load(path)
        if payload.get("bundle_format") != BUNDLE_FORMAT:
            raise BundleError(f"Unsupported bundle format in {path}")
        if payload.get("feature_spec_version") != FEATURE_SPEC_VERSION:
            raise BundleError(
                f"Bundle was trained with feature spec {payload.get('feature_spec_version')!r}, "
                f"code provides {FEATURE_SPEC_VERSION!r}; retrain the model"
            )
        current = metadata.version("scikit-learn")
        if payload.get("sklearn_version") != current:
            logger.warning(
                "Bundle trained with scikit-learn %s, running %s - results may differ",
                payload.get("sklearn_version"), current,
            )
        return cls(
            model=payload["model"],
            model_name=payload["model_name"],
            selector=payload["selector"],
            scaler=payload["scaler"],
            pca=payload["pca"],
            feature_columns=payload["feature_columns"],
            class_names={int(k): v for k, v in payload["class_names"].items()},
            metadata=payload.get("metadata", {}),
        )
