"""Hand-crafted feature extraction (tiling + per-tile descriptors).

[HPC S5, lazy imports] The names below are resolved on first access (PEP 562
``__getattr__``), not at import time. A pool worker that only needs
``features.parallel`` therefore does not load every sibling module and its dependencies.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "DESCRIPTOR_SIZES": "cricket_detector.features.descriptors",
    "N_FEATURES": "cricket_detector.features.descriptors",
    "feature_columns": "cricket_detector.features.descriptors",
    "ExtractionReport": "cricket_detector.features.extractor",
    "ExtractedFeatures": "cricket_detector.features.extractor",
    "FeatureOptions": "cricket_detector.features.extractor",
    "extract_dataset": "cricket_detector.features.extractor",
    "extract_image_features": "cricket_detector.features.extractor",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
