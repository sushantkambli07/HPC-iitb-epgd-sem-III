"""Discovery of the images that belong to each split."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from cricket_detector.data.annotations import AnnotationSet

logger = logging.getLogger(__name__)


class DatasetError(RuntimeError):
    """Raised when the on-disk dataset does not match expectations."""


def list_images(directory: Path, extensions: Iterable[str]) -> list[Path]:
    """Return image files in ``directory`` (non-recursive), sorted by name."""
    if not directory.is_dir():
        raise DatasetError(
            f"Image directory not found: {directory}. Run `cricket-detector prepare-data` first."
        )
    allowed = {ext.lower() for ext in extensions}
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in allowed),
        key=lambda p: p.name,
    )


def train_images(
    directory: Path,
    annotations: AnnotationSet,
    extensions: Iterable[str],
    subset: int | None = None,
) -> list[Path]:
    """Labelled training images (annotated *and* present on disk), sorted by name."""
    on_disk = {p.name: p for p in list_images(directory, extensions)}
    labelled = [on_disk[name] for name in annotations.images if name in on_disk]
    missing = [name for name in annotations.images if name not in on_disk]
    unlabelled = sorted(set(on_disk) - set(annotations.images))
    if missing:
        logger.warning(
            "%d annotated image(s) not found in %s (e.g. %s) - they are skipped",
            len(missing), directory, ", ".join(missing[:3]),
        )
    if unlabelled:
        logger.info(
            "Ignoring %d unlabelled image(s) in %s (not in any annotation file)",
            len(unlabelled), directory,
        )
    if not labelled:
        raise DatasetError(f"No labelled training images found in {directory}")
    return _subset(labelled, subset)


def test_images(directory: Path, extensions: Iterable[str], subset: int | None = None) -> list[Path]:
    """All images of the (unlabelled) test split, sorted by name."""
    images = list_images(directory, extensions)
    if not images:
        raise DatasetError(f"No test images found in {directory}")
    return _subset(images, subset)


def _subset(paths: list[Path], subset: int | None) -> list[Path]:
    if subset is None:
        return paths
    if subset <= 0:
        raise DatasetError(f"subset must be positive, got {subset}")
    return paths[:subset]
