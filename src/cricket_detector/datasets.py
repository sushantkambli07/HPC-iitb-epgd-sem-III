"""Named datasets and run sizes: ``--default`` / ``--augmented`` and ``--img N|all``.

::

    cricket-detector run-all --default                  # 326 + 64 original images (the baseline)
    cricket-detector run-all --augmented --img 500      # 500 augmented images: 399 train + 101 test
    cricket-detector run-all --augmented --img all      # all 2,282 + 576 augmented images

* ``--default`` reads ``data/raw/train`` + ``data/raw/test`` with the labels in ``data/annotations``.
* ``--augmented`` reads ``data/raw/augmented/train`` + ``data/raw/augmented/test``. Its labels are
  derived from ``data/annotations`` (flips mirror the tile grid) and written to
  ``data/raw/augmented/annotations/augmented.csv`` on every use, so they never go stale.
* ``--img N`` is the **total** number of images. It is split between train and test in the
  dataset's own ratio and takes the first images by file name (deterministic), exactly like
  ``data.train_subset`` / ``data.test_subset``. ``--img all`` uses every image. Without ``--img``
  the config's sizes are kept (all images, for ``configs/default.yaml``).
* Every dataset + size gets its own output folders: ``<processed|artifacts|results>/<tag>``, e.g.
  ``results/augmented_500``. Only ``--default`` at full size uses the config's folders unchanged,
  i.e. the existing baseline outputs. A smaller or augmented run can never overwrite the baseline.

The resolved selection is stored in ``config.dataset`` and in every ``run.json``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cricket_detector.config import AppConfig, ConfigError, load_config
from cricket_detector.data.annotations import AnnotationError, load_annotations
from cricket_detector.data.augmentation import ensure_augmented_annotations
from cricket_detector.data.images import DatasetError, list_images

logger = logging.getLogger(__name__)

ALL = "all"


@dataclass(frozen=True)
class DatasetSpec:
    """Where a named dataset lives (paths relative to ``paths.root``)."""

    name: str
    train_images: Path
    test_images: Path
    annotations: Path
    description: str
    labels_from: Path | None = None  # original annotations the labels are derived from


DATASETS: dict[str, DatasetSpec] = {
    "default": DatasetSpec(
        "default", Path("data/raw/train"), Path("data/raw/test"), Path("data/annotations"),
        "the original photos (326 labelled training + 64 test images)",
    ),
    "augmented": DatasetSpec(
        "augmented", Path("data/raw/augmented/train"), Path("data/raw/augmented/test"),
        Path("data/raw/augmented/annotations"),
        "flipped and photometrically jittered copies (7 per training photo, 9 per test photo)",
        labels_from=Path("data/annotations"),
    ),
}


def parse_img(text: str) -> int | str:
    """argparse ``type`` for ``--img``: ``all`` or a whole number >= 2."""
    value = text.strip().lower()
    if value == ALL:
        return ALL
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--img must be 'all' or a whole number, got {text!r}") from None
    if number < 2:
        raise argparse.ArgumentTypeError("--img needs at least 2 images (1 train + 1 test)")
    return number


def split_images(total: int, n_train: int, n_test: int) -> tuple[int, int]:
    """Split ``total`` images between train and test in the ratio ``n_train : n_test``.

    Each split gets at least one image (when it has any). ``total`` at or above
    ``n_train + n_test`` returns every image.
    """
    available = n_train + n_test
    if total >= available:
        return n_train, n_test
    train = round(total * n_train / available) if available else 0
    train = min(max(train, 1), n_train)
    test = min(max(total - train, 1 if n_test else 0), n_test)
    train = min(total - test, n_train)
    return train, test


def infer_dataset(config: AppConfig) -> str:
    """Name of the dataset the config's training folder points at, else ``custom``."""
    root = config.paths.root
    for spec in DATASETS.values():
        if config.paths.train_images == (root / spec.train_images).resolve():
            return spec.name
    return "custom"


def count_available(config: AppConfig) -> tuple[int | None, int | None]:
    """(labelled training images on disk, test images on disk); ``None`` if not readable."""
    exts = config.data.image_extensions
    try:
        annotations = load_annotations(config.paths.annotations)
        on_disk = {p.name for p in list_images(config.paths.train_images, exts)}
        n_train: int | None = sum(1 for name in annotations.images if name in on_disk)
    except (AnnotationError, DatasetError, OSError):
        n_train = None
    try:
        n_test: int | None = len(list_images(config.paths.test_images, exts))
    except (DatasetError, OSError):
        n_test = None
    return n_train, n_test


def _effective(subset: int | None, available: int | None) -> int | None:
    if subset is None:
        return available
    return subset if available is None else min(subset, available)


def apply_dataset(
    config: AppConfig, dataset: str | None = None, img: int | str | None = None
) -> dict[str, Any]:
    """Point ``config`` at a named dataset and size; record the selection in ``config.dataset``.

    Without ``dataset`` and ``img`` the config is left as it is (legacy behaviour) and the
    selection is only described. Raises :class:`ConfigError` for unusable choices.
    """
    explicit = dataset is not None or img is not None
    if dataset is not None and dataset not in DATASETS:
        raise ConfigError(f"Unknown dataset {dataset!r}; choose one of {sorted(DATASETS)}")
    name = dataset or infer_dataset(config)
    root = config.paths.root

    if dataset is not None:
        spec = DATASETS[dataset]
        config.paths.train_images = (root / spec.train_images).resolve()
        config.paths.test_images = (root / spec.test_images).resolve()
        config.paths.annotations = (root / spec.annotations).resolve()

    if name == "augmented":
        labels_from = (root / DATASETS["augmented"].labels_from).resolve()
        try:
            ensure_augmented_annotations(labels_from, config.paths.train_images,
                                         config.paths.annotations)
        except (AnnotationError, OSError) as exc:
            if explicit:
                raise ConfigError(
                    f"--augmented: {exc}. The augmented images belong in data/raw/augmented/train "
                    "and data/raw/augmented/test (tools/data/augment_dataset.py creates them)."
                ) from exc
            logger.warning("Augmented annotations not refreshed: %s", exc)

    available_train, available_test = count_available(config)
    if explicit and available_train is None:
        raise ConfigError(
            f"No labelled training images found for dataset {name!r}: images in "
            f"{config.paths.train_images}, labels in {config.paths.annotations}"
        )

    if img is not None:
        if img == ALL:
            config.data.train_subset = config.data.test_subset = None
        else:
            total = int(img)
            if available_test is None:
                raise ConfigError(f"--img {total}: no test images in {config.paths.test_images}")
            if total >= available_train + available_test:
                logger.info("--img %d covers every image of %r (%d + %d): using all of them",
                            total, name, available_train, available_test)
                config.data.train_subset = config.data.test_subset = None
            else:
                train, test = split_images(total, available_train, available_test)
                config.data.train_subset, config.data.test_subset = train, test

    n_train = _effective(config.data.train_subset, available_train)
    n_test = _effective(config.data.test_subset, available_test)
    is_all = config.data.train_subset is None and config.data.test_subset is None
    if is_all:
        size = ALL
    elif n_train is not None and n_test is not None:
        size = str(n_train + n_test)
    else:
        size = f"{config.data.train_subset}+{config.data.test_subset}"
    tag = f"{name}_{size}"

    output_suffix = None
    if explicit and not (name == "default" and size == ALL):
        for attr in ("processed", "artifacts", "results"):
            setattr(config.paths, attr, getattr(config.paths, attr) / tag)
        output_suffix = tag

    info = {
        "name": name,
        "img": size,
        "n_train": n_train,
        "n_test": n_test,
        "available_train": available_train,
        "available_test": available_test,
        "tag": tag,
        "selected_by": "cli" if explicit else "config",
        "output_suffix": output_suffix,
    }
    config.dataset = info
    logger.info(
        "Dataset %s | %s train + %s test images (of %s + %s) | outputs: %s",
        name, _fmt(n_train), _fmt(n_test), _fmt(available_train), _fmt(available_test),
        config.paths.results,
    )
    return info


def _fmt(value: int | None) -> str:
    return "?" if value is None else f"{value:,}"


def load_run_config(
    path: str | Path,
    overrides: Sequence[str] = (),
    dataset: str | None = None,
    img: int | str | None = None,
) -> AppConfig:
    """``load_config`` + :func:`apply_dataset`: the config exactly as the CLI resolves it."""
    config = load_config(path, overrides)
    apply_dataset(config, dataset, img)
    return config


def dataset_args_from_tokens(tokens: Sequence[str]) -> tuple[str | None, int | str | None]:
    """Find ``--default`` / ``--augmented`` / ``--img N`` in a CLI token list (for tools)."""
    dataset: str | None = None
    img: int | str | None = None
    items = list(tokens)
    for i, token in enumerate(items):
        if token in ("--default", "--augmented"):
            dataset = token[2:]
        elif token == "--img" and i + 1 < len(items):
            img = parse_img(items[i + 1])
        elif token.startswith("--img="):
            img = parse_img(token.split("=", 1)[1])
    return dataset, img
