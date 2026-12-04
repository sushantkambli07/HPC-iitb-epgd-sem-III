"""Label-preserving augmentation: variant names and the annotation CSV of the augmented set.

The augmented images are made by ``tools/data/augment_dataset.py``: every labelled training photo
in 7 versions and every test photo in 9 versions (horizontal flips plus photometric jitter).
Their labels follow from the original annotations:

* a horizontal flip mirrors the tile grid: column ``j`` becomes ``GRID_SIZE - 1 - j``, the row is kept;
* brightness, contrast, saturation, gamma and noise change pixel values only, so every tag is kept.

This module holds that mapping, so the pipeline can (re)build the augmented annotation CSV itself
whenever ``--augmented`` is used (:func:`ensure_augmented_annotations`). The CSV therefore never goes
stale when ``data/annotations`` changes, and it only lists versions whose image file exists.
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Iterable
from pathlib import Path

from cricket_detector.constants import GRID_SIZE, TAG_TO_CLASS, TILES_PER_IMAGE
from cricket_detector.data.annotations import AnnotationError, AnnotationSet, load_annotations

logger = logging.getLogger(__name__)

CLASS_TO_TAG: dict[int, str] = {c: t for t, c in TAG_TO_CLASS.items()}

#: variant -> (horizontal flip, photometric recipe or None)
VARIANTS: dict[str, tuple[bool, str | None]] = {
    "orig": (False, None),
    "hflip": (True, None),
    "light": (False, "light"),          # brightness + contrast
    "hflip_light": (True, "light"),
    "colour": (False, "colour"),        # saturation + gamma
    "hflip_colour": (True, "colour"),
    "noise": (False, "noise"),          # gaussian sensor noise
    "hflip_noise": (True, "noise"),
    "light_colour": (False, "light_colour"),
}
TRAIN_VARIANTS: tuple[str, ...] = (
    "orig", "hflip", "light", "hflip_light", "colour", "hflip_colour", "noise",
)  # x7: 326 -> 2,282
TEST_VARIANTS: tuple[str, ...] = (*TRAIN_VARIANTS, "hflip_noise", "light_colour")  # x9: 64 -> 576

#: File name of the generated annotation CSV inside the augmented annotation folder.
AUGMENTED_ANNOTATION_FILE = "augmented.csv"


def variant_name(image: str, variant: str) -> str:
    """``image3000.png`` + ``hflip`` -> ``image3000_hflip.png`` (``orig`` keeps the name)."""
    if variant == "orig":
        return image
    stem, ext = image.rsplit(".", 1)
    return f"{stem}_{variant}.{ext}"


def annotation_header() -> list[str]:
    """Header of the wide annotation format (same as ``data/annotations/*.csv``)."""
    header = ["imagename"]
    for k in range(TILES_PER_IMAGE):
        header += [f"cell_{k}_row", f"cell_{k}_column", f"cell_{k}_object_tag"]
    return header


def augmented_annotation_csv(
    source: AnnotationSet,
    variants: Iterable[str] = tuple(VARIANTS),
    image_dir: Path | None = None,
) -> tuple[str, int]:
    """Wide-format CSV text for every version of every labelled image.

    With ``image_dir``, only versions whose image file exists there get a row, so the CSV matches
    the images on disk exactly. Returns ``(csv_text, rows)``.
    """
    variants = tuple(variants)
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    on_disk = {p.name for p in image_dir.iterdir()} if image_dir is not None else None

    by_image: dict[str, list[tuple[int, int, int]]] = {}
    for row in source.labels.itertuples(index=False):
        by_image.setdefault(row.image, []).append((int(row.tile_i), int(row.tile_j), int(row.label)))

    header = annotation_header()
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    rows = 0
    for image in source.images:
        cells = sorted(by_image.get(image, []))
        for variant in variants:
            name = variant_name(image, variant)
            if on_disk is not None and name not in on_disk:
                continue
            flip = VARIANTS[variant][0]
            line: list[object] = [name]
            for i, j, label in cells:
                line += [i, GRID_SIZE - 1 - j if flip else j, CLASS_TO_TAG[label]]
            line += [""] * (len(header) - len(line))
            writer.writerow(line)
            rows += 1
    return buffer.getvalue(), rows


def write_augmented_annotations(
    path: Path,
    source: AnnotationSet,
    variants: Iterable[str] = tuple(VARIANTS),
    image_dir: Path | None = None,
) -> tuple[int, bool]:
    """Write the augmented annotation CSV to ``path`` if its content changed.

    Returns ``(rows, written)``. The file is replaced atomically.
    """
    text, rows = augmented_annotation_csv(source, variants, image_dir)
    current = path.read_text(encoding="utf-8") if path.is_file() else None
    if current == text:
        return rows, False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")  # not *.csv, so load_annotations never reads it
    tmp.write_text(text, encoding="utf-8", newline="")
    tmp.replace(path)
    return rows, True


def ensure_augmented_annotations(source_dir: Path, image_dir: Path, target_dir: Path) -> Path:
    """(Re)build ``target_dir/augmented.csv`` from the original annotations in ``source_dir``.

    Only versions present in ``image_dir`` get a row. Cheap (a few hundred ms for 2,282 images)
    and idempotent: the file is rewritten only when its content would change.
    """
    if not image_dir.is_dir():
        raise AnnotationError(f"Augmented image folder not found: {image_dir}")
    source = load_annotations(source_dir)
    path = target_dir / AUGMENTED_ANNOTATION_FILE
    rows, written = write_augmented_annotations(path, source, VARIANTS, image_dir)
    if rows == 0:
        raise AnnotationError(
            f"None of the {source.n_images} labelled images of {source_dir} has a version in "
            f"{image_dir} (expected names like image3000.png, image3000_hflip.png)"
        )
    if written:
        logger.info("Augmented annotations written: %s (%d images, labels derived from %s)",
                    path, rows, source_dir)
    return path
