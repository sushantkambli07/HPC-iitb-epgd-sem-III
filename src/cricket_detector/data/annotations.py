"""Parsing and validation of tile annotations.

Annotation files are written by the tagging GUI (``cricket-detector annotate``)
in a *wide* format - one row per image::

    imagename, cell_0_row, cell_0_column, cell_0_object_tag, ..., cell_63_object_tag

An image that appears in a file with no tagged cells is a valid, fully
"Background" image. Images that do not appear in any file are *unlabelled*
and are never used for training (the Sem-1 notebook silently labelled them
as background - see docs/NOTEBOOK_MIGRATION.md).
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cricket_detector.constants import GRID_SIZE, TAG_TO_CLASS, TILES_PER_IMAGE

logger = logging.getLogger(__name__)

LABEL_FRAME_COLUMNS = ("image", "tile_i", "tile_j", "label")


class AnnotationError(ValueError):
    """Raised for malformed or conflicting annotation data."""


@dataclass(frozen=True)
class AnnotationSet:
    """All labelled images and their object tiles."""

    images: tuple[str, ...]
    labels: pd.DataFrame  # columns: image, tile_i, tile_j, label (object tiles only)
    sources: tuple[str, ...]

    @property
    def n_images(self) -> int:
        return len(self.images)

    def class_counts(self) -> dict[int, int]:
        counts = self.labels["label"].value_counts().to_dict()
        return {int(k): int(v) for k, v in sorted(counts.items())}


def read_annotation_file(path: Path) -> tuple[list[str], list[tuple[str, int, int, int]]]:
    """Parse one wide-format annotation CSV.

    Returns the list of annotated image names and ``(image, row, col, class)``
    tuples for every tagged cell.
    """
    images: list[str] = []
    cells: list[tuple[str, int, int, int]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "imagename" not in reader.fieldnames:
            raise AnnotationError(f"{path}: missing 'imagename' header column")
        for line_no, row in enumerate(reader, start=2):
            image = (row.get("imagename") or "").strip()
            if not image:
                raise AnnotationError(f"{path}:{line_no}: empty imagename")
            images.append(image)
            seen: dict[tuple[int, int], int] = {}
            for k in range(TILES_PER_IMAGE):
                tag = (row.get(f"cell_{k}_object_tag") or "").strip()
                if not tag:
                    continue
                if tag not in TAG_TO_CLASS:
                    raise AnnotationError(f"{path}:{line_no}: unknown tag {tag!r} in cell_{k}")
                try:
                    tile_i = int(float(row[f"cell_{k}_row"]))
                    tile_j = int(float(row[f"cell_{k}_column"]))
                except (KeyError, TypeError, ValueError) as exc:
                    raise AnnotationError(f"{path}:{line_no}: bad row/column for cell_{k}") from exc
                if not (0 <= tile_i < GRID_SIZE and 0 <= tile_j < GRID_SIZE):
                    raise AnnotationError(
                        f"{path}:{line_no}: cell ({tile_i}, {tile_j}) outside the "
                        f"{GRID_SIZE}x{GRID_SIZE} grid"
                    )
                label = TAG_TO_CLASS[tag]
                previous = seen.get((tile_i, tile_j))
                if previous is not None and previous != label:
                    raise AnnotationError(
                        f"{path}:{line_no}: cell ({tile_i}, {tile_j}) of {image} has "
                        "conflicting tags"
                    )
                if previous is None:
                    seen[(tile_i, tile_j)] = label
                    cells.append((image, tile_i, tile_j, label))
    return images, cells


def load_annotations(directory: Path) -> AnnotationSet:
    """Load and merge every ``*.csv`` annotation file in ``directory``.

    Raises :class:`AnnotationError` if the same image is annotated in more than
    one place (ambiguous ground truth must be resolved by a human).
    """
    if not directory.is_dir():
        raise AnnotationError(f"Annotation directory not found: {directory}")
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise AnnotationError(f"No annotation CSV files found in {directory}")

    owner: dict[str, str] = {}
    all_cells: list[tuple[str, int, int, int]] = []
    for path in files:
        images, cells = read_annotation_file(path)
        for image in images:
            if image in owner:
                raise AnnotationError(
                    f"Image {image!r} is annotated twice ({owner[image]} and {path.name}); "
                    "keep exactly one annotation per image"
                )
            owner[image] = path.name
        all_cells.extend(cells)
        logger.debug("Loaded %d annotated images from %s", len(images), path.name)

    labels = pd.DataFrame(all_cells, columns=list(LABEL_FRAME_COLUMNS))
    labels = labels.astype({"tile_i": "int64", "tile_j": "int64", "label": "int64"})
    return AnnotationSet(
        images=tuple(sorted(owner)), labels=labels, sources=tuple(p.name for p in files)
    )
