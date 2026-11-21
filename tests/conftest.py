"""Shared fixtures: synthetic images and annotation files (no real data needed)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cricket_detector.annotation.tagger import annotation_header, annotation_row

# (row, col) -> class drawn into every synthetic image
OBJECT_LAYOUT = {
    (1, 1): 1, (5, 6): 1,      # Ball
    (2, 4): 2, (3, 4): 2,      # Bat
    (6, 1): 3, (7, 1): 3,      # Stump
}
IMG_W, IMG_H = 400, 300  # 8x8 tiles of 50 x 37.5 px


def draw_synthetic_image(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 110, size=(IMG_H, IMG_W, 3), dtype=np.uint8)
    base[..., 1] = np.clip(base[..., 1] + 60, 0, 255)  # green-ish "pitch"
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    tw, th = IMG_W / 8, IMG_H / 8
    for (r, c), cls in OBJECT_LAYOUT.items():
        x0, y0 = c * tw, r * th
        if cls == 1:
            draw.ellipse([x0 + 12, y0 + 8, x0 + 36, y0 + 30], fill=(200, 30, 20))
        elif cls == 2:
            draw.rectangle([x0 + 18, y0, x0 + 32, y0 + th], fill=(160, 120, 60))
        else:
            for k in range(3):
                draw.rectangle([x0 + 10 + 12 * k, y0, x0 + 14 + 12 * k, y0 + th],
                               fill=(240, 240, 230))
    img.save(path)


def write_annotations(path: Path, names: list[str], layout=OBJECT_LAYOUT) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(annotation_header())
        for name in names:
            writer.writerow(annotation_row(name, dict(layout)))


@pytest.fixture
def synthetic_project(tmp_path: Path) -> Path:
    """A miniature repository layout with images, annotations and a config file."""
    train, test, ann = (tmp_path / "data/raw/train", tmp_path / "data/raw/test",
                        tmp_path / "data/annotations")
    for folder in (train, test, ann):
        folder.mkdir(parents=True)
    train_names = [f"img{i:03d}.png" for i in range(12)]
    for i, name in enumerate(train_names):
        draw_synthetic_image(train / name, seed=i)
    draw_synthetic_image(train / "unlabelled.png", seed=99)  # must be ignored
    for i in range(3):
        draw_synthetic_image(test / f"test{i:03d}.png", seed=100 + i)
    write_annotations(ann / "batch.csv", train_names)

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/test.yaml").write_text(
        "paths: {root: ..}\n"
        "training:\n"
        "  cv_folds: 3\n"
        "  cv_n_jobs: 1\n"
        "  feature_selection: {univariate_k: 60, n_features: 20, rfe_step: 20, rfe_estimators: 10}\n"
        "  models:\n"
        "    random_forest: {n_estimators: 20, n_jobs: 1}\n"
        "runtime: {progress_every: 0}\n",
        encoding="utf-8",
    )
    return tmp_path
