"""Live demo: run the trained detector on one image with the pipeline's own code.

Everything here calls ``cricket_detector`` (the package the pipeline runs), so the live result is the
pipeline's result: same preprocessing, same descriptors, same selector -> scaler -> PCA -> model chain, the
same confidence-margin rule and the same overlay drawing.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import paths


@dataclass(frozen=True)
class ModelChoice:
    key: str
    label: str
    bundle: str          # repository-relative path of the model bundle
    config: str          # the preset the model was trained with (inference settings + feature dtype)
    predictions: str     # folder with the pipeline's grid_<split>.csv for the same model


MODELS = (
    ModelChoice("phaseB", "Phase B model (current, 8.71× faster pipeline)",
                "artifacts/augmented_phase_b/augmented_all/model_bundle.joblib",
                "configs/experiments/augmented_phase_b.yaml", "results/augmented_phase_b/augmented_all/predictions"),
    ModelChoice("phaseA", "Step 1 / Phase A model (bit-identical to each other)",
                "artifacts/augmented_optimised/augmented_all/model_bundle.joblib",
                "configs/experiments/augmented_optimised.yaml",
                "results/augmented_optimised/augmented_all/predictions"),
    ModelChoice("base", "Python baseline model",
                "artifacts/augmented_all/model_bundle.joblib", "configs/default.yaml",
                "results/augmented_all/predictions"),
)

IMAGE_SETS = (
    ("Augmented test images", "data/raw/augmented/test", None),
    ("Augmented training images (ground truth available)", "data/raw/augmented/train",
     "data/raw/augmented/annotations"),
    ("Original Sem-1 test photos", "data/raw/test", None),
    ("Original Sem-1 training photos (ground truth available)", "data/raw/train", "data/annotations"),
    ("Sem-1 training images committed in Git", "processed_images/processed_images/training_images",
     "data/annotations"),
)

CLASS_NAMES = {0: "Background", 1: "Ball", 2: "Bat", 3: "Stump"}


def package_ok() -> tuple[bool, str]:
    try:
        import cricket_detector  # noqa: F401
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def cpp_status() -> tuple[bool, str]:
    try:
        from cricket_detector.features import cpp_backend
        info = cpp_backend.library_info()
        return True, f"cricket_features v{info['version']}, up to {info['max_threads']} OpenMP threads"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc).splitlines()[0]


@st.cache_resource(show_spinner="Loading the model bundle…")
def load_model(bundle_rel: str):
    from cricket_detector.modeling.artifacts import ModelBundle
    return ModelBundle.load(paths.repo_path(bundle_rel))


@st.cache_data(show_spinner=False)
def model_settings(config_rel: str) -> dict:
    from cricket_detector.config import load_config
    cfg = load_config(paths.repo_path(config_rel))
    return {
        "label_from": cfg.inference.label_from,
        "margin": cfg.inference.min_confidence_margin,
        "apply_rule": cfg.inference.apply_margin_rule,
        "dtype": cfg.storage.dtype if hasattr(cfg.storage, "dtype") else "float64",
        "n_threads": cfg.features.n_threads,
    }


def list_images(folder_rel: str, limit: int | None = None) -> list[Path]:
    folder = paths.repo_path(folder_rel)
    if not folder.is_dir():
        return []
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    return files[:limit] if limit else files


def extract(path: Path, backend: str, n_threads: int = -2) -> tuple[np.ndarray, float]:
    """(64 x 3290 feature matrix, seconds). ``backend``: 'python' (Sem-1 code) or 'cpp' (C++/OpenMP)."""
    start = time.perf_counter()
    if backend == "cpp":
        from cricket_detector.features.cpp_backend import extract_image_features_cpp, resolve_threads
        matrix = extract_image_features_cpp(path, resolve_threads(n_threads))
    else:
        from cricket_detector.features.extractor import extract_image_features
        matrix = extract_image_features(path)
    return matrix, time.perf_counter() - start


def predict(model_rel: str, config_rel: str, matrix: np.ndarray, image_name: str) -> tuple[pd.DataFrame, float]:
    """Per-tile table (tile, raw label, final label, probabilities) and the seconds the model took."""
    from cricket_detector.features.descriptors import feature_columns
    from cricket_detector.inference.predictor import Predictor

    settings = model_settings(config_rel)
    bundle = load_model(model_rel)
    values = matrix.astype(np.float32) if settings["dtype"] == "float32" else matrix
    table = pd.DataFrame(values, columns=feature_columns())
    tile_i, tile_j = np.divmod(np.arange(64), 8)
    table.insert(0, "image", image_name)
    table.insert(1, "tile_i", tile_i)
    table.insert(2, "tile_j", tile_j)
    predictor = Predictor(bundle, apply_rule=settings["apply_rule"], margin=settings["margin"], n_jobs=None,
                          label_from=settings["label_from"])
    start = time.perf_counter()
    result = predictor.predict(table)
    seconds = time.perf_counter() - start
    out = pd.DataFrame({"tile": np.arange(1, 65), "row": tile_i + 1, "col": tile_j + 1,
                        "raw": result.y_raw.astype(int), "label": result.y_pred.astype(int)})
    if result.proba is not None:
        for idx, cls in enumerate(result.classes):
            out[CLASS_NAMES[int(cls)]] = result.proba[:, idx]
    return out, seconds


def overlay(image_path: Path, cells: list[int]) -> Path:
    """Draw ``cells`` (64 class ids) on the image with the pipeline's marker; returns a temporary PNG."""
    from cricket_detector.inference.marker import draw_prediction_overlay
    out = Path(tempfile.gettempdir()) / "cricket_presenter" / f"{os.getpid()}_{image_path.stem}_{hash(tuple(cells))}.png"
    if not out.is_file():
        draw_prediction_overlay(image_path, out, cells)
    return out


@st.cache_data(show_spinner=False)
def ground_truth(annotations_rel: str) -> dict[str, list[int]]:
    """image name -> 64 class ids from the annotation CSVs (Background where no object is tagged)."""
    from cricket_detector.data.annotations import load_annotations
    folder = paths.repo_path(annotations_rel)
    if not folder.is_dir():
        return {}
    ann = load_annotations(folder)
    grids = {name: [0] * 64 for name in ann.images}
    for row in ann.labels.itertuples(index=False):
        grids.setdefault(row.image, [0] * 64)[int(row.tile_i) * 8 + int(row.tile_j)] = int(row.label)
    return grids


@st.cache_data(show_spinner=False)
def pipeline_grid(predictions_rel: str) -> dict[str, list[int]]:
    """image name -> the 64 labels the batch pipeline wrote for it (grid_train.csv + grid_test.csv)."""
    grids: dict[str, list[int]] = {}
    for split in ("train", "test"):
        path = paths.repo_path(predictions_rel) / f"grid_{split}.csv"
        if path.is_file():
            df = pd.read_csv(path)
            cols = [f"c{i:02d}" for i in range(1, 65)]
            for name, cells in zip(df["ImageFileName"], df[cols].to_numpy(dtype=int)):
                grids[str(name)] = cells.tolist()
    return grids


# Cell tints follow the overlay's own colours (green Ball, red Bat, blue Stump); text stays in the text ink.
CLASS_TINTS = {"Background": "#FFFFFF", "Ball": "#D3F3DD", "Bat": "#FBD5D5", "Stump": "#D6E4FB"}


def grid_view(cells: list[int], reference: list[int] | None = None):
    """The 8 x 8 label grid as a styled table. With ``reference``, cells that differ are marked '≠'."""
    names = [[CLASS_NAMES[int(c)] for c in cells[r * 8:(r + 1) * 8]] for r in range(8)]
    shown = [[("· " if n == "Background" else n) + (" ≠" if reference is not None and int(cells[r * 8 + c]) !=
                                                    int(reference[r * 8 + c]) else "")
              for c, n in enumerate(row)] for r, row in enumerate(names)]
    frame = pd.DataFrame(shown, index=range(1, 9), columns=range(1, 9))
    tints = pd.DataFrame([[f"background-color: {CLASS_TINTS[n]}; color: #101828" for n in row] for row in names],
                         index=frame.index, columns=frame.columns)
    return frame.style.apply(lambda _: tints, axis=None)
