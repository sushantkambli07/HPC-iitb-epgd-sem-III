import numpy as np
import pandas as pd

from cricket_detector.constants import GRID_COLUMNS
from cricket_detector.inference.grid_output import build_grid, combine_grids
from cricket_detector.inference.marker import draw_prediction_overlay
from cricket_detector.inference.predictor import apply_margin_rule


def _sem1_loop(y_pred, proba, margin):
    """Reference: the exact loop from Sem-1 notebook 06."""
    y = y_pred.copy()
    for i in range(len(proba)):
        s = np.sort(proba[i])[::-1]
        if s[0] - (s[1] if len(s) > 1 else 0) <= margin:
            y[i] = 0
    return y


def test_vectorised_margin_rule_matches_sem1_loop():
    rng = np.random.default_rng(42)
    proba = rng.dirichlet(np.ones(4), size=5000)
    y_pred = proba.argmax(axis=1)
    for margin in (0.0, 0.3, 0.45, 0.9):
        np.testing.assert_array_equal(apply_margin_rule(y_pred, proba, margin),
                                      _sem1_loop(y_pred, proba, margin))


def test_grid_is_row_major():
    rows = [("a.png", i, j, (i * 8 + j) % 4) for i in range(8) for j in range(8)]
    preds = pd.DataFrame(rows, columns=["image", "tile_i", "tile_j", "prediction"])
    grid = build_grid(preds, "Test")
    assert list(grid.columns[:2]) == ["ImageFileName", "TrainOrTest"]
    assert list(grid.columns[2:]) == list(GRID_COLUMNS)
    assert grid.loc[0, GRID_COLUMNS].tolist() == [k % 4 for k in range(64)]


def test_combine_grids_skips_missing(tmp_path):
    preds = pd.DataFrame([("a.png", 0, 0, 1)], columns=["image", "tile_i", "tile_j", "prediction"])
    build_grid(preds, "Train").to_csv(tmp_path / "grid_train.csv", index=False)
    combined = combine_grids([tmp_path / "grid_train.csv", tmp_path / "missing.csv"])
    assert len(combined) == 1 and combined.loc[0, "c01"] == 1


def test_overlay_is_written(tmp_path):
    from PIL import Image

    Image.new("RGB", (160, 120), (20, 120, 20)).save(tmp_path / "in.png")
    out = draw_prediction_overlay(tmp_path / "in.png", tmp_path / "out/marked.png",
                                  [1, 2, 3] + [0] * 61, font_size=10)
    with Image.open(out) as img:
        assert img.size == (160, 120)
        assert img.getpixel((5, 5))[1] > img.getpixel((5, 5))[0]  # ball cell tinted green
