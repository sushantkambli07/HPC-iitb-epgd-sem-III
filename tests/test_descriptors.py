import numpy as np

from cricket_detector.constants import RESIZE_SHAPE, TILES_PER_IMAGE
from cricket_detector.features import extract_image_features
from cricket_detector.features.descriptors import (
    DESCRIPTOR_SIZES,
    DESCRIPTORS,
    N_FEATURES,
    feature_columns,
    tile_feature_vector,
)
from cricket_detector.features.tiling import iter_tiles, preprocess

from .conftest import draw_synthetic_image


def _tile():
    rng = np.random.default_rng(0)
    rgb = rng.random((RESIZE_SHAPE[0] // 8, RESIZE_SHAPE[1] // 8, 3))
    gray = rgb.mean(axis=2)
    return gray, rgb


def test_feature_contract_size_and_names():
    assert N_FEATURES == 3290
    cols = feature_columns()
    assert len(cols) == N_FEATURES == len(set(cols))
    assert cols[0] == "x_hog_0" and cols[-1] == "x_gabor_15"
    assert list(DESCRIPTORS) == list(DESCRIPTOR_SIZES)


def test_each_descriptor_has_documented_length():
    gray, rgb = _tile()
    for name, fn in DESCRIPTORS.items():
        assert fn(gray, rgb).shape == (DESCRIPTOR_SIZES[name],), name


def test_tile_vector_is_finite_and_deterministic():
    gray, rgb = _tile()
    a, b = tile_feature_vector(gray, rgb), tile_feature_vector(gray, rgb)
    assert a.shape == (N_FEATURES,) and np.isfinite(a).all()
    np.testing.assert_array_equal(a, b)


def test_tiling_is_row_major_8x8():
    rgb, gray = preprocess(np.zeros((300, 400, 3), dtype=np.uint8))
    tiles = list(iter_tiles(rgb, gray))
    assert len(tiles) == TILES_PER_IMAGE
    assert [(i, j) for i, j, *_ in tiles[:9]] == [(0, j) for j in range(8)] + [(1, 0)]
    assert tiles[0][2].shape == (100, 75)


def test_extract_image_features_shape(tmp_path):
    path = tmp_path / "a.png"
    draw_synthetic_image(path, seed=1)
    features = extract_image_features(path)
    assert features.shape == (TILES_PER_IMAGE, N_FEATURES)
    assert features.dtype == np.float64


def test_rgba_and_grayscale_inputs_are_normalised(tmp_path):
    from PIL import Image

    Image.new("RGBA", (80, 60), (10, 200, 30, 255)).save(tmp_path / "rgba.png")
    Image.new("L", (80, 60), 128).save(tmp_path / "gray.png")
    for name in ("rgba.png", "gray.png"):
        assert extract_image_features(tmp_path / name).shape == (64, N_FEATURES)
