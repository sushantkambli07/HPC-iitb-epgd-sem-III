"""C++/OpenMP feature backend: same features as the Python baseline.

Skipped when the library has not been built (cpp/build.bat or cpp/build.sh).
"""

from __future__ import annotations

import numpy as np
import pytest

from cricket_detector.constants import GRID_SIZE
from cricket_detector.features import cpp_backend
from cricket_detector.features.descriptors import DESCRIPTOR_SIZES, N_FEATURES, tile_feature_vector
from cricket_detector.features.extractor import extract_image_features
from cricket_detector.features.tiling import iter_tiles, load_rgb, preprocess

from .conftest import draw_synthetic_image

try:
    cpp_backend.load_library()
except cpp_backend.CppBackendError:
    pytest.skip("C++ feature library not built", allow_module_level=True)

# OpenCV's filter2D uses a DFT for 21x21 kernels (~3e-9 relative round-off).
RTOL = {"gabor": 1e-8}


def _python_features(rgb, gray):
    out = np.empty((GRID_SIZE * GRID_SIZE, N_FEATURES))
    for i, j, tg, tr in iter_tiles(rgb, gray):
        out[i * GRID_SIZE + j] = tile_feature_vector(tg, tr)
    return out


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "img.png"
    draw_synthetic_image(path, seed=7)
    return path


def test_core_width_matches_contract():
    assert cpp_backend.load_library().cf_core_width() == cpp_backend.CORE_WIDTH == 3276


def test_cpp_matches_python_per_descriptor(image):
    rgb, gray = preprocess(load_rgb(image))
    ref = _python_features(rgb, gray)
    got = cpp_backend.features_from_arrays(rgb, gray)
    start = 0
    for name, size in DESCRIPTOR_SIZES.items():
        np.testing.assert_allclose(got[:, start:start + size], ref[:, start:start + size],
                                   rtol=RTOL.get(name, 1e-9), atol=1e-11, err_msg=name)
        start += size


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_result_independent_of_thread_count(image, threads):
    rgb, gray = preprocess(load_rgb(image))
    one = cpp_backend.features_from_arrays(rgb, gray, n_threads=1)
    many = cpp_backend.features_from_arrays(rgb, gray, n_threads=threads)
    np.testing.assert_array_equal(one, many)


def test_drop_in_replacement_shape(image):
    got = cpp_backend.extract_image_features_cpp(image)
    assert got.shape == extract_image_features(image).shape == (64, N_FEATURES)
    assert np.isfinite(got).all()


def test_thread_count_resolves_for_any_machine():
    available = cpp_backend.load_library().cf_max_threads()
    assert cpp_backend.resolve_threads(3) == 3
    assert cpp_backend.resolve_threads(0) == available
    assert cpp_backend.resolve_threads(-2) == max(1, available - 2)
    assert cpp_backend.resolve_threads(-1000) == 1  # never below one thread


def test_library_version_is_parsed_and_current():
    assert cpp_backend._parse_version("cricket_features 1.1.0") == (1, 1, 0)
    assert cpp_backend._parse_version("cricket_features 1.0.0") < cpp_backend.MIN_LIBRARY_VERSION
    assert cpp_backend._parse_version("garbage") == (0, 0, 0)
    built = cpp_backend._parse_version(cpp_backend.library_info()["version"])
    assert built >= cpp_backend.MIN_LIBRARY_VERSION, "rebuild with cpp/build.bat"
