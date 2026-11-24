"""Prefetching and the per-image feature cache in extract_dataset."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from cricket_detector.cli import main
from cricket_detector.constants import TILES_PER_IMAGE
from cricket_detector.features.cache import FeatureCache, cache_tag_info
from cricket_detector.features.descriptors import N_FEATURES
from cricket_detector.features.extractor import extract_dataset, extract_image_features

from .conftest import draw_synthetic_image


def fake_compute(rgb, gray):
    """Cheap stand-in for the descriptors: depends on the pixels, so order errors show."""
    return np.full((TILES_PER_IMAGE, N_FEATURES), float(gray.mean()) + float(rgb[0, 0, 0]))


def no_compute(rgb, gray):
    raise AssertionError("compute must not run on a cache hit")


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / "imgs"
    folder.mkdir()
    paths = []
    for i in range(6):
        path = folder / f"img{i}.png"
        draw_synthetic_image(path, seed=i)
        paths.append(path)
    (folder / "broken.png").write_bytes(b"not a png")
    paths.insert(3, folder / "broken.png")
    return paths


@pytest.mark.parametrize("prefetch", [1, 2, 4, 16])
def test_prefetch_gives_the_serial_result(images, prefetch):
    serial, serial_report = extract_dataset(images, compute=fake_compute)
    ahead, ahead_report = extract_dataset(images, compute=fake_compute, prefetch=prefetch)
    pd.testing.assert_frame_equal(ahead, serial, check_exact=True)
    assert ahead_report.failed_images == serial_report.failed_images == ["broken.png"]
    assert ahead_report.n_images_ok == 6


def test_cache_hits_on_second_run_and_skips_compute(images, tmp_path):
    cache = FeatureCache(tmp_path / "cache", cache_tag_info("test"))
    first, r1 = extract_dataset(images, compute=fake_compute, cache=cache)
    assert (r1.cache_hits, r1.cache_misses, len(cache)) == (0, 6, 6)

    second, r2 = extract_dataset(images, compute=no_compute, cache=cache, prefetch=2)
    assert (r2.cache_hits, r2.cache_misses) == (6, 0)
    pd.testing.assert_frame_equal(second, first, check_exact=True)
    assert r2.failed_images == ["broken.png"]


def test_cache_is_keyed_by_content_not_name(images, tmp_path):
    cache = FeatureCache(tmp_path / "cache", cache_tag_info("test"))
    extract_dataset(images[:1], compute=fake_compute, cache=cache)

    renamed = tmp_path / "renamed.png"
    shutil.copy(images[0], renamed)
    _, report = extract_dataset([renamed], compute=no_compute, cache=cache)
    assert report.cache_hits == 1

    draw_synthetic_image(renamed, seed=99)  # same name, different pixels
    _, report = extract_dataset([renamed], compute=fake_compute, cache=cache)
    assert (report.cache_hits, report.cache_misses) == (0, 1)


def test_unreadable_cache_entry_is_recomputed(images, tmp_path):
    cache = FeatureCache(tmp_path / "cache", cache_tag_info("test"))
    first, _ = extract_dataset(images[:1], compute=fake_compute, cache=cache)
    entry = next(cache.directory.glob("*/*.npy"))
    entry.write_bytes(b"garbage")
    again, report = extract_dataset(images[:1], compute=fake_compute, cache=cache)
    assert report.cache_misses == 1
    pd.testing.assert_frame_equal(again, first, check_exact=True)
    assert np.load(entry).shape == (TILES_PER_IMAGE, N_FEATURES)  # repaired


def test_backend_and_versions_get_separate_cache_folders(tmp_path):
    py = FeatureCache(tmp_path, cache_tag_info("python"))
    cpp = FeatureCache(tmp_path, cache_tag_info("cpp", "cricket_features 1.1.0"))
    cpp_old = FeatureCache(tmp_path, cache_tag_info("cpp", "cricket_features 1.0.0"))
    assert len({py.directory, cpp.directory, cpp_old.directory}) == 3
    assert json.loads((cpp.directory / "meta.json").read_text())["library"] == "cricket_features 1.1.0"


def test_cached_real_features_are_bit_identical(images, tmp_path):
    cache = FeatureCache(tmp_path / "cache", cache_tag_info("python"))
    extract_dataset(images[:1], cache=cache)
    table, report = extract_dataset(images[:1], compute=no_compute, cache=cache)
    assert report.cache_hits == 1
    np.testing.assert_array_equal(table.iloc[:, 3:].to_numpy(), extract_image_features(images[0]))


@pytest.mark.slow
def test_cli_extract_with_cache_and_prefetch(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    opts = ["-o", "features.cache=true", "-o", "features.prefetch=2"]
    assert main(["extract", "-c", cfg, *opts]) == 0
    first = pd.read_csv(synthetic_project / "data/processed/features_train.csv")
    assert main(["extract", "-c", cfg, *opts]) == 0
    second = pd.read_csv(synthetic_project / "data/processed/features_train.csv")
    pd.testing.assert_frame_equal(second, first, check_exact=True)

    runs = sorted((synthetic_project / "results/runs").glob("*/run.json"))
    stages = {s["name"]: s for s in json.loads(runs[-1].read_text())["stages"]}
    n_train = stages["extract.train"]["n_images"]
    assert (stages["extract.train"]["cache_hits"], stages["extract.train"]["cache_misses"]) == (n_train, 0)
    assert (synthetic_project / "data/cache/features").is_dir()
