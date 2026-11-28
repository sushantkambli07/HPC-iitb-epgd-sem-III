from pathlib import Path

import pytest

from cricket_detector.config import ConfigError, load_config

REPO = Path(__file__).resolve().parents[1]


def test_default_config_loads_with_sem1_values():
    cfg = load_config(REPO / "configs/default.yaml")
    fs = cfg.training.feature_selection
    assert (fs.method, fs.n_features, fs.univariate_k, fs.rfe_step) == ("hybrid", 250, 500, 20)
    assert fs.rfe_n_jobs is None
    assert cfg.training.models.svc.C == 10.0 and cfg.training.models.svc.gamma == "scale"
    assert cfg.inference.min_confidence_margin == 0.45
    assert cfg.paths.root == REPO
    assert cfg.paths.train_images == REPO / "data/raw/train"


def test_extends_and_overrides():
    cfg = load_config(REPO / "configs/smoke.yaml",
                      ["training.cv_n_jobs=2", "training.models.svc.gamma=0.01"])
    assert cfg.data.train_subset == 225
    assert cfg.data.test_subset == 56
    assert cfg.paths.train_images == REPO / "data/raw/augmented/train"
    assert cfg.training.feature_selection.n_features == 80
    assert cfg.training.feature_selection.rfe_step == 20  # inherited
    assert cfg.training.cv_n_jobs == 2
    assert cfg.training.models.svc.gamma == 0.01
    assert cfg.overrides == ("training.cv_n_jobs=2", "training.models.svc.gamma=0.01")


@pytest.mark.parametrize("override, message", [
    ("training.unknown=1", "Unknown key"),
    ("training.cv_folds=abc", "expected int"),
    ("training.cv_n_jobs=0", "must not be 0"),
    ("training.test_size=1.5", "test_size"),
    ("features.storage=parquet", "features.storage must be csv|npz"),
    ("features.prefetch=-1", "features.prefetch must be >= 0"),
    ("no_equals_sign", "key.path=value"),
])
def test_invalid_overrides_are_rejected(override, message):
    with pytest.raises(ConfigError, match=message):
        load_config(REPO / "configs/default.yaml", [override])


def test_to_dict_is_json_friendly():
    import json

    json.dumps(load_config(REPO / "configs/default.yaml").to_dict())


def test_storage_format_selects_table_suffix():
    csv = load_config(REPO / "configs/default.yaml")
    npz = load_config(REPO / "configs/default.yaml", ["features.storage=npz"])
    assert csv.features.storage == "csv"  # Sem-1 baseline stays the default
    assert csv.features_file("train").name == "features_train.csv"
    assert npz.features_file("test").name == "features_test.npz"
    assert npz.labelled_train_file.name == "train_labeled.npz"


def test_prefetch_and_cache_are_off_by_default():
    cfg = load_config(REPO / "configs/default.yaml")
    assert cfg.features.prefetch == 0 and cfg.features.cache is False
    assert cfg.paths.cache == REPO / "data/cache"


@pytest.mark.parametrize("name, train_subset, test_subset, images", [
    ("optimised", None, None, "data/raw/train"),
    ("augmented_optimised", None, None, "data/raw/augmented/train"),
    ("smoke_optimised", 225, 56, "data/raw/augmented/train"),
])
def test_optimised_presets_load(name, train_subset, test_subset, images):
    cfg = load_config(REPO / f"configs/experiments/{name}.yaml")
    assert cfg.paths.root == REPO and cfg.paths.train_images == REPO / images
    assert (cfg.features.backend, cfg.features.storage, cfg.features.prefetch) == ("cpp", "npz", 2)
    assert cfg.features.n_threads == -2  # all logical CPUs but 2, portable across laptops
    assert cfg.features.cache is False  # benchmarks must measure real compute
    assert cfg.training.feature_selection.rfe_n_jobs == -1
    assert (cfg.data.train_subset, cfg.data.test_subset) == (train_subset, test_subset)
    # model settings are inherited unchanged from the baseline files
    assert cfg.training.feature_selection.n_features == (80 if train_subset else 250)
