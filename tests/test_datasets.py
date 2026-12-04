"""--default / --augmented / --img: dataset selection, sizes, output folders, derived labels."""

import argparse
import json
import shutil
from pathlib import Path

import pytest

from cricket_detector.cli import main
from cricket_detector.config import ConfigError, load_config
from cricket_detector.constants import GRID_SIZE
from cricket_detector.data.annotations import load_annotations
from cricket_detector.data.augmentation import variant_name
from cricket_detector.datasets import (
    apply_dataset,
    dataset_args_from_tokens,
    parse_img,
    split_images,
)

from .conftest import OBJECT_LAYOUT


@pytest.mark.parametrize("total, n_train, n_test, expected", [
    (500, 2282, 576, (399, 101)),    # the augmented set, 80 : 20
    (25, 2282, 576, (20, 5)),
    (100, 326, 64, (84, 16)),        # the default set
    (2, 2282, 576, (1, 1)),          # never an empty split
    (2858, 2282, 576, (2282, 576)),  # everything
    (9999, 326, 64, (326, 64)),
])
def test_split_images_keeps_the_dataset_ratio(total, n_train, n_test, expected):
    train, test = split_images(total, n_train, n_test)
    assert (train, test) == expected
    assert train + test == min(total, n_train + n_test)


def test_parse_img():
    assert parse_img("all") == "all" and parse_img("ALL") == "all"
    assert parse_img("500") == 500
    for bad in ("1", "0", "-3", "abc", "5.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_img(bad)


def test_dataset_args_from_tokens():
    assert dataset_args_from_tokens(["run-all", "--augmented", "--img", "500"]) == ("augmented", 500)
    assert dataset_args_from_tokens(["train", "--default", "--img=all"]) == ("default", "all")
    assert dataset_args_from_tokens(["train"]) == (None, None)


@pytest.fixture
def augmented_project(synthetic_project: Path) -> Path:
    """Adds data/raw/augmented with an original + a flipped copy of 4 train and 2 test images."""
    src_train, src_test = synthetic_project / "data/raw/train", synthetic_project / "data/raw/test"
    aug_train = synthetic_project / "data/raw/augmented/train"
    aug_test = synthetic_project / "data/raw/augmented/test"
    aug_train.mkdir(parents=True)
    aug_test.mkdir(parents=True)
    for name in ("img000.png", "img001.png", "img002.png", "img003.png"):
        for variant in ("orig", "hflip"):
            shutil.copy(src_train / name, aug_train / variant_name(name, variant))
    for name in ("test000.png", "test001.png"):
        for variant in ("orig", "hflip"):
            shutil.copy(src_test / name, aug_test / variant_name(name, variant))
    return synthetic_project


def _config(project: Path):
    return load_config(project / "configs/test.yaml")


def test_no_flags_keeps_the_config_and_describes_it(synthetic_project):
    config = _config(synthetic_project)
    before = (config.paths.train_images, config.paths.results)
    info = apply_dataset(config)
    assert (config.paths.train_images, config.paths.results) == before
    assert info["name"] == "default" and info["img"] == "all"
    assert (info["n_train"], info["n_test"]) == (12, 3)        # unlabelled.png is not counted
    assert info["selected_by"] == "config" and info["output_suffix"] is None


def test_default_full_size_uses_the_baseline_folders(synthetic_project):
    config = _config(synthetic_project)
    results = config.paths.results
    info = apply_dataset(config, "default", "all")
    assert config.paths.results == results and info["output_suffix"] is None
    assert config.data.train_subset is None and config.data.test_subset is None


def test_default_subset_gets_its_own_folders(synthetic_project):
    config = _config(synthetic_project)
    results = config.paths.results
    info = apply_dataset(config, "default", 10)
    assert (config.data.train_subset, config.data.test_subset) == (8, 2)   # 12 : 3 ratio
    assert info["tag"] == "default_10"
    assert config.paths.results == results / "default_10"
    assert config.paths.processed.name == "default_10" and config.paths.artifacts.name == "default_10"


def test_augmented_derives_labels_and_mirrors_flipped_tiles(augmented_project):
    config = _config(augmented_project)
    info = apply_dataset(config, "augmented")
    assert config.paths.train_images == augmented_project / "data/raw/augmented/train"
    assert (info["n_train"], info["n_test"]) == (8, 4)
    assert info["tag"] == "augmented_all"
    assert config.paths.results.name == "augmented_all"

    labels = load_annotations(config.paths.annotations)
    assert labels.n_images == 8
    cells: dict[str, set] = {}
    for row in labels.labels.itertuples(index=False):
        cells.setdefault(row.image, set()).add((row.tile_i, row.tile_j, row.label))
    original = {(r, c, cls) for (r, c), cls in OBJECT_LAYOUT.items()}
    assert cells["img000.png"] == original
    assert cells["img000_hflip.png"] == {(r, GRID_SIZE - 1 - c, cls) for r, c, cls in original}


def test_augmented_labels_are_rebuilt_only_when_needed(augmented_project):
    apply_dataset(_config(augmented_project), "augmented")
    csv_path = augmented_project / "data/raw/augmented/annotations/augmented.csv"
    stamp = csv_path.stat().st_mtime_ns
    apply_dataset(_config(augmented_project), "augmented")
    assert csv_path.stat().st_mtime_ns == stamp                  # unchanged content: not rewritten
    shutil.copy(augmented_project / "data/raw/train/img004.png",
                augmented_project / "data/raw/augmented/train/img004.png")
    info = apply_dataset(_config(augmented_project), "augmented")
    assert info["n_train"] == 9                                  # new file picked up


def test_augmented_without_images_is_a_config_error(synthetic_project):
    with pytest.raises(ConfigError, match="augmented"):
        apply_dataset(_config(synthetic_project), "augmented", 6)


def test_info_command_shows_the_selection(augmented_project, capsys):
    cfg = str(augmented_project / "configs/test.yaml")
    assert main(["info", "-c", cfg, "--augmented", "--img", "6"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["dataset"]["name"] == "augmented"
    assert (shown["dataset"]["n_train"], shown["dataset"]["n_test"]) == (4, 2)   # 8 : 4 ratio
    assert shown["outputs"]["results"].endswith("augmented_6")


def test_every_cli_run_is_recorded_with_dataset_and_profiler(augmented_project, monkeypatch):
    """A failing `train` (no features yet) still writes run.json, summary.md and final/RESULTS.md."""
    monkeypatch.delenv("CRICKET_PROFILER", raising=False)
    cfg = str(augmented_project / "configs/test.yaml")
    assert main(["train", "-c", cfg, "--augmented", "--img", "6", "--profiler", "vtune"]) == 1

    run_json = next((augmented_project / "results/augmented_6/runs").glob("*/run.json"))
    record = json.loads(run_json.read_text(encoding="utf-8"))
    assert record["status"] == "failed" and record["profiler"] == "vtune"
    assert record["dataset"]["tag"] == "augmented_6" and record["cli"].endswith("--profiler vtune")
    assert (run_json.parent / "summary.md").is_file()
    report = (augmented_project / "final/RESULTS.md").read_text(encoding="utf-8")
    assert record["run_id"] in report and "| **vtune** |" in report


def test_default_and_augmented_are_mutually_exclusive(synthetic_project):
    cfg = str(synthetic_project / "configs/test.yaml")
    with pytest.raises(SystemExit):
        main(["info", "-c", cfg, "--default", "--augmented"])
