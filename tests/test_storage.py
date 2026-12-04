"""Feature-table storage: CSV (baseline) and npy / float32 (HPC E1a / E1b). No pipeline run needed."""

import os

import numpy as np
import pandas as pd
import pytest

from cricket_detector.config import ConfigError, load_config
from cricket_detector.data import io
from cricket_detector.features.extractor import extract_dataset


def make_table(n_images=3, n_features=5, dtype="float64", labelled=False, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = n_images * 64
    df = pd.DataFrame(rng.random((rows, n_features)).astype(dtype),
                      columns=[f"x_f_{k}" for k in range(n_features)])
    df.insert(0, "image", np.repeat([f"img{i}.png" for i in range(n_images)], 64))
    df.insert(1, "tile_i", np.tile(np.repeat(np.arange(8), 8), n_images))
    df.insert(2, "tile_j", np.tile(np.tile(np.arange(8), 8), n_images))
    if labelled:
        df.insert(3, "y", rng.integers(0, 4, rows))
    return df


def values(df: pd.DataFrame) -> np.ndarray:
    return df.filter(like="x_f_").to_numpy()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_npy_round_trip_keeps_columns_values_and_dtype(tmp_path, dtype):
    df = make_table(dtype=dtype, labelled=True)
    written = io.write_features(df, tmp_path / "t.npy")
    assert (tmp_path / "t.npy").is_file() and (tmp_path / "t.meta.npz").is_file()
    assert written.bytes == io.feature_file_bytes(tmp_path / "t.npy") and not written.linked
    assert not list(tmp_path.glob(".*.tmp"))

    back = io.read_features(tmp_path / "t.npy")
    assert list(back.columns) == list(df.columns)
    assert back["x_f_0"].dtype == np.dtype(dtype)
    np.testing.assert_array_equal(values(back), values(df))
    for column in ("image", "tile_i", "tile_j", "y"):
        assert back[column].tolist() == df[column].tolist()


def test_npy_is_smaller_than_csv_and_float32_halves_it(tmp_path):
    io.write_features(make_table(n_features=200), tmp_path / "t.csv")
    io.write_features(make_table(n_features=200), tmp_path / "f64.npy")
    io.write_features(make_table(n_features=200, dtype="float32"), tmp_path / "f32.npy")
    size = {name: (tmp_path / name).stat().st_size for name in ("t.csv", "f64.npy", "f32.npy")}
    assert size["t.csv"] > 1.5 * size["f64.npy"]
    assert 0.49 < size["f32.npy"] / size["f64.npy"] < 0.51


def test_read_converts_to_the_requested_dtype(tmp_path):
    df = make_table()
    io.write_features(df, tmp_path / "t.npy")
    io.write_features(df, tmp_path / "t.csv")
    for name in ("t.npy", "t.csv"):
        back = io.read_features(tmp_path / name, "float32")
        assert back["x_f_0"].dtype == np.float32 and back["tile_i"].dtype.kind == "i"
        np.testing.assert_allclose(values(back), values(df), rtol=1e-6)
    assert io.read_features(tmp_path / "t.csv")["x_f_0"].dtype == np.float64


def test_labelled_matrix_is_hard_linked_when_the_rows_are_unchanged(tmp_path):
    features_file, labelled_file = tmp_path / "features_train.npy", tmp_path / "train_labeled.npy"
    features = make_table(dtype="float32")
    io.write_features(features, features_file)
    labelled = features.copy()
    labelled.insert(3, "y", 1)

    written = io.write_features(labelled, labelled_file, same_matrix_as=features_file)
    assert written.linked and os.path.samefile(features_file, labelled_file)
    back = io.read_features(labelled_file)
    assert list(back.columns) == list(labelled.columns) and (back["y"] == 1).all()

    # extracting again replaces the features file; the labelled table keeps the matrix it was built from
    io.write_features(make_table(dtype="float32", seed=1), features_file)
    assert not os.path.samefile(features_file, labelled_file)
    np.testing.assert_array_equal(values(io.read_features(labelled_file)), values(features))


def test_no_hard_link_when_rows_or_dtype_differ(tmp_path):
    source = tmp_path / "features_train.npy"
    features = make_table(dtype="float32")
    io.write_features(features, source)
    fewer = features.iloc[64:].reset_index(drop=True)  # one image dropped by the label step
    assert not io.write_features(fewer, tmp_path / "a.npy", same_matrix_as=source).linked
    assert len(io.read_features(tmp_path / "a.npy")) == len(fewer)
    wider = features.astype({c: "float64" for c in features.columns if c.startswith("x_")})
    assert not io.write_features(wider, tmp_path / "b.npy", same_matrix_as=source).linked
    assert not io.write_features(features, tmp_path / "c.npy", same_matrix_as=tmp_path / "none.npy").linked


def test_matrix_and_metadata_that_do_not_match_are_reported(tmp_path):
    io.write_features(make_table(n_images=2), tmp_path / "t.npy")
    np.save(tmp_path / "t.npy", np.zeros((5, 5)))
    with pytest.raises(io.FeatureFileError, match="do not belong together"):
        io.read_features(tmp_path / "t.npy")


def test_missing_or_unknown_files(tmp_path):
    for name in ("x.npy", "x.csv"):
        with pytest.raises(FileNotFoundError):
            io.read_features(tmp_path / name)
    with pytest.raises(ValueError, match="Unknown feature file format"):
        io.write_features(make_table(), tmp_path / "x.parquet")


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_npz_through_the_feature_api_keeps_values_and_dtype(tmp_path, dtype):
    df = make_table(dtype=dtype, labelled=True)
    written = io.write_features(df, tmp_path / "t.npz")
    assert not written.linked and written.bytes == (tmp_path / "t.npz").stat().st_size
    with np.load(tmp_path / "t.npz") as raw:  # float32 tables are one float32 block, not 5 columns
        assert raw["float_block"].dtype == np.dtype(dtype) and raw["float_block"].shape == (192, 5)
    back = io.read_features(tmp_path / "t.npz")
    pd.testing.assert_frame_equal(back, df)
    as32 = io.read_features(tmp_path / "t.npz", "float32")
    assert as32["x_f_0"].dtype == np.float32 and as32["y"].dtype.kind == "i"
    np.testing.assert_array_equal(values(as32), values(df).astype(np.float32))


def test_npz_keeps_float32_columns_of_a_mixed_table(tmp_path):
    df = make_table()
    df["x_f_1"] = df["x_f_1"].astype(np.float32)
    pd.testing.assert_frame_equal(io.read_features(io.write_features(df, tmp_path / "m.npz").path), df)


def test_config_resolves_the_table_format_and_rejects_two_binary_formats(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("paths: {root: .}\n", encoding="utf-8")
    for overrides, fmt in (([], "csv"), (["features.storage=npz"], "npz"),
                           (["storage.format=npy"], "npy"),
                           (["features.storage=npz", "storage.dtype=float32"], "npz")):
        config = load_config(cfg, overrides)
        assert config.table_format == fmt
        assert config.features_file("train").name == f"features_train.{fmt}"
    with pytest.raises(ConfigError, match="not both"):
        load_config(cfg, ["features.storage=npz", "storage.format=npy"])


def test_config_picks_the_file_names_and_rejects_bad_values(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("paths: {root: .}\n", encoding="utf-8")
    baseline = load_config(cfg)
    assert (baseline.storage.format, baseline.storage.dtype) == ("csv", "float64")
    assert baseline.features_file("train").name == "features_train.csv"
    npy = load_config(cfg, ["storage.format=npy", "storage.dtype=float32"])
    assert npy.features_file("test").name == "features_test.npy"
    assert npy.labelled_train_file.name == "train_labeled.npy"
    with pytest.raises(ConfigError, match="storage.format"):
        load_config(cfg, ["storage.format=parquet"])
    with pytest.raises(ConfigError, match="storage.dtype"):
        load_config(cfg, ["storage.dtype=float16"])


def test_extraction_fills_one_matrix_of_the_requested_dtype(synthetic_project):
    images = sorted((synthetic_project / "data/raw/test").glob("*.png"))
    broken = synthetic_project / "broken.png"
    broken.write_bytes(b"not an image")

    table, report = extract_dataset([images[0], broken, images[1]], progress_every=0)
    assert report.failed_images == ["broken.png"] and len(table) == 128
    assert list(table.columns[:3]) == ["image", "tile_i", "tile_j"]
    assert table["image"].tolist() == [images[0].name] * 64 + [images[1].name] * 64
    assert table["x_hog_0"].dtype == np.float64

    single, _ = extract_dataset([images[1]], progress_every=0, dtype="float32")
    assert single["x_hog_0"].dtype == np.float32
    np.testing.assert_allclose(single.iloc[:, 3:].to_numpy(), table.iloc[64:, 3:].to_numpy(),
                               rtol=1e-6, atol=1e-7)  # the second image landed after the skipped one
