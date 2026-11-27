"""Table storage: CSV baseline vs binary .npz (E1b)."""

import numpy as np
import pandas as pd
import pytest

from cricket_detector.data.io import read_table, write_table


def _feature_like_table(n_rows: int = 128, n_float: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    meta = pd.DataFrame({
        "image": [f"image{3000 + i // 64}.png" for i in range(n_rows)],
        "tile_i": np.arange(n_rows) // 8 % 8,
        "tile_j": np.arange(n_rows) % 8,
        "y": rng.integers(0, 4, n_rows),
    })
    values = rng.standard_normal((n_rows, n_float)) * 10.0 ** rng.integers(-12, 6, n_float)
    floats = pd.DataFrame(values, columns=[f"x_hog_{k}" for k in range(n_float)])
    return pd.concat([meta, floats], axis=1)


def test_npz_round_trip_is_bit_exact(tmp_path):
    table = _feature_like_table()
    back = read_table(write_table(table, tmp_path / "features_train.npz"))
    pd.testing.assert_frame_equal(back, table, check_exact=True)


def test_npz_matches_csv_dtypes_and_columns(tmp_path):
    table = _feature_like_table()
    from_csv = read_table(write_table(table, tmp_path / "t.csv"))
    from_npz = read_table(write_table(table, tmp_path / "t.npz"))
    assert list(from_npz.columns) == list(from_csv.columns)
    assert from_npz.dtypes.to_dict() == from_csv.dtypes.to_dict()
    # CSV text may differ in the last ulp; npz is exact, so they agree to rounding
    np.testing.assert_allclose(from_npz.iloc[:, 4:], from_csv.iloc[:, 4:], rtol=1e-15, atol=0)


def test_npz_keeps_column_order_when_floats_are_not_last(tmp_path):
    table = pd.DataFrame({"a": [0.5, 1.5], "name": ["p", "q"], "b": [2.5, 3.5], "k": [1, 2]})
    back = read_table(write_table(table, tmp_path / "mixed.npz"))
    pd.testing.assert_frame_equal(back, table, check_exact=True)


def test_npz_is_smaller_than_csv_and_leaves_no_temp_file(tmp_path):
    table = _feature_like_table(n_rows=256, n_float=200)
    csv_path = write_table(table, tmp_path / "t.csv")
    npz_path = write_table(table, tmp_path / "t.npz")
    assert npz_path.stat().st_size < csv_path.stat().st_size
    assert sorted(p.name for p in tmp_path.iterdir()) == ["t.csv", "t.npz"]


def test_npz_rejects_missing_strings(tmp_path):
    table = pd.DataFrame({"image": ["a.png", None], "x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="missing values"):
        write_table(table, tmp_path / "bad.npz")
    assert not any(tmp_path.iterdir())


def test_read_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path / "nope.npz")
