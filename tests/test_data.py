import numpy as np
import pandas as pd
import pytest

from cricket_detector.data.annotations import (
    AnnotationError,
    load_annotations,
    read_annotation_file,
)
from cricket_detector.data.labeling import LabelingError, attach_labels

from .conftest import OBJECT_LAYOUT, write_annotations


def test_read_annotation_file_parses_tags(tmp_path):
    path = tmp_path / "a.csv"
    write_annotations(path, ["x.png", "y.png"])
    images, cells = read_annotation_file(path)
    assert images == ["x.png", "y.png"]
    assert len(cells) == 2 * len(OBJECT_LAYOUT)
    assert ("x.png", 1, 1, 1) in cells and ("y.png", 7, 1, 3) in cells


def test_image_without_tags_counts_as_annotated(tmp_path):
    write_annotations(tmp_path / "a.csv", ["empty.png"], layout={})
    ann = load_annotations(tmp_path)
    assert ann.images == ("empty.png",)
    assert ann.labels.empty


def test_duplicate_image_across_files_is_rejected(tmp_path):
    write_annotations(tmp_path / "a.csv", ["x.png"])
    write_annotations(tmp_path / "b.csv", ["x.png"])
    with pytest.raises(AnnotationError, match="annotated twice"):
        load_annotations(tmp_path)


def test_unknown_tag_is_rejected(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("imagename,cell_0_row,cell_0_column,cell_0_object_tag\nx.png,0,0,Helmet\n")
    with pytest.raises(AnnotationError, match="unknown tag"):
        read_annotation_file(path)


def test_out_of_grid_cell_is_rejected(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("imagename,cell_0_row,cell_0_column,cell_0_object_tag\nx.png,8,0,Ball\n")
    with pytest.raises(AnnotationError, match="outside"):
        read_annotation_file(path)


def _features(images):
    rows = [(img, i, j, float(i + j)) for img in images for i in range(8) for j in range(8)]
    return pd.DataFrame(rows, columns=["image", "tile_i", "tile_j", "x_f_0"])


def test_attach_labels_sets_classes_and_background(tmp_path):
    write_annotations(tmp_path / "a.csv", ["x.png"])
    labelled = attach_labels(_features(["x.png"]), load_annotations(tmp_path))
    assert list(labelled.columns[:4]) == ["image", "tile_i", "tile_j", "y"]
    lookup = labelled.set_index(["tile_i", "tile_j"])["y"]
    for (r, c), cls in OBJECT_LAYOUT.items():
        assert lookup[(r, c)] == cls
    assert (labelled["y"] == 0).sum() == 64 - len(OBJECT_LAYOUT)


def test_attach_labels_drops_unannotated_images(tmp_path):
    write_annotations(tmp_path / "a.csv", ["x.png"])
    labelled = attach_labels(_features(["x.png", "other.png"]), load_annotations(tmp_path))
    assert set(labelled["image"]) == {"x.png"}


def test_attach_labels_rejects_duplicate_tiles(tmp_path):
    write_annotations(tmp_path / "a.csv", ["x.png"])
    features = pd.concat([_features(["x.png"])] * 2)
    with pytest.raises(LabelingError, match="Duplicate"):
        attach_labels(features, load_annotations(tmp_path))


def test_labels_are_int64(tmp_path):
    write_annotations(tmp_path / "a.csv", ["x.png"])
    labelled = attach_labels(_features(["x.png"]), load_annotations(tmp_path))
    assert labelled["y"].dtype == np.int64
