"""Domain constants shared by every stage.

These values form the *data contract* between stages (feature extraction,
labelling, training, inference). Changing them invalidates existing feature
files and trained model bundles.
"""

from __future__ import annotations

#: Class id -> human readable name. 0 means "no object" in the tile.
CLASS_NAMES: dict[int, str] = {0: "Background", 1: "Ball", 2: "Bat", 3: "Stump"}

#: Annotation tag (as written by the tagging GUI) -> class id.
TAG_TO_CLASS: dict[str, int] = {"Ball": 1, "Bat": 2, "Stump": 3}

#: Every image is split into GRID_SIZE x GRID_SIZE tiles.
GRID_SIZE: int = 8
TILES_PER_IMAGE: int = GRID_SIZE * GRID_SIZE

#: Output shape passed to ``skimage.transform.resize`` -> (rows, cols).
#: Kept identical to Sem-1 so features stay comparable (tile = 100 x 75 px).
RESIZE_SHAPE: tuple[int, int] = (800, 600)

#: Identifier columns present in every feature table.
METADATA_COLUMNS: tuple[str, str, str] = ("image", "tile_i", "tile_j")

#: Target column added by the ``label`` stage.
LABEL_COLUMN: str = "y"

#: Columns of the submission grid file (row-major order, c01 = top-left tile).
GRID_COLUMNS: tuple[str, ...] = tuple(f"c{i:02d}" for i in range(1, TILES_PER_IMAGE + 1))
GRID_ID_COLUMNS: tuple[str, str] = ("ImageFileName", "TrainOrTest")

#: Version tag of the feature definition stored inside model bundles.
FEATURE_SPEC_VERSION: str = "sem1-v1"

#: Default image file extensions accepted by the pipeline.
DEFAULT_IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")

#: Split names understood by the CLI and the human label used in the grid CSV.
SPLITS: dict[str, str] = {"train": "Train", "test": "Test"}

#: Storage formats of the large tables (features.storage) and their file suffix.
#: csv = Sem-1 baseline; npz = binary NumPy zip (HPC improvement E1b).
TABLE_SUFFIXES: dict[str, str] = {"csv": ".csv", "npz": ".npz"}
