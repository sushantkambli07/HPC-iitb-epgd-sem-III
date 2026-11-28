"""Typed application configuration.

Configuration is read from YAML (``configs/default.yaml``) into frozen-shape
dataclasses. Features:

* ``extends: other.yaml`` - inherit from another file and override keys.
* Dotted overrides from the CLI: ``-o training.cv_n_jobs=1`` (values parsed as YAML).
* Unknown keys and wrong types are rejected with a clear error.
* All relative paths are resolved against ``paths.root``, which itself is
  relative to the directory of the top-level config file. Commands therefore
  behave the same from any working directory.
"""

from __future__ import annotations

import copy
import dataclasses
import types
import typing
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cricket_detector.constants import DEFAULT_IMAGE_EXTENSIONS, SPLITS


class ConfigError(ValueError):
    """Raised for invalid configuration files or overrides."""


# --------------------------------------------------------------------------- sections
@dataclass
class PathsConfig:
    root: Path = Path("..")
    train_images: Path = Path("data/raw/train")
    test_images: Path = Path("data/raw/test")
    annotations: Path = Path("data/annotations")
    manifest: Path = Path("data/manifest.json")
    processed: Path = Path("data/processed")
    artifacts: Path = Path("artifacts")
    results: Path = Path("results")

    def resolved(self, base: Path) -> PathsConfig:
        root = self.root if self.root.is_absolute() else (base / self.root)
        root = root.resolve()

        def _abs(p: Path) -> Path:
            return p if p.is_absolute() else (root / p).resolve()

        values = {f.name: _abs(getattr(self, f.name)) for f in dataclasses.fields(self)}
        values["root"] = root
        return PathsConfig(**values)


@dataclass
class DataConfig:
    image_extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS
    train_subset: int | None = None  # use only the first N labelled images (smoke / scaling)
    test_subset: int | None = None


@dataclass
class FeatureSelectionConfig:
    method: str = "hybrid"  # hybrid | univariate | rfe | none
    n_features: int = 250
    univariate_k: int = 500
    rfe_step: int = 20
    rfe_estimators: int = 50
    rfe_n_jobs: int | None = None  # Sem-1: unset -> single core (HPC knob, E3a)


@dataclass
class SamplingConfig:
    strategy: str = "borderline_smote"  # borderline_smote | smote | none
    borderline_kind: str = "borderline-2"


@dataclass
class RandomForestConfig:
    enabled: bool = True
    n_estimators: int = 200
    max_depth: int | None = 20
    min_samples_split: int = 10
    min_samples_leaf: int = 4
    class_weight: str | None = "balanced"
    n_jobs: int | None = -1  # HPC knob (E3/E4)


@dataclass
class SVCConfig:
    enabled: bool = True
    kernel: str = "rbf"
    C: float = 10.0
    gamma: str | float = "scale"
    probability: bool = True
    class_weight: str | None = "balanced"
    cache_size: float = 200.0  # MB, sklearn default (HPC knob, E3b)


@dataclass
class ModelsConfig:
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    svc: SVCConfig = field(default_factory=SVCConfig)


@dataclass
class TrainingConfig:
    test_size: float = 0.2
    cv_folds: int = 5
    cv_scoring: str = "f1_weighted"
    cv_n_jobs: int | None = -1  # HPC knob (P7: nested parallelism study)
    use_pca: bool = True
    pca_variance: float = 0.95
    # [HPC P5] Baseline (true): every CV fold of SVC(probability=True) also runs libsvm's
    # internal 5-fold Platt calibration, although CV only calls predict(). false = CV
    # fits use probability=False; the final model keeps probability=True.
    cv_svc_calibration: bool = True
    # [HPC P6] false = one cross_val_score per model, one after the other (baseline).
    # true = one flat task list of (model x fold) fits in a single pool (OpenMP sections).
    cv_flat: bool = False
    # [HPC P5b] false = refit every candidate model on the full split (baseline).
    # true = refit only the CV winner; the losers' final fits were never used.
    refit_only_best: bool = False
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)


@dataclass
class InferenceConfig:
    apply_margin_rule: bool = True
    min_confidence_margin: float = 0.45  # top1 - top2 <= margin -> Background (Sem-1 rule)
    # [HPC I1] offline batch inference = shard + parallel tasks. 1 = serial (baseline).
    # -1 = one thread per logical CPU. libsvm releases the GIL, so threads share one model.
    n_jobs: int | None = 1
    block_size: int = 4096  # tiles per task (granularity of the shards)


@dataclass
class ExecutionConfig:
    """[HPC P1/P2/P3/S5, M1/M2] How feature extraction is executed."""

    backend: str = "serial"  # serial (baseline) | process (P1) | mpi (M1)
    workers: int | None = None  # process backend: None/-1 = physical cores
    schedule: str = "dynamic"  # static | dynamic | guided   (OpenMP schedule clause)
    chunksize: int = 1  # images per task for dynamic; minimum chunk for guided
    shared_memory: bool = True  # P2: workers write rows into one shared buffer
    inner_threads: int | None = 1  # P3: OpenCV/BLAS threads per worker (None = library default)
    mpi_gather: str = "gatherv"  # M2: gatherv (contiguous buffers) | pickle (lowercase gather)


@dataclass
class StorageConfig:
    """[HPC S3/S4] How the feature matrix is stored between stages."""

    format: str = "csv"  # csv (baseline text) | npy (binary, memory-mapped)
    dtype: str = "float64"  # npy only: float64 | float32 (precision as a lever)


@dataclass
class FeaturesConfig:
    """[HPC S1/S2] Serial-code optimisations of the descriptors (results bit-identical)."""

    lean: bool = False  # S1: hoist invariants (Gabor kernels, uint8, HSV once per image)
    contiguous_tiles: bool = False  # S2: copy each tile into a contiguous block first


@dataclass
class MarkerConfig:
    splits: tuple[str, ...] = ("test",)
    alpha: int = 140
    font_size: int = 40
    draw_cell_numbers: bool = True


@dataclass
class RuntimeConfig:
    log_level: str = "INFO"
    record_runs: bool = True
    progress_every: int = 10


@dataclass
class AppConfig:
    random_state: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    marker: MarkerConfig = field(default_factory=MarkerConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    # Filled in by load_config (not settable from YAML):
    source_file: Path | None = field(default=None, init=False)
    overrides: tuple[str, ...] = field(default=(), init=False)

    # ------------------------------------------------------------ derived paths
    def features_file(self, split: str) -> Path:
        # [HPC S4] csv: one text file with metadata + 3,290 feature columns (baseline).
        # npy: the matrix as raw binary (features_<split>.npy) + a small
        # features_<split>.meta.csv sidecar with image / tile_i / tile_j.
        suffix = "npy" if self.storage.format == "npy" else "csv"
        return self.paths.processed / f"features_{split}.{suffix}"

    @property
    def labelled_train_file(self) -> Path:
        # [HPC S4] With npy storage the label stage writes labels + row numbers only
        # (train_labeled.meta.csv); the 549 MB matrix is never rewritten.
        if self.storage.format == "npy":
            return self.paths.processed / "train_labeled.meta.csv"
        return self.paths.processed / "train_labeled.csv"

    @property
    def model_bundle_file(self) -> Path:
        return self.paths.artifacts / "model_bundle.joblib"

    @property
    def training_report_file(self) -> Path:
        return self.paths.artifacts / "training_report.json"

    def predictions_file(self, split: str) -> Path:
        return self.paths.results / "predictions" / f"predictions_{split}.csv"

    def grid_file(self, split: str) -> Path:
        return self.paths.results / "predictions" / f"grid_{split}.csv"

    @property
    def output_grid_file(self) -> Path:
        return self.paths.results / "group_03_output.csv"

    def evaluation_dir(self, split: str) -> Path:
        return self.paths.results / "evaluation" / split

    def marked_dir(self, split: str) -> Path:
        return self.paths.results / "marked" / split

    @property
    def runs_dir(self) -> Path:
        return self.paths.results / "runs"

    def image_dir(self, split: str) -> Path:
        return self.paths.train_images if split == "train" else self.paths.test_images

    # ------------------------------------------------------------- validation
    def validate(self) -> None:
        t = self.training
        fs = t.feature_selection
        checks = [
            (0.0 < t.test_size < 1.0, "training.test_size must be in (0, 1)"),
            (t.cv_folds >= 2, "training.cv_folds must be >= 2"),
            (0.0 < t.pca_variance <= 1.0, "training.pca_variance must be in (0, 1]"),
            (fs.method in {"hybrid", "univariate", "rfe", "none"},
             "training.feature_selection.method must be hybrid|univariate|rfe|none"),
            (fs.n_features > 0 and fs.univariate_k > 0 and fs.rfe_step > 0,
             "feature_selection sizes must be positive"),
            (t.sampling.strategy in {"borderline_smote", "smote", "none"},
             "training.sampling.strategy must be borderline_smote|smote|none"),
            (t.models.random_forest.enabled or t.models.svc.enabled,
             "at least one model must be enabled"),
            (0.0 <= self.inference.min_confidence_margin <= 1.0,
             "inference.min_confidence_margin must be in [0, 1]"),
            (all(s in SPLITS for s in self.marker.splits), f"marker.splits must be in {list(SPLITS)}"),
            (0 <= self.marker.alpha <= 255, "marker.alpha must be in [0, 255]"),
            (self.execution.backend in {"serial", "process", "mpi"},
             "execution.backend must be serial|process|mpi"),
            (self.execution.schedule in {"static", "dynamic", "guided"},
             "execution.schedule must be static|dynamic|guided"),
            (self.execution.chunksize >= 1, "execution.chunksize must be >= 1"),
            (self.execution.workers is None or self.execution.workers == -1
             or self.execution.workers >= 1, "execution.workers must be null, -1 or >= 1"),
            (self.execution.inner_threads is None or self.execution.inner_threads >= 1,
             "execution.inner_threads must be null or >= 1"),
            (self.execution.mpi_gather in {"gatherv", "pickle"},
             "execution.mpi_gather must be gatherv|pickle"),
            (self.storage.format in {"csv", "npy"}, "storage.format must be csv|npy"),
            (self.storage.dtype in {"float64", "float32"}, "storage.dtype must be float64|float32"),
            (self.storage.format == "npy" or self.storage.dtype == "float64",
             "storage.dtype=float32 requires storage.format=npy"),
            (self.inference.block_size >= 1, "inference.block_size must be >= 1"),
        ]
        for n_jobs_name, n_jobs in (
            ("training.cv_n_jobs", t.cv_n_jobs),
            ("training.feature_selection.rfe_n_jobs", fs.rfe_n_jobs),
            ("training.models.random_forest.n_jobs", t.models.random_forest.n_jobs),
            ("inference.n_jobs", self.inference.n_jobs),
        ):
            checks.append((n_jobs != 0, f"{n_jobs_name} must not be 0 (use null, -1 or >= 1)"))
        for ok, message in checks:
            if not ok:
                raise ConfigError(message)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly snapshot (paths as strings) for run records."""

        def _convert(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {k: _convert(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_convert(v) for v in value]
            return value

        return _convert(dataclasses.asdict(self))


# --------------------------------------------------------------------------- loading
def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_yaml(path: Path, chain: tuple[Path, ...] = ()) -> dict:
    if path in chain:
        raise ConfigError(f"Circular 'extends' chain: {' -> '.join(map(str, (*chain, path)))}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    parent_data = _load_yaml((path.parent / parent).resolve(), (*chain, path))
    return _deep_merge(parent_data, data)


def apply_override(raw: dict, override: str) -> None:
    """Apply one ``dotted.key=value`` override in place (value parsed as YAML)."""
    if "=" not in override:
        raise ConfigError(f"Override must look like key.path=value, got {override!r}")
    dotted, value_text = override.split("=", 1)
    keys = [k.strip() for k in dotted.strip().split(".") if k.strip()]
    if not keys:
        raise ConfigError(f"Empty key in override {override!r}")
    try:
        value = yaml.safe_load(value_text) if value_text.strip() else None
    except yaml.YAMLError as exc:
        raise ConfigError(f"Cannot parse value of override {override!r}: {exc}") from exc
    node = raw
    for key in keys[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Override {override!r}: {key!r} is not a section")
        node = child
    node[keys[-1]] = value


def _coerce(value: Any, tp: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp is Any:
        return value
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        for option in args:
            if option is type(None):
                continue
            try:
                return _coerce(value, option, where)
            except ConfigError:
                continue
        raise ConfigError(f"{where}: {value!r} is not a valid {tp}")
    if tp is Path:
        if isinstance(value, (str, Path)):
            return Path(value)
    elif origin is tuple:
        if isinstance(value, (list, tuple)):
            return tuple(_coerce(v, args[0], where) for v in value)
    elif tp is bool:
        if isinstance(value, bool):
            return value
    elif tp is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif tp is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif tp is str:
        if isinstance(value, str):
            return value
    else:
        return value
    raise ConfigError(f"{where}: expected {getattr(tp, '__name__', tp)}, got {value!r}")


def _build(cls: type, data: Any, where: str) -> Any:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    init_fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(set(data) - set(init_fields))
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{where or 'config'}': {unknown}")
    kwargs = {}
    for name, value in data.items():
        tp = hints[name]
        child_where = f"{where}.{name}" if where else name
        if dataclasses.is_dataclass(tp):
            kwargs[name] = _build(tp, value, child_where)
        else:
            kwargs[name] = _coerce(value, tp, child_where)
    return cls(**kwargs)


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> AppConfig:
    """Load, merge, override, type-check, resolve paths and validate a config."""
    config_path = Path(path).expanduser().resolve()
    raw = _load_yaml(config_path)
    for override in overrides:
        apply_override(raw, override)
    config: AppConfig = _build(AppConfig, raw, "")
    config.paths = config.paths.resolved(config_path.parent)
    config.source_file = config_path
    config.overrides = tuple(overrides)
    config.validate()
    return config
