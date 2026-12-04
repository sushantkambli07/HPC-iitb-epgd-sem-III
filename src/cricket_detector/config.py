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

from cricket_detector.constants import DEFAULT_IMAGE_EXTENSIONS, SPLITS, TABLE_SUFFIXES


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
    cache: Path = Path("data/cache")  # features.cache: per-image feature matrices
    final: Path = Path("final")  # cumulative results document + run ledger (committed)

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
class StorageConfig:
    """How the feature tables are kept on disk and in memory (HPC items E1a / E1b)."""

    format: str = "csv"  # csv (Sem-1 baseline) | npy: binary matrix + small .meta.npz (E1b)
    dtype: str = "float64"  # float64 (baseline) | float32: half the memory and disk (E1a)


@dataclass
class FeatureSelectionConfig:
    method: str = "hybrid"  # hybrid | univariate | rfe | none
    n_features: int = 250
    univariate_k: int = 500
    rfe_step: int = 20
    rfe_estimators: int = 50
    rfe_n_jobs: int | None = None  # Sem-1: unset -> single core (HPC knob, E3a)
    rfe_background_sample: int | None = None  # B3: RFE fitted on all object tiles + N background tiles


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
    # Phase A (runbook/OPTIMISATION_PLAN_AUGMENTED.md); the defaults keep the Sem-1 behaviour:
    cv_probability: bool = True  # false: CV folds skip libsvm's internal calibration (A1 = E3c)
    final_cache_size: float | None = None  # MB for the final fit only; null = cache_size (A7)
    # Phase B (results change within the quality gate):
    calibration: str = "libsvm"  # libsvm (Sem-1) | cv_folds: Platt sigmoids on the CV folds' decision values (B1)
    engine: str = "libsvm"  # libsvm (scikit-learn) | sklearnex: Intel oneDAL SVC, optional package (B5)


@dataclass
class ModelsConfig:
    random_forest: RandomForestConfig = field(default_factory=RandomForestConfig)
    svc: SVCConfig = field(default_factory=SVCConfig)


@dataclass
class TrainingConfig:
    test_size: float = 0.2
    cv_folds: int = 5
    cv_scoring: str = "f1_weighted"
    cv_n_jobs: int | None = -1  # HPC knob (E3/E4)
    schedule: str = "sequential"  # concurrent: all CV folds + final fits as one task list (A2)
    use_pca: bool = True
    pca_variance: float = 0.95
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)


@dataclass
class InferenceConfig:
    apply_margin_rule: bool = True
    min_confidence_margin: float = 0.45  # top1 - top2 <= margin -> Background (Sem-1 rule)
    n_jobs: int | None = None  # worker processes for chunked inference; null = 1 (A3)
    label_from: str = "predict"  # predict (Sem-1: one-vs-one vote) | proba: argmax of the probabilities (B2)


@dataclass
class MarkerConfig:
    splits: tuple[str, ...] = ("test",)
    alpha: int = 140
    font_size: int = 40
    draw_cell_numbers: bool = True
    n_jobs: int | None = None  # worker processes, one image per task; null = 1 (A4)


@dataclass
class FeaturesConfig:
    backend: str = "python"  # python (Sem-1 baseline) | cpp (cpp/ library, OpenMP over tiles)
    n_threads: int = 0       # cpp: OpenMP threads per image (0 = all, -k = all but k)
    storage: str = "csv"     # feature tables: csv (Sem-1 baseline) | npz (binary, E1b)
    prefetch: int = 0        # images decoded + resized ahead in background threads (0 = off)
    cache: bool = False      # reuse per-image features from paths.cache across runs
    opencv_threads: int | None = None  # during extraction; null = OpenCV default, 0 = serial (A5)
    overlap_python: bool = False  # cpp: edge + shape descriptors in the load step (A6)
    distributed: str = "none"  # none | mpi: images split across MPI ranks (E6a, mpiexec)


@dataclass
class RuntimeConfig:
    log_level: str = "INFO"
    record_runs: bool = True
    progress_every: int = 10
    final_report: bool = True  # after each recorded run: summary.md + update final/RESULTS.md


@dataclass
class AppConfig:
    random_state: int = 42
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    marker: MarkerConfig = field(default_factory=MarkerConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    # Filled in by load_config / datasets.apply_dataset (not settable from YAML):
    source_file: Path | None = field(default=None, init=False)
    overrides: tuple[str, ...] = field(default=(), init=False)
    dataset: dict[str, Any] | None = field(default=None, init=False)  # --default/--augmented/--img

    # ------------------------------------------------------------ derived paths
    @property
    def table_format(self) -> str:
        """File format of the feature tables (``features_*``, ``train_labeled``): csv | npz | npy.

        Two binary formats exist: ``features.storage=npz`` (one ``.npz`` file per table) and
        ``storage.format=npy`` (``.npy`` matrix + ``.meta.npz``; the labelled matrix is hard-linked).
        :meth:`validate` allows at most one of them; with neither, the tables are CSV.
        """
        return self.features.storage if self.features.storage != "csv" else self.storage.format

    @property
    def _table_suffix(self) -> str:
        return f".{self.table_format}"

    def features_file(self, split: str) -> Path:
        return self.paths.processed / f"features_{split}{self._table_suffix}"

    @property
    def labelled_train_file(self) -> Path:
        return self.paths.processed / f"train_labeled{self._table_suffix}"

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
            (self.storage.format in {"csv", "npy"}, "storage.format must be csv|npy"),
            (self.storage.dtype in {"float64", "float32"}, "storage.dtype must be float64|float32"),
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
            (self.features.backend in {"python", "cpp"}, "features.backend must be python|cpp"),
            (self.features.prefetch >= 0, "features.prefetch must be >= 0 (0 = off)"),
            (self.features.distributed in {"none", "mpi"},
             "features.distributed must be none|mpi"),
            (self.features.storage in TABLE_SUFFIXES,
             f"features.storage must be {'|'.join(TABLE_SUFFIXES)}"),
            (self.features.storage == "csv" or self.storage.format == "csv",
             "choose one binary feature-table format: features.storage=npz or storage.format=npy, "
             "not both"),
            (t.schedule in {"sequential", "concurrent"},
             "training.schedule must be sequential|concurrent"),
            (t.models.svc.final_cache_size is None or t.models.svc.final_cache_size > 0,
             "training.models.svc.final_cache_size must be > 0 (or null)"),
            (self.features.opencv_threads is None or self.features.opencv_threads >= 0,
             "features.opencv_threads must be >= 0 (0 = serial) or null"),
            (t.models.svc.calibration in {"libsvm", "cv_folds"},
             "training.models.svc.calibration must be libsvm|cv_folds"),
            (t.models.svc.engine in {"libsvm", "sklearnex"},
             "training.models.svc.engine must be libsvm|sklearnex"),
            (fs.rfe_background_sample is None or fs.rfe_background_sample > 0,
             "training.feature_selection.rfe_background_sample must be > 0 (or null)"),
            (self.inference.label_from in {"predict", "proba"},
             "inference.label_from must be predict|proba"),
        ]
        for n_jobs_name, n_jobs in (
            ("training.cv_n_jobs", t.cv_n_jobs),
            ("training.feature_selection.rfe_n_jobs", fs.rfe_n_jobs),
            ("training.models.random_forest.n_jobs", t.models.random_forest.n_jobs),
            ("inference.n_jobs", self.inference.n_jobs),
            ("marker.n_jobs", self.marker.n_jobs),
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
