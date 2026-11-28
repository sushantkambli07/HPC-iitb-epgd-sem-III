"""Pipeline stages. Each public function is one CLI command.

Stage contracts (inputs -> outputs), baseline ``storage.format: csv``:

=========  ==========================================  ==================================
stage      reads                                       writes
=========  ==========================================  ==================================
extract    data/raw/{train,test}, data/annotations     data/processed/features_{split}.csv
label      features_train.csv, data/annotations        data/processed/train_labeled.csv
train      train_labeled.csv                           artifacts/model_bundle.joblib,
                                                       artifacts/training_report.json
predict    features_*.csv / train_labeled.csv, bundle  results/predictions/*, evaluation/*,
                                                       results/group_03_output.csv
mark       group_03_output.csv, raw images             results/marked/{split}/*.png
=========  ==========================================  ==================================

With ``storage.format: npy`` (S4) the feature files become ``features_{split}.npy`` plus
``features_{split}.meta.csv``, and ``label`` writes ``train_labeled.meta.csv`` (labels and
row pointers only).

HPC map: which optimisation acts on which stage
===============================================

Every change is behind a config switch, so the "before" stays runnable with the same
code (``configs/default.yaml``), and the "after" is ``configs/hpc.yaml``. The stage names
are the ones written to ``results/runs/<id>/run.json``, which the profiling tools read.

=======  ==================================  =====================================  ======================
stage    run.json stage names                HPC items (plan IDs) and concept        config switches
=======  ==================================  =====================================  ======================
extract  extract.pool_start                  S5 pool start-up = c(p) of Amdahl       execution.*
                                             with overhead
         extract.{split}                     S1 hoist invariants, S2 contiguous      features.lean,
                                             tiles; P1 parallel for + schedule;      features.contiguous_
                                             P2 shared output; P3 no nested          tiles, execution.*
                                             oversubscription; M1/M2 MPI
         extract.{split}.write               S4 binary instead of text; S3 float32   storage.*
label    label.read / .merge / .write        S4: the matrix is never rewritten       storage.format
train    train.read                          S4 + S3: memory-mapped binary read      storage.*
         train.selection                     P4 parallel trees in each RFE step      training.feature_
                                             (loop-carried dependency)               selection.rfe_n_jobs
         train.cv[.<model>]                  P5 drop redundant calibration;          training.cv_svc_
                                             P6 flat (model x fold) task list;       calibration, cv_flat,
                                             P7 nested-parallelism grid              cv_n_jobs
         train.fit.<model>                   S6 SVC kernel cache; P5b refit winner   models.svc.cache_size,
                                                                                     refit_only_best
predict  predict.{split}.read                S4                                      storage.format
         predict.{split}.infer               I1 shard + parallel blocks (threads)    inference.n_jobs,
                                                                                     block_size
mark     mark.{split}                        (small: 0.7 %, left serial on purpose)  -
=======  ==================================  =====================================  ======================

[HPC S5] Heavy imports (scikit-learn, matplotlib, the trainer) are done inside the stage
functions that need them. ``cricket-detector extract`` therefore never loads them, and
pool workers never import this module at all.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cricket_detector.config import AppConfig
from cricket_detector.constants import LABEL_COLUMN, SPLITS
from cricket_detector.data import images as image_index
from cricket_detector.data.annotations import load_annotations
from cricket_detector.data.io import read_table, write_json, write_table
from cricket_detector.observability import RunRecorder

if TYPE_CHECKING:
    from cricket_detector.features.extractor import ExtractedFeatures

logger = logging.getLogger(__name__)

ALL_STAGES = ("extract", "label", "train", "predict", "mark")


def resolve_splits(split: str) -> list[str]:
    if split == "all":
        return list(SPLITS)
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {[*SPLITS, 'all']}")
    return [split]


def is_mpi_worker(config: AppConfig) -> bool:
    """True on MPI ranks other than 0. They only help with extraction, then stop."""
    if config.execution.backend != "mpi":
        return False
    from cricket_detector.features.mpi_backend import rank_and_size

    return rank_and_size()[0] != 0


# --------------------------------------------------------------------------- extract
@contextmanager
def _extraction_backend(
    config: AppConfig, recorder: RunRecorder
) -> Iterator[Callable[[Sequence[Path] | None], ExtractedFeatures | None]]:
    """Yield ``extract(paths) -> ExtractedFeatures`` for the configured backend.

    The process pool is created **once** here and used for both splits [HPC S5]. In the
    baseline every new pool would pay the ~1.8 s per-process import cost again.
    """
    from cricket_detector.features.extractor import FeatureOptions, extract_dataset

    exe = config.execution
    options = FeatureOptions(lean=config.features.lean,
                             contiguous_tiles=config.features.contiguous_tiles)
    dtype = config.storage.dtype

    if exe.backend == "serial":  # baseline: plain for-loop over images
        yield lambda paths: extract_dataset(paths, progress_every=config.runtime.progress_every,
                                            options=options, dtype=dtype)
    elif exe.backend == "process":  # P1 + P2 + P3 + S5
        from cricket_detector.features.parallel import ProcessPoolExtractor

        extractor = ProcessPoolExtractor(
            workers=exe.workers, schedule=exe.schedule, chunksize=exe.chunksize,
            shared_memory=exe.shared_memory, inner_threads=exe.inner_threads,
            options=options, progress_every=config.runtime.progress_every,
        )
        with ExitStack() as stack:
            # Timed on its own, so the fixed start-up overhead c(p) is visible in run.json.
            with recorder.stage("extract.pool_start", backend="process") as st:
                stack.enter_context(extractor)
                st.update(extractor.startup)
            yield lambda paths: extractor.extract(paths, dtype)
    elif exe.backend == "mpi":  # M1 + M2 (run under mpiexec)
        from cricket_detector.features.mpi_backend import extract_mpi

        yield lambda paths: extract_mpi(paths, options=options, dtype=dtype,
                                        gather=exe.mpi_gather)
    else:  # pragma: no cover - rejected by config validation
        raise ValueError(f"unknown execution.backend {exe.backend!r}")


def _image_paths(config: AppConfig, split: str, cache: dict[str, Any]) -> list[Path]:
    if split == "train":
        cache.setdefault("annotations", load_annotations(config.paths.annotations))
        return image_index.train_images(
            config.paths.train_images, cache["annotations"],
            config.data.image_extensions, config.data.train_subset,
        )
    return image_index.test_images(
        config.paths.test_images, config.data.image_extensions, config.data.test_subset
    )


def run_extract(config: AppConfig, recorder: RunRecorder, split: str = "all") -> None:
    """Extract features for the requested split(s) with the configured backend."""
    from cricket_detector.features.extractor import features_to_frame

    root = not is_mpi_worker(config)
    storage = config.storage
    cache: dict[str, Any] = {}
    with _extraction_backend(config, recorder) as extract:
        for name in resolve_splits(split):
            with recorder.stage(f"extract.{name}", backend=config.execution.backend,
                                lean=config.features.lean,
                                contiguous_tiles=config.features.contiguous_tiles) as st:
                paths = _image_paths(config, name, cache) if root else None
                extracted = extract(paths)
                if extracted is None:  # MPI rank > 0: rank 0 owns the result
                    continue
                st.update(n_tiles=int(extracted.matrix.shape[0]), **extracted.report.metrics())
                # The baseline built its DataFrame inside this stage, so keep it here.
                table = features_to_frame(extracted) if storage.format == "csv" else None

            with recorder.stage(f"extract.{name}.write", format=storage.format,
                                dtype=storage.dtype) as st:
                if storage.format == "csv":
                    # Baseline: ~69 M numbers formatted as decimal text (CPU-bound).
                    path = write_table(table, config.features_file(name))
                else:
                    # [HPC S4/S3] one binary write of the raw matrix (+ a tiny metadata CSV).
                    from cricket_detector.data.feature_store import write_npy

                    path = write_npy(extracted, config.features_file(name), storage.dtype)
                st.update(path=str(path), file_mb=round(path.stat().st_size / 1024**2, 1))
            if extracted.report.failed_images:
                logger.warning("%s: %d image(s) failed: %s", name,
                               len(extracted.report.failed_images),
                               extracted.report.failed_images[:5])


# --------------------------------------------------------------------------- label
def run_label(config: AppConfig, recorder: RunRecorder) -> None:
    """Join annotations onto the training features."""
    from cricket_detector.data.labeling import attach_labels

    if config.storage.format == "npy":
        # [HPC S4] Labelling needs only (image, tile_i, tile_j). The baseline parsed and
        # rewrote the full 1.2 GB matrix (55.5 s, 10.9 % of run-all) just to add one column.
        from cricket_detector.data.feature_store import meta_path, meta_with_row_index

        with recorder.stage("label.read", format="npy") as st:
            meta = read_table(meta_path(config.features_file("train")))
            st["rows"] = len(meta)
        with recorder.stage("label.merge") as st:
            annotations = load_annotations(config.paths.annotations)
            labelled = attach_labels(meta_with_row_index(meta), annotations)
            st["class_counts"] = _class_counts(labelled)
        with recorder.stage("label.write", format="npy") as st:
            path = write_table(labelled, config.labelled_train_file)
            st["file_mb"] = round(path.stat().st_size / 1024**2, 1)
        return

    with recorder.stage("label.read") as st:
        features = read_table(config.features_file("train"))
        st["rows"] = len(features)
    with recorder.stage("label.merge") as st:
        annotations = load_annotations(config.paths.annotations)
        labelled = attach_labels(features, annotations)
        st["class_counts"] = _class_counts(labelled)
    with recorder.stage("label.write", format="csv") as st:
        path = write_table(labelled, config.labelled_train_file)
        st["file_mb"] = round(path.stat().st_size / 1024**2, 1)


def _class_counts(labelled) -> dict[int, int]:
    counts = labelled[LABEL_COLUMN].value_counts().sort_index()
    out = {int(k): int(v) for k, v in counts.items()}
    logger.info("Label distribution: %s", out)
    return out


# --------------------------------------------------------------------------- train
def _read_labelled(config: AppConfig):
    """Labelled training data: a DataFrame (csv) or a :class:`FeatureTable` (npy)."""
    if config.storage.format == "npy":
        from cricket_detector.data.feature_store import read_labelled

        return read_labelled(config.labelled_train_file, config.features_file("train"))
    return read_table(config.labelled_train_file)


def run_train(config: AppConfig, recorder: RunRecorder) -> None:
    """Train candidate models, keep the best, write bundle + training report."""
    from cricket_detector.inference import evaluation
    from cricket_detector.modeling.trainer import train_model, train_model_arrays

    with recorder.stage("train.read", format=config.storage.format) as st:
        table = _read_labelled(config)
        st["rows"] = len(table)
    if config.storage.format == "npy":
        result = train_model_arrays(table, config, recorder)
    else:
        result = train_model(table, config, recorder)
    with recorder.stage("train.save"):
        result.bundle.save(config.model_bundle_file)
        report = {
            "best_model": result.bundle.model_name,
            "cv_results": result.cv_results,
            "holdout_metrics": {k: v for k, v in result.holdout_metrics.items()
                                if k != "classification_report"},
            "summary": result.summary,
            "note": "Hold-out metrics are optimistic: selection/SMOTE/PCA are fitted before "
                    "the split (Sem-1 behaviour kept for baseline comparability).",
        }
        write_json(report, config.training_report_file)
        (config.paths.artifacts / "classification_report.txt").write_text(
            result.holdout_metrics["classification_report"], encoding="utf-8"
        )
        names = [result.bundle.class_names[k] for k in result.holdout_metrics["labels"]]
        evaluation.plot_confusion_matrices(
            np.asarray(result.holdout_metrics["confusion_matrix"]), names, config.paths.artifacts
        )
    recorder.metrics["training"] = {
        "best_model": result.bundle.model_name,
        "holdout_f1_weighted": result.holdout_metrics["f1_weighted"],
        "cv": {k: v["mean"] for k, v in result.cv_results.items()},
    }


# --------------------------------------------------------------------------- predict
def _has_labels(features) -> bool:
    flag = getattr(features, "has_labels", None)  # FeatureTable (npy storage)
    return bool(flag) if flag is not None else LABEL_COLUMN in features.columns


def _read_split(config: AppConfig, split: str):
    if split == "train":
        return _read_labelled(config)
    if config.storage.format == "npy":
        from cricket_detector.data.feature_store import read_npy

        return read_npy(config.features_file(split))
    return read_table(config.features_file(split))


def run_predict(config: AppConfig, recorder: RunRecorder, split: str = "all") -> None:
    """Predict tiles of each split, evaluate labelled splits, rebuild the grid CSV."""
    from cricket_detector.inference.grid_output import build_grid, combine_grids
    from cricket_detector.inference.predictor import Predictor, predictions_table
    from cricket_detector.modeling.artifacts import ModelBundle

    with recorder.stage("predict.load_model"):
        bundle = ModelBundle.load(config.model_bundle_file)
    icfg = config.inference
    predictor = Predictor(bundle, apply_rule=icfg.apply_margin_rule,
                          margin=icfg.min_confidence_margin,
                          n_jobs=icfg.n_jobs, block_size=icfg.block_size)

    for name in resolve_splits(split):
        with recorder.stage(f"predict.{name}.read", format=config.storage.format) as st:
            features = _read_split(config, name)
            st["rows"] = len(features)
        with recorder.stage(f"predict.{name}.infer", n_jobs=icfg.n_jobs,
                            block_size=icfg.block_size) as st:
            result = predictor.predict(features)
            table = predictions_table(features, result)
            st.update(tiles=len(table), images=int(table["image"].nunique()),
                      margin_adjusted=result.n_adjusted)
        with recorder.stage(f"predict.{name}.write"):
            write_table(table, config.predictions_file(name))
            write_table(build_grid(table, SPLITS[name]), config.grid_file(name))
        if _has_labels(features):
            with recorder.stage(f"predict.{name}.evaluate") as st:
                metrics = _evaluate_split(config, name, table, result, bundle.class_names)
                st.update(f1_weighted=metrics["f1_weighted"], accuracy=metrics["accuracy"])
            recorder.metrics[f"{name}_metrics"] = {
                k: metrics[k] for k in ("accuracy", "f1_weighted", "f1_macro")
            }

    with recorder.stage("predict.grid") as st:
        combined = combine_grids(config.grid_file(s) for s in SPLITS)
        write_table(combined, config.output_grid_file)
        st["rows"] = len(combined)
    logger.info("Submission grid written: %s (%d rows)", config.output_grid_file, len(combined))


def _evaluate_split(config, split, table, result, class_names) -> dict:
    from cricket_detector.inference import evaluation

    out_dir = config.evaluation_dir(split)
    y_true = table["true_label"].to_numpy(int)
    y_pred = table["prediction"].to_numpy(int)
    metrics = evaluation.compute_metrics(y_true, y_pred, class_names, result.proba, result.classes)
    metrics["misclassifications"] = evaluation.misclassification_pairs(y_true, y_pred)
    metrics["note"] = ("In-sample: these images were used for training."
                       if split == "train" else "")
    write_json({k: v for k, v in metrics.items() if k != "classification_report"},
               out_dir / "metrics.json")
    (out_dir / "classification_report.txt").write_text(metrics["classification_report"],
                                                       encoding="utf-8")
    write_table(evaluation.per_class_table(metrics), out_dir / "per_class_metrics.csv")
    names = [class_names[k] for k in metrics["labels"]]
    evaluation.plot_confusion_matrices(np.asarray(metrics["confusion_matrix"]), names, out_dir)
    evaluation.plot_distributions(y_true, y_pred, class_names, out_dir / "distribution.png")
    evaluation.plot_per_class(metrics, out_dir / "per_class_metrics.png")
    if result.proba is not None:
        evaluation.plot_roc_curves(y_true, result.proba, result.classes, class_names,
                                   out_dir / "roc_curves.png")
    return metrics


# --------------------------------------------------------------------------- mark
def run_mark(config: AppConfig, recorder: RunRecorder, splits: Sequence[str] | None = None) -> None:
    """Draw prediction overlays for the configured splits."""
    from cricket_detector.inference.marker import draw_prediction_overlay

    grid = read_table(config.output_grid_file)
    wanted = list(splits) if splits else list(config.marker.splits)
    for name in wanted:
        label = SPLITS[name]
        rows = grid[grid["TrainOrTest"].str.lower() == label.lower()]
        with recorder.stage(f"mark.{name}") as st:
            written = missing = 0
            for _, row in rows.iterrows():
                image_path = config.image_dir(name) / row["ImageFileName"]
                if not image_path.is_file():
                    missing += 1
                    logger.warning("Image not found for overlay: %s", image_path)
                    continue
                cells = row[[f"c{i:02d}" for i in range(1, 65)]].astype(int).tolist()
                draw_prediction_overlay(
                    image_path, config.marked_dir(name) / f"marked_{row['ImageFileName']}", cells,
                    alpha=config.marker.alpha, font_size=config.marker.font_size,
                    draw_numbers=config.marker.draw_cell_numbers,
                )
                written += 1
            st.update(images=written, missing=missing)
        logger.info("%s: %d overlay(s) written to %s", name, written, config.marked_dir(name))


# --------------------------------------------------------------------------- run-all
def run_all(config: AppConfig, recorder: RunRecorder, stages: Sequence[str] = ALL_STAGES) -> None:
    """Run the requested stages in pipeline order."""
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s) {unknown}; valid: {list(ALL_STAGES)}")
    for stage in ALL_STAGES:
        if stage not in stages:
            continue
        if stage != "extract" and is_mpi_worker(config):
            return  # MPI ranks > 0 only help with extraction; rank 0 continues alone
        logger.info("==== %s ====", stage.upper())
        if stage == "extract":
            run_extract(config, recorder, "all")
        elif stage == "label":
            run_label(config, recorder)
        elif stage == "train":
            run_train(config, recorder)
        elif stage == "predict":
            run_predict(config, recorder, "all")
        elif stage == "mark":
            run_mark(config, recorder)
