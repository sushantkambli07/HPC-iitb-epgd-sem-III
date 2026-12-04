"""Pipeline stages. Each public function is one CLI command.

Stage contracts (inputs -> outputs):

=========  ==========================================  ==================================
stage      reads                                       writes
=========  ==========================================  ==================================
extract    data/raw/{train,test}, data/annotations     data/processed/features_{split}.<fmt>
label      features_train.<fmt>, data/annotations      data/processed/train_labeled.<fmt>
train      train_labeled.<fmt>                         artifacts/model_bundle.joblib,
                                                       artifacts/training_report.json
predict    features_*.<fmt> / train_labeled, bundle    results/predictions/*, evaluation/*,
                                                       results/group_03_output.csv
mark       group_03_output.csv, raw images             results/marked/{split}/*.png
=========  ==========================================  ==================================

``<fmt>`` is ``config.table_format``: ``csv`` (baseline), ``npz`` (``features.storage=npz``) or
``npy`` (``storage.format=npy``: binary matrix + ``.meta.npz``); both binary formats are E1b.
``storage.dtype`` (``float64`` baseline, ``float32`` for E1a) is the dtype of the feature matrix in
memory and in the binary files. Predictions, grids and ``group_03_output.csv`` are always CSV.
See ``data/io.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from cricket_detector import progress
from cricket_detector.config import AppConfig
from cricket_detector.constants import LABEL_COLUMN, SPLITS
from cricket_detector.data import images as image_index
from cricket_detector.data.annotations import load_annotations
from cricket_detector.data.io import (
    read_features,
    read_table,
    write_features,
    write_json,
    write_table,
)
from cricket_detector.data.labeling import attach_labels
from cricket_detector.features.extractor import extract_dataset, opencv_threads
from cricket_detector.inference import evaluation
from cricket_detector.inference.grid_output import build_grid, combine_grids
from cricket_detector.inference.marker import draw_overlays
from cricket_detector.inference.predictor import Predictor, predictions_table
from cricket_detector.modeling.artifacts import ModelBundle
from cricket_detector.observability import RunRecorder

logger = logging.getLogger(__name__)

ALL_STAGES = ("extract", "label", "train", "predict", "mark")


def resolve_splits(split: str) -> list[str]:
    if split == "all":
        return list(SPLITS)
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {[*SPLITS, 'all']}")
    return [split]


# --------------------------------------------------------------------------- extract
def _extract_setup(config: AppConfig) -> tuple[dict, str]:
    """Keyword arguments for ``extract_dataset`` and the backend label of the stage."""
    backend = config.features.backend
    extractor_kwargs: dict = {"prefetch": config.features.prefetch, "dtype": config.storage.dtype}
    stage_backend = "serial"
    library_version = None
    if backend == "cpp":
        from functools import partial

        from cricket_detector.features import cpp_backend

        info = cpp_backend.library_info()
        n_threads = cpp_backend.resolve_threads(config.features.n_threads)
        extractor_kwargs["compute"] = partial(cpp_backend.features_from_arrays, n_threads=n_threads)
        if config.features.overlap_python:  # A6: edge + shape in the load step
            extractor_kwargs["prepare"] = cpp_backend.python_features
            logger.info("Edge and shape descriptors run in the load step (features.overlap_python)")
        stage_backend = f"cpp-openmp-{n_threads}t"
        library_version = info["version"]
        logger.info("C++ feature backend: %s, %s OpenMP thread(s)", info["version"], n_threads)
    if config.features.cache:
        from cricket_detector.features.cache import FeatureCache, cache_tag_info

        extractor_kwargs["cache"] = FeatureCache(
            config.paths.cache, cache_tag_info(backend, library_version)
        )
        logger.info("Feature cache: %s", extractor_kwargs["cache"].directory)
    if config.features.prefetch:
        logger.info("Prefetching %d image(s) ahead", config.features.prefetch)
    if config.features.distributed == "mpi":
        from cricket_detector.features import mpi_backend

        _, size = mpi_backend.rank_and_size()
        stage_backend = f"mpi{size}-{stage_backend}"
    return extractor_kwargs, stage_backend


def _split_paths(config: AppConfig, name: str, annotations):
    if name == "train":
        annotations = annotations or load_annotations(config.paths.annotations)
        paths = image_index.train_images(
            config.paths.train_images, annotations,
            config.data.image_extensions, config.data.train_subset,
        )
    else:
        paths = image_index.test_images(
            config.paths.test_images, config.data.image_extensions, config.data.test_subset
        )
    return paths, annotations


def run_extract_worker(config: AppConfig, split: str = "all") -> None:
    """MPI ranks > 0 (``features.distributed = mpi``): extract their share, then return.

    Rank 0 runs :func:`run_extract` (listing, writing, run record); every other rank runs this,
    joining the same collectives split by split. Nothing is written by the workers.
    """
    from cricket_detector.features import mpi_backend

    extractor_kwargs, _ = _extract_setup(config)
    for _name in resolve_splits(split):
        with opencv_threads(config.features.opencv_threads):
            mpi_backend.extract_dataset_mpi(
                None, progress_every=config.runtime.progress_every, **extractor_kwargs
            )


def run_extract(config: AppConfig, recorder: RunRecorder, split: str = "all") -> None:
    """Extract features for the requested split(s).

    ``features.backend``: python | cpp (per-image compute). ``features.distributed``: none |
    mpi (images split across MPI ranks; this function then runs on rank 0, see
    :func:`run_extract_worker`).
    """
    annotations = None
    distributed = config.features.distributed == "mpi"
    extractor_kwargs, stage_backend = _extract_setup(config)
    for name in resolve_splits(split):
        with recorder.stage(f"extract.{name}", backend=stage_backend) as st:
            paths, annotations = _split_paths(config, name, annotations)
            with opencv_threads(config.features.opencv_threads):  # A5
                if distributed:  # E6a: this is rank 0; the other ranks run run_extract_worker
                    from cricket_detector.features import mpi_backend

                    table, report, mpi_stats = mpi_backend.extract_dataset_mpi(
                        paths, progress_every=config.runtime.progress_every, **extractor_kwargs
                    )
                    st.update(mpi_stats)
                else:
                    table, report = extract_dataset(
                        paths, progress_every=config.runtime.progress_every, **extractor_kwargs
                    )
            if config.features.opencv_threads is not None:
                st["opencv_threads"] = config.features.opencv_threads
            if "prepare" in extractor_kwargs:
                st["overlap_python"] = True
            st.update(
                n_images=report.n_images_ok,
                n_failed=len(report.failed_images),
                n_tiles=len(table),
                compute_s=round(report.wall_seconds, 4),
                images_per_s=round(report.images_per_second, 4),
                prefetch=config.features.prefetch,
                load_wait_s=round(report.load_wait_seconds, 4),
                descriptor_s=round(report.compute_seconds, 4),
            )
            if config.features.cache:
                st.update(cache_hits=report.cache_hits, cache_misses=report.cache_misses)
                logger.info("Feature cache: %d hit(s), %d miss(es)",
                            report.cache_hits, report.cache_misses)
        with recorder.stage(f"extract.{name}.write", format=config.table_format,
                            dtype=config.storage.dtype) as st:
            progress.watch_file(config.features_file(name))  # status line: growing file size
            written = write_features(table, config.features_file(name))
            st.update(path=str(written.path), file_mb=round(written.bytes / 1024**2, 1))
        del table  # free the matrix before the next split is extracted
        if report.failed_images:
            logger.warning("%s: %d image(s) failed: %s", name, len(report.failed_images),
                           report.failed_images[:5])


# --------------------------------------------------------------------------- label
def run_label(config: AppConfig, recorder: RunRecorder) -> None:
    """Join annotations onto the training features -> ``train_labeled.<fmt>``."""
    with recorder.stage("label.read", format=config.table_format) as st:
        features = read_features(config.features_file("train"), config.storage.dtype)
        st["rows"] = len(features)
    with recorder.stage("label.merge") as st:
        annotations = load_annotations(config.paths.annotations)
        labelled = attach_labels(features, annotations)
        counts = labelled[LABEL_COLUMN].value_counts().sort_index()
        st["class_counts"] = {int(k): int(v) for k, v in counts.items()}
        logger.info("Label distribution: %s", st["class_counts"])
    with recorder.stage("label.write", format=config.table_format) as st:
        progress.watch_file(config.labelled_train_file)  # status line: growing file size
        # same rows as the features (nothing dropped): npy hard-links the matrix instead of copying it
        same = config.features_file("train") if len(labelled) == len(features) else None
        written = write_features(labelled, config.labelled_train_file, same_matrix_as=same)
        st.update(file_mb=round(written.bytes / 1024**2, 1), linked=written.linked)


# --------------------------------------------------------------------------- train
def run_train(config: AppConfig, recorder: RunRecorder) -> None:
    """Train candidate models, keep the best, write bundle + training report."""
    # imported here: extract (and MPI worker ranks) never need the training code
    from cricket_detector.modeling.trainer import train_model

    with recorder.stage("train.read", format=config.table_format) as st:
        table = read_features(config.labelled_train_file, config.storage.dtype)
        st["rows"] = len(table)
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
def run_predict(config: AppConfig, recorder: RunRecorder, split: str = "all") -> None:
    """Predict tiles of each split, evaluate labelled splits, rebuild the grid CSV."""
    with recorder.stage("predict.load_model"):
        bundle = ModelBundle.load(config.model_bundle_file)
    predictor = Predictor(bundle, apply_rule=config.inference.apply_margin_rule,
                          margin=config.inference.min_confidence_margin,
                          n_jobs=config.inference.n_jobs, label_from=config.inference.label_from)

    for name in resolve_splits(split):
        source = config.labelled_train_file if name == "train" else config.features_file(name)
        with recorder.stage(f"predict.{name}.read", format=config.table_format) as st:
            features = read_features(source, config.storage.dtype)
            st["rows"] = len(features)
        with recorder.stage(f"predict.{name}.infer", n_jobs=config.inference.n_jobs,
                            label_from=config.inference.label_from) as st:
            result = predictor.predict(features)
            table = predictions_table(features, result)
            st.update(tiles=len(table), images=int(table["image"].nunique()),
                      margin_adjusted=result.n_adjusted)
        with recorder.stage(f"predict.{name}.write"):
            progress.watch_file(config.predictions_file(name))
            write_table(table, config.predictions_file(name))
            write_table(build_grid(table, SPLITS[name]), config.grid_file(name))
        if LABEL_COLUMN in features.columns:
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
    grid = read_table(config.output_grid_file)
    wanted = list(splits) if splits else list(config.marker.splits)
    for name in wanted:
        label = SPLITS[name]
        rows = grid[grid["TrainOrTest"].str.lower() == label.lower()]
        with recorder.stage(f"mark.{name}", n_jobs=config.marker.n_jobs) as st:
            jobs = []
            missing = 0
            for _, row in rows.iterrows():
                image_path = config.image_dir(name) / row["ImageFileName"]
                if not image_path.is_file():
                    missing += 1
                    logger.warning("Image not found for overlay: %s", image_path)
                    continue
                cells = row[[f"c{i:02d}" for i in range(1, 65)]].astype(int).tolist()
                jobs.append((image_path, config.marked_dir(name) / f"marked_{row['ImageFileName']}",
                             cells))
            progress.note(f"drawing {len(jobs)} overlay(s), n_jobs={config.marker.n_jobs}")
            written = len(draw_overlays(
                jobs, config.marker.n_jobs, alpha=config.marker.alpha,
                font_size=config.marker.font_size, draw_numbers=config.marker.draw_cell_numbers,
            ))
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
