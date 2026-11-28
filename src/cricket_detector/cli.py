"""Command-line interface: ``cricket-detector <command> [options]``.

Run ``cricket-detector --help`` or ``cricket-detector <command> --help``.
Exit codes: 0 success, 1 runtime failure, 2 configuration / usage error.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from cricket_detector import __version__, progress
from cricket_detector.config import AppConfig, ConfigError, load_config
from cricket_detector.observability import (
    LOGGER_NAME,
    RunRecorder,
    add_log_file,
    attach_status_line,
    environment_snapshot,
    setup_logging,
)

logger = logging.getLogger(LOGGER_NAME)

DEFAULT_CONFIG_ENV = "CRICKET_DETECTOR_CONFIG"


def _default_config() -> str:
    if os.environ.get(DEFAULT_CONFIG_ENV):
        return os.environ[DEFAULT_CONFIG_ENV]
    local = Path("configs/default.yaml")
    if local.is_file():
        return str(local)
    # Fallback: repository checkout layout (src/cricket_detector/cli.py -> ../../configs)
    return str(Path(__file__).resolve().parents[2] / "configs" / "default.yaml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cricket-detector",
        description="Tile-level cricket object detection (ball / bat / stump) - HPC baseline.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=None,
                        help=f"YAML config (default: configs/default.yaml or ${DEFAULT_CONFIG_ENV})")
    common.add_argument("-o", "--override", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. -o training.cv_n_jobs=1 (repeatable)")
    common.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING, ERROR")
    common.add_argument("--no-progress", action="store_true",
                        help="do not show the live status line (also: set CRICKET_NO_PROGRESS=1)")

    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    sub.add_parser("info", parents=[common], help="show resolved config, dataset and environment")

    p = sub.add_parser("prepare-data", parents=[common],
                       help="copy labelled images into data/raw and write the SHA-256 manifest")
    p.add_argument("--train-source", type=Path, required=True,
                   help="folder with the raw training images (read-only)")
    p.add_argument("--test-source", type=Path, default=None,
                   help="folder with the raw test images (read-only)")
    p.add_argument("--include-unlabelled", action="store_true",
                   help="also copy training images without annotations (not used for training)")
    p.add_argument("--overwrite", action="store_true", help="replace files that differ")
    p.add_argument("--dry-run", action="store_true", help="report what would be copied")

    p = sub.add_parser("verify-data", parents=[common],
                       help="check data/raw against data/manifest.json (data freeze)")

    p = sub.add_parser("extract", parents=[common], help="extract tile features")
    p.add_argument("--split", choices=["train", "test", "all"], default="all")

    sub.add_parser("label", parents=[common], help="attach annotations to training features")
    sub.add_parser("train", parents=[common], help="train models and save the best bundle")

    p = sub.add_parser("predict", parents=[common],
                       help="predict tiles, evaluate labelled splits, write group_03_output.csv")
    p.add_argument("--split", choices=["train", "test", "all"], default="all")

    p = sub.add_parser("mark", parents=[common], help="draw prediction overlays on images")
    p.add_argument("--split", choices=["train", "test"], action="append", default=None,
                   help="split(s) to mark (default: marker.splits from the config)")

    p = sub.add_parser("run-all", parents=[common],
                       help="extract -> label -> train -> predict -> mark")
    p.add_argument("--stages", default="extract,label,train,predict,mark",
                   help="comma-separated subset of stages to run (in pipeline order)")

    p = sub.add_parser("annotate", parents=[common],
                       help="open the 8x8 tagging GUI (writes an annotation CSV)")
    p.add_argument("--images", type=Path, default=None,
                   help="folder of images to tag (default: paths.train_images)")
    p.add_argument("--output", type=Path, default=None,
                   help="annotation CSV to append to (default: data/annotations/new_batch.csv)")
    p.add_argument("--overlay-dir", type=Path, default=None,
                   help="where tagged preview images are written (default: results/annotated)")
    return parser


def _load(args: argparse.Namespace) -> AppConfig:
    config = load_config(args.config or _default_config(), args.override)
    setup_logging(args.log_level or config.runtime.log_level)
    return config


def _cmd_info(config: AppConfig) -> int:
    from cricket_detector.data.annotations import load_annotations
    from cricket_detector.data.images import list_images

    summary: dict = {"config_file": str(config.source_file), "overrides": list(config.overrides)}
    try:
        ann = load_annotations(config.paths.annotations)
        summary["annotations"] = {"files": list(ann.sources), "images": ann.n_images,
                                  "object_tiles": ann.class_counts()}
    except Exception as exc:  # noqa: BLE001 - informational command
        summary["annotations"] = f"unavailable: {exc}"
    for split in ("train", "test"):
        folder = config.image_dir(split)
        summary[f"{split}_images_on_disk"] = (
            len(list_images(folder, config.data.image_extensions)) if folder.is_dir() else 0
        )
    summary["artifacts"] = {
        p.name: p.is_file()
        for p in (config.features_file("train"), config.features_file("test"),
                  config.labelled_train_file, config.model_bundle_file, config.output_grid_file)
    }
    summary["environment"] = environment_snapshot()
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _cmd_annotate(config: AppConfig, args: argparse.Namespace) -> int:
    from cricket_detector.annotation.tagger import launch_tagger

    launch_tagger(
        image_folder=args.images or config.paths.train_images,
        output_csv=args.output or (config.paths.annotations / "new_batch.csv"),
        overlay_dir=args.overlay_dir or (config.paths.results / "annotated"),
        extensions=config.data.image_extensions,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level or "INFO")
    try:
        config = _load(args)
    except ConfigError as exc:
        logger.error("Configuration error: %s", exc)
        return 2

    if args.command == "info":
        return _cmd_info(config)
    if args.command == "annotate":
        return _cmd_annotate(config, args)

    from cricket_detector import pipeline
    from cricket_detector.data import preparation

    mpi_worker = False
    if config.execution.backend == "mpi":
        # [HPC M1] SPMD: every MPI rank runs this same program. Only rank 0 records the
        # run and logs at INFO; the other ranks only take part in feature extraction.
        try:
            if pipeline.is_mpi_worker(config):
                mpi_worker = True
                config.runtime.record_runs = False
                setup_logging("WARNING")
        except RuntimeError as exc:
            logger.error("%s", exc)
            return 2

    recorder = RunRecorder(args.command, config.runs_dir, config.to_dict(),
                           enabled=config.runtime.record_runs)
    if config.runtime.record_runs:
        add_log_file(recorder.run_dir / "run.log")
    logger.info("cricket-detector %s | command=%s | run_id=%s", __version__, args.command,
                recorder.run_id)
    status, error = "success", None
    # Live status line (spinner, elapsed time, current stage, extraction bar) so a long
    # stage that logs nothing - RFE, CV, inference - still shows that the run is alive.
    # Only drawn in an interactive terminal; MPI worker ranks never draw one.
    status_line = None
    if not (args.no_progress or mpi_worker) and progress.enabled_for(sys.stderr):
        status_line = progress.StatusLine(sys.stderr).start()
        attach_status_line(status_line)
        progress.activate(status_line)
    try:
        if args.command == "prepare-data":
            with recorder.stage("prepare-data") as st:
                st["summary"] = preparation.prepare_data(
                    config, args.train_source, args.test_source,
                    include_unlabelled=args.include_unlabelled, overwrite=args.overwrite,
                    dry_run=args.dry_run,
                )
        elif args.command == "verify-data":
            with recorder.stage("verify-data") as st:
                problems = preparation.verify_manifest(config)
                st["problems"] = problems
            for problem in problems:
                logger.error("Data freeze violation: %s", problem)
            if problems:
                status, error = "failed", f"{len(problems)} data freeze violation(s)"
            else:
                logger.info("Dataset matches the manifest")
        elif args.command == "extract":
            pipeline.run_extract(config, recorder, args.split)
        elif args.command == "label":
            pipeline.run_label(config, recorder)
        elif args.command == "train":
            pipeline.run_train(config, recorder)
        elif args.command == "predict":
            pipeline.run_predict(config, recorder, args.split)
        elif args.command == "mark":
            pipeline.run_mark(config, recorder, args.split)
        elif args.command == "run-all":
            stages = [s.strip() for s in args.stages.split(",") if s.strip()]
            pipeline.run_all(config, recorder, stages)
    except KeyboardInterrupt:
        status, error = "interrupted", "KeyboardInterrupt"
        logger.error("Interrupted by user")
    except Exception as exc:  # noqa: BLE001 - top-level boundary: log, record, exit 1
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        logger.exception("Command %s failed", args.command)
    finally:
        if status_line is not None:
            progress.activate(None)
            status_line.stop()
        record = recorder.finalize(status, error)
        if record is not None:
            logger.info("Run record: %s", record)
    return 0 if status == "success" else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
