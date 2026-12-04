"""Command-line interface: ``cricket-detector <command> [options]``.

Run ``cricket-detector --help`` or ``cricket-detector <command> --help``.
Exit codes: 0 success, 1 runtime failure, 2 configuration / usage error.

Pick the data with ``--default`` (326 + 64 original images) or ``--augmented`` (2,282 + 576) and
the size with ``--img N|all``, e.g. ``cricket-detector run-all --augmented --img 500``
(see :mod:`cricket_detector.datasets`). Every recorded run writes ``run.json`` + ``summary.md``
and updates ``final/RESULTS.md`` (see :mod:`cricket_detector.reporting`).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from cricket_detector import __version__, progress, reporting
from cricket_detector.config import AppConfig, ConfigError, load_config
from cricket_detector.datasets import DATASETS, apply_dataset, parse_img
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
WORKLOAD_ENV = "CRICKET_WORKLOAD"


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
    common.add_argument("--workload", default=os.environ.get(WORKLOAD_ENV, ""),
                        help=f"label written to the step log, e.g. W1/W2/W3 (or ${WORKLOAD_ENV})")

    # Dataset, size and profiler label: pipeline commands and `info`.
    data = argparse.ArgumentParser(add_help=False)
    group = data.add_argument_group(
        "dataset and size",
        "Each dataset + size writes to its own folders, e.g. results/augmented_500. "
        "Only --default at full size uses the baseline folders of the config.")
    pick = group.add_mutually_exclusive_group()
    pick.add_argument("--default", dest="dataset", action="store_const", const="default",
                      help=f"{DATASETS['default'].description}: data/raw/train + data/raw/test")
    pick.add_argument("--augmented", dest="dataset", action="store_const", const="augmented",
                      help=f"{DATASETS['augmented'].description}: data/raw/augmented/train + "
                           "data/raw/augmented/test; labels derived from data/annotations")
    group.add_argument("--img", type=parse_img, default=None, metavar="N|all",
                       help="total number of images, split between train and test in the dataset's "
                            "ratio (--augmented --img 500 = 399 + 101); 'all' = every image. "
                            "Default: the config's sizes (all, for configs/default.yaml)")
    group.add_argument("--profiler", default=None, metavar="NAME",
                       help="label the run with the profiler it runs under (cprofile, py-spy, vtune, "
                            f"...). The tools/profiling wrappers set ${reporting.PROFILER_ENV} instead")

    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    sub.add_parser("info", parents=[common, data], help="show resolved config, dataset and environment")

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

    p = sub.add_parser("extract", parents=[common, data], help="extract tile features")
    p.add_argument("--split", choices=["train", "test", "all"], default="all")

    sub.add_parser("label", parents=[common, data], help="attach annotations to training features")
    sub.add_parser("train", parents=[common, data], help="train models and save the best bundle")

    p = sub.add_parser("predict", parents=[common, data],
                       help="predict tiles, evaluate labelled splits, write group_03_output.csv")
    p.add_argument("--split", choices=["train", "test", "all"], default="all")

    p = sub.add_parser("mark", parents=[common, data], help="draw prediction overlays on images")
    p.add_argument("--split", choices=["train", "test"], action="append", default=None,
                   help="split(s) to mark (default: marker.splits from the config)")

    p = sub.add_parser("run-all", parents=[common, data],
                       help="extract -> label -> train -> predict -> mark")
    p.add_argument("--stages", default="extract,label,train,predict,mark",
                   help="comma-separated subset of stages to run (in pipeline order)")

    p = sub.add_parser("report", parents=[common],
                       help="rebuild final/RESULTS.md from final/run_history.jsonl")
    p.add_argument("--import-runs", action="store_true",
                   help="first add every results/**/runs/<id>/run.json that is not in the ledger yet")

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
    if hasattr(args, "dataset"):  # pipeline commands and `info`
        apply_dataset(config, args.dataset, args.img)
    return config


def _cmd_info(config: AppConfig) -> int:
    from cricket_detector.data.annotations import load_annotations
    from cricket_detector.data.images import list_images

    summary: dict = {"config_file": str(config.source_file), "overrides": list(config.overrides),
                     "dataset": config.dataset,
                     "outputs": {"processed": str(config.paths.processed),
                                 "artifacts": str(config.paths.artifacts),
                                 "results": str(config.paths.results)}}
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


def _cmd_report(config: AppConfig, args: argparse.Namespace) -> int:
    final_dir, root = config.paths.final, config.paths.root
    if args.import_runs:
        added = reporting.import_runs(config.paths.results, root, final_dir)
        logger.info("Imported %d run record(s) from %s", added, config.paths.results)
    report = reporting.rebuild_report(final_dir, root)
    logger.info("Results document rebuilt: %s", report)
    return 0


def _report_run(config: AppConfig, recorder: RunRecorder, record_path) -> None:
    """summary.md + final/run_history.jsonl + final/RESULTS.md; never fails the run itself."""
    if not config.runtime.final_report or recorder.record is None:
        return
    try:
        written = reporting.after_run(recorder.record, record_path, config.paths.root,
                                      config.paths.final)
    except Exception as exc:  # noqa: BLE001 - reporting must not turn a good run into a failure
        logger.warning("Run summary / results document not updated: %s", exc)
        return
    logger.info("Run summary: %s", written["summary"])
    logger.info("Results document updated: %s", written["report"])


def _mpi_worker(config: AppConfig, args: argparse.Namespace, pipeline) -> int | None:
    """On MPI ranks > 0: take part in the distributed extract stage and exit.

    Returns ``None`` on rank 0 (which runs the command normally) and an exit code elsewhere.
    Only ``extract`` and ``run-all`` (when it includes the extract stage) are distributed;
    the later stages run on rank 0 alone, so the other ranks simply finish.
    """
    from cricket_detector.features import mpi_backend

    rank, size = mpi_backend.rank_and_size()
    if rank == 0:
        logger.info("features.distributed=mpi: %d rank(s); rank 0 coordinates", size)
        return None
    logging.getLogger().setLevel(logging.WARNING)  # keep the console to rank 0's log
    split = None
    if args.command == "extract":
        split = args.split
    elif args.command == "run-all":
        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        split = "all" if "extract" in stages else None
    if split is not None:
        pipeline.run_extract_worker(config, split)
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
    if args.command == "report":
        return _cmd_report(config, args)

    from cricket_detector import pipeline
    from cricket_detector.data import preparation

    if config.features.distributed == "mpi":  # E6a: launched under mpiexec / mpirun
        worker = _mpi_worker(config, args, pipeline)
        if worker is not None:
            return worker

    cli_args = list(argv) if argv is not None else sys.argv[1:]
    metadata = {
        "cli": " ".join(["cricket-detector", *cli_args]),
        "profiler": reporting.detect_profiler(getattr(args, "profiler", None)),
        "dataset": config.dataset,
        "config_file": str(config.source_file),
        "overrides": list(config.overrides),
    }
    recorder = RunRecorder(args.command, config.runs_dir, config.to_dict(),
                           enabled=config.runtime.record_runs, metadata=metadata,
                           workload=args.workload, overrides=list(config.overrides),
                           timings_file=config.paths.root / "results" / "timings" / "step_log.csv")
    if config.runtime.record_runs:
        add_log_file(recorder.run_dir / "run.log")
    logger.info("cricket-detector %s | command=%s | run_id=%s | profiler=%s", __version__,
                args.command, recorder.run_id, metadata["profiler"])
    status, error = "success", None
    # Live status line (stage, bar, rate, ETA): only in an interactive terminal, never in
    # pipes or log files, so profiling scripts and benchmarks see unchanged output.
    status_line = None
    if not args.no_progress and progress.enabled_for(sys.stderr):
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
            _report_run(config, recorder, record)
        if status != "success" and config.features.distributed == "mpi":
            from cricket_detector.features import mpi_backend

            if mpi_backend.rank_and_size()[1] > 1:  # do not leave the worker ranks blocked
                mpi_backend.comm_world().Abort(1)
    return 0 if status == "success" else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
