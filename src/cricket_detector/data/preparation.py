"""``prepare-data``: build the frozen local dataset and its SHA-256 manifest.

Images are copied (never moved) from read-only source folders, decoded once to
make sure they are valid, and hashed. The manifest records file names, sizes
and hashes - but no absolute source paths, so it is safe to commit.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from cricket_detector.config import AppConfig
from cricket_detector.data.annotations import load_annotations
from cricket_detector.data.images import DatasetError, list_images
from cricket_detector.data.io import read_json, write_json

logger = logging.getLogger(__name__)


@dataclass
class SplitCopyReport:
    copied: int = 0
    skipped_identical: int = 0
    missing: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:  # noqa: BLE001 - any decode problem means invalid
        return False


def _copy_images(
    names: list[str], source: Path, target: Path, overwrite: bool, dry_run: bool
) -> SplitCopyReport:
    report = SplitCopyReport()
    if not dry_run:
        target.mkdir(parents=True, exist_ok=True)
    for name in names:
        src, dst = source / name, target / name
        if not src.is_file():
            report.missing.append(name)
            continue
        if not _is_valid_image(src):
            report.invalid.append(name)
            continue
        if dst.exists() and not overwrite:
            if dst.stat().st_size == src.stat().st_size and sha256_file(dst) == sha256_file(src):
                report.skipped_identical += 1
                continue
            raise DatasetError(
                f"{dst} already exists with different content; re-run with --overwrite"
            )
        if not dry_run:
            shutil.copy2(src, dst)
        report.copied += 1
    return report


def build_manifest(config: AppConfig) -> dict:
    """Hash every image currently in the train/test folders."""
    exts = config.data.image_extensions
    splits = {}
    for split, folder in (("train", config.paths.train_images), ("test", config.paths.test_images)):
        files = list_images(folder, exts) if folder.is_dir() else []
        splits[split] = {
            "count": len(files),
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files},
        }
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "annotation_files": sorted(p.name for p in config.paths.annotations.glob("*.csv")),
        "splits": splits,
    }


def verify_manifest(config: AppConfig) -> list[str]:
    """Compare the on-disk dataset with the manifest; return a list of problems."""
    if not config.paths.manifest.is_file():
        return [f"manifest not found: {config.paths.manifest}"]
    expected = read_json(config.paths.manifest)["splits"]
    actual = build_manifest(config)["splits"]
    problems: list[str] = []
    for split in ("train", "test"):
        exp_files = expected.get(split, {}).get("files", {})
        act_files = actual[split]["files"]
        for name in sorted(set(exp_files) - set(act_files)):
            problems.append(f"{split}: missing {name}")
        for name in sorted(set(act_files) - set(exp_files)):
            problems.append(f"{split}: unexpected {name}")
        for name in sorted(set(exp_files) & set(act_files)):
            if exp_files[name]["sha256"] != act_files[name]["sha256"]:
                problems.append(f"{split}: content changed {name}")
    return problems


def prepare_data(
    config: AppConfig,
    train_source: Path,
    test_source: Path | None,
    *,
    include_unlabelled: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict:
    """Copy the labelled training images (+ all test images) and write the manifest."""
    annotations = load_annotations(config.paths.annotations)
    exts = config.data.image_extensions

    if include_unlabelled:
        train_names = [p.name for p in list_images(train_source, exts)]
    else:
        train_names = list(annotations.images)
    train_report = _copy_images(
        train_names, train_source, config.paths.train_images, overwrite, dry_run
    )

    test_report = SplitCopyReport()
    if test_source is not None:
        test_names = [p.name for p in list_images(test_source, exts)]
        test_report = _copy_images(
            test_names, test_source, config.paths.test_images, overwrite, dry_run
        )

    for split, rep in (("train", train_report), ("test", test_report)):
        logger.info(
            "%s: copied=%d unchanged=%d missing=%d invalid=%d",
            split, rep.copied, rep.skipped_identical, len(rep.missing), len(rep.invalid),
        )
        if rep.missing:
            logger.warning("%s: missing source images (first 5): %s", split, rep.missing[:5])
        if rep.invalid:
            logger.warning("%s: undecodable images skipped: %s", split, rep.invalid[:5])

    if not dry_run:
        manifest = build_manifest(config)
        write_json(manifest, config.paths.manifest)
        logger.info("Manifest written: %s", config.paths.manifest)

    return {
        "annotated_images": annotations.n_images,
        "train": train_report.__dict__,
        "test": test_report.__dict__,
        "dry_run": dry_run,
    }
