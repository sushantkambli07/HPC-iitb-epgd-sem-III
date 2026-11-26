"""Grow the training and test sets with label-preserving augmentation.

Every labelled training image is written out in 7 versions (the original plus flipped and
photometrically jittered copies), together with a wide-format annotation CSV in the same format
as ``data/annotations/``: 326 images become 2,282. Every test image is written out in 9 versions:
64 images become 576, so train : test is 2,282 : 576 = 80 : 20. Test images are unlabelled, so
they need no annotation file.

    python tools/data/augment_dataset.py                       # -> data/augmented/{train,test}
    cricket-detector run-all -c configs/experiments/augmented_baseline.yaml
    cricket-detector run-all -c configs/experiments/augmented_optimised.yaml

Labels
    * Horizontal flip mirrors the tile grid: column j becomes GRID_SIZE - 1 - j, the row is kept.
    * Brightness, contrast, saturation, gamma and noise change pixel values only, so the tags of
      every tile stay the same.
    Vertical flips and rotations are not used: a cricket scene upside down is not a realistic input.

Caveats (also in the report)
    * The training split in ``modeling/trainer.py`` is tile-level, so copies of one photo can land
      on both sides of the hold-out split; hold-out F1 on augmented data is optimistic.
    * Augmented test images only add prediction work (and rows to the submission grid); they have
      no labels, so they do not change any reported metric.
    * The output is deterministic: each (image, variant) pair has its own fixed random seed.

``data/raw`` and ``data/manifest.json`` are not touched; the output goes to its own folder,
which is git-ignored like ``data/raw``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cricket_detector.constants import GRID_SIZE, TAG_TO_CLASS, TILES_PER_IMAGE  # noqa: E402
from cricket_detector.data.annotations import load_annotations  # noqa: E402

CLASS_TO_TAG = {c: t for t, c in TAG_TO_CLASS.items()}

# name -> (horizontal flip, photometric recipe or None)
VARIANTS: dict[str, tuple[bool, str | None]] = {
    "orig": (False, None),
    "hflip": (True, None),
    "light": (False, "light"),          # brightness + contrast
    "hflip_light": (True, "light"),
    "colour": (False, "colour"),        # saturation + gamma
    "hflip_colour": (True, "colour"),
    "noise": (False, "noise"),          # gaussian sensor noise
    "hflip_noise": (True, "noise"),
    "light_colour": (False, "light_colour"),
}
TRAIN_VARIANTS = ("orig", "hflip", "light", "hflip_light", "colour", "hflip_colour", "noise")  # x7
TEST_VARIANTS = (*TRAIN_VARIANTS, "hflip_noise", "light_colour")                            # x9


def variant_name(image: str, variant: str) -> str:
    if variant == "orig":
        return image
    stem, ext = image.rsplit(".", 1)
    return f"{stem}_{variant}.{ext}"


def seed_for(image: str, variant: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{image}|{variant}".encode()).digest()[:4], "little")


def photometric(img: Image.Image, recipe: str, rng: np.random.Generator) -> Image.Image:
    if recipe == "light":
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
        return ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))
    if recipe == "colour":
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.7, 1.3))
        gamma = rng.uniform(0.8, 1.25)
        lut = [min(255, round(255 * (i / 255) ** gamma)) for i in range(256)]
        return img.point(lut * 3)
    if recipe == "light_colour":
        return photometric(photometric(img, "light", rng), "colour", rng)
    if recipe == "noise":
        arr = np.asarray(img, dtype=np.float32)
        arr += rng.normal(0.0, rng.uniform(4.0, 10.0), arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    raise ValueError(f"unknown recipe {recipe!r}")


def make_versions(task: tuple[Path, Path, tuple[str, ...]]) -> int:
    """Write every requested version of one image; returns how many files were written."""
    src, out_dir, variants = task
    written = 0
    with Image.open(src) as im:
        base = im.convert("RGB")
    for variant in variants:
        flip, recipe = VARIANTS[variant]
        dst = out_dir / variant_name(src.name, variant)
        if dst.exists():
            continue
        img = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else base
        if recipe:
            img = photometric(img, recipe, np.random.default_rng(seed_for(src.name, variant)))
        tmp = dst.with_name(dst.name + ".tmp")
        img.save(tmp, format="PNG", compress_level=1)
        tmp.replace(dst)
        written += 1
    return written


def write_annotations(path: Path, images: list[str], labels, variants: tuple[str, ...]) -> int:
    """Wide-format CSV (same as data/annotations/) for every version of every labelled image."""
    by_image: dict[str, list[tuple[int, int, int]]] = {}
    for row in labels.itertuples(index=False):
        by_image.setdefault(row.image, []).append((int(row.tile_i), int(row.tile_j), int(row.label)))

    header = ["imagename"]
    for k in range(TILES_PER_IMAGE):
        header += [f"cell_{k}_row", f"cell_{k}_column", f"cell_{k}_object_tag"]

    rows = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for image in images:
            cells = sorted(by_image.get(image, []))
            for variant in variants:
                flip = VARIANTS[variant][0]
                line = [variant_name(image, variant)]
                for i, j, label in cells:
                    line += [i, GRID_SIZE - 1 - j if flip else j, CLASS_TO_TAG[label]]
                line += [""] * (len(header) - len(line))
                w.writerow(line)
                rows += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", type=Path, default=ROOT / "data" / "raw" / "train")
    ap.add_argument("--annotations", type=Path, default=ROOT / "data" / "annotations")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "augmented")
    ap.add_argument("--test-dir", type=Path, default=ROOT / "data" / "raw" / "test")
    ap.add_argument("--split", choices=("train", "test", "all"), default="all")
    ap.add_argument("--train-variants", default=",".join(TRAIN_VARIANTS),
                    help=f"comma-separated subset of: {', '.join(VARIANTS)}")
    ap.add_argument("--test-variants", default=",".join(TEST_VARIANTS))
    ap.add_argument("--workers", type=int, default=4, help="parallel image writers (processes)")
    args = ap.parse_args()

    def parse(spec: str) -> tuple[str, ...]:
        names = tuple(v.strip() for v in spec.split(",") if v.strip())
        unknown = [v for v in names if v not in VARIANTS]
        if unknown:
            sys.exit(f"unknown variants: {unknown}")
        return names

    summary: dict = {"workers": args.workers}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.split in ("train", "all"):
            variants = parse(args.train_variants)
            ann = load_annotations(args.annotations)
            images = sorted(ann.images)
            missing = [im for im in images if not (args.train_dir / im).exists()]
            if missing:
                sys.exit(f"{len(missing)} annotated images not in {args.train_dir}, e.g. {missing[:3]}")
            img_out, ann_out = args.out / "train", args.out / "annotations"
            img_out.mkdir(parents=True, exist_ok=True)
            ann_out.mkdir(parents=True, exist_ok=True)
            tasks = [(args.train_dir / im, img_out, variants) for im in images]
            written = sum(pool.map(make_versions, tasks, chunksize=4))
            write_annotations(ann_out / "augmented.csv", images, ann.labels, variants)

            # the result must parse with the pipeline's own reader and class counts scale exactly
            check = load_annotations(ann_out)
            expected = {c: n * len(variants) for c, n in ann.class_counts().items()}
            if check.n_images != len(images) * len(variants) or check.class_counts() != expected:
                sys.exit(f"annotation check failed: {check.n_images} images, "
                         f"{check.class_counts()} vs {expected}")
            summary["train"] = {
                "source_images": len(images), "variants": list(variants),
                "total_images": check.n_images, "files_written_now": written,
                "class_counts_source": ann.class_counts(),
                "class_counts_augmented": check.class_counts(),
            }

        if args.split in ("test", "all"):
            variants = parse(args.test_variants)
            exts = {".png", ".jpg", ".jpeg", ".webp"}
            images = sorted(p.name for p in args.test_dir.iterdir() if p.suffix.lower() in exts)
            img_out = args.out / "test"
            img_out.mkdir(parents=True, exist_ok=True)
            tasks = [(args.test_dir / im, img_out, variants) for im in images]
            written = sum(pool.map(make_versions, tasks, chunksize=4))
            total = sum(1 for p in img_out.iterdir() if p.suffix.lower() in exts)
            summary["test"] = {"source_images": len(images), "variants": list(variants),
                               "total_images": total, "files_written_now": written}

    if "train" in summary and "test" in summary:
        n_tr, n_te = summary["train"]["total_images"], summary["test"]["total_images"]
        summary["train_test_ratio"] = f"{100 * n_tr / (n_tr + n_te):.1f} : {100 * n_te / (n_tr + n_te):.1f}"
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    (args.out / "augmentation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
