# Data

## Dataset (frozen 21 Nov 2026)

| Split | Images | Labels | Location |
|---|---|---|---|
| train | 326 (`image3000`–`image3350`, gaps where untagged) | 2,271 object tiles: 217 Ball, 968 Bat, 1,086 Stump; the rest Background | `data/raw/train/` |
| test | 64 (`image3421`–`image3554`) | none (unlabelled) | `data/raw/test/` |

All images are RGB, 800×600 px. Per image there are 64 tiles, so the training set has 20,864 tiles.
Background is ≈ 89 % of tiles, which is why the trainer rebalances.

### Augmented dataset (`--augmented`)

| Split | Images | Labels | Location |
|---|---|---|---|
| train | 2,282 = 326 × 7 (original, horizontal flip, light, flip + light, colour, flip + colour, noise) | 15,897 object tiles: 1,519 Ball, 6,776 Bat, 7,602 Stump (exactly 7× the originals) | `data/raw/augmented/train/` |
| test | 576 = 64 × 9 | none | `data/raw/augmented/test/` |

The images are made by `tools/data/augment_dataset.py` (deterministic, one fixed seed per image and variant). The labels are **derived**, not
hand-made: a horizontal flip mirrors the tile column (`j → 7 − j`), and photometric changes keep every tag. The pipeline rewrites
`data/raw/augmented/annotations/augmented.csv` from `data/annotations` on every `--augmented` run, so the labels always follow the original
annotations. `data/raw/augmented` is git-ignored and outside the data freeze (`verify-data` checks only `data/raw/train` and `data/raw/test`).
Use it with `cricket-detector <command> --augmented --img N|all` ([runbook/03_run_pipeline.md, 3.4](../runbook/03_run_pipeline.md#34-pick-the-dataset-and-size---default---augmented---img)).

Copies of one photo are highly correlated. The hold-out split is per tile, so augmented hold-out F1 is optimistic, and the augmented set is
mainly a **workload** for profiling and scaling, not a better estimate of accuracy.

### Provenance

* Images were collected in Sem-1 from ESPNcricinfo, Pexels and a DuckDuckGo image search (see the Sem-1 README).
  The scraping notebooks were **not** ported: the dataset is frozen, scraping depends on third-party terms of
  service, and it is not reproducible.
* Labels come from two annotation batches made with the tagging tool:
  * `batch_01_image3000-3149.csv`: 147 images (from the Sem-1 submission archive `tagged_data.zip`)
  * `batch_02_image3151-3350.csv`: 179 images (from the Sem-1 repository `input/csv/tagged_data.csv`)
* A third Sem-1 file (`tagged_data_sushant.csv`, 129 rows named `image_17xx`–`image_27xx`) refers to
  images that no longer exist, so it is excluded.
* **Verification done during the refactor.** Each of the 326 raw images was compared with the overlay image
  the annotation tool saved when it was tagged. The median pixel difference was 0 for all of them, so every
  label row belongs to the right image. The extracted features were compared with the Sem-1 feature CSV
  for the same images and matched to round-off (≤ 1e-11).

### Known Sem-1 inconsistencies (resolved here)

| Sem-1 issue | Handling now |
|---|---|
| Features were extracted for *every* image in `train_images` (555), but only tagged ones had labels; untagged images were silently labelled all-Background | Training uses annotated images only; unlabelled ones are logged and ignored |
| Different copies disagreed (147 vs 179 tagged images, 448 vs 179 images in feature files) | Single frozen dataset (326 images) + SHA-256 manifest |
| `processed_images.zip` contains annotation **overlays** (grid lines and coloured boxes drawn on the photo) | Never use these for features: the drawn boxes leak the labels. Only raw images are used |

## Annotation format

One row per image, written by `cricket-detector annotate`:

```
imagename,cell_0_row,cell_0_column,cell_0_object_tag,...,cell_63_row,cell_63_column,cell_63_object_tag
image3001.png,3,2,Ball,4,1,Stump,4,2,Stump,...,,,
```

* `row` = tile row 0–7 (top to bottom), `column` = 0–7 (left to right). Tags: `Ball`, `Bat`, `Stump`.
* An image row with no tags is a valid all-Background image.
* Validation (`data/annotations.py`) rejects unknown tags, coordinates outside 0–7,
  conflicting tags for the same cell, and an image annotated in more than one file.

## Data freeze

`data/manifest.json` lists every image with size and SHA-256. It contains no absolute paths, so it is safe to commit.

```powershell
cricket-detector verify-data     # exit 1 + list of differences if anything changed
```

Benchmark numbers are only comparable between machines whose `verify-data` passes.

## Cautions

* **Copyright.** Images from news and stock sites are generally copyrighted. Do not publish them (the repository
  git-ignores `data/raw/`). Share them privately within the group or with the evaluators if they ask.
* **Size.** GitHub rejects files > 100 MB and warns above 50 MB. The feature CSVs (~1 GB) must never be committed.
* **Personal data.** Crowd images may show identifiable people. Use them for this academic project only.
