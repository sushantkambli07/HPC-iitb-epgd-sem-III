# Step 2: Prepare and verify the data

**Time:** 1 to 2 minutes. **Done when:** `cricket-detector verify-data` prints `Dataset matches the manifest`.

## 2.1 What the pipeline needs

| Split | Images | Where | Labels |
|---|---|---|---|
| train | 326 RGB images, 800×600 (`image3000` to `image3350`, with gaps) | `data/raw/train/` | `data/annotations/*.csv` (in Git): 217 Ball, 968 Bat, 1,086 Stump tiles |
| test | 64 RGB images, 800×600 (`image3421` to `image3554`) | `data/raw/test/` | none |

Each image is cut into an 8×8 grid, giving 64 tiles. The training set therefore has 20,864 tiles, and about 89 % of them are Background.

**The images are not in Git** (copyright, size). `data/manifest.json` *is* in Git. It stores the SHA-256
hash of every image, so each machine can prove it has exactly the same dataset.

## 2.2 Case A: `data/raw/` already exists (this laptop)

```powershell
cricket-detector verify-data
```

Expected last lines:

```
INFO | Stage verify-data: success in 0.88 s
INFO | Dataset matches the manifest
```

## 2.3 Case B: fresh machine (copy the images once)

Get the Sem-1 image folders through the course channel, then run:

```powershell
cricket-detector prepare-data `
    --train-source "<sem1>\group_03\input\train_images" `
    --test-source  "<sem1>\group_03\input\test_images" `
    --dry-run                                     # look first: what would be copied?

cricket-detector prepare-data `
    --train-source "<sem1>\group_03\input\train_images" `
    --test-source  "<sem1>\group_03\input\test_images"

cricket-detector verify-data
```

* Only images that appear in `data/annotations/*.csv` are copied for training (326). The source folders are only read.
* Existing identical files are skipped. If a file has **different** content, `prepare-data` stops; use `--overwrite` only if you are sure.
* Do **not** re-generate `data/manifest.json` to make `verify-data` pass. A mismatch means your images differ from the team's.

## 2.4 If `verify-data` fails

`verify-data` lists each problem (missing file, extra file, hash mismatch) and exits with code 1.

| Problem | Fix |
|---|---|
| `Image directory not found` | Do Case B above |
| missing / extra files | Copy again from the original source; remove stray files from `data/raw/` |
| hash mismatch | The file was edited or re-encoded. Copy the original again |

**Rule:** do not compare benchmark numbers with a machine whose `verify-data` fails.

## 2.5 Folders you must NOT feed into the pipeline

| Folder | What it is | Why not |
|---|---|---|
| `processed_images/` | Sem-1 annotation **overlays**: photos with the grid and coloured boxes drawn on them | The drawn boxes leak the labels into the features ([docs/DATA.md](../docs/DATA.md)) |
| `streamlit_ui/` | Sem-1 Streamlit demo app (own `requirements.txt`, own `.pkl` models) | Separate application, not connected to the `cricket_detector` package and not part of the measured pipeline |

---
Next: [Step 3: Run the pipeline](03_run_pipeline.md)
