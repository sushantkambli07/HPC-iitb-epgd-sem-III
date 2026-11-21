# Notebook → module migration

The Sem-1 notebooks (`group_03/group_03/code/*.ipynb`) are kept unchanged in the course folder as the
historical reference. This table shows where each piece now lives.

| Sem-1 notebook / script | Now | Command |
|---|---|---|
| `01_1_image_extraction_scroll.ipynb` (Selenium scraper) | not ported (dataset frozen; ToS / licensing) | – |
| `01_2_duck_duck_go_web_scraping_images.ipynb` | not ported (same reason) | – |
| `01_image_annotation.ipynb` (tkinter tagger) | `annotation/tagger.py` | `annotate` |
| `02_feature_extraction.ipynb` | `features/tiling.py`, `features/descriptors.py`, `features/extractor.py` | `extract --split train` |
| `03_tag_data_merge_feature.ipynb` | `data/annotations.py`, `data/labeling.py` | `label` |
| `04_model_creation.ipynb` | `modeling/selection.py`, `sampling.py`, `models.py`, `trainer.py`, `artifacts.py` | `train` |
| `05_feature_extraction_test.ipynb` | same code as 02 | `extract --split test` |
| `06_model_testing.ipynb` | `inference/predictor.py`, `evaluation.py`, `grid_output.py` | `predict` |
| `07_object_prediction_marker.ipynb` | `inference/marker.py` | `mark` |
| `08_rename_images.py` | not ported (one-off file utility, not part of the pipeline) | – |
| `run_notebooks.py` | `pipeline.py` + `cli.py` | `run-all` |

## Kept identical on purpose (baseline fidelity)

* Feature definitions and their order: verified numerically against the Sem-1 CSV.
* Resize to (800, 600) with anti-aliasing, 8×8 tiling, `uint8` truncation, HOG/LBP/Gabor parameters.
* Training recipe: SelectKBest(500) → RFE(RF 50 trees, step 20) → 250 features → RandomUnderSampler →
  BorderlineSMOTE(borderline-2) → RobustScaler → PCA(0.95) → 80/20 stratified split → 5-fold CV of
  RF(200, depth 20) and SVC(RBF, C=10, probability) → best mean weighted F1.
* Parallel settings: RF `n_jobs=-1`, `cross_val_score(n_jobs=-1)`, and the RFE forest without `n_jobs` (single core).
* Confidence-margin rule with threshold **0.45** (the Sem-1 comment said 0.3; the code used 0.45).
* Overlay colours and paint order.

## Intentional differences (fixes)

| Area | Sem-1 behaviour | Now | Impact |
|---|---|---|---|
| Training images | all files in folder; untagged → all Background | annotated images only | removes wrong labels |
| Image decoding | `skimage.io.imread`; RGBA / grayscale crashed | Pillow `convert("RGB")` (identical pixels for RGB) | robustness only |
| File order | `os.listdir` (OS-dependent) | sorted by name | determinism |
| Feature assembly | list of per-type dicts → 3,290 f-string keys per tile → DataFrame (tens of millions of Python objects) | one `(64, 3290)` array per image, stacked | far less RAM; same CSV content. See note below |
| Label merge | in-place overwrite of the feature CSV | separate `train_labeled.csv`, atomic writes | no corrupted files on crash; idempotent |
| Margin rule | Python loop | vectorised NumPy (unit-tested equal) | same result |
| Model files | 4 loose pickles | one bundle with metadata + version checks | safer inference |
| Inference columns | positional | re-ordered by training column names | safer inference |
| Grid CSV | appended (duplicates on re-run) | rebuilt from per-split grids | idempotent |
| Plots | `plt.show()` | saved PNGs (Agg backend) | headless |
| Paths | hard-coded `../input/...` | YAML config, resolved from the repo root | portable |

**Note for the HPC report.** The Sem-1 feature assembly was a real memory hotspot. If you want to quantify it
as an "approach 0", run the original notebook 02 on a subset with `tools/profiling/profile_memory.py`-style
tracemalloc, or the resource monitor, and compare peak RSS with `cricket-detector extract` on the same images.

## Known limitation kept for comparability

In `train`, feature selection, undersampling/SMOTE, scaling and PCA are fitted on **all** labelled tiles
*before* the hold-out split (as in Sem-1). Synthetic SMOTE samples and selection information therefore leak
into the hold-out set, and the hold-out F1 is optimistic. We keep this so that the HPC speed-ups are measured
on the same workload as Sem-1. Fixing it (an `imblearn.pipeline.Pipeline` fitted inside each CV fold) is
listed as future work and must be applied to baseline and optimised runs alike.
