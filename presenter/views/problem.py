import pandas as pd
import streamlit as st

from showcase import live, ui

FILE = "views/problem.py"

ui.header("1 · The problem", "Label every tile of a cricket photo",
          "Our Semester-1 detector cuts each photo into an 8 × 8 grid and labels every tile as ball, bat, stump or "
          "background, using hand-crafted features and classical models. The capstone kept <i>what</i> it computes "
          "and made the whole pipeline run faster.")

ui.flow([
    ("Extract", "Resize to 800 × 600, cut into 8 × 8 = 64 tiles, compute <b>3,290 descriptors</b> per tile", True),
    ("Label", "Attach the class of every tile from the annotation grid", False),
    ("Train", "SelectKBest → RFE → SMOTE → scale → PCA → 5-fold CV: RandomForest vs RBF SVC", True),
    ("Predict", "Label every tile, apply the 0.45 confidence-margin rule, write the 8 × 8 grid", False),
    ("Mark", "Draw the predicted labels on every test image", False),
])

ui.kpis([
    ("2,858", "augmented images: 2,282 train + 576 test, from 326 + 64 original photos"),
    ("182,912", "tiles to label in one full run (2,858 × 64)"),
    ("3,290", "features per tile: HOG, LBP, HSV colour, Gabor, statistics, edge, shape"),
    ("4 classes", "Background 0 · Ball 1 · Bat 2 · Stump 3; ≈ 89 % of training tiles are Background"),
], columns=4)

ui.talking_points([
    "One full run touches 182,912 tiles × 3,290 numbers: about 600 million floats. That volume is why "
    "extraction, storage and feature selection all mattered.",
    "Training is classical ML on CPUs (scikit-learn): no GPU code, so the course's CPU techniques apply directly.",
    "The answer format is fixed by the course: one 8 × 8 label grid per image (<code>group_03_output.csv</code>).",
])

st.subheader("What a labelled image looks like")
sets = [s for s in live.IMAGE_SETS if s[2] and live.list_images(s[1], limit=1)]
if not sets:
    ui.missing("Annotated training images", "They are git-ignored; run `cricket-detector prepare-data` (README).")
else:
    c1, c2 = st.columns([1, 2])
    with c1:
        set_label = st.selectbox("Image set", [s[0] for s in sets], key="prob_set")
        folder, ann = next((s[1], s[2]) for s in sets if s[0] == set_label)
        gt = live.ground_truth(ann)
        images = [p for p in live.list_images(folder) if p.name in gt and any(gt[p.name])][:400]
        name = st.selectbox("Image", [p.name for p in images], key="prob_img")
    if images:
        path = next(p for p in images if p.name == name)
        cells = gt[name]
        left, right = st.columns([1.5, 1])
        with left:
            try:
                st.image(str(live.overlay(path, cells)),
                         caption="Ground truth drawn with the pipeline's marker: green Ball, red Bat, blue Stump")
            except Exception as exc:  # noqa: BLE001
                st.image(str(path), caption=f"{name} (overlay unavailable: {exc})")
        with right:
            grid = pd.DataFrame([[live.CLASS_NAMES[c] if c else "·" for c in cells[r * 8:(r + 1) * 8]]
                                 for r in range(8)], index=range(1, 9), columns=range(1, 9))
            st.markdown("**The 8 × 8 label grid** (rows top → bottom, columns left → right; · = Background)")
            st.dataframe(grid, width="stretch")
            counts = pd.Series(cells).map(live.CLASS_NAMES).value_counts()
            st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()))

st.subheader("The 3,290 features of one tile")
sizes = {"hog": 3168, "lbp": 28, "hsv_color": 57, "edge": 9, "shape": 5, "stats": 7, "gabor": 16}
try:
    from cricket_detector.features.descriptors import DESCRIPTOR_SIZES
    sizes = dict(DESCRIPTOR_SIZES)
except Exception:  # noqa: BLE001
    pass
rows = [
    ("hog", "Histogram of oriented gradients (skimage, L2-Hys)", "shape outline: bat edges, stump verticals", "C++"),
    ("lbp", "Uniform local binary patterns, 2 scales", "texture: grass, pitch, ball seam", "C++"),
    ("hsv_color", "HSV histograms and colour moments", "colour: red ball, pale bat", "C++"),
    ("stats", "Mean, std, median, percentiles", "brightness and contrast", "C++"),
    ("gabor", "8 Gabor kernels (21 × 21), mean and std", "oriented texture at several scales", "C++ (FFT)"),
    ("edge", "Canny + Sobel edge density", "how much structure a tile holds", "Python / OpenCV"),
    ("shape", "Otsu threshold + contour statistics", "blob size and roundness", "Python / OpenCV"),
]
table = pd.DataFrame([{"Descriptor": n, "Values": sizes.get(n), "What it is": what, "What it captures": why,
                       "Computed in (after Step 1)": where} for n, what, why, where in rows])
st.dataframe(table, hide_index=True, width="stretch",
             column_config={"Values": st.column_config.NumberColumn(format="%d")})
st.caption(f"Total {sum(sizes.values()):,} values per tile. HOG is 96 % of the numbers; LBP and colour were the "
           "most expensive to compute in Python (Profiler evidence page).")

c1, c2 = st.columns(2)
with c1:
    ui.card("The training chain (unchanged from Semester 1)", """<ul>
<li><b>SelectKBest</b> keeps 500 of 3,290 features (ANOVA F-test)</li>
<li><b>RFE</b> with a 50-tree random forest keeps 250</li>
<li><b>Under-sample</b> the background, <b>BorderlineSMOTE</b> the rest</li>
<li><b>RobustScaler</b> → <b>PCA</b> keeping 95 % of the variance</li>
<li>Stratified 80 / 20 split, <b>5-fold CV</b> of RandomForest and RBF SVC; the best (SVC) is refitted</li>
<li>Prediction: a tile whose top two class probabilities are within <b>0.45</b> becomes Background</li></ul>""")
with c2:
    ui.card("Why the volume hurts", """<ul>
<li>One image = 64 × 3,290 = <b>210,560 numbers</b></li>
<li>As CSV text that is <b>3.74 MB per image</b>; float64 binary 1.68 MB; float32 0.84 MB</li>
<li>Full set as CSV: features + labelled copy ≈ <b>19.3 GB</b> on a disk with 1.9 GB free</li>
<li>Training matrix: 146,048 tiles × 3,290 → <b>3.8 GB</b> per float64 copy, 15.7 GB of RAM in total</li></ul>""",
            kind="warn")

ui.source("src/cricket_detector/features/descriptors.py", "cpp/README.md", "final/RESULTS.md §6.1")
ui.doc("docs/DATA.md", title="Read: the dataset, annotation format and data cautions (docs/DATA.md)")
ui.doc("docs/NOTEBOOK_MIGRATION.md", title="Read: how the Sem-1 notebooks became this package (docs/NOTEBOOK_MIGRATION.md)")
ui.footer(FILE)
