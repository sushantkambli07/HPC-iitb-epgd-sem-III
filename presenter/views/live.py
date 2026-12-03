import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from showcase import live, paths, ui

FILE = "views/live.py"

ui.header("6 · Live demo", "Run the detector, live, on one image",
          "This page calls the pipeline's own package: the same resize, the same 3,290 descriptors (Python or the "
          "C++/OpenMP library), the same selector → scaler → PCA → model chain, the same confidence rule and the same "
          "overlay. One image, one click: the laptop stays free for the presentation.")

ok, err = live.package_ok()
if not ok:
    ui.missing("the cricket_detector package", f"Run the app with the project's .venv (pip install -e .). Error: {err}")
    ui.footer(FILE)
    st.stop()
cpp_ok, cpp_msg = live.cpp_status()
models = [m for m in live.MODELS if paths.repo_path(m.bundle).is_file()]

c1, c2, c3 = st.columns(3)
c1.markdown(f"{'✅' if ok else '❌'} **Pipeline package** loaded")
c2.markdown(f"{'✅' if cpp_ok else '⚠️'} **C++ library:** {cpp_msg if cpp_ok else 'not built (Python only): ' + cpp_msg}")
c3.markdown(f"{'✅' if models else '❌'} **Model bundles:** {len(models)} of {len(live.MODELS)} on this machine")
if not models:
    ui.missing("artifacts/<preset>/model_bundle.joblib", "Train a preset first, e.g. "
               "cricket-detector run-all -c configs/experiments/augmented_phase_b.yaml (see Reproduce).")
    ui.footer(FILE)
    st.stop()

ui.talking_points([
    "Pick an image the model has never seen (augmented test set) and run it: 64 tiles, each classified.",
    "Use <b>Race</b> to time the Python baseline descriptors against the C++/OpenMP library on the same image: "
    "the per-image version of the 5.9× extraction speedup.",
    "On a training image the page also compares with the hand-made ground truth and with what the batch pipeline "
    "wrote for the same image, proving the live run is the pipeline's run.",
])

with st.container(border=True):
    k1, k2 = st.columns([1.2, 1])
    with k1:
        model = st.selectbox("Model", models, format_func=lambda m: m.label, key="live_model")
        settings = live.model_settings(model.config)
        st.caption(f"Preset `{model.config}` · label from **{settings['label_from']}** · margin rule "
                   f"**{'on' if settings['apply_rule'] else 'off'}** ({settings['margin']}) · features "
                   f"**{settings['dtype']}**")
        source = st.segmented_control("Image source", ["From the data set", "Upload a photo"],
                                      default="From the data set", key="live_src") or "From the data set"
    with k2:
        backends = ["C++/OpenMP", "Python (Sem-1)", "Race both"] if cpp_ok else ["Python (Sem-1)"]
        backend = st.segmented_control("Feature extraction", backends, default=backends[0], key="live_backend") \
            or backends[0]
        threads = st.slider("OpenMP threads (C++)", 1, 12, 10, key="live_threads", disabled=not cpp_ok,
                            help="The pipeline uses n_threads = -2: all logical CPUs but two (10 here).")

    image_path: Path | None = None
    annotations = None
    if source == "Upload a photo":
        up = st.file_uploader("A cricket photo (PNG or JPG)", type=["png", "jpg", "jpeg"], key="live_upload")
        if up is not None:
            folder = Path(tempfile.gettempdir()) / "cricket_presenter" / "uploads"
            folder.mkdir(parents=True, exist_ok=True)
            image_path = folder / Path(up.name).name
            image_path.write_bytes(up.getvalue())
    else:
        sets = [s for s in live.IMAGE_SETS if live.list_images(s[1], 1)]
        if not sets:
            ui.missing("images under data/raw/", "Run tools/data/prepare_data.py, or upload a photo instead.")
        else:
            s1, s2 = st.columns([1, 1.4])
            with s1:
                chosen = st.selectbox("Image set", sets, format_func=lambda s: s[0], key="live_set")
            images = live.list_images(chosen[1])
            with s2:
                image_path = st.selectbox("Image", images, format_func=lambda p: p.name, key="live_img",
                                          help=f"{len(images):,} images in {chosen[1]}")
            annotations = chosen[2]

if image_path is None:
    ui.footer(FILE)
    st.stop()

go = st.button("Run the detector on this image", type="primary", icon=":material/play_arrow:", key="live_go")
run_key = (str(image_path), model.key, backend, threads)
if go:
    results = {}
    try:
        with st.status("Running the pipeline on one image…", expanded=False) as status:
            if backend in ("C++/OpenMP", "Race both"):
                status.update(label="Extracting 64 × 3,290 features with the C++/OpenMP library…")
                results["cpp"] = live.extract(image_path, "cpp", threads)
            if backend in ("Python (Sem-1)", "Race both"):
                status.update(label="Extracting 64 × 3,290 features with the Python (Sem-1) code…")
                results["python"] = live.extract(image_path, "python")
            matrix = (results.get("cpp") or results.get("python"))[0]
            status.update(label="Loading the model and classifying 64 tiles…")
            table, model_s = live.predict(model.bundle, model.config, matrix, image_path.name)
            status.update(label="Done", state="complete")
        st.session_state["live_result"] = {"key": run_key, "results": {k: v[1] for k, v in results.items()},
                                           "table": table, "model_s": model_s,
                                           "max_diff": (abs(results["cpp"][0] - results["python"][0]).max()
                                                        if len(results) == 2 else None)}
    except Exception as exc:  # noqa: BLE001
        st.error(f"The detector failed on this image: {exc}")

res = st.session_state.get("live_result")
if not res or res["key"] != run_key:
    left, right = st.columns([1.3, 1])
    with left:
        st.image(str(image_path), caption=image_path.name, width="stretch")
    with right:
        st.info("Press **Run the detector** to classify the 64 tiles of this image.", icon=":material/touch_app:")
    ui.footer(FILE)
    st.stop()

table: pd.DataFrame = res["table"]
cells = table["label"].tolist()
times = res["results"]
k = [(f"{t:.2f} s", f"{'C++/OpenMP' if name == 'cpp' else 'Python'} feature extraction", name == "cpp")
     for name, t in times.items()]
if len(times) == 2:
    k.append((f"{times['python'] / times['cpp']:.1f}×", "C++ faster on this image (pipeline: 5.9× per image)", True))
k.append((f"{res['model_s'] * 1000:,.0f} ms", "model: selector → scaler → PCA → classifier, 64 tiles"))
counts = table["label"].map(live.CLASS_NAMES).value_counts()
k.append((" · ".join(f"{counts.get(c, 0)} {c}" for c in ("Ball", "Bat", "Stump")), "object tiles found"))
ui.kpis(k, columns=len(k))
if res.get("max_diff") is not None:
    st.caption(f"Largest difference between the Python and C++ features on this image: {res['max_diff']:.2e} "
               "(the parity test allows a relative 1e-9). First calls include library start-up; the second click is "
               "the warm timing.")

left, right = st.columns([1.3, 1])
with left:
    try:
        st.image(str(live.overlay(image_path, cells)), width="stretch",
                 caption=f"{image_path.name}: the model's labels (green Ball, red Bat, blue Stump)")
    except Exception as exc:  # noqa: BLE001
        st.image(str(image_path), caption=f"{image_path.name} (overlay failed: {exc})", width="stretch")
with right:
    st.markdown("**Predicted 8 × 8 grid** (· = Background)")
    st.dataframe(live.grid_view(cells), width="stretch")
    moved = int((table["raw"] != table["label"]).sum())
    st.caption(f"{moved} tile(s) changed by the confidence-margin rule (raw → final)." if settings["apply_rule"]
               else "Margin rule off for this preset.")

truth = live.ground_truth(annotations).get(image_path.name) if annotations else None
batch = live.pipeline_grid(model.predictions).get(image_path.name)
if truth or batch:
    st.subheader("Check against the ground truth and the batch pipeline")
    cols = st.columns(2)
    if truth:
        with cols[0]:
            agree = sum(int(a == b) for a, b in zip(cells, truth))
            st.markdown(f"**Hand-made ground truth:** {agree} of 64 tiles agree ({agree / 64:.0%}); ≠ marks the "
                        "live label where they differ")
            st.dataframe(live.grid_view(cells, truth), width="stretch")
            with st.expander("Ground truth grid"):
                st.dataframe(live.grid_view(truth), width="stretch")
    if batch:
        with cols[1]:
            same = sum(int(a == b) for a, b in zip(cells, batch))
            st.markdown(f"**The batch pipeline's output** for this image (`{model.predictions}`): "
                        f"{same} of 64 identical")
            if same == 64:
                st.success("The live run reproduces the pipeline's own result tile for tile.", icon=":material/verified:")
            else:
                st.warning("Differences can come from the extraction backend (e.g. Python features against a "
                           "C++-trained run) on boundary tiles.", icon=":material/info:")
            st.dataframe(live.grid_view(batch, cells), width="stretch")

with st.expander("Per-tile probabilities", icon=":material/table:"):
    named = table.assign(raw=table["raw"].map(live.CLASS_NAMES), label=table["label"].map(live.CLASS_NAMES))
    prob_cols = [c for c in ("Background", "Ball", "Bat", "Stump") if c in named]
    st.dataframe(named, hide_index=True, width="stretch", height=420,
                 column_config={c: st.column_config.ProgressColumn(c, format="%.3f", min_value=0, max_value=1)
                                for c in prob_cols})
ui.source("src/cricket_detector/features/ (extractor, cpp_backend)", "src/cricket_detector/inference/predictor.py",
          model.bundle)
ui.footer(FILE)
