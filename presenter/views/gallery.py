import pandas as pd
import streamlit as st

from showcase import live, paths, ui

FILE = "views/gallery.py"

ui.header("6 · Live demo", "Before / after: the same test images, three pipelines",
          "The overlays each full run drew for the 576 augmented test images (labels the model never trained on). "
          "Step 1 and Phase A gave the same answers; Phase B moved about 3 % of tiles, almost all at the edge of an "
          "object. Pick an image, or jump to the ones that changed most.")

RUNS = [("base", "Python baseline", "results/augmented_all"),
        ("phaseA", "Step 1 / Phase A (bit-identical)", "results/augmented_optimised/augmented_all"),
        ("phaseB", "Phase B", "results/augmented_phase_b/augmented_all")]
present = [(k, label, folder) for k, label, folder in RUNS if (paths.repo_path(folder) / "marked" / "test").is_dir()]
if not present:
    ui.missing("results/<preset>/marked/test/", "Created by the mark stage of each full run (run-all).")
    ui.footer(FILE)
    st.stop()

grids = {k: live.pipeline_grid(f"{folder}/predictions") for k, _, folder in present}
test_names = sorted(n for n in next(iter(grids.values())) if (paths.repo_path(present[0][2]) / "marked" / "test" /
                                                              f"marked_{n}").is_file())


def changed(a: str, b: str, name: str) -> int:
    ga, gb = grids.get(a, {}).get(name), grids.get(b, {}).get(name)
    return sum(int(x != y) for x, y in zip(ga, gb)) if ga and gb else 0


rows = [{"Image": n,
         "Tiles changed, baseline → Phase B": changed("base", "phaseB", n),
         "Tiles changed, Phase A → Phase B": changed("phaseA", "phaseB", n),
         "Object tiles (Phase B)": sum(int(c != 0) for c in grids.get("phaseB", {}).get(n, []))}
        for n in test_names]
table = pd.DataFrame(rows)

ui.talking_points([
    "Left to right: the same image through the baseline, Step 1 / Phase A and Phase B. The colours are the model's "
    "labels: green Ball, red Bat, blue Stump.",
    "Step 1 and Phase A are bit-identical, so they share one column.",
    "Changes in Phase B sit at object borders: 98.6 % of the changed tiles have Background on one side.",
])

if not table.empty:
    ui.kpis([
        (f"{len(table):,}", "augmented test images, overlays from each run"),
        (f"{(table['Tiles changed, baseline → Phase B'] > 0).sum():,}", "images with any tile changed, baseline → Phase B"),
        (f"{table['Tiles changed, baseline → Phase B'].sum():,}", f"tiles changed of {len(table) * 64:,} "
         f"({table['Tiles changed, baseline → Phase B'].sum() / (len(table) * 64):.1%})"),
        (f"{table['Tiles changed, Phase A → Phase B'].sum():,}", "of them already in Phase A → Phase B"),
    ], columns=4)

with st.container(border=True):
    f1, f2, f3 = st.columns([1.2, 1, 1.6])
    with f1:
        order = st.segmented_control("Show", ["Most changed first", "Most objects first", "By name"],
                                     default="Most changed first", key="gal_order") or "Most changed first"
    with f2:
        only_changed = st.toggle("Only images that changed", key="gal_changed")
    view = table.copy()
    if only_changed:
        view = view[view["Tiles changed, baseline → Phase B"] > 0]
    sort_col = {"Most changed first": "Tiles changed, baseline → Phase B", "Most objects first": "Object tiles (Phase B)"}
    if order in sort_col:
        view = view.sort_values([sort_col[order], "Image"], ascending=[False, True])
    names = list(view["Image"])
    with f3:
        if not names:
            st.info("No image matches.")
            ui.footer(FILE)
            st.stop()
        if st.session_state.get("gal_pick") not in names:
            st.session_state["gal_pick"] = names[0]
        pick = st.selectbox("Image", names, key="gal_pick",
                            format_func=lambda n: f"{n}  ·  {int(table.loc[table.Image == n].iloc[0, 1])} tiles changed")

cols = st.columns(len(present))
for col, (k, label, folder) in zip(cols, present):
    with col:
        st.markdown(f"**{label}**")
        ui.image(paths.repo_path(folder) / "marked" / "test" / f"marked_{pick}")
        g = grids.get(k, {}).get(pick)
        if g:
            counts = pd.Series(g).map(live.CLASS_NAMES).value_counts()
            st.caption(" · ".join(f"{counts.get(c, 0)} {c}" for c in ("Ball", "Bat", "Stump")) +
                       (f" · {changed('base', k, pick)} tiles differ from the baseline" if k != "base" else ""))

if "base" in grids and "phaseB" in grids and grids["base"].get(pick) and grids["phaseB"].get(pick):
    with st.expander("Label grids side by side (≠ = differs from the baseline)", icon=":material/grid_on:"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Python baseline**")
            st.dataframe(live.grid_view(grids["base"][pick]), width="stretch")
        with c2:
            st.markdown("**Phase B**")
            st.dataframe(live.grid_view(grids["phaseB"][pick], grids["base"][pick]), width="stretch")

original = paths.repo_path("data/raw/augmented/test") / pick
if original.is_file():
    with st.expander("The original photo, without labels", icon=":material/image:"):
        st.image(str(original), width="stretch")

with st.expander("All test images and how many tiles changed", icon=":material/table:"):
    st.dataframe(view, hide_index=True, width="stretch", height=360)
ui.source(*(f"{folder}/marked/test/" for _, _, folder in present), "results/<preset>/predictions/grid_test.csv")
ui.footer(FILE)
