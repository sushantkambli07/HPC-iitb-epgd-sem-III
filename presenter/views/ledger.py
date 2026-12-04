import pandas as pd
import streamlit as st

from showcase import charts, data, paths, ui

FILE = "views/ledger.py"

df = data.runs_table()
ui.header("2 · How we measured", f"{len(df)} recorded runs in ten days",
          "Every <code>cricket-detector</code> command appends one line to <code>final/run_history.jsonl</code>. "
          "This page is that ledger: filter it, then open any run to see where its time went.")
if df.empty:
    ui.missing("final/run_history.jsonl")
    st.stop()

prof = df["Profiler"].value_counts()
profiled = df[~df["Profiler"].isin(["none", "not recorded"])]
orig = df[(df["Command"] == "run-all") & (df["Dataset"] == "default") & (df["Train images"] == 326)
          & (df["Status"] == "success")]
orig_f1 = sorted(orig["Hold-out F1"].dropna().round(4).unique())
det_value = f"{len(orig)} × {orig_f1[0]:.4f}" if len(orig_f1) == 1 else f"{len(orig_f1)} different F1"
ui.kpis([
    (f"{len(df)}", f"runs from {df['Started'].min():%d %b} to {df['Started'].max():%d %b %Y}"),
    (f"{(df['Command'] == 'run-all').sum()}", "complete five-stage pipelines (run-all)"),
    (f"{len(profiled)}", " · ".join(f"{v} {k}" for k, v in prof.items() if k not in ("none", "not recorded"))),
    (f"{(df['Status'] == 'failed').sum()}", "failed runs, each with its error kept (disk full, start-up errors)"),
    (det_value, f"full runs on the original 326 + 64 photos, {orig['Wall (s)'].min():,.0f}–"
                f"{orig['Wall (s)'].max():,.0f} s, one F1: the pipeline is deterministic"),
], columns=5)

ui.talking_points([
    "25 complete pipelines; the rest are single stages, data checks and profiling sessions.",
    "On the original 326 photos the Python pipeline took 608 to 1,733 s depending on machine state, yet the F1 "
    "was 0.9014 every time: timing noise is large, the computation is deterministic.",
    "Failures are kept on purpose: two disk-full crashes and two start-up errors shaped the plan.",
])

with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1.3])
    commands = sorted(df["Command"].unique(), key=lambda c: (c != "run-all", c))
    with f1:
        pick_cmd = st.pills("Command", commands, selection_mode="multi", default=commands, key="led_cmd")
    with f2:
        pick_ds = st.pills("Dataset", sorted(df["Dataset"].unique()), selection_mode="multi",
                           default=sorted(df["Dataset"].unique()), key="led_ds")
    with f3:
        pick_st = st.pills("Status", ["success", "failed"], selection_mode="multi", default=["success", "failed"],
                           key="led_st")
    with f4:
        pick_pf = st.pills("Profiler", sorted(df["Profiler"].unique()), selection_mode="multi",
                           default=sorted(df["Profiler"].unique()), key="led_pf")
view = df[df["Command"].isin(pick_cmd or []) & df["Dataset"].isin(pick_ds or []) & df["Status"].isin(pick_st or [])
          & df["Profiler"].isin(pick_pf or [])].sort_values("Started", ascending=False)

ui.show_chart(charts.timeline(view))
st.dataframe(
    view.drop(columns=["CLI", "Error"]), hide_index=True, width="stretch", height=380,
    column_config={
        "Started": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
        "Wall (s)": st.column_config.NumberColumn(format="%,.1f"),
        "Hold-out F1": st.column_config.NumberColumn(format="%.4f"),
        "Peak RSS (GB)": st.column_config.NumberColumn(format="%.1f"),
    })
st.caption(f"{len(view)} of {len(df)} runs shown. Times are local (from the run id).")

st.subheader("Open a run")
key_ids = {r.run_id: r.label for r in data.KEY_RUNS}
options = list(view["Run id"])
default = next((i for i, rid in enumerate(options) if rid == data.KEY["phaseB"].run_id), 0)
if not options:
    st.stop()
rid = st.selectbox("Run", options, index=default, key="led_run",
                   format_func=lambda r: f"{r}" + (f"  ·  {key_ids[r]}" if r in key_ids else ""))
r = data.run(rid)
row = df[df["Run id"] == rid].iloc[0]
c1, c2 = st.columns([1, 1.4])
with c1:
    st.markdown(f"**Command**  \n`{r.get('cli', '')}`")
    st.markdown(f"**Status:** {row['Status']}" + (f" — `{r.get('error')}`" if r.get("error") else ""))
    images = r.get("images") or {}
    st.markdown(f"**Dataset:** {r.get('dataset')} · {images.get('train') or '–'} train + {images.get('test') or '–'} "
                f"test images · **Profiler:** {row['Profiler']}")
    m = r.get("machine") or {}
    st.markdown(f"**Machine:** {m.get('logical_cores')} logical CPUs, {m.get('ram_gb')} GB, Python {m.get('python')}, "
                f"commit `{m.get('git_commit')}`")
    if r.get("f1") is not None:
        cv = r.get("cv") or {}
        st.markdown(f"**Scores:** hold-out F1 {r['f1']:.4f} · CV " +
                    " · ".join(f"{k} {v:.4f}" for k, v in cv.items()))
    groups = r.get("groups") or {}
    if groups and r.get("total_wall_s"):
        g = pd.DataFrame({"Part": list(groups), "Seconds": list(groups.values())})
        g["Share"] = g["Seconds"] / r["total_wall_s"] * 100
        st.dataframe(g, hide_index=True, width="stretch",
                     column_config={"Seconds": st.column_config.NumberColumn(format="%,.1f"),
                                    "Share": st.column_config.ProgressColumn(format="%.1f %%", min_value=0,
                                                                             max_value=100)})
with c2:
    st_df = data.stages(rid)
    if not st_df.empty:
        st.markdown(f"**Stages** ({r.get('total_wall_s', 0):,.1f} s in total; colour = CPU ÷ wall)")
        ui.show_chart(charts.cpu_wall(st_df), key=f"cw_{rid}")
summary = paths.REPO / (r.get("run_dir") or "") / "summary.md"
if r.get("run_dir") and summary.is_file():
    with st.expander("This run's own summary.md", icon=":material/description:"):
        ui.render_md(summary.read_text(encoding="utf-8", errors="replace"), summary.parent)
ui.source("final/run_history.jsonl", "results/<preset>/runs/<run_id>/summary.md")
ui.footer(FILE)
