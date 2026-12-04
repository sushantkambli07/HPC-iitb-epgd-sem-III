import numpy as np
import pandas as pd
import streamlit as st

from showcase import charts, data, ui

FILE = "views/baseline.py"
base = data.key_run("base")
total, groups = base["total_wall_s"], base["groups"]
st_df = data.stages(base["run_id"])


def stage(name: str) -> float:
    return float(st_df.loc[st_df["stage"] == name, "wall_s"].sum())


ui.header("3 · Baseline & bottlenecks", f"The Python baseline: {total:,.0f} s ({total / 3600:.1f} h) on one core",
          "The Semester-1 code, run unchanged on all 2,282 + 576 augmented images on 28 Nov. Time was spread over "
          "four parts, and almost all of it ran on a single core.")

shares = {p: groups[p] / total * 100 for p in data.PARTS}
ui.kpis([
    (f"{shares['Model CV + fits']:.0f} %", f"model CV + fits ({groups['Model CV + fits']:,.0f} s): the SVC alone "
     f"{stage('train.cv.SVC-RBF') + stage('train.fit.SVC-RBF'):,.0f} s"),
    (f"{shares['Feature selection']:.0f} %", f"feature selection: RFE on one core ({groups['Feature selection']:,.0f} s)"),
    (f"{shares['Feature extraction']:.0f} %", f"feature extraction, one image at a time ({groups['Feature extraction']:,.0f} s)"),
    (f"{shares['File write / read']:.0f} %", f"writing and reading CSV text ({groups['File write / read']:,.0f} s)"),
    ("1.2 CPUs", "busy on average in the VTune profile: the main thread did all the work", True),
], columns=5)

ui.talking_points([
    "No single hotspot: four parts each worth 11–38 %, so one fix could never be enough (Amdahl).",
    "CSV was not a disk problem but a CPU problem: turning 600 million floats into text on one core.",
    "The CPU ÷ wall colour below shows it: extraction, RFE and the CSV stages sit at about 1, i.e. 11 of 12 "
    "hardware threads idle.",
])

left, right = st.columns([1, 1.2])
with left:
    st.markdown("**Time by part of the pipeline**")
    ui.show_chart(charts.parts_bar(groups, total))
with right:
    st.markdown("**Slowest stages** (colour and label = CPU ÷ wall: how many cores were busy)")
    ui.show_chart(charts.cpu_wall(st_df, top=10))
ui.source("final/run_history.jsonl", f"run {base['run_id']}")

st.subheader("What could parallelism alone buy? (Amdahl's law)")
st.markdown("Pick the parts you would parallelise perfectly. The rest stays serial. The chip is worth about "
            "6–7 P-cores (2 P-cores + 8 E-cores at ½–⅔ of a P-core each), not 12.")
c1, c2 = st.columns([1, 2])
with c1:
    chosen = st.multiselect("Parallelise these parts", list(data.PARTS),
                            default=["Feature extraction", "Feature selection", "Model CV + fits"], key="amd_parts")
    n_eff = st.slider("Effective cores", 1.0, 12.0, 6.5, 0.5, key="amd_n",
                      help="P-core equivalents the 12 logical CPUs are worth for this work")
    p = sum(groups[c] for c in chosen) / total
    s_eff = 1 / ((1 - p) + p / n_eff)
    ui.kpis([(f"{p:.0%}", "of the run can run in parallel"), (f"{s_eff:.2f}×", f"predicted on {n_eff:g} cores"),
             (f"{1 / (1 - p):.1f}×" if p < 1 else "∞", "ceiling with infinite cores")], columns=1)
with c2:
    ui.show_chart(charts.amdahl(p, n_eff))
st.info(f"What happened instead: **{total / data.key_run('phaseB')['total_wall_s']:.2f}×**. Parallelism alone "
        "could not get there; the biggest gains came from **removing work** (no CSV text, no internal SVC "
        "calibration, one kernel pass, RFE on a sample). Amdahl bounds the speedup of the same work, so the plan "
        "was: shrink the serial part first, then parallelise.", icon=":material/lightbulb:")

st.subheader("The first baseline: the original 326 + 64 photos")
runs = data.runs_table()
orig = runs[(runs["Command"] == "run-all") & (runs["Dataset"] == "default") & (runs["Train images"] == 326)
            & (runs["Status"] == "success") & (runs["Profiler"].isin(["not recorded", "none"]))]
if not orig.empty:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        o = orig.sort_values("Started")
        ui.show_chart(charts.hbar([f"{t:%d %b %H:%M}" for t in o["Started"]], list(o["Wall (s)"]),
                                  [f"{w:,.0f} s · F1 {f:.4f}" for w, f in zip(o["Wall (s)"], o["Hold-out F1"])],
                                  colour="#257de0", title="Wall time (s)"))
    with c2:
        med = float(np.median(o["Wall (s)"]))
        ui.kpis([(f"{med:,.0f} s", f"median of {len(o)} identical runs (12 min)"),
                 (f"{o['Wall (s)'].min():,.0f}–{o['Wall (s)'].max():,.0f} s",
                  "range: the same work, different machine state"),
                 (f"{o['Hold-out F1'].iloc[0]:.4f}", "hold-out F1 in every run: deterministic")], columns=1)
    st.caption("This set was the first target (22–27 Nov). The augmented set (×7.3 images, ×21 run time) "
               "became the real workload on 27 Nov: on it the SVC and RFE grow faster than linearly.")

with st.expander("Baseline charts from the analysis tools", icon=":material/insert_chart:"):
    c1, c2 = st.columns(2)
    with c1:
        ui.image("results/analysis/stage_breakdown.png", "Stage breakdown, original set (tools/analysis/stage_breakdown.py)")
    with c2:
        ui.image("results/analysis/amdahl_gustafson.png", "Amdahl / Gustafson (tools/analysis/amdahl_calculator.py)")
ui.doc("docs/hpc/BASELINE_RESULTS.md", title="Read: baseline results on the original set (docs/hpc/BASELINE_RESULTS.md)")
ui.doc("runbook/HPC_TECHNIQUES_PLAN.md", "## 1. Starting point: where the time goes",
       title="Read: the starting point that shaped the plan")
ui.footer(FILE)
