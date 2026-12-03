import pandas as pd
import streamlit as st

from showcase import charts, data, ui

FILE = "views/journey.py"
base, b = data.key_run("base"), data.key_run("phaseB")

ui.header("4 · Optimisation journey", "From 4.1 hours to 28 minutes in three steps",
          "Four full runs on all 2,858 augmented images, each the same five stages on the same laptop. Every "
          "step was measured against the one before and checked for correctness.")

ui.kpis([
    (f"{base['total_wall_s'] / b['total_wall_s']:.2f}×", "faster end to end (first Phase B run)", True),
    (f"−{(1 - b['total_wall_s'] / base['total_wall_s']) * 100:.1f} %",
     f"wall time: {base['total_wall_s']:,.0f} s → {b['total_wall_s']:,.0f} s"),
    ("8.52×", "with the median of the four Phase B runs (1,745 s)"),
    (f"{b['f1']:.4f}", f"hold-out F1, was {base['f1']:.4f}: inside the ±0.01 gate"),
], columns=4)

ui.talking_points([
    "Step 1 halved the run, Phase A halved it again with bit-identical results, Phase B nearly halved it once more "
    "within a quality gate set in advance.",
    "Every speedup moved the bottleneck: extraction and RFE first, then the SVC's CV folds, then one serial SVC "
    "fit, now one CV fold.",
    "Caveat to say out loud: all four runs were made under the VTune profiler, one run each; they compare with each "
    "other. Controlled timings without the profiler are still to do.",
])

st.subheader("Wall time of each full run")
ui.show_chart(charts.totals(height=280))

st.subheader("Where the time went in each run")
share = st.toggle("Show shares instead of seconds", key="jr_share")
ui.show_chart(charts.parts_stacked(data.parts_frame(), share=share))
pf = data.parts_frame().pivot(index="part", columns="run", values="seconds").reindex(data.PARTS)
pf = pf[[r.short for r in data.KEY_RUNS]]
with st.expander("Table view", icon=":material/table:"):
    st.dataframe(pf.style.format("{:,.1f}"), width="stretch")
st.caption("Each speedup moves the bottleneck: after Step 1, model CV + fits were 69 % of the run (the untouched "
           "SVC alone 67 %); after Phase B the model stage is 52 % and extraction (untouched by Phase B) 26 %.")

st.subheader("Which method saved how much")
st.markdown("Between two runs, each stage is credited to the method that acts on it; stages no method touched form "
            "the *noise* bar (the run-to-run variation of an uncontrolled laptop).")
ui.show_chart(charts.waterfall())
rows = []
for step in ("step1", "phaseA", "phaseB"):
    t = data.method_credits(step)
    t.insert(0, "Step", data.KEY[step].short)
    rows.append(t)
credits = pd.concat(rows, ignore_index=True)
st.dataframe(credits, hide_index=True, width="stretch",
             column_config={"Before (s)": st.column_config.NumberColumn(format="%,.1f"),
                            "After (s)": st.column_config.NumberColumn(format="%,.1f"),
                            "Saved (s)": st.column_config.NumberColumn(format="%,.1f"),
                            "Speedup": st.column_config.NumberColumn(format="%.2f×")})
ui.source("final/run_history.jsonl (stage times)", "mapping of methods to stages: tools/analysis/performance_report.py")

st.subheader("Methods switched on in each run")
matrix = pd.DataFrame([{"ID": mid, "What it changes": what, "Setting": setting,
                        **{data.KEY[k].short: ("✓" if k in on else "–") for k in ("base", "step1", "phaseA", "phaseB")}}
                       for mid, what, setting, on in data.METHOD_MATRIX])
st.dataframe(matrix, hide_index=True, width="stretch", height=600)
st.caption("Every method is a configuration switch, off by default, so configs/default.yaml always reproduces the "
           "baseline. A6 is built and switched off; B5 is installed and not yet measured on the real data.")

st.subheader("Each technique and the course idea behind it")
st.markdown("""| Technique | Course idea (week) | Applied to | Gain |
|---|---|---|---|
| C++/OpenMP descriptors, prefetch threads | W3–4 OpenMP, loop scheduling | extraction | 5.88× |
| Binary `.npz` tables, later float32 | W1 I/O-bound; W3 precision as a lever | feature files | 39×, then 2.84× |
| RFE trees on all cores; OpenCV serial | W3 controlling threads; loop-carried dependency | RFE, extraction | 5.24×, 1.07× |
| No calibration inside the SVC CV folds | W3 remove work first | SVC CV | 3.20× per fold |
| One task list for all folds and final fits | W3 tasking; W12 critical path | model stage | 3.15× |
| Chunked inference, parallel overlays | W1 embarrassingly parallel | predict, mark | 3.24×, 3.70× |
| 2 GB libsvm kernel cache | W1 memory hierarchy | final SVC fit | 1.24× |
| Calibrate from the CV folds (pairwise Platt) | W3 remove redundant work | final SVC fit | 3.65× |
| Label from probabilities: one kernel pass | W3 remove redundant work | inference | 2.08× |
| RFE on a sample of background tiles | W12 cost model: trees grow faster than rows | RFE | 4.38× |""")
st.caption("Per-change numbers from the step logs (runbook/RESULTS_LOG.md) and the deck's technique slide.")
ui.doc("final/RESULTS.md", "### 6.4 What changed at each step: technical and functional (21–30 Nov 2026)",
       title="Read: what changed at each step, technical and functional (final/RESULTS.md 6.4)")
ui.doc("final/PERFORMANCE_REPORT.md", "### 3.4 Every stage", title="Read: every stage in every run")
ui.footer(FILE)
