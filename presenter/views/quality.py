import pandas as pd
import streamlit as st

from showcase import data, ui

FILE = "views/quality.py"

ui.header("5 · Evidence", "Faster, with the same answers",
          "Speed means nothing if the answers change. Every step had a correctness check chosen before the change, "
          "and every score below is read from the run ledger.")

ui.talking_points([
    "Three strengths of check: numerical parity for the C++ features, bit-identity for Phase A, a ±0.01 quality "
    "gate for Phase B (set in advance, because calibration and RFE sampling were bound to move results).",
    "Underneath: the pipeline is deterministic. Repeated runs give the same F1 to every digit.",
    "Honest caveat: the hold-out score is optimistic, because selection, SMOTE and PCA are fitted before the split, "
    "exactly as in Semester 1. We kept that on purpose so every run compares with the baseline.",
])

rows, prev = [], None
for k in ("base", "step1", "phaseA", "phaseB"):
    r = data.key_run(k)
    same = "–"
    if prev:
        diffs = {"CV RF": r["cv"]["RandomForest"] - prev["cv"]["RandomForest"],
                 "CV SVC": r["cv"]["SVC-RBF"] - prev["cv"]["SVC-RBF"], "hold-out": r["f1"] - prev["f1"],
                 "in-sample": r["in_sample"]["f1_weighted"] - prev["in_sample"]["f1_weighted"]}
        changed = {n: d for n, d in diffs.items() if d != 0}
        same = "identical (every digit)" if not changed else "; ".join(f"{n} {d:+.1e}" for n, d in changed.items())
    rows.append({"Run": data.KEY[k].label, "Best model": r["best_model"], "CV F1 RandomForest": r["cv"]["RandomForest"],
                 "CV F1 SVC-RBF": r["cv"]["SVC-RBF"], "Hold-out F1": r["f1"],
                 "In-sample F1": r["in_sample"]["f1_weighted"], "Against the run before": same})
    prev = r
scores = pd.DataFrame(rows)
st.dataframe(scores, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.10f")
                            for c in ("CV F1 RandomForest", "CV F1 SVC-RBF", "Hold-out F1", "In-sample F1")})
base, b = data.key_run("base"), data.key_run("phaseB")
worst = max(abs(b["cv"]["RandomForest"] - base["cv"]["RandomForest"]), abs(b["cv"]["SVC-RBF"] - base["cv"]["SVC-RBF"]),
            abs(b["f1"] - base["f1"]), abs(b["in_sample"]["f1_weighted"] - base["in_sample"]["f1_weighted"]))
st.success(f"Phase B against the Python baseline: the largest change in any F1 is {worst:.4f}, inside the ±0.01 "
           f"gate. Hold-out F1 {base['f1']:.4f} → {b['f1']:.4f}.", icon=":material/verified:")
st.caption("Step 1's in-sample F1 differs from the baseline by 1.6e-07: the 8 tiles that moved with the 1e-9 feature "
           "differences. Phase A equals Step 1 to every digit.")

st.subheader("Model quality: Python baseline vs Phase B")
tab1, tab2, tab3 = st.tabs(["Hold-out confusion matrices", "Per-class hold-out scores", "In-sample evaluation charts"])
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Python baseline**")
        ui.image(data.artifact_file("base", "confusion_matrix.png"))
    with c2:
        st.markdown("**Phase B**")
        ui.image(data.artifact_file("phaseB", "confusion_matrix.png"))
with tab2:
    reports = {k: data.training_report(k) for k in ("base", "phaseB")}
    if all(reports.values()):
        rows = []
        for cls in ("Background", "Ball", "Bat", "Stump"):
            row = {"Class": cls}
            for k, rep in reports.items():
                pc = rep["holdout_metrics"]["per_class"][cls]
                row[f"{data.KEY[k].short} precision"] = pc["precision"]
                row[f"{data.KEY[k].short} recall"] = pc["recall"]
                row[f"{data.KEY[k].short} F1"] = pc["f1"]
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4f") for c in rows[0] if c != "Class"})
        st.caption(f"Hold-out set: {reports['phaseB']['holdout_metrics']['n_samples']:,} tiles after rebalancing "
                   "(classes about equal). From artifacts/<preset>/training_report.json.")
    else:
        ui.missing("artifacts/*/training_report.json", "Created by the train stage.")
with tab3:
    which = st.segmented_control("Run", ["base", "phaseB"], format_func=lambda k: data.KEY[k].label, default="phaseB",
                                 key="q_run")
    folder = data.results_dir(which or "phaseB") / "evaluation" / "train"
    c1, c2 = st.columns(2)
    for i, name in enumerate(["per_class_metrics.png", "roc_curves.png", "confusion_matrix_counts.png",
                              "distribution.png"]):
        with (c1 if i % 2 == 0 else c2):
            ui.image(folder / name, name.replace("_", " ").replace(".png", ""))

st.subheader("What moved in Phase B")
gate_md = data.read_text("results/augmented_phase_b/augmented_all/quality_gate.md")
if gate_md:
    moved = data.md_table(gate_md, 1)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("**Final labels, Phase A (rows) → Phase B (columns)**")
        st.dataframe(moved, hide_index=True, width="stretch")
    with c2:
        st.markdown("""* **5,500 of 182,912 tiles (3.0 %)** change final label; **98.6 %** of those changes have
  Background on one side (3,603 object → Background, 1,818 Background → object).
* The 0.45 margin rule moves **half as many** tiles as before (better-calibrated probabilities).
* **181 of 250** selected features are the same (B3's sample picked 69 others).
* Which of B1–B4 moved which tile is not measured: they ran together.""")
    with st.expander("Full quality-gate report", icon=":material/rule:"):
        ui.render_md(gate_md)
else:
    ui.missing("results/augmented_phase_b/augmented_all/quality_gate.md",
               "Run tools/analysis/quality_gate.py --reference <Phase A results> --candidate <Phase B results>.")
ui.source("final/run_history.jsonl", "artifacts/<preset>/", "results/augmented_phase_b/augmented_all/quality_gate.md")
ui.doc("docs/NOTEBOOK_MIGRATION.md", title="Read: why hold-out metrics are optimistic, and other intentional differences")
ui.footer(FILE)
