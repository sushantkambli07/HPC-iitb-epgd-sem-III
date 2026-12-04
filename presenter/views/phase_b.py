import pandas as pd
import streamlit as st

from showcase import data, steps, ui

FILE = "views/phase_b.py"
a, b = data.key_run("phaseA"), data.key_run("phaseB")

ui.header("4 · Optimisation journey · Step 3 · Phase B · 30 Nov", "Remove work: 1.90× faster, within the gate",
          "Phase B allowed the results to move slightly, as long as every score stayed within ±0.01, a tolerance "
          "set before the run. None of its four changes adds parallelism; each one removes work.")
steps.summary("phaseB", "within the ±0.01 gate")

ui.talking_points([
    "<b>B1</b> removed the 1,616 s bottleneck: we already run five CV folds, so we fit libsvm's own pairwise Platt "
    "calibration on their decision values instead of five extra internal fits. Our version matches libsvm's to "
    "4 × 10⁻¹⁶ on the same inputs.",
    "<b>B3</b>: RFE on every object tile but only 35,000 of 130,151 background tiles: 35 % of the rows, 23 % of the "
    "time, because a tree's cost grows faster than its rows.",
    "1,529 s saved: B1 762 s, B3 537 s, B2 177 s, the rest 55 s. The hold-out F1 rose to 0.9759.",
])

c1, c2, c3, c4 = st.columns(4)
for col, (bid, title, text, gain) in zip((c1, c2, c3, c4), [
    ("B1", "Calibrate from the CV folds", "Each fold returns its one-vs-one decision values; pairwise Platt sigmoids "
     "are fitted on them and coupled into probabilities (libsvm's own method). The final SVC is one plain fit instead "
     "of six.", "final SVC fit 1,616 → 443 s (3.65×)"),
    ("B2", "Label from the probabilities", "The old prediction computed the kernel twice, once for the vote and once "
     "for the probabilities. Now the label is the most probable class: one pass over the support vectors.",
     "inference 317 → 152 s (2.08×)"),
    ("B3", "RFE on a background sample", "Every object tile plus 35,000 of the 130,151 background tiles. 181 of the "
     "250 selected features stay the same.", "RFE 695 → 159 s (4.38×)"),
    ("B4", "float32 feature tables", "Half the bytes on disk and in the stored matrix; AVX2 handles 8 float32 values "
     "per instruction instead of 4 float64.", "file I/O 55 → 19 s (2.84×)"),
]):
    with col:
        ui.card(f"{bid} · {title}", f"<p>{text}</p><p style='margin-top:.5rem'><b>{gain}</b></p>")
st.caption("B5, Intel's oneDAL SVC (scikit-learn-intelex 2026.3.0), is installed and works with scikit-learn 1.9.1; "
           "on synthetic data it fitted faster with the same accuracy and support vectors. It is not yet measured on "
           "the real data: it is the first item on What's next.")

st.subheader("The quality gate, recomputed here from the run ledger")
checks = [("CV F1 RandomForest", a["cv"]["RandomForest"], b["cv"]["RandomForest"]),
          ("CV F1 SVC-RBF", a["cv"]["SVC-RBF"], b["cv"]["SVC-RBF"]),
          ("Hold-out F1", a["f1"], b["f1"]),
          ("In-sample F1", a["in_sample"]["f1_weighted"], b["in_sample"]["f1_weighted"])]
gate = pd.DataFrame([{"Score": n, "Phase A": x, "Phase B": y, "Difference": y - x,
                      "Within ±0.01": "✅ yes" if abs(y - x) <= 0.01 else "❌ no"} for n, x, y in checks])
st.dataframe(gate, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.6f") for c in ("Phase A", "Phase B")}
             | {"Difference": st.column_config.NumberColumn(format="%+.6f")})
passed = all(abs(y - x) <= 0.01 for _, x, y in checks)
st.markdown(f"**Gate: {'PASS' if passed else 'FAIL'}** — the same check as `tools/analysis/quality_gate.py`, which "
            "also compares the predictions tile by tile:")
gate_md = data.read_text("results/augmented_phase_b/augmented_all/quality_gate.md")
if gate_md:
    with st.expander("The quality-gate report: which tiles changed label", icon=":material/rule:", expanded=False):
        ui.render_md(gate_md)
else:
    st.caption("5,500 of 182,912 tiles (3.0 %) change final label, 98.6 % of them to or from Background; 181 of 250 "
               "selected features unchanged (report: results/augmented_phase_b/augmented_all/quality_gate.md).")

steps.credits("phaseB")
ui.kpis([
    ("852 s", "slowest SVC CV fold: 96 % of the 891 s model stage, the new critical path"),
    ("6.2 of 12", "logical CPUs busy in the model stage (was 4.2): no task runs alone at the end any more"),
    ("1.85 GB", "training feature file (float32), was 3.68 GB float64 and 8.5 GB as CSV"),
], columns=3)
ui.doc("runbook/RESULTS_LOG.md", "### Each change", after="## 2026-11-30",
       title="Read: each Phase B change against its estimate (results log, 30 Nov)")
ui.doc("runbook/RESULTS_LOG.md", "### What we learned", after="## 2026-11-30",
       title="Read: what Phase B taught us (results log, 30 Nov)")
ui.doc("final/RESULTS.md", "### 6.5 Phase B: 1.90× faster again, results within the quality gate (30 Nov 2026)",
       title="Read: Phase B learnings (final/RESULTS.md 6.5)")
ui.footer(FILE)
