import streamlit as st

from showcase import charts, data, ui

FILE = "views/next.py"
b = data.key_run("phaseB")
stage_df = data.stages(b["run_id"])

ui.header("7 · Lessons", "Where the remaining 28 minutes go",
          "Half of the Phase B run is now the model stage, and almost all of that is one SVC cross-validation fold. "
          "Amdahl's law says exactly how much more is possible without touching it.")

fold, model = 852.0, b["groups"]["Model CV + fits"]
ui.kpis([
    (f"{model:,.0f} s", f"model CV + fits, {model / b['total_wall_s']:.0%} of the run"),
    (f"{fold:,.0f} s", "one SVC CV fold: the critical path inside the model stage", True),
    (f"≈ {model:,.0f} s", "floor of the run unless that fold gets faster"),
    (f"{b['total_wall_s'] / model:.1f}×", "the most left without making that fold faster"),
], columns=4)

ui.talking_points([
    "By Amdahl's law, unless the 852 s fold gets faster, the run cannot go below ≈ 891 s: at most 1.9× better.",
    "So the first next step is B5, Intel's oneDAL SVC: installed and faster on synthetic data, not yet measured on ours.",
    "Then honest numbers: every preset again without VTune, plugged in, medians of repeats.",
])

c1, c2 = st.columns([1, 1.1])
with c1:
    st.markdown("**Phase B, by part**")
    ui.show_chart(charts.parts_bar(b["groups"], b["total_wall_s"]))
with c2:
    st.markdown("**Phase B, slowest stages** (colour = CPU ÷ wall)")
    ui.show_chart(charts.cpu_wall(stage_df, top=8))

st.subheader("Next, in order")
items = [
    ("B5 · oneDAL SVC on the real data", "Intel's scikit-learn-intelex 2026.3.0 is installed and works with "
     "scikit-learn 1.9.1; on synthetic data the fit was 1.8× faster and prediction ≈ 13× faster. Measure it on the "
     "augmented set and run the quality gate.", "the 852 s fold"),
    ("A6 · edge + shape off the main thread", "Built and switched off. Moves the last serial descriptor step into the "
     "loader threads, so the 9 OpenMP workers stop spinning 59 % of their time.", "extraction 443 s"),
    ("Controlled timings", "Every preset again without VTune, plugged in, preflight clean: 1 warm-up + 3 repeats, "
     "median. Turns the headline into a benchmark.", "trust in the numbers"),
    ("Per-fold timing, one fewer copy", "Record each CV fold's time; remove the extra in-memory copy of the data "
     "(peak 7.3 GB, planned ≈ 6 GB).", "memory, visibility"),
    ("MPI: hybrid ranks and a rank sweep", "MPI extraction works: 1.98× with 4 Python ranks on 4 Docker nodes "
     "(4 Dec). Next: C++/OpenMP inside each rank (hybrid MPI × OpenMP), all augmented images, ranks 1 → 8.",
     "extraction, scaling study"),
    ("Two laptops", "Measure the Wi-Fi link, then split the CV folds across machines: the only way past the "
     "one-fold floor without changing the model.", "the model stage"),
]
for i in range(0, len(items), 3):
    cols = st.columns(3)
    for n, (col, (title, body, target)) in enumerate(zip(cols, items[i:i + 3]), start=i + 1):
        with col:
            ui.card(f"{n}. {title}", f"<p>{body}</p><p style='margin-top:.4rem'>{ui.chips([target])}</p>")
    st.write("")

ui.doc("final/PERFORMANCE_REPORT.md", "### 6.3 Phase B, 30 Nov 2026: 1.90× more, with the results within the gate",
       title="Read: Phase B, what it leaves for next")
ui.doc("runbook/RESULTS_LOG.md", "### Next", after="## 2026-11-30", title="Read: next steps from the results log (30 Nov)")
ui.doc("runbook/HPC_TECHNIQUES_PLAN.md", title="Read: the full HPC techniques plan")
ui.footer(FILE)
