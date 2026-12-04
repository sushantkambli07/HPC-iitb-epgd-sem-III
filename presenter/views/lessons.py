import pandas as pd
import streamlit as st

from showcase import data, ui

FILE = "views/lessons.py"

ui.header("7 · Lessons", "What broke, what surprised us, what we would tell the next team",
          "Every failure is kept in the run ledger and written up in the runbook, so the next attempt does not "
          "repeat it. Several of them changed the plan for the better.")

ui.talking_points([
    "The first wall was storage, not compute: CSV text filled the disk twice. Fixing it became a 39× speedup.",
    "Noise is real: the same Phase A code took 2× as long on battery with IDEs open. Since then we log the machine "
    "state before every run.",
    "We threw away our first B1 calibration because it moved probabilities by up to 0.45; libsvm's own pairwise "
    "method moves them by at most 0.06.",
])

tab1, tab2, tab3 = st.tabs(["Failures", "Setbacks", "Eight learnings"])
with tab1:
    st.markdown("""| What broke | Why | What we changed |
|---|---|---|
| Both full augmented runs died, after **3,406 s** and **2,446 s** | Disk full: CSV tables need ≈ 19.3 GB, 1.9 GB was free, and atomic writes need room for two copies | Binary `.npz` tables, 18.4 → 8.3 GB; later float32 |
| First C++ run stopped at 0.0 s | `CppBackendError`: the library had not been built | Built `cricket_features.dll`, as the error says |
| Second C++ run stopped at 0.2 s | `NameError: dtype`, left over from merging the C++ branch | Fixed the merge; the third run took 7,557 s |
| Every full-run VTune profile stopped early | 1,000 MB data limit; one main-thread stream fills 908–969 MB of it | Compare shares, not totals; profile long stages alone, `-data-limit=0` |
| All hardware counters read 0 | Memory Integrity (HVCI) blocks the VTune sampling driver | Software sampling only; HVCI off for one session is runbook 5a.5 |
| A 29-minute run profiled for 59 minutes | The Python process spun at exit and kept VTune collecting: a 13.3 GB result | Stopped by hand; documented as the exit spin, runbook 5a.8 |
| MPI run on the augmented set stopped at 0.1 s (4 Dec) | `AnnotationError`: image3000.png annotated twice. Without its own annotation folder the augmented set's labels had been rebuilt in `data/annotations`, next to the originals | `run_pipeline_mpi.sh` passes the augmented set's annotation and test folders; the next three runs succeeded |""")
    runs = data.runs_table()
    failed = runs[runs["Status"] == "failed"].sort_values("Started")
    if not failed.empty:
        st.markdown("**The failed runs, as the ledger recorded them**")
        st.dataframe(failed[["Started", "Run id", "Command", "Dataset", "Wall (s)", "Error"]], hide_index=True,
                     width="stretch", column_config={"Started": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
                                                     "Wall (s)": st.column_config.NumberColumn(format="%,.1f")})
with tab2:
    setbacks = [
        ("Same code, 2.04× slower", "The Phase A rerun took 6,596 s, not 3,236 s: on battery, 3.4 GB of RAM free, IDEs "
         "open. The same work cost 1.7–1.85× more CPU time."),
        ("Spin moved, not removed", "Serial OpenCV cut 892 s of its pool's spin, but OpenMP spin rose 804 → 1,711 s. The "
         "workers still wait on the serial edge + shape step."),
        ("A 23 s fit took 338 s", "Inside the shared task pool the RandomForest final fit ran 15× slower than alone. It "
         "stayed off the critical path, so the run did not wait for it."),
        ("First calibration dropped", "One sigmoid per class moved probabilities by up to 0.45. libsvm's own pairwise "
         "method moves them by at most 0.06, so we rebuilt B1 on it."),
        ("Memory fell less than planned", "Float32 tables were expected to bring the peak to ≈ 6 GB. It fell from 8.7 to "
         "7.3 GB: other copies of the data still dominate."),
        ("Faster is not always cheaper", "C++ extraction uses more CPU per image, 1.27 → 1.45 s, and train.evaluate "
         "barely moved, 31.5 → 28.2 s."),
    ]
    for i in range(0, len(setbacks), 3):
        cols = st.columns(3)
        for col, (title, body) in zip(cols, setbacks[i:i + 3]):
            with col:
                ui.card(title, f"<p>{body}</p>", kind="warn")
        st.write("")
with tab3:
    learnings = [
        ("Measure before you optimise", "Profiling ruled out Gabor hoisting (4.5 %) and found idle OpenCV threads "
         "spinning."),
        ("Remove work, then add cores", "A1, B1 and B2 simply do less work. Cores alone stop near 5–7× on this laptop."),
        ("Let Amdahl pick the order", "The critical path kept moving: extraction, SVC CV, the final fit, one CV fold."),
        ("Text formats are compute", "CSV cost 1,637 s on one core and filled the disk; float32 binary takes 19 s."),
        ("Set the correctness bar first", "Pick parity, bit-identical or an F1 gate before each change, not after."),
        ("Own every thread pool", "OpenMP, OpenCV, BLAS and joblib each start threads. Left alone they compete and spin."),
        ("A laptop is a noisy lab", "Battery and open apps changed one run by 2×. Log the machine state; use medians."),
        ("Profilers cost time too", "Our headline runs were all under VTune; clean repeats without it come next."),
    ]
    for i in range(0, len(learnings), 4):
        cols = st.columns(4)
        for n, (col, (title, body)) in enumerate(zip(cols, learnings[i:i + 4]), start=i + 1):
            with col:
                ui.card(f"{n} · {title}", f"<p>{body}</p>")
        st.write("")

ui.doc("final/RESULTS.md", "### 6.1 Storage, not compute, stopped the full augmented run first (27–28 Nov 2026)",
       title="Read: storage, not compute, stopped the first full run")
ui.doc("final/PERFORMANCE_REPORT.md", "### 6.1 What the three full augmented runs of 28–29 Nov 2026 taught us",
       title="Read: what the three full runs of 28–29 Nov taught us")
ui.doc("runbook/07_troubleshooting.md", title="Read: troubleshooting (runbook/07_troubleshooting.md)")
ui.source("final/RESULTS.md §6", "final/PERFORMANCE_REPORT.md §6", "runbook/RESULTS_LOG.md")
ui.footer(FILE)
