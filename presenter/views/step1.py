import streamlit as st

from showcase import charts, data, steps, ui

FILE = "views/step1.py"

ui.header("4 · Optimisation journey · Step 1 · 28 Nov", "C++/OpenMP extraction, binary tables, RFE on all cores",
          "Three independent changes to the three serial parts: the descriptors moved to a C++ library with an OpenMP "
          "loop over tiles, the feature tables became binary, and the forest inside RFE got every core.")
steps.summary("step1", "identical to the baseline")

ui.talking_points([
    "Same numbers first: the C++ copies NumPy's summation, binning and percentile rules with FMA off, so features "
    "match Python to 1e-9. 8 of 182,912 tiles moved, all on a decision boundary; F1 identical.",
    "Faster, not cheaper: CPU time per image went <i>up</i> (1.27 → 1.45 s) while wall time fell 5.9×.",
    "Amdahl warned us at once: with these three parts at zero the run could not go below 6,695 s, because the "
    "untouched SVC was now 67 % of it.",
])

tab1, tab2, tab3 = st.tabs(["C++ / OpenMP descriptors (5.88×)", "Binary feature tables (39×)",
                            "RFE on all cores (5.24×)"])
with tab1:
    c1, c2 = st.columns([1.05, 1])
    with c1:
        st.code("""// cpp/src/cricket_features.cpp, called from Python via ctypes
#pragma omp parallel for schedule(dynamic, 1) num_threads(n)
for (int t = 0; t < 64; ++t) {          // the 64 tiles of one image
    hog(); lbp(); hsv_color(); stats(); gabor();   // 3,276 values
}
// ctypes releases the GIL during the call
// edge + shape (14 values) stay in Python/OpenCV: the serial part""", language="cpp")
        ui.kpis([("5.9 img/s", "train extraction, was 1.0"), ("10 threads", "n_threads: -2 = all but two "
                 "(left for the 2 prefetch threads)"), ("214–242 s", "CPU per OpenMP worker in VTune: balanced")],
                columns=3)
    with c2:
        ui.card("Same numbers", "<p>Copies NumPy's pairwise summation, histogram binning, Python-style modulo and "
                "percentile interpolation; built with fused multiply-add off. Parity test: every feature within a "
                "relative 1e-9 (<code>cpp/tests/test_parity.py</code>).</p>")
        st.write("")
        ui.card("Faster kernels", "<p>Gabor via FFT: 22.6 → 2.5 ms per tile (kernel spectra once, two real "
                "responses per inverse FFT). LBP with lookup tables 2.8×; statistics with nth_element instead of a "
                "full sort 2.9×.</p>")
        st.write("")
        ui.card("Overlap", "<p>Two prefetch threads decode and resize the next images while the current one is "
                "computed: the main thread waited only 17.5 s for images in the whole run.</p>")
    ui.doc("cpp/README.md", "## What is in C++ and why", title="Read: what is in C++ and how parity is kept")
with tab2:
    c1, c2 = st.columns([1, 1.1])
    with c1:
        ui.show_chart(charts.hbar(["CSV text", "float64 binary (.npz)", "float32 binary (Phase B)"], [3.74, 1.68, 0.84],
                                  ["3.74 MB", "1.68 MB", "0.84 MB"], title="MB per image (64 × 3,290 numbers)",
                                  height=220))
    with c2:
        st.markdown("""* One image is **210,560 numbers**. As CSV text that is 3.74 MB; as float32 binary 0.84 MB.
* Writing CSV ran at **13–16 MB/s** on a disk that writes ≈ 400 MB/s: the cost was **formatting text on one
  core**, not the disk.
* `.npz` binary tables: file write / read **1,637 s → 42 s (39×)**, feature files **18.4 → 8.3 GB**, and the
  floats come back bit for bit.
* The CSV tables were also what filled the disk and crashed the first two full runs (Failures page).""")
with tab3:
    st.markdown("""* RFE removes 20 features per round over 13 rounds, and each round needs the previous ranking: a
  **loop-carried dependency** (the week-3 example of a loop you cannot parallelise).
* Inside each round the forest's **50 trees are independent**, so the forest got every core
  (`rfe_n_jobs: -1`): **8.9 CPUs busy**, the **same 250 features** selected.
* `train.selection`: **3,630 s → 693 s (5.24×)**.""")
    sel = [data.stages(data.KEY[k].run_id) for k in ("base", "step1")]
    ratios = [float((s.loc[s.stage == "train.selection", "cpu_s"] / s.loc[s.stage == "train.selection", "wall_s"]).iloc[0])
              for s in sel]
    ui.kpis([(f"{ratios[0]:.1f} → {ratios[1]:.1f}", "logical CPUs busy in RFE (CPU ÷ wall, from the run ledger)")],
            columns=1)

steps.credits("step1")
st.info("**Amdahl, again:** with extraction, file I/O and RFE at zero time the run could still not go below 6,695 s "
        "(2.2× at most), because the SVC, which Step 1 did not touch, was now two-thirds of the run. That set "
        "the target of Phase A.", icon=":material/functions:")
ui.doc("runbook/RESULTS_LOG.md", "### Stage times (`run.json`)", after="## 2026-11-28",
       title="Read: the 28 Nov results log, stage times")
ui.doc("runbook/RESULTS_LOG.md", "### Results check", after="## 2026-11-28", title="Read: the 28 Nov results check")
ui.doc("final/RESULTS.md", "### 6.2 VTune on all augmented images: Python vs the C++/OpenMP pipeline (28 Nov 2026)",
       title="Read: learnings of Step 1 (final/RESULTS.md 6.2)")
ui.footer(FILE)
