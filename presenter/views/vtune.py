import streamlit as st

from showcase import charts, data, ui

FILE = "views/vtune.py"
REPORT = "final/PERFORMANCE_REPORT.md"

ui.header("5 · Evidence", "Intel VTune: spin moved, it did not disappear",
          "VTune Hotspots recorded which thread and which library used the CPU in each full run. It confirmed the "
          "balance of the OpenMP loop, and it showed where the remaining waste is: threads spinning while they wait "
          "for one serial step.")

section = data.md_section(REPORT, "## 4. What VTune shows")
summary = data.md_table(section, 0)
threads = data.md_table(section, 1)
modules = data.md_table(section, 2)

ui.talking_points([
    "Python used about one core (1.2 CPUs) and even then 19 % of its CPU was OpenCV's idle pool spinning.",
    "After C++: 8.2 CPUs busy, the 9 OpenMP workers within 214–242 s of CPU each: the dynamic schedule balanced well. "
    "But they spin 59 % of their time, waiting for edge + shape, still serial in Python.",
    "A5 made OpenCV serial and removed ≈ 900 s of its spin, but OpenMP's spin doubled: the waiting moved from one pool "
    "to the other. Spin is a symptom of a serial step; the fix is A6 (remove the step), not tuning the pool.",
    "Caution: each profile stopped at VTune's 1,000 MB data limit at a different point, so compare shares, not totals.",
])

if not summary.empty:
    labels = list(summary["Run"])
    useful = [data.num(v) for v in summary["Effective (s)"]]
    spin = [data.num(v) for v in summary["Spin (s)"]]
    busy = [data.num(v) for v in summary["CPUs busy (avg)"]]
    ui.kpis([(f"{c:.1f} CPUs", f"busy on average · {lab}", i == 3) for i, (c, lab) in enumerate(zip(busy, labels))],
            columns=4)
    ui.show_chart(charts.useful_spin([f"{lab} · first {data.num(c):,.0f} s" for lab, c in
                                      zip(labels, summary["Covered (s)"])], useful, spin))
    with st.expander("What each profile covers", icon=":material/table:"):
        st.dataframe(summary.drop(columns=["VTune result"]), hide_index=True, width="stretch")
else:
    ui.missing(REPORT, "Run tools/analysis/performance_report.py.")

tab1, tab2, tab3, tab4 = st.tabs(["CPU time by thread", "CPU time by library", "Top hotspots",
                                  "What went wrong with VTune"])
with tab1:
    ui.image("final/figures/performance_report_vtune_threads.png", "CPU time by thread group, useful and spin")
    if not threads.empty:
        st.dataframe(threads, hide_index=True, width="stretch")
    st.markdown("""* **Balanced:** the 9 OpenMP workers used 214–242 s of CPU each; `schedule(dynamic, 1)` spread the 64
  tiles evenly.
* **Waiting:** they spin 59 % of their time, waiting for the serial edge + shape step in Python on the main thread.
* **Moved:** serial OpenCV (A5) removed 892 s of its pool's spin, but OpenMP spin rose 804 → 1,711 s.
* **Phase B:** the other stages got faster, so the same ≈ 1,790 s of spin became 32 % of the CPU time;
  `NtDelayExecution` (workers asleep in a wait) is the top hotspot at 28.9 %.""")
with tab2:
    ui.image("final/figures/performance_report_vtune_modules.png", "CPU time by library group")
    if not modules.empty:
        st.dataframe(modules, hide_index=True, width="stretch")
    st.caption("After Step 1 the scikit-learn trees (RFE) dominate the profiled window; Phase B's sampled RFE cuts "
               "them 4.3×, so the C++ descriptors and the waits become the largest groups.")
with tab3:
    ui.render_md(data.md_section(REPORT, "### 4.3 Top hotspots") or "")
with tab4:
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.card("The 1,000 MB data limit", "<p>Every full-run profile stopped at VTune's default data limit. 908–969 MB "
                "of it is one stream of the main thread (the user-API collector), not CPU samples (0.2–22 MB). So "
                "shortening earlier stages never gets a profile to the SVC: use <code>-data-limit=0</code> or profile "
                "<code>train</code> on its own.</p>", kind="warn")
    with c2:
        ui.card("Hardware counters read 0", "<p>The three hardware-event analyses (HPC Characterization, "
                "Microarchitecture Exploration, Performance Snapshot) returned 0 for every core metric: Windows Memory "
                "Integrity (HVCI) blocks the sampling driver. Timings yes, CPU counters no.</p>", kind="warn")
    with c3:
        ui.card("A profile that outlived its run", "<p>Microarchitecture Exploration ran 3,536 s for a 1,767 s run "
                "(59 min, 13.3 GB) and had to be stopped by hand. Profiler cost is real: profiled runs are only "
                "compared with each other.</p>", kind="warn")
    st.write("")
    ui.render_md(data.md_section(REPORT, "### 4.4 Hardware-event analyses") or "")

ui.doc("final/RESULTS.md", "### 6.6 VTune: every full-run profile stops at the same point, however long it runs (30 Nov 2026)",
       title="Read: why every full-run profile stops at the same point")
ui.doc("runbook/05a_vtune.md", title="Read: the VTune runbook (runbook/05a_vtune.md)")
ui.source(f"{REPORT} §4", "results/profiling/*/08_vtune/ (VTune results, local only)")
ui.footer(FILE)
