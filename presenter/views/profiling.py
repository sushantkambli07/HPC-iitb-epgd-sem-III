import re

import pandas as pd
import streamlit as st

from showcase import charts, data, paths, ui

FILE = "views/profiling.py"

ui.header("3 · Baseline & bottlenecks", "The time was inside libraries, not our loops",
          "Profilers from cheap to deep told us where the time went inside each stage, what <i>not</i> to optimise, "
          "and one problem nobody had guessed: idle thread pools spinning.")

ui.kpis([
    ("LBP 26 %", "largest descriptor per image, then HSV colour and HOG (18 % each), Gabor 16 %"),
    ("4.5 %", "of Gabor is building its kernels: the planned hoisting would save little, so it was dropped"),
    ("1.2 CPUs", "busy in the Python run: NumPy 24 %, scikit-image 19 %, interpreter 14 %, OpenCV 13 %"),
    ("19 %", "of the CPU time was OpenCV's idle pool spinning on 11 threads for ≈ 1 s of real work", True),
], columns=4)

ui.talking_points([
    "\"Predicted not to help, measured to confirm\": line_profiler showed <code>cv2.filter2D</code> is 64–68 % of "
    "Gabor and kernel construction only 4.5 %, so we did not spend time hoisting it.",
    "VTune found the surprise: OpenCV's own thread pool spinning while the Python main thread did all the work.",
    "We measured the profilers too: cProfile added 7 %, tracemalloc 3.5×. Profiled timings are compared only "
    "with each other.",
])

tab1, tab2, tab3, tab4 = st.tabs(["Descriptor micro-benchmark", "cProfile & line_profiler", "py-spy flame graph",
                                  "VTune on the Python run"])
with tab1:
    text = data.read_text("results/profiles/descriptor_benchmark.md")
    if text:
        rows = []
        for line in text.splitlines():
            m = re.match(r"^\s*(.+?)\s+(per tile|per image)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
            if m:
                rows.append({"step": m.group(1).replace("descriptor: ", ""), "scope": m.group(2),
                             "ms per image": float(m.group(4)), "share %": float(m.group(5))})
        df = pd.DataFrame(rows)
        c1, c2 = st.columns([1.3, 1])
        with c1:
            ui.show_chart(charts.hbar(list(df["step"]), list(df["ms per image"]),
                                      [f"{v:,.0f} ms · {s:.1f} %" for v, s in zip(df["ms per image"], df["share %"])],
                                      title="Milliseconds per image (Python baseline)"))
        with c2:
            st.caption(text.splitlines()[0])
            st.dataframe(df, hide_index=True, width="stretch")
            st.caption("Indicative (a few images, few repeats). The slide's version (21 Nov, 2 images × 3 repeats) "
                       "has the same order: LBP, colour, HOG, Gabor, resize. Tool: tools/profiling/descriptor_benchmark.py")
    else:
        ui.missing("results/profiles/descriptor_benchmark.md", "Run tools/profiling/descriptor_benchmark.py.")
with tab2:
    c1, c2 = st.columns(2)
    for col, name, title in ((c1, "extract20_tottime.txt", "cProfile · extract, 20 images (by own time)"),
                             (c2, "train_tottime.txt", "cProfile · train, original set (by own time)")):
        with col:
            st.markdown(f"**{title}**")
            t = data.read_text(f"results/profiles/{name}")
            st.code(t[:3600] if t else "(not on this machine)", language=None)
    t = data.read_text("results/profiles/lines_extract.txt")
    with st.expander("line_profiler · the tile loop, line by line", icon=":material/format_list_numbered:"):
        st.code(t[:12000] if t else "(not on this machine)", language=None)
with tab3:
    svg = paths.RESULTS / "profiles" / "train.pyspy.svg"
    if svg.is_file():
        st.caption("py-spy sampling profile of `train` (original set, 23 Nov). Interactive: click a frame to zoom, "
                   "Ctrl+F to search. Wide frames = where the time went; native frames included.")
        st.iframe(svg, height=720, alt="py-spy flame graph of the train stage")
    else:
        ui.missing("results/profiles/train.pyspy.svg", "tools/profiling/profile_pyspy.ps1 creates it.")
with tab4:
    st.markdown("""**Hotspots of the Python baseline (first 1,827 s of the full augmented run, extraction):**

* 2,158 s of CPU time in 1,827 s of wall time: **1.2 logical CPUs busy** on average, out of 12.
* The main thread did all the work (1,746 s): NumPy 24 %, scikit-image LBP / GLCM 19 %, the interpreter
  (`python313.dll`) 14 %, OpenCV 13 %, scipy.ndimage 10 %.
* `WaitForSingleObjectEx` was the top function (18.5 %): OpenCV's thread pool spinning on idle cores, 408 s of
  spin for almost no work.
* So the C++ port had to take the descriptors out of the libraries **and** off the main thread.""")
    ui.image("final/figures/performance_report_vtune_modules.png", "CPU time by library, all four runs (VTune)")
    ui.doc("final/PERFORMANCE_REPORT.md", "### 4.3 Top hotspots", title="Read: top hotspots of every profiled run")

ui.doc("runbook/RESULTS_LOG.md", "### Where the CPU time goes (VTune)",
       title="Read: where the CPU time goes, Python vs C++/OpenMP (results log, 28 Nov)")
ui.doc("docs/hpc/HPC_IMPROVEMENTS.md", "### Bound classification (evidence)",
       title="Read: bound classification of each stage (compute, memory or I/O)")
ui.doc("runbook/05_profiling.md", title="Read: how to profile, step by step (runbook/05_profiling.md)")
ui.source("results/profiles/", "runbook/RESULTS_LOG.md", "final/RESULTS.md §5–6")
ui.footer(FILE)
