import os
import platform

import streamlit as st

from showcase import data, ui

FILE = "views/hardware.py"

ui.header("1 · The problem", "One 15 W laptop with 2 fast and 8 slow cores",
          "Every number in this project comes from one machine: a 13th-gen Intel Core i7-1355U laptop. Its design "
          "sets the ceiling for any parallel speedup, so it is worth a minute.")

ui.kpis([
    ("10 cores / 12 threads", "2 P-cores (2 threads each, up to 5.0 GHz) + 8 E-cores (up to 3.7 GHz)"),
    ("15 W", "base power shared by every core (55 W turbo): more busy cores, lower clocks"),
    ("12 MB L3 · 42.7 GB/s", "one cache and one memory bus shared by all cores and the GPU"),
    ("15.7 GB RAM", "DDR4 at 2,667 MT/s; the full float64 training matrix is 3.8 GB per copy"),
    ("No CUDA", "Intel Iris Xe only: GPU techniques were out of scope"),
], columns=5)

ui.talking_points([
    "Only 2 of the 10 cores are fast. Counting an E-core as ½–⅔ of a P-core, the chip is worth about "
    "<b>6–7 P-cores</b>, so a perfectly parallel stage tops out around <b>5–7×</b>, not 12×.",
    "All cores share one 15 W budget: the more cores are busy, the lower each one's clock.",
    "Two details mattered later: <b>1.9 GB free disk</b> when the big runs started, and <b>Wi-Fi only</b> "
    "(no Ethernet) for MPI across two laptops.",
    "A laptop's state moves timings: one rerun on battery with apps open took <b>2×</b> as long.",
])

left, right = st.columns([1.1, 1])
with left:
    st.subheader("The chip")
    st.code(""" i7-1355U  (Raptor Lake-U, Intel 7, 15 W base, up to 55 W turbo)
 +---------------------------------------------------------------+
 |  P-core 0      P-core 1      E-cluster 0      E-cluster 1      |
 |  2 threads     2 threads     4 cores          4 cores          |
 |  ≤ 5.0 GHz     ≤ 5.0 GHz     ≤ 3.7 GHz        ≤ 3.7 GHz        |
 |  L2 1.25 MB    L2 1.25 MB    L2 2 MB shared   L2 2 MB shared   |
 |  ----------------------- ring bus --------------------------- |
 |          L3 12 MB, shared by every core and the GPU            |
 |  Iris Xe GPU (96 EUs)   memory controller (2 ch)   Thread Dir. |
 +---------------------------------------------------------------+
                 |
        2 × 8 GB DDR4 at 2667 MT/s  ->  ≈ 42.7 GB/s, shared""", language=None)
with right:
    st.subheader("What it means for the results")
    for title, text in [
        ("Parallel speedup stops at about 5–7×", "Unequal cores + a shared power limit; Hyper-Threading adds 2 "
         "threads, not 2 cores. Measured: extraction and model fitting each reached ≈ 6× against the baseline."),
        ("Prefer dynamic scheduling", "A static split makes P-core workers wait for E-core workers. The Phase A task "
         "list starts the longest task first."),
        ("Avoid oversubscription", "Every library starts its own thread pool (OpenBLAS 12 threads per process, "
         "OpenCV, OpenMP); worker counts must be set explicitly."),
        ("float32 doubles the vector width", "AVX2: 8 float32 or 4 float64 values per instruction, no AVX-512."),
    ]:
        ui.card(title, f"<p>{text}</p>")
        st.write("")

with st.expander("This machine, right now (for comparison)", icon=":material/computer:"):
    rec = (data.history()[-1].get("machine") if data.history() else {}) or {}
    st.markdown(f"""| | Recorded with every run | This machine now |
|---|---|---|
| Processor | {rec.get('processor', '–')} | {platform.processor() or platform.machine()} |
| Logical CPUs | {rec.get('logical_cores', '–')} | {os.cpu_count()} |
| Physical cores | {rec.get('physical_cores', '–')} | – |
| RAM | {rec.get('ram_gb', '–')} GB | – |
| Python | {rec.get('python', '–')} | {platform.python_version()} |
| OS | Windows 11 (build 26300) | {platform.system()} {platform.release()} |""")
    st.caption("Every line of final/run_history.jsonl records processor, cores, RAM, Python and the git commit.")

for heading in ["## 1. Summary", "### 3.4 The power limit is shared", "### 3.5 Memory capacity: the full augmented set does not fit",
                "### 3.7 Storage: the augmented set filled the disk", "### 3.10 What VTune can measure on this machine",
                "### 3.11 Network: Wi-Fi only (for MPI across two laptops)", "## 4. Practical rules from this page"]:
    ui.doc("final/HARDWARE.md", heading)
ui.source("final/HARDWARE.md")
ui.footer(FILE)
