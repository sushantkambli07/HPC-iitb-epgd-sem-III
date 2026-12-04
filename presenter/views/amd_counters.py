import streamlit as st
from showcase import amd, amd_charts, amd_ui, data, ui

FILE = "views/amd_counters.py"

amd_ui.header("Inside the CPU: why extraction is slow",
              "On the Intel laptop every hardware counter read 0 (Windows Memory Integrity blocks the VTune driver), "
              "so the team could see <i>where</i> the time went but not <i>why</i>. On the AMD laptop the core "
              "counters work: AMD uProf and PCM report FLOPs, memory traffic, IPC, branch misses and where the "
              "pipeline slots go, per stage and per library.")

roofs = amd.roofs()
pcm = amd.stage_counters("w2")
mods = amd.uprof_modules()
if roofs is None or pcm.empty:
    ui.missing("results/profiling/A/machine_roofs.json and results/profiling/pcm/w2/stage_counters.csv",
               "Phases A and D of tools/profiling/profile_suite.ps1 create them.")
    amd_ui.footer(FILE)
    st.stop()

x = pcm.set_index("stage").loc["extract.train"]
items = [
    (f"{x['gflops'] / roofs['pi_1'] * 100:.0f} %", f"of the 1-thread compute roof: extraction runs at {x['gflops']:.1f} "
     f"of {roofs['pi_1']:.0f} GFLOP/s", True),
    (f"{x['dram_gbs'] / roofs['dram'] * 100:.0f} %", f"of DRAM bandwidth ({x['dram_gbs']:.1f} of {roofs['dram']:.0f} GB/s): "
     "not memory-bound"),
    (f"{x['frontend']:.0f} %", "of pipeline slots wait on the front end (instruction supply): interpreter overhead"),
    (f"IPC {x['ipc']:.1f}", f"at {x['eff_mhz'] / 1000:.1f} GHz: the core is busy, just not on arithmetic"),
]
if not mods.empty:
    tree = mods[mods["library"].str.contains("tree", case=False)]
    if not tree.empty:
        t = tree.iloc[0]
        items.append((f"{t['%RETIRED_BR_INST_MISP']:.0f} %", f"of branches mispredicted in {t['library']} "
                      f"(IPC {t['IPC']:.2f}): RFE's tree building"))
amd_ui.kpis(items, columns=len(items))

amd_ui.talking_points([
    "Extraction is far from both roofs: it is neither compute-bound nor memory-bound, it is <b>overhead-bound</b> "
    "(the Python interpreter and many small NumPy calls per tile). That is why moving the descriptors to C++ "
    "(the team's Step 1) was the right first move, and why it gave much more than a faster core could.",
    "The native kernels themselves (LBP, SciPy filters) run at IPC 4–5: the libraries are fine; the glue around them "
    "is the cost.",
    "RFE's tree sort mispredicts branches and loses a third of its slots to bad speculation: data-dependent splits. "
    "More threads (Step 1) help; a faster core alone does not.",
])

st.subheader("Roofline: every stage of the baseline against this laptop's limits")
show_all = st.toggle("Show every stage (not only the four largest)", key="amd_roof_all")
pts = pcm.sort_values("wall_s", ascending=False)
pts = pts if show_all else pts.head(4)
ui.show_chart(amd_charts.roofline(roofs, pts, label="baseline stages (W2, PCM)"),
              alt="Roofline: stages sit far below both the bandwidth and the compute roof")
amd_ui.caveat(f"Roofs measured on this laptop ({roofs['method']}). Points: PCM counters of the W2 run "
              "(326 + 64 images), system-wide, joined to the stage times. W2 rather than W3 because PCM kept only the "
              "last 25 minutes of the 2 h 20 min W3 run.")

c1, c2 = st.columns([1.2, 1])
with c1:
    st.subheader("Where the pipeline slots go (top-down)")
    td = pcm.dropna(subset=["retiring"])
    td = td[td["wall_s"] >= 5]
    ui.show_chart(amd_charts.topdown(td), alt="Top-down share of pipeline slots per stage")
    st.caption("Retiring = slots doing useful work. Front-end bound = waiting for instructions (typical of interpreted "
               "code). Bad speculation = mispredicted branches. Back-end = waiting for memory or execution units.")
with c2:
    st.subheader("Counters per stage")
    cols = {"stage": "Stage", "wall_s": "Wall (s)", "gflops": "GFLOP/s", "dram_gbs": "DRAM GB/s", "ipc": "IPC",
            "eff_mhz": "Clock (MHz)", "util_pct": "CPU util %"}
    st.dataframe(pcm[list(cols)].rename(columns=cols).sort_values("Wall (s)", ascending=False), hide_index=True,
                 width="stretch", height=420,
                 column_config={k: st.column_config.NumberColumn(format="%.2f")
                                for k in ("GFLOP/s", "DRAM GB/s", "IPC")} |
                 {"Wall (s)": st.column_config.NumberColumn(format="%,.0f"),
                  "Clock (MHz)": st.column_config.NumberColumn(format="%,.0f"),
                  "CPU util %": st.column_config.NumberColumn(format="%.0f")})

st.subheader("AMD uProf: CPU time and counters per library")
if not mods.empty:
    ui.show_chart(amd_charts.libraries(mods), alt="CPU time per library with IPC; amber marks low IPC or high "
                                                  "branch misprediction")
    st.caption("Amber = a warning sign: IPC below 1.5 or more than 5 % of branches mispredicted. uProf sessions of the "
               "W1 run (40 images), launched under uProf. The random-forest CV workers are separate processes and "
               "are not sampled in this mode.")
    with st.expander("Table view: every counter per library", icon=":material/table:"):
        st.dataframe(mods, hide_index=True, width="stretch")
else:
    ui.missing("results/profiling/D/uprof_modules.csv", "Run tools/analysis/uprof_charts.py.")

st.subheader("The uProf and PCM views, as the GUI shows them")
tabs = st.tabs(["Function hotspots", "Call graph & flame graph", "Timeline by stage", "PCM report",
                "Other counters"])
with tabs[0]:
    ui.image(amd.figure("uprof_hotspots_function_hotspot"), "uProf · hotspots: CPU time per function")
    ui.image(amd.figure("uprof_assess_function_hotspot"), "uProf · assess: IPC and CPI per function")
with tabs[1]:
    ui.image(amd.figure("uprof_hotspots_callgraph_callgraph"), "uProf · call graph (hotspots with call stacks)")
    ui.image(amd.figure("uprof_hotspots_callgraph_flamegraph"), "uProf · flame graph")
with tabs[2]:
    names = [("uprof_hotspots_timeline_1_feature_extraction", "Feature extraction"),
             ("uprof_hotspots_timeline_2_csv_write", "CSV write"), ("uprof_hotspots_timeline_3_rfe", "RFE"),
             ("uprof_hotspots_timeline_4_random_forest_cv", "Random-forest CV")]
    pick = st.radio("Stage", [n for _, n in names], horizontal=True, key="amd_tl")
    ui.image(amd.figure(dict((n, f) for f, n in names)[pick]), f"uProf timeline · {pick}: threads and CPU over time")
with tabs[3]:
    for name, cap in (("uprof_pcm_html_1_bottlenecks", "PCM report · bottlenecks"),
                      ("uprof_pcm_html_2_cpu_freq_ipc", "PCM report · clock and IPC over time"),
                      ("uprof_pcm_html_3_pipeline", "PCM report · pipeline utilisation")):
        ui.image(amd.figure(name), cap)
with tabs[4]:
    c1, c2 = st.columns(2)
    with c1:
        ui.image(amd.figure("uprof_branch_function_hotspot"), "uProf · branch analysis")
        ui.image(amd.figure("uprof_pipeline_util_function_hotspot"), "uProf · pipeline utilisation")
    with c2:
        ui.image(amd.figure("uprof_data_access_function_hotspot"), "uProf · data access")
        ui.image(amd.figure("C12_uprof_l1_sources"), "Where L1 data refills come from (C12c)")

with st.expander("Which functions? py-spy, snakeviz and the descriptor benchmark on AMD", icon=":material/troubleshoot:"):
    c1, c2 = st.columns(2)
    with c1:
        ui.image(amd.figure("profiler_speedscope_w2_2_left_heavy"),
                 "speedscope · py-spy, W2, left-heavy: RFE fits its trees one after another "
                 "(Parallel._get_sequential_output → BaseDecisionTree._fit)")
        ui.image(amd.figure("C7_hot_functions"), "C7 · hottest functions (py-spy self time)")
    with c2:
        ui.image(amd.figure("profiler_snakeviz_w1_extract"), "snakeviz · cProfile of W1 extraction")
        ui.image(amd.figure("C8_descriptors"), "C8 · descriptor cost per image")
    text = data.read_text("results/profiling/C/descriptor_benchmark.md")
    if text:
        st.code(text, language=None)

ui.doc(amd.PLAN_DOC, "### 7.5 Roofline on this laptop", title="Read: how the roofline was built (PROFILING_PLAN.md §7.5)")
ui.doc(amd.PLAN_DOC, "## 9. AMD uProf: commands and screenshots", title="Read: AMD uProf commands and screenshots")
ui.source("results/profiling/A/machine_roofs.json", "results/profiling/pcm/w2/stage_counters.csv",
          "results/profiling/D/uprof_modules.csv", "docs/submission/figures/")
amd_ui.footer(FILE)
