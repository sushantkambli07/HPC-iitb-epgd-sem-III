import pandas as pd
import streamlit as st
from showcase import amd, amd_charts, amd_ui, data, paths, ui

FILE = "views/amd_overview.py"

amd_ui.header("Same code, a second laptop, a second profiler",
              "The team's journey (sections 1–5) ran on an Intel i7-1355U and was profiled with Intel VTune. This "
              "journey starts from the same Semester-1 pipeline on an AMD Ryzen AI 5 340, profiled with AMD uProf, "
              "with every hypothesis written down <i>before</i> it was measured. Where the two agree, the diagnosis "
              "does not depend on the machine. Where they differ, the difference is explained.")

base_t = amd.total("W3")
after_t = amd.total("W3-phaseB")
intel_base, intel_b = data.key_run("base"), data.key_run("phaseB")
if base_t is None:
    amd_ui.missing_run("amd_base")
    amd_ui.footer(FILE)
    st.stop()

mon, _ = amd.monitor("F/w3")
groups = amd.parts("W3")
f, limit = amd.amdahl_limit(groups, base_t["total_wall_s"])
scaling = amd.strong_scaling()
items = [
    (f"{base_t['total_wall_s']:,.0f} s", f"Semester-1 code on AMD, all 2,282 + 576 images ({data.fh(base_t['total_wall_s'])}); "
     f"Intel: {intel_base['total_wall_s']:,.0f} s", True),
]
if after_t:
    items.append((f"{base_t['total_wall_s'] / after_t['total_wall_s']:.2f}×",
                  f"the team's Phase B code on AMD: {base_t['total_wall_s']:,.0f} s → {after_t['total_wall_s']:,.0f} s "
                  f"(Intel: {intel_base['total_wall_s'] / intel_b['total_wall_s']:.2f}×)"))
items += [
    (f"{mon['mean_cores_busy']:.2f} of 12" if mon else "–", "logical CPUs busy on average in the baseline run"),
    (f"f = {f:.2f} → {limit:.1f}×", "Amdahl: parallelisable share of the baseline and its ceiling"),
]
if scaling:
    items.append((f"{scaling['speedup'][-1]:.2f}×", f"RFE on {int(scaling['p'][-1])} threads instead of 1: a "
                  "configuration switch, measured before Step 1 was known"))
amd_ui.kpis(items, columns=len(items))

amd_ui.talking_points([
    "Same four bottlenecks on both laptops: model CV + fits, RFE, extraction, CSV text. So the team's plan was not "
    "an accident of one machine.",
    "On AMD the CPU counters work (on the Intel laptop VTune's counters read 0), so this journey can say "
    "<i>why</i> extraction is slow: interpreter overhead, not memory.",
    "The newer chip alone ran the unchanged code about "
    f"{intel_base['total_wall_s'] / base_t['total_wall_s']:.1f}× faster. That is a machine effect, kept apart from "
    "what the optimisations gave.",
])

st.subheader("Two journeys, four full runs on the same images")
ui.show_chart(amd_charts.runs_totals(), alt="Wall time of the four full runs: Intel and AMD, before and after")
amd_ui.caveat("Intel runs: under VTune (team ledger, final/run_history.jsonl). AMD runs: under the resource monitor "
              "+ AMD uProf PCM (results/timings/step_log.csv). One run each; Windows power mode Balanced on AMD. "
              "Compare the shapes, and read the machine ratio as indicative.")

st.subheader("How this journey ran")
ui.flow([
    ("Machine roofs", "STREAM bandwidth and GEMM GFLOP/s measured on this laptop: the roofline's limits", False),
    ("Where", "the step log and the resource monitor: which stage, how many cores, memory, disk", False),
    ("Which functions", "py-spy, cProfile, line_profiler, a descriptor benchmark", False),
    ("Why", "AMD uProf (hotspots, IPC, branches, top-down, L1) and PCM counters per stage", True),
    ("Scaling", "RFE on 1–12 threads; data size 40 → 2,282 images; repeats for noise", False),
    ("After", "the team's Phase B code on the same laptop, measured the same way", True),
])

st.subheader("The two laptops, and what agrees")
tab_agree, tab_machines = st.tabs(["What agrees, what differs", "The two laptops"])
with tab_machines:
    labels = {"cpu": "Processor", "cores": "Cores", "clock": "Clock", "caches": "Caches", "ram": "RAM",
              "gpu": "GPU", "profilers": "Profilers"}
    amd_ui.table(pd.DataFrame({"": list(labels.values()),
                               "Team journey (Intel)": [amd.INTEL_MACHINE[k] for k in labels],
                               "Alternate journey (AMD)": [amd.MACHINE[k] for k in labels]}))
with tab_agree:
    intel_groups, n = intel_base["groups"], intel_base["total_wall_s"]
    top_i = max(data.PARTS, key=lambda p: intel_groups.get(p, 0))
    top_a = max(data.PARTS, key=lambda p: groups.get(p, 0))
    rows = [
        ("Largest part at full size", f"{top_i} {intel_groups[top_i] / n * 100:.0f} %",
         f"{top_a} {groups[top_a] / base_t['total_wall_s'] * 100:.0f} %", "agrees"),
        ("CPUs busy in the baseline", "1.2 (VTune)", f"{mon['mean_cores_busy']:.2f} (monitor)" if mon else "–",
         "agrees: one core does the work"),
        ("CSV text I/O", "a CPU problem (text formatting on one core)",
         f"≤ {mon['peak_tree_write_mbs']:.0f} MB/s written while the disk reached {mon['peak_disk_write_mbs']:.0f} MB/s"
         if mon else "–", "agrees, measured independently"),
        ("Hardware counters", "read 0 (Memory Integrity blocks the VTune driver)",
         "work: IPC, top-down, branches, L1, FLOPs", "differs: AMD can explain why"),
        ("Main profiler finding", "idle thread pools spinning (OpenCV, OpenMP)",
         "interpreter + NumPy overhead; tree sort with 11 % branch misses", "complementary"),
    ]
    if after_t:
        rows.append(("Phase B gain", f"{intel_base['total_wall_s'] / intel_b['total_wall_s']:.2f}×",
                     f"{base_t['total_wall_s'] / after_t['total_wall_s']:.2f}×", "see Optimised code on AMD"))
    amd_ui.table(pd.DataFrame(rows, columns=["Question", "Team journey (Intel)", "Alternate journey (AMD)",
                                             "Reading"]))

st.subheader("Hypotheses, written down before measuring")
st.caption("From docs/hpc/PROFILING_PLAN.md §1.3. The evidence column is computed from the measurement files.")
pcm_w2 = amd.stage_counters("w2")
roofs = amd.roofs()
mods = amd.uprof_modules()
_, slopes = amd.size_scaling()
noise = amd.noise()
peak = amd.memory_peak("W3")
mon_w2, _ = amd.monitor("B/w2")
ev = {}
if mon and mon_w2:
    ev["H1"] = (f"{mon_w2['mean_cores_busy']:.2f} CPUs busy on W2, {mon['mean_cores_busy']:.2f} on W3", "confirmed")
if not pcm_w2.empty and roofs:
    x = pcm_w2.set_index("stage").loc["extract.train"]
    ev["H2"] = (f"extraction {x['gflops']:.1f} GFLOP/s = {x['gflops'] / roofs['pi_1'] * 100:.0f} % of the 1-thread "
                f"roof, {x['dram_gbs']:.1f} GB/s = {x['dram_gbs'] / roofs['dram'] * 100:.0f} % of DRAM, "
                f"{x['frontend']:.0f} % front-end bound", "confirmed")
if mon:
    ev["H3"] = (f"writes ≤ {mon['peak_tree_write_mbs']:.0f} MB/s, disk reached {mon['peak_disk_write_mbs']:.0f} MB/s; "
                "write stages at ≈ 1 CPU", "confirmed")
if scaling:
    ev["H4"] = (f"{scaling['speedup'][-1]:.2f}× on {int(scaling['p'][-1])} threads; py-spy shows the trees fitted one "
                "after another", "confirmed")
if slopes:
    short = {"Feature extraction": "extraction", "File write / read": "CSV I/O", "Feature selection": "RFE",
             "Model CV + fits": "model CV + fits", "Predict, evaluate, mark": "prediction"}
    ev["H5"] = ("log–log slopes: " + ", ".join(f"{short.get(p, p)} {s:.2f}" for p, s in slopes.items()),
                "confirmed")
if peak:
    parse = ("train.read", "label.read", "predict.train.read", "predict.test.read")
    reading = "confirmed" if peak["first_stage"] in parse else \
        f"rejected: set in {peak['first_stage']}, before any CSV is parsed"
    ev["H6"] = (f"{peak['first_mb'] / 1000:.1f} GB already at the end of {peak['first_stage']} (the feature table "
                f"built in memory); {peak['max_mb'] / 1000:.1f} GB in {peak['max_stage']}", reading)
if not noise.empty:
    spread = (noise["wall_s"].max() - noise["wall_s"].min()) / noise["wall_s"].median()
    ev["H7"] = (f"{len(noise)} W2 repeats: spread {spread * 100:.0f} % of the median", "confirmed")
if not mods.empty:
    ev["H8"] = (f"L1D misses ≤ {mods['%L1_DC_MISSES'].max():.1f} %, DRAM refills ≤ "
                f"{mods['L1_DEMAND_DC_REFILLS_LOCAL_DRAM (PTI)'].max():.2f} per 1,000 instructions", "consistent")
hyp = [
    ("H1", "The baseline uses about 1 of 12 logical CPUs for most of the run"),
    ("H2", "Extraction is compute-bound but far below the compute roof (interpreter, many tiny NumPy calls)"),
    ("H3", "CSV writing/reading is CPU-bound text formatting, not disk-bound"),
    ("H4", "RFE builds its trees on one core; they can run in parallel"),
    ("H5", "With 7× the data, extraction grows linearly but RFE and the SVC grow faster (log–log slopes)"),
    ("H6", "Peak memory is set by parsing the big feature CSV, not by the models"),
    ("H7", "Run-to-run noise is larger than many small effects"),
    ("H8", "Hardware prefetching already hides most memory latency in the tile loops"),
]
amd_ui.table(pd.DataFrame([{"ID": h, "Hypothesis": text, "Evidence": ev.get(h, ("not measured", ""))[0],
                            "Verdict": ev.get(h, ("", "open"))[1]} for h, text in hyp]))

deck = paths.repo_path(amd.PROFILING_DECK)
if deck.is_file():
    st.download_button("Download the profiling deck (AMD journey, PowerPoint)", deck.read_bytes(),
                       file_name=deck.name, icon=":material/download:",
                       mime="application/vnd.openxmlformats-officedocument.presentationml.presentation")
ui.doc(amd.PLAN_DOC, "### 1.3 Hypotheses to confirm or reject", title="Read: the hypotheses and how each is decided")
ui.doc(amd.PLAN_DOC, "### 16.1 Results of the 3 Dec baseline profiling (suite: 17 steps, 262 min)",
       title="Read: results of the baseline profiling (PROFILING_PLAN.md §16.1)")
ui.doc(amd.OUTPUTS_DOC, title="Read: every output of this journey and where it is (PROFILING_OUTPUTS.md)")
ui.source("results/timings/step_log.csv", "results/profiling/", "results/benchmarks/benchmarks.csv",
          "final/run_history.jsonl (Intel runs)")
amd_ui.footer(FILE)
