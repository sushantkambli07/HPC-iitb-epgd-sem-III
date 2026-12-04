import streamlit as st
from showcase import amd, amd_charts, amd_ui, charts, data, ui

FILE = "views/amd_baseline.py"

base_t = amd.total("W3")
if base_t is None:
    amd_ui.header("The baseline on AMD")
    amd_ui.missing_run("amd_base")
    amd_ui.footer(FILE)
    st.stop()

intel = data.key_run("base")
total = base_t["total_wall_s"]
groups = amd.parts("W3")
mon, samples = amd.monitor("F/w3")
amd_ui.header(f"The Semester-1 code on AMD: {total:,.0f} s ({data.fh(total)})",
              "The same unchanged pipeline the team measured on 28 Nov, on all 2,282 + 576 augmented images, run on "
              "3 Dec under the resource monitor and AMD uProf PCM. Same stage names and the same six parts as the "
              "team's baseline page, so the two can be read side by side.")

shares = {p: groups[p] / total * 100 for p in data.PARTS}
f, limit = amd.amdahl_limit(groups, total)
amd_ui.kpis([
    (f"{intel['total_wall_s'] / total:.2f}×", f"faster than the Intel baseline ({intel['total_wall_s']:,.0f} s), "
     "same code: the machine alone", True),
    (f"{shares['Model CV + fits']:.0f} %", f"model CV + fits ({groups['Model CV + fits']:,.0f} s)"),
    (f"{shares['Feature selection']:.0f} %", f"RFE feature selection ({groups['Feature selection']:,.0f} s)"),
    (f"{shares['Feature extraction']:.0f} %", f"feature extraction ({groups['Feature extraction']:,.0f} s)"),
    (f"{shares['File write / read']:.0f} %", f"CSV text write / read ({groups['File write / read']:,.0f} s)"),
    (f"{mon['peak_tree_rss_mb'] / 1000:.1f} GB" if mon else "–", "peak memory of the process tree"),
], columns=6)

ratios = amd.parts_vs_intel("base", "amd_base").set_index("Part")["Intel ÷ AMD"]
fast = max((p for p in data.PARTS if p != "Other"), key=lambda p: ratios.get(p) or 0)
slow = min((p for p in data.PARTS if p != "Other"), key=lambda p: ratios.get(p) or 99)
amd_ui.talking_points([
    f"Same order of parts as on Intel. The newer chip helps most in <b>{fast.lower()}</b> "
    f"({ratios[fast]:.2f}×) and least in <b>{slow.lower()}</b> ({ratios[slow]:.2f}×).",
    "Every part is faster on AMD, but not by the same factor: the machine ratio depends on what each stage "
    "spends its time on, so a single 'this chip is X× faster' number would mislead.",
    f"Amdahl on this run: {f:.0%} of the time is in parts that can run in parallel, so parallelism alone tops "
    f"out at {limit:.1f}×.",
])

st.subheader("Part by part: the same code on two laptops")
df = amd.parts_vs_intel("base", "amd_base")
ui.show_chart(amd_charts.parts_two(df, "Intel (s)", "AMD (s)", "Intel i7-1355U (28 Nov, under VTune)",
                                   "AMD Ryzen AI 5 340 (3 Dec, under monitor + PCM)", amd.INTEL, amd.ALT),
              alt="Seconds per pipeline part, Intel baseline vs AMD baseline")
with st.expander("Table view, and every stage over 20 s", icon=":material/table:"):
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Intel (s)": st.column_config.NumberColumn(format="%,.0f"),
                                "AMD (s)": st.column_config.NumberColumn(format="%,.0f"),
                                "Intel ÷ AMD": st.column_config.NumberColumn(format="%.2f×")})
    st.dataframe(amd.stages_vs_intel("base", "amd_base"), hide_index=True, width="stretch",
                 column_config={"Intel (s)": st.column_config.NumberColumn(format="%,.0f"),
                                "AMD (s)": st.column_config.NumberColumn(format="%,.0f"),
                                "Intel ÷ AMD": st.column_config.NumberColumn(format="%.2f×")})
amd_ui.caveat("Intel ran under VTune Hotspots, AMD under the resource monitor + PCM; profiler overhead differs, so "
              "the ratios are indicative. Hold-out F1 also differs slightly (0.9692 Intel, 0.9710 AMD).")

c1, c2 = st.columns([1, 1.2])
with c1:
    st.markdown("**AMD: time by part**")
    ui.show_chart(charts.parts_bar(groups, total), key="amd_parts")
with c2:
    st.markdown("**AMD: slowest stages** (colour and label = CPU ÷ wall: how many cores were busy)")
    ui.show_chart(charts.cpu_wall(amd.stages("W3"), top=10), key="amd_cpuwall")
amd_ui.caveat("CPU ÷ wall counts the main process only. train.cv.* runs in worker processes, so it reads near 0 "
              "here although the workers are busy.")

st.subheader("Is the machine actually busy?")
if not samples.empty:
    ui.show_chart(amd_charts.core_heatmap(samples), alt="Per-core utilisation over the whole AMD baseline run")
    ui.show_chart(amd_charts.cores_busy(samples), alt="Logical CPUs busy over the whole AMD baseline run")
    busiest = samples.loc[samples["tree_cpu_pct"].idxmax()]
    where = amd.stage_at("W3", float(busiest["epoch"])) if "epoch" in samples else None
    st.caption(f"{mon['mean_cores_busy']:.2f} of 12 logical CPUs busy on average; the busiest moment, "
               f"{busiest['tree_cpu_pct'] / 100:.1f} CPUs, was in " + (f"`{where}`." if where else "the run."))
else:
    ui.missing("results/profiling/F/w3/samples.csv", "Phase F of tools/profiling/profile_suite.ps1 creates it.")

c1, c2 = st.columns(2)
with c1:
    amd_ui.card("CSV is text formatting, not the disk",
                f"<p>The feature tables were written at ≤ {mon['peak_tree_write_mbs']:.0f} MB/s while the same disk "
                f"reached {mon['peak_disk_write_mbs']:.0f} MB/s, and the write stages kept at most one core busy. The cost is "
                "turning floats into text on one core: the reason the team's binary <code>.npz</code> tables "
                "(Step 1) and float32 (Phase B) helped so much.</p>" if mon else "<p>–</p>")
with c2:
    peak = amd.memory_peak("W3")
    amd_ui.card("Where the memory peak happens",
                f"<p>The main process already held {peak['first_mb'] / 1000:.1f} GB at the end of "
                f"<code>{peak['first_stage']}</code>: the whole feature table is built in memory before it is "
                f"written. The final peak, {peak['max_mb'] / 1000:.1f} GB, came in <code>{peak['max_stage']}</code>. "
                f"Whole process tree, workers included: {mon['peak_tree_rss_mb'] / 1000:.1f} GB.</p>"
                if peak and mon else "<p>–</p>")

with st.expander("The original charts of this run (PNG, from tools/analysis/make_charts.py)",
                 icon=":material/insert_chart:"):
    c1, c2 = st.columns(2)
    with c1:
        ui.image(amd.figure("C1_stage_times"), "C1 · stage times")
        ui.image(amd.figure("C3_timeline_W3"), "C3 · stage timeline, W3")
    with c2:
        ui.image(amd.figure("C2_groups_amdahl"), "C2 · parts and Amdahl")
        ui.image(amd.figure("C5_memory_disk_W3"), "C5 · memory and disk, W3")
ui.source("results/timings/step_log.csv (workload W3)", "results/profiling/F/w3/",
          f"final/run_history.jsonl (Intel run {data.KEY['base'].run_id})")
amd_ui.footer(FILE)
