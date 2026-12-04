import pandas as pd
import streamlit as st
from showcase import amd, amd_charts, amd_ui, charts, data, ui

FILE = "views/amd_after.py"

amd_ui.header("The team's optimised code on the AMD laptop",
              "The alternate journey's own \"after\": the team's Phase B configuration (Step 1 + Phase A + Phase B, "
              "<code>configs/experiments/augmented_phase_b.yaml</code>) on the same 2,282 + 576 images, measured "
              "the same way as the AMD baseline: step log, resource monitor and PCM.")

before, after = amd.total("W3"), amd.total("W3-phaseB")
if before is None or after is None:
    amd_ui.missing_run("amd_phaseB" if before else "amd_base")
    st.code("# from the repository root, with the C++ library built (cpp\\build.bat):\n"
            "$env:CRICKET_WORKLOAD = \"W3-phaseB\"\n"
            ".\\.venv\\Scripts\\python.exe tools/monitoring/resource_monitor.py --name w3_phase_b --interval 2 "
            "--out results/profiling/G -- `\n"
            "  .\\.venv\\Scripts\\python.exe tools/profiling/pcm_run.py --name w3_phase_b --metrics ipc,fp,cache_fills "
            "--interval 8000 -- `\n"
            "  .\\.venv\\Scripts\\python.exe -m cricket_detector run-all -c configs/experiments/augmented_phase_b.yaml "
            "-o paths.train_images=data/raw/train -o paths.test_images=data/raw/test "
            "-o paths.annotations=data/raw/augmented_annotations -o paths.final=results/w3_phase_b/final", language="powershell")
    amd_ui.footer(FILE)
    st.stop()

intel_base, intel_b = data.key_run("base"), data.key_run("phaseB")
facts = amd.run_facts()
f_before, f_after = (facts.get("amd_base") or {}).get("f1"), (facts.get("amd_phaseB") or {}).get("f1")
mon_b, samples_b = amd.monitor("G/w3_phase_b")
mon_a, _ = amd.monitor("F/w3")
s_amd = before["total_wall_s"] / after["total_wall_s"]
s_intel = intel_base["total_wall_s"] / intel_b["total_wall_s"]

items = [
    (f"{s_amd:.2f}×", f"faster on AMD: {before['total_wall_s']:,.0f} s → {after['total_wall_s']:,.0f} s "
     f"({data.fh(after['total_wall_s'])})", True),
    (f"{s_intel:.2f}×", f"the same step on Intel: {intel_base['total_wall_s']:,.0f} s → {intel_b['total_wall_s']:,.0f} s"),
    (f"{intel_b['total_wall_s'] / after['total_wall_s']:.2f}×", f"AMD vs Intel, both on Phase B code "
     f"({after['total_wall_s']:,.0f} s vs {intel_b['total_wall_s']:,.0f} s)"),
]
if mon_b and mon_a:
    items.append((f"{mon_a['mean_cores_busy']:.1f} → {mon_b['mean_cores_busy']:.1f}", "logical CPUs busy on average "
                  "(of 12), before → after"))
if f_after is not None:
    items.append((f"{f_after:.4f}", "hold-out F1 after" + (f" (before {f_before:.4f})" if f_before is not None else "")))
amd_ui.kpis(items, columns=len(items))

after_groups, before_groups = amd.parts("W3-phaseB"), amd.parts("W3")
big = max((p for p in data.PARTS if p != "Other"), key=lambda p: after_groups.get(p, 0))
amd_ui.talking_points([
    f"The optimisations gave {s_amd:.2f}× on AMD against {s_intel:.2f}× on Intel: "
    + ("they carry over to a different chip." if s_amd >= 0.8 * s_intel else
       "a smaller gain on the faster chip, whose baseline was already shorter."),
    f"After the optimisations the largest part on AMD is <b>{big.lower()}</b> "
    f"({after_groups[big] / after['total_wall_s'] * 100:.0f} % of {after['total_wall_s']:,.0f} s): the next target.",
    "Same pipeline code as the team's Phase B run, plus the step log (measurement only). Different machine, "
    "different profiler (monitor + PCM instead of VTune), one run each.",
])

st.subheader("Before → after on AMD, part by part")
pa = pd.DataFrame({"Part": list(data.PARTS), "Before (s)": [before_groups[p] for p in data.PARTS],
                   "After (s)": [after_groups[p] for p in data.PARTS]})
ui.show_chart(amd_charts.parts_two(pa, "Before (s)", "After (s)", "AMD baseline (Semester-1 code, 3 Dec)",
                                   "AMD Phase B (team's code, 4 Dec)", amd.AMD_BEFORE, amd.AMD_AFTER),
              alt="Seconds per part on AMD, before and after the optimisations")

st.subheader("Speedup per part: AMD and Intel")
rows = []
for p in data.PARTS:
    ib, ia = intel_base["groups"].get(p, 0.0), intel_b["groups"].get(p, 0.0)
    ab, aa = before_groups.get(p, 0.0), after_groups.get(p, 0.0)
    rows.append({"Part": p, "AMD before (s)": ab, "AMD after (s)": aa, "AMD speedup": ab / aa if aa else None,
                 "Intel before (s)": ib, "Intel after (s)": ia, "Intel speedup": ib / ia if ia else None})
rows.append({"Part": "Whole run", "AMD before (s)": before["total_wall_s"], "AMD after (s)": after["total_wall_s"],
             "AMD speedup": s_amd, "Intel before (s)": intel_base["total_wall_s"],
             "Intel after (s)": intel_b["total_wall_s"], "Intel speedup": s_intel})
fmt_s, fmt_x = st.column_config.NumberColumn(format="%,.0f"), st.column_config.NumberColumn(format="%.2f×")
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             column_config={"AMD before (s)": fmt_s, "AMD after (s)": fmt_s, "Intel before (s)": fmt_s,
                            "Intel after (s)": fmt_s, "AMD speedup": fmt_x, "Intel speedup": fmt_x})

c1, c2 = st.columns([1, 1.2])
with c1:
    st.markdown("**Phase B code: Intel vs AMD, part by part**")
    ui.show_chart(amd_charts.parts_two(amd.parts_vs_intel("phaseB", "amd_phaseB"), "Intel (s)", "AMD (s)",
                                       "Intel Phase B (30 Nov)", "AMD Phase B (4 Dec)", amd.INTEL, amd.ALT,
                                       height=330), key="amd_after_vs_intel")
with c2:
    st.markdown("**AMD Phase B: slowest stages** (CPU ÷ wall of the main process)")
    ui.show_chart(charts.cpu_wall(amd.stages("W3-phaseB"), top=10), key="amd_after_cpuwall")
amd_ui.caveat("train.models runs every CV fold and final fit as one task list on worker processes, so the main "
              "process reads near 0 CPU there; the monitor below counts the whole process tree.")

st.subheader("Is the machine busy now?")
if not samples_b.empty:
    ui.show_chart(amd_charts.core_heatmap(samples_b), key="amd_after_heat",
                  alt="Per-core utilisation over the AMD Phase B run")
    ui.show_chart(amd_charts.cores_busy(samples_b), key="amd_after_busy",
                  alt="Logical CPUs busy over the AMD Phase B run")
    st.caption(f"{mon_b['mean_cores_busy']:.2f} of 12 logical CPUs busy on average (baseline "
               f"{mon_a['mean_cores_busy']:.2f}); peak memory of the process tree {mon_b['peak_tree_rss_mb'] / 1000:.1f} GB "
               f"(baseline {mon_a['peak_tree_rss_mb'] / 1000:.1f} GB).")
else:
    ui.missing("results/profiling/G/w3_phase_b/samples.csv")

pcm_after = amd.stage_counters("w3_phase_b")
roofs = amd.roofs()
if not pcm_after.empty and roofs:
    st.subheader("Roofline after: the same stages, optimised")
    before_pts = amd.stage_counters("w2")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        ui.show_chart(amd_charts.roofline(roofs, pcm_after.sort_values("wall_s", ascending=False).head(5),
                                          label="Phase B stages (W3, PCM)"), key="amd_after_roof",
                      alt="Roofline of the optimised run's largest stages")
    with c2:
        keep = ["extract.train", "train.selection", "predict.train.infer"]
        cmp_rows = []
        for stage in keep:
            b = before_pts.set_index("stage")["gflops"].get(stage)
            a = pcm_after.set_index("stage")["gflops"].get(stage)
            cmp_rows.append({"Stage": stage, "GFLOP/s before (W2)": b, "GFLOP/s after (W3)": a})
        st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in ("GFLOP/s before (W2)", "GFLOP/s after (W3)")})
        cov = pcm_after["covered_s"].sum() / pcm_after["wall_s"].sum() if "covered_s" in pcm_after else None
        st.caption("System-wide PCM counters joined to the stage times"
                   + (f"; {cov:.0%} of the run covered." if cov is not None else "."))

with st.expander("Every stage, before and after", icon=":material/table:"):
    b = amd.stages("W3").set_index("stage")["wall_s"]
    a = amd.stages("W3-phaseB").set_index("stage")["wall_s"]
    st.dataframe(pd.DataFrame({"Before (s)": b, "After (s)": a}).sort_values("Before (s)", ascending=False),
                 width="stretch", column_config={"Before (s)": fmt_s, "After (s)": fmt_s})
    st.caption("Stage names changed where the code changed: the Phase A task list replaces train.cv.* / train.fit.* "
               "with one train.models stage.")
ui.source("results/timings/step_log.csv (W3, W3-phaseB)", "results/profiling/G/", "results/profiling/pcm/w3_phase_b/",
          "presenter/evidence/amd_runs.json", "final/run_history.jsonl (Intel runs)")
amd_ui.footer(FILE)
