import streamlit as st

from showcase import data, paths, ui

FILE = "views/method.py"

ui.header("2 · How we measured", "Every run records itself, every change is checked",
          "Before changing anything we built the measuring tape: each command times its own stages, writes them "
          "down, and the results pages are rebuilt from those records. No number here was copied by hand.")

ui.flow([
    ("Run a command", "<code>cricket-detector run-all -c &lt;preset&gt;</code> (or any single stage)", True),
    ("run.json", "every stage: wall time, CPU time, peak memory; plus config, CLI, machine, commit, scores", False),
    ("run_history.jsonl", "one line per run, committed to Git: the ledger behind every chart", True),
    ("RESULTS.md", "rebuilt automatically after every run: headline, breakdowns, profiled runs", False),
    ("PERFORMANCE_REPORT.md", "run-against-run comparison with charts, built by a tool from the same records", False),
])

ui.talking_points([
    "The ratio of a stage's CPU time to its wall time tells how many cores it kept busy: ≈ 1 means serial.",
    "A preflight script writes down the machine state before a run (power, free RAM, background CPU, open apps), "
    "because on a laptop that state can change a timing by 2×.",
    "Correctness was decided <b>before</b> each change, at the right strength for that change.",
])

st.subheader("Reading a stage: CPU time ÷ wall time")
c1, c2, c3 = st.columns(3)
with c1:
    ui.card("≈ 1.0 · one core busy", "<p>Serial Python, or a single native call. 11 of 12 hardware threads idle. "
            "Baseline extraction (1.25), RFE (1.0) and the CSV writes (≈ 1) all read like this.</p>")
with c2:
    ui.card("> 1.6 · multi-threaded", "<p>Native code on several threads: C++/OpenMP extraction (≈ 6.9–9), RFE "
            "with all cores (≈ 9). The ratio is the average number of CPUs kept busy.</p>")
with c3:
    ui.card("< 0.5 · waiting or in workers", "<p>The main process waits while worker processes do the work (Phase A "
            "task list, parallel inference). Their CPU time is recorded separately (<code>worker_cpu_s</code>).</p>")

st.subheader("Three strengths of correctness check")
c1, c2, c3 = st.columns(3)
with c1:
    ui.card("Parity · Step 1 (C++)", "<ul><li>Every C++ feature within a relative <b>1e-9</b> of Python "
            "(<code>cpp/tests/test_parity.py</code>)</li><li>Hold-out and CV F1 identical to every digit</li>"
            "<li>8 of 182,912 tiles changed label, all on a decision boundary</li></ul>")
with c2:
    ui.card("Bit-identical · Phase A", "<ul><li>A test runs every Phase A switch and compares outputs bit for "
            "bit</li><li>Same 19,356 support vectors, same scores to 10 digits</li><li>Byte-identical "
            "<code>group_03_output.csv</code></li></ul>")
with c3:
    ui.card("Quality gate · Phase B", "<ul><li>Set in advance: CV, hold-out and in-sample F1 within <b>±0.01</b>"
            "</li><li><code>tools/analysis/quality_gate.py</code> compares run with run</li><li>Also reports tiles "
            "that moved, margin-rule moves and feature overlap</li></ul>")

st.subheader("The profiler kit, from cheap to deep")
st.markdown("""| Tool | Question it answers | Used for | Cost measured here |
|---|---|---|---|
| Descriptor micro-benchmark | which descriptor costs most per tile | choosing what to port to C++ | none (separate script) |
| cProfile + pstats | which Python functions take the time | extraction and training hotspots | ×1.07 on a full run |
| line_profiler | which lines inside a function | the tile loop | small workload only |
| py-spy | sampling flame graph, native frames included | whole pipeline, RFE, SVC | low (sampling) |
| tracemalloc | where memory is allocated | label stage, peak memory | ×3.46 |
| Resource monitor | is the machine actually busy, on how many cores | before/after CPU heat map | low |
| Intel VTune (Hotspots) | CPU time by thread and by library, spin and wait | 12 full and partial runs | profiled runs compared only with each other |""")
st.caption("Overheads: final/RESULTS.md §5 (profiled time ÷ median of the same workload without a profiler).")

run_id = data.KEY["phaseB"].run_id
run_dir = paths.REPO / data.run(run_id)["run_dir"] if data.run(run_id) else None
with st.expander("What a run record looks like (run.json of the first Phase B run)", icon=":material/data_object:"):
    rj = data.read_json(f"{data.run(run_id)['run_dir']}/run.json") if run_dir else None
    if rj:
        st.json({k: rj[k] for k in list(rj)[:14]}, expanded=1)
        st.caption(f"{paths.rel(run_dir / 'run.json')} · showing the first keys; the stages carry wall, CPU, peak "
                   "memory and details per stage.")
    else:
        st.json({k: v for k, v in data.run(run_id).items() if k != "stages"}, expanded=1)
        st.caption("results/ is not on this machine, so this is the run's line in final/run_history.jsonl instead.")

for heading in ["## 2. Controls (keep constant unless they are the variable under test)",
                "## 3. Repeats and statistics", "## 4. Correctness gate (every optimisation)",
                "## 7. Pitfalls to avoid (and mention in the viva)"]:
    ui.doc("docs/hpc/BENCHMARKING_METHODOLOGY.md", heading)
ui.doc("final/steps_python_profilers.md", "## Which tool answers what", title="Read: which profiler answers what")
ui.footer(FILE)
