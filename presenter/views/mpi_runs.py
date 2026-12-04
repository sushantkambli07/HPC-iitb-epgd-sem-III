import pandas as pd
import streamlit as st

from showcase import charts, mpi_runs, ui

FILE = "views/mpi_runs.py"

ui.header("5 · Evidence", "MPI on four Docker nodes: the real pipeline, measured",
          "On 4 Dec we ran the project's own feature-extraction stage across four containers, one MPI rank each, "
          "with <code>-o features.distributed=mpi</code>, and the same command as a single serial process for the "
          "baseline. We did this at three dataset sizes, with a cProfile run on every rank after each pair.")

d = mpi_runs.load()
exps = mpi_runs.experiments(d) if d else []
if not exps:
    ui.missing("results/mpi_docker/runs/ (and its copy presenter/evidence/mpi_docker.json)",
               "Start the containers and run docker\\mpi\\run_mpi_all.bat (docker/mpi/README.md).")
    ui.footer(FILE)
    st.stop()

big = exps[-1]
ser, mpi, cp = big["serial"], big["mpi"], big["cprofile"]
law = mpi_runs.scaling_laws(ser, mpi)
S, eff, kf = mpi_runs.metrics(ser["total_wall_s"], mpi["total_wall_s"], mpi["ranks"])
tr_ser, tr_mpi = mpi_runs.stage(ser, "extract.train"), mpi_runs.stage(mpi, "extract.train")
speedups = [mpi_runs.metrics(e["serial"]["total_wall_s"], e["mpi"]["total_wall_s"], e["mpi"]["ranks"])[0]
            for e in exps]
n_ok = sum(r["status"] == "success" for r in d["runs"])

ui.kpis([
    (f"{S:.2f}×", f"4 ranks vs serial on {big['label']}: {ser['total_wall_s']:,.0f} s → "
                  f"{mpi['total_wall_s']:,.0f} s", True),
    (f"{min(speedups):.2f}–{max(speedups):.2f}×", f"speedup at all {len(exps)} dataset sizes, parallel efficiency "
                                                  f"{eff:.2f} on the largest"),
    (f"{tr_mpi['imbalance_max_min']:.3f}", "slowest ÷ fastest rank in extract.train: the block split is balanced"),
    (f"{tr_mpi['gather_mb']:,.0f} MB in {tr_mpi['gather_s']:.1f} s",
     f"train features gathered to rank 0 over the Docker network "
     f"({tr_mpi['gather_mb'] / tr_mpi['gather_s']:,.0f} MB/s)"),
    (f"{len(d['runs'])} runs", f"{n_ok} succeeded, {len(d['runs']) - n_ok} failed; every one has its own run record"),
], columns=5)

desc_ser = tr_ser["descriptor_s"] / tr_ser["n_images"]
desc_mpi = tr_mpi["descriptor_s"] / tr_mpi["n_images"]
ui.talking_points([
    "Same code and same images: the only change is <code>features.distributed=mpi</code>. Rank 0 lists the images "
    "and broadcasts the list, each rank extracts its own block, and <code>Gatherv</code> brings the features back "
    "to rank 0, which writes the file.",
    f"Four ranks gave {S:.2f}× on {big['label']}. The ranks finished within "
    f"{(tr_mpi['imbalance_max_min'] - 1) * 100:.1f} % of each other and the gather took {tr_mpi['gather_s']:.1f} s, "
    "so neither load balance nor communication is the limit.",
    f"The limit is the laptop. Each rank needed {desc_mpi:.2f} s of descriptor time per image, against "
    f"{desc_ser:.2f} s in the serial run. Four processes share one CPU and its memory bandwidth, so each one runs "
    f"at about half speed. Karp-Flatt e = {law['e']:.2f}, while the code itself is only {law['f']:.1%} serial.",
])

# ---------------------------------------------------------------------------------------------- set-up
st.subheader("How the runs were set up")
ui.flow([
    ("Broadcast", "rank 0 lists the images; <code>bcast</code> sends the list to every rank", False),
    ("Block split", "rank <i>r</i> takes one contiguous block; block sizes differ by at most one image", False),
    ("Extract", "every rank runs the pipeline's descriptors on its block, in its own container and memory", True),
    ("Gatherv", "feature blocks land on rank 0 in input order; <code>reduce</code> MAX / MIN collects the timings",
     False),
    ("Write", "rank 0 writes one float32 <code>.npz</code> table, exactly as the serial run does", False),
])
env = mpi.get("environment") or {}
limits = {n: v.get("limit_mib") for n, v in (mpi.get("stats") or {}).items()}
c1, c2, c3 = st.columns(3)
with c1:
    ui.card("Cluster", f"<p>{len(mpi['hosts'])} Docker containers ({', '.join(mpi['hosts'])}) on one laptop, Open MPI "
                       "over the Docker bridge network, one rank per container (<code>--map-by node</code>)."
            + (f" Memory limits: node1 {limits.get('node1', 0):,.0f} MiB (rank 0 holds every feature row), the "
               f"others {limits.get('node2', 0):,.0f} MiB." if limits else "") + "</p>")
with c2:
    ui.card("Software and CPU", f"<p>Python {env.get('python')} on Linux (WSL 2). The VM shows "
                                f"{env.get('cpu_logical_cores')} logical CPUs to every container. "
                                "One thread per process (<code>OMP / OpenBLAS / MKL_NUM_THREADS=1</code>), so the "
                                "ranks never compete with hidden helper threads.</p>")
with c3:
    ui.card("A fair baseline", "<p>The serial run uses the same container, images, code and settings: Python "
                               "descriptors, float32 <code>.npz</code> tables, OpenCV serial, one thread. Only the MPI "
                               "switch differs. Timings come from runs <b>without</b> cProfile.</p>")

# ---------------------------------------------------------------------------------------------- sizes
st.subheader(f"Serial vs 4 ranks at {len(exps)} dataset sizes")
ui.show_chart(charts.mpi_sizes(exps, height=110 + 80 * len(exps)), key="mpi_sizes",
              alt=f"Pipeline wall time, serial vs 4 MPI ranks: {', '.join(f'{x:.2f}×' for x in speedups)} faster")
rows = []
for e in exps:
    s, m = e["serial"], e["mpi"]
    sp, ef, k = mpi_runs.metrics(s["total_wall_s"], m["total_wall_s"], m["ranks"])
    hsp = mpi_runs.metrics(s.get("host_wall_s"), m.get("host_wall_s"), m["ranks"])[0]
    rows.append({"Images (train + test)": e["label"], "Serial (s)": s["total_wall_s"],
                 "MPI, 4 ranks (s)": m["total_wall_s"], "Speedup": sp, "Efficiency": ef, "Karp-Flatt e": k,
                 "End to end on the host: serial (s)": s.get("host_wall_s"),
                 "End to end on the host: MPI (s)": m.get("host_wall_s"), "Host speedup": hsp})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
    "Serial (s)": st.column_config.NumberColumn(format="%,.1f"),
    "MPI, 4 ranks (s)": st.column_config.NumberColumn(format="%,.1f"),
    "Speedup": st.column_config.NumberColumn(format="%.2f×"),
    "Efficiency": st.column_config.NumberColumn(format="%.2f"),
    "Karp-Flatt e": st.column_config.NumberColumn(format="%.3f"),
    "End to end on the host: serial (s)": st.column_config.NumberColumn(format="%,.1f"),
    "End to end on the host: MPI (s)": st.column_config.NumberColumn(format="%,.1f"),
    "Host speedup": st.column_config.NumberColumn(format="%.2f×")})
launch = [r.get("host_wall_s") - r["total_wall_s"] for e in exps for r in (e["serial"], e["mpi"])
          if r.get("host_wall_s")]
laws = [mpi_runs.scaling_laws(e["serial"], e["mpi"]) for e in exps]
st.caption("Speedup = serial ÷ MPI; efficiency = speedup ÷ 4 ranks; Karp-Flatt e = (1/S − 1/p) ÷ (1 − 1/p), the "
           "serial fraction the measured speedup implies. *End to end on the host* adds launching and closing the "
           f"processes in the containers ({min(launch):.0f}–{max(launch):.0f} s here), which weighs more on the small "
           "sets. From the smallest set to the largest, rank 0's own serial share rises only from "
           f"{laws[0]['f']:.1%} to {laws[-1]['f']:.1%}, while e rises from {laws[0]['e']:.2f} to "
           f"{laws[-1]['e']:.2f}: the loss comes from the ranks slowing each other down.")

# ---------------------------------------------------------------------------------------------- one experiment
st.subheader("Inside one experiment")
choice = st.segmented_control("Dataset", [e["label"] for e in exps], default=big["label"], key="mpi_exp",
                              help="The serial, MPI and cProfile runs made on the same images.")
exp = next((e for e in exps if e["label"] == choice), big)
e_ser, e_mpi, e_cp = exp["serial"], exp["mpi"], exp["cprofile"]
e_law = mpi_runs.scaling_laws(e_ser, e_mpi)
st.caption(f"Serial run `{e_ser['run_id']}` · MPI run `{e_mpi['run_id']}`"
           + (f" · cProfile run `{e_cp['run_id']}`" if e_cp else ""))

stage_rows = []
for s in e_mpi["stages"]:
    b = mpi_runs.stage(e_ser, s["name"])
    if s.get("mpi_ranks"):
        sp, ef, k = mpi_runs.metrics(b.get("wall_s"), s.get("wall_s"), s["mpi_ranks"])
        stage_rows.append({"Stage": s["name"], "Who runs it": f"{s['mpi_ranks']} ranks", "Serial (s)": b.get("wall_s"),
                           "MPI (s)": s.get("wall_s"), "Speedup": sp, "Efficiency": ef, "Karp-Flatt e": k})
    else:
        a, c = b.get("wall_s"), s.get("wall_s")
        stage_rows.append({"Stage": s["name"], "Who runs it": "rank 0 alone", "Serial (s)": a, "MPI (s)": c,
                           "Speedup": a / c if a and c else None, "Efficiency": None, "Karp-Flatt e": None})
st.dataframe(pd.DataFrame(stage_rows), hide_index=True, width="stretch", column_config={
    "Serial (s)": st.column_config.NumberColumn(format="%,.2f"), "MPI (s)": st.column_config.NumberColumn(format="%,.2f"),
    "Speedup": st.column_config.NumberColumn(format="%.2f×"), "Efficiency": st.column_config.NumberColumn(format="%.2f"),
    "Karp-Flatt e": st.column_config.NumberColumn(format="%.3f")})

mpi_stages = [s for s in e_mpi["stages"] if s.get("mpi_ranks")]
tabs = st.tabs([f"Per rank · {s['name']}" for s in mpi_stages])
for tab, s in zip(tabs, mpi_stages):
    with tab:
        ranks = mpi_runs.per_rank(s)
        outside = (s.get("wall_s") or 0) - (s.get("rank_seconds_max") or 0)
        ser_stage = mpi_runs.stage(e_ser, s["name"])
        ui.kpis([
            (f"{s['imbalance_max_min']:.3f}", f"load imbalance: slowest {s['rank_seconds_max']:,.1f} s ÷ fastest "
                                              f"{s['rank_seconds_min']:,.1f} s (1.000 = perfect)"),
            (f"{outside:,.1f} s", f"of the {s['wall_s']:,.1f} s stage outside the slowest rank's compute "
                                  f"({outside / s['wall_s']:.1%}): listing, broadcast, barrier, gather, assembly"),
            (f"{s['gather_mb']:,.1f} MB", f"gathered to rank 0 in {s['gather_s']:.2f} s "
                                          f"({s['gather_mb'] / s['gather_s']:,.0f} MB/s)"),
            (f"{ser_stage.get('descriptor_s', 0) / ser_stage.get('n_images', 1):.2f} → "
             f"{s.get('descriptor_s', 0) / s.get('n_images', 1):.2f} s",
             "descriptor time per image: serial process → inside a rank (four ranks share the CPU)"),
        ], columns=4)
        ui.show_chart(charts.mpi_ranks(ranks), key=f"mpi_ranks_{exp['n_images']}_{s['name']}",
                      alt=f"Seconds per rank in {s['name']}: descriptors, image loading and other")
        with st.expander("Table view", icon=":material/table:"):
            st.dataframe(pd.DataFrame(ranks).rename(columns={
                "rank": "Rank", "host": "Host", "images": "Images", "seconds": "Seconds", "load_wait_s": "Loading (s)",
                "descriptor_s": "Descriptors (s)", "peak_rss_mb": "Peak memory (MB)"}), hide_index=True, width="stretch")

st.markdown("**What the containers did** (`docker stats`, one sample per second)")
c1, c2 = st.columns(2)
for col, run, title in ((c1, e_ser, "Serial run: only node1 works"), (c2, e_mpi, "MPI run: all four nodes work")):
    with col:
        st.markdown(f"*{title}*")
        if run.get("stats"):
            ui.show_chart(charts.mpi_cpu(run["stats"]), key=f"mpi_cpu_{run['run_id']}",
                          alt=f"CPU % of one core per container during the {title.split(':')[0].lower()}")
        else:
            ui.missing(f"the docker stats file of run {run['run_id']}")
stat_rows = []
for run, label in ((e_ser, "serial"), (e_mpi, "MPI")):
    for node, v in sorted((run.get("stats") or {}).items()):
        stat_rows.append({"Run": label, "Container": node, "Peak CPU %": v["peak_cpu"], "Mean busy CPU %": v["mean_busy_cpu"],
                          "Peak memory (MiB)": v["peak_mem_mib"], "Limit (MiB)": v["limit_mib"],
                          "Network in (MiB)": v["net_rx_mib"], "Network out (MiB)": v["net_tx_mib"],
                          "Disk read (MiB)": v["disk_read_mib"], "Disk write (MiB)": v["disk_write_mib"]})
if stat_rows:
    with st.expander("Container table: CPU, memory, network and disk", icon=":material/table:"):
        num = st.column_config.NumberColumn(format="%,.0f")
        st.dataframe(pd.DataFrame(stat_rows), hide_index=True, width="stretch",
                     column_config={c: num for c in stat_rows[0] if c not in ("Run", "Container")})
        st.caption("CPU % is of one core (100 % = one CPU busy); *mean busy* averages the samples above 1 %. "
                   "Network and disk are the change during the run. In the MPI run node1 receives what the other "
                   "three nodes send: the gathered feature blocks.")

# ---------------------------------------------------------------------------------------------- scaling laws
st.subheader("Why 4 ranks give about 2×, not 4×")
c1, c2 = st.columns([1.25, 1])
with c1:
    ui.show_chart(charts.mpi_scaling(e_law), key=f"mpi_scaling_{exp['n_images']}",
                  alt=f"Measured {e_law['S']:.2f}× on {e_law['p']} ranks against Amdahl and Gustafson predictions")
with c2:
    ui.card("Amdahl: what the code allows",
            f"<p>Rank 0 works alone for only <b>{e_law['serial_part_s']:,.1f} s</b> (start-up, listing, gather, "
            f"assembly, writing), so f = <b>{e_law['f']:.1%}</b> of the serial run. The code alone would allow "
            f"<b>{e_law['amdahl_p']:.2f}×</b> on {e_law['p']} ranks and {e_law['amdahl_inf']:,.0f}× at most.</p>")
    st.write("")
    ui.card("Karp-Flatt: what was measured",
            f"<p>The measured {e_law['S']:.2f}× implies e = <b>{e_law['e']:.3f}</b>: the run behaves as if "
            f"{e_law['e']:.0%} of it were serial. The gap is hardware contention: four busy processes on one "
            f"laptop's cores and memory. If e stayed the same, more ranks would top out near "
            f"<b>{e_law['amdahl_e_inf']:.1f}×</b>.</p>", kind="warn")
    st.write("")
    ui.card("Gustafson: if the work grew",
            f"<p>With more images per rank, the serial share of the parallel run is s = {e_law['s']:.1%}, so the "
            f"scaled speedup on {e_law['p']} ranks would be <b>{e_law['gustafson_p']:.2f}×</b>, on machines that "
            "add real cores.</p>")

# ---------------------------------------------------------------------------------------------- hotspots
if e_cp and e_cp.get("hotspots"):
    st.subheader("Where a rank spends its time (cProfile)")
    over = (e_cp["total_wall_s"] / e_mpi["total_wall_s"] - 1) * 100
    rank_names = sorted(e_cp["hotspots"], key=lambda k: int("".join(ch for ch in k if ch.isdigit()) or 0))
    rank = st.segmented_control("Rank", rank_names, default=rank_names[0], key=f"mpi_rank_{exp['n_images']}")
    h = e_cp["hotspots"].get(rank or rank_names[0])
    top = h["rows"][:12]
    c1, c2 = st.columns([1.5, 1])
    with c1:
        ui.show_chart(charts.hbar([r[0] for r in top], [r[2] for r in top],
                                  text=[f"{r[2]:,.1f} s · {r[2] / h['total_s']:.1%}" for r in top],
                                  title=f"Own time (s), of {h['total_s']:,.0f} s profiled on {rank}"),
                      key=f"mpi_hot_{exp['n_images']}_{rank}", alt=f"Top functions by own time on {rank}")
    with c2:
        lbp = next((r for r in h["rows"] if "local_binary_pattern" in r[0]), None)
        ui.card("Reading it", "<p>Every rank shows the same profile, as it should for an even block split. "
                + (f"Local binary patterns alone take <b>{lbp[2] / h['total_s']:.0%}</b> of a rank's time; " if lbp
                   else "")
                + "OpenCV filtering, NumPy reductions, image resizing (<code>zoom_shift</code>) and HOG follow. "
                "These are the same Python descriptors the C++/OpenMP library replaced in Step 1.</p>")
        st.write("")
        ui.card("Profiling has a cost", f"<p>The cProfile run took <b>{e_cp['total_wall_s']:,.0f} s</b> against "
                                        f"{e_mpi['total_wall_s']:,.0f} s without it (<b>+{over:.0f} %</b>). Its "
                                        "numbers say <i>where</i> the time goes; every speedup on this page comes "
                                        "from the runs without profiling.</p>", kind="warn")
    with st.expander("Table view", icon=":material/table:"):
        st.dataframe(pd.DataFrame(h["rows"], columns=["Function", "Calls", "Own (s)", "Cumulative (s)"]),
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------------------------------------- every run
st.subheader("Every MPI run, as recorded")
ledger = []
for r in d["runs"]:
    ledger.append({"Started (IST)": mpi_runs.started_ist(r), "Run id": r["run_id"],
                   "Mode": mpi_runs.MODE_LABEL[r["mode"]], "Images": mpi_runs.dataset_label(r),
                   "Pipeline wall (s)": r["total_wall_s"],
                   "End to end on the host (s)": r.get("host_wall_s") if r["status"] == "success" else None,
                   "Peak memory, rank 0 (MB)": r["peak_rss_mb"], "Status": r["status"], "Error": r.get("error") or ""})
st.dataframe(pd.DataFrame(ledger), hide_index=True, width="stretch", column_config={
    "Started (IST)": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
    "Pipeline wall (s)": st.column_config.NumberColumn(format="%,.1f"),
    "End to end on the host (s)": st.column_config.NumberColumn(format="%,.1f"),
    "Peak memory, rank 0 (MB)": st.column_config.NumberColumn(format="%,.0f")})
failed = [r for r in d["runs"] if r["status"] != "success"]
for r in failed:
    ui.card(f"The failed run: {r['run_id']}",
            f"<p><code>{ui.esc(r.get('error') or 'no error recorded')}</code></p>"
            "<p style='margin-top:.4rem'>The augmented images were given without their own annotation and test "
            "folders, so the pipeline rebuilt <code>augmented.csv</code> inside <code>data/annotations</code>, next "
            "to the original batch files it is derived from, and the same image appeared twice. "
            "<code>run_pipeline_mpi.sh</code> now passes <code>paths.annotations</code> and "
            "<code>paths.test_images</code> of the augmented set, and the next three runs succeeded.</p>", kind="warn")
st.caption(f"Read from `{d['source']}`" + (f" (copy made {d['built']})" if d["source"] != "results/mpi_docker" else "")
           + ". Run ids carry the container's UTC start time; the table shows IST.")

# ---------------------------------------------------------------------------------------------- limits
st.subheader("What this experiment does not show")
c1, c2, c3 = st.columns(3)
with c1:
    ui.card("One laptop, not a cluster", "<p>All four containers share one CPU, so MPI cannot add cores here. The "
                                         "network is a virtual bridge in memory: no cable latency. It proves the "
                                         "distributed-memory design, the launch and the communication cost.</p>")
with c2:
    ui.card("Python descriptors, extract stage only", "<p>These runs use the Python descriptors on one thread per "
                                                      "rank, and only the extract stage. Their times do not compare "
                                                      "with the journey's: Phase B extracts all 2,858 images in "
                                                      "443 s with C++/OpenMP.</p>")
with c3:
    ui.card("Next on this path", f"<p>Hybrid MPI × OpenMP (<code>-o features.backend=cpp</code>), all "
                                 f"{big['serial'].get('available_train') or 2282:,} augmented training images, a "
                                 "rank sweep 1 → 8, and then two laptops, where each rank brings its own cores.</p>")

# ---------------------------------------------------------------------------------------------- reports
st.subheader("The reports these numbers come from")
for e in exps:
    rid = e["mpi"]["run_id"]
    md = f"results/mpi_docker/report_{rid}.md"
    pdf = mpi_runs.RESULTS_DIR / f"report_{rid}.pdf"
    ui.doc(md, title=f"Read: serial vs MPI report, {e['label']}")
    if pdf.is_file():
        st.download_button(f"Download the PDF report ({e['label']})", pdf.read_bytes(), file_name=pdf.name,
                           mime="application/pdf", icon=":material/picture_as_pdf:", key=f"pdf_{rid}")
ui.source("results/mpi_docker/runs/*/run.json", "results/mpi_docker/docker_stats_*.csv",
          "results/mpi_docker/report_*.md", "docker/mpi/run_pipeline_mpi.sh", "tools/mpi/consolidated_report.py")
ui.footer(FILE)
