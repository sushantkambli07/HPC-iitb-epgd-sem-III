import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from showcase import mpi_scatter, ui

FILE = "views/mpi_scatter.py"

ui.header("6 · Live demo", "MPI scatter & gather on the Docker nodes",
          "A small, real MPI job on the team's four Docker nodes (Open MPI, <code>mpirun</code> on node1, one rank per "
          "node): rank 0 broadcasts the job and scatters each rank its share. All four nodes mount the same "
          "<code>/work</code> folder, so by default rank 0 scatters only the <b>chunk numbers</b> and every rank reads "
          "its own images from the shared storage (switch to <b>image bytes</b> to send the images over MPI instead). "
          "Each rank extracts the features of its own images with the pipeline's code (sending rank 0 a point-to-point message after "
          "each one), and Gatherv brings every feature block back to rank 0. Every MPI call is time-stamped on every "
          "rank and replayed below: communication in slow motion, compute fast-forwarded, the clock always in real "
          "time. (<b>Live MPI run</b> runs the whole pipeline on the same nodes.)")

sets = [(label, rel, mpi_scatter.image_count(rel)) for label, rel in mpi_scatter.IMAGE_SETS]
sets = [s for s in sets if s[2] > 0]

# The workflow of the run the sliders below describe (widget values from the previous rerun).
st.subheader("Workflow of the process")
_wf_set = st.session_state.get("mpi_set") or (sets[0] if sets else ("", "data/raw/test", 0))
_wf_last = (st.session_state.get("mpi_scatter_runs") or [None])[-1]
st.image(mpi_scatter.workflow_svg(st.session_state.get("mpi_ranks", 4), st.session_state.get("mpi_n", 8),
                                  mpi_scatter.mean_file_bytes(_wf_set[1]),
                                  _wf_last["meta"].get("launch_s") if _wf_last else None,
                                  st.session_state.get("mpi_mode", "index")), width="stretch")
st.caption("Five phases, left to right. Each lane is a separate process in its own container; the arrows are the "
           "only way data moves between them. The numbers follow the sliders below.")

# ---- the cluster ------------------------------------------------------------------------------------------------
cl = mpi_scatter.cluster()
busy = mpi_scatter.docker_run_busy()
c1, c2, c3 = st.columns(3)
c1.markdown(f"{'✅' if cl.engine else '❌'} **Docker engine:** " + (cl.engine_msg if cl.engine else
            ("no answer: " + cl.engine_msg if "timed out" in cl.engine_msg else "not running")))
c2.markdown(f"{'✅' if cl.image else '❌'} **Image** `cricket-mpi:latest`: "
            + ("built" if cl.image else ("missing: `cd docker\\mpi; docker compose build`" if cl.engine else "not checked")))
c3.markdown(f"{'✅' if cl.ready else '⚠️'} **Nodes running:** {len(cl.running)} of {len(mpi_scatter.NODES)}")
if cl.ready:
    st.caption(" · ".join(f"**{n}**: {v.cpus:g} CPU, {v.mem_mib:,.0f} MiB" if v.cpus and v.mem_mib else f"**{n}**"
                          for n, v in cl.nodes.items()))
else:
    b1, b2, b3 = st.columns([1, 1, 2])
    if not cl.engine and b1.button("Start Docker Desktop", icon=":material/power_settings_new:", key="sg_docker"):
        st.info(mpi_scatter.docker_mpi.start_docker_desktop())
    if cl.engine and cl.image and b1.button("Start the 4 nodes", icon=":material/dns:", key="sg_up"):
        with st.spinner("docker compose up -d …"):
            ok, out = mpi_scatter.docker_mpi.start_nodes()
        mpi_scatter.refresh()
        (st.success if ok else st.error)("Nodes started." if ok else f"docker compose up failed:\n\n{out[-800:]}")
    if b2.button("Check again", icon=":material/refresh:", key="sg_refresh"):
        mpi_scatter.refresh()
        st.rerun()
if busy:
    st.warning("The **Live MPI run** page is using the cluster right now. Wait until it finishes: one MPI job at a time.",
               icon=":material/hourglass_top:")
can_run = bool(cl.ready and sets and mpi_scatter.JOB.is_file() and not busy)

runs: list = st.session_state.setdefault("mpi_scatter_runs", [])

with st.container(border=True):
    k1, k2, k3 = st.columns([1, 1, 1.3])
    with k1:
        ranks = st.slider("MPI ranks", 1, mpi_scatter.MAX_RANKS, 4, key="mpi_ranks",
                          help="mpirun -np <ranks> --map-by node: rank r runs on node (r mod 4) + 1. Up to 4 ranks get "
                               "a node each; 5–8 put a second rank on a node, sharing its one CPU. 1 rank = the serial "
                               "baseline for comparison.")
    with k2:
        n_images = st.slider("Images", 2, 16, 8, key="mpi_n",
                             help="Spread evenly over the chosen folder. Each image is 64 tiles × 3,290 features.")
    with k3:
        chosen = st.selectbox("Image folder", sets or [("—", "", 0)], format_func=lambda s: f"{s[0]} ({s[2]})",
                              key="mpi_set", disabled=not sets)
    mode = st.radio("What rank 0 scatters", list(mpi_scatter.MODES), format_func=mpi_scatter.MODES.get,
                    key="mpi_mode", horizontal=True,
                    help="Chunk numbers: the nodes share storage (/work is the same folder on every node), so only "
                         "(start, stop) travels over MPI, a few bytes per rank, and every rank reads its own files, "
                         "in parallel. Image bytes: rank 0 reads all the files and sends ~0.5 MB per image over TCP, "
                         "which is what you need when the nodes do NOT share storage.")
    where = mpi_scatter.placement(ranks)
    # Estimate from the last real run on these nodes (this session first, else the recorded sample): its start-up
    # (launch to barrier: mpirun over SSH + imports) and its per-image time. Both grow when the laptop is busy.
    start_s, per_image, basis = 25.0, 5.0, "a quiet laptop"
    same = [r for r in runs if r["meta"]["ranks"] == ranks]
    ref = (same or runs or [mpi_scatter.load_sample()])[-1]
    if ref and ref["meta"].get("per_image_mean_s") and ref["meta"].get("launch_s"):
        rm = ref["meta"]
        start_s = max(5.0, rm["launch_s"] - rm["wall_s"])
        # more ranks than nodes: two ranks share a node's one CPU, so each image takes about twice as long
        share = lambda p: max(1.0, p / len(mpi_scatter.NODES))  # noqa: E731
        per_image = rm["per_image_mean_s"] * share(ranks) / share(rm["ranks"])
        basis = f"the run of {mpi_scatter.recorded_local(rm)} ({rm['ranks']} ranks)"
    per_rank = -(-n_images // ranks)
    est = start_s + per_rank * per_image
    st.caption(f"Placement: " + " · ".join(f"{n}: rank {', '.join(map(str, rs))}" for n, rs in where.items() if rs)
               + f". Estimated **≈ {est:.0f} s** from {basis}: ≈ {start_s:.0f} s for mpirun to start the ranks "
               f"over SSH and import the pipeline, then {per_rank} image(s) per rank at ≈ {per_image:.1f} s each.")
    if est > 60:
        st.warning("This would take more than a minute: use fewer images or more ranks. Other containers using the "
                   "CPU (see `docker stats`) slow every node down.", icon=":material/timer:")
    with st.expander("The command", icon=":material/terminal:"):
        st.code(mpi_scatter.pretty_command(ranks, n_images, chosen[1] or "data/raw/test", mode), language="bash")
    go = st.button(f"Run on {ranks} MPI rank{'s' if ranks > 1 else ''}", type="primary",
                   icon=":material/rocket_launch:", disabled=not can_run, key="mpi_go")

if go:
    bar = st.progress(0.0, text=f"mpirun -np {ranks} on node1: starting the ranks over SSH and importing the pipeline…")
    try:
        with st.status(f"mpirun -np {ranks} python3 tools/mpi/mpi_live_demo.py --n {n_images} --scatter {mode}",
                       expanded=True) as status:
            log = st.empty()
            lines: list[str] = []

            def progress(msg: dict) -> None:
                ph, t = msg.get("phase"), msg.get("elapsed", 0)
                if ph == "bcast":
                    text = f"rank 0 broadcast the job: {msg['images']} images over {msg['ranks']} ranks"
                elif ph == "scatter":
                    text = ("rank 0 scattered the chunk numbers; every rank reads its own files from /work"
                            if msg.get("mode") == "index" else "rank 0 read the files and scattered the image bytes")
                elif ph == "compute":
                    who = "rank 0 (itself)" if msg["from"] == 0 else f"message from rank {msg['from']}"
                    text = f"{who}: {msg['image']} done ({msg['done']} of {msg['total']})"
                    bar.progress(msg["done"] / msg["total"] * 0.95, text=text)
                elif ph == "gather":
                    text = "Gatherv: every feature block to rank 0"
                elif ph == "done":
                    text = f"done: {msg['wall_s']} s of MPI time"
                    bar.progress(1.0, text=text)
                else:
                    text = str(msg)
                lines.append(f"[{t:5.1f} s] {text}")
                log.code("\n".join(lines[-12:]), language=None)

            run, tail = mpi_scatter.run_job(ranks, n_images, chosen[1], progress, mode)
            status.update(label=f"MPI run finished: {run['meta']['n_images']} images on {ranks} ranks in "
                                f"{run['meta']['launch_s']:.1f} s (launch to exit)", state="complete", expanded=False)
        runs.append(run)
        st.session_state["mpi_scatter_show"] = len(runs) - 1
    except Exception as exc:  # noqa: BLE001
        bar.empty()
        st.error(f"The MPI run failed: {exc}")

# Which run to show: the chosen one from this session, else the recorded sample.
run = None
if runs:
    idx = st.session_state.get("mpi_scatter_show", len(runs) - 1)
    if len(runs) > 1:
        idx = st.selectbox("Replay run", list(range(len(runs))), index=min(idx, len(runs) - 1),
                           format_func=lambda i: f"Run {i + 1}: {runs[i]['meta']['ranks']} ranks, "
                                                 f"{runs[i]['meta']['n_images']} images, "
                                                 f"{runs[i]['meta']['wall_s']:.1f} s",
                           key="mpi_pick")
    run = runs[idx]
else:
    run = mpi_scatter.load_sample()
    if run:
        st.info(f"Showing a **recorded run** ({mpi_scatter.recorded_local(run['meta'])}, {run['meta']['ranks']} "
                f"ranks on the Docker nodes, {run['meta']['n_images']} images). Press **Run** above for a live one.",
                icon=":material/history:")

if not run:
    ui.missing("a recorded MPI run (presenter/evidence/mpi_scatter_sample.json)", "Press Run to make one.")
    ui.footer(FILE)
    st.stop()

m = run["meta"]
k = [(f"{m['wall_s']:.1f} s", f"MPI time, barrier to reduce ({m['ranks']} ranks, {m['n_images']} images)", True),
     (f"{m['images_per_s']:.2f} img/s" if m.get("images_per_s") else "—", "throughput of this run"),
     ((f"{m['scatter_bytes']:,} bytes", f"scattered by rank 0: chunk numbers only. The ranks read "
       f"{m.get('read_bytes', 0) / 1024 ** 2:.1f} MB of images from shared /work themselves")
      if m.get("scatter_mode") == "index" else
      (f"{m['scatter_bytes'] / 1024 ** 2:.1f} MB", "image bytes scattered by rank 0 over MPI")),
     (f"{m['gather_bytes'] / 1024 ** 2:.1f} MB", "float32 features gathered on rank 0"),
     (f"{m['imbalance']:.2f}×" if m.get("imbalance") else "—", "load imbalance: slowest / fastest rank"),
     ("✓ verified" if m.get("gathered_ok") else "✗ mismatch", "every rank's block checksum matches on rank 0")]
ui.kpis(k, columns=6)

components.html(mpi_scatter.animation_html(run), height=mpi_scatter.component_height(m["ranks"]), scrolling=False)

st.caption(f"{m['mpi'].split(',')[0]} (MPI {m['mpi_version']}) · Python {m['python']} · "
           f"OMP_NUM_THREADS={m['omp_num_threads']} per rank · nodes "
           f"{', '.join(sorted({r['host'] for r in run['ranks']}))}"
           + (f" · launch to exit {m['launch_s']:.1f} s (incl. starting the processes and imports)"
              if m.get("launch_s") else ""))

left, right = st.columns([1.25, 1])
with left:
    st.subheader("Per rank")
    st.dataframe(pd.DataFrame(mpi_scatter.rank_rows(run)), hide_index=True, width="stretch")
    st.caption("Each node is a container with one CPU, and all four share the laptop's cores, memory bandwidth "
               "and power budget (and any other containers running), so per-image times rise when every rank works "
               "at once. For a real speedup, compare a 1-rank run with a 4-rank run below.")
with right:
    st.subheader("Point-to-point messages")
    msgs = mpi_scatter.message_rows(run)
    if msgs:
        st.dataframe(pd.DataFrame(msgs), hide_index=True, width="stretch")
        st.caption("Rank 0 checks its queue (iprobe + recv) only between its own images, so a message can wait "
                   "several seconds after it was sent. A dedicated manager rank would answer at once, but would "
                   "compute nothing.")
    else:
        st.caption("A 1-rank run sends no messages.")

if len(runs) > 1:
    st.subheader("Runs on the Docker nodes, this session")
    rows = [{"Run": i + 1, "Scatter": r["meta"].get("scatter_mode", "bytes"), "Ranks": r["meta"]["ranks"],
             "Images": r["meta"]["n_images"], "Scattered (KB)": round(r["meta"]["scatter_bytes"] / 1024, 2),
             "MPI time (s)": round(r["meta"]["wall_s"], 2), "Images / s": round(r["meta"]["images_per_s"], 3),
             "Per image (s)": round(r["meta"]["per_image_mean_s"], 2), "Imbalance": round(r["meta"]["imbalance"], 2)}
            for i, r in enumerate(runs)]
    df = pd.DataFrame(rows)
    base = df[df["Ranks"] == 1]
    if len(base):
        b = float(base.iloc[-1]["Images / s"])
        df["Speedup vs 1 rank (img/s)"] = (df["Images / s"] / b).round(2)
    st.dataframe(df, hide_index=True, width="stretch")

with st.expander("The MPI calls in the job (tools/mpi/mpi_live_demo.py)", icon=":material/code:"):
    st.code('''comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

job = comm.bcast(job, root=0)                       # 1. same job description on every rank

# 2. scatter, --scatter index (default): only the chunk numbers travel; the nodes share /work
start, stop = comm.scatter(blocks, root=0)          #    rank r gets (start, stop): a few bytes
mine = [(n, (folder / n).read_bytes()) for n in names[start:stop]]   # each rank reads its own files

# 2. scatter, --scatter bytes: rank 0 reads every file and sends the image bytes over MPI
# mine = comm.scatter(chunks, root=0)               #    rank r gets ITS block of images (~0.5 MB each)

for name, data in mine:                             # 3. compute, in this rank's own memory
    local[k] = features_from_arrays(*preprocess(decode_rgb(data)))
    if rank == 0:
        drain()                                     #    iprobe + recv: pick up waiting messages
    else:
        comm.isend({"image": name}, dest=0, tag=7)  # 4. point-to-point progress message

comm.Gatherv(local, [buf, counts, displs, MPI.FLOAT], root=0)   # 5. all blocks -> one buffer on rank 0
t_max = comm.reduce(compute_s, op=MPI.MAX, root=0)              # 6. parallel time
''', language="python")
    st.caption("Launched with `docker compose exec node1 mpirun --hostfile docker/mpi/hostfile -np <ranks> "
               "--map-by node python3 tools/mpi/mpi_live_demo.py` (the MCA flags of run_pipeline_mpi.sh), "
               "OMP_NUM_THREADS=1 per rank. The run file is written to results/mpi_scatter/ through the /work mount.")

ui.source("tools/mpi/mpi_live_demo.py", "presenter/showcase/mpi_scatter.py",
          "src/cricket_detector/features/ (decode_rgb, preprocess, features_from_arrays)")
ui.footer(FILE)
