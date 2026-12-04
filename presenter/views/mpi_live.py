from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from showcase import mpi_live, paths, ui

FILE = "views/mpi_live.py"

ui.header("6 · Live demo", "MPI live: scatter, compute, gather",
          "A real MPI job on this laptop, started from this page: rank 0 broadcasts the job, scatters the images to "
          "every rank, each rank extracts the features of its own images with the pipeline's code (sending rank 0 a "
          "point-to-point message after each one), and Gatherv brings every feature block back to rank 0. Every MPI "
          "call is time-stamped on every rank and replayed below.")

ui.talking_points([
    "MPI = separate processes with <b>separate memory</b>. Nothing is shared: every byte a rank needs travels in a "
    "message. Watch the images leave rank 0 (<b>scatter</b>) and the features come back (<b>gather</b>).",
    "The amber envelopes are <b>point-to-point</b> messages. Rank 0 is also computing, so it only picks them up "
    "between its own images: the message waits in its receive queue. That is the cost of the SPMD pattern.",
    "Communication takes milliseconds and compute takes seconds, so the replay shows communication in slow motion. "
    "The clock and the timeline always show the real recorded time.",
])

rt = mpi_live.runtime()
sets = [(label, rel, mpi_live.image_count(rel)) for label, rel in mpi_live.IMAGE_SETS]
sets = [s for s in sets if s[2] > 0]

# The workflow of the run the sliders below describe (widget values from the previous rerun).
st.subheader("Workflow of the process")
_wf_set = st.session_state.get("mpi_set") or (sets[0] if sets else ("", "data/raw/test", 0))
_wf_last = (st.session_state.get("mpi_live_runs") or [None])[-1]
st.image(mpi_live.workflow_svg(st.session_state.get("mpi_ranks", 4), st.session_state.get("mpi_n", 8),
                               mpi_live.mean_file_bytes(_wf_set[1]),
                               _wf_last["meta"].get("launch_s") if _wf_last else None), width="stretch")
st.caption("Five phases, left to right. Each lane is a separate process with its own memory; the arrows are the "
           "only way data moves between them. The numbers follow the sliders below.")

mem = mpi_live.free_memory_mb()
can_run = bool(rt["mpiexec"] and rt["python"] and sets and mpi_live.JOB.is_file())

c1, c2, c3 = st.columns(3)
c1.markdown(f"{'✅' if rt['mpiexec'] else '❌'} **MPI launcher:** "
            + (f"`{rt['mpiexec']}`" if rt["mpiexec"] else "not found (install MS-MPI or OpenMPI)"))
c2.markdown(f"{'✅' if rt['python'] else '❌'} **Python for the ranks:** "
            + (f"`{paths.rel(Path(rt['python']))}` ({rt['python_version']}, mpi4py)"
               if rt["python"] else "none with mpi4py + the pipeline's packages (Python 3.11+)"))
c3.markdown(f"{'✅' if sets else '❌'} **Images:** " + (f"{sum(s[2] for s in sets):,} in {len(sets)} folder(s)"
                                                      if sets else "none under data/raw/"))
if not can_run:
    with st.expander("Why the live run is unavailable", icon=":material/info:"):
        st.write("The page needs `mpiexec` and a Python with `mpi4py` and the pipeline's packages "
                 "(see `tools/mpi/README.md` and `scripts/setup_env.ps1`). Tried:")
        st.code("\n".join(rt["tried"]) or "no Python found", language=None)

runs: list = st.session_state.setdefault("mpi_live_runs", [])

with st.container(border=True):
    k1, k2, k3 = st.columns([1, 1, 1.3])
    with k1:
        ranks = st.slider("MPI ranks (processes)", 1, 6, 4, key="mpi_ranks",
                          help="mpiexec -n <ranks>. Each rank is a separate Python process with its own memory "
                               "(about 150 MB each). 1 rank = the serial baseline for comparison.")
    with k2:
        n_images = st.slider("Images", 2, 16, 8, key="mpi_n",
                             help="Spread evenly over the chosen folder. Each image is 64 tiles × 3,290 features.")
    with k3:
        chosen = st.selectbox("Image folder", sets or [("—", "", 0)], format_func=lambda s: f"{s[0]} ({s[2]})",
                              key="mpi_set", disabled=not sets)
    per_image = 3.5 * max(1.0, ranks / 1.4) ** 0.75          # contended per-image time on this laptop
    for r in reversed(runs):                                 # better: the last real run with these ranks
        if r["meta"]["ranks"] == ranks and r["meta"].get("per_image_mean_s"):
            per_image = r["meta"]["per_image_mean_s"]
            break
    est = 9 + -(-n_images // ranks) * per_image
    need = ranks * 160
    note = f"Estimated **≈ {est:.0f} s** (≈ 9 s to start {ranks} Python processes, then {-(-n_images // ranks)} " \
           f"image(s) per rank at ≈ {per_image:.1f} s each while {ranks} ranks share the CPU)."
    if mem is not None:
        note += f" Free memory: {mem:,.0f} MB; the ranks need about {need:,} MB."
    st.caption(note)
    if est > 60:
        st.warning("This would take more than a minute: use fewer images or more ranks.", icon=":material/timer:")
    if mem is not None and mem < need:
        st.warning(f"Only {mem:,.0f} MB of memory is free; {ranks} ranks need about {need:,} MB. Close other "
                   "programs or use fewer ranks, or Windows will start paging and the run slows down a lot.",
                   icon=":material/memory:")
    go = st.button(f"Run on {ranks} MPI rank{'s' if ranks > 1 else ''}", type="primary",
                   icon=":material/rocket_launch:", disabled=not can_run, key="mpi_go")

if go:
    bar = st.progress(0.0, text=f"Starting mpiexec -n {ranks}: launching {ranks} Python processes…")
    try:
        with st.status(f"mpiexec -n {ranks} python tools/mpi/mpi_live_demo.py --n {n_images}", expanded=True) as status:
            log = st.empty()
            lines: list[str] = []

            def progress(msg: dict) -> None:
                ph, t = msg.get("phase"), msg.get("elapsed", 0)
                if ph == "bcast":
                    text = f"rank 0 broadcast the job: {msg['images']} images over {msg['ranks']} ranks"
                elif ph == "scatter":
                    text = "rank 0 scattered the images to every rank"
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

            run, tail = mpi_live.run_job(ranks, n_images, chosen[1], progress)
            status.update(label=f"MPI run finished: {run['meta']['n_images']} images on {ranks} ranks in "
                                f"{run['meta']['launch_s']:.1f} s (launch to exit)", state="complete", expanded=False)
        runs.append(run)
        st.session_state["mpi_live_show"] = len(runs) - 1
    except Exception as exc:  # noqa: BLE001
        bar.empty()
        st.error(f"The MPI run failed: {exc}")

# Which run to show: the chosen one from this session, else the recorded sample.
run = None
if runs:
    idx = st.session_state.get("mpi_live_show", len(runs) - 1)
    if len(runs) > 1:
        idx = st.selectbox("Replay run", list(range(len(runs))), index=min(idx, len(runs) - 1),
                           format_func=lambda i: f"Run {i + 1}: {runs[i]['meta']['ranks']} ranks, "
                                                 f"{runs[i]['meta']['n_images']} images, "
                                                 f"{runs[i]['meta']['wall_s']:.1f} s",
                           key="mpi_pick")
    run = runs[idx]
else:
    run = mpi_live.load_sample()
    if run:
        st.info(f"Showing a **recorded run** ({run['meta']['recorded'].replace('T', ' ')}, {run['meta']['ranks']} "
                f"ranks, {run['meta']['n_images']} images on {run['meta']['host']}). Press **Run** above for a live one.",
                icon=":material/history:")

if not run:
    ui.missing("a recorded MPI run (presenter/evidence/mpi_live_sample.json)", "Press Run to make one.")
    ui.footer(FILE)
    st.stop()

m = run["meta"]
k = [(f"{m['wall_s']:.1f} s", f"MPI time, barrier to reduce ({m['ranks']} ranks, {m['n_images']} images)", True),
     (f"{m['images_per_s']:.2f} img/s" if m.get("images_per_s") else "—", "throughput of this run"),
     (f"{m['scatter_bytes'] / 1024 ** 2:.1f} MB", "image bytes scattered by rank 0"),
     (f"{m['gather_bytes'] / 1024 ** 2:.1f} MB", "float32 features gathered on rank 0"),
     (f"{m['imbalance']:.2f}×" if m.get("imbalance") else "—", "load imbalance: slowest / fastest rank"),
     ("✓ verified" if m.get("gathered_ok") else "✗ mismatch", "every rank's block checksum matches on rank 0")]
ui.kpis(k, columns=6)

components.html(mpi_live.animation_html(run), height=mpi_live.component_height(m["ranks"]), scrolling=False)

st.caption(f"{m['mpi']} (MPI {m['mpi_version']}) · Python {m['python']} · OMP_NUM_THREADS={m['omp_num_threads']} "
           f"per rank · host {m['host']}"
           + (f" · launch to exit {m['launch_s']:.1f} s (incl. starting the processes and imports)"
              if m.get("launch_s") else ""))

left, right = st.columns([1.25, 1])
with left:
    st.subheader("Per rank")
    st.dataframe(pd.DataFrame(mpi_live.rank_rows(run)), hide_index=True, width="stretch")
    st.caption("Per-image times are measured while all ranks run at once: on this 15 W laptop the ranks share "
               "cores, caches, memory bandwidth and the power budget, so each image takes longer than it would "
               "alone. For a real speedup, compare a 1-rank run with a 4-rank run below.")
with right:
    st.subheader("Point-to-point messages")
    msgs = mpi_live.message_rows(run)
    if msgs:
        st.dataframe(pd.DataFrame(msgs), hide_index=True, width="stretch")
        st.caption("Rank 0 checks its queue (iprobe + recv) only between its own images, so a message can wait "
                   "several seconds after it was sent. A dedicated manager rank would answer at once, but would "
                   "compute nothing.")
    else:
        st.caption("A 1-rank run sends no messages.")

if len(runs) > 1:
    st.subheader("Runs on this machine, this session")
    rows = [{"Run": i + 1, "Ranks": r["meta"]["ranks"], "Images": r["meta"]["n_images"],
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
mine = comm.scatter(chunks, root=0)                 # 2. rank r gets ITS block of images (raw bytes)

for name, data in mine:                             # 3. compute, in this rank's own memory
    local[k] = features_from_arrays(*preprocess(decode_rgb(data)))
    if rank == 0:
        drain()                                     #    iprobe + recv: pick up waiting messages
    else:
        comm.isend({"image": name}, dest=0, tag=7)  # 4. point-to-point progress message

comm.Gatherv(local, [buf, counts, displs, MPI.FLOAT], root=0)   # 5. all blocks -> one buffer on rank 0
t_max = comm.reduce(compute_s, op=MPI.MAX, root=0)              # 6. parallel time
''', language="python")
    st.caption("Launched as `mpiexec -n <ranks> python tools/mpi/mpi_live_demo.py --n <images> --out run.json` "
               "with OMP_NUM_THREADS=1, so ranks × threads stays within the cores.")

ui.source("tools/mpi/mpi_live_demo.py", "presenter/showcase/mpi_live.py",
          "src/cricket_detector/features/ (decode_rgb, preprocess, features_from_arrays)")
ui.footer(FILE)
