from datetime import datetime

import pandas as pd
import streamlit as st
from showcase import charts, mpi_live, mpi_runs, ui

FILE = "views/mpi_live.py"

ui.header("6 · Live demo", "Live MPI run: 50 images on four Docker nodes",
          "Start the project's MPI pipeline from this page and watch the cluster work. <code>mpirun</code> on node1 "
          "reaches the other containers over SSH, an Open MPI daemon there starts one Python rank, the ranks split "
          "the images, and <code>Gatherv</code> brings the features back to rank 0. Same script, same settings and "
          "same 50 + 64 images as the run recorded on 4 Dec.")

STATE_ICON = {"done": ":green[:material/check_circle:]", "running": ":blue[:material/autorenew:]",
              "failed": ":red[:material/error:]", "waiting": ":gray[:material/radio_button_unchecked:]"}
ROLE_ORDER = ["mpirun: the launcher", "run script (bash)", "SSH client: mpirun reaching another node",
              "SSH server", "SSH session from node1", "Open MPI daemon (started over SSH by mpirun)",
              "Python rank: runs the pipeline", "keeps the container alive", "container init", ""]

cl = mpi_live.cluster()
run = mpi_live.current()
busy = run is not None and run.active
rec = mpi_live.recorded()

# ---------------------------------------------------------------------------------------------- 1. cluster
st.subheader("1 · The cluster")
c1, c2, c3 = st.columns(3)
n_up = len(cl.running)
if cl.engine:
    c1.markdown(f"✅ **Docker engine:** {ui.esc(cl.engine_msg)}")
    c2.markdown(f"{'✅' if cl.image else '❌'} **Image** `{mpi_live.IMAGE}`: {'built' if cl.image else 'not built'}")
    c3.markdown(f"{'✅' if n_up == len(mpi_live.NODES) else '⚠️'} **Nodes:** {n_up} of {len(mpi_live.NODES)} running")
else:
    c1.markdown("❌ **Docker engine:** not running", help=cl.engine_msg)
    c2.markdown(f"⚪ **Image** `{mpi_live.IMAGE}`: not checked")
    c3.markdown("⚪ **Nodes:** not checked")

cols = st.columns(len(mpi_live.NODES))
for col, (name, node) in zip(cols, cl.nodes.items(), strict=True):
    with col:
        limits = " · ".join(x for x in (f"{node.cpus:g} CPU" if node.cpus else "",
                                        f"{node.mem_mib:,.0f} MiB" if node.mem_mib else "") if x)
        ui.card(f"{name} · {'head' if name == 'node1' else 'worker'}",
                f"<p><b>{ui.esc(node.state if cl.engine else 'not checked')}</b>"
                f"{' · ' + ui.esc(node.status) if node.status else ''}</p>"
                f"<p>{ui.esc(limits) or 'no limits read'}</p>"
                f"<p>{'runs mpirun and rank 0, gathers every feature block' if name == 'node1' else 'runs one rank'}</p>")

with st.container(horizontal=True, vertical_alignment="center"):
    if not cl.engine and st.button("Start Docker Desktop", icon=":material/power_settings_new:", key="ml_dd"):
        st.session_state["ml_msg"] = ("info", mpi_live.start_docker_desktop())
        st.rerun()
    if cl.engine and cl.image and n_up < len(mpi_live.NODES) and st.button(
            "Start the four nodes", icon=":material/play_arrow:", key="ml_up", disabled=busy):
        with st.spinner("docker compose up -d …"):
            ok, out = mpi_live.start_nodes()
        st.session_state["ml_msg"] = ("success" if ok else "error",
                                      "The four nodes are up." if ok else f"docker compose up failed:\n\n```\n{out}\n```")
        st.rerun()
    if cl.ready and st.button("Say hello from every rank", icon=":material/waving_hand:", key="ml_hello",
                              disabled=busy, help="docker/mpi/hello_mpi.py on 4 ranks: each rank names its container, "
                                                  "then one broadcast, one reduce and one gather. A few seconds."):
        with st.spinner("mpirun -np 4 python3 docker/mpi/hello_mpi.py …"):
            ok, out = mpi_live.hello(4)
        st.session_state["ml_hello_out"] = (ok, out)
    if st.button("Check again", icon=":material/refresh:", key="ml_refresh"):
        mpi_live.refresh()
        st.rerun()

msg = st.session_state.pop("ml_msg", None)
if msg:
    getattr(st, msg[0])(msg[1])
if not cl.engine:
    st.info("Docker Desktop is not running. Start it (button above, or from the Start menu), wait about a minute, "
            "then press **Check again**.", icon=":material/info:")
elif not cl.image:
    st.warning("Build the image once (5–10 minutes), from the repository root: "
               "`cd docker\\mpi; docker compose build`, then press **Check again**.", icon=":material/build:")
hello_out = st.session_state.get("ml_hello_out")
if hello_out:
    st.caption("`mpirun --hostfile docker/mpi/hostfile -np 4 --map-by node python3 docker/mpi/hello_mpi.py`, "
               "run inside node1:" if hello_out[0] else "The hello-world check failed:")
    st.code(hello_out[1] or "(no output)", language=None)

# ---------------------------------------------------------------------------------------------- 2. start
st.subheader("2 · Start the run")
ui.flow([
    ("docker exec", "the app runs <code>run_pipeline_mpi.sh</code> inside node1 as <code>mpiuser</code>", False),
    ("mpirun", "on node1: reads the hostfile, places one rank per node (<code>--map-by node</code>)", False),
    ("SSH + orted", "mpirun opens an SSH session to each other node and starts an Open MPI daemon there", False),
    ("Ranks", "each daemon starts <code>python3 -m cricket_detector</code>; together they form COMM_WORLD", True),
    ("bcast · extract", "rank 0 broadcasts the image list; each rank extracts its own block", True),
    ("Gatherv · write", "the feature blocks travel to rank 0 over the Docker network; rank 0 writes the table",
     False),
])

left, right = st.columns([1, 1.4], vertical_alignment="top")
with left:
    mode = st.segmented_control("Mode", list(mpi_live.MODES), default="MPI · 4 ranks", key="ml_mode",
                                required=True, disabled=busy) or "MPI · 4 ranks"
    ranks = mpi_live.MODES[mode]
    ref = rec.get("serial" if ranks == 0 else f"mpi{ranks}")
    ser = rec.get("serial")
    lines = [f"**Images:** 50 training images (`{mpi_live.TRAIN_50}`) + the 64 test images"]
    if ranks:
        where = ", ".join(f"rank {r} → {n}" for n, rs in mpi_live.placement(ranks).items() for r in rs)
        lines.append(f"**Placement:** {where}")
    else:
        lines.append("**Placement:** one Python process on node1, no MPI: the baseline")
    if ref:
        lines.append(f"**Recorded on 4 Dec ({mode}):** {ref['total_wall_s']:,.1f} s pipeline wall time")
    if ser and ranks:
        lines.append(f"**Recorded serial baseline:** {ser['total_wall_s']:,.1f} s")
    st.markdown("  \n".join(lines))
with right:
    st.caption("The command the app runs (from `docker/mpi`):")
    st.code(mpi_live.pretty_command(ranks), language="bash", wrap_lines=True)

with st.container(horizontal=True, vertical_alignment="center"):
    go = st.button("Start the MPI run" if ranks else "Start the serial run", type="primary",
                   icon=":material/rocket_launch:", key="ml_go", disabled=busy or not cl.ready)
    if busy and st.button("Stop the run", icon=":material/stop_circle:", key="ml_stop"):
        with st.spinner("Stopping mpirun and every rank…"):
            run.stop()
        st.rerun()
    st.caption("Loads the laptop's CPU for about a minute. Don't start it while a timed run or a profiler is going."
               if not busy else f"A run is going ({run.mode}). One run at a time: the four nodes are shared.")
if go:
    mpi_live.refresh()
    fresh = mpi_live.cluster()
    if fresh.ready:
        mpi_live.start(mode, fresh)
    else:
        st.session_state["ml_msg"] = ("error", "The cluster is not ready any more: check the nodes above.")
    st.rerun()


# ---------------------------------------------------------------------------------------------- 3. live view
def proc_table(procs: dict[str, list[dict]]) -> pd.DataFrame:
    rows = []
    for node in mpi_live.NODES:
        for p in procs.get(node, []):
            rows.append({"Node": node, "What it is": p["role"] or "other", "PID": p["pid"], "Parent PID": p["ppid"],
                         "CPU time": p["cpu_time"], "Memory (MiB)": p["rss_mib"], "Running for (s)": p["elapsed_s"],
                         "Command": p["cmd"][:160], "_o": ROLE_ORDER.index(p["role"]) if p["role"] in ROLE_ORDER
                         else len(ROLE_ORDER)})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["Node", "_o", "PID"]).drop(columns="_o")


def show_procs(procs: dict[str, list[dict]], when: str | None = None) -> None:
    df = proc_table(procs)
    if df.empty:
        st.caption("No process list yet.")
        return
    st.dataframe(df, hide_index=True, width="stretch", height=min(38 + 35 * len(df), 460),
                 alt="Processes inside each container: SSH, the Open MPI daemon and one Python rank per node",
                 column_config={"Memory (MiB)": st.column_config.NumberColumn(format="%,.0f"),
                                "Command": st.column_config.TextColumn(width="large")})
    st.caption((f"Snapshot at {when}. " if when else "")
               + "On node2–node4 the chain is SSH server → SSH session from node1 → Open MPI daemon (orted) → "
                 "Python rank: that is how mpirun starts a process on another machine. On node1, the run script "
                 "starts mpirun, which runs rank 0 itself and keeps one SSH client open per remote node. "
                 "CPU time is the process's total so far.")


def render_live(r: mpi_live.LiveRun) -> None:
    now = r.node_now()
    steps = r.steps()
    cpu_total = sum(v["cpu"] for v in now.values())
    rx1 = now.get("node1", {}).get("rx_mb", 0.0)
    state = ("running" if r.active else "finished" if r.ok else "stopped" if r.stopped else "failed")
    ui.kpis([
        (f"{r.elapsed:,.1f} s", f"{state} · {ui.esc(r.mode)}" + (" · end to end on the host" if not r.active else ""),
         r.active),
        (r.phase(), "current step" if r.active else "result"),
        (f"{cpu_total:,.0f} %", "CPU of the four containers right now (100 % = one core busy)"),
        (f"{rx1:,.1f} MB", "received by node1 since the start: mostly the feature blocks of Gatherv"),
    ], columns=4)

    left, right = st.columns([1, 1.6], vertical_alignment="top")
    with left:
        st.markdown("**Steps** (read from the console as it arrives)")
        st.markdown("  \n".join(f"{STATE_ICON[s.state]} **{s.title}**: {s.state}"
                                + (f" · {ui.esc(s.detail)}" if s.detail and s.detail != s.state else "")
                                for s in steps))
    with right:
        place = mpi_live.placement(r.ranks) if r.ranks else {"node1": [0]}
        node_cols = st.columns(len(mpi_live.NODES))
        for col, node in zip(node_cols, mpi_live.NODES, strict=True):
            v = now.get(node)
            ranks_here = place.get(node, [])
            who = ("serial process" if r.serial and ranks_here else
                   ", ".join(f"rank {x}" for x in ranks_here) if ranks_here else "idle in this mode")
            if v:
                limit = f" / {v['limit_mib']:,.0f}" if v.get("limit_mib") else ""
                body = (f"<p><b>{v['cpu']:,.0f} %</b> CPU</p><p>{v['mem_mib']:,.0f}{limit} MiB</p>"
                        f"<p>net in {v['rx_mb']:,.1f} · out {v['tx_mb']:,.1f} MB</p><p>{ui.esc(v['pids'])} PIDs</p>")
            else:
                body = "<p>no sample yet</p>"
            with col:
                ui.card(f"{node} · {who}", body)
        summary = r.stats_summary()
        if summary:
            ui.show_chart(charts.mpi_cpu(summary, height=240), key="ml_cpu",
                          alt="CPU of each container during the live run: the ranks' nodes busy, the others idle")

    launch = r.mpirun_line
    if launch:
        st.caption("What the script ran inside node1 (`set -x`):")
        st.code(launch[2:], language="bash", wrap_lines=True)
    t1, t2 = st.tabs(["Processes inside the containers", "Console"])
    with t1:
        if r.active:
            show_procs(r.procs)
        elif r.snapshot:
            show_procs(r.snapshot[1], r.snapshot[0] + ", when the most Python ranks were alive")
        else:
            show_procs(r.procs)
    with t2:
        tail = [t for _, t in r.lines][-60:]
        st.code("\n".join(tail) or "(waiting for the first line)", language=None, wrap_lines=True, height=360)
        st.caption("mpirun forwards every rank's output to node1; the worker ranks log warnings only, so the log "
                   "lines come from rank 0.")


def render_result(r: mpi_live.LiveRun) -> None:
    if not r.ok:
        st.error("\n".join(t for _, t in r.lines[-12:]) or "no output", icon=":material/error:",
                 title="The run was stopped" if r.stopped else f"The run failed (exit code {r.rc})")
        return
    res = r.result()
    if not res:
        st.warning(f"The run finished, but its run record was not found ({r.run_json}).", icon=":material/warning:")
        return
    st.subheader("4 · What the run recorded")
    wall = res["total_wall_s"]
    mpi_stages = [s for s in res.get("stages", []) if s.get("mpi_ranks")]
    serial_live = next((h for h in mpi_live.history() if h.serial and h.ok and h.result()), None)
    ser_wall, ser_from = (serial_live.result()["total_wall_s"], "the live serial run") if serial_live else \
        ((rec["serial"]["total_wall_s"], "the recorded serial run") if rec.get("serial") else (None, ""))
    ref = rec.get("serial" if r.serial else f"mpi{r.ranks}")
    k = [(f"{wall:,.1f} s", f"pipeline wall time (run.json) · {r.elapsed:,.1f} s end to end on the host", True)]
    if ref:
        k.append((f"{ref['total_wall_s']:,.1f} s", f"the same mode, recorded on 4 Dec ({wall / ref['total_wall_s'] - 1:+.0%}"
                                                   " now)"))
    if mpi_stages and ser_wall:
        sp = ser_wall / wall
        k.append((f"{sp:.2f}×", f"faster than {ser_from} ({ser_wall:,.1f} s) · efficiency {sp / r.ranks:.2f} on "
                                f"{r.ranks} ranks"))
    if mpi_stages:
        tr = mpi_stages[0]
        k.append((f"{tr['imbalance_max_min']:.3f}", f"slowest ÷ fastest rank in {tr['name']} (1.000 = perfect)"))
        k.append((f"{tr['gather_mb']:,.1f} MB", f"gathered to rank 0 in {tr['gather_s']:.2f} s ({tr['name']})"))
    ui.kpis(k, columns=len(k))

    if mpi_stages:
        tabs = st.tabs([f"Per rank · {s['name']}" for s in mpi_stages])
        for tab, s in zip(tabs, mpi_stages, strict=True):
            with tab:
                ranks = mpi_runs.per_rank(s)
                ui.show_chart(charts.mpi_ranks(ranks, height=90 + 45 * len(ranks)), key=f"ml_ranks_{s['name']}",
                              alt=f"Seconds per rank in {s['name']}: the block split keeps the ranks within "
                                  f"{(s['imbalance_max_min'] - 1) * 100:.1f} % of each other")
    alone = "rank 0 alone" if mpi_stages else "one process"
    rows = [{"Stage": s["name"], "Who runs it": f"{s['mpi_ranks']} ranks" if s.get("mpi_ranks") else alone,
             "Wall (s)": s.get("wall_s"), "Images": s.get("n_images"), "Backend": s.get("backend")}
            for s in res.get("stages", [])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 alt="Stages of the live run: extraction runs on every rank, writing on rank 0 alone",
                 column_config={"Wall (s)": st.column_config.NumberColumn(format="%,.2f")})
    if r.files:
        st.caption("Written: " + " · ".join(f"`{f}`" for f in r.files))


if run is None:
    st.info("No live run yet. When the four nodes are up, press **Start the MPI run**.", icon=":material/touch_app:")
elif run.active:
    st.subheader("3 · Behind the scenes, live")

    @st.fragment(run_every=1.5)
    def live_panel() -> None:
        r = mpi_live.current()
        if r is None:
            return
        render_live(r)
        if not r.active:
            st.rerun()   # the whole page: the result section appears and the timer stops

    live_panel()
else:
    st.subheader("3 · Behind the scenes")
    render_live(run)
    render_result(run)

# ---------------------------------------------------------------------------------------------- history
past = mpi_live.history()
if past:
    st.subheader("Live runs since the app started")
    ser_ref = next((h.result()["total_wall_s"] for h in past if h.serial and h.ok and h.result()),
                   rec.get("serial", {}).get("total_wall_s"))
    hist = []
    for h in past:
        res = h.result() if h.ok else None
        w = res["total_wall_s"] if res else None
        hist.append({"Started": datetime.fromtimestamp(h.started),
                     "Mode": h.mode, "Status": "success" if h.ok else "stopped" if h.stopped else "failed",
                     "Pipeline wall (s)": w, "End to end (s)": h.elapsed,
                     "Speedup vs serial": ser_ref / w if w and ser_ref and not h.serial else None,
                     "Run id": h.run_id or ""})
    st.dataframe(pd.DataFrame(hist), hide_index=True, width="stretch",
                 alt="Every live run since the app started, with its speedup over the serial run",
                 column_config={"Started": st.column_config.DatetimeColumn(format="HH:mm:ss"),
                                "Pipeline wall (s)": st.column_config.NumberColumn(format="%,.1f"),
                                "End to end (s)": st.column_config.NumberColumn(format="%,.1f"),
                                "Speedup vs serial": st.column_config.NumberColumn(format="%.2f×")})
    st.caption("Speedup uses the latest live serial run when there is one, else the serial run recorded on 4 Dec. "
               "A live run is a demonstration, not a benchmark: the app, the browser and the samplers share the CPU.")

st.page_link("views/mpi_runs.py", label="The full study: serial vs 4 ranks at three sizes, per-rank balance, hotspots",
             icon=":material/lan:")
ui.source("docker/mpi/run_pipeline_mpi.sh", "docker/mpi/docker-compose.yml", "docker/mpi/hostfile",
          "src/cricket_detector/features/mpi_backend.py", f"{mpi_live.OUT_REL}/")
ui.footer(FILE)
