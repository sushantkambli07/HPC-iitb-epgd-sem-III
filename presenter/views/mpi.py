import streamlit as st

from showcase import charts, data, ui

FILE = "views/mpi.py"

ui.header("5 · Evidence", "MPI: the cost of communication, measured first",
          "The distributed-memory step (weeks 9–11). Before splitting real work across machines we built a small lab "
          "on 2 Dec: three Docker containers as three nodes, and measured what a message costs inside one node and "
          "between nodes. The next page runs the real pipeline on four nodes.")

df, notes, from_files = data.pingpong()
ui.kpis([
    ("3 nodes", "Docker containers on WSL 2, 4 vCPUs each, Open MPI 4.1.4 + mpi4py"),
    ("5 collectives", "bcast, cyclic split, gather, allreduce and reduce all correct (sum = 328,350)"),
    ("Same data", "SHA-256 of every image identical in Windows and in Docker"),
    ("≈ 10×", "higher latency across nodes than inside one, still inside one PC", True),
], columns=4)

ui.talking_points([
    "Inside one node MPI uses shared memory: under a microsecond and up to 11 GB/s. Between containers it goes "
    "through TCP: about ten times the latency and less than half the bandwidth.",
    "That is inside one PC; real Wi-Fi between two laptops will be much slower. So the design sends only large, "
    "rare messages: one image list out, one feature block back.",
    "Measured on 4 Dec: the pipeline's extraction on four nodes ran 1.98× faster than serial, and gathering "
    "803 MB of features took 5.8 s. Communication stayed small, as this lab predicted (next page).",
])

st.subheader("Ping-pong: one node (shared memory) vs two nodes (TCP)")
c1, c2 = st.columns(2)
with c1:
    ui.show_chart(charts.pingpong(df, "latency_us"), key="pp_lat")
with c2:
    ui.show_chart(charts.pingpong(df, "bandwidth_MBps"), key="pp_bw")
wide = df.pivot(index="bytes", columns="transport", values=["latency_us", "bandwidth_MBps"])
wide.columns = [f"{'Latency (µs)' if m == 'latency_us' else 'Bandwidth (MB/s)'} · {t}" for m, t in wide.columns]
with st.expander("Table view", icon=":material/table:"):
    st.dataframe(wide.reset_index().rename(columns={"bytes": "Message (bytes)"}), hide_index=True, width="stretch",
                 column_config={"Message (bytes)": st.column_config.NumberColumn(format="%,d")})
for t, line in notes.items():
    st.caption(f"{'one node' if t == 'shm' else 'two nodes'}: {line}")
if not from_files:
    st.caption("results/system/pingpong_docker_*.txt not on this machine: showing the numbers from the MPI slide.")

st.subheader("Same data on both sides")
win, dock = data.read_text("results/system/data_hashes_windows.txt"), data.read_text("results/system/data_hashes_docker.txt")
if win and dock:
    def parse(text: str) -> dict[str, str]:
        out = {}
        for line in text.lstrip("﻿").splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                out[parts[1].strip()] = parts[0]
        return out

    hw, hd = parse(win), parse(dock)
    same = sum(1 for k, v in hw.items() if hd.get(k) == v)
    only = len(set(hw) ^ set(hd))
    ok = same == len(hw) == len(hd)
    (st.success if ok else st.warning)(
        f"{same:,} of {len(hw):,} files have the same SHA-256 in Windows and in the Docker volume"
        + ("" if not only else f"; {only} present on one side only") + ".", icon=":material/fingerprint:")
else:
    ui.missing("results/system/data_hashes_{windows,docker}.txt", "Step 3 of runbook/09_mpi_docker_desktop.md.")

st.subheader("What happened next")
c1, c2 = st.columns(2)
with c1:
    ui.card("Measured: the pipeline on four nodes", "<p>On 4 Dec the project's own extract stage ran with "
            "<code>-o features.distributed=mpi</code> on four containers, one rank each: <b>1.98×</b> on 1,576 "
            "augmented images, ranks balanced to 1.4 %, gather 803 MB in 5.8 s. The limit was the shared CPU, not "
            "the messages.</p>")
    st.page_link("views/mpi_runs.py", label="See the runs: MPI pipeline on 4 nodes", icon=":material/arrow_forward:")
with c2:
    ui.card("Still a plan: two laptops", "<p>Gathering 1.92 GB of features at 50–100 MB/s over Wi-Fi would cost "
            "<b>20–40 s</b> against ≈ 150 s of extraction per node: worth it. A second machine adds real cores, and "
            "could finally shorten the SVC CV folds, the critical path one laptop cannot break.</p>", kind="warn")
ui.doc("runbook/MPI_PLAN.md", "## 6. Expected results (hypotheses to test)", title="Read: expected results (MPI plan §6)")
ui.doc("runbook/MPI_PLAN.md", "## 2. Design: how MPI fits the pipeline", title="Read: how MPI fits the pipeline")
ui.doc("runbook/09_mpi_docker_desktop.md", title="Read: run MPI on one laptop with Docker Desktop (runbook 09)")
ui.doc("docker/mpi/README.md", title="Read: the Docker MPI image (docker/mpi/README.md)")
ui.source("runbook/MPI_PLAN.md", "results/system/pingpong_docker_*.txt", "results/system/data_hashes_*.txt")
ui.footer(FILE)
