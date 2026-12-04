import streamlit as st

from showcase import charts, data, ui

FILE = "views/mpi.py"

ui.header("7 · Lessons & next steps · in progress", "MPI: the cost of communication, measured first",
          "The distributed-memory step (weeks 9–11). Before splitting real work across machines we built a small lab: "
          "three Docker containers as three nodes, and measured what a message costs inside one node and between nodes.")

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
    "Expected: MPI extraction on this laptop 443 s → ≈ 250–320 s (the serial Python step then runs in every rank).",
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

st.subheader("The plan, and what we expect")
c1, c2 = st.columns(2)
with c1:
    ui.card("One laptop, MPI extraction", "<p>Ranks split the images cyclically; each runs the C++/OpenMP descriptors "
            "with fewer threads (hybrid MPI × OpenMP), so the serial edge + shape step now runs in every rank. "
            "Expected extraction <b>443 s → ≈ 250–320 s</b>, whole run ≈ 1,450–1,650 s. Then a strong-scaling study "
            "for P = 1–12.</p>")
with c2:
    ui.card("Two laptops over Wi-Fi", "<p>Gathering 1.92 GB of features at 50–100 MB/s costs <b>20–40 s</b> against "
            "≈ 150 s of extraction per node: worth it. The second machine finally shortens the SVC CV folds, the "
            "critical path that one laptop cannot break.</p>")
ui.doc("runbook/MPI_PLAN.md", "## 6. Expected results (hypotheses to test)", title="Read: expected results (MPI plan §6)")
ui.doc("runbook/MPI_PLAN.md", "## 2. Design: how MPI fits the pipeline", title="Read: how MPI fits the pipeline")
ui.doc("runbook/09_mpi_docker_desktop.md", title="Read: run MPI on one laptop with Docker Desktop (runbook 09)")
ui.doc("docker/mpi/README.md", title="Read: the Docker MPI image (docker/mpi/README.md)")
ui.source("runbook/MPI_PLAN.md", "results/system/pingpong_docker_*.txt", "results/system/data_hashes_*.txt")
ui.footer(FILE)
