"""Live MPI demo: start the project's MPI pipeline on the four Docker nodes from the app, and watch it run.

The run is ``docker/mpi/run_pipeline_mpi.sh``, the script behind ``run_mpi_all.bat`` and ``profile_run.ps1``, on the
smallest set of the 4 Dec study: the 50-image training folder and the 64 test images. Outputs go to
``results/mpi_live/``, so the recorded study in ``results/mpi_docker/`` does not change.

While the run is going, three background threads collect what happens inside the cluster:

* the console of ``docker compose exec ... node1 bash run_pipeline_mpi.sh``: the ``mpirun`` line the script runs
  (``set -x``), rank 0's log and Open MPI's own messages
* ``docker stats`` for the four containers: CPU, memory, network, PIDs (one sample about every second)
* ``ps`` inside every container: the SSH server and sessions, the Open MPI daemon (``orted``) and the Python ranks

Only one run at a time: the cluster is shared, so the run lives in a ``st.cache_resource`` registry that every
browser session sees. A finished run leaves its console log, its ``docker stats`` CSV (same columns as
``profile_run.ps1``) and the pipeline's own ``run.json`` under ``results/mpi_live/``.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import streamlit as st

from . import mpi_runs, paths

DOCKER_DIR = paths.REPO / "docker" / "mpi"
COMPOSE = ["docker", "compose", "-f", "docker-compose.yml"]   # the 4-node cluster (compose.yaml is another set-up)
IMAGE = "cricket-mpi:latest"
NODES = ("node1", "node2", "node3", "node4")
TRAIN_50 = "processed_images/processed_images/training_images_50"
OUT_REL = "results/mpi_live"
OUT_DIR = paths.REPO / OUT_REL
NODE_MEM, NODE1_MEM = "700m", "1200m"                         # the defaults of run_mpi_all.bat (8 GB laptop)
# The same extras as profile_run.ps1 (float32 .npz tables), plus a progress line for every image on rank 0.
EXTRA = ["-o", "storage.dtype=float32", "-o", "features.storage=npz", "-o", "runtime.progress_every=1"]
MODES: dict[str, int] = {"MPI · 4 ranks": 4, "MPI · 2 ranks": 2, "Serial · 1 process": 0}
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _run(args: list[str], timeout: float = 20, env: dict | None = None) -> subprocess.CompletedProcess:
    """A short docker command from docker/mpi; never raises (a missing docker CLI becomes return code 127)."""
    try:
        return subprocess.run(args, cwd=DOCKER_DIR, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout, env=env, creationflags=_NO_WINDOW)
    except FileNotFoundError:
        return subprocess.CompletedProcess(args, 127, "", "docker is not installed or not on PATH")
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "", f"timed out after {timeout:.0f} s")


# --------------------------------------------------------------------------------------------------------------
# The cluster: engine, image, nodes
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Node:
    service: str
    container: str = ""
    state: str = "missing"        # running | exited | created | missing
    status: str = ""              # docker's text, e.g. "Up 3 minutes"
    cpus: float | None = None     # CPU limit (docker compose cpus:)
    mem_mib: float | None = None  # memory limit


@dataclass
class Cluster:
    engine: bool
    engine_msg: str
    image: bool
    nodes: dict[str, Node] = field(default_factory=dict)

    @property
    def running(self) -> list[str]:
        return [n for n, v in self.nodes.items() if v.state == "running"]

    @property
    def ready(self) -> bool:
        return self.engine and self.image and len(self.running) == len(NODES)

    @property
    def containers(self) -> dict[str, str]:
        return {n: v.container for n, v in self.nodes.items() if v.state == "running" and v.container}


def _json_lines(text: str) -> list[dict]:
    """``docker ... --format json``: one object per line (Compose >= 2.21) or one JSON array (older)."""
    text = text.strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip().startswith("{")]


@st.cache_data(ttl="10s", show_spinner="Asking Docker about the cluster…")
def cluster() -> Cluster:
    info = _run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=15)
    version = info.stdout.strip()
    if info.returncode != 0 or not version:
        msg = (info.stderr or info.stdout).strip().splitlines()
        return Cluster(False, msg[-1] if msg else "the Docker engine is not running", False,
                       {n: Node(n) for n in NODES})
    image = _run(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"]).returncode == 0
    nodes = {n: Node(n) for n in NODES}
    ps = _run([*COMPOSE, "ps", "-a", "--format", "json"])
    try:
        rows = _json_lines(ps.stdout) if ps.returncode == 0 else []
    except json.JSONDecodeError:
        rows = []
    for row in rows:
        svc = row.get("Service")
        if svc in nodes:
            nodes[svc].container = row.get("Name", "")
            nodes[svc].state = (row.get("State") or "").lower() or "unknown"
            nodes[svc].status = row.get("Status", "")
    names = [v.container for v in nodes.values() if v.container]
    if names:
        insp = _run(["docker", "inspect", "-f", "{{.Name}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", *names])
        for line in insp.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3:
                node = next((v for v in nodes.values() if v.container == parts[0].lstrip("/")), None)
                if node:
                    node.cpus = int(parts[1]) / 1e9 or None
                    node.mem_mib = int(parts[2]) / 1024**2 or None
    return Cluster(True, f"Docker Engine {version}", image, nodes)


def refresh() -> None:
    cluster.clear()


def docker_desktop_exe() -> Path | None:
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("LOCALAPPDATA", "")):
        for sub in (r"Docker\Docker\Docker Desktop.exe", r"Programs\DockerDesktop\Docker Desktop.exe"):
            exe = Path(base) / sub
            if base and exe.is_file():
                return exe
    return None


def start_docker_desktop() -> str:
    exe = docker_desktop_exe()
    if exe is None:
        return "Docker Desktop was not found in the usual places. Start it from the Start menu."
    subprocess.Popen([str(exe)], creationflags=_NO_WINDOW)  # noqa: S603 - a fixed, local executable
    return "Docker Desktop is starting. The engine needs about a minute: press **Check again** then."


def start_nodes() -> tuple[bool, str]:
    """``docker compose up -d`` with run_mpi_all.bat's memory limits (unless NODE_MEM / NODE1_MEM are set)."""
    env = {**os.environ, "NODE_MEM": os.environ.get("NODE_MEM", NODE_MEM),
           "NODE1_MEM": os.environ.get("NODE1_MEM", NODE1_MEM)}
    res = _run([*COMPOSE, "up", "-d"], timeout=240, env=env)
    refresh()
    return res.returncode == 0, (res.stdout + res.stderr).strip()


def hello(ranks: int = 4) -> tuple[bool, str]:
    """docker/mpi/hello_mpi.py: every rank names its container, then one bcast, one reduce, one gather."""
    res = _run([*COMPOSE, "exec", "-T", "-u", "mpiuser", "node1", "mpirun", "--hostfile", "docker/mpi/hostfile",
                "-np", str(ranks), "--map-by", "node", "python3", "docker/mpi/hello_mpi.py"], timeout=90)
    return res.returncode == 0, (res.stdout + res.stderr).strip()


def placement(ranks: int) -> dict[str, list[int]]:
    """Which ranks ``--map-by node`` puts on which node (hostfile order node1..node4, round robin)."""
    out: dict[str, list[int]] = {n: [] for n in NODES}
    for r in range(max(ranks, 1)):
        out[NODES[r % len(NODES)]].append(r)
    return out


def command(ranks: int) -> list[str]:
    """The exact host command a live run uses (ranks = 0: the serial baseline, no MPI)."""
    serial = ranks == 0
    return [*COMPOSE, "exec", "-T", "-u", "mpiuser",
            "-e", "SUBSET=all", "-e", f"NP={max(ranks, 1)}", "-e", "STAGES=extract", "-e", "PROFILE=0",
            "-e", f"SERIAL={1 if serial else 0}", "-e", f"TRAIN_IMAGES={TRAIN_50}", "-e", f"OUT={OUT_REL}",
            "node1", "bash", "docker/mpi/run_pipeline_mpi.sh", *EXTRA]


def pretty_command(ranks: int) -> str:
    """:func:`command` over several lines, for the page: docker exec, the settings, the script, its extras."""
    cmd = command(ranks)
    i_env, i_node = cmd.index("-e"), cmd.index("node1")
    envs = [" ".join(cmd[i:i + 2]) for i in range(i_env, i_node, 2)]
    return " \\\n    ".join([" ".join(cmd[:i_env]), " ".join(envs[:4]), " ".join(envs[4:]),
                             " ".join(cmd[i_node:i_node + 3]), " ".join(cmd[i_node + 3:])])


# --------------------------------------------------------------------------------------------------------------
# Parsing what the containers report
# --------------------------------------------------------------------------------------------------------------

_UNITS = {"b": 1, "kb": 1e3, "kib": 1024, "mb": 1e6, "mib": 1024**2, "gb": 1e9, "gib": 1024**3}


def _bytes(text: str) -> float:
    m = re.match(r"\s*([\d.]+)\s*([a-zA-Z]+)", text or "")
    return float(m.group(1)) * _UNITS.get(m.group(2).lower(), 1) if m else 0.0


def role(cmd: str) -> str:
    """What a process inside a node is, in words."""
    if "orted" in cmd or "prted" in cmd:
        return "Open MPI daemon (started over SSH by mpirun)"
    if cmd.startswith("mpirun") or "/mpirun" in cmd:
        return "mpirun: the launcher"
    if "cricket_detector" in cmd or "profile_rank.py" in cmd:
        return "Python rank: runs the pipeline"
    if "run_pipeline_mpi.sh" in cmd:
        return "run script (bash)"
    if cmd.startswith("sshd:"):
        return "SSH session from node1"
    if "sshd" in cmd:
        return "SSH server"
    if cmd.startswith("ssh "):
        return "SSH client: mpirun reaching another node"
    if "sleep infinity" in cmd:
        return "keeps the container alive"
    if "docker-init" in cmd or cmd.startswith("/sbin/docker-init"):
        return "container init"
    return ""


def _ps(container: str) -> list[dict]:
    res = _run(["docker", "exec", container, "ps", "-eo", "pid=,ppid=,time=,rss=,etimes=,args=", "--sort=pid"],
               timeout=10)
    rows = []
    for line in res.stdout.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6 or parts[5].startswith("ps -eo"):
            continue
        pid, ppid, cpu_time, rss, etimes, cmd = parts
        rows.append({"pid": int(pid), "ppid": int(ppid), "cpu_time": cpu_time, "rss_mib": int(rss) / 1024,
                     "elapsed_s": int(etimes), "cmd": cmd, "role": role(cmd)})
    return rows


_LOG = re.compile(r"\|\s*(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\s*\|\s*[\w.]+\s*\|\s?(.*)$")


def message(line: str) -> str:
    """The message part of a pipeline log line ("<time> | INFO | <logger> | <message>"), else the line."""
    m = _LOG.search(line)
    return m.group(1) if m else line


@dataclass
class Step:
    title: str
    state: str    # waiting | running | done | failed
    detail: str


# --------------------------------------------------------------------------------------------------------------
# One live run
# --------------------------------------------------------------------------------------------------------------


class LiveRun:
    """``docker compose exec ... run_pipeline_mpi.sh`` in the background, plus samplers for docker stats and ps."""

    def __init__(self, mode: str, cl: Cluster):
        self.mode, self.ranks = mode, MODES[mode]
        self.serial = self.ranks == 0
        self.containers = cl.containers
        self.cmd = command(self.ranks)
        self.started = time.time()
        self.stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.ended: float | None = None               # when the docker exec process ended
        self.finalized = False                         # samplers done, files saved
        self.rc: int | None = None
        self.lines: list[tuple[float, str]] = []      # (host time, console line)
        self.stats: list[dict] = []                   # docker stats rows, profile_run.ps1's CSV columns
        self.procs: dict[str, list[dict]] = {}        # node -> latest ps rows
        self.snapshot: tuple[str, dict[str, list[dict]]] | None = None  # ps when most Python ranks were alive
        self.run_id: str | None = None
        self.run_json: Path | None = None
        self.mpirun_wall_s: float | None = None
        self.stopped = False
        self.files: list[str] = []
        try:
            self._proc = subprocess.Popen(self.cmd, cwd=DOCKER_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, encoding="utf-8", errors="replace", bufsize=1,
                                          creationflags=_NO_WINDOW)
        except FileNotFoundError as exc:
            self._proc = None
            self.lines.append((time.time(), f"could not start docker: {exc}"))
            self.rc, self.ended, self.finalized = 127, time.time(), True
            return
        for target in (self._read, self._sample_stats, self._sample_ps):
            threading.Thread(target=target, daemon=True).start()

    # -- state ----------------------------------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return not self.finalized

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.stopped

    @property
    def elapsed(self) -> float:
        return (self.ended or time.time()) - self.started

    @property
    def mpirun_line(self) -> str | None:
        """The launch line the script ran, as ``set -x`` printed it."""
        key = "+ env" if self.serial else "+ mpirun"
        return next((text for _, text in self.lines if text.startswith(key)), None)

    def result(self) -> dict | None:
        """The pipeline's own run record, once the run is over."""
        if self.run_json and self.run_json.is_file():
            try:
                return json.loads(self.run_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def stats_summary(self) -> dict | None:
        return mpi_runs.stats_from_rows(list(self.stats))

    def node_now(self) -> dict[str, dict]:
        """Per node, from the latest docker stats sample: CPU %, memory, PIDs, and network / disk since the start."""
        rows = list(self.stats)
        out = {}
        for node, container in self.containers.items():
            mine = [r for r in rows if r["name"] == container]
            if not mine:
                continue
            first, last = mine[0], mine[-1]
            mem = last["mem_usage"].split("/")
            net0, net1 = first["net_io"].split("/"), last["net_io"].split("/")
            out[node] = {
                "cpu": float(last["cpu_pct"].strip().rstrip("%") or 0),
                "mem_mib": _bytes(mem[0]) / 1024**2, "limit_mib": _bytes(mem[1]) / 1024**2 if len(mem) > 1 else None,
                "rx_mb": (_bytes(net1[0]) - _bytes(net0[0])) / 1e6 if len(net1) > 1 else 0.0,
                "tx_mb": (_bytes(net1[1]) - _bytes(net0[1])) / 1e6 if len(net1) > 1 else 0.0,
                "pids": last["pids"], "time": last["time"],
            }
        return out

    # -- threads --------------------------------------------------------------------------------------------
    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for raw in self._proc.stdout:
            line = raw.rstrip()
            if not line:
                continue
            self.lines.append((time.time(), line))
            if self.run_id is None and (m := re.search(r"run_id=(\S+)", line)):
                self.run_id = m.group(1)
            if m := re.search(r"Run record: (\S+run\.json)", line):
                self.run_json = paths.REPO / m.group(1).replace("/work/", "", 1)
            if m := re.search(r"mpirun wall time: ([\d.]+) s", line):
                self.mpirun_wall_s = float(m.group(1))
        self.rc = self._proc.wait()
        self.ended = time.time()
        time.sleep(2.5)                                 # a last docker stats / ps sample after the end
        self._save()
        self.finalized = True

    def _sample_stats(self) -> None:
        names = list(self.containers.values())
        if not names:
            return
        while True:
            done = self.rc is not None
            res = _run(["docker", "stats", "--no-stream", "--format", "{{json .}}", *names], timeout=15)
            now = datetime.now().strftime("%H:%M:%S")
            try:
                rows = _json_lines(res.stdout) if res.returncode == 0 else []
            except json.JSONDecodeError:
                rows = []
            for row in rows:
                self.stats.append({"time": now, "name": row.get("Name", ""), "cpu_pct": row.get("CPUPerc", "0%"),
                                   "mem_usage": row.get("MemUsage", ""), "mem_pct": row.get("MemPerc", ""),
                                   "net_io": row.get("NetIO", ""), "block_io": row.get("BlockIO", ""),
                                   "pids": row.get("PIDs", "")})
            if done:
                return
            time.sleep(0.3)

    def _sample_ps(self) -> None:
        while True:
            done = self.rc is not None
            for node, container in self.containers.items():
                rows = _ps(container)
                if rows:
                    self.procs[node] = rows
            alive = sum(r["role"].startswith("Python rank") for rows in self.procs.values() for r in rows)
            best = self.snapshot and sum(r["role"].startswith("Python rank")
                                         for rows in self.snapshot[1].values() for r in rows)
            if alive and alive >= (best or 0):
                self.snapshot = (datetime.now().strftime("%H:%M:%S"), dict(self.procs))
            if done:
                return
            time.sleep(1.0)

    def stop(self) -> None:
        """Stop mpirun (it then stops every rank), stray ranks on the other nodes, then the docker exec client."""
        self.stopped = True
        for container in self.containers.values():
            _run(["docker", "exec", container, "pkill", "-TERM", "-f", "mpirun|cricket_detector|run_pipeline_mpi"],
                 timeout=10)
        if self._proc is not None:
            try:
                self._proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def _save(self) -> None:
        """Console log and docker stats CSV next to the run records; report_meta.json as profile_run.ps1 writes."""
        try:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            log = OUT_DIR / f"live_{self.stamp}.log"
            log.write_text("$ " + " ".join(self.cmd) + "\n" + "\n".join(t for _, t in self.lines) + "\n",
                           encoding="utf-8")
            stats_name = f"docker_stats_{self.stamp}.csv"
            with (OUT_DIR / stats_name).open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["time", "name", "cpu_pct", "mem_usage", "mem_pct", "net_io",
                                                  "block_io", "pids"])
                w.writeheader()
                w.writerows(self.stats)
            self.files = [paths.rel(log), f"{OUT_REL}/{stats_name}"]
            if self.run_json and self.run_json.parent.is_dir():
                meta = {"host_wall_s": round(self.elapsed, 2), "mpirun_wall_s": self.mpirun_wall_s,
                        "stats_csv": stats_name, "live_demo": True, "mode": self.mode}
                (self.run_json.parent / "report_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                self.files.insert(0, paths.rel(self.run_json))
        except OSError as exc:
            self.lines.append((time.time(), f"(the app could not save the run's files: {exc})"))

    # -- what the page shows ----------------------------------------------------------------------------------
    def steps(self) -> list[Step]:
        """The run in steps, read from the console as it arrives."""
        t0 = self.started
        when: dict[str, float] = {}
        details: dict[str, str] = {}
        split = "train"
        progress: dict[str, str] = {}
        for t, line in self.lines:
            msg = message(line)
            if line.startswith(("+ mpirun", "+ env")):
                when.setdefault("launch", t)
            elif "rank 0 coordinates" in msg or "==== EXTRACT ====" in msg:
                when.setdefault("up", t)
            elif m := re.match(r"Stage extract\.(train|test): started", msg):
                split = m.group(1)
                when.setdefault(f"{split}.start", t)
            elif m := re.match(r"Extracted (\d+)/(\d+) images", msg):
                progress[split] = f"{m.group(1)} of {m.group(2)}"
                if m.group(1) == m.group(2):
                    when.setdefault(f"{split}.computed", t)
            elif m := re.match(r"MPI extract: .*imbalance ([\d.]+)\) \| gather ([\d.]+) MB in ([\d.]+)s", msg):
                when.setdefault(f"{split}.gather", t)
                details[f"{split}.gather"] = (f"{m.group(2)} MB to rank 0 in {float(m.group(3)):.2f} s · "
                                              f"slowest ÷ fastest rank {m.group(1)}")
            elif m := re.match(r"Stage extract\.(train|test): success in ([\d.]+) s", msg):
                when.setdefault(f"{m.group(1)}.end", t)
                details[f"{m.group(1)}.end"] = f"stage {float(m.group(2)):.1f} s"
            elif m := re.match(r"Stage extract\.(train|test)\.write: success in ([\d.]+) s", msg):
                when.setdefault(f"{m.group(1)}.write", t)
                details[f"{m.group(1)}.write"] = f"written in {float(m.group(2)):.1f} s"
            elif msg.startswith("Run record:"):
                when.setdefault("record", t)
        failed = self.rc not in (None, 0)

        def step(title: str, start: str | None, end: str, done_text: str, running_text: str) -> Step:
            if end in when:
                return Step(title, "done", done_text)
            if start is None or start in when:
                if self.rc is None:
                    return Step(title, "running", running_text)
                if failed:
                    return Step(title, "failed", "stopped here" if self.stopped else "failed here")
            return Step(title, "waiting", "waiting")

        up = when.get("up")
        if self.serial:
            out = [step("Launch", None, "up", f"process up after {up - t0:.1f} s" if up else "",
                        "docker exec → one Python process on node1, no MPI")]
        else:
            out = [step("Launch", None, "up", f"all {self.ranks} ranks up after {up - t0:.1f} s" if up else "",
                        "docker exec → mpirun on node1 → SSH to the nodes → orted → Python ranks")]
        for name in ("train", "test"):
            label = "Train" if name == "train" else "Test"
            p = progress.get(name)
            start_t = when.get(f"{name}.start")
            if self.serial:
                out.append(step(f"{label}: extract", f"{name}.start", f"{name}.end", details.get(f"{name}.end", ""),
                                f"image {p}" if p else "extracting"))
            else:
                done_t = when.get(f"{name}.computed")
                out.append(step(f"{label}: extract on every rank", f"{name}.start", f"{name}.computed",
                                f"rank 0's {p.split(' of ')[1]} images in {done_t - start_t:.1f} s"
                                if p and done_t and start_t else "",
                                f"rank 0 at image {p} of its block" if p else "bcast of the list, block split"))
                out.append(step(f"{label}: Gatherv to rank 0", f"{name}.computed", f"{name}.gather",
                                details.get(f"{name}.gather", ""),
                                "rank 0 has finished its block: waiting for the slowest rank, then Gatherv"))
            out.append(step(f"{label}: write", f"{name}.end", f"{name}.write", details.get(f"{name}.write", ""),
                            "rank 0 writes the float32 .npz table" if not self.serial else "writing the .npz table"))
        out.append(step("Run record", "test.write", "record", "run.json written", "closing the run"))
        return out

    def phase(self) -> str:
        current = next((s for s in self.steps() if s.state in ("running", "failed")), None)
        if current:
            return current.title
        return "finished" if not self.active else "starting"


# --------------------------------------------------------------------------------------------------------------
# The registry: one run at a time, shared by every browser session of this app
# --------------------------------------------------------------------------------------------------------------


@st.cache_resource
def _registry() -> dict:
    return {"current": None, "history": [], "lock": threading.Lock()}


def current() -> LiveRun | None:
    return _registry()["current"]


def history() -> list[LiveRun]:
    """Finished runs since the app started, newest first."""
    reg = _registry()
    runs = list(reg["history"])
    cur = reg["current"]
    if cur is not None and not cur.active and cur not in runs:
        runs.insert(0, cur)
    return runs


def start(mode: str, cl: Cluster) -> LiveRun:
    reg = _registry()
    with reg["lock"]:
        cur = reg["current"]
        if cur is not None and cur.active:
            return cur
        if cur is not None and cur not in reg["history"]:
            reg["history"].insert(0, cur)
            del reg["history"][10:]
        reg["current"] = LiveRun(mode, cl)
        return reg["current"]


def recorded() -> dict[str, dict]:
    """The 4 Dec runs on the same images (50 + 64): the latest successful one per mode ("serial", "mpi4")."""
    d = mpi_runs.load()
    out: dict[str, dict] = {}
    for r in (d or {}).get("runs", []):
        if r["status"] == "success" and (r.get("train_images") or "").rstrip("/").endswith(TRAIN_50) \
                and r.get("n_train") == 50 and r.get("n_test") == 64 and r["mode"] in ("serial", "mpi"):
            out["serial" if r["mode"] == "serial" else f"mpi{r['ranks']}"] = r   # runs are oldest first
    return out
