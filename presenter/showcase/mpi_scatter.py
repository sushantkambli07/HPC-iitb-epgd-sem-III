"""MPI scatter & gather on the Docker nodes: a small, instrumented MPI job, replayed as an animation.

The job is ``tools/mpi/mpi_live_demo.py``: real ``mpi4py`` on Open MPI inside the team's four Docker nodes
(``docker/mpi/docker-compose.yml``), started with ``mpirun`` on node1 exactly like ``run_pipeline_mpi.sh`` does
(same hostfile, same MCA flags, ``--map-by node``). Nothing MPI is needed on Windows: no MS-MPI, no ``mpiexec``.
Every rank time-stamps every MPI call; rank 0 writes them to one JSON file under ``results/mpi_scatter/`` (the repo
is bind-mounted at /work on every node), and this module turns that file into a self-contained HTML/SVG animation.

Not to be confused with ``mpi_live`` (the full pipeline on the same nodes): this page runs a handful of images to
show bcast, scatter, point-to-point messages and Gatherv. The cluster checks and start buttons are shared with it.
``presenter/evidence/mpi_scatter_sample.json`` is a recorded run, shown until the first live run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import streamlit as st

from . import mpi_live as docker_mpi
from . import paths

JOB_REL = "tools/mpi/mpi_live_demo.py"
JOB = paths.REPO / JOB_REL
SAMPLE = paths.APP_DIR / "evidence" / "mpi_scatter_sample.json"
OUT_REL = "results/mpi_scatter"
OUT_DIR = paths.REPO / OUT_REL
TIMEOUT_S = 300
MAX_RANKS = 8                       # docker/mpi/hostfile: 4 nodes x 2 slots
NODES = docker_mpi.NODES
# The MCA flags of run_pipeline_mpi.sh: TCP over the Docker network's eth0, no ptrace-based single copy.
MCA = ["--mca", "btl", "self,vader,tcp", "--mca", "btl_tcp_if_include", "eth0", "--mca", "oob_tcp_if_include", "eth0",
       "--mca", "btl_vader_single_copy_mechanism", "none"]
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

IMAGE_SETS = (
    ("Sem-1 test photos", "data/raw/test"),
    ("Sem-1 training photos", "data/raw/train"),
    ("Sem-1 training images committed in Git", "processed_images/processed_images/training_images"),
)
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def image_count(rel: str) -> int:
    folder = paths.repo_path(rel)
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in EXTS)


@st.cache_data(ttl="2m", show_spinner="Asking Docker about the four nodes (slow when the laptop is busy)…")
def cluster():
    """The Docker cluster (engine, image, the four nodes), as the Live MPI run page sees it, but patient: on a busy
    laptop ``docker info`` can take more than 30 s, and a short timeout would report a running engine as down."""
    run = docker_mpi._run  # noqa: SLF001 - the same never-raising docker helper as the Live MPI run page
    info = run(["docker", "info", "--format", "{{.ServerVersion}}"], timeout=60)
    version = info.stdout.strip()
    nodes = {n: docker_mpi.Node(n) for n in NODES}
    if info.returncode != 0 or not version:
        msg = (info.stderr or info.stdout).strip().splitlines()
        return docker_mpi.Cluster(False, msg[-1] if msg else "the Docker engine is not running", False, nodes)
    image = run(["docker", "image", "inspect", docker_mpi.IMAGE, "--format", "{{.Id}}"], timeout=60).returncode == 0
    ps = run([*docker_mpi.COMPOSE, "ps", "-a", "--format", "json"], timeout=60)
    try:
        rows = docker_mpi._json_lines(ps.stdout) if ps.returncode == 0 else []  # noqa: SLF001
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
        insp = run(["docker", "inspect", "-f", "{{.Name}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", *names],
                   timeout=60)
        for line in insp.stdout.splitlines():
            parts = line.split()
            node = next((v for v in nodes.values() if len(parts) == 3 and v.container == parts[0].lstrip("/")), None)
            if node:
                node.cpus = int(parts[1]) / 1e9 or None
                node.mem_mib = int(parts[2]) / 1024 ** 2 or None
    return docker_mpi.Cluster(True, f"Docker Engine {version}", image, nodes)


def refresh() -> None:
    cluster.clear()
    docker_mpi.refresh()


def docker_run_busy() -> bool:
    """True while the Live MPI run page is using the cluster (one MPI job at a time)."""
    try:
        run = docker_mpi.current()
        return bool(run is not None and run.active)
    except Exception:  # noqa: BLE001
        return False


def placement(ranks: int) -> dict:
    """Which ranks ``--map-by node`` puts on which node."""
    return docker_mpi.placement(ranks)


MODES = {"index": "Chunk numbers: every node reads its own files from the shared /work",
         "bytes": "Image bytes: rank 0 reads every file and sends them over MPI"}


def command(ranks: int, n_images: int, folder_rel: str, out_name: str, mode: str = "index") -> list[str]:
    """The exact host command: docker compose exec on node1, mpirun across the nodes, the demo job."""
    return [*docker_mpi.COMPOSE, "exec", "-T", "-u", "mpiuser", "node1",
            "mpirun", *MCA, "--hostfile", "docker/mpi/hostfile", "-np", str(ranks), "--map-by", "node",
            "-x", "PYTHONPATH=/work/src", "-x", "OMP_NUM_THREADS=1", "-x", "OPENBLAS_NUM_THREADS=1",
            "-x", "MKL_NUM_THREADS=1", "-x", "PYTHONUNBUFFERED=1",
            "python3", JOB_REL, "--n", str(n_images), "--images", f"/work/{folder_rel}",
            "--out", f"/work/{OUT_REL}/{out_name}", "--scatter", mode]


def pretty_command(ranks: int, n_images: int, folder_rel: str, mode: str = "index") -> str:
    return (f"docker compose exec -T -u mpiuser node1 \\\n"
            f"  mpirun --hostfile docker/mpi/hostfile -np {ranks} --map-by node \\\n"
            f"    --mca btl self,vader,tcp --mca btl_tcp_if_include eth0 ... -x OMP_NUM_THREADS=1 \\\n"
            f"  python3 {JOB_REL} --n {n_images} --images /work/{folder_rel} --out /work/{OUT_REL}/run.json \\\n    --scatter {mode}")


def run_job(ranks: int, n_images: int, folder_rel: str, on_progress: Callable[[dict], None],
            mode: str = "index") -> tuple[dict, str]:
    """Run the MPI job on the Docker nodes; return (recorded run, console tail). Raises RuntimeError on failure."""
    cl = cluster()
    if not cl.ready:
        raise RuntimeError("The Docker cluster is not ready: start Docker Desktop and the four nodes first.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"run_{time.strftime('%Y%m%d_%H%M%S')}_p{ranks}_n{n_images}_{mode}.json"
    out = OUT_DIR / name
    t0 = time.perf_counter()
    lines: list[str] = []
    proc = subprocess.Popen(command(ranks, n_images, folder_rel, name, mode), cwd=str(docker_mpi.DOCKER_DIR),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1, creationflags=_NO_WINDOW)
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip()
            if not line:
                continue
            lines.append(line)
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                msg["elapsed"] = time.perf_counter() - t0
                on_progress(msg)
            if time.perf_counter() - t0 > TIMEOUT_S:
                proc.kill()
                raise RuntimeError(f"The MPI job took more than {TIMEOUT_S} s and was stopped.")
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    tail = "\n".join(lines[-40:])
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f"mpirun exited with code {proc.returncode}.\n\n{tail}")
    run = json.loads(out.read_text(encoding="utf-8"))
    run["meta"]["launch_s"] = time.perf_counter() - t0
    run["meta"]["source"] = "live"
    return run, tail


def load_sample() -> Optional[dict]:
    if not SAMPLE.is_file():
        return None
    run = json.loads(SAMPLE.read_text(encoding="utf-8"))
    run["meta"]["source"] = "sample"
    return run


def recorded_local(meta: dict) -> str:
    """The run's time stamp in this machine's time zone (the containers run on UTC)."""
    try:
        ts = datetime.fromisoformat(meta["recorded"])
        return (ts.astimezone() if ts.tzinfo else ts).strftime("%Y-%m-%d %H:%M")
    except Exception:  # noqa: BLE001
        return str(meta.get("recorded", "")).replace("T", " ")


# --------------------------------------------------------------------------------------------------------------
# Derived tables
# --------------------------------------------------------------------------------------------------------------


def rank_rows(run: dict) -> list[dict]:
    by = {}
    for e in run["events"]:
        by.setdefault(e["rank"], {}).setdefault(e["kind"], []).append(e)
    root_gather = by[0]["gather"][0]["t0"]
    rows = []
    for r in run["ranks"]:
        ev = by.get(r["rank"], {})
        comp = ev.get("compute", [])
        last = max((c["t1"] for c in comp), default=0.0)
        g = ev["gather"][0]
        rows.append({
            "Rank": r["rank"], "Node": r["host"], "PID": r["pid"], "Images": len(r["images"]),
            "Scatter in (bytes)": ev["scatter"][0]["bytes"],
            "Read from /work (MB)": round(sum(e["bytes"] for e in ev.get("read", [])) / 1024 ** 2, 2),
            "Compute (s)": round(sum(c["t1"] - c["t0"] for c in comp), 2),
            "Per image (s)": round(sum(c["t1"] - c["t0"] for c in comp) / len(comp), 2) if comp else None,
            # workers: waiting in Gatherv; rank 0: draining its receive queue after its own images
            "Idle before Gatherv (s)": round(max(0.0, root_gather - last), 2),
            "Sent back (MB)": round(g["bytes"] / 1024 ** 2, 2),
            "Peak RSS (MB)": r["rss_mb"],
        })
    return rows


def message_rows(run: dict) -> list[dict]:
    return [{"From rank": m["src"], "To rank": m["dst"], "Message": f"progress: {m['image']} done",
             "Sent at (s)": round(m["ts"], 2), "Received at (s)": round(m["tr"], 2),
             "Waited in rank 0's queue (s)": round(m["tr"] - m["ts"], 2)} for m in run["messages"]]


# --------------------------------------------------------------------------------------------------------------
# The animation
# --------------------------------------------------------------------------------------------------------------


def stage_height(ranks: int) -> int:
    return max(400, (ranks - 1) * 118 + 30)


def component_height(ranks: int) -> int:
    # banner + stage (scaled to ~1000 px wide) + log + timeline + controls
    return 112 + int(stage_height(ranks) * 1.16) + 160 + (ranks * 30 + 58) + 64


def animation_html(run: dict) -> str:
    data = json.dumps({k: run[k] for k in ("meta", "ranks", "images", "events", "messages")})
    data = data.replace("</", "<\\/")
    return (_TEMPLATE.replace("__DATA__", data)
            .replace("__STAGE_H__", str(stage_height(run["meta"]["ranks"]))))


_TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
:root{--ink:#101828;--muted:#5F6B80;--brand:#444CE7;--brand2:#6172F3;--soft:#ECEEFE;--amber:#F79009;
--green:#12B76A;--teal:#0E9384;--violet:#7A5AF8;--line:#E1E4EB;--navy:#0E1526}
*{box-sizing:border-box}
body{margin:0;font-family:"Source Sans Pro","Segoe UI",system-ui,sans-serif;color:var(--ink);background:#fff}
.wrap{border:1px solid var(--line);border-radius:16px;overflow:hidden;background:#FDFDFE}
.banner{display:flex;gap:16px;align-items:center;background:var(--navy);color:#C3CADB;padding:12px 18px;height:104px}
.phase{min-width:190px}
.phase .k{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:#A3AAFF}
.phase .n{font-size:24px;font-weight:700;color:#EEF1F7;line-height:1.1;margin-top:2px}
.phase .s{font-size:12px;margin-top:4px;color:#FDB022;font-weight:600}
.explain{flex:1;min-width:0}
.explain code{display:inline-block;font-family:"JetBrains Mono",Consolas,monospace;font-size:13px;color:#EEF1F7;
background:#1A2238;border:1px solid #2C3654;border-radius:8px;padding:3px 8px;margin-bottom:6px;white-space:nowrap;
max-width:100%;overflow:hidden;text-overflow:ellipsis}
.explain p{margin:0;font-size:13.5px;line-height:1.35}
.explain .p2p{color:#FDB022;font-weight:600}
.clock{text-align:right;min-width:150px}
.clock .t{font-size:26px;font-weight:700;color:#EEF1F7;font-variant-numeric:tabular-nums}
.clock .c{font-size:11.5px}
.mid{border-bottom:1px solid var(--line)}
.stage{padding:6px 8px 0 8px}
.stage svg{display:block;width:100%;height:auto}
.log{border-top:1px solid var(--line);background:#F8F9FC;padding:8px 12px 8px 12px;height:150px;display:flex;
flex-direction:column}
.log h5{margin:0 0 5px 0;font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
.log .rows{flex:1;overflow:hidden;display:grid;grid-template-columns:1fr 1fr;grid-auto-rows:min-content;
align-content:end;gap:3px 10px}
.log .row{font-size:12px;line-height:1.3;color:#3E4A5E;padding:3px 6px;border-radius:6px;border-left:3px solid #D0D5DD;
background:#fff}
.log .row b{font-variant-numeric:tabular-nums;color:var(--muted);font-weight:600;margin-right:4px}
.log .row.new{box-shadow:0 0 0 1px #A3AAFF;background:#F4F5FF}
.log .bcast{border-left-color:var(--violet)} .log .scatter{border-left-color:#9E77ED} .log .read{border-left-color:#98A2B3}
.log .compute{border-left-color:var(--brand)} .log .done{border-left-color:var(--green)}
.log .p2p{border-left-color:var(--amber)} .log .gather{border-left-color:var(--green)}
.log .reduce{border-left-color:var(--teal)} .log .wait{border-left-color:#98A2B3}
.gantt{padding:6px 10px 0 10px}
.gantt h5{margin:4px 0 0 0;font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted)}
.gantt svg{display:block;width:100%;cursor:pointer}
.ctrl{display:flex;align-items:center;gap:10px;padding:8px 14px 10px 14px}
.ctrl button{border:1px solid #D0D5DD;background:#fff;border-radius:10px;padding:6px 14px;font-size:14px;cursor:pointer;
font-family:inherit;color:var(--ink)}
.ctrl button.primary{background:var(--brand);border-color:var(--brand);color:#fff;font-weight:600;min-width:92px}
.ctrl input[type=range]{flex:1;accent-color:var(--brand)}
.ctrl select{border:1px solid #D0D5DD;border-radius:10px;padding:6px 8px;font-family:inherit}
.ctrl .lg{display:flex;gap:10px;font-size:11.5px;color:var(--muted);flex-wrap:wrap}
.ctrl .lg i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px;vertical-align:-1px}
text{font-family:"Source Sans Pro","Segoe UI",system-ui,sans-serif}
.mono{font-family:"JetBrains Mono",Consolas,monospace}
</style></head>
<body><div class="wrap">
 <div class="banner">
  <div class="phase"><div class="k" id="pk">Step</div><div class="n" id="pn">—</div><div class="s" id="ps"></div></div>
  <div class="explain"><code id="pc"></code><p id="pe"></p></div>
  <div class="clock"><div class="t" id="ct">0.00 s</div><div class="c" id="cc">real MPI time</div></div>
 </div>
 <div class="mid">
  <div class="stage"><svg id="stage" viewBox="0 0 880 __STAGE_H__"></svg></div>
  <div class="log"><h5>MPI message log</h5><div class="rows" id="log"></div></div>
 </div>
 <div class="gantt"><h5>Timeline per rank (real time, as recorded) · click to jump</h5><svg id="gantt"></svg></div>
 <div class="ctrl">
  <button class="primary" id="play">❚❚ Pause</button><button id="restart">↺ Restart</button>
  <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option>
   <option value="2">2×</option><option value="4">4×</option></select>
  <input type="range" id="seek" min="0" max="1000" value="0">
  <div class="lg"><span><i style="background:#7A5AF8"></i>bcast</span><span><i style="background:#9E77ED"></i>scatter</span>
   <span><i style="background:#444CE7"></i>compute</span><span><i style="background:#F79009"></i>isend → recv</span>
   <span><i style="background:#A6F4C5"></i>Gatherv (incl. waiting)</span><span><i style="background:#0E9384"></i>reduce</span></div>
 </div>
</div>
<script>
const R = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const P = R.meta.ranks, SH = __STAGE_H__;
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag);
  for (const k in (attrs||{})) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const fmt = (x, d=2) => Number(x).toFixed(d);
const mb = b => (b/1048576).toFixed(b < 1048576 ? 2 : 1) + " MB";
const kb = b => b < 1024*1024 ? (b/1024).toFixed(1) + " KB" : mb(b);

// ---------------------------------------------------------------- data per rank
const RK = [];
for (let r = 0; r < P; r++) RK.push({r, info: R.ranks[r], computes: []});
for (const e of R.events) { const k = RK[e.rank]; if (e.kind === "compute") k.computes.push(e); else k[e.kind] = e; }
RK.forEach(k => k.computes.sort((a, b) => a.t0 - b.t0));
const IMG = Object.fromEntries(R.images.map(i => [i.name, i]));
const root = RK[0];
// index: only chunk numbers are scattered and every rank reads its own files from the shared storage;
// bytes (and older recordings): rank 0 reads every file and scatters the image bytes.
const IDX = R.meta.scatter_mode === "index";
const END = Math.max(R.meta.wall_s, ...R.events.map(e => e.t1));

// ---------------------------------------------------------------- the replay clock
// Communication takes milliseconds and compute takes seconds: communication windows are replayed in slow motion,
// compute is fast-forwarded. The clock in the banner and the timeline always show REAL recorded time.
const W = [
  {name: "bcast", a: Math.min(...RK.map(k => k.bcast.t0)), b: Math.max(...RK.map(k => k.bcast.t1)), d: 2.6},
  {name: "scatter", a: Math.min(root.read && !IDX ? root.read.t0 : 1e9, ...RK.map(k => k.scatter.t0)),
   b: Math.max(...RK.map(k => Math.max(k.scatter.t1, IDX && k.read ? k.read.t1 : 0))),
   d: Math.min(7, 3 + 0.35 * R.images.length)},
  {name: "gather", a: root.gather.t0, b: Math.max(...RK.map(k => k.gather.t1)), d: 3.6},
  {name: "reduce", a: Math.min(...RK.map(k => k.reduce.t0)), b: Math.max(...RK.map(k => k.reduce.t1)), d: 2.6},
];
for (let i = 1; i < W.length; i++) if (W[i].a < W[i-1].b) W[i].a = W[i-1].b;
W.forEach(w => { if (w.b <= w.a) w.b = w.a + 1e-6; });
const inW = W.reduce((s, w) => s + (w.b - w.a), 0);
const KC = 18 / Math.max(END - inW, 1e-3);                 // compute: ~18 s of replay at 1x
let bp = [0, END, ...W.flatMap(w => [w.a, w.b])].filter(x => x >= 0 && x <= END).sort((a, b) => a - b);
bp = bp.filter((x, i) => i === 0 || x - bp[i-1] > 1e-9);
const X = [bp[0]], Y = [0];
for (let i = 1; i < bp.length; i++) {
  const x0 = bp[i-1], x1 = bp[i], w = W.find(w => x0 >= w.a - 1e-9 && x1 <= w.b + 1e-9);
  X.push(x1); Y.push(Y[i-1] + (w ? (x1 - x0) / (w.b - w.a) * w.d : (x1 - x0) * KC));
}
const TOTAL = Y[Y.length-1] + 3.0;
function D(t) { if (t <= X[0]) return Y[0]; for (let i = 1; i < X.length; i++) if (t <= X[i])
  return Y[i-1] + (Y[i] - Y[i-1]) * ((t - X[i-1]) / Math.max(X[i] - X[i-1], 1e-12)); return Y[Y.length-1]; }
function Dinv(d) { if (d <= 0) return 0; for (let i = 1; i < Y.length; i++) if (d <= Y[i])
  return X[i-1] + (X[i] - X[i-1]) * ((d - Y[i-1]) / Math.max(Y[i] - Y[i-1], 1e-12)); return END; }
W.forEach(w => { w.da = D(w.a); w.db = D(w.b); });
const [WB, WS, WG, WR] = W;
RK.forEach(k => { k.computes.forEach(c => { c.d0 = D(c.t0); c.d1 = D(c.t1); });
  ["bcast", "scatter", "gather", "reduce", "read"].forEach(n => { if (k[n]) { k[n].d0 = D(k[n].t0); k[n].d1 = D(k[n].t1); } }); });

// ---------------------------------------------------------------- stage layout
const stage = document.getElementById("stage");
const CW = 268, CH = 100, RX = 168, WX = 600, PILE_X = 18;
const rootY = SH / 2;
const nodeY = r => r === 0 ? rootY : (P === 1 ? rootY : SH * (r - 0.5) / (P - 1));
const defs = el("defs", {}, stage);
const pat = el("pattern", {id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse",
  patternTransform: "rotate(45)"}, defs);
el("rect", {width: 6, height: 6, fill: "#D1FADF"}, pat); el("line", {x1: 0, y1: 0, x2: 0, y2: 6,
  stroke: "#6CE9A6", "stroke-width": 2.5}, pat);
const glow = el("filter", {id: "glow", x: "-50%", y: "-50%", width: "200%", height: "200%"}, defs);
el("feDropShadow", {dx: 0, dy: 0, stdDeviation: 4, "flood-color": "#444CE7", "flood-opacity": .55}, glow);

// links root <-> workers
const LINK = {};
for (let r = 1; r < P; r++) {
  const y0 = rootY, y1 = nodeY(r), x0 = RX + CW, x1 = WX;
  LINK[r] = {x0, y0, x1, y1};
  el("path", {d: `M${x0},${y0} C${(x0+x1)/2},${y0} ${(x0+x1)/2},${y1} ${x1},${y1}`, fill: "none",
    stroke: "#D0D5DD", "stroke-width": 2, "stroke-dasharray": "5 5", id: "link" + r}, stage);
}
function onLink(r, f, back) {               // point on the root -> worker curve (f in 0..1)
  if (back) f = 1 - f; const L = LINK[r], u = 1 - f, cx = (L.x0 + L.x1) / 2;
  return [u*u*u*L.x0 + 3*u*u*f*cx + 3*u*f*f*cx + f*f*f*L.x1, u*u*u*L.y0 + 3*u*u*f*L.y0 + 3*u*f*f*L.y1 + f*f*f*L.y1];
}

// the image pile on "disk"
el("text", {x: PILE_X, y: rootY - 92, "font-size": 11, fill: "#5F6B80", "font-weight": 600}, stage)
  .textContent = (IDX ? "shared /work · " : "disk · ") + R.meta.folder;
const pile = R.images.map((im, j) => {
  const g = el("g", {}, stage);
  const x = PILE_X + (j % 4) * 3, y = rootY - 80 + j * Math.min(10, 150 / R.images.length);
  el("rect", {x: x - 1.5, y: y - 1.5, width: 99, height: 75, rx: 4, fill: "#fff", stroke: "#D0D5DD"}, g);
  el("image", {href: im.thumb, x, y, width: 96, height: 72, preserveAspectRatio: "xMidYMid slice"}, g);
  return {g, x, y};
});
// index mode: every node mounts the same folder, drawn as a faint line from the pile to each rank
const PILE_OUT = [PILE_X + 96, rootY - 40];
const slotOf = r => [(r === 0 ? RX : WX) + 56, nodeY(r)];
function mountCtrl(r) { const [tx, ty] = slotOf(r); if (r === 0) return [(PILE_OUT[0] + tx) / 2, (PILE_OUT[1] + ty) / 2];
  const up = ty <= rootY; return [RX + CW / 2, Math.max(8, Math.min(SH - 8, up ? Math.min(PILE_OUT[1], ty) - 150
    : Math.max(PILE_OUT[1], ty) + 150))]; }
function onMount(r, f) { const [x0, y0] = PILE_OUT, [cx, cy] = mountCtrl(r), [x1, y1] = slotOf(r), u = 1 - f;
  return [u*u*x0 + 2*u*f*cx + f*f*x1, u*u*y0 + 2*u*f*cy + f*f*y1]; }
if (IDX) for (let r = 0; r < P; r++) { const [cx, cy] = mountCtrl(r), [x1, y1] = slotOf(r);
  el("path", {d: `M${PILE_OUT[0]},${PILE_OUT[1]} Q${cx},${cy} ${x1},${y1}`, fill: "none", stroke: "#B9C0D4",
    "stroke-width": 1.4, "stroke-dasharray": "2 5", id: "mount" + r}, stage); }
const pileLabel = el("text", {x: PILE_X, y: pile[pile.length - 1].y + 90, "font-size": 11, fill: "#5F6B80"}, stage);

// rank cards
function card(r) {
  const k = RK[r], x = r === 0 ? RX : WX, y = nodeY(r) - CH / 2;
  const g = el("g", {}, stage);
  const box = el("rect", {x, y, width: CW, height: CH, rx: 14, fill: "#fff", stroke: r === 0 ? "#444CE7" : "#D0D5DD",
    "stroke-width": r === 0 ? 2 : 1.4}, g);
  el("text", {x: x + 12, y: y + 19, "font-size": 14, "font-weight": 700, fill: "#101828"}, g).textContent =
    r === 0 ? "Rank 0 · root" : "Rank " + r;
  el("text", {x: x + CW - 12, y: y + 19, "font-size": 10.5, fill: "#5F6B80", "text-anchor": "end"}, g).textContent =
    `${k.info.host} · pid ${k.info.pid} · ${Math.round(k.info.rss_mb)} MB`;
  const sx = x + 12, sy = y + 27;
  el("rect", {x: sx - 1, y: sy - 1, width: 90, height: 66, rx: 6, fill: "#F2F4F7", stroke: "#E4E7EC"}, g);
  const img = el("image", {x: sx, y: sy, width: 88, height: 64, preserveAspectRatio: "xMidYMid slice",
    opacity: 0}, g);
  const tiles = [];
  for (let i = 0; i < 64; i++) tiles.push(el("rect", {x: sx + (i % 8) * 11, y: sy + Math.floor(i / 8) * 8,
    width: 11, height: 8, fill: "#444CE7", "fill-opacity": 0, stroke: "#fff", "stroke-opacity": 0,
    "stroke-width": .6}, g));
  const s1 = el("text", {x: x + 110, y: y + 40, "font-size": 12.5, "font-weight": 700, fill: "#444CE7"}, g);
  const s2 = el("text", {x: x + 110, y: y + 56, "font-size": 11.5, fill: "#3E4A5E"}, g);
  const s3 = el("text", {x: x + 110, y: y + 71, "font-size": 11, fill: "#5F6B80"}, g);
  // one square per image this rank owns: grey = not here yet, blue = received, amber = working, green = features
  const own = k.info.images, chips = [];
  const cw = Math.min(14, (CW - 122) / Math.max(own.length, 1) - 3);
  own.forEach((n, i) => chips.push(el("rect", {x: x + 110 + i * (cw + 3), y: y + 80, width: cw, height: 10,
    rx: 2, fill: "#fff", stroke: "#D0D5DD"}, g)));
  return {g, box, img, tiles, s1, s2, s3, chips, own, x, y};
}
const CARDS = RK.map(k => card(k.r));
// root mailbox (MPI receive queue) and the gathered matrix
const mbY = rootY + CH / 2 + 12;
const mbLabel = el("text", {x: RX, y: mbY + 30, "font-size": 10.5, fill: "#5F6B80"}, stage);
const matrix = el("g", {opacity: 0}, stage);
el("text", {x: RX, y: rootY - CH / 2 - 30, "font-size": 10.5, fill: "#067647", "font-weight": 700}, matrix)
  .textContent = `Gathered on rank 0: ${R.meta.n_images} × 64 × ${R.meta.features_per_tile.toLocaleString("en-US")} float32`;
const mcells = R.images.map((im, j) => el("rect", {x: RX + j * Math.min(20, CW / R.images.length),
  y: rootY - CH / 2 - 22, width: Math.min(20, CW / R.images.length) - 2, height: 12, rx: 2,
  fill: ["#444CE7", "#12B76A", "#F79009", "#7A5AF8", "#0E9384", "#EE46BC"][im.rank % 6]}, matrix));

// ---------------------------------------------------------------- packets
const PK = [];
const pl = el("g", {}, stage);
function packet(kind, opts) {
  const g = el("g", {display: "none"}, pl);
  if (kind === "img") {
    el("rect", {x: -21, y: -16, width: 42, height: 32, rx: 4, fill: "#fff", stroke: "#9E77ED", "stroke-width": 2}, g);
    el("image", {href: opts.thumb, x: -19, y: -14, width: 38, height: 28, preserveAspectRatio: "xMidYMid slice"}, g);
  } else if (kind === "chunk") {
    el("rect", {x: -25, y: -10, width: 50, height: 20, rx: 10, fill: "#fff", stroke: "#9E77ED", "stroke-width": 2}, g);
    el("text", {x: 0, y: 4, "font-size": 10.5, fill: "#6941C6", "text-anchor": "middle", "font-weight": 700,
      "font-family": "Consolas, monospace"}, g).textContent = opts.label;
  } else if (kind === "job") {
    el("rect", {x: -20, y: -10, width: 40, height: 20, rx: 10, fill: "#7A5AF8"}, g);
    el("text", {x: 0, y: 4, "font-size": 10.5, fill: "#fff", "text-anchor": "middle", "font-weight": 700}, g)
      .textContent = "job";
  } else if (kind === "env") {
    el("rect", {x: -12, y: -8, width: 24, height: 16, rx: 2, fill: "#FEF0C7", stroke: "#F79009", "stroke-width": 1.6}, g);
    el("polyline", {points: "-12,-8 0,1 12,-8", fill: "none", stroke: "#F79009", "stroke-width": 1.6}, g);
    el("text", {x: 15, y: 4, "font-size": 10, fill: "#B54708", "font-weight": 700}, g).textContent = opts.src;
  } else if (kind === "feat") {
    const w = 46; el("rect", {x: -w/2, y: -11, width: w, height: 22, rx: 5, fill: "#12B76A"}, g);
    el("text", {x: 0, y: 4, "font-size": 9.5, fill: "#fff", "text-anchor": "middle", "font-weight": 700}, g)
      .textContent = opts.label;
  } else if (kind === "red") {
    el("rect", {x: -24, y: -10, width: 48, height: 20, rx: 10, fill: "#0E9384"}, g);
    el("text", {x: 0, y: 4, "font-size": 10, fill: "#fff", "text-anchor": "middle", "font-weight": 700}, g)
      .textContent = opts.label;
  }
  const p = Object.assign({kind, g}, opts); PK.push(p); return p;
}
// bcast: the same job description to every rank
for (let r = 1; r < P; r++) packet("job", {r, dep: WB.da + .15 * (WB.db - WB.da), arr: WB.da + .8 * (WB.db - WB.da)});
// scatter, index mode: a few bytes per rank (the chunk numbers) over MPI, then every rank reads its own files
// from the shared storage, all at the same time
const BLK = RK.map(k => { const ix = R.images.map((m, i) => m.rank === k.r ? i : -1).filter(i => i >= 0);
  return ix.length ? [ix[0], ix[ix.length - 1] + 1] : [0, 0]; });
if (IDX) {
  const span = WS.db - WS.da;
  for (let r = 1; r < P; r++) packet("chunk", {r, dep: WS.da + span * .04, arr: WS.da + span * .36,
    label: `[${BLK[r][0]},${BLK[r][1]})`});
  RK.forEach(k => k.info.images.forEach((n, i) => {
    const dep = WS.da + span * (.42 + .07 * i);
    packet("img", {r: k.r, name: n, thumb: IMG[n].thumb, pile: R.images.findIndex(m => m.name === n), direct: true,
      dep, arr: Math.min(WS.db - span * .02, dep + span * .38)});
  }));
} else
// scatter, bytes mode: rank 0 reads every file, then each rank's block travels to it, image by image
{
  const order = []; RK.forEach(k => k.info.images.forEach(n => order.push([k.r, n])));
  const span = WS.db - WS.da;
  order.forEach(([r, n], i) => {
    const dep = WS.da + span * (0.05 + 0.6 * i / Math.max(order.length, 1));
    packet("img", {r, name: n, thumb: IMG[n].thumb, pile: R.images.findIndex(m => m.name === n),
      dep, arr: dep + span * 0.33});
  });
}
// point-to-point: progress messages (isend on the worker, iprobe + recv on rank 0 between its own images)
const ENV = R.messages.map(m => {
  const dep = D(m.ts), arr = dep + 0.7, rcv = Math.max(D(m.tr), arr);
  return packet("env", {r: m.src, src: m.src, image: m.image, dep, arr, rcv, m});
});
// Gatherv: each rank's feature block to rank 0
for (let r = 1; r < P; r++) {
  const span = WG.db - WG.da, dep = WG.da + span * (0.08 + 0.18 * (r - 1) / Math.max(P - 1, 1));
  packet("feat", {r, dep, arr: dep + span * 0.55, label: mb(RK[r].gather.bytes)});
}
// reduce: one number from every rank, one result on rank 0
for (let r = 1; r < P; r++) {
  const span = WR.db - WR.da;
  packet("red", {r, dep: WR.da + span * .1, arr: WR.da + span * .65,
    label: fmt(RK[r].computes.reduce((s, c) => s + c.t1 - c.t0, 0), 1) + " s"});
}

// ---------------------------------------------------------------- message log
const LOG = [];
const add = (d, t, cls, html) => LOG.push({d, t, cls, html});
add(WB.da + .8 * (WB.db - WB.da), RK[P-1].bcast.t1, "bcast",
  `<b>${fmt(RK[P-1].bcast.t1, 3)}s</b>rank 0 → all ${P} ranks: <i>bcast</i> job description (${kb(root.bcast.bytes)})`);
if (root.read && !IDX) add(WS.da + .05 * (WS.db - WS.da), root.read.t1, "scatter",
  `<b>${fmt(root.read.t1, 3)}s</b>rank 0 read ${R.meta.n_images} files from disk (${mb(R.meta.image_bytes || R.meta.scatter_bytes)})`);
if (IDX) RK.forEach(k => {
  const ch = PK.find(p => p.kind === "chunk" && p.r === k.r);
  add(ch ? ch.arr : WS.da + .04 * (WS.db - WS.da), k.scatter.t1, "scatter", `<b>${fmt(k.scatter.t1, 3)}s</b>rank ${k.r} ← ` +
    `chunk [${BLK[k.r][0]}, ${BLK[k.r][1]}): ${k.scatter.bytes} bytes <i>scatter</i>${k.r === 0 ? " (its own)" : ""}`);
  const ims = PK.filter(p => p.kind === "img" && p.r === k.r);
  if (k.read) add(ims.length ? Math.max(...ims.map(p => p.arr)) : WS.db, k.read.t1, "read", `<b>${fmt(k.read.t1, 3)}s</b>` +
    `rank ${k.r} read its ${k.info.images.length} file(s) from shared /work: ${kb(k.read.bytes)} in ` +
    `${fmt((k.read.t1 - k.read.t0) * 1000, 1)} ms, no MPI`);
});
else RK.forEach(k => { const ims = PK.filter(p => p.kind === "img" && p.r === k.r);
  const d = ims.length ? Math.max(...ims.map(p => p.arr)) : WS.db;
  add(d, k.scatter.t1, "scatter", `<b>${fmt(k.scatter.t1, 3)}s</b>rank ${k.r} ← ${k.info.images.length} image(s), ` +
    `${kb(k.scatter.bytes)} <i>scatter</i>${k.r === 0 ? " (keeps its own block)" : ""}`); });
RK.forEach(k => k.computes.forEach((c, i) => {
  add(c.d1, c.t1, "done", `<b>${fmt(c.t1)}s</b>rank ${k.r}: ${c.image} → 64 × ${R.meta.features_per_tile.toLocaleString("en-US")} ` +
    `features in ${fmt(c.t1 - c.t0, 1)} s`); }));
ENV.forEach(p => {
  add(p.dep, p.m.ts, "p2p", `<b>${fmt(p.m.ts)}s</b>rank ${p.src} → rank 0: <i>isend</i> “${p.image} done”`);
  const wait = p.m.tr - p.m.ts;
  add(p.rcv, p.m.tr, wait > .05 ? "wait" : "p2p", `<b>${fmt(p.m.tr)}s</b>rank 0 <i>recv</i> from rank ${p.src}` +
    (wait > .05 ? ` — waited ${fmt(wait, 1)} s in the queue: rank 0 was busy computing` : " (rank 0 was listening)"));
});
RK.forEach(k => { if (k.r === 0) return; const idle = root.gather.t0 - k.gather.t0;
  if (idle > .05) add(k.gather.d0, k.gather.t0, "wait", `<b>${fmt(k.gather.t0)}s</b>rank ${k.r} enters <i>Gatherv</i> ` +
    `and waits ${fmt(idle, 1)} s for the others (load imbalance)`); });
add(WG.db, root.gather.t1, "gather", `<b>${fmt(root.gather.t1, 3)}s</b>rank 0 ← every block: ${mb(R.meta.gather_bytes)} ` +
  `<i>Gatherv</i> in ${fmt((root.gather.t1 - root.gather.t0) * 1000, 1)} ms` + (R.meta.gathered_ok ? " · checksums ✓" : " · checksum MISMATCH"));
add(WR.db, root.reduce.t1, "reduce", `<b>${fmt(root.reduce.t1, 3)}s</b><i>reduce</i>: MAX ${fmt(R.meta.compute_max_s, 1)} s ` +
  `(parallel time) · MIN ${fmt(R.meta.compute_min_s, 1)} s · imbalance ${fmt(R.meta.imbalance || 1, 2)}×`);
LOG.sort((a, b) => a.d - b.d);
const logBox = document.getElementById("log");

// ---------------------------------------------------------------- timeline (real time)
const G = document.getElementById("gantt");
const GW = 1180, GL = 70, LANE = 30, GH = P * LANE + 34;
G.setAttribute("viewBox", `0 0 ${GW} ${GH}`); G.style.height = GH + "px";
const gx = t => GL + (GW - GL - 14) * t / END;
const laneY = r => 6 + r * LANE;
el("rect", {x: 0, y: 0, width: GW, height: GH, fill: "#fff"}, G);
for (let r = 0; r < P; r++) {
  el("rect", {x: GL, y: laneY(r), width: GW - GL - 14, height: LANE - 8, rx: 4, fill: "#F8F9FC"}, G);
  el("text", {x: 6, y: laneY(r) + 15, "font-size": 12, fill: "#344054", "font-weight": 600}, G).textContent = "rank " + r;
}
function seg(r, t0, t1, fill, title, minw = 3) {
  const x = gx(t0), w = Math.max(minw, gx(t1) - x);
  const s = el("rect", {x, y: laneY(r) + 2, width: w, height: LANE - 12, rx: 3, fill}, G);
  el("title", {}, s).textContent = title; return s;
}
RK.forEach(k => {
  if (k.read) seg(k.r, k.read.t0, k.read.t1, "#98A2B3", `rank ${k.r} reads ${IDX ? "its own files from /work" : "every file"} ` +
    `${fmt((k.read.t1 - k.read.t0) * 1000, 1)} ms`);
  seg(k.r, k.bcast.t0, k.bcast.t1, "#7A5AF8", `bcast ${fmt((k.bcast.t1 - k.bcast.t0) * 1000, 1)} ms`);
  seg(k.r, k.scatter.t0, k.scatter.t1, "#9E77ED", `scatter ${fmt((k.scatter.t1 - k.scatter.t0) * 1000, 1)} ms`);
  k.computes.forEach((c, i) => seg(k.r, c.t0, c.t1, i % 2 ? "#6172F3" : "#444CE7", `${c.image}: ${fmt(c.t1 - c.t0)} s`, 2));
  seg(k.r, k.gather.t0, k.gather.t1, "url(#ghatch)", `Gatherv (waiting + transfer) ${fmt(k.gather.t1 - k.gather.t0)} s`);
  seg(k.r, k.reduce.t0, k.reduce.t1, "#0E9384", `reduce ${fmt((k.reduce.t1 - k.reduce.t0) * 1000, 1)} ms`);
});
{ const gd = el("defs", {}, G), gp = el("pattern", {id: "ghatch", width: 6, height: 6, patternUnits: "userSpaceOnUse",
    patternTransform: "rotate(45)"}, gd);
  el("rect", {width: 6, height: 6, fill: "#D1FADF"}, gp);
  el("line", {x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#6CE9A6", "stroke-width": 2.5}, gp); }
R.messages.forEach(m => {
  const l = el("line", {x1: gx(m.ts), y1: laneY(m.src) + LANE / 2 - 4, x2: gx(m.tr), y2: laneY(0) + LANE / 2 - 4,
    stroke: "#F79009", "stroke-width": 1.6, opacity: .85}, G);
  el("title", {}, l).textContent = `rank ${m.src} → 0: sent ${fmt(m.ts)} s, received ${fmt(m.tr)} s`;
  el("circle", {cx: gx(m.ts), cy: laneY(m.src) + LANE / 2 - 4, r: 3, fill: "#F79009"}, G);
  el("circle", {cx: gx(m.tr), cy: laneY(0) + LANE / 2 - 4, r: 3, fill: "#B54708"}, G);
});
const step = END > 60 ? 10 : END > 20 ? 5 : END > 8 ? 2 : 1;
for (let t = 0; t <= END + 1e-9; t += step) {
  el("line", {x1: gx(t), x2: gx(t), y1: P * LANE + 4, y2: P * LANE + 9, stroke: "#98A2B3"}, G);
  el("text", {x: gx(t), y: P * LANE + 22, "font-size": 11, fill: "#5F6B80", "text-anchor": "middle"}, G)
    .textContent = t + " s";
}
const head = el("line", {x1: GL, x2: GL, y1: 0, y2: P * LANE + 2, stroke: "#D92D20", "stroke-width": 2}, G);
G.addEventListener("click", ev => {
  const b = G.getBoundingClientRect(), x = (ev.clientX - b.left) / b.width * GW;
  seekTo(D(Math.max(0, Math.min(END, (x - GL) / (GW - GL - 14) * END))));
});

// ---------------------------------------------------------------- per-frame rendering
const TXT = {
  bcast: ["MPI_Bcast", "comm.bcast(job, root=0)", "Rank 0 sends the SAME job description to every rank: the image " +
    "list and which block of images each rank owns. One call; afterwards every rank has an identical copy."],
  scatter: IDX ? ["MPI_Scatter", "start, stop = comm.scatter(blocks, root=0)", `Rank 0 sends each rank only its ` +
    `CHUNK NUMBERS (${R.meta.scatter_bytes} bytes in total), not the images. Every node mounts the same /work folder, ` +
    `so each rank then reads its own files (${mb(R.meta.read_bytes || 0)} in all) from the shared storage, all at once. ` +
    `No image data crosses the MPI network.`]
    : ["MPI_Scatter", "mine = comm.scatter(chunks, root=0)", `Rank 0 reads the files and hands each rank a ` +
    `DIFFERENT block of images as raw bytes (${mb(R.meta.scatter_bytes)} in total), over the network between the ` +
    `nodes. Rank 0 keeps its own block.`],
  compute: ["Compute", "features_from_arrays(*preprocess(decode_rgb(data)))", "Every rank works only on its own " +
    "images, in its own container and memory: 64 tiles × 3,290 descriptors per image. Nothing is shared; the only traffic is " +
    "the small progress messages below."],
  gather: ["MPI_Gatherv", "comm.Gatherv(block, [buf, counts, displs, MPI.FLOAT], root=0)", `Every rank sends its ` +
    `feature block back; rank 0 puts each at its offset in ONE buffer (${mb(R.meta.gather_bytes)}, image order kept). ` +
    "Ranks that finished early were waiting here: that idle time is the load imbalance."],
  reduce: ["MPI_Reduce", "comm.reduce(t_compute, op=MPI.MAX, root=0)", "Many values in, one value out: MAX of the " +
    "compute times is the parallel time, MIN shows the imbalance, SUM counts the tiles."],
  done: ["Done", "rank 0 holds the full feature matrix", `${R.meta.n_images} images · ${R.meta.tiles} tiles · ` +
    `${(R.meta.tiles * R.meta.features_per_tile).toLocaleString("en-US")} features gathered on rank 0 in ` +
    `${fmt(R.meta.wall_s, 1)} s of MPI time, using ${P} ranks on ${new Set(R.ranks.map(r => r.host)).size} node(s).` + (R.meta.gathered_ok ? " Checksums verified." : "")],
};
function phaseAt(d) {
  if (d < WB.db) return "bcast"; if (d < WS.db) return "scatter"; if (d < WG.da) return "compute";
  if (d < WG.db) return "gather"; if (d < WR.db) return "reduce"; return "done";
}
const STEPN = {bcast: 1, scatter: 2, compute: 3, gather: 4, reduce: 5, done: 6};
function setT(id, v) { const e = document.getElementById(id); if (e.textContent !== v) e.textContent = v; }
function place(g, x, y, s = 1) { g.setAttribute("transform", `translate(${x},${y}) scale(${s})`); g.setAttribute("display", ""); }
function lerp(a, b, f) { return a + (b - a) * f; }
const ease = f => f < .5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
let lastLog = -1;

function render(d) {
  const t = Dinv(Math.min(d, Y[Y.length-1])), ph = phaseAt(d);
  // banner
  const [name, code, text] = TXT[ph];
  setT("pk", `Step ${STEPN[ph]} of 6`); setT("pn", name); setT("pc", code);
  const inflight = ENV.filter(p => d >= p.dep && d < p.arr);
  const pe = document.getElementById("pe");
  const extra = ph === "compute" && inflight.length ? ` <span class="p2p">↳ point-to-point now: ` +
    inflight.map(p => `rank ${p.src} → rank 0 <i>isend</i>`).join(", ") + "</span>" : "";
  if (pe.dataset.k !== ph + extra) { pe.innerHTML = text + extra; pe.dataset.k = ph + extra; }
  const w = W.find(w => t >= w.a && t <= w.b && d >= w.da && d <= w.db);
  const rate = w ? (w.b - w.a) / w.d : 1 / KC;
  setT("ps", ph === "done" ? "" : rate < 1 ? `slow motion: ${1 / rate < 10 ? fmt(1 / rate, 1) : Math.round(1 / rate).toLocaleString("en-US")}× slower than real`
    : `fast-forward: ${fmt(rate, 1)}× real speed`);
  setT("ct", fmt(t, t < 1 ? 3 : 2) + " s"); setT("cc", `real MPI time of ${fmt(END, 1)} s`);
  head.setAttribute("x1", gx(t)); head.setAttribute("x2", gx(t));

  // pile
  let left = 0;
  PK.filter(p => p.kind === "img").forEach(p => { const gone = d >= p.dep;
    pile[p.pile].g.setAttribute("display", gone ? "none" : ""); if (!gone) left++; });
  pileLabel.textContent = left ? `${left} image file(s)` : "";

  // cards
  RK.forEach(k => {
    const C = CARDS[k.r];
    const cur = k.computes.find(c => d >= c.d0 && d < c.d1);
    const doneN = k.computes.filter(c => d >= c.d1).length;
    const recvd = new Set(PK.filter(p => p.kind === "img" && p.r === k.r && d >= p.arr).map(p => p.name));
    let s1 = "", s2 = "", s3 = "", col = "#444CE7", active = false;
    if (d < WB.db) { s1 = k.r ? "MPI_Bcast: receiving" : "MPI_Bcast: sending"; s2 = "the job description"; col = "#7A5AF8"; active = true; }
    else if (d < WS.db && IDX) { const ch = PK.find(p => p.kind === "chunk" && p.r === k.r);
      if (ch && d < ch.arr) { s1 = "MPI_Scatter: receiving"; s2 = "its chunk numbers"; }
      else if (k.r === 0 && d < WS.da + .42 * (WS.db - WS.da)) { s1 = "MPI_Scatter: sending"; s2 = "chunk numbers to every rank"; }
      else { s1 = "reading from /work"; s2 = `${recvd.size} of ${k.info.images.length} file(s) read`; }
      s3 = `chunk [${BLK[k.r][0]}, ${BLK[k.r][1]})`; col = "#9E77ED"; active = true; }
    else if (d < WS.db) { s1 = k.r ? "MPI_Scatter: receiving" : "MPI_Scatter: sending";
      s2 = `${recvd.size} of ${k.info.images.length} image(s) here`; col = "#9E77ED"; active = true; }
    else if (cur) { s1 = "computing features"; s2 = cur.image; const f = (d - cur.d0) / (cur.d1 - cur.d0);
      s3 = `image ${doneN + 1} of ${k.computes.length} · tile ${Math.min(64, Math.floor(f * 64) + 1)} of 64`; active = true; }
    else if (d < WG.da) { if (k.r === 0) { s1 = "own images done"; s2 = "receiving progress messages"; col = "#B54708"; }
      else if (d >= k.gather.d0) { s1 = "waiting in MPI_Gatherv"; s2 = "for the slowest rank"; col = "#667085"; }
      else { s1 = "between images"; } s3 = `${doneN} of ${k.computes.length} images done`; }
    else if (d < WG.db) { s1 = k.r ? "MPI_Gatherv: sending" : "MPI_Gatherv: assembling"; s2 = k.r ? `${mb(k.gather.bytes)} of features`
      : `${mb(R.meta.gather_bytes)} from ${P} ranks`; col = "#067647"; active = true; }
    else if (d < WR.db) { s1 = "MPI_Reduce"; s2 = k.r ? "sending its compute time" : "MAX · MIN · SUM"; col = "#0E9384"; active = true; }
    else { s1 = "done ✓"; s2 = k.r ? `${k.computes.length} image(s) processed` : `matrix complete${R.meta.gathered_ok ? ", verified" : ""}`;
      col = "#067647"; }
    C.s1.textContent = s1; C.s1.setAttribute("fill", col); C.s2.textContent = s2; C.s3.textContent = s3;
    C.box.setAttribute("filter", active ? "url(#glow)" : "");
    // image slot + tiles
    const show = cur || (d >= WS.db && k.computes.filter(c => d >= c.d1).slice(-1)[0]);
    if (show) { if (C.img.dataset.n !== show.image) { C.img.setAttribute("href", IMG[show.image].thumb); C.img.dataset.n = show.image; }
      C.img.setAttribute("opacity", 1); } else C.img.setAttribute("opacity", 0);
    const f = cur ? (d - cur.d0) / (cur.d1 - cur.d0) : (show ? 1 : 0), n = Math.floor(f * 64);
    C.tiles.forEach((tile, i) => { const on = i < n, now = cur && i === n;
      tile.setAttribute("fill", now ? "#F79009" : cur ? "#444CE7" : "#12B76A");
      tile.setAttribute("fill-opacity", now ? .85 : on ? (cur ? .42 : .35) : 0);
      tile.setAttribute("stroke-opacity", cur || show ? .7 : 0); });
    // per-image chips
    C.own.forEach((nm, i) => { const c = k.computes.find(c => c.image === nm);
      const fill = c && d >= c.d1 ? "#12B76A" : c && d >= c.d0 ? "#F79009" : recvd.has(nm) || d >= WS.db ? "#A3AAFF" : "#fff";
      C.chips[i].setAttribute("fill", fill); C.chips[i].setAttribute("stroke", fill === "#fff" ? "#D0D5DD" : fill); });
  });
  // mailbox
  const waiting = ENV.filter(p => d >= p.arr && d < p.rcv);
  mbLabel.textContent = waiting.length ? `rank 0's receive queue: ${waiting.length} message(s) waiting` : "";
  matrix.setAttribute("opacity", d >= WG.db ? 1 : d >= WG.da ? (d - WG.da) / (WG.db - WG.da) : 0);

  // packets
  for (const p of PK) {
    let vis = false;
    if (p.kind === "env") {
      if (d >= p.dep && d < p.arr) { const f = ease((d - p.dep) / (p.arr - p.dep)); const [x, y] = onLink(p.r, f, true);
        place(p.g, x, y, 1.15); vis = true; }
      else if (d >= p.arr && d < p.rcv) { const i = waiting.indexOf(p); place(p.g, RX + 16 + i * 38, mbY + 8, 1); vis = true; }
    } else if (d >= p.dep && d < p.arr) {
      const f = ease((d - p.dep) / (p.arr - p.dep));
      if (p.kind === "img") {
        const sp = pile[p.pile], sx = sp.x + 48, sy = sp.y + 36;
        if (p.direct) { if (f < .12) { const g = f / .12; place(p.g, lerp(sx, PILE_OUT[0], g), lerp(sy, PILE_OUT[1], g)); }
          else { const [x, y] = onMount(p.r, (f - .12) / .88); place(p.g, x, y); } }
        else if (p.r === 0) { place(p.g, lerp(sx, RX + 56, f), lerp(sy, rootY, f)); }
        else if (f < .3) { const g = f / .3; place(p.g, lerp(sx, RX + CW, g), lerp(sy, rootY, g)); }
        else { const [x, y] = onLink(p.r, (f - .3) / .7, false); place(p.g, x, y); }
      } else { const back = p.kind !== "job" && p.kind !== "chunk"; const [x, y] = onLink(p.r, f, back); place(p.g, x, y); }
      vis = true;
    }
    if (!vis && p.g.getAttribute("display") !== "none") p.g.setAttribute("display", "none");
  }
  // links glow while something travels on them
  if (IDX) for (let r = 0; r < P; r++) { const on = PK.some(p => p.direct && p.r === r && d >= p.dep && d < p.arr);
    const M = document.getElementById("mount" + r); M.setAttribute("stroke", on ? "#98A2B3" : "#B9C0D4");
    M.setAttribute("stroke-width", on ? 2.4 : 1.4); }
  for (let r = 1; r < P; r++) { const busy = PK.some(p => !p.direct && p.r === r && d >= p.dep && d < p.arr);
    const L = document.getElementById("link" + r); L.setAttribute("stroke", busy ? "#A3AAFF" : "#D0D5DD");
    L.setAttribute("stroke-width", busy ? 3 : 2); }
  // log
  let idx = -1; for (let i = 0; i < LOG.length; i++) if (LOG[i].d <= d) idx = i;
  if (idx !== lastLog) { lastLog = idx;
    logBox.innerHTML = LOG.slice(Math.max(0, idx - 7), idx + 1).map((e, i, a) =>
      `<div class="row ${e.cls}${i === a.length - 1 ? " new" : ""}">${e.html}</div>`).join(""); }
  document.getElementById("seek").value = Math.round(1000 * d / TOTAL);
}

// ---------------------------------------------------------------- playback
let d = 0, playing = true, last = null;
const btn = document.getElementById("play");
function setPlaying(v) { playing = v; btn.textContent = v ? "❚❚ Pause" : "▶ Play"; last = null; }
function seekTo(v) { d = Math.max(0, Math.min(TOTAL, v)); render(d); }
btn.onclick = () => { if (!playing && d >= TOTAL) d = 0; setPlaying(!playing); };
document.getElementById("restart").onclick = () => { d = 0; setPlaying(true); };
document.getElementById("seek").oninput = e => { setPlaying(false); seekTo(TOTAL * e.target.value / 1000); };
function frame(ts) {
  if (playing) { if (last !== null) d += (ts - last) / 1000 * Number(document.getElementById("speed").value);
    last = ts; if (d >= TOTAL) { d = TOTAL; setPlaying(false); } render(d); }
  requestAnimationFrame(frame);
}
render(0); requestAnimationFrame(frame);
</script></body></html>
"""


# --------------------------------------------------------------------------------------------------------------
# Workflow diagram: who does what, in which order, and which messages cross between the processes
# --------------------------------------------------------------------------------------------------------------


@st.cache_data(ttl=600, show_spinner=False)
def mean_file_bytes(rel: str) -> float:
    folder = paths.repo_path(rel)
    sizes = [p.stat().st_size for p in folder.iterdir() if p.suffix.lower() in EXTS] if folder.is_dir() else []
    return sum(sizes) / len(sizes) if sizes else 550_000.0


WORKFLOW_W, WORKFLOW_H = 1200, 560


def workflow_svg(ranks: int, n_images: int, mean_bytes: float, launch_s: Optional[float] = None,
                 mode: str = "index") -> str:
    """Swimlane diagram of one run: lanes = processes, columns = phases, arrows = messages."""
    from html import escape

    per_rank = -(-n_images // ranks)
    scatter_mb = n_images * mean_bytes / 1024 ** 2
    gather_mb = n_images * 64 * 3290 * 4 / 1024 ** 2
    block_mb = per_rank * 64 * 3290 * 4 / 1024 ** 2
    workers = f"Ranks 1–{ranks - 1} · workers" if ranks > 2 else ("Rank 1 · worker" if ranks == 2 else
                                                                   "Workers (none: 1 rank)")
    where = docker_mpi.placement(ranks)
    worker_nodes = [n for n in NODES[1:] if where.get(n)]
    worker_sub = (f"{worker_nodes[0]}–{worker_nodes[-1]}" if len(worker_nodes) > 1 else
                  (worker_nodes[0] if worker_nodes else "no other node")) + " · compute only"
    out: list[str] = []
    add = out.append

    lanes = [("Presenter page", "this Streamlit app", 64, 78, "#F5F6F9"),
             ("docker exec → mpirun", "Open MPI, started on node1", 146, 66, "#FFFFFF"),
             ("Rank 0 · node1", "root: coordinates + computes", 216, 134, "#F4F5FF"),
             (workers, worker_sub, 354, 140, "#F5F6F9")]
    for title, sub, y, h, fill in lanes:
        add(f'<rect x="0" y="{y}" width="{WORKFLOW_W}" height="{h}" fill="{fill}"/>')
        add(f'<text x="12" y="{y + h / 2 - 3}" class="wf-lt">{escape(title)}</text>'
            f'<text x="12" y="{y + h / 2 + 13}" class="wf-ls">{escape(sub)}</text>')
    phases = [("① Launch", "mpirun over SSH · MPI_Init"), ("② Distribute", "MPI_Bcast · MPI_Scatter"),
              ("③ Compute", "local work · MPI_Isend"), ("④ Collect", "MPI_Gatherv · MPI_Reduce"),
              ("⑤ Report", "verify · JSON · replay")]
    col = lambda i: 162 + i * 208  # noqa: E731
    for i, (t, s) in enumerate(phases):
        x = col(i)
        add(f'<rect x="{x}" y="6" width="198" height="50" rx="10" fill="#0E1526"/>'
            f'<text x="{x + 12}" y="27" class="wf-pt">{t}</text><text x="{x + 12}" y="45" class="wf-ps">{s}</text>')
        if i:
            add(f'<line x1="{x - 5}" y1="60" x2="{x - 5}" y2="496" stroke="#D0D5DD" stroke-dasharray="4 4"/>')

    def box(i: int, y: float, h: float, title: str, lines: list, color: str = "#444CE7", stack: bool = False,
            mono: int = -1) -> None:
        x = col(i) + 4
        if stack and ranks > 2:
            for k in (2, 1):
                add(f'<rect x="{x + 4 * k}" y="{y - 4 * k}" width="156" height="{h}" rx="8" fill="#fff" '
                    f'stroke="#D0D5DD"/>')
        add(f'<rect x="{x}" y="{y}" width="156" height="{h}" rx="8" fill="#fff" stroke="{color}" stroke-width="1.6"/>'
            f'<rect x="{x}" y="{y}" width="5" height="{h}" rx="2" fill="{color}"/>')
        add(f'<text x="{x + 12}" y="{y + 16}" class="wf-bt">{escape(title)}</text>')
        for j, line in enumerate(lines):
            cls = "wf-bm" if j == mono else "wf-bl"
            add(f'<text x="{x + 12}" y="{y + 31 + j * 13}" class="{cls}">{escape(line)}</text>')

    def arrow(i: int, slot: int, y0: float, y1: float, color: str, dashed: bool = False) -> None:
        """Elbow from the right edge of a box at y0, along the column's corridor, into the box at y1."""
        xe, xc = col(i) + 160, col(i) + 168 + slot * 10
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        add(f'<path d="M{xe},{y0} H{xc} V{y1} H{xe + 2}" fill="none" stroke="{color}" stroke-width="2"{dash} '
            f'marker-end="url(#a{color[1:]})"/>')

    colors = {"#98A2B3", "#7A5AF8", "#9E77ED", "#F79009", "#12B76A", "#0E9384", "#444CE7"}
    markers = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                      f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                      for c in sorted(colors))

    # ① Launch
    box(0, 70, 64, "1 · You press Run", ["docker compose exec node1", f"mpirun -np {ranks} python3 …"],
        "#98A2B3", mono=1)
    box(0, 151, 54, f"2 · mpirun starts {ranks} rank(s)", ["over SSH, --map-by node"], "#98A2B3")
    box(0, 224, 64, "3 · start-up (every rank)", ["import the pipeline from /work", "MPI_Init · MPI_Barrier → t = 0"],
        "#98A2B3")
    if ranks > 1:
        box(0, 372, 64, "3 · start-up (every rank)", ["own container, own memory", "1 CPU per node"], "#98A2B3",
            stack=True)
    arrow(0, 0, 102, 172, "#98A2B3")
    arrow(0, 1, 185, 250, "#98A2B3")
    if ranks > 1:
        arrow(0, 2, 195, 398, "#98A2B3")

    # ② Distribute
    if mode == "index":
        box(1, 222, 48, "4 · MPI_Bcast(job)", ["image list + folder"], "#7A5AF8")
        box(1, 278, 64, "5 · MPI_Scatter(blocks)", ["(start, stop) per rank: bytes", f"reads its own {per_rank} file(s)"],
            "#9E77ED")
        if ranks > 1:
            box(1, 372, 76, "receive + read", ["the job (bcast), its chunk no.", f"reads its own {per_rank} file(s)",
                                               f"from shared /work ≈ {scatter_mb / ranks:.1f} MB"], "#9E77ED", stack=True)
    else:
        box(1, 222, 48, "4 · MPI_Bcast(job)", ["image list + who gets which"], "#7A5AF8")
        box(1, 278, 64, "5 · MPI_Scatter(chunks)", [f"reads {n_images} files ({scatter_mb:.1f} MB)",
                                                     f"keeps its own {per_rank} image(s)"], "#9E77ED")
        if ranks > 1:
            box(1, 372, 76, "receive", ["the job (bcast)", f"its {per_rank} image(s) as bytes",
                                        f"≈ {scatter_mb / ranks:.1f} MB over TCP (scatter)"], "#9E77ED", stack=True)
    if ranks > 1:
        arrow(1, 0, 246, 392, "#7A5AF8")
        arrow(1, 1, 310, 420, "#9E77ED")

    # ③ Compute
    box(2, 70, 64, "live progress bar", ["reads rank 0's progress lines", "(mpirun output via docker)"], "#98A2B3")
    box(2, 222, 64, "6 · compute own images", ["decode → 8 × 8 = 64 tiles", "× 3,290 features, float32"])
    box(2, 294, 48, "between its images", ["iprobe + recv messages"], "#F79009")
    if ranks > 1:
        box(2, 372, 48, "6 · compute own images", ["same code, own memory"], stack=True)
        box(2, 430, 54, "7 · after each image", ["isend “done” → rank 0"], "#F79009")
        arrow(2, 0, 457, 318, "#F79009", dashed=True)
    arrow(2, 1, 254, 102, "#98A2B3", dashed=True)

    # ④ Collect
    box(3, 222, 64, "8 · MPI_Gatherv: receive", [f"{n_images} × 64 × 3,290 → 1 buffer",
                                                  f"{gather_mb:.1f} MB, image order kept"], "#12B76A")
    box(3, 294, 48, "9 · MPI_Reduce", ["MAX · MIN · SUM on rank 0"], "#0E9384")
    if ranks > 1:
        box(3, 372, 64, "8 · MPI_Gatherv: send", [f"own block ≈ {block_mb:.1f} MB", "early ranks wait here"],
            "#12B76A", stack=True)
        box(3, 444, 40, "9 · MPI_Reduce: send", ["own compute time"], "#0E9384")
        arrow(3, 0, 404, 254, "#12B76A")
        arrow(3, 1, 464, 318, "#0E9384")

    # ⑤ Report
    box(4, 70, 64, "12 · replay on this page", ["KPIs · animation · timeline", "per-rank + message tables"],
        "#444CE7")
    box(4, 151, 54, "11 · all ranks exit", ["mpirun returns" + (f" (≈ {launch_s:.0f} s)" if launch_s else "")],
        "#98A2B3")
    box(4, 222, 64, "10 · verify + write", ["checksum of every block ✓", "JSON: all ranks' events"], "#444CE7")
    if ranks > 1:
        box(4, 372, 40, "exit", ["process ends"], "#98A2B3", stack=True)
        arrow(4, 2, 392, 186, "#98A2B3")
    arrow(4, 0, 254, 102, "#444CE7")

    legend = [("#98A2B3", "process control / stdout", False), ("#7A5AF8", "bcast", False),
              ("#9E77ED", "scatter", False), ("#F79009", "point-to-point isend → recv", True),
              ("#12B76A", "Gatherv", False), ("#0E9384", "reduce", False), ("#444CE7", "results (JSON)", False)]
    x = 162
    for c, label, dashed in legend:
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        add(f'<line x1="{x}" y1="526" x2="{x + 26}" y2="526" stroke="{c}" stroke-width="2.5"{dash} '
            f'marker-end="url(#a{c[1:]})"/><text x="{x + 33}" y="530" class="wf-lg">{escape(label)}</text>')
        x += 46 + len(label) * 6.1
    add('<text x="12" y="522" class="wf-lg">Arrows: data crossing</text>'
        '<text x="12" y="536" class="wf-lg">between nodes (TCP)</text>')

    style = ("<style>text{font-family:'Source Sans Pro','Segoe UI',system-ui,sans-serif}"
             ".wf-lt{font-size:13px;font-weight:700;fill:#101828}.wf-ls{font-size:10.5px;fill:#5F6B80}"
             ".wf-pt{font-size:14px;font-weight:700;fill:#EEF1F7}.wf-ps{font-size:10.5px;fill:#A3AAFF}"
             ".wf-bt{font-size:11.5px;font-weight:700;fill:#101828}.wf-bl{font-size:10.5px;fill:#3E4A5E}"
             "text.wf-bm{font-size:9.8px;fill:#3538CD;font-family:Consolas,'JetBrains Mono',monospace}"
             ".wf-lg{font-size:11px;fill:#5F6B80}</style>")
    frame = (f'<rect x="0.75" y="0.75" width="{WORKFLOW_W - 1.5}" height="{WORKFLOW_H - 1.5}" rx="16" fill="none" '
             f'stroke="#E1E4EB" stroke-width="1.5"/>')
    return (f'<svg viewBox="0 0 {WORKFLOW_W} {WORKFLOW_H}" width="{WORKFLOW_W}" height="{WORKFLOW_H}" '
            f'xmlns="http://www.w3.org/2000/svg" role="img" '
            f'aria-label="Workflow of the MPI run: launch, distribute, compute, collect, report">'
            f'{style}<defs>{markers}<clipPath id="wfclip"><rect width="{WORKFLOW_W}" height="{WORKFLOW_H}" rx="16"/>'
            f'</clipPath></defs><g clip-path="url(#wfclip)"><rect width="{WORKFLOW_W}" height="{WORKFLOW_H}" '
            f'fill="#fff"/>{"".join(out)}</g>{frame}</svg>')
