#!/usr/bin/env python3
r"""Live MPI demo: scatter images, extract features on every rank, gather the results.

A small, fully instrumented run for the presenter app (page "MPI live: scatter & gather"). Every rank
time-stamps every MPI call it makes, and rank 0 writes them to one JSON file that the page replays as an
animation. The work is the pipeline's own: each image is decoded and turned into its (64, 3290) feature
matrix by ``cricket_detector`` (the same code as the serial extract stage).

The communication pattern (SPMD: rank 0 is the root AND does its share of the work):

  1. ``bcast``    rank 0 sends the job description (image names, folder) to every rank
  2. ``scatter``  each rank gets its OWN share of the work. Two variants (``--scatter``):
                  ``index`` (default): only the chunk numbers (start, stop) are scattered: a few bytes per rank.
                      Every node mounts the same storage (/work on the Docker nodes), so each rank then reads
                      its own image files itself, in parallel. No image data crosses the MPI network.
                  ``bytes``: rank 0 reads every file and scatters the raw image bytes (~0.5 MB per image) over
                      MPI: what you would do if the nodes did NOT share storage.
  3. compute      each rank decodes its images and extracts the features, one image at a time
  4. ``isend``    after each image a worker sends a small progress message to rank 0 (point-to-point);
                  rank 0 receives them between its own images (``iprobe`` + ``recv``)
  5. ``Gatherv``  every rank's feature block (float32) lands on rank 0 as one raw buffer
  6. ``reduce``   MAX / MIN of the compute times (parallel time, load imbalance) and SUM of the tiles

Usage: on the Docker nodes (docker/mpi), the way the presenter page runs it (one OpenCV/BLAS thread per rank):
    cd docker/mpi
    docker compose exec -T -u mpiuser node1 mpirun --hostfile docker/mpi/hostfile -np 4 --map-by node \
        --mca btl self,vader,tcp --mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0 \
        -x PYTHONPATH=/work/src -x OMP_NUM_THREADS=1 \
        python3 tools/mpi/mpi_live_demo.py --n 8 --images /work/data/raw/test --out /work/results/mpi_scatter/run.json
Any other MPI works too (mpirun -np 4 python3 tools/mpi/mpi_live_demo.py --n 8 --out run.json).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pickle
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from mpi4py import MPI  # noqa: E402

TAG_PROGRESS = 7
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def say(obj: dict) -> None:
    """One JSON line on stdout (rank 0 only): the page reads these for its live progress bar."""
    print(json.dumps(obj), flush=True)


def pick_images(folder: Path, n: int) -> list[Path]:
    """``n`` images spread evenly over the sorted folder (deterministic, varied content)."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)
    if n >= len(files):
        return files
    step = len(files) / n
    return [files[int(i * step)] for i in range(n)]


def thumbnail(data: bytes, width: int = 72) -> str:
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return ""
    h = max(1, round(img.shape[0] * width / img.shape[1]))
    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                           [cv2.IMWRITE_JPEG_QUALITY, 70])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", default=str(ROOT / "data" / "raw" / "test"), help="image folder")
    ap.add_argument("--n", type=int, default=12, help="number of images")
    ap.add_argument("--out", required=True, help="JSON file written by rank 0")
    ap.add_argument("--scatter", choices=("index", "bytes"), default="index",
                    help="index: scatter only the chunk numbers, every rank reads its own files from the shared "
                         "storage (default); bytes: rank 0 reads every file and scatters the image bytes")
    args = ap.parse_args()

    t_launch = time.time()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    # The heavy imports happen before the common start, so the timeline shows MPI, not Python start-up.
    t_imp = time.perf_counter()
    from cricket_detector.features.descriptors import N_FEATURES
    from cricket_detector.features.extractor import features_from_arrays
    from cricket_detector.features.mpi_backend import block_range
    from cricket_detector.features.tiling import decode_rgb, preprocess
    from cricket_detector.observability import peak_rss_mb
    import_s = time.perf_counter() - t_imp

    events: list[dict] = []
    comm.Barrier()
    t0 = MPI.Wtime()                      # each rank's own zero, right after the common barrier

    def now() -> float:
        return MPI.Wtime() - t0

    # 1. bcast: the job description --------------------------------------------------------------------------
    job = blocks = None
    if rank == 0:
        paths = pick_images(Path(args.images), args.n)
        blocks = [list(block_range(len(paths), size, r)) for r in range(size)]
        job = {"names": [p.name for p in paths], "folder": str(Path(args.images)), "mode": args.scatter}
        if args.scatter == "bytes":
            job["blocks"] = blocks
        say({"phase": "bcast", "images": len(paths), "ranks": size, "mode": args.scatter})
    a = now()
    job = comm.bcast(job, root=0)
    events.append({"rank": rank, "kind": "bcast", "t0": a, "t1": now(),
                   "bytes": len(json.dumps(job))})
    names = job["names"]
    folder = Path(job["folder"])

    if job["mode"] == "index":
        # 2a. scatter only the chunk numbers: rank r gets (start, stop), a few bytes ---------------------------
        if rank == 0:
            say({"phase": "scatter", "mode": "index"})
        a = now()
        start, stop = comm.scatter(blocks, root=0)
        events.append({"rank": rank, "kind": "scatter", "t0": a, "t1": now(),
                       "bytes": len(pickle.dumps([start, stop])), "images": names[start:stop]})
        # ... and every rank reads ITS OWN files from the shared storage, all ranks at the same time
        a = now()
        mine = [(names[i], (folder / names[i]).read_bytes()) for i in range(start, stop)]
        events.append({"rank": rank, "kind": "read", "t0": a, "t1": now(),
                       "bytes": sum(len(b) for _, b in mine)})
    else:
        # 2b. scatter the image bytes: rank 0 reads every file and sends each rank its block ------------------
        start, stop = job["blocks"][rank]
        chunks = None
        if rank == 0:
            a = now()
            chunks = [[(names[i], (folder / names[i]).read_bytes()) for i in range(s, e)] for s, e in blocks]
            events.append({"rank": 0, "kind": "read", "t0": a, "t1": now(),
                           "bytes": sum(len(b) for c in chunks for _, b in c)})
            say({"phase": "scatter", "mode": "bytes"})
        a = now()
        mine = comm.scatter(chunks, root=0)
        events.append({"rank": rank, "kind": "scatter", "t0": a, "t1": now(),
                       "bytes": sum(len(b) for _, b in mine), "images": [n for n, _ in mine]})
        del chunks

    # 3 + 4. compute, with point-to-point progress messages to rank 0 -----------------------------------------
    local = np.empty((len(mine), 64, N_FEATURES), dtype=np.float32)
    requests = []
    received: list[dict] = []
    expected = len(names) - len(mine) if rank == 0 else 0
    done_total = 0

    def drain() -> None:
        """Rank 0: receive every progress message that has already arrived."""
        nonlocal done_total
        status = MPI.Status()
        while len(received) < expected and comm.iprobe(source=MPI.ANY_SOURCE, tag=TAG_PROGRESS, status=status):
            msg = comm.recv(source=status.Get_source(), tag=TAG_PROGRESS)
            msg["tr"] = now()
            received.append(msg)
            events.append({"rank": 0, "kind": "recv", "t": msg["tr"], "src": msg["src"], "image": msg["image"]})
            done_total += 1
            say({"phase": "compute", "done": done_total, "total": len(names), "from": msg["src"],
                 "image": msg["image"]})

    compute_s = 0.0
    for k, (name, data) in enumerate(mine):
        if rank == 0:
            drain()
        a = now()
        rgb, gray = preprocess(decode_rgb(data, name))
        b = now()
        local[k] = features_from_arrays(rgb, gray)
        c = now()
        compute_s += c - a
        events.append({"rank": rank, "kind": "compute", "t0": a, "t1": c, "decode_s": b - a, "image": name})
        if rank == 0:
            done_total += 1
            say({"phase": "compute", "done": done_total, "total": len(names), "from": 0, "image": name})
        else:
            msg = {"src": rank, "image": name, "ts": now(), "seconds": round(c - a, 3)}
            requests.append(comm.isend(msg, dest=0, tag=TAG_PROGRESS))
            events.append({"rank": rank, "kind": "send", "t": msg["ts"], "image": name})
        del data
    del mine
    if rank == 0:                          # own share done: wait for the remaining messages
        while len(received) < expected:
            drain()
            if len(received) < expected:
                time.sleep(0.002)
    MPI.Request.Waitall(requests)

    # 5. Gatherv: float32 feature blocks -> one buffer on rank 0, in image order ------------------------------
    flat = local.reshape(-1)
    checksum = float(flat.astype(np.float64).sum())
    counts = comm.gather(flat.size, root=0)
    if rank == 0:
        say({"phase": "gather"})
    a = now()
    if rank == 0:
        matrix = np.empty(sum(counts), dtype=np.float32)
        displs = np.insert(np.cumsum(counts), 0, 0)[:-1].tolist()
        comm.Gatherv(flat, [matrix, counts, displs, MPI.FLOAT], root=0)
    else:
        comm.Gatherv(flat, None, root=0)
    events.append({"rank": rank, "kind": "gather", "t0": a, "t1": now(), "bytes": int(flat.nbytes)})

    # 6. reduce: parallel time, imbalance, tiles ---------------------------------------------------------------
    a = now()
    t_max = comm.reduce(compute_s, op=MPI.MAX, root=0)
    t_min = comm.reduce(compute_s, op=MPI.MIN, root=0)
    tiles = comm.reduce(len(local) * 64, op=MPI.SUM, root=0)
    events.append({"rank": rank, "kind": "reduce", "t0": a, "t1": now()})
    t_end = now()

    # Book-keeping (not part of the timeline): every rank's events, checksums and process facts to rank 0.
    info = {"rank": rank, "pid": os.getpid(), "host": MPI.Get_processor_name(), "images": names[start:stop],
            "compute_s": round(compute_s, 3), "import_s": round(import_s, 2), "rss_mb": round(peak_rss_mb(), 1),
            "checksum": checksum, "elements": int(flat.size), "t_end": t_end}
    all_events = comm.gather(events, root=0)
    infos = comm.gather(info, root=0)
    if rank != 0:
        return 0

    # Verify the gathered buffer: each rank's slice must sum to the checksum that rank computed locally.
    offs = np.insert(np.cumsum(counts), 0, 0)
    gathered_ok = all(abs(float(matrix[offs[r]:offs[r + 1]].astype(np.float64).sum()) - infos[r]["checksum"])
                      <= 1e-6 * max(1.0, abs(infos[r]["checksum"])) for r in range(size))
    sends = {(e["rank"], e["image"]): e["t"] for ev in all_events for e in ev if e["kind"] == "send"}
    messages = [{"src": m["src"], "dst": 0, "image": m["image"], "ts": sends[(m["src"], m["image"])],
                 "tr": m["tr"]} for m in received]
    all_bytes = {n: (folder / n).stat().st_size for n in names}
    every = [e for ev in all_events for e in ev]
    images = [{"name": n, "rank": next(r for r, (s, e) in enumerate(blocks) if s <= i < e),
               "kb": round(all_bytes[n] / 1024, 1), "thumb": thumbnail((folder / n).read_bytes())}
              for i, n in enumerate(names)]
    flat_events = sorted((e for ev in all_events for e in ev if e["kind"] not in ("send", "recv")),
                         key=lambda e: (e["t0"], e["rank"]))
    # Per-image times measured WHILE the other ranks run: on a laptop they include the slow-down from sharing
    # cores, caches, memory bandwidth and the power budget, so their sum is NOT a serial time. Compare runs
    # with different rank counts (e.g. -n 1 vs -n 4) for a real speedup.
    image_times = [e["t1"] - e["t0"] for e in flat_events if e["kind"] == "compute"]
    wall = max(i["t_end"] for i in infos)
    result = {
        "meta": {"recorded": datetime.now().astimezone().isoformat(timespec="seconds"), "ranks": size, "n_images": len(names),
                 "folder": folder.name, "mpi": MPI.Get_library_version().replace("\x00", "").splitlines()[0].strip(),
                 "mpi_version": "{}.{}".format(*MPI.Get_version()), "python": platform.python_version(),
                 "host": platform.node(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                 "wall_s": wall, "compute_max_s": t_max, "compute_min_s": t_min,
                 "imbalance": t_max / t_min if t_min > 0 else None,
                 "per_image_mean_s": sum(image_times) / len(image_times) if image_times else None,
                 "images_per_s": len(names) / wall if wall > 0 else None, "tiles": tiles,
                 "features_per_tile": N_FEATURES, "scatter_mode": job["mode"],
                 "scatter_bytes": sum(e["bytes"] for e in every if e["kind"] == "scatter"),
                 "image_bytes": sum(all_bytes.values()),
                 "read_bytes": sum(e["bytes"] for e in every if e["kind"] == "read"),
                 "gather_bytes": int(matrix.nbytes), "gathered_ok": gathered_ok,
                 "launch_to_end_s": time.time() - t_launch},
        "ranks": [{k: v for k, v in i.items() if k != "checksum"} for i in sorted(infos, key=lambda i: i["rank"])],
        "images": images,
        "events": flat_events,
        "messages": messages,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    say({"phase": "done", "wall_s": round(wall, 2), "out": str(out)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
