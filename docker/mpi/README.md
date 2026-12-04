# Local MPI cluster with Docker (4 containers, shared data)

Each container is one MPI "node": its **own memory and processes**, an SSH server, and the
repo bind-mounted at `/work` (code, `data/raw`, `results` = the shared file system). The
Docker network plays the interconnect. `mpirun` on `node1` starts ranks on the other nodes
over SSH, exactly as on a real cluster.

```
 laptop (Docker Desktop, WSL2 backend)
 ├── node1  2 CPUs  sshd  /work ─┐
 ├── node2  2 CPUs  sshd  /work ─┤  same repo folder (bind mount)
 ├── node3  2 CPUs  sshd  /work ─┤
 └── node4  2 CPUs  sshd  /work ─┘
        └──── mpinet (Docker bridge network = "interconnect")
```

## Run it (PowerShell, from the repo root)

```powershell
cd docker\mpi
docker compose build                 # first time: about 5-10 min (apt + pip)
docker compose up -d                 # starts node1..node4
docker compose exec -u mpiuser node1 mpirun --hostfile docker/mpi/hostfile -np 4 --map-by node hostname
#   -> node1 node2 node3 node4   (one rank per container = it works)

# quick correctness run: 8 ranks over 4 nodes, 16 images, compare with serial
docker compose exec -u mpiuser node1 mpirun --hostfile docker/mpi/hostfile -np 8 --map-by node `
    python3 tools/mpi/mpi_extract.py --limit 16 --check

# the experiment matrix (same ranks, 1 container vs several) -> results/mpi_docker/
docker compose exec -u mpiuser -e N=64 node1 bash docker/mpi/run_experiments.sh

docker compose down                  # stop and remove the containers when done
```

Requirements: Docker Desktop for Windows (WSL2 backend), running. Give it at least 8 CPUs and
12 GB in Settings > Resources (or in `.wslconfig`), since 4 nodes x 2 CPUs = 8.

## What it shows (and what it does not)

| Configuration | Transport between ranks |
|---|---|
| `p2_1node`, ranks in one container | shared memory (OpenMPI `vader`) |
| `p2_2nodes`, `p4_4nodes`, `p8_4nodes` | TCP over the Docker network |

Same program, same rank count, different placement: the difference in `t_gather` and
`t_total` (JSON in `results/mpi_docker/`) is the measured cost of distributed memory.
Each 64-tile image is about 1.7 MB of float64 features, so 64 images = about 108 MB gathered.

Honest limits for the report:

* All containers share **one CPU** (the laptop). This demonstrates the distributed-memory
  programming model, SSH launch, hostfiles and communication cost; it cannot add cores.
  Speedup is capped by the laptop's cores and by its 15 W power budget.
* The "network" is a virtual bridge in memory: no real cable latency. It measures the TCP
  stack and copying, so real cluster interconnects would behave differently.
* Bind mounts from Windows are slower than a native Linux disk. Reading the images is a
  small part of extraction, but note it. For cleaner I/O, copy `data/raw` into a Docker
  volume first.

## Run the project pipeline on the 4 nodes (E6a)

The pipeline itself supports MPI: `-o features.distributed=mpi` splits the images of the extract
stage across the ranks (block split, `Bcast` of the list, `Gatherv` of the features to rank 0,
`Reduce` MAX/MIN for timing). Rank 0 on `node1` writes the features and runs any later stages.
Outputs go to `results/mpi_docker/`, never over the main results.

```powershell
# rank 0 gathers all features: give node1 more memory than the others
docker compose down
$env:NODE_MEM="700m"; $env:NODE1_MEM="1500m"; docker compose up -d

# extract stage on 4 nodes, 16 train + 16 test images
docker compose exec -u mpiuser node1 bash docker/mpi/run_pipeline_mpi.sh

# more images / later stages too / hybrid MPI x OpenMP (needs cpp/build.sh run inside a node first)
docker compose exec -u mpiuser -e SUBSET=32 node1 bash docker/mpi/run_pipeline_mpi.sh
docker compose exec -u mpiuser -e STAGES=extract,label,train,predict node1 bash docker/mpi/run_pipeline_mpi.sh
docker compose exec -u mpiuser node1 bash docker/mpi/run_pipeline_mpi.sh -o features.backend=cpp -o features.n_threads=1
```

The run record `results/mpi_docker/runs/<id>/run.json` has, per extract stage: `backend`
(`mpi4-serial`), `mpi_ranks`, `mpi_hosts`, `rank_seconds_max/min`, `imbalance_max_min`,
`gather_s`, `gather_mb` and `per_rank` (rank, images, seconds, host).

Same command without Docker (one machine, MS-MPI or any MPI):

```powershell
mpiexec -n 4 python -m cricket_detector extract -o features.distributed=mpi
```

## Profile a run (time, per rank, containers, hotspots)

`profile_run.ps1` (PowerShell, from `docker\mpi`, nodes up) runs the pipeline once and writes
`results/mpi_docker/profile_<run id>.md` with: end-to-end time on the host, the mpirun job time,
per-stage wall / CPU / peak memory, per-rank time / load wait / descriptor time / memory, load
imbalance, gather size and speed, per-container CPU %, memory, network and disk (`docker stats`,
sampled every second), and, with `-CProfile`, the top functions on every rank.

```powershell
powershell -ExecutionPolicy Bypass -File .\profile_run.ps1 -NP 1            # reference: 1 rank
powershell -ExecutionPolicy Bypass -File .\profile_run.ps1 -NP 4 -Baseline results/mpi_docker/runs/<NP=1 run id>/run.json
powershell -ExecutionPolicy Bypass -File .\profile_run.ps1 -NP 4 -CProfile  # where the time goes
```

With `-Baseline` the stage table adds speedup, efficiency and Karp-Flatt e. Take timings from runs
without `-CProfile` (instrumenting slows Python code). Re-print any report later with
`docker compose exec -u mpiuser node1 python3 tools/mpi/summarize_mpi_run.py --run <run.json>`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `exec /entrypoint.sh: no such file` | Script got CRLF line endings: `git add --renormalize .` (see `.gitattributes`) and rebuild |
| `mpirun` hangs at start | Interface choice: keep `--mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0` (in `run_experiments.sh`) |
| `There are not enough slots` | Use `--hostfile docker/mpi/hostfile` or add `:N` to `--host` entries |
| `Permission denied` writing results | Run `exec` without `-u mpiuser` once: `chmod -R a+w /work/results` |

The SSH key is baked into the image for passwordless login between the containers. It is for
local lab use only: never push this image to a registry.

## Consolidated report (serial vs MPI in one file)

`run_mpi_all.bat` ends by writing `results/mpi_docker/report_<mpi run id>.md` and `.pdf`:
setup, findings, the serial vs MPI table (speedup, efficiency, Karp-Flatt), a stage-time chart,
per-rank times, docker stats of both runs and, with `cprofile`, the hotspots and profiling overhead.
To build it by hand for any three runs:

    docker compose exec -u mpiuser node1 python3 tools/mpi/consolidated_report.py \
        --serial results/mpi_docker/runs/<serial id> --mpi results/mpi_docker/runs/<mpi id> \
        [--cprofile results/mpi_docker/runs/<cprofile id>]
