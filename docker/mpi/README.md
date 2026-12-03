# MPI lab in Docker Desktop: containers as nodes

Step-by-step guide (install, build, hello world, project runs, gates, measurements, troubleshooting):
**[runbook/09_mpi_docker_desktop.md](../../runbook/09_mpi_docker_desktop.md)**.

| File | Purpose |
|---|---|
| `Dockerfile` | one image for every node: Python 3.13.5, Open MPI 4.1, ssh, the locked packages, mpi4py built against Open MPI, the project and its C++ library (gcc) |
| `Dockerfile.dockerignore` | keeps `data/raw`, the Windows venv and DLL, and outputs out of the build |
| `compose.yaml` | `node1`–`node3` (4 vCPUs each), `solo` (all 12, baselines), network `mpinet` (172.28.0.0/16), volumes `raw`, `processed`, `artifacts`, `results` |
| `hostfile` | Open MPI host list: 4 slots per node |
| `.gitattributes` | LF line endings, also on Windows checkouts |

Quick start, in PowerShell from the repository folder, after the one-time steps 1–3 of the guide:

```powershell
$env:COMPOSE_FILE = "docker/mpi/compose.yaml"
docker compose up -d
docker compose exec -u mpi node1 mpirun --hostfile docker/mpi/hostfile -np 3 --map-by node python tools/mpi/hello_world.py
#   ... rank 0: 3 of 3 ranks replied, 3 host(s) [node1: 1 rank(s), node2: 1 rank(s), node3: 1 rank(s)] -> OK
docker compose stop
```

The image contains an ssh key that every container trusts. It is for this local lab only: **do not push it to a registry.**
All containers share one laptop's CPUs, so this setup tests correctness and communication cost, not speed.
