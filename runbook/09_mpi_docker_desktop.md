# Step 9: MPI on one laptop with Docker Desktop (containers as nodes)

**Status (2 Dec 2026):** the Docker files are in [`docker/mpi/`](../docker/mpi/). **Not run yet**: Docker Desktop is
not installed on laptop A. WSL 2 is ready: `wsl --status` reports default version 2, and Windows already runs its
hypervisor (`HypervisorPresent = True`). Steps 1–9 need no new project code. **Steps 10–11 need
`tools/mpi/mpi_extract.py`**, the Route 1 script of [step 8, 7.1](08_mpi_two_laptops.md), which is not written yet.

**What this gives you: correctness, learning and communication measurements, not speed.** Docker Desktop runs a small
"cluster in a box" on this laptop. Each container is a separate "node" with its own host name, processes, memory limit
and CPUs, and the containers talk over a virtual network. That is enough to practise and test the whole MPI workflow:
the hello world, launching on several hosts, host files, placing ranks, shared memory vs network, distributed
extraction, and the gates. **It cannot make the pipeline faster than one laptop**: every container shares the same 12
logical CPUs, the same 15 W and the same memory bandwidth. For a real multi-node speedup, use two laptops
([step 8](08_mpi_two_laptops.md)) or a cluster.

---

## 0. The picture

```
 Windows 11 Home (laptop A: i7-1355U, 12 logical CPUs, 16 GB)
 └─ Docker Desktop ── WSL 2 virtual machine (Linux; 12 vCPUs, 12 GB, set in .wslconfig)
     │   network "mpinet" 172.28.0.0/16: a virtual Ethernet bridge, TCP between the containers
     ├─ node1   CPUs 0-3    8 GB   sshd   rank 0 (+ workers)   volumes: raw (read-write), processed, artifacts, results
     ├─ node2   CPUs 4-7    2 GB   sshd   workers              volume:  raw (read-only)
     ├─ node3   CPUs 8-11   2 GB   sshd   workers              volume:  raw (read-only)
     └─ solo    all CPUs   11 GB          baselines + the non-MPI stages; started only when needed
```

| | Docker Desktop, one laptop (this guide) | Two laptops ([step 8](08_mpi_two_laptops.md)) |
|---|---|---|
| MPI library | **Open MPI 4.1** in Linux containers | MS-MPI on Windows |
| A "node" is | a container: own host name, processes, memory limit, CPU set | a real machine |
| Between nodes | TCP over a virtual bridge inside one VM (no Wi-Fi involved) | TCP over Wi-Fi |
| Hardware | the same 12 CPUs, 15 W and memory bandwidth, shared | doubled |
| Speedup from more nodes | none from hardware; only from running more processes (MPI_PLAN D2) | yes, that is the point |
| Starting processes on other nodes | `mpirun` logs in to each container over **ssh** | `smpd` on each laptop |
| Results vs the Windows runs | a Linux build (gcc instead of MSVC, Linux wheels): compare with the **F1 gate**; bit-identical only between Docker runs | bit-identical if step 8 Part 6 passes |
| Setup | about 1 h, one laptop, nothing to buy | 2–3 h, two laptops |

**Why Linux containers:** Windows 11 Home cannot run Windows containers (they need Pro or Enterprise). The project
already supports Linux: `cpp/build.sh` builds `libcricket_features.so`, and `cpp_backend.py` loads it.

## How to follow this guide

* **Where commands run:** every command is typed in **PowerShell, in the repository folder**
  `C:\Sushant\Repository\HPC-iitb-epgd-sem-III`. A command that starts with `docker compose exec ... node1` runs *inside*
  a container. Everything else runs on Windows.
* **Every step ends with "Pass when".** Do not go on until it passes. [Step 15](#15-troubleshooting) lists the usual
  failures and their fixes.
* **`$env:COMPOSE_FILE`** tells every `docker compose` command which file to use. Set it in **every new terminal**
  (step S below).
* Steps 1–3 are done once. Step S starts every later session.

### Checklist

| Step | What | When | Time | Pass when |
|---|---|---|---|---|
| [1](#1-install-docker-desktop-and-size-its-vm-once-30-min) | Install Docker Desktop, size its VM | once | 30 min | `Hello from Docker!`; 12 CPUs, ≈ 12 GB |
| [2](#2-build-the-image-once-and-after-every-code-change) | Build the image | once + after code changes | 10–15 min | versions print; `libcricket_features.so` exists; MPI settings come from the file |
| [3](#3-copy-the-images-into-the-raw-volume-once-1015-min) | Copy the images into a volume | once | 10–15 min | 3,249 files; the two hash lists are identical |
| [4](#4-start-the-cluster-every-session-1-min) | Start the cluster | every session | 1 min | 3 containers running; `nproc` = 4; ssh works |
| [5](#5-mpi-hello-world-every-session-5-min) | **MPI hello world** | every session | 5 min | `-> OK` in one container and across three |
| [6](#6-collectives-and-the-cost-of-communication-once-per-setup-10-min) | Collectives and the cost of communication | once per setup | 10 min | `collectives ... OK`; two ping-pong tables saved |
| [7](#7-check-the-project-inside-a-container-after-every-build-10-min) | Check the project inside a container | after every build | 10 min | `Dataset matches the manifest`, `PARITY OK`, tests pass |
| [8](#8-windows--docker-parity-once-15-min) | Windows ↔ Docker parity | once | 15 min | `identical`, or the difference written down |
| [9](#9-baseline-in-one-container-solo) | Baseline in one container (`solo`) | per size | minutes (500) to ≈ 30 min (all) | the run finishes; its outputs are in the volume |
| [10](#10-distributed-extraction-across-the-containers-needs-mpi_extractpy) | Distributed extraction | after `mpi_extract.py` exists | minutes | features identical to step 9 |
| [11](#11-the-rest-of-the-pipeline-and-the-gates) | Rest of the pipeline + gates | after 10 | minutes | `cmp` silent; quality gate PASS |
| [12](#12-measure-record-and-copy-the-results-to-windows) | Measure, record, copy out | per run | 10 min | results in `results\docker_<date>`; a row in `RESULTS_LOG.md` |
| [13](#13-stop-and-clean-up) | Stop / clean up | end of session | 2 min | – |

### Step S: start of every session (after steps 1–3)

```powershell
# 1. Start Docker Desktop and wait until it shows "Engine running".
# 2. In a new PowerShell:
cd C:\Sushant\Repository\HPC-iitb-epgd-sem-III
$env:COMPOSE_FILE = "docker/mpi/compose.yaml"
# 3. Step 4 (start the cluster) and step 5 (hello world), then the runs.
```

* **After a code change on Windows:** `docker compose build; docker compose up -d`. The rebuild gives every node the new
  code: one image means the same code everywhere, which is step 8's "exact copy" by construction.
* **Before any Windows-native timed run:** `docker compose stop`, quit Docker Desktop, then `wsl --shutdown`. The VM
  holds up to 12 GB of RAM and some CPU while it runs.

---

## 1. Install Docker Desktop and size its VM (once, 30 min)

**1.1 Virtualization.** Task Manager → Performance → CPU should show *Virtualization: Enabled*. On this laptop the
hypervisor already runs (checked 2 Dec 2026), so installing Docker Desktop does not change how Windows-native runs are
timed.

**1.2 Update WSL** (it may ask for administrator rights):

```powershell
wsl --update
```

**1.3 Give the WSL 2 VM 12 CPUs and 12 GB.** By default it gets only half the RAM (8 GB), too little for the full
augmented run: Phase B peaked at 7.3 GB in its main process, plus worker processes. The settings go in a file named
`.wslconfig` in your Windows user folder. `$env:USERPROFILE` is that folder (`C:\Users\SUSHANT` on laptop A), so the
file is `C:\Users\SUSHANT\.wslconfig`; WSL reads it only from there. There was no `.wslconfig` on 2 Dec 2026; if one
exists by now, add the three lines under its `[wsl2]` section instead of overwriting it.

```powershell
@'
[wsl2]
memory=12GB
processors=12
swap=8GB
'@ | Set-Content -Encoding ascii "$env:USERPROFILE\.wslconfig"
Get-Content "$env:USERPROFILE\.wslconfig"
```

This leaves Windows about 4 GB: close browsers and other large apps during Docker runs.

**1.4 Install.** Download **Docker Desktop for Windows (AMD64)** from docker.com. It is free for personal and educational
use. Run *Docker Desktop Installer.exe* and keep **Use WSL 2 instead of Hyper-V** ticked (on Windows 11 Home this may not
be offered: WSL 2 is the only choice). When it finishes, choose *Close and log out* (or restart) if asked.

**1.5 First start.** Start *Docker Desktop*, accept the service agreement, and skip the sign-in (an account is not
needed). Wait for **Engine running** at the bottom left. In *Settings → General*, untick *Start Docker Desktop when you
sign in*.

**1.6 Apply `.wslconfig` and check.** Open a **new** PowerShell:

```powershell
wsl --shutdown                  # restarts the VM with .wslconfig; if Docker Desktop reports its engine stopped,
                                # restart Docker Desktop and wait for "Engine running"
docker version                  # shows a "Client" and a "Server" section
docker compose version          # Docker Compose version v2.x
docker run --rm hello-world     # downloads a tiny image and prints "Hello from Docker!"
docker info --format '{{.NCPU}} CPUs, {{.MemTotal}} bytes'
```

**Pass when:** `Hello from Docker!` appears and the last line shows **12 CPUs** and about 12–13 billion bytes
(≈ 12 GB). If it shows 8 CPUs or ≈ 8 GB, `.wslconfig` was not applied: repeat 1.6.

## 2. Build the image (once, and after every code change)

### 2.1 The files

| File | What it does |
|---|---|
| [`docker/mpi/Dockerfile`](../docker/mpi/Dockerfile) | One image for every node: Python 3.13.5 (as on Windows), Open MPI 4.1, ssh, the exact package versions from `requirements-lock.txt`, `mpi4py` compiled against this Open MPI, the project installed, and the C++ library built by `cpp/build.sh` |
| [`docker/mpi/Dockerfile.dockerignore`](../docker/mpi/Dockerfile.dockerignore) | Keeps the 2.8 GB of images, the Windows venv, the Windows DLL and generated outputs out of the build |
| [`docker/mpi/compose.yaml`](../docker/mpi/compose.yaml) | The cluster: `node1`–`node3` (4 CPUs each), `solo` (all 12), the network `mpinet`, and the volumes `raw`, `processed`, `artifacts`, `results` |
| [`docker/mpi/hostfile`](../docker/mpi/hostfile) | Open MPI's host list: `node1 slots=4`, `node2 slots=4`, `node3 slots=4` |
| [`docker/mpi/.gitattributes`](../docker/mpi/.gitattributes) | Keeps LF line endings on Windows checkouts. A CRLF host file or shell script breaks inside Linux |

Settings worth knowing:

* **Open MPI's settings live in a file in the image** (`/etc/openmpi/openmpi-mca-params.conf`), because processes
  started over ssh do not see the container's environment variables:
  * `pml ob1`, `btl self,vader,tcp`: shared memory inside a container, TCP between containers;
  * `btl_tcp_if_include` and `oob_tcp_if_include = 172.28.0.0/16`: use only the compose network (this must match the
    subnet in `compose.yaml`);
  * `btl_vader_single_copy_mechanism = none`: the shared-memory transport's direct copy (CMA) is blocked inside
    containers;
  * `hwloc_base_binding_policy = none`: a rank may run several OpenMP threads; the container's CPU set keeps them on
    its own CPUs.
* **`cpuset`, not `cpus`.** `cpuset: "0-3"` pins a container to 4 vCPUs, so `nproc`, OpenMP, joblib and Python's
  `os.process_cpu_count()` all report 4. The project's relative settings (`n_threads: -2`, `n_jobs: -1`) then adapt by
  themselves. `cpus: 4` would only cap CPU time: the code would still see 12 CPUs, start 12 threads and get throttled.
  (Windows still decides which physical core runs each vCPU, so a container's CPUs are not tied to particular P- or
  E-cores.)
* **`raw` is read-only on node2 and node3.** Only rank 0 writes. It rebuilds
  `data/raw/augmented/annotations/augmented.csv` on every `--augmented` run. The shared volume works like a cluster's
  shared file system.
* **`solo`** has all 12 vCPUs and the same volumes. It runs the one-container baseline (step 9), and after the MPI
  extraction it runs the stages that are not distributed yet (label, train, predict, mark), so those do not run on
  node1's 4 CPUs. **Never run `solo` while an MPI job runs**: they would share the CPUs.
* **The ssh key is built into the image.** Every container trusts every other one, which `mpirun` needs. This is
  fine for a local lab. **Never push this image to a registry**: the key inside it opens every container built from it.
  No container port is published to Windows or the LAN.

### 2.2 Build and check

```powershell
$env:COMPOSE_FILE = "docker/mpi/compose.yaml"
docker compose build              # 10–15 min the first time; about a minute after a code change

# versions, mpi4py, the C++ library
docker compose run --rm --no-deps -u mpi node1 bash -c "python --version && mpirun --version | head -n 1 && python -c 'import mpi4py; print(mpi4py.__version__)' && ls cpp/build"

# the Open MPI settings, read from the file
docker compose run --rm --no-deps node1 bash -c "ompi_info --all | grep -E 'btl_tcp_if_include|vader_single_copy_mechanism|hwloc_base_binding_policy'"
```

Expected from the first check:

```
Python 3.13.5
mpirun (Open MPI) 4.1.4
4.1.2
libcricket_features.so
```

**Pass when:** the build ends without an error, the first check prints the four lines above, and the second shows
`current value: "172.28.0.0/16"`, `"none"` and `"none"`, each with `data source: file (/etc/openmpi/openmpi-mca-params.conf)`.

## 3. Copy the images into the `raw` volume (once, 10–15 min)

The containers read the images from a Docker volume, not from `C:\`. Reading through the Windows mount is many times
slower, and extraction reads 2.8 GB on every run.

```powershell
New-Item -ItemType Directory -Force results\system | Out-Null

# copy data\raw into the volume, give it to user "mpi", count the files
docker compose run --rm --no-deps -u root -v "${PWD}\data\raw:/src:ro" node1 `
  bash -c "cp -a /src/. data/raw/ && chown -R mpi:mpi data/raw && find data/raw -type f | wc -l && du -sh data/raw"

(Get-ChildItem data\raw -Recurse -File).Count       # the Windows count, for comparison

# hash both copies the same way and compare
.\.venv\Scripts\python.exe tools\system\hash_files.py data\raw |
  Set-Content -Encoding utf8 results\system\data_hashes_windows.txt
docker compose run --rm --no-deps -T -u mpi node1 python tools/system/hash_files.py data/raw |
  Set-Content -Encoding utf8 results\system\data_hashes_docker.txt
Compare-Object (Get-Content results\system\data_hashes_windows.txt) (Get-Content results\system\data_hashes_docker.txt)
```

**Pass when:** both counts are equal (3,249 files on 2 Dec 2026, ≈ 2.8 GB), each hash command ends with the same
`... files, ... GB` summary, and `Compare-Object` prints **nothing**.

## 4. Start the cluster (every session, 1 min)

```powershell
docker compose up -d                                   # starts node1, node2, node3
docker compose ps                                      # all three "running" (Up)
docker compose exec node2 nproc                        # 4: the CPU set works
docker compose exec -u mpi node1 ssh node2 hostname    # node2
docker compose exec -u mpi node1 ssh node3 hostname    # node3
```

The ssh lines check the **launch layer**. `mpirun` starts ranks on other nodes by logging in over ssh and starting its
helper process (`orted`) there. On Windows, `smpd` does this job (step 8, 5.1).

**Pass when:** three containers run, `nproc` prints 4, and the two ssh commands print `node2` and `node3` without asking
anything.

## 5. MPI hello world (every session, 5 min)

`tools/mpi/hello_world.py` checks one thing at a time:

1. Every rank prints `Hello world from rank r of n on <host>`: the processes started.
2. Rank 0 sends a greeting to every rank (`bcast`).
3. Every rank replies, and rank 0 collects the replies (`gather`): data travels both ways.

### 5.1 In one container (shared memory)

```powershell
docker compose exec -u mpi node1 mpirun --host node1:4 -np 4 python tools/mpi/hello_world.py
```

Expected (process ids differ; the first four lines can come in any order):

```
Hello world from rank 0 of 4 on node1 (pid 101)
Hello world from rank 1 of 4 on node1 (pid 102)
Hello world from rank 2 of 4 on node1 (pid 103)
Hello world from rank 3 of 4 on node1 (pid 104)
rank 0: 4 of 4 ranks replied, 1 host(s) [node1: 4 rank(s)] -> OK
```

### 5.2 Across the three containers (shared memory + TCP)

```powershell
# a. one rank per container: --map-by node deals the ranks out round-robin, node1, node2, node3
docker compose exec -u mpi node1 mpirun --hostfile docker/mpi/hostfile -np 3 --map-by node python tools/mpi/hello_world.py

# b. two ranks per container
docker compose exec -u mpi node1 mpirun --hostfile docker/mpi/hostfile -np 6 --map-by node python tools/mpi/hello_world.py

# c. four ranks per container, filled node by node: ranks 0-3 on node1, 4-7 on node2, 8-11 on node3
docker compose exec -u mpi node1 mpirun --hostfile docker/mpi/hostfile -np 12 --map-by slot python tools/mpi/hello_world.py
```

Expected for **a**:

```
Hello world from rank 0 of 3 on node1 (pid 120)
Hello world from rank 1 of 3 on node2 (pid 45)
Hello world from rank 2 of 3 on node3 (pid 45)
rank 0: 3 of 3 ranks replied, 3 host(s) [node1: 1 rank(s), node2: 1 rank(s), node3: 1 rank(s)] -> OK
```

**b** ends with `6 of 6 ranks replied, 3 host(s) [node1: 2 rank(s), node2: 2 rank(s), node3: 2 rank(s)] -> OK`, and
**c** with `12 of 12 ... [node1: 4 rank(s), node2: 4 rank(s), node3: 4 rank(s)] -> OK`. In **c**, compare which ranks
land on which node with **b**: that is the difference between `--map-by slot` and `--map-by node`.

How a failure tells you what to fix:

| What you see | Meaning | Fix |
|---|---|---|
| an error before any `Hello world` line from node2 or node3 (`ORTE was unable to reliably start one or more daemons`, ssh errors) | the processes on the other nodes never started | step 4 (all three running? ssh works?) |
| all `Hello world` lines, then nothing | the processes started but cannot send each other data | the MPI settings in 2.2 (`172.28.0.0/16` must match `compose.yaml`) |
| every rank says `of 1` | each rank is a separate one-process job | use `mpirun` from inside the container, as above |

**Pass when:** 5.1 and all three commands of 5.2 end with `-> OK`. Do this at the start of every session, before any
run. It takes seconds and catches a stopped container or a broken setting before a long run fails on it.

## 6. Collectives and the cost of communication (once per setup, 10 min)

```powershell
# inside one container: shared memory (vader)
docker compose exec -T -u mpi node1 mpirun --host node1:2 -np 2 python tools/mpi/mpi_hello.py |
  Set-Content -Encoding utf8 results\system\pingpong_docker_shm.txt
# between two containers: TCP over the virtual bridge
docker compose exec -T -u mpi node1 mpirun --host node1:1,node2:1 -np 2 python tools/mpi/mpi_hello.py |
  Set-Content -Encoding utf8 results\system\pingpong_docker_tcp.txt
Get-Content results\system\pingpong_docker_shm.txt, results\system\pingpong_docker_tcp.txt
```

Each file has a `collectives: ... OK` line and a ping-pong table (bytes, one-way latency in µs, bandwidth in MB/s). Run
each command three times and keep the median. Fit **T(n) = α + n / β** to each table (step 8, 5.4):

| Transport | α (latency, µs) | β (bandwidth, MB/s) |
|---|---:|---:|
| Docker, inside one container (shared memory) | | |
| Docker, between containers (TCP, virtual bridge) | | |
| Windows, MS-MPI inside laptop A (step 8, Part 3), if measured | | |
| Wi-Fi between two laptops (step 8, 5.3), if measured | | |

Expect the bridge to be clearly slower than shared memory but far faster than Wi-Fi: it is a virtual network inside one
machine, with no radio. Measure rather than assume.

**Pass when:** both files contain `collectives: ... OK` and a ping-pong table with five rows.

## 7. Check the project inside a container (after every build, 10 min)

```powershell
docker compose exec -u mpi node1 python -m cricket_detector verify-data       # ... "Dataset matches the manifest"
docker compose exec -u mpi node1 python cpp/tests/test_parity.py              # ... "PARITY OK"
docker compose exec -u mpi node1 python -m pytest -q -m "not slow"            # ... passed (1 skipped: sklearnex)
docker compose exec -u mpi node1 python -m cricket_detector info -c configs/experiments/augmented_phase_b.yaml --augmented --img 25
```

`test_parity.py` matters here: the C++ library in the image is built by **gcc**, not MSVC. `PARITY OK` means it still
matches the Python reference within the project's tolerance (rtol 1e-9; 1e-8 for Gabor).

**Pass when:** `Dataset matches the manifest`, `PARITY OK`, pytest reports no failures (one test is skipped because
`scikit-learn-intelex` is not installed), and `info` prints the resolved config without an error. If a test fails, run
the same test on Windows. If it fails there too, it is not a Docker problem.

## 8. Windows ↔ Docker parity (once, 15 min)

This decides how Docker results may be compared with Windows results. Extract the same 25 images on both sides (about
20 s of CPU each) and compare:

```powershell
# Docker, in the solo container (record_runs=false keeps this check out of the run records)
docker compose run --rm solo python -m cricket_detector extract -c configs/experiments/augmented_phase_b.yaml --augmented --img 25 `
  -o paths.processed=data/processed/parity_docker -o runtime.record_runs=false
docker compose cp node1:/work/repo/data/processed/parity_docker/augmented_25/features_train.npz results\system\features_train_docker.npz

# Windows, natively
.\.venv\Scripts\python.exe -m cricket_detector extract -c configs/experiments/augmented_phase_b.yaml --augmented --img 25 `
  -o paths.processed=data/processed/parity_windows -o runtime.record_runs=false

# compare
.\.venv\Scripts\python.exe tools\analysis\compare_features.py data\processed\parity_windows\augmented_25\features_train.npz results\system\features_train_docker.npz
```

* `identical: ... rows x ... columns`: Docker results can be compared with the Windows runs digit for digit.
* `different values: ... max abs diff ..., max rel diff ...`: likely, because of the different compiler and the Linux
  builds of NumPy and OpenCV. Then **inside Docker** every gate stays bit-identical (a Docker MPI run against a Docker
  baseline), and **against Windows** use only the F1 gate (`tools/analysis/quality_gate.py`).
* `different shape` or `different row identifiers`: not a rounding issue. Stop and investigate (step 7 first).

**Pass when:** you have one of the first two results, and you wrote down which one in `RESULTS_LOG.md`.

## 9. Baseline in one container (`solo`)

Every Docker MPI run is compared with the same pipeline in one container with all 12 vCPUs. **Before every timed
run:** plugged in, *Best performance* mode, other apps closed, nothing else running in Docker. Run step 5 first (it
takes seconds).

```powershell
$SOLO = "-o", "paths.processed=data/processed/docker_solo", "-o", "paths.artifacts=artifacts/docker_solo",
        "-o", "paths.results=results/docker_solo"
docker compose run --rm solo python -m cricket_detector run-all -c configs/experiments/augmented_phase_b.yaml --augmented --img 500 @SOLO
```

Then, if memory allows (≈ 30 min; if it ends with exit code 137 the VM ran out of memory, see step 15):

```powershell
docker compose run --rm solo python -m cricket_detector run-all -c configs/experiments/augmented_phase_b.yaml --augmented --img all @SOLO
```

The outputs land in the volumes: `data/processed/docker_solo/augmented_500/`, `results/docker_solo/augmented_500/`
(predictions, `group_03_output.csv`, evaluation, run records). The container's own `final/RESULTS.md` is thrown away
with the container, so Windows' `final/` stays clean.

**Pass when:** the run finishes without an error, and
`docker compose exec -u mpi node1 ls results/docker_solo/augmented_500` lists `group_03_output.csv`.

Compare its time with the Windows Phase B run of the same size. The difference is the cost of WSL 2 plus the Linux
builds, and it puts every later Docker number in context.

## 10. Distributed extraction across the containers (needs `mpi_extract.py`)

> **Precondition:** `tools/mpi/mpi_extract.py` exists and passes its tests. It is the Route 1 script of
> [step 8, 7.1](08_mpi_two_laptops.md): a dynamic master–worker. Rank 0 hands out batches of 8 images and collects the
> rows, and rank 0 alone writes the feature files. After writing it, rebuild the image (`docker compose build;
> docker compose up -d`).

What the script must do so that it works in containers as well as on two laptops:

* **Count CPUs with `os.process_cpu_count()`**, not `os.cpu_count()`. The first respects the container's CPU set (4);
  the second reports all 12 and would start three times too many threads. It is also correct on Windows.
* **Accept the pipeline's options** (`-c`, `--augmented`, `--img`, `-o`), so the outputs go to their own folders.
* **Pass environment variables explicitly when they matter.** Open MPI forwards only its own `OMPI_*` variables to
  other nodes, so use `mpirun -x NAME=value`.
* **Abort the whole job on any exception** (`MPI.COMM_WORLD.Abort(1)`), so no container is left waiting.

```powershell
$MPIOUT = "-o", "paths.processed=data/processed/docker_mpi", "-o", "paths.artifacts=artifacts/docker_mpi",
          "-o", "paths.results=results/docker_mpi"

# 0. hello world on the run's layout (seconds): must end with "6 of 6 ranks replied, 3 host(s) ... -> OK"
docker compose exec -u mpi node1 mpirun --hostfile docker/mpi/hostfile -np 6 --map-by node python tools/mpi/hello_world.py

# 1. extraction: rank 0 + 5 workers, two ranks per container
docker compose exec -u mpi node1 mpirun --hostfile docker/mpi/hostfile -np 6 --map-by node `
  python tools/mpi/mpi_extract.py -c configs/experiments/augmented_phase_b.yaml --augmented --img 500 @MPIOUT
```

Thread budget per rank: T = CPUs in the container // ranks in the container − 1 (for the image loader). With 2 ranks in
a 4-CPU container, that is 1 OpenMP thread + 1 loader per rank. Step 12 varies the split.

**Pass when:** the job ends without an error and `data/processed/docker_mpi/augmented_500/` holds `features_train.npz`
and `features_test.npz` (`docker compose exec -u mpi node1 ls data/processed/docker_mpi/augmented_500`).

## 11. The rest of the pipeline, and the gates

```powershell
# label, train, predict, mark on the features from step 10, in solo (all 12 vCPUs)
docker compose run --rm solo python -m cricket_detector run-all -c configs/experiments/augmented_phase_b.yaml --augmented --img 500 `
  --stages label,train,predict,mark @MPIOUT
```

Gates, all inside Docker (the same images, code and build in both runs):

```powershell
# 1. features: MPI extraction vs one-container extraction
docker compose exec -u mpi node1 python tools/analysis/compare_features.py data/processed/docker_solo/augmented_500/features_train.npz data/processed/docker_mpi/augmented_500/features_train.npz
docker compose exec -u mpi node1 python tools/analysis/compare_features.py data/processed/docker_solo/augmented_500/features_test.npz data/processed/docker_mpi/augmented_500/features_test.npz

# 2. final outputs: byte for byte, then the quality gate
docker compose exec -u mpi node1 cmp results/docker_solo/augmented_500/group_03_output.csv results/docker_mpi/augmented_500/group_03_output.csv
docker compose exec -u mpi node1 python tools/analysis/quality_gate.py --reference results/docker_solo/augmented_500 --candidate results/docker_mpi/augmented_500
```

**Pass when:** both feature checks print `identical`, `cmp` prints **nothing**, and the quality gate passes. If the
feature check fails, the distributed code has a bug: the images and the code are the same in both runs. The message
says which kind: `different row identifiers` means rows were placed in the wrong order.

**Route 2** (the whole pipeline under `mpirun`: MPI_PLAN D1, D5 and D6) works the same way once written:
`mpirun --hostfile docker/mpi/hostfile -np 6 --map-by node python -m cricket_detector run-all ...`. Rank 0 then runs the
non-distributed stages on node1's 4 CPUs, so give node1 more CPUs in `compose.yaml` for that experiment and say so in
the report.

## 12. Measure, record, and copy the results to Windows

| Run | Where | Purpose |
|---|---|---|
| W | Windows, natively (the Phase B run of the same size) | the one-laptop reference |
| S | `solo`, 12 vCPUs (step 9) | Docker's baseline; W vs S = the cost of WSL 2 and the Linux builds |
| S-MPI | `docker compose run --rm solo mpirun --host solo:6 -np 6 python tools/mpi/mpi_extract.py ...` | more processes in one container: the D2 effect without a network |
| M1 | `mpirun --host node1:2 -np 2 ...` (one container) | one container's throughput |
| M3 | step 10: node1–3, `-np 6 --map-by node` | the "cluster" on the same 12 CPUs as S |
| Grid | node1–3 with 1, 2 or 4 ranks per container | hybrid MPI × OpenMP: ranks × threads ≈ 4 per container |

Report for each extraction run:

* **Throughput** (images/s), and **images per rank and per container**.
* **Efficiency against S**, E = throughput(M3) / throughput(S). Both use the same 12 CPUs, so E > 1 means the
  multi-process structure beats one process, and E < 1 is the price of distribution: communication, rank 0's serial
  work, idle ranks at the end.
* **Communication:** the bytes received from each container, rank 0's receive time, and the α–β prediction from step 6.
  Workers send about 0.84 MB per image, so ≈ 2 GB crosses the bridge for the full set.
* **The tail:** the time from the first worker finishing to the last.
* **The environment** (the commit is not recorded inside Docker, because `.git` is not in the image):

```powershell
git rev-parse --short HEAD                                   # the commit the image was built from
docker version --format '{{.Server.Version}}'
docker image inspect cricket-mpi:1 --format '{{.Id}}'
docker compose exec node1 mpirun --version
Get-Content "$env:USERPROFILE\.wslconfig"
```

Copy everything to Windows, into a new dated folder:

```powershell
$dest = "results\docker_$(Get-Date -Format yyyyMMdd-HHmm)"
docker compose cp node1:/work/repo/results $dest
Get-ChildItem $dest
```

Write the results in `RESULTS_LOG.md` as **Docker (WSL 2)** runs, with the environment lines above. Keep them out of the
Windows speedup chain in `final/PERFORMANCE_REPORT.md`: they run on different builds, in a VM.

**Pass when:** the dated folder holds `docker_solo` (and `docker_mpi`), and `RESULTS_LOG.md` has the row.

## 13. Stop and clean up

```powershell
# end of a session: stop the containers, keep everything
docker compose stop
# or remove the containers and the network; the volumes (images, features, results) and the image stay
docker compose down

# free the VM's memory before Windows-native timed runs; then quit Docker Desktop
wsl --shutdown
```

When the experiment is over (copy the results out first, step 12):

```powershell
docker compose down -v            # also deletes the volumes: the copy of the images, features, results
docker image rm cricket-mpi:1     # the image (about 1.5–2 GB)
docker builder prune              # the build cache
```

Docker Desktop's virtual disk does not shrink by itself after deleting. Its *Troubleshoot* page has a clean-up option
for that.

## 14. What to expect (estimates, to test)

* **S vs W:** close, but not equal. Compute-bound code usually loses little in a WSL 2 VM, but the C++ library is built
  by gcc instead of MSVC, and NumPy, OpenBLAS and OpenCV are Linux builds. Measure before drawing conclusions.
* **M3 vs S (extraction):** about equal, perhaps somewhat faster. The CPUs are the same. Six processes can still beat
  one if the single process is held back by its serial part (decoding, Python): the D2 effect. The ≈ 2 GB of rows
  crossing the bridge should cost seconds, overlapped with computing.
* **Whole run:** about S, because training, inference and marking run in `solo` as before.
* **The story for the presentation:** "On one laptop, more nodes cannot add hardware. Docker shows that the
  distributed version is correct (bit-identical) and what it costs (E, α, β). The same code and the same image give a
  real speedup on two laptops (step 8) or a cluster."

## 15. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `docker: The term 'docker' is not recognized` | terminal opened before the install | open a new PowerShell |
| `error during connect ... dockerDesktopLinuxEngine` | Docker Desktop is not running | start it and wait for *Engine running* |
| `You are not allowed to use Docker, you must be in the "docker-users" group` | another Windows user installed it | admin PowerShell: `net localgroup docker-users <your user> /add`, then sign out and in |
| `no configuration file provided: not found` | `$env:COMPOSE_FILE` not set, or the wrong folder | step S |
| `docker info` shows 8 CPUs or ≈ 8 GB | `.wslconfig` not applied | step 1.6 (`wsl --shutdown`, restart Docker Desktop) |
| `Requested CPUs are not available` when starting the containers | the VM has fewer than 12 vCPUs | `processors=12` in `.wslconfig` (step 1.3), or change the `cpuset` lines |
| `Pool overlaps with other one on this address space` | another Docker network uses 172.28.0.0/16 | change the subnet in `compose.yaml` **and** both `*_if_include` lines in the Dockerfile, then rebuild |
| the build fails at `pip install` for one package | no Linux wheel for that exact version | install that package from its range in `requirements.txt` instead, and record `pip freeze` from the image |
| `Permission denied` under `data/raw/augmented/annotations` | the volume's files belong to root | repeat the copy command of step 3 (it ends with `chown`) |
| `mpirun has detected an attempt to run as root` | `docker compose exec` without `-u mpi` | add `-u mpi` |
| `There are not enough slots available` | more ranks than slots | the host file's `slots`, `--host node1:4`, or `--oversubscribe` (tests only) |
| `ORTE was unable to reliably start one or more daemons`, `ssh: Could not resolve hostname` | a node is not running, or ssh fails | `docker compose ps`; the ssh checks of step 4; `docker compose logs node2` (sshd logs each login) |
| `Hello world` lines, then a hang | Open MPI uses the wrong network interface | step 2.2's `ompi_info` check; `docker compose exec node1 ip -4 addr` must show a `172.28.x.x` address |
| `Read -1, expected ..., errno = 1` | the shared-memory direct copy is blocked | `btl_vader_single_copy_mechanism = none` (in the image; rebuild if changed) |
| bus error, or shared-memory errors with many ranks | `/dev/shm` too small | `shm_size` in `compose.yaml` |
| exit code 137, `Killed` | out of memory (`mem_limit` or the VM) | raise `mem_limit` or `memory=` in `.wslconfig`; use `--img 500` |
| `hwloc` warnings at start-up | the VM hides some topology details | harmless if the job ends with `-> OK` |
| a run is much slower than expected | threads sized from `os.cpu_count()` (12) in a 4-CPU container, or images read through `C:\` | `os.process_cpu_count()`; read from the volume (step 3) |
| anything else | – | open a shell in a container and look: `docker compose exec -u mpi node1 bash` (leave it with `exit`) |

## 16. Docker across two laptops? Not with Docker Desktop

Docker Desktop's containers live inside a VM, behind network address translation. MPI opens connections on changing
ports in both directions, so containers on two laptops would need host networking or an overlay network (Docker Swarm).
Docker Desktop on Windows is not built for that. For two laptops, use [step 8](08_mpi_two_laptops.md) natively with
MS-MPI.

The image is still useful beyond this laptop. It runs unchanged on any Linux machine with Docker, and on clusters,
where containers usually run through Apptainer (formerly Singularity) with the cluster's own MPI.

## Course concepts in this guide

| Concept | Where |
|---|---|
| Distributed memory: separate hosts, separate address spaces, explicit messages | node1–node3; step 5 |
| How `mpirun` starts processes on other nodes (ssh + `orted`) | step 4 |
| Host file, slots, placing ranks (`--map-by node` vs `slot`) | step 5.2 |
| Process binding and hybrid MPI × OpenMP (`--bind-to none`, threads per rank) | 2.1, step 10, step 12 grid |
| Shared memory inside a node vs the network between nodes (vader vs TCP) | step 6 |
| The latency–bandwidth model T(n) = α + n / β | step 6, step 12 |
| Partitioning resources (cgroups: CPU set, memory limit) | 2.1 |
| Strong scaling and efficiency on fixed hardware | steps 12 and 14 |
| A reproducible software stack: one image on every node | step 2, step 16 |
