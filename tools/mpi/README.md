# MPI setup (mpi4py)

MPI is needed for the distributed-memory experiments (E6a distributed feature
extraction, E6b distributed hyper-parameter search). `mpi4py` is only the Python
binding - it needs an MPI **runtime** installed on the machine.

| Script | Run it | What it checks |
|---|---|---|
| `hello_world.py` | **first**, on one laptop, then across two | every rank says hello (rank, size, host); one `bcast` and one `gather` prove the ranks can talk |
| `mpi_hello.py` | after the hello world | the collectives the MPI code uses, then a ping-pong table (latency and bandwidth) |

## Windows (Microsoft MPI)

1. Download **Microsoft MPI v10.1.x** from Microsoft (search "Microsoft MPI download");
   install `msmpisetup.exe` (runtime). The SDK (`msmpisdk.msi`) is only needed to compile C code.
2. Open a **new** terminal so `mpiexec` is on `PATH` (`C:\Program Files\Microsoft MPI\Bin\`).
3. In the project venv: `pip install mpi4py` (already in `requirements-hpc.txt`).
4. Verify:
   ```powershell
   mpiexec -n 4 python tools/mpi/hello_world.py    # 4 "Hello world" lines, then "4 of 4 ranks replied ... -> OK"
   mpiexec -n 4 python tools/mpi/mpi_hello.py
   python tools/system/check_environment.py      # "mpiexec -n 2 smoke test: ok"
   ```

## Linux / WSL2 / cluster (OpenMPI)

```bash
sudo apt install openmpi-bin libopenmpi-dev     # or: module load openmpi  (on a cluster)
pip install mpi4py
mpirun -n 4 python tools/mpi/hello_world.py
mpirun -n 4 python tools/mpi/mpi_hello.py
```

WSL2 is a good fallback if MS-MPI gives trouble; it also provides `gcc -fopenmp`,
`perf` and `valgrind` used in the course labs.

**Docker Desktop (several "nodes" on one laptop):** Linux containers with Open MPI, launched over ssh from a host file.
Image, compose file, hello world and the project steps: [runbook/09_mpi_docker_desktop.md](../../runbook/09_mpi_docker_desktop.md).

## Two laptops (multi-node, Windows + MS-MPI)

Full guide: [runbook/08_mpi_two_laptops.md](../../runbook/08_mpi_two_laptops.md). Plan and design: [runbook/MPI_PLAN.md](../../runbook/MPI_PLAN.md).

1. Make the second laptop an exact copy of the first. Same local user name and password, the repository at the same path,
   the same commit, the same package versions (`pip freeze`), the same `cpp\build\cricket_features.dll`, and the same
   `data\raw` (compare SHA-256 lists).
2. Install the same MS-MPI runtime on both.
3. Connect them on the same network, marked **Private**. Add firewall rules for `smpd.exe`, `mpiexec.exe`, the venv's
   `python.exe` and the base interpreter (`sys._base_executable`).
4. Run `smpd -d` on both, then on the head laptop the hello world first (it must end with `2 host(s) ... -> OK`):
   ```powershell
   mpiexec -hosts 2 LAPTOP-A 1 LAPTOP-B 1 -wdir <repo> -genv MPICH_NETMASK <subnet>/<mask> -lines -timeout 60 <repo>\.venv\Scripts\python.exe tools\mpi\hello_world.py
   ```
   If the `Hello world` lines appear and the job then hangs, the firewall or the network adapter blocks MPI traffic
   (guide 4.4–4.5). Once it passes, the check and the network numbers:
   ```powershell
   mpiexec -hosts 2 LAPTOP-A 1 LAPTOP-B 1 -wdir <repo> -genv MPICH_NETMASK <subnet>/<mask> -genv MSMPI_CONNECTIVITY_TABLE 1 -lines -timeout 120 <repo>\.venv\Scripts\python.exe tools\mpi\mpi_hello.py
   ```
5. Before every application run, repeat the hello world on that run's layout (a few seconds).
6. Afterwards, close `smpd` and remove the firewall rules.

**Network without an Ethernet port.** The reference laptop has no Ethernet port and no USB4 / Thunderbolt
([final/HARDWARE.md 3.11](../../final/HARDWARE.md#311-network-wi-fi-only-for-mpi-across-two-laptops)). Options, in order:

| Option | Laptop-to-laptop speed | Use |
|---|---|---|
| Both laptops on the same **5 GHz Wi-Fi** router | ≈ 20–50 MB/s (traffic crosses the air twice); ≈ 1–5 ms latency | the default: enough for this pipeline's few, large messages |
| USB 3.0 → gigabit Ethernet adapter + cable | ≈ 100–110 MB/s, < 1 ms | if the Wi-Fi timings are too noisy to present |
| Windows Mobile hotspot on one laptop | slower than a router | no router available; subnet `192.168.137.0/255.255.255.0` |
| Phone hotspot | ≈ 5–30 MB/s | only if `ping` works between the laptops (some phones isolate clients) |
| USB-C / USB4 cable between the laptops | – | not possible: needs USB4 or Thunderbolt on **both** laptops |

Two rules that apply only across machines: images, code and DLL are read from **each laptop's own disk** (only results
cross the network), and **never subtract `MPI.Wtime()` values from two laptops**. Their clocks are not synchronised, so
use durations measured inside one rank.

## Common problems

| Symptom | Cause / fix |
|---|---|
| `ImportError: DLL load failed ... msmpi.dll` | MS-MPI runtime not installed, or terminal opened before install |
| `mpiexec` hangs on Windows | Firewall prompt hidden behind windows - allow `mpiexec`/`smpd`; or use `-localonly` style single-host runs |
| Every rank prints `size=1` | `mpiexec` from a *different* MPI than mpi4py was built against (e.g. Anaconda's) - use the one matching mpi4py |
| Slower with more ranks | Expected beyond physical cores; also set `OMP_NUM_THREADS=1` so ranks x threads <= cores |

## Rules for the planned MPI code

* Launch with `mpiexec -n P python -m cricket_detector ...` - never start MPI inside a notebook.
* One BLAS/OpenCV thread per rank: `OMP_NUM_THREADS=1` (hybrid MPI x threads <= cores).
* Measure the parallel time as `reduce(elapsed, MAX)`; load imbalance as `t_max / t_min`.
* Prefer uppercase buffer methods (`Gather`, `Bcast`) for NumPy arrays (no pickling) and
  compare against lowercase pickle-based ones - that difference is itself a finding.
