# MPI setup (mpi4py)

MPI is needed for the distributed-memory experiments (E6a distributed feature
extraction, E6b distributed hyper-parameter search). `mpi4py` is only the Python
binding - it needs an MPI **runtime** installed on the machine.

## Windows (Microsoft MPI)

1. Download **Microsoft MPI v10.1.x** from Microsoft (search "Microsoft MPI download");
   install `msmpisetup.exe` (runtime). The SDK (`msmpisdk.msi`) is only needed to compile C code.
2. Open a **new** terminal so `mpiexec` is on `PATH` (`C:\Program Files\Microsoft MPI\Bin\`).
3. In the project venv: `pip install mpi4py` (already in `requirements-hpc.txt`).
4. Verify:
   ```powershell
   mpiexec -n 4 python tools/mpi/mpi_hello.py
   python tools/system/check_environment.py      # "mpiexec -n 2 smoke test: ok"
   ```

## Linux / WSL2 / cluster (OpenMPI)

```bash
sudo apt install openmpi-bin libopenmpi-dev     # or: module load openmpi  (on a cluster)
pip install mpi4py
mpirun -n 4 python tools/mpi/mpi_hello.py
```

WSL2 is a good fallback if MS-MPI gives trouble; it also provides `gcc -fopenmp`,
`perf` and `valgrind` used in the course labs.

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
