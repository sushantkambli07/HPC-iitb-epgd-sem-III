# Step 1: Set up the environment

**Time:** about 10 minutes (mostly downloads). **Done when:** `check_environment.py` reports `0 FAIL`.

## 1.1 Prerequisites

| Need | Requirement | Why |
|---|---|---|
| OS | Windows 10/11 (primary), Linux, WSL2, macOS | Windows is the tested platform; WSL2/Linux is needed later for multi-node MPI (stretch goal S3) |
| Python | **3.11 to 3.13** (3.13.5 tested) | Python 3.14 is not supported by the pinned scientific stack. Check with `py -0` on Windows |
| Git | any recent version | |
| RAM | 8 GB minimum, **16 GB recommended** | The full run peaks at about 3.2 GB in one process. Keep about 5 GB free while it runs |
| Disk | **about 4 GB free** | Images 174 MB, feature CSVs about 2.9 GB, results about 60 MB |
| Optional | Microsoft MPI (Windows) or OpenMPI (Linux) | Only for the MPI experiments E6a/E6b ([tools/mpi/README.md](../tools/mpi/README.md)) |

## 1.2 Get the code

```powershell
git clone https://github.com/sushantkambli07/HPC-iitb-epgd-sem-III.git
cd HPC-iitb-epgd-sem-III
git checkout sushant          # or the branch your team works on
```

Already cloned? Just `git pull` on your branch.

## 1.3 Create the virtual environment

Use the **locked** install so that every team member has exactly the tested versions. Benchmark numbers
are only comparable when the software is identical.

**Windows PowerShell:**

```powershell
Set-ExecutionPolicy -Scope Process Bypass       # only if PowerShell refuses to run .ps1 files
.\scripts\setup_env.ps1 -Locked                 # creates .venv with Python 3.13 + package + dev + HPC tools
.\.venv\Scripts\Activate.ps1
```

Other options: `-Python 3.12` picks a different interpreter, `-NoHpc` skips the profilers and mpi4py.

**Linux / WSL / macOS / cluster login node:**

```bash
scripts/setup_env.sh python3.13 --locked
source .venv/bin/activate
```

**Manual alternative (any OS):**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

What gets installed:

| File | Contents |
|---|---|
| `pyproject.toml` | The `cricket-detector` package and its runtime dependencies (`pip install -e .`) |
| `requirements-lock.txt` | Exact versions of everything (runtime + dev + HPC tools), tested 21 Nov 2026 |
| `requirements-hpc.txt` | Profilers and MPI binding: `py-spy`, `line_profiler`, `snakeviz`, `mpi4py` |

## 1.4 Activate the environment in each new terminal

| Shell | Command |
|---|---|
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| cmd.exe | `.venv\Scripts\activate.bat` |
| Linux / WSL | `source .venv/bin/activate` |
| Git Bash (Windows) | `source .venv/Scripts/activate`. If that breaks basic commands (`uname: command not found`), skip activation and call `.venv/Scripts/python.exe` directly |

Every command in this runbook assumes the venv is active and the terminal is in the **repository root**.
If you prefer not to activate, replace `python` with `.\.venv\Scripts\python.exe` and
`cricket-detector` with `.\.venv\Scripts\python.exe -m cricket_detector`.

## 1.5 Verify

```powershell
cricket-detector --version                      # cricket-detector 1.0.0
python tools/system/check_environment.py
```

Expected on a machine without MPI (this is fine until the MPI experiments):

```
[PASS] Python                                       3.13.5
[PASS] package numpy                                2.5.5
...
[PASS] dataset vs manifest                          data freeze intact
[PASS] py-spy                                       ...\.venv\Scripts\py-spy.EXE
[WARN] MPI launcher                                 mpiexec not found - see tools/mpi/README.md
[WARN] mpi4py                                       RuntimeError: cannot load MPI library ... (install MS-MPI)

23 checks, 0 FAIL, 2 WARN
```

`dataset vs manifest` only passes after step 2. On a fresh clone it FAILs until the images are in place.

## 1.6 Optional: MPI runtime (needed only for E6a / E6b)

Windows: install **Microsoft MPI v10.1.x** (`msmpisetup.exe`), open a new terminal, then:

```powershell
mpiexec -n 4 python tools/mpi/hello_world.py     # first: 4 greetings, then "4 of 4 ranks replied ... -> OK"
mpiexec -n 4 python tools/mpi/mpi_hello.py
python tools/system/check_environment.py        # MPI lines should now PASS
```

Linux/WSL: `sudo apt install openmpi-bin libopenmpi-dev`, then `mpirun -n 4 python tools/mpi/hello_world.py` and
`mpirun -n 4 python tools/mpi/mpi_hello.py`.
Details and common problems: [tools/mpi/README.md](../tools/mpi/README.md).

---
Next: [Step 2: Prepare and verify the data](02_prepare_and_verify_data.md)
