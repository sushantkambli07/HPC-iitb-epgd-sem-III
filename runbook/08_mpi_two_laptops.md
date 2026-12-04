# Step 8: MPI across two laptops

**Status (2 Dec 2026): guide only.** Parts 1–6 set up and test a two-laptop MPI "cluster", starting with an MPI hello
world (5.2). They need no project code and can be done today. Part 7 is the code. **The project has no MPI code path yet**, so the runs in Parts 8–9 come after
Part 7. The design behind it is [MPI_PLAN.md](MPI_PLAN.md); this guide is its item D10, brought forward.

**Assumptions** (change the guide where yours differ):

* both laptops run **Windows 10/11 x64**. If laptop B does not, see [Part 12](#12-if-laptop-b-is-not-windows);
* **laptop A** is this i7-1355U (12 logical CPUs). It is the **head node**: it holds rank 0, which writes every file;
* **laptop B** is the **worker node**. If it is the team's Ryzen 5 3500U (4 cores / 8 threads, named in
  `configs/experiments/optimised.yaml`), it is about half as fast as A. The guide handles unequal laptops.

Names used below: `LAPTOP-A`, `LAPTOP-B`, IPs `192.168.1.10` and `192.168.1.20`. Replace them with yours.

---

## 0. The picture: what runs where, and what crosses the network

```
        LAPTOP-A (head)                                   LAPTOP-B (worker)
 +--------------------------------+   LAN / Wi-Fi   +--------------------------------+
 | smpd -d                        |<--------------->| smpd -d                        |
 | rank 0: lists images, collects,|                 | ranks 5..7: extract images,    |
 |         writes all files       |                 |   train tasks, predict tiles   |
 | ranks 1..4: extract, train,    |                 | own copy of code, venv, data,  |
 |   predict (T threads each)     |                 |   C++ DLL at the SAME paths     |
 +--------------------------------+                 +--------------------------------+
```

| Stage | What B does | What crosses the network | Size |
|---|---|---|---|
| Extraction (embarrassingly parallel) | extracts its share of the 2,858 images from **its own copy** of the images | B's feature rows → rank 0 (float32, 0.84 MB per image) | ≈ 1 GB if B does ⅓–½ of the images |
| Label, RFE, SMOTE, scaling, PCA | waits (parked, no CPU) | – | – |
| Training (12 tasks: 2 × (5 folds + final fit)) | runs some of the tasks | rank 0 → B: `X_train` (50,870 × 118) once; B → rank 0: scores, out-of-fold decisions, a fitted model only if it wins | 24–48 MB + a few MB |
| Inference | predicts the tiles **it extracted** (owner computes) | rank 0 → B: the model bundle; B → rank 0: labels + probabilities | tens of MB + ≈ 2–3 MB |

The images never cross the network during a run: each laptop reads its own copy. Only results cross. That is why both
laptops need identical code, packages, DLL and data (Part 2).

**Why two laptops help when two ranks on one laptop do not:** a second laptop doubles the **15 W power budget, the memory
bandwidth and the cores**. MPI ranks on one laptop share all three. In training, each laptop then runs 6 tasks instead of
12, so the slowest SVC fold (851.8 s under 12-way contention) should get shorter. That is the measurement this setup exists for.

## 1. Fill in the layout (10 min)

Run on **each** laptop (PowerShell, from the repository folder on A; on B after Part 2):

```powershell
hostname
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
(Get-CimInstance Win32_OperatingSystem).Caption
whoami
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike "169.254*" -and $_.IPAddress -ne "127.0.0.1" } | Select-Object InterfaceAlias, IPAddress, PrefixLength
```

| | LAPTOP-A | LAPTOP-B |
|---|---|---|
| Host name | | |
| CPU, cores / logical CPUs | i7-1355U, 10 / 12 | |
| RAM | 16 GB | |
| Windows edition | 11 Home | |
| User name (`whoami`) | | |
| LAN IP / adapter | | |
| **MPI ranks** (≤ logical CPUs, see below) | 5 (rank 0 + 4 workers) | ⌊logical CPUs / 2⌋, e.g. 4 on an 8-thread CPU |

**Rank counts:** each worker rank runs T OpenMP threads + 1 image loader. Per laptop, ranks × (T + 1) ≈ its logical CPUs.
On A: 4 workers × (2 + 1) = 12, plus rank 0, which mostly sleeps. On an 8-thread B: 4 × (1 + 1) = 8. Part 9 sweeps this.

Also record B in the project's hardware notes: `.\.venv\Scripts\python.exe tools/system/collect_system_info.py` on B (after Part 2),
and add a section for B to `final/HARDWARE.md`.

## 2. Make laptop B an exact copy of laptop A (1–2 h, mostly copying)

Every rank must run **the same code, the same package versions, the same C++ binary and the same images**. Otherwise the
two laptops compute different features, and the results are no longer bit-identical.

### 2.1 User account

* Use a **local** Windows account with the **same user name and password on both laptops**. In a workgroup (no domain),
  Windows has no shared accounts, and matching local accounts is the usual way for one machine to be accepted by the other.
* If B has only a Microsoft-account login, create a local account (Settings → Accounts → Other users → Add account →
  "I don't have this person's sign-in information" → "Add a user without a Microsoft account"), make it an administrator,
  and sign in with it for all the steps below.

### 2.2 The same paths

Put the repository at **the same absolute path** on both: `C:\Sushant\Repository\HPC-iitb-epgd-sem-III`.
`mpiexec` starts the same command line on both laptops, so the venv's `python.exe`, `-wdir` and the config paths must exist
on B exactly as on A.

### 2.3 The same code

Laptop A has uncommitted work that Phase B needs (for example `src/cricket_detector/modeling/calibration.py` is untracked).
Commit it, then push the branch (your decision; the commands are only an example):

```powershell
# on A
git status
git add -A; git commit -m "Phase B and MPI plan"   # review what is added first
git push origin sushant
git rev-parse --short HEAD                          # note the commit
```

```powershell
# on B
git clone https://github.com/sushantkambli07/HPC-iitb-epgd-sem-III.git C:\Sushant\Repository\HPC-iitb-epgd-sem-III
cd C:\Sushant\Repository\HPC-iitb-epgd-sem-III
git checkout sushant
git rev-parse --short HEAD                          # must equal A's
```

If you would rather not commit yet, copy the source tree with `robocopy` from a USB drive instead, excluding `.venv`,
`data\processed`, `results` and `artifacts`.

### 2.4 The same Python and packages

1. On B, install **Python 3.13.5** (the version A's venv was built from; see `.venv\pyvenv.cfg`), 64-bit.
2. Export A's exact package versions:
   ```powershell
   # on A
   .\.venv\Scripts\python.exe -m pip freeze --exclude-editable > results\system\freeze_LAPTOP-A.txt
   ```
3. Copy that file to B, then:
   ```powershell
   # on B, in the repository folder
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r results\system\freeze_LAPTOP-A.txt
   .\.venv\Scripts\python.exe -m pip install -e . --no-deps
   .\.venv\Scripts\python.exe -m pip freeze --exclude-editable > results\system\freeze_LAPTOP-B.txt
   ```
4. Compare the two files. `Compare-Object (Get-Content freeze_LAPTOP-A.txt) (Get-Content freeze_LAPTOP-B.txt)` should print nothing.
   The list includes `mpi4py==4.1.2`.

Always call `.venv\Scripts\python.exe` directly. Do not activate the venv in Git Bash: activation breaks `PATH` there.

### 2.5 The same C++ binary

Do **not** rebuild the library on B. A different compiler or version can round differently. Copy A's two files:

```
cpp\build\cricket_features.dll
cpp\build\vcomp140.dll          (the MSVC OpenMP runtime)
```

### 2.6 The same images

`data\raw` is about 2.8 GB (2.6 GB augmented + 175 MB originals) and is not in Git. Copy it to B with a USB drive or a
temporary read-only share. Then hash both copies and compare:

```powershell
# on each laptop, in the repository folder (reads 2.8 GB; under a minute on an SSD)
$root = (Resolve-Path data\raw).Path
Get-ChildItem data\raw -Recurse -File | Sort-Object FullName |
  ForEach-Object { "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash, $_.FullName.Substring($root.Length + 1) } |
  Set-Content -Encoding utf8 "results\system\data_hashes_$env:COMPUTERNAME.txt"
```

Copy B's file to A and run `Compare-Object (Get-Content results\system\data_hashes_LAPTOP-A.txt) (Get-Content data_hashes_LAPTOP-B.txt)`.
No output means the data is identical. Also run `.\.venv\Scripts\python.exe -m cricket_detector verify-data` on B: it checks
the original images against `data/manifest.json`.

### 2.7 Check that B works on its own

```powershell
# on B
.\.venv\Scripts\python.exe -m cricket_detector info -c configs/experiments/augmented_phase_b.yaml --augmented --img 25
.\.venv\Scripts\python.exe -m pytest -q -m "not slow"
```

## 3. Install Microsoft MPI on both laptops (15 min)

1. Download **Microsoft MPI v10.1.x** and run **`msmpisetup.exe`** (the runtime) on **both** laptops, the same version on each.
   The SDK (`msmpisdk.msi`) is only for compiling C code.
2. Open a **new** terminal so that `mpiexec` and `smpd` are on `PATH` (`C:\Program Files\Microsoft MPI\Bin\`).
3. Test each laptop on its own, simplest program first:
   ```powershell
   mpiexec -n 4 .\.venv\Scripts\python.exe tools\mpi\hello_world.py    # 4 "Hello world" lines, then "4 of 4 ranks replied ... -> OK"
   mpiexec -n 4 .\.venv\Scripts\python.exe tools\mpi\mpi_hello.py      # collectives, then the ping-pong table
   .\.venv\Scripts\python.exe tools\system\check_environment.py      # "mpiexec -n 2 smoke test: ok"
   ```
   Keep A's ping-pong table. These are the **shared-memory** numbers that Part 5 compares with the network.

## 4. Network (30 min)

### 4.1 Connect the laptops

**Laptop A (checked 2 Dec 2026) has no Ethernet port and no USB4 / Thunderbolt controller**, only a USB 3.x host
controller. Its Wi-Fi is a Realtek RTL8852BE (Wi-Fi 6), connected to the home router's 5 GHz network at 866.7 Mb/s link
rate with 100 % signal. In order of preference:

| Option | Realistic laptop-to-laptop speed | Latency | Notes |
|---|---|---|---|
| **1. Both laptops on the same 5 GHz Wi-Fi of the home router** (recommended; nothing to buy) | ≈ 20–50 MB/s. The link rate is 866 Mb/s, but traffic between two Wi-Fi clients crosses the air twice (A → router → B) | ≈ 1–5 ms, with spikes | enough for this workload (4.6); both laptops on the **5 GHz** network, close to the router |
| 2. A **USB 3.0 → gigabit Ethernet adapter** per laptop without a port (Realtek RTL8153-type adapters work without a driver install), plus one Ethernet cable: both into router LAN ports, or laptop to laptop with static IPs (e.g. `10.0.0.1` / `10.0.0.2`, mask `255.255.255.0`) | ≈ 100–110 MB/s, steady | < 1 ms | worth it only if the Wi-Fi numbers are too noisy to present. Plug it into a USB 3 port; a USB 2 port caps it at ≈ 35 MB/s |
| 3. **Windows Mobile hotspot** on one laptop (Settings → Network & internet → Mobile hotspot); the other laptop joins it | slower than the router: one Wi-Fi card serves both sides | ≈ 2–10 ms | for when no router is around, e.g. at college. The host gets `192.168.137.1`, so `MPICH_NETMASK` becomes `192.168.137.0/255.255.255.0`. Set the hotspot adapter's profile to Private (4.2). A's driver reports *Hosted network supported: No*; the Mobile hotspot uses a different mechanism, so just try it |
| 4. **Phone hotspot** | ≈ 5–30 MB/s | ≈ 5–20 ms | some phones let connected devices reach each other, some do not: test with `ping` (4.4). Campus and guest networks usually block this ("client isolation") |
| ✗ USB4 / Thunderbolt cable between the laptops | – | – | Windows can network two USB4 PCs over a cable, but **both** need USB4 or Thunderbolt, and laptop A has neither. A plain USB-C cable between two laptops does not create a network |

### 4.2 Mark the network Private (admin PowerShell, both laptops)

```powershell
Get-NetConnectionProfile                                             # find InterfaceAlias, e.g. "Wi-Fi" or "Ethernet"
Set-NetConnectionProfile -InterfaceAlias "Wi-Fi" -NetworkCategory Private
```

The firewall rules below apply to the Private profile only, so they never open anything on public networks.

### 4.3 Fixed addresses and names

* Give each laptop a fixed IP: a DHCP reservation on the router, or static IPs for a direct cable.
* Add both names to `C:\Windows\System32\drivers\etc\hosts` on **both** laptops (Notepad as administrator):
  ```
  192.168.1.10   LAPTOP-A
  192.168.1.20   LAPTOP-B
  ```

### 4.4 Firewall rules (admin PowerShell, both laptops)

MPI processes open TCP connections to each other on changing ports, so allow the **programs**, not single ports. A venv's
`python.exe` on Windows is a small launcher that starts the base interpreter, and the base interpreter is the process that
opens the sockets. So allow both:

```powershell
$REPO   = "C:\Sushant\Repository\HPC-iitb-epgd-sem-III"
$MPIBIN = "C:\Program Files\Microsoft MPI\Bin"
$BASEPY = & "$REPO\.venv\Scripts\python.exe" -c "import sys; print(sys._base_executable)"
foreach ($exe in "$MPIBIN\smpd.exe", "$MPIBIN\mpiexec.exe", "$REPO\.venv\Scripts\python.exe", $BASEPY) {
    New-NetFirewallRule -DisplayName "MPI cluster - $exe" -Direction Inbound -Program $exe -Action Allow -Profile Private
}
New-NetFirewallRule -DisplayName "MPI cluster - ping" -Direction Inbound -Protocol ICMPv4 -IcmpType 8 -Action Allow -Profile Private
```

Then `ping LAPTOP-B` from A and `ping LAPTOP-A` from B. Part 11 removes these rules.

### 4.5 Pin MPI to the LAN adapter

Laptops have extra virtual adapters (Docker Desktop, WSL / Hyper-V `vEthernet`, VPNs, Bluetooth). MS-MPI may try one of
them, and the job then hangs in `MPI_Init`. Disconnect any VPN, and pass the LAN subnet to every run:

```powershell
-genv MPICH_NETMASK 192.168.1.0/255.255.255.0
```

`MPICH_NETMASK` limits MS-MPI's socket traffic to that subnet. (If you have to open ports instead of programs,
`-genv MPICH_PORT_RANGE 50000,50100` limits the ports MPI uses.)

### 4.6 Running over Wi-Fi

**Why Wi-Fi is enough here.** The work is coarse-grained: a few large messages, each behind seconds of computing.

| Traffic in one full run | Size | At 20–50 MB/s | Computing it overlaps with |
|---|---|---|---|
| B's feature rows (if B extracts ⅓–½ of the 2,858 images) | ≈ 0.8–1.2 GB in ≈ 6.7 MB batches | ≈ 16–60 s, spread over the whole stage | ≈ 200–270 s of extraction |
| `X_train` to B (Route 2) | 24–48 MB, once | ≈ 0.5–2.5 s | training of ≈ 550–700 s |
| Labels + probabilities from B (Route 2) | ≈ 2–3 MB | < 0.2 s | inference |
| Messages in total (Route 1, batches of 8 images) | ≈ 360 round trips × 1–5 ms latency | ≈ 0.4–2 s | – |

So Wi-Fi should cost a few percent of a ≈ 1,100–1,500 s run. **Latency barely matters**, because there are so few messages.
That point is worth a slide: shared memory has microsecond latency, Wi-Fi has milliseconds, and this workload is still
almost unaffected because its compute-to-communication ratio is high.

**Settings for stable numbers:**

* **Both laptops on the 5 GHz network.** Check with `netsh wlan show interfaces`: look for `Band : 5 GHz` and the receive
  and transmit rates. If B supports only 2.4 GHz, expect ≈ 5–15 MB/s. Then the feature transfer (≈ 1 GB / 10 MB/s ≈
  100 s) is no longer hidden; use bigger batches and overlap (below), and say so in the report.
* **Wi-Fi power saving off while running.** Use *Best performance* mode, and in Control Panel → Power Options → Change
  advanced settings, set *Wireless Adapter Settings → Power Saving Mode* to *Maximum Performance* (on battery and plugged in).
* **Keep the network quiet:** pause OneDrive and Windows Update, no streaming or downloads on either laptop or on the network.
* **Give each laptop a fixed IP** with a DHCP reservation in the router (by MAC address), so the `hosts` entries (4.3) stay valid.
* **Measure the network the same day, three times.** Run the `mpi_hello` ping-pong (5.3) three times, and report the median
  and the spread next to each run. Wi-Fi varies far more than a cable.
* **In the code:** batches of 8–16 images per message. Optionally send each batch with `Isend` and start the next batch
  straight away, so the transfer hides behind computing (non-blocking communication and overlap, Week 9).

## 5. Start the two-node cluster and test it (20 min)

### 5.1 Start the MPI daemon on both laptops

In a terminal of the **same user** on each laptop, leave this running:

```powershell
& "C:\Program Files\Microsoft MPI\Bin\smpd.exe" -d
```

`smpd` starts the MPI processes that `mpiexec` asks it for. `-d` runs it in the foreground and prints each connection,
which helps in the first test.

### 5.2 Hello world across the two laptops (5 min)

Run the simplest MPI program first, before any measurement and before the application. `tools/mpi/hello_world.py` checks
one thing at a time:

| What the program does | MPI calls | What it proves when it works |
|---|---|---|
| every rank prints `Hello world from rank r of n on <host>` | `Get_rank`, `Get_size`, `Get_processor_name` | `mpiexec` and B's `smpd` started Python on both laptops: names, account and paths are right |
| rank 0 sends a greeting to every rank | `bcast` | data travels between the laptops in one direction… |
| every rank answers, and rank 0 collects the answers | `gather` | …and back: the firewall and the network adapter are right |

On **A**, in a second terminal (`smpd -d` running on both laptops, 5.1):

```powershell
$REPO = "C:\Sushant\Repository\HPC-iitb-epgd-sem-III"
$PY   = "$REPO\.venv\Scripts\python.exe"
$NET  = "-genv", "MPICH_NETMASK", "192.168.1.0/255.255.255.0"

# a. one rank on each laptop
mpiexec -hosts 2 LAPTOP-A 1 LAPTOP-B 1 -wdir $REPO @NET -lines -timeout 60 $PY tools\mpi\hello_world.py

# b. two ranks on each laptop: ranks on the same laptop now talk through shared memory, across laptops through the network
mpiexec -hosts 2 LAPTOP-A 2 LAPTOP-B 2 -wdir $REPO @NET -lines -timeout 60 $PY tools\mpi\hello_world.py
```

Expected for **a** (with your host names and process ids; the first two lines can come in either order, and `-lines`
puts the rank number in front of each line):

```
Hello world from rank 0 of 2 on LAPTOP-A (pid 10412)
Hello world from rank 1 of 2 on LAPTOP-B (pid 7720)
rank 0: 2 of 2 ranks replied, 2 host(s) [LAPTOP-A: 1 rank(s), LAPTOP-B: 1 rank(s)] -> OK
```

How it fails tells you what to fix (details in 5.6):

| What you see | Meaning | Fix |
|---|---|---|
| an error before any `Hello world` line from LAPTOP-B (`unable to connect to the smpd service`, access denied, path not found) | B's processes never started | 5.1 (smpd on B), 2.1 (same user and password), 2.2 (same paths), 4.3 (names) |
| both `Hello world` lines, then nothing until the timeout | the processes started but cannot send each other data | 4.4 (firewall rule for the **base** `python.exe`), 4.5 (`MPICH_NETMASK`), disconnect any VPN |
| every rank says `of 1` | each rank is a separate one-process job | the wrong `mpiexec` on `PATH` (5.6) |

Go on only when **a** and **b** both end with `-> OK`.

### 5.3 Collectives and the network check: one rank per laptop

Now the full check, `tools/mpi/mpi_hello.py`. In the same terminal:

```powershell
mpiexec -hosts 2 LAPTOP-A 1 LAPTOP-B 1 -wdir $REPO @NET -genv MSMPI_CONNECTIVITY_TABLE 1 -lines -timeout 120 $PY tools\mpi\mpi_hello.py
```

What you should see:

* `rank=0 ... host=LAPTOP-A` and `rank=1 ... host=LAPTOP-B`;
* `collectives: ... OK`;
* a **connectivity table**: `S` = Winsock (the network) between the two hosts, `+` = shared memory inside one host;
* a **ping-pong table**. Here it is rank 0 ↔ rank 1, so the latency and bandwidth of your network.

### 5.4 Measure the network (the Week 1 latency-vs-bandwidth lesson, made concrete)

Save both tables in `results/system/`: shared memory (Part 3, `mpiexec -n 2` on A) and network (5.3). Fit
**T(n) = α + n / β** for each, then put them side by side:

| | α (latency, µs) | β (bandwidth, MB/s) |
|---|---:|---:|
| shared memory, inside A | | |
| network, A ↔ B | | |

These two lines predict every communication cost below. For example, about 1 GB of B's feature rows takes 1 GB / β.
Compare that with B's extraction time.

### 5.5 Full layout

```powershell
mpiexec -hosts 2 LAPTOP-A 5 LAPTOP-B 4 -wdir $REPO @NET -lines -timeout 120 $PY tools\mpi\hello_world.py
mpiexec -hosts 2 LAPTOP-A 5 LAPTOP-B 4 -wdir $REPO @NET -lines -timeout 300 $PY tools\mpi\mpi_hello.py --quick
```

The hello world should end with `9 of 9 ranks replied, 2 host(s) [LAPTOP-A: 5 rank(s), LAPTOP-B: 4 rank(s)] -> OK`, and
the check with `collectives: ... OK`. Optionally put a host list in a file (`-machinefile hosts.txt`, one `NAME count` per
line) so you need not retype it.

### 5.6 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `unable to connect to the smpd service on LAPTOP-B` | smpd not running on B; firewall; name not resolved | 5.1 on B; 4.4; `ping LAPTOP-B`; try the IP instead of the name |
| credentials asked for or rejected, *access denied* | different accounts or passwords | 2.1: same local user and password on both, run smpd and mpiexec from those accounts. Alternative: the MS-MPI Launch Service on each node (`Get-Service *MsMpi*`, then `Start-Service`); mpiexec's `-pwd` / `-saveCreds` work only with that service |
| hangs in `MPI_Init`, or after the first message (the hello world prints its `Hello world` lines, then nothing) | the firewall blocks the base `python.exe`; the wrong adapter | 4.4 (base interpreter); 4.5 `MPICH_NETMASK`; disconnect VPN; turn off the Private firewall **briefly** to confirm, then turn it back on |
| `ImportError ... msmpi.dll` on B's ranks | MS-MPI runtime missing on B, or B's terminal opened before the install | Part 3 on B; restart smpd from a new terminal |
| `The system cannot find the path` on B | repository, venv or DLL at a different path on B | 2.2 (same paths). As a last resort, MPMD syntax gives each host its own command: `mpiexec -host LAPTOP-A -n 5 <A cmd> : -host LAPTOP-B -n 4 <B cmd>` |
| Every rank prints `size=1` (hello world: `rank 0 of 1`) | a different `mpiexec` (Anaconda's or Intel's) on `PATH` | use `C:\Program Files\Microsoft MPI\Bin\mpiexec.exe` explicitly |
| A run fails and the others never exit | a rank died while the others wait in a collective | always pass `-timeout`; the project code aborts the whole job on any exception (Part 7) |

## 6. Check that both laptops compute the same features (15 min)

Intel (A) and AMD (B) processors can take different SIMD code paths in NumPy, OpenCV or scikit-image. Check **before** any
distributed run that the same image gives the same bytes on both. This extracts 25 images on each laptop alone (about
20 s of CPU each):

```powershell
# on each laptop; record_runs=false keeps this check out of run_history.jsonl and final/RESULTS.md
.\.venv\Scripts\python.exe -m cricket_detector extract -c configs/experiments/augmented_phase_b.yaml --augmented --img 25 `
  -o paths.processed=data/processed/parity_$env:COMPUTERNAME -o runtime.record_runs=false
```

The files land in `data\processed\parity_<host>\augmented_25\`. Copy B's `features_train.npz` to A, then compare:

```powershell
.\.venv\Scripts\python.exe tools\analysis\compare_features.py <A features_train.npz> <B features_train.npz>
```

It prints `identical: ... rows x ... columns`, or what differs: shape, row order, or the largest absolute and relative
difference of the feature values.

* `identical`: the gate for two-laptop runs stays **bit-identical outputs**.
* A tiny difference (≤ 1e-9 relative, the C++ parity tolerance): the gate becomes the **F1 gate**
  (`tools/analysis/quality_gate.py`), as between the Python and C++ backends. Note it in `RESULTS_LOG.md`.

## 7. The code to write

Parts 1–6 need no code. The pipeline itself has no MPI path yet. There are two routes.

### 7.1 Route 1 (before the code freeze, about half a day): distributed extraction as a tool

A new script, `tools/mpi/mpi_extract.py`. Both laptops extract the images together; rank 0 then writes the feature
files where the pipeline expects them. Training, inference and marking then run as today on A
(`run-all --stages label,train,predict,mark`). Nothing in the pipeline changes before the freeze.

* **Dynamic master–worker**, because the laptops differ in speed (point-to-point, tags, `ANY_SOURCE`):
  * rank 0 hands out batches of 8 images and collects the rows; the workers extract.
  * Faster ranks simply ask more often, so no tuning is needed for unequal laptops.
* **Rules for two nodes:**
  * Rank 0 loads the config with `--augmented` and is the **only** rank that rebuilds `augmented.csv`. Then it
    `bcast`s the config and the image names. Every rank reads the images from its own disk (same paths, Part 2).
  * **Thread budget per laptop:** `node = comm.Split_type(MPI.COMM_TYPE_SHARED)` groups the ranks of one laptop.
    T = logical CPUs // ranks on that laptop − 1 (for the loader).
  * **Never subtract times taken on two different laptops.** Their clocks are not synchronised (`MPI.Wtime` is per host).
    Use durations measured inside one rank only.
  * Any exception calls `MPI.COMM_WORLD.Abort(1)`, so no laptop is left hanging.
  * Rank 0 waits with `Iprobe` + a short sleep, not a blocking `recv`, so it does not spin a core.
* **Record:** one `run.json` through `RunRecorder`, with the usual stage names (`extract.train`, `extract.test`) plus an
  `mpi` block: hosts, ranks per host, threads per rank, images per rank, wall and CPU per rank, bytes received per host,
  time rank 0 spent receiving.

Sketch (the real script adds the test split, failed images, the recorder and the abort hook):

```python
from mpi4py import MPI
comm, TAG_READY, TAG_TASK, TAG_ROWS = MPI.COMM_WORLD, 1, 2, 3
rank, size = comm.Get_rank(), comm.Get_size()
node = comm.Split_type(MPI.COMM_TYPE_SHARED)                        # ranks on my laptop
threads = max(1, (os.process_cpu_count() or 2) // node.Get_size() - 1)  # OpenMP threads; 1 more for the loader

config, names = comm.bcast((config, names) if rank == 0 else None, root=0)
if rank == 0:                                                       # dispatcher + collector
    matrix = np.empty((len(names) * 64, N_FEATURES), np.float32)
    todo = [list(range(i, min(i + 8, len(names)))) for i in range(0, len(names), 8)]
    active, status = size - 1, MPI.Status()
    while active:
        while not comm.Iprobe(MPI.ANY_SOURCE, TAG_READY, status):  # park: no busy-wait
            time.sleep(0.002)
        src, done = status.Get_source(), comm.recv(source=status.Get_source(), tag=TAG_READY)
        if done is not None:                                        # the rows of that batch follow
            rows = np.empty((len(done) * 64, N_FEATURES), np.float32)
            comm.Recv(rows, source=src, tag=TAG_ROWS)               # buffer receive, no pickling
            for k, i in enumerate(done):
                matrix[i * 64:(i + 1) * 64] = rows[k * 64:(k + 1) * 64]
        nxt = todo.pop(0) if todo else None
        comm.send(nxt, dest=src, tag=TAG_TASK)
        active -= nxt is None
else:                                                               # worker
    comm.send(None, dest=0, tag=TAG_READY)
    while (batch := comm.recv(source=0, tag=TAG_TASK)) is not None:
        table, _ = extract_dataset([image_dir / names[i] for i in batch], prefetch=1, dtype="float32",
                                   compute=partial(cpp_backend.features_from_arrays, n_threads=threads))
        comm.send(batch, dest=0, tag=TAG_READY)
        comm.Send(np.ascontiguousarray(table.iloc[:, 3:].to_numpy(np.float32)), dest=0, tag=TAG_ROWS)
```

The worker's next request goes out right after its rows. The only receives rank 0 posts are from the rank whose
header it just read, so the large `Send` always finds its matching `Recv`: no deadlock. Each batch is ≈ 6.7 MB, far below
any message-size limit.

### 7.2 Route 2 (after the presentation): the whole pipeline on both laptops

This is items D1, D5 and D6 of [MPI_PLAN.md](MPI_PLAN.md), with what two laptops add:

* **Training farm, node-aware placement.**
  * The 6 SVC tasks (5 folds + final fit) are the long ones. Put them first (LPT) and spread them over both laptops, in
    proportion to each laptop's speed, measured in Part 9. RandomForest tasks fill the gaps.
  * Rank 0 `Bcast`s `X_train` once (≈ 1 s even on Wi-Fi).
  * A fitted final model crosses the network only if it wins (lazy transfer). The RandomForest never needs to.
* **Inference, owner computes.** Each rank keeps the rows it extracted (in memory, or a `.npy` on its own disk). After
  training it receives the model bundle and predicts **its own** rows, so 1 GB of features never travels back to B.
  Only labels and probabilities go to rank 0 (`Gatherv`).
* **Everything else stays on rank 0** (label, RFE, SMOTE, PCA, the reports). The other ranks are parked. On B that means
  4 idle processes holding their feature rows (≈ 1 GB), which is fine with B's RAM.

## 8. Run it (after Part 7)

Before every timed run, on **both** laptops: plugged in, *Best performance* mode, no other apps,
`runbook\scripts\preflight.py` clean, sleep off while the run lasts. Then start with the hello world (step 0) on the
**same layout** as the run. It takes a few seconds, and it catches a stopped `smpd`, a changed IP address or a new
firewall prompt before a 15-minute run fails on them.

```powershell
$REPO = "C:\Sushant\Repository\HPC-iitb-epgd-sem-III"; $PY = "$REPO\.venv\Scripts\python.exe"
$NET  = "-genv", "MPICH_NETMASK", "192.168.1.0/255.255.255.0"

# 0. hello world on the run's layout (seconds): must end with "9 of 9 ranks replied, 2 host(s) ... -> OK"
mpiexec -hosts 2 LAPTOP-A 5 LAPTOP-B 4 -wdir $REPO @NET -lines -timeout 60 $PY tools\mpi\hello_world.py

# 1. smoke size, both laptops (about a minute)
mpiexec -hosts 2 LAPTOP-A 5 LAPTOP-B 4 -wdir $REPO @NET -lines -timeout 900 `
  $PY tools\mpi\mpi_extract.py -c configs/experiments/augmented_phase_b.yaml --augmented --img 500

# 2. the rest of the pipeline on A alone, on the features written by step 1
& $PY -m cricket_detector run-all -c configs/experiments/augmented_phase_b.yaml --augmented --img 500 --stages label,train,predict,mark

# 3. gate: the same outputs as the one-laptop Phase B run of the same size (copy that folder away first)
fc.exe /b <one-laptop run>\group_03_output.csv results\augmented_phase_b\augmented_500\group_03_output.csv
& $PY tools\analysis\quality_gate.py --reference <one-laptop results folder> --candidate results\augmented_phase_b\augmented_500
```

Then the same with `--img all` (≈ 15–25 min). Route 2, once written, is one command:
`mpiexec -hosts 2 LAPTOP-A 5 LAPTOP-B 4 ... $PY -m cricket_detector run-all -c configs/experiments/augmented_mpi.yaml --augmented --img all`.

## 9. Measure and explain

| Run | Purpose |
|---|---|
| A alone, today's preset (1 process, 10 threads + 2 loaders) | the **baseline**: the best one-laptop configuration |
| A alone with MPI (`-hosts 1 LAPTOP-A 5`) | separates the gain from running several processes on A (the MPI_PLAN D2 effect) |
| B alone with MPI (`-hosts 1 LAPTOP-B 4`) | B's throughput |
| A + B, with B at 1, 2, 3, 4 ranks | the two-node result, and how adding B's ranks pays |

Report for each run:

* **Throughput** in images/s, and the **images per rank and per host**. With dynamic scheduling the faster laptop takes
  more images; that table shows the hardware difference directly.
* **Capacity-normalised efficiency** E = throughput(A + B) / (throughput(A alone) + throughput(B alone)). With unequal
  laptops, "speedup / p" has no meaning, so this is the efficiency to quote. 1.0 means no loss from communication or idling.
* **Communication:** bytes from B, rank 0's receive time, and the α–β prediction from 5.4. They should agree.
* **The tail:** the time between the first and the last worker finishing (stragglers; W12).
* The speedup against the **one-laptop baseline**, never against MPI with one rank.

Write the results, including any that did not help, into `RESULTS_LOG.md`, and add laptop B to `final/HARDWARE.md`.

## 10. What to expect (estimates, to test)

* **Extraction:** today 2,858 images in 443 s on A alone (6.5 images/s). Extraction time ≈ 2,858 / (throughput A +
  throughput B) + whatever communication is not hidden behind computing.
  * Several ranks on A should give about 8–10 images/s (MPI_PLAN D2). A 4-core B might add 3–5.
  * Then extraction takes ≈ **200–270 s**, and B's ≈ 1 GB costs ≈ 10 s on cable or ≈ 20–50 s on Wi-Fi, mostly overlapped.
* **Training (Route 2):** 891 s → ≈ **550–700 s**, if the SVC folds run less contended with 6 tasks per laptop.
  This is the number that shows a second node matters.
* **Inference (Route 2):** 152 s → ≈ 90–110 s.
* **Whole run:** 1,706 s → ≈ 1,450–1,550 s with Route 1, and ≈ 1,100–1,300 s with Route 2.

## 11. When you are done

`smpd -d` starts processes for anyone who can authenticate to it, so do not leave it running:

1. Close the `smpd -d` windows on both laptops.
2. Remove the firewall rules (admin PowerShell, both laptops):
   `Get-NetFirewallRule -DisplayName "MPI cluster - *" | Remove-NetFirewallRule`.
3. Put back the power and sleep settings if you changed them.

## 12. If laptop B is not Windows

All ranks must use **the same MPI implementation**, and MS-MPI does not talk to Open MPI. Either both laptops run Windows
with MS-MPI (this guide), or both run Linux with Open MPI and the same versions. On Linux the setup is passwordless SSH,
`mpirun --hostfile hosts -np 9 ...` and `cpp/build.sh`. WSL2 is possible on Windows 11, but it needs *mirrored* networking
(`networkingMode=mirrored` in `.wslconfig`) to accept connections from the other laptop, plus a Linux build of the C++
library and a second venv. Do not try that before the presentation.

To practise the whole MPI workflow on **one** laptop first, with Linux containers as nodes, see
[step 9: MPI with Docker Desktop](09_mpi_docker_desktop.md). It tests correctness and communication cost, not speed.

---

**References:** Microsoft, *How to compile and run a simple MS-MPI program* (multi-machine runs with `smpd -d` and
`mpiexec -hosts`); the HPC Pack `mpiexec` reference (`-hosts`, `-wdir`, `-genv`, `-machinefile`, `-lines`, `-timeout`,
`-pwd` / `-saveCreds`, MPMD sections); *Environment variables for the mpiexec command* (`MPICH_NETMASK`,
`MPICH_PORT_RANGE`, `MSMPI_CONNECTIVITY_TABLE`).
