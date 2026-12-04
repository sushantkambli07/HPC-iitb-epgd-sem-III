# Hardware: the machine behind the numbers

Every run recorded in [`RESULTS.md`](RESULTS.md) so far ran on this one laptop. Each line of
[`run_history.jsonl`](run_history.jsonl) records the processor, the core and thread counts, RAM, Python and the commit,
and all of them match the machine below. This page explains the hardware, so the timings, the speedup ceilings and the
memory limits in `RESULTS.md` can be read against it.

**Written by hand, measured on 27 Nov 2026; the network (section 3.11) on 2 Dec 2026.** `cricket-detector report` does not rebuild this page. The commands used are in
[section 5](#5-how-it-was-measured). If you run the project on another machine, measure that machine and add a section for it.

## 1. Summary

| Part | This machine | Measured or from spec |
|---|---|---|
| **CPU** | 13th Gen Intel Core **i7-1355U**, codename *Raptor Lake-U*, Intel 7 process (Windows: `Intel64 Family 6 Model 186 Stepping 3`) | measured |
| **Cores / threads** | **10 cores, 12 threads**: 2 P-cores × 2 threads (Hyper-Threading) + 8 E-cores × 1 thread | 10 / 12 measured; the 2 + 8 split is Intel's spec |
| **Clock speeds** | P-cores 1.7 GHz base, up to **5.0 GHz**; E-cores 1.2 GHz base, up to **3.7 GHz** | spec (Windows reports the 1,700 MHz base) |
| **Cache** | L1 per core (P: 48 KB data + 32 KB instruction; E: 32 KB data + 64 KB instruction). **L2 6.5 MB** in total: 1.25 MB per P-core, 2 MB per cluster of 4 E-cores. **L3 12 MB**, shared by all cores and the GPU | L2 6,656 KB and L3 12,288 KB measured; the split is spec, and it adds up exactly |
| **Power limits** | **15 W** base power, up to 55 W turbo | spec |
| **Vector instructions** | **AVX2 + FMA** (x86-64-v3): 256-bit, so 8 float32 or 4 float64 values per instruction. **No AVX-512** | measured: numpy finds `X86_V3` and nothing beyond it |
| **BLAS library** | OpenBLAS 0.3.34 (bundled with numpy 2.5.5), **Haswell (AVX2) kernels, 12 threads**, pthreads | measured |
| **Memory** | 16 GB = 2 × 8 GB **DDR4**, dual channel, rated 3200 MT/s but **running at 2667 MT/s**. Peak bandwidth ≈ **42.7 GB/s**, shared by every core and the GPU (51.2 GB/s at the rated speed). 15.7 GB visible to Windows | measured; the bandwidth is calculated (2,667 MT/s × 8 bytes × 2 channels) |
| **GPU** | Intel Iris Xe Graphics, integrated (96 execution units, uses the same RAM and L3). **No CUDA** | name and driver measured; the unit count is spec |
| **Storage** | 512 GB SK hynix BC901 NVMe SSD (C: has 455 GB). **1.9 GB free on 27 Nov 2026**, 16 GB after a cleanup on 28 Nov, see [3.7](#37-storage-the-augmented-set-filled-the-disk) | measured |
| **Network** | **Wi-Fi only**: Realtek RTL8852BE Wi-Fi 6 (802.11ax). **No Ethernet port, no USB4 / Thunderbolt** (only an Intel USB 3.10 host controller). See [3.11](#311-network-wi-fi-only-for-mpi-across-two-laptops) | measured |
| **Software** | Windows 11 Home (build 26300), Balanced power plan, Python 3.13.5, VTune 2026.7 | measured |

## 2. How the chip is laid out

```
 i7-1355U  (Raptor Lake-U, Intel 7, 15 W base power, up to 55 W turbo)
 +----------------------------------------------------------------------------+
 |  P-core 0        P-core 1        E-cluster 0            E-cluster 1         |
 |  2 threads (HT)  2 threads (HT)  4 cores / 4 threads    4 cores / 4 threads |
 |  up to 5.0 GHz   up to 5.0 GHz   up to 3.7 GHz          up to 3.7 GHz       |
 |  L1 48D + 32I KB L1 48D + 32I KB L1 32D + 64I KB/core   L1 32D + 64I KB/core|
 |  L2 1.25 MB      L2 1.25 MB      L2 2 MB, shared by 4   L2 2 MB, shared by 4|
 |  ------------------------------ ring bus --------------------------------- |
 |                 L3 12 MB, shared by every core and the GPU                  |
 |  Iris Xe GPU (96 EUs)    memory controller (2 channels)    Thread Director  |
 +----------------------------------------------------------------------------+
                  |
          2 x 8 GB DDR4 at 2667 MT/s  ->  about 42.7 GB/s peak, shared
```

* **P-cores (performance)** are large out-of-order cores built for single-thread speed. **E-cores (efficiency)** are
  small cores built for throughput per watt. Per thread, an E-core does roughly half to two-thirds of the work of a P-core.
  That ratio is an estimate; the E2 / E7 scaling runs will measure it.
* **Thread Director** is hardware that reports to the Windows 11 scheduler which threads benefit from a P-core. Windows
  normally gives a busy foreground thread a P-core and may move background work to the E-cores.
* "Core i7" is a price tier (i3 < i5 < i7 < i9), not one design. The P-core + E-core hybrid design started with the
  12th generation (Alder Lake, 2021). This laptop has its successor, the 13th generation (Raptor Lake).

## 3. What the hardware means for the results

### 3.1 Most of the run uses one core out of ten

In the default run, about 80 % of the time is in stages with CPU/wall ≈ 1.0: feature extraction, RFE feature
selection and the CSV text I/O (`RESULTS.md` section 3). One thread is busy, probably on a P-core, and 11 of the 12
hardware threads are idle. That unused capacity is what the HPC experiments (E2, E3a, E6a) are meant to use.

### 3.2 Parallel speedup will not reach 10× or 12×

* **The cores are not equal.** Only 2 of the 10 cores are fast. Counting each E-core as roughly 0.5–0.65 of a P-core, the chip is
  worth about **6–7 P-cores** for a perfectly parallel stage, before the power limit lowers the clocks
  ([3.4](#34-the-power-limit-is-shared)). Expect a knee in the E2 / E7 scaling curve after the first 2 workers, and a
  realistic ceiling of **about 5–7×** for feature extraction. Measure it; this is an estimate.
* **Hyper-Threading adds 2 threads, not 2 cores.** The two threads of a P-core share its execution units, which gains little in
  numerical code. Run at most 10 compute-heavy workers, and measure 10 against 12.
* **The Amdahl ceilings in `RESULTS.md` section 5 use 12 equal threads.** On this chip, read them as upper bounds.

### 3.3 Scheduling and thread counts

* **Prefer dynamic scheduling.** A static split (the same number of images per worker, like a cyclic MPI slice) makes the
  P-core workers finish early and wait for the E-core workers. A process pool with small chunks, or MPI master–worker (S2),
  gives faster workers more images.
* **Avoid oversubscription.** OpenBLAS starts 12 threads in every process by default. Ten worker processes would then run
  120 BLAS threads on 12 hardware threads. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` inside workers (E3d).

### 3.4 The power limit is shared

The base power is 15 W, and the turbo up to 55 W lasts only as long as power and temperature allow. When all cores are
busy, every core runs well below its maximum clock. On battery the limit is lower still. That is why the 22 Nov rerun was
17 % slower than 21 Nov with the same code: the laptop was loaded and went on battery during the run (see
[RESULTS_LOG](../runbook/RESULTS_LOG.md)). For timings that count: plugged in, the *Best performance* power mode (the power
plan on 27 Nov was *Balanced*), and as few other programs as possible. Profiles are less affected than timings.

### 3.5 Memory capacity: the full augmented set does not fit

| Workload | Training tiles | Peak memory | Fits in 15.7 GB? |
|---|---:|---:|---|
| `--default` (326 + 64 images) | 20,864 | about 3.3 GB measured | yes |
| `--augmented --img all` (2,282 + 576 images) | 146,048 | about **20–23 GB** estimated (0.14–0.16 MB per training tile, measured at smaller sizes) | **no** |

One copy of the full augmented training matrix in float64 is already 3.8 GB (146,048 tiles × 3,290 features × 8 bytes).
Reading the CSV text and the model fits each make further copies.

### 3.6 Memory bandwidth is shared too

About 42.7 GB/s peak serves all 10 cores and the GPU. Stages limited by memory bandwidth stop scaling once a few
workers saturate it. That is also why MPI ranks on this one laptop perform about the same as a process pool: they share the
same RAM, L3 cache, bandwidth and power budget. The benefit of MPI comes with more than one machine (S3).

### 3.7 Storage: the augmented set filled the disk

`run-all --augmented --img all --profiler vtune` (run `20261127-193120-run-all-cd2837`) **failed after 3,406 s with
`OSError: [Errno 28] No space left on device`**. It got through these stages:

| Stage | Time (s) | Output |
|---|---:|---|
| `extract.train` | 1,937.4 | 2,282 images, 0.85 s per image (under VTune) |
| `extract.train.write` | 529.9 | `features_train.csv`, **8.54 GB** (3.74 MB per image) |
| `extract.test` + `.write` | 647.4 | `features_test.csv`, **2.17 GB** (3.77 MB per image) |
| `label.read` + `.merge` | 76.9 | peak memory 8.6 GB at this point |
| `label.write` | 213.7 | `train_labeled.csv`, about as large as `features_train.csv` again: **the disk filled up here** |

A second attempt without a profiler (`run-all --augmented --img all`, run `20261127-233133-run-all-43f873`) failed
earlier, in `extract.train.write` after 2,268 s of extraction. The 8.5 GB `features_train.csv` from the first attempt
was still on disk. The writer keeps the old file until the new one is complete, so replacing it needed another
8.5 GB free, and there was 1.9 GB. That extraction took 0.99 s per image, against 0.85 s under VTune in the first attempt, on
the same machine. Single timings vary with the machine state.

The project's own outputs take about 19 GB: 10.7 GB from this failed run in `data/processed/augmented_all`, 5.3 GB of
VTune results in `results/profiling`, 3.1 GB in `data/processed/augmented_500`. The rest of the drive is other data.

**The text format causes most of the size.** Each image gives 64 tiles × 3,290 features = 210,560 numbers.
As binary that is 1.68 MB per image in float64 and 0.84 MB in float32, against 3.74 MB as CSV text. Storing `.npy`
instead of CSV (E1b) makes the files **2.2× smaller in float64 and 4.4× smaller in float32 (E1a)**: about 1.9 GB instead of 8.5 GB for
the full augmented training set. It also removes the CSV write and read time (19 % of the default run).

**Done on 28 Nov 2026:** 15 GB freed (the failed runs' outputs, the partial VTune result, the pip cache), and E1a + E1b
implemented: `-c configs/experiments/e1_npy_float32.yaml`. `train_labeled.npy` is a hard link to `features_train.npy`, so
the second copy disappears too. Expected for the full set: about 2.4 GB of feature files instead of 19.3 GB. Not measured
yet. The learnings are in [RESULTS.md section 6](RESULTS.md#6-learnings).

### 3.8 Vector width favours float32

AVX2 registers are 256 bits wide: 4 float64 or **8 float32** values per instruction. float32 (E1a) doubles the values per
instruction in vectorised code (numpy, OpenBLAS, Numba S1) and halves the memory traffic, which also helps [3.6](#36-memory-bandwidth-is-shared-too).
The F1 gate checks that the accuracy does not change.

### 3.9 GPU

The Iris Xe GPU shares RAM with the CPU and has no CUDA, so PyTorch's CUDA path is not available. GPU options on this
laptop are Intel's XPU backend for PyTorch or OpenVINO. Neither is part of the current plan.

### 3.10 What VTune can measure on this machine

| Analysis | Needs | State on 27 Nov 2026 |
|---|---|---|
| Hotspots, software sampling (`-knob sampling-mode=sw`) | VTune only | **works**: used for the profiled runs in `RESULTS.md` |
| Microarchitecture Exploration, Memory Access, hardware-sampling hotspots | VTune sampling driver **and** Memory Integrity off | driver **installed and loaded** (`sepdrv5`, `sepdal` running); **Memory Integrity on** (virtualization-based security running), so hardware sampling is blocked |

The steps for a hardware-sampling session are in [runbook step 5a.5](../runbook/05a_vtune.md#5a5-part-b-hardware-counters-memory-integrity-off-for-this-session-only).
On this hybrid CPU, Microarchitecture Exploration reports P-cores and E-cores separately. That would measure the P/E
difference assumed in [3.2](#32-parallel-speedup-will-not-reach-10-or-12).

### 3.11 Network: Wi-Fi only (for MPI across two laptops)

| Part | This machine | Measured or from spec |
|---|---|---|
| Ethernet | **none**: no port and no adapter installed | measured (`Get-NetAdapter` lists only Wi-Fi) |
| USB4 / Thunderbolt | **none**: only an Intel USB 3.10 eXtensible Host Controller | measured |
| Wi-Fi | Realtek RTL8852BE, Wi-Fi 6 (802.11ax). On 2 Dec 2026: connected to the home router at **5 GHz, 802.11ac, 866.7 Mb/s link rate, 100 % signal**. The driver reports *Hosted network supported: No* | measured |

What it means for MPI across two laptops ([runbook step 8](../runbook/08_mpi_two_laptops.md)):

* **Ranks on this laptop talk through shared memory; ranks on two laptops talk over Wi-Fi.** That is orders of magnitude
  more latency and less bandwidth. `tools/mpi/mpi_hello.py` measures both (runbook 8, 5.3–5.4). Record the numbers here once measured.
* **The 866.7 Mb/s link rate is not the speed between the laptops.** Traffic from one Wi-Fi client to another crosses
  the air twice (laptop → router → laptop). Expect about 20–50 MB/s, and more variation than on a cable.
* **That is enough for this pipeline.** It sends a few large messages, each behind seconds of computing: about 1 GB of
  feature rows hidden behind about 200 s of extraction, and the training matrix (24–48 MB) once. Latency hardly matters
  (runbook 8, 4.6).
* **If the Wi-Fi numbers are too noisy to present:** a USB 3.0 → gigabit Ethernet adapter on each laptop without a
  port gives about 100–110 MB/s and below 1 ms. Laptop-to-laptop networking over a USB4 cable is not possible here: it needs
  USB4 or Thunderbolt on **both** laptops.
* **Laptop B:** add a section for it (CPU, cores, RAM, Wi-Fi band and link rate) once it is set up.

## 4. Practical rules from this page

1. Time runs plugged in, in *Best performance* mode, on a quiet machine. Compare medians, not single runs.
2. Use at most 10 compute-heavy workers. Set the BLAS threads to 1 inside each worker. Use dynamic scheduling.
3. Expect a parallel ceiling of about 5–7× on this chip, not 10–12×.
4. Run `--augmented --img all` with `-c configs/experiments/e1_npy_float32.yaml` (float32 `.npy`, about 2.4 GB of feature files).
   With CSV it needs about 19.3 GB, plus another copy of any file it overwrites.
5. Treat MPI on this laptop as practice for a cluster. It cannot beat a process pool on one machine, except where one
   process has a serial section that several processes can run at once (extraction; [MPI_PLAN.md](../runbook/MPI_PLAN.md) D2).
6. For MPI across two laptops, use the router's 5 GHz Wi-Fi with Wi-Fi power saving off, and measure the network on the
   day of the run ([3.11](#311-network-wi-fi-only-for-mpi-across-two-laptops)).

## 5. How it was measured

All commands are read-only and take less than a second (PowerShell, from the repository root):

```powershell
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, MaxClockSpeed, L2CacheSize, L3CacheSize
Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity, Speed, ConfiguredClockSpeed, SMBIOSMemoryType   # type 26 = DDR4
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion
Get-PhysicalDisk | Select-Object FriendlyName, MediaType, BusType, Size
Get-PSDrive C                                                                                                  # free space
powercfg /getactivescheme
.\.venv\Scripts\python.exe -c "import numpy as np; np.show_runtime()"                                       # SIMD level, OpenBLAS kernels and threads
Get-CimInstance Win32_SystemDriver | Where-Object Name -match 'sep|vtss'                                       # VTune sampling drivers
(Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard).SecurityServicesRunning   # 2 = Memory Integrity on
Get-NetAdapter | Select-Object Name, InterfaceDescription, Status, LinkSpeed                                     # network adapters (3.11)
Get-PnpDevice -PresentOnly | Where-Object FriendlyName -match "USB4|Thunderbolt|USB 3"                           # USB4 / Thunderbolt controllers
netsh wlan show interfaces                                                                                     # band, radio type, link rate, signal
netsh wlan show drivers                                                                                        # supported radio types, hosted network
```

The P/E core split, clock speeds, power limits, per-core cache sizes and GPU unit count come from Intel's specification of the
i7-1355U. Windows does not report them per core type. The measured L2 total (6,656 KB = 2 × 1,280 + 2 × 2,048) matches that split.
