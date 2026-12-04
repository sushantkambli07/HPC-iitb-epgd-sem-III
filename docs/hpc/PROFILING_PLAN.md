# Profiling plan: baseline `cricket-detector` on an AMD Ryzen AI 5 340

**Status:** implemented on branch `feature/baseline-profiling`, 3 Dec 2026 (see §16 for what was built
and where it differs from this plan). **Presentation:** 6 Dec 2026 (7 min talk + 3 min viva, 60 % of the marks).
**Report, code and PPT:** due after the presentation (40 %).

This plan says what we will measure on the **baseline** code (`main` branch, no optimisations), with which profiler,
on which data, and which chart each measurement becomes. It follows the course material in `lecture-doc/`:

- *Profiling for Performance* (`Profilers.pdf`): sampling, instrumentation and hardware-counter profilers, the
  6-step profiling workflow, and the table of common profiling mistakes.
- *Performance Analysis and Profiling* (`week5g_performance_scaling.pdf`): the model → measure → locate → fix loop,
  the roofline model, Amdahl, Gustafson, Karp–Flatt, the Universal Scalability Law, and honest benchmarking.
- Week 2 (HPC fundamentals: memory hierarchy, "three ways a machine runs out"), week 3 (OpenMP) and week 4 (MPI).
- The *Submission & Evaluation Guidelines* (report structure, PPT, codebase).

> The lecture PDFs are for personal use only. Cite the ideas in the report; do not paste slides into it.

---

## 0. Contents

1. [What we already know, and what we want to find out](#1-what-we-already-know-and-what-we-want-to-find-out)
2. [Method](#2-method)
3. [Machine and measurement controls](#3-machine-and-measurement-controls)
4. [Workloads](#4-workloads)
5. [Profiler matrix](#5-profiler-matrix)
6. [Runbook, phase by phase](#6-runbook-phase-by-phase)
7. [Analysis models: Amdahl, Gustafson, Karp–Flatt, USL, roofline](#7-analysis-models)
8. [Chart catalogue](#8-chart-catalogue)
9. [AMD uProf: commands and screenshots](#9-amd-uprof-commands-and-screenshots)
10. [Step-time log and progress logger](#10-step-time-log-and-progress-logger)
11. [Code to add](#11-code-to-add)
12. [From measurements to report and PPT](#12-from-measurements-to-report-and-ppt)
13. [Schedule to 6 Dec](#13-schedule-to-6-dec)
14. [Risks](#14-risks)
15. [Checklist](#15-checklist)

---

## 1. What we already know, and what we want to find out

### 1.1 The machine (measured on this laptop)

| Item | Value | Source |
|---|---|---|
| CPU | AMD Ryzen AI 5 340 (Zen 5 family), 6 cores / 12 threads, 1 CCX | `Win32_Processor`, `AMDuProfPcm` |
| Clock | 2.0 GHz base; **4.16 GHz** effective under load | WMI; PCM "Eff Freq" |
| Caches | L1D 48 KB per core, L2 1 MB per core, L3 16 MB shared | WMI, earlier notes |
| RAM | 15.3 GB | `psutil` |
| GPU | Radeon 840M (integrated). Not used: the pipeline is CPU-only | |
| Profilers installed | AMD uProf 6.0 (`AMDuProfCLI`, `AMDuProf` GUI, `AMDuProfPcm`), py-spy, line_profiler (`kernprof`), cProfile, snakeviz | checked 3 Dec |
| **Memory roof** β | STREAM triad, 400 MB arrays: **36.2 GB/s** median, 39.4 GB/s best | `results/profiles/machine_roofs.json` |
| **Compute roof** π (float64 GEMM, n = 4096) | **61.8 GFLOP/s** on 1 thread; **164 GFLOP/s** on all threads | same file |
| Ridge point I* = π/β | **1.6 FLOP/byte** (1 thread), **4.2 FLOP/byte** (all threads) | derived |

Two uProf facts that shape this plan (tested on 3 Dec):

- `AMDuProfPcm roofline` **does not run on this laptop**: "DF PMCs are not available on this system". Client Ryzen chips
  do not expose the data-fabric (memory controller) counters. So we build the roofline ourselves (§7.5).
- The **core** counters do work: `Retired SSE/AVX Flops (GFLOPs)`, IPC, branch mispredictions, top-down pipeline
  utilisation, and `L2 fills from local DRAM (GB/s)`. FLOPs ÷ DRAM bytes gives the arithmetic intensity we need.

### 1.2 What earlier runs showed

| Evidence | Value | Where it came from |
|---|---|---|
| Full `run-all`, original data (326 train + 64 test images) | 509.8 s | earlier profiling, `PROFILING_RESULTS.md` on branch `feature/hpc-optimisation` |
| Share of time: RFE feature selection / extraction / CSV text I/O / model CV | 34.5 % / 32 % / 23.9 % / 6.1 % | same |
| Mean logical CPUs busy | **1.41 of 12** | resource monitor |
| Extraction: IPC / L1D miss rate / interpreter share of cycles | 2.80 / 2.5 % / 26 % | uProf `assess` on 20 images |
| Run-to-run spread, same code | 510 s, 698 s, 748 s (**47 %**) | three runs |
| Augmented data (2,282 train + 576 test), stopped by hand after 2 h 23 min | extract.train 2,218 s; its CSV write 1,022 s; extract.test 603 s; label 675 s; `train.selection` still running after 3,756 s; peak RSS **9.0 GB** | `results/runs/20261128-103812-run-all-6ce021/run.json` |

### 1.3 Hypotheses to confirm or reject

The lecture loop says: write the model down *before* measuring. Each hypothesis names the measurement that decides it.

| ID | Hypothesis | Decided by |
|---|---|---|
| H1 | The baseline uses about 1 of 12 logical CPUs for most of the run | per-core CPU heatmap (C4), CPU/wall per stage (C2) |
| H2 | Feature extraction is **compute-bound** but far *below* the compute roof, because of Python interpreter overhead and many tiny NumPy calls | uProf `assess`/`pipeline_util` (C11, C12), roofline point (C10) |
| H3 | CSV writing/reading is CPU-bound text formatting, not disk-bound | CPU/wall ≈ 1.0 and low disk MB/s in the monitor (C5) |
| H4 | RFE builds 50 trees per step on one core; the trees inside a step can run in parallel | `rfe_n_jobs` sweep, Karp–Flatt and USL fit (C13, C14) |
| H5 | With 7× the data, extraction grows linearly but RFE and the SVC fit grow faster than linearly | data-size sweep 40 → 2,282 images (C15) |
| H6 | Peak memory is set by parsing the 8.5 GB feature CSV, not by the models | RSS timeline (C5), `profile_memory.py` |
| H7 | Run-to-run noise is larger than many small effects; only differences above the spread count | 3 repeats, box plot (C16) |
| H8 | Hardware prefetching already hides most memory latency in the tile loops (see `PREFETCHING.md`) | `hwpfdc` fills vs demand fills (PCM), L1D miss rate |

---

## 2. Method

### 2.1 The loop

```mermaid
flowchart LR
    M["1. Model<br/>expected time, bound<br/>(Amdahl, roofline)"] --> Me["2. Measure<br/>stage times, utilisation,<br/>3 repeats"]
    Me --> L["3. Locate<br/>sampling → counters →<br/>instrumentation"]
    L --> F["4. Fix ONE thing<br/>(later, on develop)"]
    F --> Me2["5. Re-profile<br/>same workloads,<br/>same tools"]
    Me2 --> M
```

This plan covers steps 1–3 for the baseline, and defines step 5 so the "after" profile uses the same workloads and tools.

### 2.2 Which profiler first (the lecture's ladder)

1. **Coarse and cheap first:** our own stage timers (`run.json`, step log) and the resource monitor. They answer
   "which stage, and is the machine busy?" at near-zero overhead, on the full data.
2. **Sampling** (py-spy, uProf `tbp`/`hotspots`): "which function?" at 1–5 % overhead.
3. **Hardware counters** (uProf `assess`, `pipeline_util`, `data_access`, `branch`; `AMDuProfPcm`): "*why* is it
   slow: compute, memory, branches, front end?" Low overhead, but counters are multiplexed, so use short runs.
4. **Instrumentation** last, on small inputs only (cProfile 1.3–2×, line_profiler 5–20×): exact call counts and hot
   lines, for targeted verification.

### 2.3 Frameworks from the wider HPC world we use

| Framework | What it gives us | Where in this plan |
|---|---|---|
| **Roofline** (Williams, Waterman & Patterson 2009) | Is a stage memory- or compute-bound, and how far below its roof is it? | §7.5, chart C10 |
| **Top-down microarchitecture analysis** (AMD `pipeline_util`, the same idea as Intel TMA) | Splits every pipeline slot into Retiring / Front-end bound / Bad speculation / Back-end (memory or core) bound | §9, chart C11 |
| **POP efficiency metrics** (EU Performance Optimisation & Productivity centre) | Parallel efficiency = load balance × serialisation × transfer; computational scaling = IPC × instructions × frequency | §7.4: used to explain *why* scaling falls short (e.g. clock drops when all cores are busy) |
| **USE method** (Brendan Gregg) | For every resource (CPU, memory, disk): Utilisation, Saturation, Errors | resource monitor, §6 Phase B |
| **Scientific benchmarking** (Hoefler & Belli, SC15) | Warm-up, repeats, median + spread, report the setup, no "best of 10" | §3, chart C16 |
| **Amdahl / Gustafson / Karp–Flatt / USL** | Speed-up limits, serial fraction, retrograde scaling | §7.1–7.4 |

### 2.4 Rules (from the lecture's "common profiling mistakes")

| Mistake | Our rule |
|---|---|
| Profiling a debug build | Python runs as is; NumPy, OpenCV and scikit-learn are release builds. Nothing to change |
| Ignoring memory bottlenecks | Every phase records RSS; counters include cache and DRAM-fill metrics |
| Optimising non-hotspots | The Amdahl ceiling (1 / (1 − f)) of each stage goes on the slide *before* any optimisation is discussed |
| Not re-profiling after a fix | Phase F repeats Phases B–D on the optimised code with the same workloads |
| Profiling with tiny inputs | Small inputs only for heavy tools; all *times* we quote come from W2 or W3 (§4) |
| One profiler for everything | Seven tools, each answering one question (§5) |
| Quoting profiled times | Never. Times come from runs without a profiler; profilers give shares and causes |

---

## 3. Machine and measurement controls

Before every measured run:

- [ ] Laptop **plugged in**; Windows power mode **Best performance**; record the mode (`powercfg /getactivescheme`).
- [ ] Close browsers, OneDrive sync, Windows Update, antivirus scans of the repo folder (add an exclusion if allowed).
- [ ] Same Python venv for every run (`.venv`, Python 3.13.9); record versions with
      `python tools/system/collect_system_info.py`.
- [ ] Leave the machine alone during a timed run (no typing, no screen recording).
- [ ] 1 warm-up run + **3 repeats**, report the **median** and the min–max spread (`run_benchmark.py` does this).
- [ ] Interleave sweep points (default in `run_benchmark.py`), so thermal drift does not favour one setting.
- [ ] Each workload writes to its own `paths.processed / artifacts / results` folders, so runs never overwrite each
      other's feature files (§4).
- [ ] Correctness check after every run: hold-out F1 and the submission grid are unchanged between repeats.

Hyper-V / virtualisation-based security is on (PCM reports "Hypervisor Enabled: True"). Counters still work; note it in
the report's hardware section. Without administrator rights uProf collects user-mode samples only, which is enough
for our code. For kernel-mode samples, run the uProf GUI "as administrator".

---

## 4. Workloads

Heavy profilers on the full data would take days and slow the run so much that the numbers stop meaning anything. So
each tool gets the smallest workload that still shows the effect it measures.

| ID | Data | Overrides (add to every command) | Baseline time | Used for |
|---|---|---|---:|---|
| **W0** | micro-benchmarks only | – | ~2 min | machine roofs (STREAM triad, GEMM) |
| **W1** small | 40 train + 10 test images | `-o data.train_subset=40 -o data.test_subset=10 -o paths.processed=data/processed/w1 -o paths.artifacts=artifacts/w1 -o paths.results=results/w1` | ~1 min | cProfile, line_profiler, uProf `assess`/`hotspots`/`pipeline_util`/`data_access`/`branch`, memory profiler |
| **W2** original | 326 train + 64 test (the original labelled set) | `-o data.test_subset=64 -o paths.processed=data/processed/w2 -o paths.artifacts=artifacts/w2 -o paths.results=results/w2` | ~9–12 min | **timed baseline** (3 repeats), py-spy, resource monitor, PCM, thread and data-size sweeps |
| **W3** full | 2,282 train + 576 test (augmented) | `-o paths.annotations=data/raw/augmented_annotations` (default `data/processed`) | ~3.3 h | **one** full run with step log + resource monitor + PCM; the headline "2,000+ images" number |

Notes:

- W2 uses the default `data/annotations`, which lists only the 326 original photos, so `extract` picks exactly those.
  `data/raw/test` now holds the 576 augmented test images; `test_subset=64` takes the first 64 by name, which are
  several variants of a few photos. Test images only add prediction time, so this does not change any metric.
- W3 needs `data/raw/augmented_annotations/augmented.csv` (generated 3 Dec; flips mirror the tile column). Its class
  counts (1,519 Ball, 6,776 Bat, 7,602 Stump) match the labelled CSV of the 28 Nov run.
- W3 rewrites ~18.7 GB of CSV in `data/processed`. Free space on `I:` was 26 GB on 3 Dec. Do not give W3 a separate
  folder.
- The 28 Nov run already has W3's extract and label outputs. If time runs out, `--stages train,predict,mark` reuses
  them, and the report must say so.

---

## 5. Profiler matrix

| # | Tool | Type (lecture) | Question it answers | Overhead | Workload | Output | Charts |
|---|---|---|---|---|---|---|---|
| P1 | Stage timers (`RunRecorder`, `run.json`) + new step log | instrumentation, coarse | Which stage takes the time? CPU/wall? RSS? | ~0 | W1, W2, W3 | `results/runs/<id>/run.json`, `steps.csv`, `results/timings/step_log.csv` | C1, C2, C3 |
| P2 | `tools/monitoring/resource_monitor.py` (psutil, 0.5 s) | system sampling | Are all cores busy? RSS, threads, disk over time | < 1 % | W2, W3 | `samples.csv`, `summary.json`, `timeline.png` | C4, C5 |
| P3 | **py-spy** `--subprocesses` | sampling | Which Python *and* native functions are hot, in every process? | 1–5 % | W2 | `*.pyspy.json` (speedscope), `*.svg` flame graph | C6, C7 |
| P4 | **cProfile** + snakeviz | instrumentation (like gprof) | Exact call counts, e.g. 134k `astype` calls from CSV formatting | 1.3–2× | W1 | `.prof`, top-N text | C7 |
| P5 | **line_profiler** (`kernprof`) | instrumentation, per line | Which line of each descriptor is hot? | 5–20× | 10 images | `lines_extract.txt` | C8 table |
| P6 | `tools/profiling/descriptor_benchmark.py` | micro-benchmark | Cost of each of the 7 descriptors + decode + resize per image | – | 4–20 images | `descriptor_benchmark.{csv,md}` | C8 |
| P7 | `tools/profiling/profile_memory.py` (tracemalloc) | instrumentation, memory | Where memory is allocated; peak | 2–5× | W1 | `*_memory.txt` | report table |
| P8 | **AMD uProf CLI** `tbp`, `hotspots`, `assess`, `pipeline_util`, `data_access`, `branch` | sampling + hardware counters | IPC, cache misses, branch mispredicts, top-down slots per module/function | low | W1 (+ W2 for `tbp`) | session folders + `report.csv` | C11, C12, uProf screenshots |
| P9 | **AMD uProf PCM** `-m ipc,fp,pipeline_util,cache_fills,hwpfdc` | hardware counters, system-wide time series | Achieved GFLOP/s and DRAM GB/s per stage → roofline points | low | W2, W3 | `*-timeseries.csv` (+ `--html`) | C10, C11 |
| P10 | `tools/benchmarking/run_benchmark.py` | timing harness | Medians of repeated runs; sweeps | – | W2 | `results/benchmarks/benchmarks.csv` | C13–C16 |
| P11 | `machine_roofs` micro-benchmarks | micro-benchmark | π and β of this laptop, per cache level | – | W0 | `machine_roofs.json` | C10 |

Not used, and why (say this in the viva if asked):

- **gprof, Valgrind/Callgrind:** Linux-only, and they see the Python interpreter, not our functions. cProfile and
  line_profiler are their Python counterparts.
- **Intel VTune:** its hardware-counter analyses need an Intel CPU. uProf is the AMD equivalent.
- **Nsight Systems / Compute, rocprof:** no NVIDIA GPU, and the Radeon iGPU runs none of our code.
- **MPI profilers (mpiP, Score-P):** `main` has no MPI backend, and MS-MPI is not installed. MPI belongs to the
  optimised branch.

---

## 6. Runbook, phase by phase

Run everything from the repository root with the venv active (`.\.venv\Scripts\Activate.ps1`). Store every output
under `results/profiling/<phase>/` (git-ignored). Define the workloads of §4 once per PowerShell session; an array
passed to a command expands into separate arguments:

```powershell
$W1 = @("-o","data.train_subset=40","-o","data.test_subset=10",
        "-o","paths.processed=data/processed/w1","-o","paths.artifacts=artifacts/w1","-o","paths.results=results/w1")
$W2 = @("-o","data.test_subset=64",
        "-o","paths.processed=data/processed/w2","-o","paths.artifacts=artifacts/w2","-o","paths.results=results/w2")
$W3 = @("-o","paths.annotations=data/raw/augmented_annotations")
$cli = "C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe"
$pcm = "C:\Program Files\AMD\AMDuProf\bin\AMDuProfPcm.exe"
$py  = ".\.venv\Scripts\python.exe"
# uProf must launch the REAL interpreter: .venv\Scripts\python.exe is only a launcher that starts
# the interpreter as a child and waits, so uProf would sample the launcher (only ntdll.dll).
# The base interpreter uses the venv when __PYVENV_LAUNCHER__ points at the venv's python.exe.
$basepy = (& $py -c "import sys; print(sys._base_executable)").Trim()
$env:__PYVENV_LAUNCHER__ = (Resolve-Path $py).Path   # set only in the terminal you run uProf from
```

### Phase A: set-up and machine roofs (W0, ~15 min)

```powershell
python tools/system/collect_system_info.py           # -> results/system/system_info.{json,md}
python tools/system/check_environment.py
powercfg /getactivescheme
python tools/analysis/machine_roofs.py --levels l1,l2,l3,dram   # new, §11: hierarchical roofs
```

Output: hardware table for the report, π (1 thread and all threads) and β for L1, L2, L3 and DRAM.

### Phase B: where does the time go? (W2, 3 repeats + 1 monitored run, ~50 min)

```powershell
# timed baseline, no profiler: the numbers we quote
python tools/benchmarking/run_benchmark.py --experiment B0-W2 --command run-all $W2 --repeats 3 --warmup 1
# one extra run under the resource monitor (utilisation, RSS, threads, disk)
python tools/monitoring/resource_monitor.py --name w2_baseline -- cricket-detector run-all $W2
python tools/analysis/stage_breakdown.py --latest run-all --plot
python tools/analysis/amdahl_calculator.py --run results/runs/<w2 run>/run.json `
    --parallel "extract.train,extract.test,train.selection,train.cv.RandomForest,train.cv.SVC-RBF"
```

USE check: per-core heatmap (Utilisation), run-queue / threads > cores (Saturation), failed images in the log (Errors).

### Phase C: which functions? (sampling: W2; instrumentation: W1, ~40 min)

```powershell
py-spy record --subprocesses --rate 50 --format speedscope -o results/profiling/C/w2.pyspy.json `
    -- python -m cricket_detector run-all $W2
py-spy record --subprocesses --rate 50 --format flamegraph -o results/profiling/C/w2.pyspy.svg `
    -- python -m cricket_detector run-all $W2
python tools/profiling/profile_cprofile.py --name w1_runall -- run-all $W1
python tools/profiling/profile_lines.py                       # 10 images, every descriptor line
python tools/profiling/descriptor_benchmark.py --images 20
python tools/profiling/profile_memory.py                      # W1
```

Open the `.json` at https://www.speedscope.app ("Left Heavy" view) and the `.prof` with `snakeviz`. Screenshot both.

### Phase D: why? Hardware counters and roofline (W1/W2, ~45 min)

```powershell
foreach ($cfg in "assess","hotspots","pipeline_util","data_access","branch") {
    & $cli collect --config $cfg -o "results\profiling\D\uprof_$cfg" $basepy -m cricket_detector run-all $W1
    & $cli report  -i "results\profiling\D\uprof_$cfg"           # -> report.csv in the session folder
}
# PCM time series of the whole W2 run (system-wide, 1 s samples): GFLOP/s, DRAM fill GB/s, IPC, top-down
& $pcm -m ipc,fp,pipeline_util,cache_fills,hwpfdc --html -O results\profiling\D\pcm_w2 `
    $py -m cricket_detector run-all $W2
python tools/profiling/pcm_stage_join.py results\profiling\D\pcm_w2 results\runs\<w2 run>   # new, §11
```

`pcm_stage_join.py` lines up the PCM samples with the step log timestamps and gives, per stage: GFLOP/s,
DRAM GB/s, arithmetic intensity, IPC and the top-down split. These are the roofline points (§7.5).

### Phase E: scaling and problem size (W2, ~2 h, can run unattended)

The baseline has a few library-level parallel knobs. They need no code change, so they are fair baseline experiments.

```powershell
# strong scaling of RFE: parallel trees inside each step (H4)
python tools/benchmarking/run_benchmark.py --catalog E3a $W2
python tools/analysis/scaling_analysis.py --experiment E3a --stage train.selection `
    --param training.feature_selection.rfe_n_jobs --workers --plot
# BLAS/OpenMP threads, nested parallelism (oversubscription)
python tools/benchmarking/run_benchmark.py --catalog E3d $W2
python tools/benchmarking/run_benchmark.py --catalog E4  $W2
# problem-size scaling 40 -> 326 images (H5), then add the W3 point
python tools/benchmarking/run_benchmark.py --catalog E0-scale
```

### Phase F: the full 2,282-image run (W3, ~3.3 h, overnight)

```powershell
# the monitor launches PCM, PCM launches the pipeline; the monitor follows the whole process tree
python tools/monitoring/resource_monitor.py --name w3_baseline --interval 2 -- `
    $pcm -m ipc,fp,cache_fills --html -O results\profiling\F\pcm_w3 `
    $py -m cricket_detector run-all $W3
```

One run only (3.3 h × 3 does not fit before 6 Dec). Quote it as a single run and give the W2 spread as the noise
estimate. If the run fails or is too late, use `--stages train,predict,mark` on the 28 Nov features (§4).

### Phase G (after the optimisations): re-profile

Repeat Phases B, D (PCM only) and F with `-c configs/hpc.yaml` on the optimised branch. Same workloads, same charts,
drawn before/after side by side. This is step 6 of the lecture's profiling workflow.

---

## 7. Analysis models

### 7.1 Amdahl: the ceiling for each stage

For a stage with share f of the baseline time, sped up s times:

```
S_total = 1 / ((1 − f) + f / s)          ceiling (s → ∞) = 1 / (1 − f)
```

For each stage group (extraction, CSV I/O, RFE, model CV + fits, inference, rest) the report shows f and
1 / (1 − f). Example from the earlier 326-image run: parallelising extraction alone (f = 0.32) can never give more than
**1.47×**. That number decides the *order* of the optimisation work. Chart C9 draws S(p) for p = 1…12 with
f = parallel fraction of the whole pipeline, measured on W2 and W3.

**Amdahl with overhead** (lecture): T(p) = T1 (s + (1 − s)/p) + c(p). For the process pool, c(p) is the start-up of p
fresh Python processes (Windows has no `fork`). We measure it on the optimised branch and give the optimum p*.

### 7.2 Gustafson: the bigger problem

Our real question is "2,282 images instead of 326", that is, a bigger problem in fixed time. Per-image extraction
grows linearly with the data. The fixed costs (imports, start-up, model save) do not grow. So the serial *fraction*
falls as the data grows: Gustafson's scaled speed-up S = p − s(p − 1). Chart C15 shows each stage's time against the
number of images (40, 80, 160, 326, 2,282) on log–log axes:

- slope 1: linear (extraction, CSV I/O);
- slope > 1: superlinear (expected for RFE and the SVC fit, H5). These stages become the bottleneck at large data,
  whatever we do to extraction.

### 7.3 Karp–Flatt: what kind of serial part?

From the measured speed-up S(p) of a sweep (E3a):

```
e(p) = (1/S(p) − 1/p) / (1 − 1/p)
```

- e constant → a true serial part. Shrink the serial code.
- e rising with p → an overhead that grows with p (synchronisation, memory bandwidth, clock drop, oversubscription).
- e falling → a cache effect, or a weak baseline.

### 7.4 USL and POP: why does it stop scaling?

Fit the Universal Scalability Law to the same sweep:

```
C(p) = p / (1 + σ(p − 1) + κ p(p − 1))
```

σ is contention (Amdahl-like), κ is coherency (cost that grows with p²). Peak at p* = √((1 − σ)/κ). On a laptop the
usual cause of κ > 0 is not communication but shared resources: one 16 MB L3, the memory bandwidth, and the power
limit that lowers the clock when all cores work. The POP *computational scaling* split shows which one:

```
computational scaling = IPC scaling × instruction scaling × frequency scaling
```

PCM gives the IPC and the effective frequency for each p, so we can show it is (for example) the frequency that falls,
not the code.

### 7.5 Roofline on this laptop

**Roofs (W0).** β from a STREAM triad at four array sizes (fits in L1, L2, L3, and DRAM: hierarchical roofline);
π from float64 GEMM on 1 thread and on all threads. Measured so far: β_DRAM = 36.2 GB/s, π = 61.8 / 164 GFLOP/s.

**Points (Phase D, W2).** For each stage, from the PCM time series:

```
achieved P   = Retired SSE/AVX FLOPs / stage time            [GFLOP/s]
DRAM traffic ≈ (L2 fills from local DRAM) bytes / stage time   [GB/s]
intensity  I = P / DRAM GB/s                                  [FLOP/byte]
```

State the caveats in the report: PCM is system-wide (keep the machine idle); the fills count reads from DRAM, not
writes; and "Retired SSE/AVX Flops" also counts the scalar float maths of the Python interpreter. It is an estimate
of I, cross-checked against a hand count for one kernel (e.g. the Gabor `filter2D`: 2 FLOPs per filter tap per pixel).

**Reading it (lecture):** a point far below the roof at high I is not memory-bound. It is held down by a ceiling
(here: interpreter overhead, scalar code, one core in use). That is H2, and it tells us parallelism and less
Python-level work will help more than memory tricks.

**CPU "MFU".** The CPU equivalent of model-FLOP utilisation is achieved GFLOP/s ÷ π. Put it next to each stage: it is
the single number the lecture says cannot be gamed.

### 7.6 The step-time equation for this pipeline

```
T_run = T_decode+resize + T_descriptors + T_csv_io + T_select + T_cv+fit + T_infer + T_plots + T_idle
```

Every later optimisation attacks one term. The report's optimisation table names the term for each change.

---

## 8. Chart catalogue

All charts come from files the tools above write, made by one script (`tools/analysis/make_charts.py`, §11), as
PNG at 200 dpi into `results/charts/` and copied to `docs/submission/figures/` for the report and the PPT. One
consistent colour per stage group in every chart.

| ID | Chart | Data source | Shows | Report section / slide |
|---|---|---|---|---|
| C1 | Stage time, horizontal bars, sorted, W2 and W3 side by side | `run.json` | where the time goes | 2 Baseline / slide 3 |
| C2 | Stage groups: share of time with the Amdahl ceiling 1/(1 − f) written on each bar | `run.json` | what is worth optimising | 5.1 / slide 3 |
| C3 | Gantt timeline of the stages (start → end), with RSS overlaid | step log | the run as one picture | 2 / slide 2 |
| C4 | Per-core CPU heatmap (12 rows × time) | monitor `samples.csv` | "1 of 12 cores busy" (H1) | 5.1 / slide 4 |
| C5 | RSS and disk MB/s over time, stages shaded | monitor | memory peak (H6), CSV is not disk-bound (H3) | 5.1 |
| C6 | Flame graph (py-spy speedscope screenshot) | py-spy JSON | hot call paths | 5.1 / slide 4 |
| C7 | Top 15 functions by self time: py-spy vs cProfile | py-spy, cProfile | sampling vs instrumentation agree | 5.2 |
| C8 | Cost per image of each descriptor + decode + resize | descriptor benchmark | which descriptor to optimise | 5.1 |
| C9 | Amdahl curves S(p) for the measured f (W2 and W3) + Gustafson line | step log | best possible speed-up | 5.1 / slide 5 |
| C10 | **Roofline**: β lines per cache level, π (1 thread, all threads), stage points | roofs + PCM | compute- vs memory-bound (H2) | 5.1 / slide 5 |
| C11 | Top-down stacked bars per stage (Retiring, Front-end, Bad spec., Back-end memory/core) | PCM / uProf `pipeline_util` | *why* the core stalls | 5.1 |
| C12 | IPC and L1D miss % per module (python, cv2, numpy, sklearn); C12b top-down and C12c L1 refill sources per module | uProf `hotspots`, `assess`, `pipeline_util`, `data_access` (`tools/analysis/uprof_charts.py`) | interpreter vs native code | 5.1 |
| C13 | RFE strong scaling: speed-up and efficiency vs `rfe_n_jobs`, ideal line | E3a | does RFE parallelise? (H4) | 4 / slide 6 |
| C14 | Karp–Flatt e(p) and USL fit for C13 | E3a | serial part vs overhead | 5.2 / slide 6 |
| C15 | Stage time vs number of images, log–log, with slope labels | E0-scale + W3 | what grows superlinearly (H5) | 5.1 / slide 5 |
| C16 | Box plot of 3 repeats per configuration | benchmarks.csv | the noise level (H7) | 5.2 |
| C17 | Before/after per stage (Phase G) | run.json before/after | the result | 6 / slide 7 |

Chart rules: label axes with units; efficiency on a linear 0–1 axis (never log, never starting at 0.8); an ideal
line on every speed-up chart; say "1 run" or "median of 3" in every caption.

---

## 9. AMD uProf: commands and screenshots

### 9.1 CLI (scriptable, used in Phase D)

| Config | What it collects | Use |
|---|---|---|
| `tbp` | time-based sampling | quick hotspot list |
| `hotspots` | sampling + call stacks | function list and call graph / flame graph |
| `assess` / `assess_ext` | IPC, CPI, L1/L2 misses, branch mispredicts | first "why" view |
| `pipeline_util` | top-down: retiring, front-end, bad speculation, back-end | where pipeline slots are lost |
| `data_access` | L1 data-cache and DTLB behaviour | memory-access quality of the tile loops |
| `branch` | mispredicted branches | HOG binning (8 % mispredicts before) |
| `cpi` | cycles per instruction | sanity check |

```powershell
& $cli collect --config assess -o results\profiling\D\uprof_assess $basepy -m cricket_detector run-all $W1
& $cli report -i results\profiling\D\uprof_assess
```

uProf sees Python as `python313.dll` (the interpreter) plus native modules (`cv2.pyd`, NumPy, `_texture`). It does not
show Python function names. That is why py-spy runs next to it: py-spy names the Python function, and uProf says what
the hardware did inside it.

### 9.2 Screenshots to take (GUI)

Save each with **Win + Shift + S** into `docs/submission/figures/uprof_<n>_<name>.png`. Menu names can differ slightly
between uProf versions.

**Open a CLI session in the GUI (no re-run needed):** start *AMD uProf* → **Import Session** (Home page, or
File → Import Session) → choose the session folder, e.g. `results\profiling\D\uprof_assess`.

**Or profile directly from the GUI:**

1. Start *AMD uProf* (Start menu; "Run as administrator" if you also want kernel samples).
2. **Profile** → *Application Path*: the **base** interpreter
   `C:\Users\jaisw\AppData\Local\Programs\Python\Python313\python.exe`, **not** `.venv\Scripts\python.exe`.
   The venv's `python.exe` is only a launcher that starts the real interpreter as a child and waits,
   so uProf would profile a sleeping process (a report full of `ntdll.dll`; checked 3 Dec).
   To make the base interpreter use the venv, set the environment variable
   `__PYVENV_LAUNCHER__=I:\Abhishek\HPC\HPC-iitb-epgd-sem-III\.venv\Scripts\python.exe`: in uProf's
   environment-variable field if your version has one, otherwise start the uProf GUI from a PowerShell
   where you ran `$env:__PYVENV_LAUNCHER__ = "I:\...\.venv\Scripts\python.exe"` first.
3. *Arguments*: `-m cricket_detector run-all -o data.train_subset=40 -o data.test_subset=10 -o paths.processed=data/processed/w1 -o paths.artifacts=artifacts/w1 -o paths.results=results/w1`
4. *Working directory*: `I:\Abhishek\HPC\HPC-iitb-epgd-sem-III`
5. **Next** → *Predefined Configs* → choose the configuration (table below) → **Start Profile**.
6. When it finishes, uProf opens the **Summary** page; the **Analyze** tab has the function, process/thread and call
   graph views; double-click a function for the source/disassembly view.

| # | Screenshot | Config | What must be visible | Slide / report |
|---|---|---|---|---|
| U1 | Summary dashboard | `assess` | IPC, CPI, top hot functions and modules | slide 4 / 5.1 |
| U2 | Function hotspots sorted by samples, grouped by module | `hotspots` | `python313.dll`, `cv2`, NumPy, `_texture`, sklearn `_tree` | 5.1 |
| U3 | Call graph or flame graph | `hotspots_callgraph` (`hotspots -g`; the other sessions have no call stacks) | the path from `extract_image_features` down to `local_binary_pattern` | 5.1 |
| U4 | Process / thread view during RFE and CV | `hotspots` (W1: timeline + per-thread view) | one busy thread in RFE; joblib workers in CV | 5.1 (H1) |
| U5 | Metrics: L1 DC miss %, DTLB miss | `data_access` | low miss rate in the tile loops (H8) | 5.1 |
| U6 | Pipeline utilisation (top-down) | `pipeline_util` | Retiring vs Back-end bound | 5.1 (C11) |
| U7 | Branch view | `branch` | HOG `_hoghistogram` mispredicts | appendix |
| U8 | PCM HTML report: IPC and GFLOP/s over the run | `AMDuProfPcm --html` | stages visible as phases | appendix |

Also screenshot: the speedscope flame graph (C6), snakeviz "icicle" view, and Task Manager → Performance → CPU
→ *Logical processors* during RFE (one core busy). These are quick and convincing on a slide.

### 9.3 Running uProf by hand: three ways

| Way | When to use it | Admin needed? |
|---|---|---|
| **A. Launch** the pipeline under uProf | small runs (W1) where you profile the whole run | no |
| **B. Attach** to the pipeline *while it runs* | long runs (W2, W3): profile one stage for 1–3 minutes, when the step log says it has started | no (one process); yes for `-a` (all processes) |
| **C. Analyse** a session after the run | turn a finished session into `report.csv` and screenshots | no |

Facts checked on this laptop on 3 Dec (uProf 6.0.1520):

- `AMDuProfCLI collect -p <PID> -d <seconds>` attaches to a running process and stops after the given time. Works
  without admin.
- `AMDuProfCLI collect -a` (system-wide: every process) fails with "requires Administrator privileges". Use an
  elevated PowerShell (right-click → *Run as administrator*) for it.
- `AMDuProfCLI report -i <session folder>` writes `report.csv` into that folder.
- `AMDuProfPcm -d <seconds> -I 1024` records system-wide counters for a fixed time, without admin and without
  launching anything. The interval must be a multiple of 64 ms; 1024 ms is the usual choice.
- `AMDuProfCLI collect --help` waits for a key press before it prints. Run it in a normal terminal, not in a script.
- `.venv\Scripts\python.exe` is only a **launcher**: it starts the real interpreter
  (`...\Python313\python.exe`) as a child process. Attach to the **child**, which is the one using the CPU.

### 9.4 Way A: launch under uProf (whole run)

Terminal 1, from the repository root, after defining `$W1`, `$cli`, `$py` (§6):

```powershell
& $cli collect --config hotspots -o results\profiling\manual\w1_hotspots $basepy -m cricket_detector run-all $W1
& $cli report -i results\profiling\manual\w1_hotspots
notepad results\profiling\manual\w1_hotspots\report.csv
```

Change `--config` to `assess`, `pipeline_util`, `data_access` or `branch` for the other views (§9.1). One config per
run: uProf multiplexes counters, so asking for everything at once makes every number less accurate.

### 9.5 Way B: attach while the pipeline is running

This is the way to profile a 3-hour W3 run: you do not slow the whole run, you sample one stage at a time.

**Terminal 1: start the pipeline** (the timed run, no profiler):

```powershell
cricket-detector run-all $W3            # or $W2
```

Watch the console (or `results\runs\<run_id>\run.log`) for the line that starts the stage you want, for example
`Stage train.selection: started`. With the progress logger (§10.3) you also see how far the stage has got, so you can
attach in the middle of it, not at its edges.

**Terminal 2: find the process to attach to.** The busy interpreter is the `python.exe` with the most CPU time:

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='cricket-detector.exe'" |
    Select-Object ProcessId, ParentProcessId, CreationDate,
        @{n='CPU_s'; e={ [math]::Round((Get-Process -Id $_.ProcessId).CPU, 1) }},
        @{n='Cmd';   e={ $_.CommandLine.Substring(0, [math]::Min(80, $_.CommandLine.Length)) }} |
    Sort-Object CPU_s -Descending | Format-Table -AutoSize
$target = (Get-Process python | Sort-Object CPU -Descending | Select-Object -First 1).Id
```

**Terminal 2: attach for a fixed time,** one config per attach:

```powershell
$cli = "C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe"
& $cli collect --config hotspots      -p $target -d 120 -o results\profiling\manual\w3_selection_hotspots
& $cli collect --config pipeline_util -p $target -d 60  -o results\profiling\manual\w3_selection_topdown
& $cli report -i results\profiling\manual\w3_selection_hotspots
```

**Terminal 3 (optional): live counters while it runs.** No attach needed, PCM reads all cores:

```powershell
$pcm = "C:\Program Files\AMD\AMDuProf\bin\AMDuProfPcm.exe"
& $pcm top -m ipc -I 1024                                   # live terminal view; Ctrl+C to stop
& $pcm -m ipc,fp,pipeline_util,cache_fills -I 1024 -d 120 -o results\profiling\manual\w3_selection_pcm.csv
```

Create the output folder first for `-o <file>` (PCM only creates folders with `-O`). The second command writes
`w3_selection_pcm.csv-timeseries.csv`: GFLOP/s, DRAM-fill GB/s and IPC for those 120 s, which is one roofline point
for that stage (§7.5).

**What to attach to, and when.** Times are from the 28 Nov W3 run (`20261128-103812-run-all-6ce021`). Attach about
a minute after the stage starts, so the sample is from its steady middle part.

| Stage (log line to wait for) | Starts after about | Lasts about | Attach with | Process | What you expect to see |
|---|---|---|---|---|---|
| `extract.train` | 0 min | 37 min | `hotspots` 120 s, then `pipeline_util` 60 s | main `python.exe` | `_texture` (LBP), `cv2` (Gabor), `python313.dll`; high IPC (H2) |
| `extract.train.write` | 37 min | 17 min | `hotspots` 60 s | main | pandas CSV formatting, `astype` (H3) |
| `label.write` | 69 min | 10 min | `hotspots` 60 s | main | CSV formatting again |
| `train.selection` | 80 min | > 60 min | `hotspots` 120 s, `pipeline_util` 60 s | main | sklearn `_tree` building, one busy thread (H1, H4) |
| `train.cv.*` | after selection | minutes | `-a -d 60` (admin) | joblib/loky **worker** processes | many python processes, CPU spread over cores |
| `train.fit.SVC-RBF` | after CV | minutes | `hotspots` 60 s | main | libsvm kernel evaluations |
| `predict.*.infer` | near the end | minutes | `hotspots` 30 s | main | RandomForest / SVC predict |

The CV stage runs in separate worker processes (`cv_n_jobs: -1`). Attaching to the main process there shows mostly
waiting. Use system-wide `-a` from an elevated terminal, or attach to one of the worker PIDs from the list above.

**Optional: attach automatically when a stage starts.** Save as `tools\profiling\uprof_attach_on_stage.ps1`
(listed in §11) and run it in terminal 2 before or during the run:

```powershell
param([string]$Stage = "train.selection", [string]$Config = "hotspots", [int]$Seconds = 120,
      [string]$RunsDir = "results\runs")
$cli = "C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe"
$log = Get-ChildItem $RunsDir -Recurse -Filter run.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host "Watching $($log.FullName) for 'Stage $Stage`: started' ..."
while (-not (Select-String -Path $log.FullName -Pattern "Stage $([regex]::Escape($Stage)): started" -Quiet)) {
    Start-Sleep -Seconds 5
}
Start-Sleep -Seconds 60                                   # skip the stage's start-up
$target = (Get-Process python | Sort-Object CPU -Descending | Select-Object -First 1).Id
$out = "results\profiling\manual\$($Stage)_$Config"
& $cli collect --config $Config -p $target -d $Seconds -o $out
& $cli report -i $out
Write-Host "Done: $out\report.csv"
```

Start it after the pipeline has created its run folder, so it watches the right `run.log`.

**Attach from the GUI instead:** open *AMD uProf* → **Profile** → choose **Process** (attach to a running process)
as the profile target, not *Application* → pick the `python.exe` with the highest CPU → **Next** → choose a
configuration → **Start Profile** → press **Stop** after 1–2 minutes (or set a duration under the advanced options).
The Summary and Analyze pages then open as in §9.2. Menu names can differ slightly between versions.

### 9.6 Way C: analyse the sessions afterwards

1. **Text report:** `& $cli report -i <session folder>` writes `<session folder>\report.csv`. Its sections, in order:
   EXECUTION (command, working folder), PROFILE DETAILS (duration, sampling, "Virtual Machine: Yes"), MONITORED EVENTS,
   **10 HOTTEST FUNCTIONS**, **10 HOTTEST PROCESSES**, then per-module and per-function tables with the metrics of the
   chosen config (IPC, miss rates, top-down slots).
2. **GUI:** *AMD uProf* → **Import Session** → select the session folder → Summary, then Analyze (function, module,
   process/thread, call graph). Take the screenshots U1–U8 from here (§9.2).
3. **Read it together with our own outputs:**
   - the step log (`steps.csv`) says *which stage* the session covers and how long that stage took;
   - py-spy says *which Python function* was running;
   - uProf says *what the hardware did* (IPC, misses, top-down) inside the native modules.
   Put the stage name in every session folder name (as in the commands above), so the three stay matched.
4. **Missing names:** OpenBLAS and some other DLLs show as `libscipy_openblas64_...dll!0x...` because they ship without
   symbols (PDB files). Read them per **module** (OpenBLAS = BLAS/GEMM work) rather than per function.
5. **Python names:** uProf shows the interpreter (`python313.dll`), not Python function names. Use the py-spy flame
   graph for those (§5, P3).
6. **Turn it into charts:** `python tools/analysis/uprof_charts.py` reads every `results/profiling/D/uprof_*/report.csv`
   and draws C12 (CPU time, IPC, branch mispredicts, L1D misses per library), C12b (top-down per library) and C12c
   (where L1 misses are served from), plus the table `uprof_modules.csv/.md`. No GUI needed; Phase G runs it.
   The GUI is still needed for the call graph (U3) and the thread timeline (U4).
   Tip for GUI screenshots: keep the table sorted by `CYCLES_NOT_IN_HALT` (the default). Sorted by CPI, the top
   rows are functions with only a handful of samples, whose CPI is noise.

---

## 10. Step-time log and progress logger

### 10.1 What `main` has today

`RunRecorder` (`src/cricket_detector/observability.py`) already measures every stage: `wall_s`, `cpu_s`, `rss_mb`,
`peak_rss_mb`, plus stage metrics (images, images/s, rows). It writes them to `results/runs/<run_id>/run.json` and
logs `Stage X: success in N s` lines. Missing: absolute start/end times (needed to line up PCM and monitor samples), a
table format that is easy to chart, a history across runs, and live progress.

### 10.2 Step log (to add; measurement only, results unchanged)

For every stage, append one row to `results/runs/<run_id>/steps.csv` **and** to the history file
`results/timings/step_log.csv`:

```
run_id, command, workload, git_commit, stage, started_at, ended_at, wall_s, cpu_s, cpu_util,
rss_mb, peak_rss_mb, n_items, items_per_s, status
```

`cpu_util = cpu_s / wall_s` (> 1 means native threads; < 1 means waiting or work in child processes).
`step_log.csv` is the input for C1–C3, C9 and C15, and for the PCM/monitor join.

### 10.3 Progress logger (to add)

A one-line live status on the terminal (stderr) for every long stage, updated at most 4 times a second:

```
[extract.train]  ████████████░░░░░░░░  1,203/2,282 images  1.94 img/s  elapsed 10:20  ETA 9:16
[train.selection] step 7/14 (features 1,880 → 1,860)        elapsed 31:02
```

- Extraction: per image. CSV write/read: per chunk. RFE: per elimination step (scikit-learn `RFE(verbose=1)` prints
  one line per step, or a small wrapper counts the steps). CV: per (model, fold). Predict and mark: per image.
- On only when stderr is a terminal; turned off in logs and pipes (`--no-progress` flag).
- The `progress_every` log lines stay, so `run.log` still records progress for later reading.
- The `feature/hpc-optimisation` branch already has such a module (`src/cricket_detector/progress.py`). Port it to the
  profiling branch and add the RFE and CV hooks.

---

## 11. Code to add

All on a new branch **`feature/baseline-profiling`** from `main`. None of it changes a pipeline result. The check: the
W1 submission grid and hold-out F1 are identical with and without these changes.

| File | Purpose | Size |
|---|---|---|
| `src/cricket_detector/observability.py` | `started_at`/`ended_at` per stage, `steps.csv`, append to `results/timings/step_log.csv` | small |
| `src/cricket_detector/progress.py` (+ hooks in `pipeline.py`, `extractor.py`, `trainer.py`) | progress logger (§10.3) | small |
| `tools/analysis/machine_roofs.py` | STREAM triad at L1/L2/L3/DRAM sizes + GEMM 1/all threads → `machine_roofs.json` | ~120 lines |
| `tools/profiling/pcm_stage_join.py` | join PCM time series with the step log → per-stage GFLOP/s, GB/s, I, IPC, top-down | ~150 lines |
| `tools/profiling/uprof_attach_on_stage.ps1` | waits for `Stage <name>: started` in `run.log`, then attaches uProf for N seconds (§9.5) | ~20 lines |
| `tools/profiling/profile_suite.ps1` | runs Phases B–D in order with the right workload overrides and folder names | ~80 lines |
| `tools/analysis/make_charts.py` | all charts C1–C17 from the files above | ~400 lines |
| `tools/report/build_pptx.py` | assembles the PPT from `docs/submission/figures/` (needs `pip install python-pptx`) | ~150 lines |

---

## 12. From measurements to report and PPT

### 12.1 Report (guideline structure → evidence)

| Guideline section | Evidence from this plan |
|---|---|
| Project objective | the problem (tile detector, 2,282 images) and the goal: faster training at the same F1 |
| Starting point / baseline | W2 median of 3 and W3 single run; C1, C3; hold-out F1 |
| Hardware specifications | §1.1 table, `system_info.md`, measured roofs, power mode, Hyper-V note |
| Approaches attempted | the optimisations, each linked to the hypothesis and the chart that motivated it |
| Performance analysis | pre-analysis: C2, C4–C12, U1–U6; method: §2–§7; post: C17, Phase G |
| Results and observations | before/after table; what did not help and why (e.g. S2 contiguous tiles: L1D miss was already 2.5 %) |
| Conclusion | bound per stage, speed-up vs Amdahl ceiling, what is left (the next bottleneck at 2,282 images) |

### 12.2 PPT: 7 minutes, 8 slides

| # | Slide | Content | Time |
|---|---|---|---:|
| 1 | Problem and machine | tile detector; AMD Ryzen AI 5 340, 6C/12T, roofs | 0:40 |
| 2 | Baseline run | C3 Gantt of the 2,282-image run, total time, F1 | 0:45 |
| 3 | Where the time goes | C2 with Amdahl ceilings | 1:00 |
| 4 | Why it is slow | C4 heatmap (1 core busy) + U1/C6 hotspots | 1:00 |
| 5 | Bound analysis | C10 roofline + C15 growth with data | 1:00 |
| 6 | Scaling | C13 + C14 (Karp–Flatt, USL) | 0:45 |
| 7 | Result | C17 before/after, speed-up vs ceiling, correctness kept | 1:10 |
| 8 | Lessons and next step | 3 bullets | 0:40 |

Keep extra slides (uProf screenshots, methodology, noise) as backup for the viva.

---

## 13. Schedule to 6 Dec

| When | Work | Runs in the background |
|---|---|---|
| **Wed 3 Dec, evening** | branch `feature/baseline-profiling`; step log + progress logger; `machine_roofs.py`; Phase A | – |
| **Wed 3 Dec, night** | start Phase F (W3, 3.3 h) | W3 + monitor + PCM |
| **Thu 4 Dec, morning** | Phase B (W2 × 4) and Phase C | – |
| **Thu 4 Dec, afternoon** | Phase D (uProf CLI + PCM), uProf GUI screenshots U1–U8 | Phase E sweeps (~2 h) |
| **Thu 4 Dec, evening** | `pcm_stage_join.py`, `make_charts.py`; all charts | Phase G "after" runs on the optimised branch |
| **Fri 5 Dec** | PPT (8 slides + backup), rehearse 7:00 twice, viva questions; report draft | – |
| **Sat 6 Dec** | presentation | – |
| after 6 Dec | finish report, clean code, submit | – |

---

## 14. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| W3 run fails or runs out of memory (9 GB peak, 15.3 GB RAM) | no 2,282-image number | close other apps; fall back to `--stages train,predict,mark` on the 28 Nov features and say so |
| Disk full during W3 (18.7 GB of CSV, 26 GB free) | run crashes in a write stage | delete `data/processed/hpc` (4.5 GB, regenerable) first; keep W1/W2 in their own small folders |
| Laptop sleeps or throttles | wrong times | Best performance mode, sleep off on AC, plugged in |
| Noise (47 % spread seen) hides effects | false conclusions | 3 repeats, median, box plot; claim only differences larger than the spread |
| PCM counts other processes (system-wide) | wrong roofline points | idle machine; compare with the PCM idle baseline (run `-d 30` with nothing running) |
| uProf GUI cannot import a CLI session | no screenshots | profile W1 directly from the GUI (§9.2) |
| Not enough time for every chart | thin slides | priority order: C2, C4, C10, C13, C17, C3, then the rest |

---

## 15. Checklist

- [ ] Branch `feature/baseline-profiling` created from `main`
- [ ] Step log + progress logger added; W1 output identical with and without them
- [ ] Phase A: system info, power mode, machine roofs
- [ ] Phase B: W2 × 3 timed + 1 monitored; stage breakdown; Amdahl table
- [ ] Phase C: py-spy (W2), cProfile, line_profiler, descriptor benchmark, memory (W1)
- [ ] Phase D: uProf `assess`, `hotspots`, `pipeline_util`, `data_access`, `branch`; PCM time series
- [ ] Manual uProf attaches during W3 (§9.5): `extract.train`, `extract.train.write`, `train.selection`, `train.cv.*`
- [x] uProf screenshots U1–U7 (4 Dec: `docs/submission/figures/uprof_*.png`; C12 charts from `report.csv`)
- [x] U8 PCM HTML report (W2 session re-reported: `AMDuProfPcm report` + `hreport`), speedscope (W2), snakeviz (W1)
- [ ] Task Manager screenshots (skipped; C4 per-core heatmap shows the same)
- [ ] Phase E: E3a, E3d, E4, E0-scale sweeps; Karp–Flatt + USL fit
- [ ] Phase F: W3 full run with step log, monitor and PCM
- [ ] Charts C1–C17 in `docs/submission/figures/`
- [ ] Phase G: same profile on the optimised code
- [ ] PPT (8 slides + backup), rehearsed to 7:00
- [ ] Report in the guideline structure; code and README for the submission

---

## 16. Implementation status (3 Dec 2026)

Every output file, where it is and how to use it: [PROFILING_OUTPUTS.md](PROFILING_OUTPUTS.md).

Branch `feature/baseline-profiling` (from `main`). Correctness: on W1 the feature CSV is byte-identical
and the CV scores, hold-out F1 (0.888811), best model and submission grid equal `main`, with the
status line on and off. 44 tests pass (8 new in `tests/test_profiling_tools.py`).

| Plan item | Where | Note |
|---|---|---|
| Step log (§10.2) | `src/cricket_detector/observability.py` | `steps.csv` per run + `results/timings/step_log.csv`; `--workload` flag / `CRICKET_WORKLOAD` |
| Progress logger (§10.3) | `src/cricket_detector/progress.py`, hooks in extractor, selection, trainer, pipeline | RFE step counter from `RFE(verbose=1)`, CV fold counter from joblib `verbose=1`; both only when the line is shown, so piped/profiled runs are unchanged. `--no-progress`, `CRICKET_FORCE_PROGRESS=1` |
| Roofs (Phase A) | `tools/analysis/machine_roofs.py` | first result: β L2 189, L3 137, DRAM 36 GB/s (1 thread) / 35 GB/s (6 threads); π 63 / 202 GFLOP/s |
| PCM per stage (§7.5) | `tools/profiling/pcm_run.py`, `pcm_stage_join.py` | FLOP counter checked: 61–63 GFLOP/s on a GEMM measured at 61.4 GFLOP/s. PCM rounds the interval to a multiple of its base period (1,120 ms with 4 metric groups) |
| Monitor (C4/C5) | `tools/monitoring/resource_monitor.py` | added `epoch` and disk read/write MB/s columns |
| Suite (§6) | `tools/profiling/profile_suite.ps1` | phases A–G; every step timed in `results/profiling/suite_log.csv` |
| Manual uProf (§9.5) | `tools/profiling/uprof_attach_on_stage.ps1` | |
| Charts (§8) | `tools/analysis/make_charts.py`, `tools/analysis/uprof_charts.py` (C12, C12b, C12c) | C6 (flame graph) and the GUI-only uProf views (U3, U4) are screenshots |
| PPT (§12.2) | `tools/report/build_pptx.py` | numbers read from the measurement files; unmeasured numbers show `[pending: …]` |

Differences from the plan:

- **Sweeps use 2 repeats and no warm-up** (`-SweepRepeats 2`), not 3 + 1: with 3 repeats the sweeps alone
  would take about 5 hours. The W2 timed baseline keeps 1 warm-up + 3 repeats. E3d and E4 are behind
  `-WithThreadSweeps` (+3 h).
- **Power plan:** Windows reported *Balanced* on 3 Dec. Set the power mode to *Best performance*
  (Settings → System → Power) before the timed runs, or report the numbers as measured on Balanced.
- **First W1 findings** (40 images, indicative): mean 1.36 of 12 logical CPUs busy; extraction at
  2.4 GFLOP/s (≈ 4 % of the 1-thread roof) and 3.3 GB/s DRAM (≈ 10 % of β), 46 % of pipeline slots
  front-end bound; CSV writes at ~25 MB/s while the disk reached 630 MB/s.

### 16.1 Results of the 3 Dec baseline profiling (suite: 17 steps, 262 min)

All numbers from `results/` (git-ignored); charts in `docs/submission/figures/`, deck
`docs/submission/Group03_HPC_Profiling.pptx` (`tools/report/build_pptx.py --main-run W3`).
Power plan: Balanced (not changed).

| Measurement | W2 (326 train + 64 test) | W3 (2,282 train + 576 test) |
|---|---|---|
| Total wall time | median 9 min (3 repeats, spread 22 %); 12 min under the monitor | **139.5 min** (1 run) |
| Hold-out weighted F1 | (W2 model) | 0.9710 (SVC-RBF) |
| Largest stage groups | extraction 34 %, RFE 33 %, CSV text I/O 24 %, CV + fits 5 % | **CV + fits 39 %**, RFE 23 %, extraction 16 %, CSV I/O 13 %, inference 8 % |
| Amdahl: parallel part f → limit | — | f = 0.86 → 7.1× |
| Mean logical CPUs busy (of 12) | 1.21 | 1.77 |
| Peak memory | 3.1 GB | 8.0 GB |
| CSV write rate vs disk | — | ≤ 39 MB/s while the disk reached 792 MB/s (text formatting, not the disk) |

Growth with data (C15, log–log slope from 40 → 2,282 images): extraction 0.85, CSV I/O 1.01,
RFE 1.23, model CV + fits 1.71, inference 1.81. The superlinear stages (SVC) become the bottleneck at
full size, so the optimisation order for 2,282 images differs from the order for 326 images.

Strong scaling of RFE (E3a, W2, median of 2): T(1) = 168.9 s; speed-up 1.80× (2 threads),
2.90× (4), 3.22× (8), 4.75× (12); efficiency 0.90 → 0.40. Karp–Flatt e(p) = 0.109, 0.127, 0.212,
0.139 (not monotonic); USL fit σ = 0.157, κ ≈ 0 (Amdahl-like contention, no coherency term).

Roofline (C10, PCM on W2; roofs from Phase A: β_DRAM 38 GB/s, π 63 / 192 GFLOP/s): extraction
2.5 GFLOP/s (4 % of the 1-thread roof) at 1.3 GB/s DRAM (3 % of β), 43 % of slots front-end bound;
RFE 0.57 GFLOP/s; CSV writes 0.03–0.05 GFLOP/s; SVC cross-validation 14 GFLOP/s (the only multi-core
stage, clock 3.3 GHz instead of 4.2 GHz).

Problems met and fixed during the run (all committed):

- `resource_monitor.py` died on `OSError [WinError 1455]` (commit limit) during W2 and left the
  pipeline running next to the next step; now it skips the sample and never orphans the command.
  The W2 monitored run was repeated.
- uProf launch mode profiled the venv launcher (`ntdll.dll` only); the five uProf sessions were
  re-collected with the base interpreter + `__PYVENV_LAUNCHER__` (phase `DU`). Sessions:
  `results/profiling/D/uprof_*` (open with *Import Session* for screenshots U1–U8).
- PCM kept only the last 1,332 samples (25 min) of the 2 h 20 min W3 run; the join reports the
  coverage (18 %) and the roofline uses the W2 counters. The suite now uses `--interval 8000` for W3.

AMD uProf per library (C12, W1 run, `results/profiling/D/uprof_modules.md`): the most CPU time is in the
CPython interpreter (12.4 s) and NumPy (12.1 s), then sklearn's tree sort (10.1 s), OpenCV (8.0 s) and
scikit-image's LBP (5.8 s). The tree sort runs at IPC 1.15 with 11 % of branches mispredicted and 38 % of
slots lost to bad speculation (RFE / random-forest tree building); the native image kernels run at IPC 4.0
(LBP) and 5.3 (SciPy ndimage). L1D misses stay at or below 4 % and DRAM refills are near zero: the cost
is interpreter overhead and branches, not memory (agrees with the roofline). GUI screenshots of the
function views are in `docs/submission/figures/uprof_*.png`.

Other screenshots (4 Dec, `tools/report/screenshot_page.mjs`): the PCM HTML report of the W2 run
(`uprof_pcm_html_*.png`; made from the saved session without a re-run), snakeviz on the W1 cProfile
(`profiler_snakeviz_*`) and speedscope on the W2 py-spy profile (`profiler_speedscope_*`). The speedscope
left-heavy view shows RFE building its forest through `Parallel._get_sequential_output` →
`BaseDecisionTree._fit`: the trees are fitted one after another, which is the single busy core in C4.
