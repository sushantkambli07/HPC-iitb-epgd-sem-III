# Step 5a: Intel VTune Profiler (optional, plan item P0.4)

**Time:** install about 30 min (once). Part A about 20 min. Part B about 45 min, including two restarts. Reading the results about 30 min.
**Done when:** for `extract` and `train` you have VTune's CPU time per module and function, the top-down split
(Retiring / Front-End Bound / Bad Speculation / Memory Bound / Core Bound) for P-cores and E-cores, and one line per stage in the
bottleneck memo ([5.9](05_profiling.md#59-write-the-bottleneck-memo-one-page)) that says *compute-* or *memory-bound*, with this as the evidence.

VTune is a complement to step 5, not a replacement. py-spy and cProfile already find the slow Python functions. VTune adds two things:

| Question | Step 5 tools | VTune |
|---|---|---|
| What happens inside native code (OpenCV `filter2D`, scikit-image LBP/HOG, scikit-learn tree building, OpenBLAS)? | only with py-spy `--native` | Python and native frames in one view, CPU time per module |
| Is a stage limited by the cores (compute-bound) or by memory? | nothing: CPU/wall ≈ 1 only says "not I/O" | **Microarchitecture Exploration** from the CPU's hardware counters, shown separately for P-cores and E-cores |

**VTune times are profiler times.** Never use them as benchmark numbers (step 4). The roofline chart is in Intel Advisor, not in VTune.

## 5a.1 Two modes, and why there are two

| Part | Collection | Needs | Gives |
|---|---|---|---|
| **A** | Hotspots, *software (user-mode) sampling* | VTune only. **Works with Memory Integrity on** | hot functions (Python + native), CPU time per module, effective CPU utilisation |
| **B** | *Hardware event sampling*: Microarchitecture Exploration (optional: Memory Access) | the VTune sampling driver and **Memory Integrity off** | top-down metrics per core type, memory-bound vs core-bound |

Why Part B needs Memory Integrity off: Windows 11 runs Memory Integrity (HVCI) under virtualization-based security.
Intel's *Profiling on Hyper-V* page says that with HVCI or Credential Guard enabled, the driver's access to the CPU's
non-architectural performance counters faults, so driver-based sampling fails. Checked on the reference laptop on 25 Nov 2026:
virtualization-based security **running**, Memory Integrity **running**, Credential Guard **not running**.
Checked again on 27 Nov 2026 with VTune 2026.7: the sampling driver is **installed and loaded** (`sepdrv5` and `sepdal` running),
and Memory Integrity is still running. Turning Memory Integrity off is the only step left before Part B
(see [final/HARDWARE.md](../final/HARDWARE.md), 3.10).

Check the state yourself:

```powershell
(Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard).SecurityServicesRunning
# 2 in the list = Memory Integrity (HVCI) is running; 1 = Credential Guard is running
```

## 5a.2 Install (once, needs Administrator)

1. Download the standalone **Intel VTune Profiler for Windows, version 2026.0 or newer** from Intel's VTune page. Version 2026.0 is the
   first with Python 3.13 support, and the venv uses Python 3.13.5. It is free.
2. Run the installer **as Administrator**. Keep the *sampling driver* component selected. Without it, Part B is impossible.
3. In a new PowerShell window, put VTune on the PATH for this session and check it:

   ```powershell
   $VTBIN = "C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64"
   if (-not (Test-Path "$VTBIN\vtune.exe")) { "vtune.exe not found: check the install folder" }
   $env:PATH = "$VTBIN;$env:PATH"
   vtune -version
   ```

4. Run the self-checker. It runs small test collections and reports which collection types work:

   ```powershell
   & "$VTBIN\vtune-self-checker.bat"
   ```

   Expected while Memory Integrity is on: user-mode sampling **passes**, driver-based sampling **fails**. That is correct. Part A needs only the first.

## 5a.3 Prepare the session

Put the machine in benchmark condition first ([step 4.1](04_measure_baseline.md#41-put-the-machine-in-benchmark-condition)).
Profiles are less sensitive to noise than timings, but a busy machine still distorts them. Use the command line for collection,
and open the GUI only afterwards.

```powershell
$ErrorActionPreference = "Continue"          # VTune and Python write progress to stderr
$env:PATH = "C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64;$env:PATH"   # PATH changes last only for this window
$S  = "results\profiling\$(Get-Date -Format yyyyMMdd-HHmm)-base"   # or the folder of an existing profiling session
$VT = "$S\08_vtune"
New-Item -ItemType Directory -Force $VT, "$S\runs" | Out-Null
$PY = (Resolve-Path .\.venv\Scripts\python.exe).Path
vtune -version | Out-File -Encoding utf8 "$VT\vtune_version.txt"
& $PY runbook/scripts/preflight.py | Out-File -Encoding utf8 "$VT\preflight.txt"
```

`results/` is Git-ignored, so nothing here is committed by accident.

**The two workloads** are the same ones step 5 uses, on the augmented images ([5.0](05_profiling.md#50-dataset-size-and-the-record-of-every-run)):

| Name | `cricket-detector` arguments | Why this size |
|---|---|---|
| `aug_extract25` | `extract --augmented --img 25 --profiler vtune` | 20 + 5 images. Every image is independent and has the same size (800×600, 64 tiles), so 25 images show the same per-image hotspots as 2,858. Writes only to the `augmented_25` folders ([5.2](05_profiling.md#52-outputs-are-kept-apart-automatically)) |
| `aug_train500` | `train --augmented --img 500 --profiler vtune` | Memory behaviour depends on the size of the feature matrix: 25,536 tiles × 3,290 features ≈ 670 MB as float64, 1.2× the default set. Needs the unprofiled `cricket-detector run-all --augmented --img 500` once first (its features, and the reference time) |

A third workload profiles the **optimised C++/OpenMP pipeline on all augmented images** against the Python run of 28 Nov:
see [Optimised pipeline](#optimised-pipeline-copenmp-on-all-augmented-images) at the end of Part A.

`--profiler vtune` only labels the run. Its `run.json`, `summary.md` and the *Profiled runs* table of [`final/RESULTS.md`](../final/RESULTS.md)
show it as a VTune run, with its overhead against the unprofiled run of the same workload.

**The venv's `python.exe` is a launcher.** It starts the base interpreter
(`...\Python313\python.exe`) as a child process. VTune follows child processes, so the work appears under the child
`python.exe` (and, during cross-validation, under the joblib/loky worker processes). The launcher itself shows almost no CPU time. Ignore it.

## 5a.4 Part A: Hotspots with software sampling (Memory Integrity stays on)

```powershell
vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_aug_extract25" -- $PY -m cricket_detector extract --augmented --img 25 --profiler vtune
vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_aug_train500"  -- $PY -m cricket_detector train --augmented --img 500 --profiler vtune
```

About 1 min and 7–10 min. Then export the reports as text and CSV:

```powershell
foreach ($r in "hs_aug_extract25", "hs_aug_train500") {
    vtune -report summary  -r "$VT\$r" -format text -report-output "$VT\${r}_summary.txt"
    vtune -report hotspots -r "$VT\$r" -group-by function -format csv -csv-delimiter comma -report-output "$VT\${r}_functions.csv"
    vtune -report hotspots -r "$VT\$r" -group-by module   -format csv -csv-delimiter comma -report-output "$VT\${r}_modules.csv"
}
```

`vtune -report hotspots -r <dir> -group-by=?` lists the other groupings available for a result.

**What to read:**

* **`*_summary.txt`, *Effective CPU Utilization*:** `extract` and the RFE part of `train` should keep about one logical CPU busy,
  which matches CPU/wall ≈ 1 in `run.json`. The cross-validation part of `train` should show several busy CPUs.
* **`*_modules.csv`:** how CPU time splits between `python313.dll` (the interpreter, which runs the Python tile loop), `cv2*.pyd` (OpenCV: Gabor
  `filter2D`, resize, colour conversion), the scikit-image / NumPy / scikit-learn extension modules (`*.pyd`) and OpenBLAS.
  A large `python313.dll` share is interpreter overhead. That is the case for removing Python-level loops (E1c, Numba S1) and for using
  processes rather than threads in E2 (the GIL).
* **`*_functions.csv`:** the Python functions should match the py-spy / cProfile top list from step 5. If they disagree, find out why
  before trusting either.
* If you see only `python313.dll` functions and no Python function names, VTune is not decoding the Python frames. Check that the version is 2026.0 or newer.
* Optional: Python's debug symbols make the frames inside `python313.dll` readable (*Settings → Apps → Python 3.13 → Modify →
  Download debugging symbols*). Not required.

The two profiled commands recorded themselves: `run.json` + `summary.md` in `results\augmented_25\runs\` and `results\augmented_500\runs\`,
and a line each in `final/RESULTS.md` (section 4, *Profiled runs*). To keep copies in the session folder as well:

```powershell
foreach ($size in "augmented_25", "augmented_500") {
    Get-ChildItem "results\$size\runs" -Directory | Sort-Object Name | Select-Object -Last 1 | ForEach-Object { Copy-Item -Recurse $_.FullName "$S\runs\" }
}
```

### Optimised pipeline: C++/OpenMP on all augmented images

The preset `configs/experiments/augmented_optimised.yaml` runs feature extraction in the C++/OpenMP library (`cpp/`) on all
logical CPUs but 2 (10 of 12 here), writes binary `.npz` feature tables instead of CSV, loads and resizes the next 2 images in
background threads (prefetch), and runs the RFE forest on all cores ([docs/RUNBOOK.md](../docs/RUNBOOK.md)). It uses the same
software sampling as above, so Memory Integrity stays on.

**Once, before the first run** (in the session window of 5a.3):

```powershell
.\cpp\build.bat                                 # builds cpp\build\cricket_features.dll with the VS 18 Build Tools
& $PY cpp\tests\test_parity.py --images 2       # the C++ features must equal the Python ones
Get-PSDrive C                                   # keep at least 20 GB free (see below)
```

**Collect:**

```powershell
vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_aug_cpp_opt_all" -- $PY -m cricket_detector run-all -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtune
```

Measured on 28 Nov 2026 (run `20261128-193125-run-all-318c09`, result `results\profiling\20261128-1913-base\08_vtune\hs_aug_cpp_opt_all`):

* **Images:** all 2,282 train + 576 test images in `data\raw\augmented\`. `--augmented` also rebuilds the augmented labels, and
  `--img all` removes the subset limits. This was checked on 28 Nov against the image lists the extract stage builds: every
  file in both folders is used, and no other files are.
* **Outputs:** `data\processed\augmented_optimised\augmented_all\`, `artifacts\augmented_optimised\augmented_all\` and
  `results\augmented_optimised\augmented_all\`, kept apart from the Python run's `augmented_all` folders.
* **Time:** 7,557 s (2.1 h) under VTune. The Python run of the same workload under VTune (`20261128-122021-run-all-fd91de`)
  took 14,862 s (4.1 h).
* **Disk:** 8.3 GB of `.npz` feature files: `features_train.npz` 3.7 GB, `train_labeled.npz` 3.7 GB, `features_test.npz` 0.9 GB.
  The `.npz` labelled table is a full copy; only `storage.format: npy` hard-links it to the features. The VTune result
  took 3.4 GB (the Python run's 3.7 GB).
* **Memory:** peak 10.6 GB RSS of 15.7 GB, in feature selection (Python run: 9.9 GB). Close other heavy apps first
  ([step 4.1](04_measure_baseline.md#41-put-the-machine-in-benchmark-condition)).
* **The VTune result covers only the first 1,244 s.** VTune stops collecting at 1,000 MB of raw data by default
  (`-data-limit`) and writes `The specified data limit of 1000 MB is reached` to `<result>\log\perfrun-*.log`. The pipeline
  runs on to the end. The result covers extraction, label, feature selection (RFE) and sampling / scaling / PCA, but not the
  SVC cross-validation and fit, predict or mark, which are 84 % of this run. The Python run's result `hs_aug_all` stopped the same
  way, after 1,866 s, about three quarters of the way through `extract.train`. For the missing stages, see
  [the stages the full run missed](#profile-the-stages-the-full-run-missed) below.

**Export the reports, together with the Python run for comparison.** Close the VTune GUI first: while the GUI has a result open,
`vtune -report` on it fails with `Insufficient permissions`. About 1.5 min for both results:

```powershell
$PYRUN = "results\profiling\20261128-1217-base\08_vtune\hs_aug_all"     # Python run of 28 Nov, same workload
$groupings = @{ modules = "module"; functions = "function"; threads = "thread"; processes = "process"; thread_module = "thread,module" }
foreach ($res in "$VT\hs_aug_cpp_opt_all", $PYRUN) {
    vtune -report summary -r $res -format text -report-output "${res}_summary.txt"
    foreach ($name in $groupings.Keys) {
        vtune -report hotspots -r $res -group-by $groupings[$name] -format csv -csv-delimiter comma -report-output "${res}_$name.csv"
    }
}
Get-ChildItem "results\augmented_optimised\augmented_all\runs" -Directory | Sort-Object Name | Select-Object -Last 1 | ForEach-Object { Copy-Item -Recurse $_.FullName "$S\runs\" }
```

The 28 Nov exports are already next to both results.

**What to read:**

* **`*_thread_module.csv`** is the most useful view, because each kind of thread does one job. VTune names threads by
  their start address. On 28 Nov:

  | Thread name in VTune | What it is | Python run | Optimised run |
  |---|---|---|---|
  | `func@0x1400012a0` | main thread of each `python.exe`; the interpreter's is the busy one | 1,746 s: **all** the work | 438 s: the per-tile edge and shape descriptors, which still run in Python + OpenCV (`Canny`, `Sobel`, `threshold`, `findContours`), and assembling the matrix |
  | `Thread (TID …)`, no name | OpenMP workers of `cricket_features.dll` | – | 9 threads, 214–242 s each: balanced, but **38 % spin** in `ntdll.dll` |
  | `func@0x18002cd00` | threads started by Python's `threading` | – | 4 prefetch threads (2 per split), 755 s: image decode (PIL) and scikit-image's anti-aliased `resize` (scipy.ndimage, 598 s). The other 199 are the RFE forests' joblib threads: 5,979 s of scikit-learn tree building |
  | `func@0x184060af4` | OpenCV's own thread pool | 11 threads: 1 s of work, **410 s spin** | 12 threads: 22 s of work, **893 s spin** |

* **`*_modules.csv`:** in the Python run the descriptor time sits in NumPy, scikit-image (`_texture`: LBP, GLCM), `python313.dll`,
  `cv2.pyd` and scipy.ndimage. In the optimised run it moves to `cricket_features.dll`, and `python313.dll` drops from 11 % to
  0.6 % of the CPU time. The OpenMP runtime `vcomp140.dll` is the copy in `sklearn\.libs`: scikit-learn loads it first and the
  C++ library shares it. Waiting OpenMP threads show up in `ntdll.dll` (`NtDelayExecution`), not in `vcomp140.dll`. Equal CPU
  time across the workers but a high spin share means they wait for the serial step between images, not for each other.
* **`*_summary.txt`:** *Spin Time* is CPU time spent waiting: 19 % in the Python run and 17 % in the optimised one.
  The result covers several stages (see the data limit above), so the summary is an average over them.
  To look at extraction alone, select its time range on the timeline in `vtune-gui "$VT\hs_aug_cpp_opt_all"`, or profile only
  `extract` at the small size, which is the C++ counterpart of `hs_aug_extract25`:

  ```powershell
  vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_aug_opt_extract25" -- $PY -m cricket_detector extract -c configs/experiments/augmented_optimised.yaml --augmented --img 25 --profiler vtune
  ```

* **Function names inside `cricket_features.dll`:** `cpp\build.bat` builds without debug symbols. VTune then names only the
  exported functions, so nearly all the C++ time lands in `cf_extract_image` instead of being split per descriptor (LBP, Gabor, HOG, ...).
  To split it, rebuild with symbols once (same optimisation flags, so the speed is unchanged), then rerun the parity check.
  Run this in the *x64 Native Tools Command Prompt for VS*, in the repository's `cpp\` folder, after `cpp\build.bat` has run once:

  ```bat
  cl /nologo /O2 /Zi /EHsc /openmp /fp:precise /LD /Iinclude src\cricket_features.cpp /Fobuild\ /Fdbuild\ /Febuild\cricket_features.dll /link /DEBUG /OPT:REF /OPT:ICF
  ```

With Memory Integrity off (Part B), the hardware-counter view of the C++ descriptors uses the small extract workload. Its
Python counterpart is `ue_aug_extract25`:

```powershell
vtune -collect uarch-exploration -result-dir "$VT\ue_aug_opt_extract25" -- $PY -m cricket_detector extract -c configs/experiments/augmented_optimised.yaml --augmented --img 25 --profiler vtune
```

#### Profile the stages the full run missed

The SVC cross-validation and fit and the predict stage are 81 % of the optimised run, and neither full-run result contains them.
They read the `.npz` features the full run left on disk, so profile them on their own and lift the data limit.
`-data-limit=0` means no limit. Software sampling samples every 10 ms (fixed; the `sampling-interval` knob is for hardware
sampling only). The raw data does not grow with time: almost all of it is one stream of the main thread, which grows with
the Python work that thread does ([why every full run stops at the same point](#the-phase-b-run-of-30-nov-2026)).
`-discard-raw-data` deletes the raw data once the result is finalized and keeps only the database the reports read.

```powershell
vtune -collect hotspots -knob sampling-mode=sw -data-limit=0 -discard-raw-data -result-dir "$VT\hs_aug_cpp_opt_train"   -- $PY -m cricket_detector train   -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtune
vtune -collect hotspots -knob sampling-mode=sw -data-limit=0 -discard-raw-data -result-dir "$VT\hs_aug_cpp_opt_predict" -- $PY -m cricket_detector predict -c configs/experiments/augmented_optimised.yaml --augmented --img all --profiler vtune
```

`train` took 1.65 h inside the full run under VTune (RFE again, then both models), and `predict` 17 min. They overwrite the optimised run's
model bundle and predictions with the same results. Keep at least 20 GB free (`Get-PSDrive C`). During the SVC
cross-validation the work runs in 5 loky worker processes, which VTune follows as child processes.

#### Results of 28 Nov 2026

The stage comparison, the module and thread breakdowns, the check of the predictions and what to change next are in
[RESULTS_LOG.md](RESULTS_LOG.md#2026-11-28-vtune-hotspots-on-all-augmented-images-python-vs-copenmp). The learnings are in
[final/RESULTS.md](../final/RESULTS.md), section 6.2.

#### The Phase A run of 29 Nov 2026

Run `20261129-000422-run-all-928c00`, the same command with the preset now including Phase A; result
`results\profiling\20261129-0003-base\08_vtune\hs_aug_cpp_opt_all`. It took 3,236 s, and the data limit stopped the
collection after the first 1,251 s again (extract, label, RFE). The exports were made with the loop above, from a copy without
`data.0`, because the GUI had the result open. Against 28 Nov:

* OpenCV's thread pool is gone (A5: 922 s of CPU time, almost all spin), but the 9 OpenMP workers now spin 1,711 s instead of
  804 s, so the total spin is unchanged (1,739 → 1,753 s).
* The 12 worker processes of `train.models` appear as separate `python.exe` rows in `_processes.csv`, because VTune follows child
  processes. Only their first 21 s are in the profile.

Stage times and learnings: [RESULTS_LOG.md](RESULTS_LOG.md#2026-11-29-phase-a-on-all-augmented-images-7557--3236-s-same-results) and [final/RESULTS.md](../final/RESULTS.md), section 6.3.

#### The Phase B run of 30 Nov 2026

Run `20261130-165147-run-all-497ea9`, with the preset `configs/experiments/augmented_phase_b.yaml`; result
`results\profiling\20261130-1649-base\08_vtune\hs_aug_cpp_opt_all`. It took 1,706 s. The data limit stopped the collection
after 669 s, 27 s into `train.models`: the same stages as the Phase A profile, in half the time. The exports were again made
from a copy without `data.0`, because the GUI had the result open. The six reports took about 3.7 min, 1.5 min of it for
`_processes.csv`. Against the Phase A profile:

* RFE's CPU time fell 4.3× (B3), and extraction's did not change. Spin is now 32 % of the CPU time (Phase A: 17 %), and
  `NtDelayExecution` is the top function (28.9 %): the OpenMP workers waiting for the serial edge and shape step.

**Why every full-run profile stops at the same point.** The limit counts the raw data in `<result>\data.0`. In all five full
`run-all` profiles of 28–30 Nov, 908–969 MB of it is one file: the user-API collector stream of the main process's main
thread (`userapicollector-<pid>-…th.0.aux`), probably the Python frame data VTune keeps for stack stitching. The CPU
samples themselves are 0.2–22 MB. That stream grows with the main thread's work, not with time or CPU:

| Profile | Window (s) | RFE CPU in the window (s) | Main-thread stream (MB) | Stopped |
|---|---:|---:|---:|---|
| Python, 28 Nov | 1,827 | – | 969.0 | 1,827 s into `extract.train` (of 2,326 s) |
| C++/OpenMP, 28 Nov | 1,233 | 5,940 | 934.7 | 8 s into `train.cv.RandomForest` |
| Phase A, 29 Nov | 1,233 | 5,961 | 908.5 | 20 s into `train.models` |
| Phase A rerun, 29 Nov | 2,557 | 9,779 | 908.6 | 29 s into `train.models` |
| Phase B, 30 Nov | 650 | 1,386 | 908.4 | 27 s into `train.models` |

The C++ runs do the same main-thread work before training: the per-tile edge and shape loop over the same 2,858 images.
So the stream has the same size when training starts, however long the window took. The worker processes that training
starts then add 5–7 MB each (`*.jit`), which tips the total over 1,000 MB. The Python run's main thread computes every
descriptor, so it filled the stream during extraction.

**So a full `run-all` profile cannot reach the SVC with the default limit, however short the earlier stages get.** Use
`-data-limit=0 -discard-raw-data`, or profile `train` and `predict` on their own ([above](#profile-the-stages-the-full-run-missed)).
This result took 3.2 GB on disk, 2.2 GB of it the database.

Stage times, the quality gate and learnings: [RESULTS_LOG.md](RESULTS_LOG.md#2026-11-30-phase-b-on-all-augmented-images-3236--1706-s-within-the-gate)
and [final/RESULTS.md](../final/RESULTS.md), sections 6.5 and 6.6.

#### Hardware analyses from the GUI with Memory Integrity on (30 Nov 2026)

The same Phase B command ran three more times from the VTune GUI (project `iitb-hpc`), each under a hardware analysis,
while Memory Integrity was **on**. As 5a.1 expects, none of them recorded data from the CPU cores' own counters: every
core metric in the summaries reads 0 (utilisation, CPI, frequency, memory bound).

| GUI result | Analysis | Run | What it delivered |
|---|---|---|---|
| `r004hpc` | HPC Performance Characterization | `…174207-run-all-c19f24`, 1,722 s | data limit after 20 s (the sampling driver wrote 1,030 MB in 25 s); summary covers 14 s, all zeros |
| `r005ue` | Microarchitecture Exploration | `…183028-run-all-670e54`, 1,767 s | 9.4 GB of samples, all zeros; the exit spin of 5a.8 kept the collection going until Stop, 59 min in total, then 12 min of finalisation (13.3 GB) |
| `r007ps` | Performance Snapshot | `…194354-run-all-e49a36`, 2,078 s | whole run; core metrics zero, but average DRAM bandwidth 18.7 GB/s (system-wide) and GPU 3.1 % busy |

The summaries and the key log lines are in `results\profiling\20261130-1741-vtune-gui\08_vtune\` (its README maps them to the
GUI results). [final/PERFORMANCE_REPORT.md](../final/PERFORMANCE_REPORT.md) reads them (section 4.4, learnings 6.4).
**For hardware metrics, use Part B (5a.5) with a small workload and `-data-limit` raised.** With Memory Integrity on, a
hardware analysis of a full run costs a full run's time and gives nothing.

## 5a.5 Part B: hardware counters (Memory Integrity off, for this session only)

> **Security note.** Turning Memory Integrity off weakens the protection of the Windows kernel. Turn it off only for this
> session. Do not install software or browse while it is off, and turn it back on at the end (5a.6). Whether to do this at all is your decision.
> Without Part B you still have Part A and step 5. Only the compute- vs memory-bound evidence is missing.

0. Check free disk space: `Get-PSDrive C`. Hardware sampling writes hundreds of MB to a few GB per result. Keep at least
   10 GB free. On 27 Nov 2026 the full augmented run filled the disk ([final/HARDWARE.md](../final/HARDWARE.md), 3.7).
1. *Windows Security → Device security → Core isolation details → Memory integrity: **Off***, then restart.
2. Check that it is off. The list must **not** contain 2 (and not 1):

   ```powershell
   (Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard).SecurityServicesRunning
   ```

3. Run `vtune-self-checker.bat` again (5a.2 step 4). Driver-based sampling should now pass. If it still fails, try an Administrator
   PowerShell, or rerun the installer as Administrator (*Modify*) to add the sampling driver.
4. The restart cleared the variables. Set them again and point `$S` at **the same folder** as Part A:

   ```powershell
   $ErrorActionPreference = "Continue"
   $env:PATH = "C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64;$env:PATH"
   $S  = "results\profiling\<the folder from Part A>"
   $VT = "$S\08_vtune"
   $PY = (Resolve-Path .\.venv\Scripts\python.exe).Path
   ```

5. Collect:

   ```powershell
   vtune -collect uarch-exploration -result-dir "$VT\ue_aug_extract25" -- $PY -m cricket_detector extract --augmented --img 25 --profiler vtune
   vtune -collect uarch-exploration -result-dir "$VT\ue_aug_train500"  -- $PY -m cricket_detector train --augmented --img 500 --profiler vtune
   ```

   Hardware sampling produces data quickly. On `train`, VTune may stop collecting when it reaches its data limit (it prints a message)
   while the program runs on to the end. The stages run in the order `train.prepare` (CSV read) → `train.selection` (RFE) → … , so a
   shortened collection still covers the CSV read and RFE, which are the parts that matter. Note it in the summary.

   Optional extras in the same session:

   ```powershell
   # more precise hotspots with call stacks
   vtune -collect hotspots -knob sampling-mode=hw -knob enable-stack-collection=true -result-dir "$VT\hshw_aug_extract25" -- $PY -m cricket_detector extract --augmented --img 25 --profiler vtune
   # memory bandwidth actually used, compared with what the platform can deliver
   vtune -collect memory-access -result-dir "$VT\ma_aug_train500" -- $PY -m cricket_detector train --augmented --img 500 --profiler vtune
   ```

6. Export the reports:

   ```powershell
   foreach ($r in "ue_aug_extract25", "ue_aug_train500") {
       vtune -report summary  -r "$VT\$r" -format text -report-output "$VT\${r}_summary.txt"
       vtune -report hotspots -r "$VT\$r" -group-by function -format csv -csv-delimiter comma -report-output "$VT\${r}_functions.csv"
   }
   ```

   The runs are already in `final/RESULTS.md` (section 4). Copy their `run.json` into `$S\runs` as in Part A if you want them in the session folder.

**What to read in `ue_*_summary.txt`.** On a hybrid CPU, VTune reports these metrics separately for P-cores and E-cores. Read level 1,
then open the largest branch one level down. VTune flags the metrics that exceed its thresholds. Use those flags rather than fixed percentages.

| Large metric | What it means | What it means for this project |
|---|---|---|
| **Retiring** | the cores are doing useful work | compute-bound: more cores help (E2, E3a) |
| **Front-End Bound** | the cores are short of instructions; common in interpreter-heavy Python | supports removing Python-level loops (E1c, vectorising, Numba S1) |
| **Bad Speculation** | branch mispredictions | branchy code, e.g. decision-tree building in the RFE forests |
| **Back-End Bound → Core Bound** | execution units busy, or long dependency chains | compute-bound: vectorisation and more cores help |
| **Back-End Bound → Memory Bound** (L1 / L2 / L3 / DRAM) | waiting for caches or memory | memory-bound: if DRAM-bound, parallel processes share the bandwidth and scale worse; float32 (E1a) and better locality help |

Also compare the P-core and E-core rows. If the E-cores retire far fewer instructions per cycle, that explains in advance the knee
expected in the E2 / E7 scaling curves after 2 P-cores.

## 5a.6 Turn Memory Integrity back on

*Windows Security → Device security → Core isolation details → Memory integrity: **On***, then restart. Check that it is running again
(the list contains 2):

```powershell
(Get-CimInstance -Namespace root\Microsoft\Windows\DeviceGuard -ClassName Win32_DeviceGuard).SecurityServicesRunning
```

## 5a.7 Record

* **Session folder:** `08_vtune/` holds the raw result folders (`hs_*`, `ue_*`, hundreds of MB each) and the exported `*_summary.txt` and `*.csv`.
  Keep the raw folders until the report is written. The small exports are what goes into the report.
* **Bottleneck memo (5.9):** add one line per stage, for example *"`extract`: Retiring x %, Front-End Bound y %, Memory Bound z % (P-cores);
  `python313.dll` w % of CPU time"*.
* **Screenshots for the slides:** `vtune-gui "$VT\ue_aug_extract25"` opens the result. The top-down summary for both core types makes a good slide.
* **`final/RESULTS.md`:** the VTune runs appear in section 4 (*Profiled runs*) with their overhead, because of `--profiler vtune`. Put the
  compute- vs memory-bound conclusion in section 6 (*Learnings*); it is kept when the file is rebuilt.
* **Results log:** add an entry to [RESULTS_LOG.md](RESULTS_LOG.md) with the date, VTune version, Memory Integrity state, and what was collected.

## 5a.8 Troubleshooting

| Symptom | Fix |
|---|---|
| `vtune` is not recognised | `bin64` is not on the PATH in this window. A PATH change lasts only for the window it was made in, so a new window needs it again: run the `$env:PATH = ...` line from 5a.3 |
| Self-checker: driver-based sampling fails | Memory Integrity is still on (5a.5 step 2), or the sampling driver was not installed: rerun the installer as Administrator (*Modify*) |
| A hardware analysis (HPC Performance Characterization, Microarchitecture Exploration, Performance Snapshot) finishes, but every CPU metric in the summary is 0 | Memory Integrity was on (check: 5a.1). The driver collects, but no core-counter data reaches the result; only DRAM bandwidth and GPU values appear. Seen with all three on 30 Nov ([details](#hardware-analyses-from-the-gui-with-memory-integrity-on-30-nov-2026)). Use Part B (5a.5) |
| `OSError: [Errno 28] No space left on device`, or VTune stops with a disk error | The disk is full. The pipeline CSVs (about 3.7 MB per image, twice: features + labelled) and the VTune results add up. Free space (`Get-PSDrive C`), or profile a smaller `--img` |
| Error that the result folder already exists | VTune does not write into an existing result folder. Use a new `-result-dir` name or delete the old folder |
| Only `python313.dll` functions, no Python function names | VTune is older than 2026.0 (no Python 3.13 support) |
| Collection stops early with a data-limit message (`The specified data limit of 1000 MB is reached` in `<result>\log\perfrun-*.log`) while the program runs on | VTune's default `-data-limit` is 1,000 MB. Expected for `train` in Part B (5a.5 step 5). In Part A it cut all five full augmented runs of 28–30 Nov, after 11 to 43 min, the C++ ones always as training started ([why](#the-phase-b-run-of-30-nov-2026)). Add `-data-limit=0` and profile long stages on their own ([the stages the full run missed](#profile-the-stages-the-full-run-missed)) |
| `vtune -report` fails at once with `Error: 0x40000006 (Insufficient permissions) -- <result>\sqlite-db` | the VTune GUI has that result open and holds its database. Close the GUI and rerun. To keep the GUI open, copy the result without its `data.0` folder and report on the copy |
| `vtune: Error: Cannot find application file "-m"` | `$PY` is empty: variables do not carry over to a new PowerShell window, so VTune got `-- -m cricket_detector ...`. Run the session block of 5a.3 again in this window and check that `"PY = $PY"; "VT = $VT"` prints both values. With `$VT` empty, the result folder would land in the drive root (`C:\hs_...`), so delete any such folder |
| The run log ends with `Results document updated`, but VTune does not finish and `python.exe` keeps one core at 100 % | seen on 27 Nov with software sampling, and on 30 Nov under Microarchitecture Exploration (29.5 min past the run's end, 9.4 GB of samples, until Stop): after the pipeline finished, the target process stayed busy in native exit code, with the interpreter already gone and no new VTune data written. The pipeline's data is complete. From a second window run `vtune -r <result-dir> -command stop`, and if `python.exe` still does not exit, `Stop-Process -Id <pid>`. Then let VTune finalize. The exit spin appears as native time at the end of the timeline; leave it out when you read the hotspots |
| `C++ feature library not found` on the optimised preset | the DLL is not built yet: run `.\cpp\build.bat`, then `& $PY cpp\tests\test_parity.py --images 2` ([Optimised pipeline](#optimised-pipeline-copenmp-on-all-augmented-images)). A warning that the library is older than 1.1.0 means rebuild it the same way |
| `FileNotFoundError ... augmented_500\train_labeled.csv` on `aug_train500` | run `cricket-detector run-all --augmented --img 500` once without VTune first (5a.3) |
| The VTune run shows `profiler: none` in `final/RESULTS.md` | `--profiler vtune` was left off the command. Rerun with it, or ignore that row |
| Baseline `features_train.csv` changed | an `extract` ran without `--augmented`/`--img` under the default config. Rerun `cricket-detector run-all --stages extract,label` and check with `check_run.py` |

## References

* Intel VTune Profiler: [Get Started on Windows](https://www.intel.com/content/www/us/en/docs/vtune-profiler/get-started-guide/current/windows-os.html),
  [Installation on Windows](https://www.intel.com/content/www/us/en/docs/vtune-profiler/installation-guide/current/windows.html),
  [Release notes 2026 (Python 3.13 support)](https://www.intel.com/content/www/us/en/developer/articles/release-notes/vtune-profiler/2026.html)
* [Python code analysis](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/python-code-analysis.html),
  [Hotspots from the command line](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2025-4/run-basic-hotspots-analysis-command-line.html),
  [Saving and formatting reports](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/saving-and-formatting-reports.html)
* [Profiling on Hyper-V (HVCI / Credential Guard)](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/profiling-on-hyper-v.html),
  [Hybrid CPU analysis (P-core / E-core)](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/hybrid-cpu-analysis.html)

---
Next: [Step 6: HPC experiments and performance calculation](06_hpc_experiments_and_performance.md)
