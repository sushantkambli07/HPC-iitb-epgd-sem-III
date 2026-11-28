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
| `OSError: [Errno 28] No space left on device`, or VTune stops with a disk error | The disk is full. The pipeline CSVs (about 3.7 MB per image, twice: features + labelled) and the VTune results add up. Free space (`Get-PSDrive C`), or profile a smaller `--img` |
| Error that the result folder already exists | VTune does not write into an existing result folder. Use a new `-result-dir` name or delete the old folder |
| Only `python313.dll` functions, no Python function names | VTune is older than 2026.0 (no Python 3.13 support) |
| Collection stops early with a data-limit message | expected for `train` in Part B (5a.5 step 5) |
| `vtune: Error: Cannot find application file "-m"` | `$PY` is empty: variables do not carry over to a new PowerShell window, so VTune got `-- -m cricket_detector ...`. Run the session block of 5a.3 again in this window and check that `"PY = $PY"; "VT = $VT"` prints both values. With `$VT` empty, the result folder would land in the drive root (`C:\hs_...`), so delete any such folder |
| The run log ends with `Results document updated`, but VTune does not finish and `python.exe` keeps one core at 100 % | seen on 27 Nov with software sampling: after the pipeline finished, the target process stayed busy in native exit code, with the interpreter already gone and no new VTune data written. The pipeline's data is complete. From a second window run `vtune -r <result-dir> -command stop`, and if `python.exe` still does not exit, `Stop-Process -Id <pid>`. Then let VTune finalize. The exit spin appears as native time at the end of the timeline; leave it out when you read the hotspots |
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
