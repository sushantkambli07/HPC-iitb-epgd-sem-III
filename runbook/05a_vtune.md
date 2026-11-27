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

**The two workloads** are the same ones step 5 uses:

| Name | `cricket-detector` arguments | Why this size |
|---|---|---|
| `extract20` | `extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling` | Every image is independent and has the same size (800×600, 64 tiles), so 20 images behave like 326. The output goes to a scratch folder, so the baseline and smoke features are untouched ([5.2](05_profiling.md#52-do-not-overwrite-the-baseline-outputs)) |
| `train` | `train` (default config) | Memory behaviour depends on the size of the feature matrix (about 550 MB as float64), so do not shrink it. Training is deterministic and rewrites an identical model bundle |

**The venv's `python.exe` is a launcher.** It starts the base interpreter
(`...\Python313\python.exe`) as a child process. VTune follows child processes, so the work appears under the child
`python.exe` (and, during cross-validation, under the joblib/loky worker processes). The launcher itself shows almost no CPU time. Ignore it.

## 5a.4 Part A: Hotspots with software sampling (Memory Integrity stays on)

```powershell
vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_extract20" -- $PY -m cricket_detector extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling
vtune -collect hotspots -knob sampling-mode=sw -result-dir "$VT\hs_train" -- $PY -m cricket_detector train
```

About 1 min and 6–8 min. Then export the reports as text and CSV:

```powershell
foreach ($r in "hs_extract20", "hs_train") {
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

Copy the `run.json` of the two profiled commands into the session folder (they are always written to `results/runs/`):

```powershell
Get-ChildItem results\runs -Directory | Sort-Object Name | Select-Object -Last 2 | ForEach-Object { Copy-Item -Recurse $_.FullName "$S\runs\" }
```

## 5a.5 Part B: hardware counters (Memory Integrity off, for this session only)

> **Security note.** Turning Memory Integrity off weakens the protection of the Windows kernel. Turn it off only for this
> session. Do not install software or browse while it is off, and turn it back on at the end (5a.6). Whether to do this at all is your decision.
> Without Part B you still have Part A and step 5. Only the compute- vs memory-bound evidence is missing.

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
   vtune -collect uarch-exploration -result-dir "$VT\ue_extract20" -- $PY -m cricket_detector extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling
   vtune -collect uarch-exploration -result-dir "$VT\ue_train" -- $PY -m cricket_detector train
   ```

   Hardware sampling produces data quickly. On `train`, VTune may stop collecting when it reaches its data limit (it prints a message)
   while the program runs on to the end. The stages run in the order `train.prepare` (CSV read) → `train.selection` (RFE) → … , so a
   shortened collection still covers the CSV read and RFE, which are the parts that matter. Note it in the summary.

   Optional extras in the same session:

   ```powershell
   # more precise hotspots with call stacks
   vtune -collect hotspots -knob sampling-mode=hw -knob enable-stack-collection=true -result-dir "$VT\hshw_extract20" -- $PY -m cricket_detector extract --split train -c configs/smoke.yaml -o data.train_subset=20 -o paths.processed=data/processed/profiling
   # memory bandwidth actually used, compared with what the platform can deliver
   vtune -collect memory-access -result-dir "$VT\ma_train" -- $PY -m cricket_detector train
   ```

6. Export the reports:

   ```powershell
   foreach ($r in "ue_extract20", "ue_train") {
       vtune -report summary  -r "$VT\$r" -format text -report-output "$VT\${r}_summary.txt"
       vtune -report hotspots -r "$VT\$r" -group-by function -format csv -csv-delimiter comma -report-output "$VT\${r}_functions.csv"
   }
   Get-ChildItem results\runs -Directory | Sort-Object Name | Select-Object -Last 2 | ForEach-Object { Copy-Item -Recurse $_.FullName "$S\runs\" }
   ```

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
* **Screenshots for the slides:** `vtune-gui "$VT\ue_extract20"` opens the result. The top-down summary for both core types makes a good slide.
* **Results log:** add an entry to [RESULTS_LOG.md](RESULTS_LOG.md) with the date, VTune version, Memory Integrity state, and what was collected.

## 5a.8 Troubleshooting

| Symptom | Fix |
|---|---|
| `vtune` is not recognised | `bin64` is not on the PATH in this window. A PATH change lasts only for the window it was made in, so a new window needs it again: run the `$env:PATH = ...` line from 5a.3 |
| Self-checker: driver-based sampling fails | Memory Integrity is still on (5a.5 step 2), or the sampling driver was not installed: rerun the installer as Administrator (*Modify*) |
| Error that the result folder already exists | VTune does not write into an existing result folder. Use a new `-result-dir` name or delete the old folder |
| Only `python313.dll` functions, no Python function names | VTune is older than 2026.0 (no Python 3.13 support) |
| Collection stops early with a data-limit message | expected for `train` in Part B (5a.5 step 5) |
| Baseline `features_train.csv` changed | an `extract` ran without the smoke config and `paths.processed` override. Rerun `cricket-detector extract --split train` and check with `check_run.py` |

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
