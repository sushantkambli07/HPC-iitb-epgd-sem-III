<#
.SYNOPSIS
  Run the profiling phases of docs/hpc/PROFILING_PLAN.md (section 6) in order, unattended.

.DESCRIPTION
  Phases (each one can be run alone with -Phases):
    A  machine facts and roofs (system info, power plan, STREAM triad + GEMM)            ~5 min
    B  W2 timed baseline (1 warm-up + 3 repeats) + one run under the resource monitor   ~50 min
    C  which functions: py-spy on W2; cProfile, memory on W1; line_profiler, descriptors ~25 min
    D  why: uProf CLI configs on W1; PCM counters on W2 + per-stage join                ~25 min
    E  scaling: RFE thread sweep (E3a) and data-size sweep (E0-scale) on W2             ~75 min
    F  the full 2,282-image run (W3) under the resource monitor + PCM                   ~3.5 h
    G  charts from everything above (make_charts.py, uprof_charts.py)                    ~1 min

  Every step is timed and appended to results\profiling\suite_log.csv
  (phase, step, started, ended, seconds, exit code), and the console shows [n/N] progress.
  Every pipeline run also writes its own steps.csv and a row per stage to
  results\timings\step_log.csv (the step log, plan section 10.2).

  Workloads (plan section 4):
    W1  40 train + 10 test images, own folders            (heavy profilers)
    W2  326 original train + 64 test images, own folders  (timed baseline, sweeps)
    W3  2,282 + 576 augmented images, default folders     (the full run)

.EXAMPLE
  .\tools\profiling\profile_suite.ps1                      # A..G
  .\tools\profiling\profile_suite.ps1 -Phases B,C,D        # only these
  .\tools\profiling\profile_suite.ps1 -Phases F -SkipW3Extract   # reuse W3 features already on disk
#>
param(
    [string[]]$Phases = @("A", "B", "C", "D", "E", "F", "G"),
    [int]$Repeats = 3,
    [int]$SweepRepeats = 2,
    [switch]$WithThreadSweeps,     # also E3d (BLAS threads) and E4 (nested parallelism): +3 h
    [switch]$SkipW3Extract         # Phase F: reuse the W3 features and labels in data\processed
)
$ErrorActionPreference = "Continue"
# "powershell -File ... -Phases B,C" passes one string "B,C"; accept both forms.
$Phases = @($Phases | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim().ToUpper() } | Where-Object { $_ })
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root
$Py   = Join-Path $Root ".venv\Scripts\python.exe"
$Cd   = Join-Path $Root ".venv\Scripts\cricket-detector.exe"
$Cli  = "C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe"
$PySpy = Join-Path $Root ".venv\Scripts\py-spy.exe"

$W1 = @("-o","data.train_subset=40","-o","data.test_subset=10",
        "-o","paths.processed=data/processed/w1","-o","paths.artifacts=artifacts/w1","-o","paths.results=results/w1")
$W2 = @("-o","data.test_subset=64",
        "-o","paths.processed=data/processed/w2","-o","paths.artifacts=artifacts/w2","-o","paths.results=results/w2")
$W3 = @("-o","paths.annotations=data/raw/augmented_annotations")

$SuiteLog = Join-Path $Root "results\profiling\suite_log.csv"
New-Item -ItemType Directory -Force (Split-Path $SuiteLog) | Out-Null
if (-not (Test-Path $SuiteLog)) { "phase,step,started,ended,seconds,exit_code" | Out-File $SuiteLog -Encoding utf8 }

$script:Steps = @()
function Add-Step([string]$Phase, [string]$Name, [scriptblock]$Body) {
    if ($Phases -contains $Phase) { $script:Steps += [pscustomobject]@{ Phase = $Phase; Name = $Name; Body = $Body } }
}

# ---------------------------------------------------------------- Phase A
Add-Step "A" "system info" { & $Py tools/system/collect_system_info.py }
Add-Step "A" "power plan" {
    New-Item -ItemType Directory -Force results\profiling\A | Out-Null
    powercfg /getactivescheme | Tee-Object results\profiling\A\power_plan.txt
}
Add-Step "A" "machine roofs" { & $Py tools/analysis/machine_roofs.py --out results/profiling/A/machine_roofs.json }

# ---------------------------------------------------------------- Phase B
Add-Step "B" "W2 timed baseline (warm-up + repeats)" {
    $env:CRICKET_WORKLOAD = "W2"
    & $Py tools/benchmarking/run_benchmark.py --experiment B0-W2 --label "baseline W2" --command run-all `
        @W2 --repeats $Repeats --warmup 1
}
Add-Step "B" "W2 under the resource monitor" {
    $env:CRICKET_WORKLOAD = "W2"
    & $Py tools/monitoring/resource_monitor.py --name w2 --out results/profiling/B -- $Cd run-all @W2
}

# ---------------------------------------------------------------- Phase C
Add-Step "C" "py-spy on W2 (all processes)" {
    $env:CRICKET_WORKLOAD = "W2-pyspy"
    New-Item -ItemType Directory -Force results\profiling\C | Out-Null
    & $PySpy record --subprocesses --rate 50 --format speedscope -o results/profiling/C/w2.pyspy.json -- $Cd run-all @W2
}
Add-Step "C" "cProfile on W1" {
    $env:CRICKET_WORKLOAD = "W1-cprofile"
    & $Py tools/profiling/profile_cprofile.py --name w1_runall --out results/profiling/C -- run-all @W1
}
Add-Step "C" "line_profiler (descriptors, 10 images)" {
    & $Py tools/profiling/profile_lines.py --images 10 --out results/profiling/C/lines_extract.txt
}
Add-Step "C" "descriptor benchmark (20 images)" {
    & $Py tools/profiling/descriptor_benchmark.py --images 20 --out results/profiling/C/descriptor_benchmark
}
Add-Step "C" "memory profile on W1" {
    $env:CRICKET_WORKLOAD = "W1-memory"
    & $Py tools/profiling/profile_memory.py --name w1_runall --out results/profiling/C -- run-all @W1
}

# ---------------------------------------------------------------- Phase D
# .venv\Scripts\python.exe is only a launcher: it starts the real interpreter as a child and waits,
# and uProf's launch mode samples the launcher (a session full of ntdll.dll). So uProf launches the
# base interpreter itself, with the variable the launcher sets, which makes it use the venv.
$BasePy = (& $Py -c "import sys; print(sys._base_executable)").Trim()
foreach ($cfg in "assess", "hotspots", "pipeline_util", "data_access", "branch") {
    $c = $cfg
    # phase "DU" = only the uProf part of D (re-runnable on its own)
    $ph = if ($Phases -contains "DU") { "DU" } else { "D" }
    Add-Step $ph "uProf $c on W1" {
        $env:CRICKET_WORKLOAD = "W1-uprof-$c"
        $env:__PYVENV_LAUNCHER__ = $Py
        $out = "results\profiling\D\uprof_$c"
        if (Test-Path $out) { Remove-Item -Recurse -Force $out }
        & $Cli collect --config $c -o $out $BasePy -m cricket_detector run-all @W1
        & $Cli report -i $out | Out-Null
        Remove-Item Env:\__PYVENV_LAUNCHER__ -ErrorAction SilentlyContinue
    }.GetNewClosure()
}
# hotspots again with call stacks (-g): the GUI call graph / flame graph (screenshot U3) needs them
$ph = if ($Phases -contains "DU") { "DU" } else { "D" }
Add-Step $ph "uProf hotspots + call stacks on W1" {
    $env:CRICKET_WORKLOAD = "W1-uprof-callgraph"
    $env:__PYVENV_LAUNCHER__ = $Py
    $out = "results\profiling\D\uprof_hotspots_callgraph"
    if (Test-Path $out) { Remove-Item -Recurse -Force $out }
    & $Cli collect --config hotspots -g -o $out $BasePy -m cricket_detector run-all @W1
    & $Cli report -i $out | Out-Null
    Remove-Item Env:\__PYVENV_LAUNCHER__ -ErrorAction SilentlyContinue
}
Add-Step "D" "PCM counters on W2" {
    $env:CRICKET_WORKLOAD = "W2-pcm"
    & $Py tools/profiling/pcm_run.py --name w2 -- cricket-detector run-all @W2
    $run = Get-ChildItem results\w2\runs -Directory | Sort-Object LastWriteTime | Select-Object -Last 1
    & $Py tools/profiling/pcm_stage_join.py results/profiling/pcm/w2 $run.FullName
}

# ---------------------------------------------------------------- Phase E
Add-Step "E" "E3a: RFE threads 1..12 (strong scaling)" {
    $env:CRICKET_WORKLOAD = "W2-E3a"
    & $Py tools/benchmarking/run_benchmark.py --catalog E3a @W2 --repeats $SweepRepeats --warmup 0
}
Add-Step "E" "E0-scale: 40..326 images (problem size)" {
    $env:CRICKET_WORKLOAD = "W2-E0scale"
    $scale = @("-o","data.test_subset=64","-o","paths.processed=data/processed/w2scale",
               "-o","paths.artifacts=artifacts/w2scale","-o","paths.results=results/w2scale")
    & $Py tools/benchmarking/run_benchmark.py --catalog E0-scale @scale --repeats $SweepRepeats --warmup 0
}
if ($WithThreadSweeps) {
    Add-Step "E" "E3d: BLAS/OpenMP threads" {
        $env:CRICKET_WORKLOAD = "W2-E3d"
        & $Py tools/benchmarking/run_benchmark.py --catalog E3d @W2 --repeats $SweepRepeats --warmup 0
    }
    Add-Step "E" "E4: nested parallelism" {
        $env:CRICKET_WORKLOAD = "W2-E4"
        & $Py tools/benchmarking/run_benchmark.py --catalog E4 @W2 --repeats $SweepRepeats --warmup 0
    }
}

# ---------------------------------------------------------------- Phase F
Add-Step "F" "W3 full run (2,282 images) under monitor + PCM" {
    $env:CRICKET_WORKLOAD = "W3"
    $stages = if ($SkipW3Extract) { @("--stages", "train,predict,mark") } else { @() }
    & $Py tools/monitoring/resource_monitor.py --name w3 --interval 2 --out results/profiling/F -- `
        $Py tools/profiling/pcm_run.py --name w3 --metrics "ipc,fp,cache_fills" --interval 8000 -- `
        cricket-detector run-all @stages @W3
    $run = Get-ChildItem results\runs -Directory | Sort-Object LastWriteTime | Select-Object -Last 1
    & $Py tools/profiling/pcm_stage_join.py results/profiling/pcm/w3 $run.FullName
}

# ---------------------------------------------------------------- Phase G
Add-Step "G" "charts" {
    $mon = @()
    if (Test-Path results\profiling\B\w2\samples.csv) { $mon += @("--monitor", "W2=results/profiling/B/w2") }
    if (Test-Path results\profiling\F\w3\samples.csv) { $mon += @("--monitor", "W3=results/profiling/F/w3") }
    $pcm = if (Test-Path results\profiling\pcm\w2\stage_counters.csv) { @("--pcm", "results/profiling/pcm/w2") } else { @() }
    & $Py tools/analysis/make_charts.py @mon @pcm --cprofile results/profiling/C/w1_runall.prof `
        --pyspy results/profiling/C/w2.pyspy.json --descriptors results/profiling/C/descriptor_benchmark.csv
}
Add-Step "G" "uProf charts (C12, from the Phase D report.csv files)" {
    & $Py tools/analysis/uprof_charts.py --sessions results/profiling/D
}

# ---------------------------------------------------------------- run
$n = $script:Steps.Count
$suiteStart = Get-Date
Write-Host "Profiling suite: $n step(s), phases $($Phases -join ','), log $SuiteLog"
for ($i = 0; $i -lt $n; $i++) {
    $s = $script:Steps[$i]
    $t0 = Get-Date
    $elapsed = [int]((Get-Date) - $suiteStart).TotalMinutes
    Write-Host ""
    Write-Host ("==== [{0}/{1}] Phase {2}: {3}   (suite running {4} min, started {5:HH:mm:ss})" -f ($i + 1), $n, $s.Phase, $s.Name, $elapsed, $t0)
    $global:LASTEXITCODE = 0
    try { & $s.Body; $code = $LASTEXITCODE } catch { Write-Warning $_; $code = -1 }
    $t1 = Get-Date
    $secs = [math]::Round(($t1 - $t0).TotalSeconds, 1)
    ('"{0}","{1}",{2:s},{3:s},{4},{5}' -f $s.Phase, $s.Name, $t0, $t1, $secs, $code) | Out-File $SuiteLog -Append -Encoding utf8
    Write-Host ("==== [{0}/{1}] done in {2} s (exit {3})" -f ($i + 1), $n, $secs, $code)
}
Remove-Item Env:\CRICKET_WORKLOAD -ErrorAction SilentlyContinue
Write-Host ("Suite finished in {0:N0} min. Step times: {1}" -f ((Get-Date) - $suiteStart).TotalMinutes, $SuiteLog)
