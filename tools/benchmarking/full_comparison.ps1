<#
.SYNOPSIS
  Full-pipeline benchmark on THIS machine: Sem-1 baseline vs every adopted optimisation.

.DESCRIPTION
  One command for the report's "baseline vs post-modification" evidence, runnable on any group laptop
  (AMD or Intel, any core count):
    1. builds the C++/OpenMP library if it is missing or older than v1.1 (cpp\build.bat)
    2. records the hardware / software (tools/system/collect_system_info.py)
    3. runs run-all with configs/default.yaml                (baseline: Python features, CSV, serial)
    4. runs run-all with configs/experiments/optimised.yaml  (C++ v1.1, all-but-2 threads, prefetch,
       .npz, parallel RFE; cache OFF so real compute is measured)
    5. writes per-stage tables and charts (tools/analysis/profile_charts.py, stage_breakdown.py)
    6. checks the optimised run is correct: same F1 and a byte-identical group_03_output.csv
  Everything goes to results/full/<Label>/ (git-ignored). Close other heavy apps first; the baseline needs
  ~3 GB of RAM while it parses the 1.2 GB CSV. Full data takes ~30-40 min in total on a 15 W laptop.

.EXAMPLE
  .\tools\benchmarking\full_comparison.ps1 -Label intel-i7-1355u
  .\tools\benchmarking\full_comparison.ps1 -Label ryzen-3500u -Smoke      # 66-image subset, ~10 min
  .\tools\benchmarking\full_comparison.ps1 -Label x -SkipBaseline         # re-measure the optimised run only
  .\tools\benchmarking\full_comparison.ps1 -Label x -Override "training.feature_selection.rfe_n_jobs=4"   # less RAM
#>
param(
    [string]$Label = "this-laptop",
    [switch]$Smoke,
    [switch]$SkipBaseline,
    [string]$Python = "",
    [string[]]$Override = @()    # extra -o settings for the optimised run, e.g. training.feature_selection.rfe_n_jobs=4
)
# Not "Stop": Windows PowerShell 5.1 turns any stderr line of a native program (Python logging writes to
# stderr) into a terminating error. Native steps are checked through their exit codes instead.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent)   # repository root

# ---- Python: explicit, then the repo's venv, then a conda env, then PATH ---------------------------
if (-not $Python) {
    foreach ($candidate in @(".\.venv\Scripts\python.exe", ".\.conda-env\python.exe")) {
        if (Test-Path $candidate) { $Python = (Resolve-Path $candidate).Path; break }
    }
}
if (-not $Python) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { throw "Python not found: pass -Python <path to python.exe>" }
    $Python = $cmd.Source
}
$env:PYTHONPATH = (Resolve-Path ".\src").Path
Write-Host "[setup] Python: $Python"

$out = "results/full/$Label"
New-Item -ItemType Directory -Force $out | Out-Null
$baseCfg = if ($Smoke) { "configs/smoke.yaml" } else { "configs/default.yaml" }
$optCfg = if ($Smoke) { "configs/experiments/smoke_optimised.yaml" } else { "configs/experiments/optimised.yaml" }

# ---- 1. C++ library ---------------------------------------------------------------------------------
& $Python tools/benchmarking/full_comparison_check.py library
if ($LASTEXITCODE -ne 0) {
    Write-Host "[build] C++ library missing or older than v1.1 -> cpp\build.bat"
    cmd /c "cpp\build.bat"
    if ($LASTEXITCODE -ne 0) { throw "C++ build failed; install VS Build Tools (Desktop development with C++)" }
    & $Python tools/benchmarking/full_comparison_check.py library
    if ($LASTEXITCODE -ne 0) { throw "C++ library still not usable after the build" }
}

# ---- 2. hardware / software ---------------------------------------------------------------------------
& $Python tools/system/collect_system_info.py --out "$out/system"
if ($LASTEXITCODE -ne 0) { Write-Warning "collect_system_info.py failed; fill the hardware table by hand" }

# ---- 3 + 4. the two pipelines -------------------------------------------------------------------------
function Invoke-Run([string]$name, [string]$config, [string[]]$extra = @()) {
    Write-Host "[run] $name ($config) ..."
    $runArgs = @("-m", "cricket_detector", "run-all", "-c", $config,
                 "-o", "paths.processed=data/processed/full_$($Label)_$name",
                 "-o", "paths.artifacts=artifacts/full_$($Label)_$name",
                 "-o", "paths.results=$out/$name")
    foreach ($o in $extra) { $runArgs += @("-o", $o) }
    $watch = [Diagnostics.Stopwatch]::StartNew()
    # Start-Process gives separate log files and a real exit code (the pipeline logs to stderr).
    $proc = Start-Process -FilePath $Python -ArgumentList $runArgs -NoNewWindow -Wait -PassThru `
        -RedirectStandardError "$out/$name.log" -RedirectStandardOutput "$out/$name.stdout.log"
    if ($proc.ExitCode -ne 0) { throw "$name run failed (exit $($proc.ExitCode)), see $out/$name.log" }
    Write-Host ("[run] {0} finished in {1:n1} s" -f $name, $watch.Elapsed.TotalSeconds)
}
if (-not $SkipBaseline) { Invoke-Run "base" $baseCfg }
Invoke-Run "opt" $optCfg $Override

# ---- 5 + 6. analysis and correctness ------------------------------------------------------------------
$baseJson = Get-ChildItem "$out/base/runs/*/run.json" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
$optJson = Get-ChildItem "$out/opt/runs/*/run.json" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
if (-not $baseJson) { throw "No baseline run.json in $out/base; run once without -SkipBaseline" }
if (-not $optJson) { throw "No optimised run.json in $out/opt" }
New-Item -ItemType Directory -Force "$out/analysis" | Out-Null
& $Python tools/analysis/profile_charts.py $baseJson.FullName $optJson.FullName --out "$out/analysis"
if ($LASTEXITCODE -ne 0) { throw "profile_charts.py failed" }
& $Python tools/analysis/stage_breakdown.py $baseJson.FullName $optJson.FullName > "$out/analysis/stage_breakdown.txt"

& $Python tools/benchmarking/full_comparison_check.py verify $baseJson.FullName $optJson.FullName `
    "$out/base/group_03_output.csv" "$out/opt/group_03_output.csv"
if ($LASTEXITCODE -ne 0) { Write-Warning "Optimised results differ from the baseline - investigate before reporting." }
Write-Host "[done] Results, charts and system info in $out"
