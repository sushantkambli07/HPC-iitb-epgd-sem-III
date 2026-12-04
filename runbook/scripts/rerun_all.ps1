<#
.SYNOPSIS
  Rerun the whole project and collect the evidence in one go (Windows PowerShell).

.DESCRIPTION
  Steps, in order (each one stops the script if it fails):
    1. preflight      - is the machine in benchmark condition? (information only)
    2. environment    - packages, data, profilers           (tools/system/check_environment.py)
    3. data freeze    - images match data/manifest.json     (cricket-detector verify-data)
    4. tests          - 30 pytest tests                      (-SkipTests to skip)
    5. smoke run      - 60 images end to end + quality gate  (-SkipSmoke to skip)
    6. full run       - 326 + 64 images end to end + gate    (-SkipFull to skip)
    7. system info    - hardware/software table for the report
    8. stage breakdown- where the time went in the newest full run

  See runbook/03_run_pipeline.md for what each step writes and how to read it.

.EXAMPLE
  .\runbook\scripts\rerun_all.ps1                       # everything (~25-35 min on the i7-1355U laptop)
  .\runbook\scripts\rerun_all.ps1 -SkipFull             # checks + tests + smoke (~5 min)
  .\runbook\scripts\rerun_all.ps1 -SkipTests -SkipSmoke # only the full run + reports
  .\runbook\scripts\rerun_all.ps1 -SaveReference        # also freeze the full run as the quality reference
#>
param(
    [switch]$SkipTests,
    [switch]$SkipSmoke,
    [switch]$SkipFull,
    [switch]$SaveReference
)
# "Continue", not "Stop": Python logs to stderr, and Windows PowerShell 5.1 turns redirected
# stderr into errors. Failures are detected from exit codes instead.
$ErrorActionPreference = "Continue"
$repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "No .venv found. Run .\scripts\setup_env.ps1 -Locked first (runbook/01_setup_environment.md)." -ForegroundColor Red
    exit 1
}

$script:summary = @()
function Invoke-Step {
    param([string]$Title, [scriptblock]$Action)
    Write-Host ""
    Write-Host "=== $Title ===" -ForegroundColor Cyan
    $start = Get-Date
    $global:LASTEXITCODE = 0
    & $Action
    $code = $LASTEXITCODE
    $secs = [math]::Round(((Get-Date) - $start).TotalSeconds, 0)
    if ($code -ne 0) {
        Write-Host "--- $Title FAILED (exit $code) after $secs s" -ForegroundColor Red
        $script:summary += "FAIL  $Title ($secs s)"
        $script:summary | ForEach-Object { Write-Host $_ }
        exit $code
    }
    Write-Host "--- $Title OK in $secs s" -ForegroundColor Green
    $script:summary += "OK    $Title ($secs s)"
}

$t0 = Get-Date
Invoke-Step "1. Preflight (information only)" { & $py runbook/scripts/preflight.py }
Invoke-Step "2. Environment check" { & $py tools/system/check_environment.py --skip-mpi }
Invoke-Step "3. Data freeze (verify-data)" { & $py -m cricket_detector verify-data }
if (-not $SkipTests) {
    Invoke-Step "4. Tests (pytest)" { & $py -m pytest -q }
}
if (-not $SkipSmoke) {
    Invoke-Step "5a. Smoke run (configs/smoke.yaml)" { & $py -m cricket_detector run-all -c configs/smoke.yaml }
    Invoke-Step "5b. Smoke quality gate" { & $py runbook/scripts/check_run.py -c configs/smoke.yaml }
}
if (-not $SkipFull) {
    Invoke-Step "6a. Full run (configs/default.yaml)" { & $py -m cricket_detector run-all }
    if ($SaveReference) {
        Invoke-Step "6b. Full quality gate + save reference" { & $py runbook/scripts/check_run.py --save-reference }
    } else {
        Invoke-Step "6b. Full quality gate" { & $py runbook/scripts/check_run.py }
    }
}
Invoke-Step "7. System info (results/system/)" { & $py tools/system/collect_system_info.py }
if (Test-Path "results/runs") {
    $hasFull = Get-ChildItem "results/runs" -Directory -Filter "*-run-all-*" -ErrorAction SilentlyContinue
    if ($hasFull) {
        Invoke-Step "8. Stage breakdown of the newest full run" { & $py tools/analysis/stage_breakdown.py --latest run-all --plot }
    }
}

$total = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
Write-Host ""
Write-Host "=== Summary ($total min) ===" -ForegroundColor Cyan
$script:summary | ForEach-Object { Write-Host $_ }
Write-Host "Every run is already in final/RESULTS.md; add the machine state to runbook/RESULTS_LOG.md (see runbook/03_run_pipeline.md, section 3.7)."
