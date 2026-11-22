<#
.SYNOPSIS
  Sampling profile of a cricket-detector command with py-spy (flame graph).

.DESCRIPTION
  py-spy samples the call stack ~100 times/s from outside the process: low
  overhead (~1-5 %), no code changes, and --subprocesses follows worker
  processes (needed once the process-pool / joblib backends exist).
  On Windows run the terminal as Administrator if py-spy reports access denied.

.EXAMPLE
  .\tools\profiling\profile_pyspy.ps1 -Name extract20 -CliArgs "extract --split train -c configs/smoke.yaml -o data.train_subset=20"
  .\tools\profiling\profile_pyspy.ps1 -Name train -CliArgs "train" -Format speedscope

  Profile `extract` / `label` with -c configs/smoke.yaml: under the default config they
  overwrite the full baseline feature CSVs (see runbook/05_profiling.md, section 5.2).
#>
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$CliArgs,
    [ValidateSet("flamegraph", "speedscope", "raw")][string]$Format = "flamegraph",
    [int]$Rate = 100,
    [string]$OutDir = "results/profiles"
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command py-spy -ErrorAction SilentlyContinue)) {
    throw "py-spy not found. Activate the venv and run: pip install -r requirements-hpc.txt"
}
New-Item -ItemType Directory -Force $OutDir | Out-Null
$ext = @{ flamegraph = "svg"; speedscope = "json"; raw = "txt" }[$Format]
$out = Join-Path $OutDir "$Name.pyspy.$ext"
# Prefer the project venv interpreter, so a system Python without the package is never profiled.
$venvPython = Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) ".venv\Scripts\python.exe"
$python = if (Test-Path $venvPython) { $venvPython } else { (Get-Command python).Source }
# @(...) keeps a one-word command ("train") an array; splatting a plain string passes its characters.
$argList = @($CliArgs -split " " | Where-Object { $_ })
Write-Host "py-spy record -> $out"
# Python logs to stderr; with "Stop", Windows PowerShell 5.1 aborts on the first redirected stderr line.
$ErrorActionPreference = "Continue"
py-spy record --rate $Rate --subprocesses --format $Format --output $out -- $python -m cricket_detector @argList
if ($LASTEXITCODE -ne 0) { Write-Host "py-spy / cricket-detector exited with $LASTEXITCODE"; exit $LASTEXITCODE }
Write-Host "Done. Open $out in a browser (speedscope: https://www.speedscope.app)."
