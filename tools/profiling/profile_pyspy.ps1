<#
.SYNOPSIS
  Sampling profile of a cricket-detector command with py-spy (flame graph).

.DESCRIPTION
  py-spy samples the call stack ~100 times/s from outside the process: low
  overhead (~1-5 %), no code changes, and --subprocesses follows worker
  processes (needed once the process-pool / joblib backends exist).
  On Windows run the terminal as Administrator if py-spy reports access denied.

.EXAMPLE
  .\tools\profiling\profile_pyspy.ps1 -Name aug_extract25 -CliArgs "extract --augmented --img 25"
  .\tools\profiling\profile_pyspy.ps1 -Name aug_e2e500 -CliArgs "run-all --augmented --img 500"
  .\tools\profiling\profile_pyspy.ps1 -Name aug_train500 -CliArgs "train --augmented --img 500" -Format speedscope

  Every dataset + size other than the full default set writes to its own folders
  (e.g. results/augmented_500), so profiling never overwrites the baseline outputs.
  The run is labelled profiler=py-spy in its run.json, summary.md and final/RESULTS.md.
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
# The child inherits this: cricket-detector records profiler=py-spy in run.json and final/RESULTS.md.
$previousProfiler = $env:CRICKET_PROFILER
$env:CRICKET_PROFILER = "py-spy"
try {
    py-spy record --rate $Rate --subprocesses --format $Format --output $out -- $python -m cricket_detector @argList
    $code = $LASTEXITCODE
} finally {
    $env:CRICKET_PROFILER = $previousProfiler
}
if ($code -ne 0) { Write-Host "py-spy / cricket-detector exited with $code"; exit $code }
Write-Host "Done. Open $out in a browser (speedscope: https://www.speedscope.app)."
