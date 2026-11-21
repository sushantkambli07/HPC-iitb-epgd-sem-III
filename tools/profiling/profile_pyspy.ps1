<#
.SYNOPSIS
  Sampling profile of a cricket-detector command with py-spy (flame graph).

.DESCRIPTION
  py-spy samples the call stack ~100 times/s from outside the process: low
  overhead (~1-5 %), no code changes, and --subprocesses follows worker
  processes (needed once the process-pool / joblib backends exist).
  On Windows run the terminal as Administrator if py-spy reports access denied.

.EXAMPLE
  .\tools\profiling\profile_pyspy.ps1 -Name extract20 -CliArgs "extract --split train -o data.train_subset=20"
  .\tools\profiling\profile_pyspy.ps1 -Name train -CliArgs "train" -Format speedscope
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
$python = (Get-Command python).Source
$argList = $CliArgs -split " " | Where-Object { $_ }
Write-Host "py-spy record -> $out"
py-spy record --rate $Rate --subprocesses --format $Format --output $out -- $python -m cricket_detector @argList
Write-Host "Done. Open $out in a browser (speedscope: https://www.speedscope.app)."
