<#
.SYNOPSIS
  Create the project virtual environment and install the package (Windows).
.EXAMPLE
  .\scripts\setup_env.ps1                 # Python 3.13 (default)
  .\scripts\setup_env.ps1 -Python 3.12 -Locked
#>
param(
    [string]$Python = "3.13",
    [switch]$Locked,      # install the exact tested versions from requirements-lock.txt
    [switch]$NoHpc        # skip profilers / mpi4py
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv with Python $Python"
    py -$Python -m venv .venv
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
if ($Locked) { & $py -m pip install -r requirements-lock.txt }
& $py -m pip install -e ".[dev]"
if (-not $NoHpc) { & $py -m pip install -r requirements-hpc.txt }

& $py -m cricket_detector --version
& $py tools/system/check_environment.py --skip-mpi
Write-Host "`nActivate with: .\.venv\Scripts\Activate.ps1"
