<#
.SYNOPSIS
  Run the end-to-end pipeline (extract -> label -> train -> predict -> mark).
.EXAMPLE
  .\scripts\run_pipeline.ps1                              # full baseline (~10-15 min on a laptop)
  .\scripts\run_pipeline.ps1 -Config configs/smoke.yaml   # quick check (~2 min)
  .\scripts\run_pipeline.ps1 -Stages "train,predict" -Override "training.cv_n_jobs=1"
#>
param(
    [string]$Config = "configs/default.yaml",
    [string]$Stages = "extract,label,train,predict,mark",
    [string[]]$Override = @()
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Run .\scripts\setup_env.ps1 first" }

& $py -m cricket_detector verify-data -c $Config
if ($LASTEXITCODE -ne 0) { throw "Dataset does not match data/manifest.json - see docs/DATA.md" }

$cliArgs = @("run-all", "-c", $Config, "--stages", $Stages)
foreach ($o in $Override) { $cliArgs += @("-o", $o) }
& $py -m cricket_detector @cliArgs
exit $LASTEXITCODE
