<#
.SYNOPSIS
  Wait until a pipeline stage starts, then attach AMD uProf to the running pipeline for N seconds.

.DESCRIPTION
  docs/hpc/PROFILING_PLAN.md section 9.5 ("Way B: attach while the pipeline is running").
  Run the pipeline in one terminal (cricket-detector run-all ...), and this script in another.
  It watches the newest results\...\runs\*\run.log for "Stage <name>: started", waits
  -SkipSeconds so the sample comes from the steady middle of the stage, finds the busy
  python.exe (the venv's python.exe is only a launcher; the interpreter doing the work is a
  child process with the most CPU time), attaches uProf with -p <PID> -d <seconds>, and writes
  report.csv. One config per attach: uProf multiplexes counters.

  Checked on this laptop (uProf 6.0): attaching to one PID needs no admin rights. For the
  cross-validation stage (worker processes) use -SystemWide from an elevated PowerShell.

.EXAMPLE
  .\tools\profiling\uprof_attach_on_stage.ps1 -Stage train.selection -Config hotspots -Seconds 120
.EXAMPLE
  .\tools\profiling\uprof_attach_on_stage.ps1 -Stage extract.train -Config pipeline_util -Seconds 60
.EXAMPLE
  .\tools\profiling\uprof_attach_on_stage.ps1 -Stage train.cv.RandomForest -Config tbp -Seconds 60 -SystemWide
#>
param(
    [string]$Stage = "train.selection",
    [ValidateSet("tbp", "hotspots", "assess", "assess_ext", "pipeline_util", "data_access", "branch", "cpi")]
    [string]$Config = "hotspots",
    [int]$Seconds = 120,
    [int]$SkipSeconds = 60,
    [string]$ResultsRoot = "results",
    [string]$OutRoot = "results\profiling\manual",
    [switch]$SystemWide,
    [string]$Cli = "C:\Program Files\AMD\AMDuProf\bin\AMDuProfCLI.exe"
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $Cli)) { throw "AMDuProfCLI not found at $Cli" }

# The run that is going on now: the newest run.log under results (any workload folder).
$since = Get-Date
Write-Host "Waiting for a run.log written after $($since.ToString('HH:mm:ss')) ..."
$log = $null
while (-not $log) {
    $log = Get-ChildItem $ResultsRoot -Recurse -Filter run.log -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -ge $since.AddMinutes(-5) } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $log) { Start-Sleep -Seconds 5 }
}
Write-Host "Watching $($log.FullName) for 'Stage $Stage`: started' ..."
$pattern = "Stage $([regex]::Escape($Stage)): started"
while (-not (Select-String -Path $log.FullName -Pattern $pattern -Quiet)) { Start-Sleep -Seconds 5 }
Write-Host "$Stage started; skipping its first $SkipSeconds s ..."
Start-Sleep -Seconds $SkipSeconds

$stamp = Get-Date -Format "HHmmss"
$out = Join-Path $OutRoot "$($Stage)_$($Config)_$stamp"
if ($SystemWide) {
    Write-Host "uProf system-wide ($Config, $Seconds s) -> $out"
    & $Cli collect --config $Config -a -d $Seconds -o $out
} else {
    $target = (Get-Process python -ErrorAction Stop | Sort-Object CPU -Descending | Select-Object -First 1)
    Write-Host "uProf attach to python.exe PID $($target.Id) (CPU $([math]::Round($target.CPU)) s), $Config, $Seconds s -> $out"
    & $Cli collect --config $Config -p $target.Id -d $Seconds -o $out
}
& $Cli report -i $out | Out-Null
Write-Host "Done: $out\report.csv  (open the folder in the uProf GUI: Import Session)"
