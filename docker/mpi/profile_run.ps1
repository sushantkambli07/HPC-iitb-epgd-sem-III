<#
.SYNOPSIS
  Profile one MPI run of the pipeline on the Docker cluster and write a Markdown report.

.DESCRIPTION
  Measures, for one run:
    * end-to-end time on the host (docker exec + mpirun + all ranks + write)
    * per-container CPU %, memory, network and disk I/O (docker stats, sampled in the background)
    * per-stage wall / CPU time and peak memory, per-rank times, load imbalance, gather (run.json)
    * optionally cProfile hotspots on every rank (-CProfile; slower, use it only for "where")
  Then runs tools/mpi/summarize_mpi_run.py, which prints the report and saves it as
  results/mpi_docker/profile_<run id>.md. Run from docker\mpi with the nodes up.

.EXAMPLE
  .\profile_run.ps1 -Serial                    # serial baseline: no MPI (note its run.json path)
.EXAMPLE
  .\profile_run.ps1 -NP 1                      # MPI on 1 rank: serial + MPI overhead
.EXAMPLE
  .\profile_run.ps1 -NP 4 -Baseline results/mpi_docker/runs/<id of the NP=1 run>/run.json
.EXAMPLE
  .\profile_run.ps1 -CProfile                  # hotspots per rank
.EXAMPLE
  .\profile_run.ps1 -Subset 32                 # quicker: 32 train + 32 test images
#>
param(
    [string]$Subset = "all",
    [int]$NP = 4,
    [string]$Stages = "extract",
    [switch]$CProfile,
    [switch]$Serial,
    [string]$Baseline = "",
    [string]$TrainImages = "",     # training-image folder relative to the repo; "" = data/raw/train
    [int]$SampleMs = 1000,
    [string[]]$Extra = @("-o", "storage.dtype=float32", "-o", "features.storage=npz")
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$out = Join-Path (Resolve-Path "..\..") "results\mpi_docker"
New-Item -ItemType Directory -Force $out | Out-Null

$running = docker compose ps --status running --services
if (-not $running) { throw "No nodes are running. Start them first: docker compose up -d" }
Write-Host "Running nodes: $($running -join ', ')"

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$statsName = "docker_stats_$stamp.csv"
$statsFile = Join-Path $out $statsName
"time,name,cpu_pct,mem_usage,mem_pct,net_io,block_io,pids" | Set-Content -Path $statsFile -Encoding utf8

$sampler = Start-Job -ArgumentList $statsFile, $SampleMs -ScriptBlock {
    param($file, $ms)
    while ($true) {
        $t = (Get-Date).ToString("HH:mm:ss")
        docker stats --no-stream --format "{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}},{{.NetIO}},{{.BlockIO}},{{.PIDs}}" |
            Where-Object { $_ -match "node" } |
            ForEach-Object { "$t,$_" } |
            Add-Content -Path $file -Encoding utf8
        Start-Sleep -Milliseconds $ms
    }
}
Start-Sleep -Seconds 3          # a few idle samples first

$profileFlag = if ($CProfile) { "1" } else { "0" }
$serialFlag = if ($Serial) { "1" } else { "0" }
$mode = if ($Serial) { "SERIAL (no MPI, 1 process on node1)" } else { "MPI, $NP rank(s)" }
$TrainImages = $TrainImages -replace '\\', '/'   # the nodes are Linux: forward slashes only
$imagesLabel = if ($TrainImages) { $TrainImages } else { "data/raw/train" }
if ($imagesLabel.TrimEnd('/') -eq "data/raw/augmented/train") {
    $imagesLabel += " (labels data/raw/augmented/annotations, test data/raw/augmented/test)"
}
Write-Host "Run: $mode  subset=$Subset train images=$imagesLabel stages=$Stages cProfile=$profileFlag extra=$($Extra -join ' ')"
$sw = [Diagnostics.Stopwatch]::StartNew()
docker compose exec -u mpiuser -e SUBSET=$Subset -e NP=$NP -e STAGES=$Stages -e PROFILE=$profileFlag -e SERIAL=$serialFlag `
    -e TRAIN_IMAGES=$TrainImages node1 bash docker/mpi/run_pipeline_mpi.sh @Extra
$exitCode = $LASTEXITCODE
$sw.Stop()
Start-Sleep -Seconds 3          # a few samples after the run
Stop-Job $sampler; Remove-Job $sampler

$wall = [math]::Round($sw.Elapsed.TotalSeconds, 2)
Write-Host ""
Write-Host "End-to-end time: $wall s (exit code $exitCode); container samples: $statsFile"
if ($exitCode -ne 0) { Write-Warning "The run failed; the report below covers what was recorded." }

$summaryArgs = @("--stats", "results/mpi_docker/$statsName", "--host-wall", "$wall")
if ($Baseline) { $summaryArgs += @("--baseline", $Baseline) }
docker compose exec -u mpiuser node1 python3 tools/mpi/summarize_mpi_run.py @summaryArgs
exit $exitCode
