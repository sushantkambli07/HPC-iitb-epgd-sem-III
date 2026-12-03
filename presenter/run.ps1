# Start the presenter app (Windows PowerShell).  Usage:  .\presenter\run.ps1 [-Port 8501] [-Install]
#   -Install   install / update the app's two extra packages (streamlit, plotly) into the project venv first
param(
    [int]$Port = 8501,
    [switch]$Install
)
# "Continue": in Windows PowerShell 5.1, native stderr would otherwise abort the script.
$ErrorActionPreference = "Continue"
$app  = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent $app
$py   = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Project venv not found at $py. Run .\scripts\setup_env.ps1 first (see presenter\README.md)." -ForegroundColor Yellow
    exit 1
}
& $py -c "import streamlit, plotly" 2>$null
$missing = ($LASTEXITCODE -ne 0)
if ($Install -or $missing) {
    Write-Host "Installing the presenter's packages (streamlit, plotly) into the project venv..."
    & $py -m pip install -r (Join-Path $app "requirements.txt")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
# Streamlit reads .streamlit/config.toml from the current folder, so start it from presenter/.
Push-Location $app
try {
    Write-Host "Presenter app: http://localhost:$Port   (Ctrl+C to stop)"
    & $py -m streamlit run app.py --server.port $Port
} finally {
    Pop-Location
}
