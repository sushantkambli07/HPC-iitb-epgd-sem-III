@echo off
rem Start the presenter app (Windows, double-click or cmd).  Usage:  presenter\run.bat [port]
setlocal
set "APP=%~dp0"
set "PY=%APP%..\.venv\Scripts\python.exe"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8501"
if not exist "%PY%" (
  echo Project venv not found at %PY%. Run scripts\setup_env.ps1 first ^(see presenter\README.md^).
  exit /b 1
)
"%PY%" -c "import streamlit, plotly" 2>nul || "%PY%" -m pip install -r "%APP%requirements.txt" || exit /b 1
rem Streamlit reads .streamlit\config.toml from the current folder, so start it from presenter\.
pushd "%APP%"
echo Presenter app: http://localhost:%PORT%   (Ctrl+C to stop)
"%PY%" -m streamlit run app.py --server.port %PORT%
popd
endlocal
