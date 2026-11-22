@echo off
REM ============================================================
REM  Cricket Object Detector - one-click runner (Windows)
REM
REM  Usage:
REM    run.bat                full baseline run (~10-20 min)
REM    run.bat smoke          quick check on a subset (~2-4 min)
REM    run.bat full-cpp       same, feature extraction in C++/OpenMP (cpp\ folder)
REM    run.bat smoke-cpp      quick check with the C++ backend
REM    run.bat compare        chart: per-stage time of the newest Python vs C++ run-all
REM                           (run "smoke" + "smoke-cpp" or "full" + "full-cpp" first)
REM    run.bat full train,predict        only some stages
REM    run.bat smoke extract,label,train,predict,mark -o training.cv_n_jobs=1
REM
REM  First run creates .conda-env\ (Python 3.13 via Anaconda),
REM  and copies images from input\ into data\raw\ if needed.
REM ============================================================
setlocal
cd /d "%~dp0"
set "MODE=%~1"

set "CONFIG=configs\default.yaml"
set "BACKEND=python"
if /i "%~1"=="smoke" set "CONFIG=configs\smoke.yaml"
if /i "%~1"=="full"  set "CONFIG=configs\default.yaml"
if /i "%~1"=="smoke-cpp" (set "CONFIG=configs\smoke.yaml" & set "BACKEND=cpp")
if /i "%~1"=="full-cpp"  (set "CONFIG=configs\default.yaml" & set "BACKEND=cpp")
set "KNOWN="
for %%m in (smoke full smoke-cpp full-cpp compare) do if /i "%~1"=="%%m" set "KNOWN=1"
if not "%~1"=="" if not defined KNOWN (
    echo Unknown mode "%~1". Use one of: smoke, full, smoke-cpp, full-cpp, compare
    exit /b 1
)
echo [run] Mode: %~1   Feature backend: %BACKEND%

set "STAGES=extract,label,train,predict,mark"
if not "%~2"=="" set "STAGES=%~2"

REM Everything after the 2nd argument is passed through (e.g. -o key=value)
set "EXTRA="
shift & shift
:collect
if "%~1"=="" goto :args_done
set "EXTRA=%EXTRA% %1"
shift
goto :collect
:args_done

set "ENV_DIR=%~dp0.conda-env"
set "PY=%ENV_DIR%\python.exe"

REM ---- 1. Environment (Anaconda, env kept inside the project) -
if exist "%ENV_DIR%\setup-ok.txt" goto :env_ready

REM Find conda: CONDA_EXE (Anaconda Prompt), PATH, then usual install folders
set "CONDA="
if defined CONDA_EXE set "CONDA=%CONDA_EXE%"
if not defined CONDA for /f "delims=" %%c in ('where conda.bat 2^>nul') do if not defined CONDA set "CONDA=%%c"
for %%d in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "C:\anaconda3") do (
    if not defined CONDA if exist "%%~d\condabin\conda.bat" set "CONDA=%%~d\condabin\conda.bat"
)
if not defined CONDA (
    echo [setup] Could not find Anaconda. Run this file from the "Anaconda Prompt" instead.
    goto :fail
)
echo [setup] Using conda: %CONDA%
echo [setup] Creating Python 3.13 environment in .conda-env\ - this takes a few minutes...
if not exist "%PY%" (
    call "%CONDA%" create -y -p "%ENV_DIR%" -c conda-forge --override-channels python=3.13 pip
    if errorlevel 1 goto :fail
)

"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements-lock.txt
if errorlevel 1 goto :fail
"%PY%" -m pip install -e ".[dev]"
if errorlevel 1 goto :fail
"%PY%" -m pip install -r requirements-hpc.txt || echo [setup] WARN: HPC extras failed - mpi4py needs Microsoft MPI, see tools\mpi\README.md
"%PY%" tools\system\check_environment.py --skip-mpi
echo ok> "%ENV_DIR%\setup-ok.txt"
echo [setup] Environment ready.

:env_ready
REM Make the env's DLLs (OpenBLAS etc.) visible without "conda activate"
set "PATH=%ENV_DIR%;%ENV_DIR%\Library\bin;%ENV_DIR%\Scripts;%PATH%"

REM ---- compare mode: chart of the two newest runs, then stop ---
if /i "%MODE%"=="compare" (
    "%PY%" tools\analysis\compare_backends.py
    if errorlevel 1 goto :fail
    start "" "results\analysis\backend_comparison.png"
    pause
    exit /b 0
)

REM ---- 2. Data -----------------------------------------------
if not exist "data\raw\train\*.png" (
    if not exist "input\train_images" (
        echo [data] No images in data\raw\ and no input\ folder found.
        echo        Copy the Sem-1 group_03\input folder into this project, then run again.
        goto :fail
    )
    echo [data] Copying images from input\ into data\raw\ ...
    "%PY%" -m cricket_detector prepare-data --train-source input\train_images --test-source input\test_images
    if errorlevel 1 goto :fail
)

echo [data] Verifying dataset against data\manifest.json ...
"%PY%" -m cricket_detector verify-data -c "%CONFIG%"
if errorlevel 1 (
    echo Dataset does not match data\manifest.json - see docs\DATA.md
    goto :fail
)

REM ---- 3. C++ feature library (only for *-cpp modes) ----------
if /i "%BACKEND%"=="cpp" (
    if not exist "cpp\build\cricket_features.dll" (
        echo [cpp] Building cpp\build\cricket_features.dll ...
        call "cpp\build.bat"
        if errorlevel 1 goto :fail
        cd /d "%~dp0"
    )
    echo [cpp] Checking C++ features against Python on 2 images ...
    "%PY%" cpp\tests\test_parity.py --images 2
    if errorlevel 1 goto :fail
    set "EXTRA=-o features.backend=cpp %EXTRA%"
)

REM ---- 4. Pipeline -------------------------------------------
echo [run] Config: %CONFIG%   Backend: %BACKEND%   Stages: %STAGES%
"%PY%" -m cricket_detector run-all -c "%CONFIG%" --stages %STAGES% %EXTRA%
if errorlevel 1 goto :fail

echo.
echo Done. Outputs:
if /i "%CONFIG%"=="configs\smoke.yaml" (
    echo   results\smoke\group_03_output.csv , results\smoke\evaluation\ , results\smoke\marked\test\
) else (
    echo   results\group_03_output.csv , results\evaluation\ , results\marked\test\
)
echo   Stage timings: results\...\runs\^<run_id^>\run.json
pause
exit /b 0

:fail
echo.
echo *** FAILED - see the messages above ***
pause
exit /b 1
