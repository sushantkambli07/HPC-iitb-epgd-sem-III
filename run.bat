@echo off
REM ============================================================
REM  Cricket Object Detector - one-click runner (Windows)
REM
REM  Usage:   run.bat ^<mode^> [flags] [stages] [-o "key=value" ...]
REM
REM  Modes (which images):
REM    smoke    225 train + 56 test augmented images (~10 min baseline)   configs\smoke.yaml
REM    all      2,282 train + 576 test augmented images (~3 h baseline)    configs\experiments\augmented_baseline.yaml
REM    full     326 train + 64 test original Sem-1 images                 configs\default.yaml
REM    compare  chart: per-stage time of the newest Python vs C++ run-all
REM
REM  Optimisation flags (combine freely; none = unoptimised Python baseline):
REM    --cpp       C++/OpenMP feature extraction (cpp\ folder, built on first use)
REM    --npz       binary .npz feature tables instead of CSV
REM    --prefetch  load + resize the next 2 images in background threads
REM    --opt       shortcut for --cpp --npz --prefetch
REM    --rfe       feature-selection (RFE) forest on all cores
REM    --cache     reuse per-image features across runs (development only, never for timings)
REM    --gprof     after the pipeline, gprof-profile the C++ feature code (separate -pg build of
REM                cpp\tests\profile_driver.cpp, 1 thread) -> results\^<tag^>\profiles\gprof\gprof_cpp.txt
REM                Needs MinGW g++ + gprof on PATH. Pipeline, timings and output folder are unchanged.
REM
REM  Examples:
REM    run.bat smoke                      Python baseline, smoke size
REM    run.bat smoke --cpp                only C++/OpenMP feature extraction
REM    run.bat smoke --opt                C++/OpenMP + binary storage + prefetch
REM    run.bat all --opt                  same, on the full augmented set
REM    run.bat smoke --cpp --npz          any other combination
REM    run.bat smoke --opt train,predict  only some stages
REM    run.bat smoke -o "training.cv_n_jobs=1"   extra config overrides (keep the quotes)
REM
REM  Every combination writes to its own folders, e.g. results\smoke_cpp_npz_prefetch\,
REM  so runs never overwrite each other. Stage timings: results\^<tag^>\runs\^<run_id^>\run.json
REM
REM  First run creates .conda-env\ (Python 3.13 via Anaconda), copies images from input\
REM  into data\raw\ if needed, and creates data\raw\augmented\ for the smoke / all modes.
REM ============================================================
setlocal
cd /d "%~dp0"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=full"

REM legacy names from the earlier runner
set "LEGACY_CPP="
if /i "%MODE%"=="smoke-cpp" (set "MODE=smoke" & set "LEGACY_CPP=1")
if /i "%MODE%"=="full-cpp"  (set "MODE=full"  & set "LEGACY_CPP=1")

set "AUGMENTED="
if /i "%MODE%"=="smoke" (set "CONFIG=configs\smoke.yaml" & set "AUGMENTED=1")
if /i "%MODE%"=="all"   (set "CONFIG=configs\experiments\augmented_baseline.yaml" & set "AUGMENTED=1")
if /i "%MODE%"=="full"  set "CONFIG=configs\default.yaml"
if /i "%MODE%"=="compare" set "CONFIG=configs\default.yaml"
if not defined CONFIG (
    echo Unknown mode "%~1". Use one of: smoke, all, full, compare
    exit /b 1
)

REM ---- arguments after the mode: flags, stages, -o overrides --
set "F_CPP=%LEGACY_CPP%"
set "F_NPZ="
set "F_PREFETCH="
set "F_RFE="
set "F_CACHE="
set "F_GPROF="
set "DRY_RUN="
set "STAGES="
set "EXTRA="
shift
:parse
if "%~1"=="" goto :parsed
if /i "%~1"=="--cpp"      (set "F_CPP=1" & shift & goto :parse)
if /i "%~1"=="--npz"      (set "F_NPZ=1" & shift & goto :parse)
if /i "%~1"=="--prefetch" (set "F_PREFETCH=1" & shift & goto :parse)
if /i "%~1"=="--opt"      (set "F_CPP=1" & set "F_NPZ=1" & set "F_PREFETCH=1" & shift & goto :parse)
if /i "%~1"=="--rfe"      (set "F_RFE=1" & shift & goto :parse)
if /i "%~1"=="--cache"    (set "F_CACHE=1" & shift & goto :parse)
if /i "%~1"=="--gprof"    (set "F_GPROF=1" & shift & goto :parse)
if /i "%~1"=="--dry-run"  (set "DRY_RUN=1" & shift & goto :parse)
if /i "%~1"=="-o" goto :override
set "ARG=%~1"
if "%ARG:~0,2%"=="--" (
    echo Unknown flag "%~1". Use: --cpp --npz --prefetch --opt --rfe --cache --gprof --dry-run
    exit /b 1
)
REM stages: cmd splits "train,predict" into two arguments, so join them back with commas
if defined STAGES (set "STAGES=%STAGES%,%~1") else (set "STAGES=%~1")
shift
goto :parse
:override
set "OV=%~2"
if not defined OV (
    echo -o needs a value, e.g. -o "training.cv_n_jobs=1"
    exit /b 1
)
REM unquoted -o key=value arrives as two arguments (cmd splits on "="): join them back
echo(%OV%| find "=" >nul || (
    set "OV=%~2=%~3"
    shift
)
set "EXTRA=%EXTRA% -o "%OV%""
shift & shift
goto :parse
:parsed
if not defined STAGES set "STAGES=extract,label,train,predict,mark"

REM ---- flags -> config overrides + output folder tag ---------
set "TAG=%MODE%"
set "OPTS="
if defined F_CPP      (set "TAG=%TAG%_cpp" & set "OPTS=%OPTS% -o features.backend=cpp")
if defined F_NPZ      (set "TAG=%TAG%_npz" & set "OPTS=%OPTS% -o features.storage=npz")
if defined F_PREFETCH (set "TAG=%TAG%_prefetch" & set "OPTS=%OPTS% -o features.prefetch=2")
if defined F_RFE      (set "TAG=%TAG%_rfe" & set "OPTS=%OPTS% -o training.feature_selection.rfe_n_jobs=-1")
if defined F_CACHE    (set "TAG=%TAG%_cache" & set "OPTS=%OPTS% -o features.cache=true")
REM C++ + prefetch: leave 2 logical CPUs for the prefetch threads (same as the optimised presets)
if defined F_CPP if defined F_PREFETCH set "OPTS=%OPTS% -o features.n_threads=-2"
if "%TAG%"=="%MODE%" set "TAG=%MODE%_python"
set "OPTS=%OPTS% -o paths.processed=data/processed/%TAG% -o paths.artifacts=artifacts/%TAG% -o paths.results=results/%TAG%"

if defined DRY_RUN (
    echo [dry-run] mode=%MODE% tag=%TAG% stages=%STAGES%
    echo [dry-run] python -m cricket_detector run-all -c "%CONFIG%" --stages %STAGES% %OPTS% %EXTRA%
    if defined F_GPROF echo [dry-run] then: cpp\gprof.bat "results\%TAG%\profiles\gprof"
    exit /b 0
)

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

REM the manifest freezes the original images, so always check them with the Sem-1 config
echo [data] Verifying data\raw\ against data\manifest.json ...
"%PY%" -m cricket_detector verify-data -c configs\default.yaml
if errorlevel 1 (
    echo Dataset does not match data\manifest.json - see docs\DATA.md
    goto :fail
)

if defined AUGMENTED if not exist "data\raw\augmented\train\*.png" (
    echo [data] Creating data\raw\augmented\ from data\raw\ ^(one time, a few minutes^) ...
    "%PY%" tools\data\augment_dataset.py
    if errorlevel 1 goto :fail
)

REM ---- 3. C++ feature library (only with --cpp) --------------
if defined F_CPP (
    if not exist "cpp\build\cricket_features.dll" (
        echo [cpp] Building cpp\build\cricket_features.dll ...
        call "cpp\build.bat"
        if errorlevel 1 goto :fail
        cd /d "%~dp0"
    )
    echo [cpp] Checking C++ features against Python on 2 images ...
    "%PY%" cpp\tests\test_parity.py --images 2
    if errorlevel 1 goto :fail
)

REM ---- 4. Pipeline -------------------------------------------
echo [run] Mode: %MODE%   Config: %CONFIG%   Stages: %STAGES%
echo [run] Optimisations: cpp=%F_CPP% npz=%F_NPZ% prefetch=%F_PREFETCH% rfe=%F_RFE% cache=%F_CACHE%   (blank = off)
echo [run] Outputs: results\%TAG%\
"%PY%" -m cricket_detector run-all -c "%CONFIG%" --stages %STAGES% %OPTS% %EXTRA%
if errorlevel 1 goto :fail

REM ---- 5. gprof (only with --gprof; runs after the pipeline so its timings are unaffected) --
if defined F_GPROF (
    echo [gprof] Profiling the C++ feature code with gprof ...
    call "cpp\gprof.bat" "%~dp0results\%TAG%\profiles\gprof"
    if errorlevel 1 echo [gprof] WARN: gprof step failed - the pipeline results above are still complete.
    cd /d "%~dp0"
)

echo.
echo Done. Outputs:
echo   results\%TAG%\group_03_output.csv , results\%TAG%\evaluation\ , results\%TAG%\marked\test\
echo   Stage timings: results\%TAG%\runs\^<run_id^>\run.json
pause
exit /b 0

:fail
echo.
echo *** FAILED - see the messages above ***
pause
exit /b 1
