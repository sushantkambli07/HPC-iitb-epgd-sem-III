@echo off
REM gprof profile of the C++ feature code (Windows, MinGW-w64 g++ + gprof on PATH).
REM Opt-in only: nothing else in the project builds or runs with -pg.
REM
REM Usage: cpp\gprof.bat [out_dir=results\profiles\gprof] [images=4] [repeats=3]
REM        (run.bat ^<mode^> --gprof calls this after the pipeline)
REM
REM gprof cannot profile a DLL loaded by Python, so this uses the standalone driver
REM (tests\profile_driver.cpp) on real pre-processed images. 1 thread: gprof only samples the
REM main thread. Output: ^<out_dir^>\gprof_cpp.txt (flat profile + call graph) and gmon.out.
setlocal
set "ROOT=%~dp0.."
pushd "%ROOT%" || exit /b 1
set "ROOT=%CD%"
popd
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%ROOT%\results\profiles\gprof"
set "IMAGES=%~2"
if "%IMAGES%"=="" set "IMAGES=4"
set "REPEATS=%~3"
if "%REPEATS%"=="" set "REPEATS=3"
if not defined PY (
    if exist "%ROOT%\.conda-env\python.exe" (set "PY=%ROOT%\.conda-env\python.exe") else (set "PY=python")
)
set "INPUT=%ROOT%\cpp\build\profile_input_gprof"
set "EXE=%ROOT%\cpp\build\profile_driver_gprof.exe"

where gprof >nul 2>nul || (
    echo [gprof] gprof not found - install MinGW-w64 ^(MSYS2: pacman -S mingw-w64-ucrt-x86_64-gcc^) and add its bin\ to PATH
    exit /b 1
)
if not exist "%OUT%" mkdir "%OUT%"

echo [gprof] Dumping %IMAGES% pre-processed image(s) -^> %INPUT%
"%PY%" "%ROOT%\cpp\tests\dump_images.py" --images %IMAGES% --out "%INPUT%"
if errorlevel 1 exit /b 1

call "%ROOT%\cpp\build.bat" --gprof
if errorlevel 1 exit /b 1

echo [gprof] Running instrumented driver: %IMAGES% image(s) x %REPEATS% repeats, 1 thread
pushd "%OUT%"
if exist gmon.out del gmon.out
"%EXE%" "%INPUT%" %REPEATS% 1
if errorlevel 1 (popd & exit /b 1)
gprof -b "%EXE%" gmon.out > gprof_cpp.txt
if errorlevel 1 (popd & exit /b 1)
popd
echo [gprof] Report: %OUT%\gprof_cpp.txt
exit /b 0
