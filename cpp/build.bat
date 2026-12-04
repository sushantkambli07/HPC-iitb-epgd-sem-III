@echo off
REM Build the C++/OpenMP feature library on Windows -> cpp\build\cricket_features.dll
REM Tries, in order: MSVC already on PATH, MSVC found via vswhere or the usual install
REM folders (VS 2022/2019, any edition incl. Build Tools), then MinGW g++ on PATH.
REM MSVC = "Visual Studio Build Tools" with the "Desktop development with C++" workload.
setlocal
cd /d "%~dp0"
if not exist build mkdir build

REM Optional: build.bat --gprof -> build\profile_driver_gprof.exe, gprof-instrumented (-pg).
REM Needs MinGW g++ (MSVC has no gprof). The DLL and the normal profile driver are not touched.
if /i "%~1"=="--gprof" goto :gprof

where cl >nul 2>nul && goto :msvc

REM 1) vswhere (ships with every Visual Studio / Build Tools installer)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VCVARS="
if exist "%VSWHERE%" (
    for /f "usebackq delims=" %%i in (`"%VSWHERE%" -all -products * -property installationPath`) do (
        if not defined VCVARS if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
)
REM 2) the usual install folders
if not defined VCVARS (
    for %%p in ("%ProgramFiles(x86)%" "%ProgramFiles%") do (
        for %%y in (2022 2019 18) do (
            for %%e in (BuildTools Community Professional Enterprise) do (
                if not defined VCVARS if exist "%%~p\Microsoft Visual Studio\%%y\%%e\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%~p\Microsoft Visual Studio\%%y\%%e\VC\Auxiliary\Build\vcvars64.bat"
            )
        )
    )
)
if defined VCVARS (
    echo [build] Using "%VCVARS%"
    call "%VCVARS%" >nul
    where cl >nul 2>nul && goto :msvc
    echo [build] vcvars64.bat ran but cl.exe is still missing - the C++ workload is probably not installed.
)

where g++ >nul 2>nul && goto :mingw

echo No C++ compiler found.
if exist "%VSWHERE%" (
    echo [diag] Visual Studio products installed - name, then folder:
    "%VSWHERE%" -all -products * -property displayName
    "%VSWHERE%" -all -products * -property installationPath
) else (
    echo [diag] Visual Studio Installer not found - Build Tools are not installed yet.
)
echo.
echo   Option 1 (recommended): install "Visual Studio Build Tools" with "Desktop development with C++"
echo            https://visualstudio.microsoft.com/visual-cpp-build-tools/
echo            Already installed? Open "Visual Studio Installer", click Modify, tick that workload.
echo   Option 2: MinGW-w64 g++ on PATH (e.g. MSYS2: pacman -S mingw-w64-ucrt-x86_64-gcc)
exit /b 1

:msvc
echo [build] MSVC
cl /nologo /O2 /EHsc /openmp /fp:precise /LD /Iinclude src\cricket_features.cpp /Fobuild\ /Febuild\cricket_features.dll
if errorlevel 1 exit /b 1
REM ship the MSVC OpenMP runtime next to the DLL so Python can load it without the VC++ redistributable
if defined VCToolsRedistDir for /d %%d in ("%VCToolsRedistDir%x64\Microsoft.VC*.OpenMP") do copy /y "%%~d\vcomp140.dll" build\ >nul
goto :done

:mingw
echo [build] MinGW g++
REM -static: bundle libgomp/libstdc++ so no extra DLLs are needed at runtime
g++ -O3 -std=c++17 -ffp-contract=off -fopenmp -shared -static -Iinclude src\cricket_features.cpp -o build\cricket_features.dll
if errorlevel 1 exit /b 1

:gprof
where g++ >nul 2>nul || (
    echo [build] --gprof needs MinGW-w64 g++ and gprof on PATH ^(MSYS2: pacman -S mingw-w64-ucrt-x86_64-gcc^)
    exit /b 1
)
echo [build] MinGW g++ with -pg ^(gprof^)
REM -fno-inline keeps each descriptor visible in the report (adds overhead: never use it for timings)
g++ -O2 -pg -fno-inline -fno-omit-frame-pointer -std=c++17 -ffp-contract=off -fopenmp -static -Iinclude tests\profile_driver.cpp src\cricket_features.cpp -o build\profile_driver_gprof.exe
if errorlevel 1 exit /b 1
echo Built cpp\build\profile_driver_gprof.exe ^(gprof-instrumented, not for timings^)
exit /b 0

:done
echo Built cpp\build\cricket_features.dll
exit /b 0
