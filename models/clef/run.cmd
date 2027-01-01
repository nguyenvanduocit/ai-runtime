@echo off
setlocal
cd /d "%~dp0"
rem A build with the cuda feature also needs the DLLs of the CUDA toolkit.
if exist "%~dp0cuda13\bin\nvcc.exe" set "CUDA_TOOLKIT_PATH=%~dp0cuda13"
if not defined CUDA_TOOLKIT_PATH set "CUDA_TOOLKIT_PATH=%CUDA_PATH%"
if defined CUDA_TOOLKIT_PATH set "PATH=%CUDA_TOOLKIT_PATH%\bin\x64;%CUDA_TOOLKIT_PATH%\bin;%PATH%"
if not exist "target\release\clef.exe" (
    echo Run cargo build --release first.
    exit /b 1
)
"target\release\clef.exe" model %*
