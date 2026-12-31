# Prepares and builds TinyASR for NVIDIA CUDA in cuda/. Everything stays in this folder.
# Run it in a Developer PowerShell for x64 with CUDA_TOOLKIT_PATH and LIBCLANG_PATH set.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $PSScriptRoot
if (-not $env:CUDA_TOOLKIT_PATH) { throw 'Set CUDA_TOOLKIT_PATH to a CUDA 13 toolkit' }
if (-not (Get-Command patch -ErrorAction SilentlyContinue)) {
    # Git for Windows has one.
    $git = Split-Path (Split-Path (Get-Command git).Source)
    $env:PATH += ";$git\usr\bin"
}
uv run --no-project --python 3.12 python setup.py
$env:RUSTFLAGS = '-C target-cpu=native'
Push-Location cuda
try { cargo build --release --locked } finally { Pop-Location }
