# Prepares and builds the CUDA engine in cuda/. Everything stays in this folder.
# Run it in a Developer PowerShell for x64 with CUDA_TOOLKIT_PATH and LIBCLANG_PATH set.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $PSScriptRoot
if (-not $env:CUDA_TOOLKIT_PATH) { throw 'Set CUDA_TOOLKIT_PATH to a CUDA 13 toolkit' }
$env:PYTHONUTF8 = 1
$python = '.venv/Scripts/python.exe'
uv venv --allow-existing --python 3.12 .venv
uv pip install --python $python --no-deps -r requirements.txt
& $python fetch.py models.json models-cuda.json

# The same commit as in native/Cargo.toml.
if (-not (Test-Path models/sea-g2p/Cargo.toml)) {
    $commit = '2bc1c28968e50f03dd9ce937c0069800306cddef'
    $sha256 = '82aa6fd73a4cc5f028e4c377fa62db6b4b462115bd93e0993c65f1028e9368e6'
    $folder = "models/sea.$PID"
    New-Item -ItemType Directory "$folder/src" | Out-Null
    curl.exe -fsSL --retry 3 -o "$folder/src.tgz" "https://codeload.github.com/pnnbao97/sea-g2p/tar.gz/$commit"
    if ((Get-FileHash "$folder/src.tgz").Hash -ne $sha256) { throw 'Checksum mismatch for sea-g2p' }
    & "$env:SystemRoot/System32/tar.exe" -xzf "$folder/src.tgz" -C "$folder/src" --strip-components 1 --include '*/Cargo.toml' --include '*/src/*' --include '*/LICENSE'
    Move-Item "$folder/src" models/sea-g2p
    Remove-Item "$folder/src.tgz", $folder
}
Copy-Item .venv/Lib/site-packages/sea_g2p/sea_g2p.bin models/sea_g2p.bin
& $python tools/pack_cuda.py
Push-Location cuda
try { cargo build --release --locked } finally { Pop-Location }
