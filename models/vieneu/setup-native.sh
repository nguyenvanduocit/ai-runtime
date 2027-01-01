#!/bin/sh
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
if [ "$(sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null)" != 1 ]; then
    echo "Native synthesis needs a Mac with an M4 chip or later." >&2
    exit 1
fi
dict=.venv/lib/python3.12/site-packages/sea_g2p/sea_g2p.bin
# A running engine maps the file, so it is replaced, not written over.
PYTHONPATH=tools .venv/bin/python -c 'import pathlib, sys, model_files
model_files.install(*map(pathlib.Path, sys.argv[1:]))' "$dict" models/sea_g2p.bin
.venv/bin/python tools/pack.py
cargo build --release --locked --manifest-path native/Cargo.toml --target-dir native/target
if [ ! -d models/ane-tools/coremltools-9.0.dist-info ]; then
    uv pip install --no-deps --target models/ane-tools --python .venv/bin/python coremltools==9.0
fi
.venv/bin/python tools/ane.py
native/target/release/vieneu-native --compile-ane
if [ "$(native/target/release/vieneu-native --status)" = running ]; then
    echo 'Resident process still uses the old version. Reload with ./speak --stop && ./speak --start'
fi
