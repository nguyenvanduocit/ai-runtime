#!/bin/sh
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
if [ "$(sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null)" != 1 ]; then
    echo "Native synthesis needs a Mac with an M4 chip or later." >&2
    exit 1
fi
if [ ! -f models/sea-g2p/Cargo.toml ]; then
    tmp=$(mktemp -d models/sea.XXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL --retry 3 -o "$tmp/src.tgz" https://codeload.github.com/pnnbao97/sea-g2p/tar.gz/2bc1c28968e50f03dd9ce937c0069800306cddef
    echo "82aa6fd73a4cc5f028e4c377fa62db6b4b462115bd93e0993c65f1028e9368e6  $tmp/src.tgz" | shasum -a 256 -c -
    mkdir "$tmp/src"
    tar xzf "$tmp/src.tgz" -C "$tmp/src" --strip-components 1 --include '*/Cargo.toml' --include '*/src/*' --include '*/LICENSE'
    mv "$tmp/src" models/sea-g2p
fi
dict=.venv/lib/python3.12/site-packages/sea_g2p/sea_g2p.bin
if ! cmp -s "$dict" models/sea_g2p.bin; then
    cp -c "$dict" models/sea_g2p.bin || cp "$dict" models/sea_g2p.bin
fi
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
