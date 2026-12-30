#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$(uname -sm)" = "Darwin arm64" ]; then
    export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
fi
cargo build --release --locked --target-dir target
