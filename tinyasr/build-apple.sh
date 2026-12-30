#!/bin/sh
set -eu
cd "$(dirname "$0")"
./build-native.sh
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
uv run --script ../kernels/convolution/tinyasr.py
