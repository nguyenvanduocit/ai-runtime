#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CARGO_BUILD_BUILD_DIR="${CARGO_BUILD_BUILD_DIR:-$PWD/target/intermediate}"
./build-native.sh
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
uv run --script native/ane/export.py
