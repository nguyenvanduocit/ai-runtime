#!/bin/sh
set -eu
cd "$(dirname "$0")"
export CARGO_BUILD_BUILD_DIR="${CARGO_BUILD_BUILD_DIR:-$PWD/target/intermediate}"
python3 setup.py
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
cargo build --release --locked
