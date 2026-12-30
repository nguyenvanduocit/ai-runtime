#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 setup.py
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
cargo build --release --locked
