#!/bin/sh
set -eu
cd "$(dirname "$0")"
uv venv --allow-existing --python 3.12 .venv
# The lock lists the CPU streaming dependencies. Skip UI and training extras.
uv pip install --python .venv/bin/python --no-deps -r requirements.txt
.venv/bin/python fetch.py
./build-native.sh
if [ "$(uname -sm)" = "Darwin arm64" ]; then ./setup-native.sh; fi
