#!/bin/sh
# Exercise the native CLI as a user without touching an existing resident session.
set -eu
cd "$(dirname "$0")/.."
if [ "$(./speak --status)" != stopped ]; then
    echo 'A session is already active. Run this test after ./speak --stop.' >&2
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
text='Xin chào, mình là Hải Đăng. Hôm nay trời thật đẹp.'
./speak -v 'Hải Đăng' "$text" -o "$tmp/once.wav"
./speak --start
trap './speak --stop; rm -rf "$tmp"' EXIT
for i in 1 2 3 4 5; do
    test "$(./speak --status)" = running
done
printf test > "$tmp/bad.wav"
if ./speak -v '__missing__' "$text" -o "$tmp/bad.wav"; then exit 1; fi
test "$(cat "$tmp/bad.wav")" = test
./speak -v 'Hải Đăng' "$text" -o "$tmp/resident.wav"
cmp "$tmp/once.wav" "$tmp/resident.wav"
# A running process keeps its folder and threads. A command that names others does not use it.
if ./speak --start --threads 2; then exit 1; fi
if ./speak --start --models "$PWD/models"; then exit 1; fi
./speak --start
./speak --threads 2 -v 'Hải Đăng' "$text" -o "$tmp/own.wav"
cmp "$tmp/once.wav" "$tmp/own.wav"
./speak --stdout-f32 -v 'Hải Đăng' -- "$text" > "$tmp/raw"
python3 - "$tmp/once.wav" "$tmp/raw" <<'CHECK'
from array import array
from pathlib import Path
import sys
import wave

with wave.open(sys.argv[1]) as wav:
    assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (48000, 1, 2)
    pcm = array("h", wav.readframes(wav.getnframes()))
assert pcm and array("f", (v / 32768 for v in pcm)).tobytes() == Path(sys.argv[2]).read_bytes()
CHECK
test "$(./speak --status)" = running
./speak --stop
trap 'rm -rf "$tmp"' EXIT
test "$(./speak --status)" = stopped
# With a setting named, start reports success only for the process it started itself.
trap './speak --stop; rm -rf "$tmp"' EXIT
./speak --start --threads 2
./speak --stop
trap 'rm -rf "$tmp"' EXIT
