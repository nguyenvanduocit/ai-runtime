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
test "$(./speak --status)" = running
./speak --stop
trap 'rm -rf "$tmp"' EXIT
test "$(./speak --status)" = stopped
