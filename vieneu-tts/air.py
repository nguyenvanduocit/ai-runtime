"""Live speech over a single-use Cove tunnel from Mac mini to MacBook Air."""
from itertools import chain
import os
import socket
import subprocess
import time

import numpy as np

RATE = 48_000
# Cove supplies a temporary loopback host:port. No user text goes into argv.
RECEIVER = '/usr/bin/nc -d "${AUDIO%:*}" "${AUDIO##*:}"'
PLAYER = '/opt/homebrew/bin/play -q -t raw -r 48000 -c 1 -e signed-integer -b 16 -L -'


def pcm16(block):
    """Match libsndfile PCM_16, including negative values and clipping."""
    if block.ndim != 1 or not np.isfinite(block).all():
        raise ValueError('Expected finite mono samples')
    samples = np.floor(block * 32768.)
    np.clip(samples, -32768, 32767, out=samples)
    return samples.astype('<i2').tobytes()


def connect(listener, player):
    end = time.monotonic() + 15
    listener.settimeout(0.25)
    while player.poll() is None:
        try:
            return listener.accept()[0]
        except socket.timeout:
            if time.monotonic() >= end:
                raise TimeoutError('MacBook Air did not connect')
    raise BrokenPipeError('Player exited before connecting')


def send_audio(connection, blocks):
    # Bounded by TCP flow control. EOF flushes even a very short last block.
    for block in blocks:
        connection.sendall(pcm16(block))
    connection.shutdown(socket.SHUT_WR)


def play(blocks):
    air = os.environ.get("VIENEU_AIR_HOST")
    mini = os.environ.get("VIENEU_SOURCE_HOST")
    if not air or not mini:
        raise ValueError("Set VIENEU_SOURCE_HOST and VIENEU_AIR_HOST to the Cove host names")
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        cmd = ['cove', 'exec', '--host', air, '--service', f'AUDIO={mini}:{listener.getsockname()[1]}',
               '--', '/bin/zsh', '-c', f'set -o pipefail; {RECEIVER} | {PLAYER}']
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL) as player:
            try:
                # Connect while the engine generates the first chunk.
                it = iter(blocks)
                first = next(it, None)
                if first is None:
                    raise ValueError('No speech to play')
                with connect(listener, player) as conn:
                    listener.close()
                    conn.settimeout(30)
                    send_audio(conn, chain((first,), it))
                code = player.wait()
                if code:
                    raise subprocess.CalledProcessError(code, cmd)
            except BaseException:
                # Never replay a partial utterance on a broken connection.
                if player.poll() is None:
                    player.terminate()
                    try:
                        player.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        player.kill()
                raise
