"""Transport and PCM regression tests. These never connect to a real speaker."""
import io
import socket
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import air
import speak


@patch.dict('os.environ', VIENEU_AIR_HOST='test-air', VIENEU_SOURCE_HOST='test-mini')
class LiveTests(unittest.TestCase):
    def test_matches_pcm16(self):
        x = np.array([-1.2, -1., -0.1, -1e-8, 0., 0.2, 0.99999, 1., 1.2], np.float32)
        expected = io.BytesIO()
        sf.write(expected, x, air.RATE, format='RAW', subtype='PCM_16', endian='LITTLE')
        self.assertEqual(air.pcm16(x), expected.getvalue())
        with self.assertRaises(ValueError):
            air.pcm16(np.array([np.nan]))

    def test_flush_before_next_block(self):
        local, receiver = socket.socketpair()
        with local, receiver:
            receiver.settimeout(2)

            def blocks():
                yield np.array([0.5, -0.5], np.float32)
                self.assertEqual(receiver.recv(4), bytes.fromhex('004000c0'))
                yield np.zeros(13, np.float32)

            air.send_audio(local, blocks())
            self.assertEqual(receiver.recv(100), bytes(26))
            self.assertEqual(receiver.recv(1), b'')

    @patch('air.subprocess.Popen')
    def test_disconnected_player_does_not_replay(self, popen):
        player = popen.return_value.__enter__.return_value
        player.poll.return_value = 1
        with self.assertRaises(BrokenPipeError):
            air.play([np.ones(5, np.float32)])
        popen.assert_called_once()

    @patch('air.connect')
    @patch('air.subprocess.Popen')
    def test_player_errors_propagate(self, popen, connect):
        player = popen.return_value.__enter__.return_value
        player.wait.return_value = 1
        with self.assertRaises(subprocess.CalledProcessError):
            air.play([np.ones(5, np.float32)])
        popen.assert_called_once()

    @patch('speak.sys.stdin', io.StringIO('Xin chào.\n\n  Hẹn gặp lại!\n'))
    @patch('speak.stream')
    @patch('speak.play')
    def test_lines_share_engine(self, play, stream):
        engine = object()
        speak.read_aloud(None, 'Hải Đăng', engine)
        self.assertEqual([c.args for c in stream.call_args_list],
                         [(engine, 'Xin chào.', 'Hải Đăng'), (engine, 'Hẹn gặp lại!', 'Hải Đăng')])
        self.assertEqual(play.call_count, 2)
