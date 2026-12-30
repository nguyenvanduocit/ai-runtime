"""Correctness checks with actual local graphs, no network or timing."""
import unittest

import numpy as np
from vieneu._v3_turbo_engine.rep_history import RepetitionHistory

from speak import load, stream
from turbo import APPLE, pack_exact


class TurboTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = load(reference=True)
        cls.fast = load()

    def test_lossless_packing(self):
        table = np.array([[[0., -0., 1.5, -2.]]], dtype=np.float32)
        packed = pack_exact(table)
        np.testing.assert_array_equal(packed.astype(np.uint32) << 16, table.view(np.uint32))
        table[0, 0, 2] = np.nextafter(np.float32(1.), np.float32(2.))
        self.assertIsNone(pack_exact(table))

    @unittest.skipUnless(APPLE, "requires Apple Silicon")
    def test_apple_embeddings(self):
        self.assertEqual(self.fast.packed.nbytes, 24 * 1024**2)
        self.assertIsNone(self.fast.audio_emb)
        rng = np.random.default_rng(9)
        rows = rng.integers(0, 1024, (21, 17))
        rows[:, 0] = self.fast.sgs
        rows[1:6, 1:] = self.fast.audio_pad
        rows[10, 1::2] = self.fast.audio_pad
        anchor = rng.standard_normal(768, dtype=np.float32)
        for tokens in (rows, rows[:1], rows[1::2]):
            np.testing.assert_array_equal(self.fast._embed_rows(tokens, anchor),
                                          self.ref._embed_rows(tokens, anchor))
        rows[4, 1] = -1
        with self.assertRaises(ValueError):
            self.fast._embed_rows(rows)

    def test_alternating_codec_buffers(self):
        rng = np.random.default_rng(100)
        ref = self.ref._stream_new_state()
        fast = self.fast._stream_new_state()
        for n in (1, 4, 6, 8, 25, 3, 1):
            frames = rng.integers(0, 1024, size=(n, 16))
            a = self.ref._stream_decode(frames, ref)
            b = self.fast._stream_decode(frames, fast)
            self.assertEqual(b.size, n * 3840)
            np.testing.assert_allclose(a, b, atol=1e-6)
            for name, value in fast.banks[fast.side].items():
                np.testing.assert_allclose(value, ref[name], atol=1e-6, err_msg=name)

    def test_greedy_frames_and_history_eviction(self):
        rng = np.random.default_rng(11)
        histories = [RepetitionHistory(16, 2) for _ in range(2)]
        for _ in range(5):
            h = rng.standard_normal((1, 768), dtype=np.float32)
            args = (h, 0., 25, 0.95, 1.2)
            reference = self.ref._acoustic_frame(*args, histories[0])
            result = self.fast._acoustic_frame(*args, histories[1])
            self.assertEqual(result, reference)

    def test_streaming(self):
        for voice, text in [('Mai Anh', 'Xin chào, mình là Mai Anh.'),
                            ('Hải Đăng', 'Hôm nay trời đẹp quá!')]:
            with self.subTest(voice=voice):
                def render(engine):
                    np.random.seed(42)
                    return np.concatenate(list(stream(engine, text, voice)))
                original, optimized = render(self.ref), render(self.fast)
                self.assertGreater(np.std(optimized), 0.001)
                np.testing.assert_allclose(optimized, original, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
