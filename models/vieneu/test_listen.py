"""Scoring rules of the listening check, without models or audio devices."""

import sys
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
import numpy as np
from listen import RATE, controls, distance, judge, longest_pause, spectrum, words


def clip(engine, errors=0, **extra):
    row = dict(engine=engine, voice="A", text="t", heard="h", words=10, errors=errors)
    return {**row, "pause_s": 0.2, "clipped": 0, **extra}


class ListenTests(unittest.TestCase):
    engines = ["current", "onnx", "cut"]

    def failures(self, *rows):
        return judge([*rows, clip("cut", 4)], self.engines)[1]

    def test_words(self):
        self.assertEqual(words("Hoà, THUÝ!"), words("hòa thúy"))
        self.assertEqual(words("quý khách"), ["quý", "khách"])
        self.assertEqual(words("lúc tám giờ ba mươi phút"), words("lúc 8 giờ 30 phút"))
        self.assertNotEqual(words("bạn"), words("bàn"))

    def test_distance(self):
        self.assertEqual(distance("a b c".split(), "a b c".split()), 0)
        self.assertEqual(distance("a b c".split(), "a x c d".split()), 2)
        self.assertEqual(distance("a b c".split(), []), 3)

    def test_pause_ignores_the_edges(self):
        quiet, loud = array("h", [0]) * RATE, array("h", [5000]) * (RATE // 10)
        self.assertAlmostEqual(longest_pause(quiet + loud + quiet[: RATE // 2] + loud + quiet), 0.5)
        self.assertEqual(longest_pause(quiet), 1.0)

    def test_spectrum_ignores_volume_and_finds_hiss(self):
        t = np.arange(RATE) / RATE
        voice = 4000 * np.sin(2 * np.pi * 200 * t) + 400 * np.sin(2 * np.pi * 9000 * t)
        hiss = voice + 1200 * np.sin(2 * np.pi * 9000 * t)
        a, quiet, b = (
            spectrum([array("h", x.astype("h").tobytes())]) for x in (voice, voice / 2, hiss)
        )
        band = np.searchsorted(np.geomspace(100, 20000, 25), 9000) - 1
        self.assertLess(abs(a[band] - quiet[band]), 1)
        self.assertGreater(b[band] - a[band], 6)

    def test_controls_differ(self):
        pcm = array("h", range(3000))
        damaged = controls(pcm)
        self.assertEqual(len(damaged["cut"]), 2000)
        self.assertEqual(len(damaged["noise"]), 3000)

    def test_judge(self):
        self.assertEqual(self.failures(clip("current"), clip("onnx")), [])
        self.assertTrue(self.failures(clip("current", 5), clip("onnx")))
        # A sentence that both engines or TinyASR find hard is not a regression.
        self.assertEqual(judge([clip("current", 5), clip("onnx", 5), clip("cut", 9)], self.engines)[1], [])
        self.assertTrue(self.failures(clip("current", pause_s=1.4), clip("onnx")))
        self.assertTrue(self.failures(clip("current", clipped=50), clip("onnx")))
        # Damaged speech that scores well means TinyASR is not a usable judge.
        self.assertTrue(judge([clip("current"), clip("onnx"), clip("cut")], self.engines)[1])


if __name__ == "__main__":
    unittest.main()
