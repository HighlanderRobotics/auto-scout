import unittest

import numpy as np

from merge_angles import align, fingerprint


class TestAngles(unittest.TestCase):
    def test_offset_both_directions(self):
        rng = np.random.default_rng(123)
        samples = rng.normal(size=8000 * 20).astype(np.float32)
        a = fingerprint(samples[10000:])
        b = fingerprint(samples[:-8000] + rng.normal(0, .2, len(samples) - 8000))
        self.assertEqual(align(a, b)["offset"], 1.25)
        self.assertEqual(align(b, a)["offset"], -1.25)

    def test_silence_rejected(self):
        silent = fingerprint(np.zeros(8000 * 15))
        with self.assertRaises(ValueError):
            align(silent, silent)

    def test_cut_rejected(self):
        a = np.random.default_rng(42).normal(size=(8, 9000))
        b = np.concatenate([np.roll(chunk, i * 100, axis=1)
                            for i, chunk in enumerate(np.split(a, 3, axis=1))], axis=1)
        with self.assertRaises(ValueError):
            align(a, b)
