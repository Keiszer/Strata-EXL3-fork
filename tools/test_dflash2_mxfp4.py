import unittest

import numpy as np

from dflash2_mxfp4 import encode, pack


class MxPackingTest(unittest.TestCase):
    def test_wave_layout(self):
        # Independently read each packed byte using the lane and K position.
        rng = np.random.default_rng(93)
        values = rng.normal(size=(272, 96)).astype(np.float32)
        values[0] = 0
        data, scales = pack(values)
        codes, exp = encode(values.reshape(272, 3, 32))
        for n in (0, 1, 15, 16, 255, 256, 271):
            for k in range(values.shape[1]):
                lane = n % 16 + 16 * ((k // 8) % 2)
                byte = (k // 16) % 2 * 4 + k % 4
                b = data[n // 16, k // 32, lane, byte]
                self.assertEqual((b >> (4 * ((k // 4) % 2))) & 15, codes[n, k // 32, k % 32])
                self.assertEqual(scales[n // 16, k // 32, n % 16], exp[n, k // 32])

    def test_nearest_scale(self):
        values = np.random.default_rng(7).normal(size=(300, 32)).astype(np.float32)
        values[0] = 0
        values[1] = np.tile([.25, .75, 1.25, 1.75, 2.5, 3.5, 5, 6], 4)
        q, e = encode(values)
        levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
        approx = np.ldexp(levels[q & 7], e[:, None].astype(int) - 127)
        err = np.square(approx - abs(values)).sum(axis=1)
        self.assertTrue((q[0] == 0).all())
        self.assertTrue(np.array_equal(q >> 3, values < 0))
        for power in range(-8, 7):
            diff = abs(values[:, :, None]) - levels * (2.0 ** power)
            best = np.square(diff).min(axis=-1).sum(axis=1)
            self.assertTrue((err <= best + 1e-5).all())

    def test_bounds(self):
        for value in [np.nan, np.inf, 512]:
            with self.assertRaises(ValueError):
                encode(np.full((1, 32), value, dtype=np.float32))
        with self.assertRaises(ValueError):
            pack(np.zeros((16, 33), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
