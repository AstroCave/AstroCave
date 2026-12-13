"""One- and two-frame nights cleaned of cosmic rays (they showed as "weird blocks" in a blink)."""
import unittest

import numpy as np

import _path  # noqa: F401
from acave_transients import align


def star(img, x, y, amp, sig=1.0):
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    img += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))


class CosmicClean(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.img = (100 + rng.normal(0, 5, (200, 200))).astype(np.float32)
        star(self.img, 50.3, 60.2, 400, 0.8)    # a sharp (undersampled) star
        star(self.img, 150, 140, 120, 1.0)
        self.img[100, 100] += 1500              # a one-pixel hit
        self.img[30, 170] += 900; self.img[30, 171] += 400   # a two-pixel track

    def test_hits_cleaned_stars_kept(self):
        out, where = align.clean_cosmics(self.img)
        self.assertIn((100, 100), where)
        self.assertTrue(any(abs(x - 170) <= 1 and y == 30 for x, y in where))
        self.assertLess(out[100, 100], 130)
        self.assertGreater(out[60, 50], 300)    # the star untouched
        self.assertGreater(out[140, 150], 180)
        self.assertEqual(len(where), 2)

    def test_two_frames_witness(self):
        """A one-pixel-wide real star is in both frames and stays; a 3-pixel track in one frame goes."""
        rng = np.random.default_rng(2)
        b = (100 + rng.normal(0, 5, (200, 200))).astype(np.float32)
        a = (100 + rng.normal(0, 5, (200, 200))).astype(np.float32)
        for im in (a, b):
            im[80, 80] += 300; im[80, 81] += 20; im[81, 80] += 20   # a star one pixel wide, in both frames
        a[120, 40] += 600; a[121, 41] += 450; a[122, 42] += 300     # a diagonal track, frame a only
        out, where = align.clean_cosmics(a, b)
        self.assertGreater(out[80, 80], 300)
        self.assertTrue(any(abs(x - 41) <= 1 and abs(y - 121) <= 1 for x, y in where))
        self.assertLess(out[121, 41], 150)
        _, alone = align.clean_cosmics(a)            # one frame: a star one pixel wide is never touched
        self.assertFalse(any(abs(x - 80) <= 1 and abs(y - 80) <= 1 for x, y in alone))

    def test_only_few_frame_nights(self):
        self.assertEqual(align.CR_MIN_FRAMES, 3)


if __name__ == "__main__":
    unittest.main()
