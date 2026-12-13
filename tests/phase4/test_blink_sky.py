"""A clean background in the blinks: each night's sky made the reference's (a gradient
and a sky level gone, the uncovered corner plain sky), stars, a galaxy and a new point source kept."""
import unittest

import numpy as np

import _path  # noqa: F401
from acave_transients import blink


class FakeMap:
    pass


class SkyAsReference(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        h, w = 640, 960
        yy, xx = np.mgrid[:h, :w]
        self.galaxy = 400 * np.exp(-((xx - 480) ** 2 + (yy - 320) ** 2) / (2 * 60.0 ** 2))
        self.ref = (self.galaxy + rng.normal(0, 3, (h, w))).astype(np.float32)
        for x, y in ((100, 100), (800, 500), (300, 450)):
            self.ref[y - 1:y + 2, x - 1:x + 2] += 500
        night = self.ref + 40 + 0.08 * xx + rng.normal(0, 3, (h, w))   # a sky level and a gradient
        night[300:303, 700:703] += 300                                  # a new point source
        night[:80, :120] = 0                                            # no cover in a corner
        self.night = night.astype(np.float32)
        self.b = blink.Blink(self.ref, FakeMap(), "T", "ref")

    def test_sky_matches_and_the_rest_is_kept(self):
        out = self.b.sky_as_reference(self.night)
        diff = out - self.ref
        self.assertLess(abs(float(np.median(diff[200:600, 100:400]))), 2.0)     # level gone
        self.assertLess(abs(float(np.median(diff[200:600, 700:900]))), 2.0)     # gradient gone
        self.assertGreater(float(out[301, 701] - self.ref[301, 701]), 200)      # the new source stays
        self.assertLess(abs(float(np.median(diff[280:360, 440:520]))), 3.0)     # the galaxy is not eaten
        self.assertEqual(float(np.abs(out[:80, :120]).max()), 0.0)              # uncovered: plain sky

    def test_the_reference_itself_is_untouched(self):
        self.b.add("n1", self.night, "a night")
        self.assertEqual(len(self.b.frames), 2)
        np.testing.assert_array_equal(self.b.frames[0]["img8"], self.b.picture(self.ref))


if __name__ == "__main__":
    unittest.main()
