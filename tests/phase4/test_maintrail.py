"""Is the guide camera's streak in the main camera's frame too?"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from acave_api import fits
from acave_api.maintrail import MainTrails

H, W = 1040, 1560   # a small main frame (the real ones are 4176 x 6248; shrunk 4x either way)
KEY = ("M 31", "L", 1, 120.0)


def frame(seed: int, shift=(0, 0), trail=None, amp=3000.0) -> np.ndarray:
    """Sky, 300 stars (a dither moves them by ``shift`` pixels), maybe a trail (x0, y0, x1, y1)."""
    rng, srng = np.random.default_rng(seed), np.random.default_rng(5)
    img = 1000 + rng.normal(0, 40, (H, W))
    for _ in range(300):
        x, y = srng.uniform(20, W - 20) + shift[0], srng.uniform(20, H - 20) + shift[1]
        f, xi, yi = srng.uniform(2000, 30000), int(x), int(y)
        yy, xx = np.mgrid[yi - 6:yi + 7, xi - 6:xi + 7]
        img[yi - 6:yi + 7, xi - 6:xi + 7] += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0 ** 2))
    if trail:
        x0, y0, x1, y1 = trail
        for t in np.linspace(0, 1, 3000):
            x, y = int(x0 + t * (x1 - x0)), int(y0 + t * (y1 - y0))
            img[y - 2:y + 3, x - 2:x + 3] += amp
    return np.clip(img, 0, 65535).astype(np.uint16)


class MainTrailTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.n = 0

    def fit(self, a) -> Path:
        self.n += 1
        p = Path(self.tmp.name) / f"f{self.n}.fit"
        fits.write_image(p, a)
        return p

    def test_the_trail_is_found_after_a_dither(self):
        t = MainTrails()
        self.assertIsNone(t.check(self.fit(frame(1)), KEY, look=False))                  # remembered only
        out = t.check(self.fit(frame(2, shift=(5, -3), trail=(200, 150, 1300, 900))), KEY, look=True)
        self.assertIsNotNone(out)
        ends = sorted([(out["x0"], out["y0"]), (out["x1"], out["y1"])])
        self.assertAlmostEqual(ends[0][0], 200, delta=30)
        self.assertAlmostEqual(ends[1][0], 1300, delta=30)
        self.assertGreater(out["length"], 1200)

    def test_a_faint_trail_the_guide_camera_missed_is_found(self):
        """A faint satellite can trail a 300 s frame while the guide camera's 2 s frames never see it.
        Every light frame is now compared with the one before (the camera passes look=True)."""
        t = MainTrails()
        t.check(self.fit(frame(1)), KEY, look=True)
        out = t.check(self.fit(frame(2, shift=(4, 2), trail=(900, 60, 1500, 400), amp=250)), KEY, look=True)
        self.assertIsNotNone(out)
        self.assertGreater(out["length"], 500)

    def test_a_dither_alone_is_no_trail(self):
        t = MainTrails()
        t.check(self.fit(frame(1)), KEY, look=False)
        for s in range(2, 6):
            self.assertIsNone(t.check(self.fit(frame(s, shift=(s * 2, -s))), KEY, look=True), s)

    def test_only_like_frames_are_compared_and_only_when_asked(self):
        t = MainTrails()
        t.check(self.fit(frame(1)), KEY, look=False)
        trail = frame(2, trail=(200, 150, 1300, 900))
        self.assertIsNone(t.check(self.fit(trail), ("M 31", "Ha", 1, 120.0), look=True))   # another filter
        t.check(self.fit(frame(3)), KEY, look=False)
        self.assertIsNone(t.check(self.fit(trail), KEY, look=False))                     # nothing crossed
        self.assertIsNone(MainTrails().check(self.fit(trail), KEY, look=True))           # nothing to compare


if __name__ == "__main__":
    unittest.main()
