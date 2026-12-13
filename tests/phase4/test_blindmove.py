"""Blind search for unknown movers (blindmove.py): it finds a faint moving point nobody told it about,
sets aside specks, things standing still and marks riding on the camera."""

from __future__ import annotations

import math
import unittest

import _path  # noqa: F401
import numpy as np

try:
    from acave_transients import blindmove as bm
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


def _cube(n=40, h=200, w=240, seed=3, mover=None, still=None, specks=0):
    """n aligned frames over 200 min of Gaussian noise (sigma 10), with an optional moving point (x0, y0, vx, vy, peak),
    a point standing still (x, y, peak) and single-frame specks."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-100, 100, n)
    A = rng.normal(100, 10, (n, h, w)).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]
    for i, ti in enumerate(t):
        if mover:
            x0, y0, vx, vy, pk = mover
            A[i] += pk * np.exp(-((xx - x0 - vx * ti) ** 2 + (yy - y0 - vy * ti) ** 2) / (2 * 1.2 ** 2))
        if still:
            A[i] += still[2] * np.exp(-((xx - still[0]) ** 2 + (yy - still[1]) ** 2) / (2 * 1.2 ** 2))
    for _ in range(specks):
        i, y, x = rng.integers(n), rng.integers(10, h - 10), rng.integers(10, w - 10)
        A[i, y:y + 2, x:x + 2] += 400
    return A, t


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Blind(unittest.TestCase):
    def test_finds_faint_mover(self):
        # 0.25 px/min over 200 min = 50 px: 4.5 sigma at its peak in ONE frame, plain only when added along its motion
        A, t = _cube(mover=(120, 100, 0.25, -0.1, 45.0))
        got = bm.search(A, t, 4.46, workers=2, say=lambda *_: None)
        self.assertTrue(got, "the mover was not found")
        best = got[0]
        self.assertLess(math.hypot(best["x"] - 120, best["y"] - 100), 4)
        self.assertAlmostEqual(best["v_px_min"][0], 0.25, delta=0.06)
        self.assertAlmostEqual(best["v_px_min"][1], -0.1, delta=0.06)
        self.assertGreaterEqual(best["frames_above"], bm.MIN_POSITIVE)

    def test_noise_specks_and_still_points_are_not_movers(self):
        A, t = _cube(still=(80, 60, 60.0), specks=300, seed=5)
        self.assertEqual(bm.search(A, t, 4.46, workers=2, say=lambda *_: None), [])

    def test_camera_mark_riding_a_steady_drift(self):
        # the mount drifts steadily 0.15, 0.1 px/min: a hot pixel at camera (500, 400) crosses the sky in a straight
        # line like an asteroid; taken back through each frame's alignment it never moves on the camera
        t = np.linspace(-120, 120, 50)
        Ms = [np.array([[1.0, 0.0, 0.15 * ti], [0.0, 1.0, 0.1 * ti]]) for ti in t]
        mark = bm.sensor_spread(Ms, t, 500.0, 400.0, [0.15, 0.1])
        rock = bm.sensor_spread(Ms, t, 500.0, 400.0, [-0.3, 0.2])
        self.assertLess(mark, bm.CAMERA_RATIO)
        self.assertGreater(rock, 0.8)

    def test_camera_test_across_a_meridian_flip(self):
        t = np.linspace(-120, 120, 50)
        W, H = 3120, 2088
        Ms = []
        for ti in t:
            if ti < 0:
                Ms.append(np.array([[1.0, 0.0, 0.15 * ti], [0.0, 1.0, 0.1 * ti]]))
            else:   # turned 180 degrees after the flip
                Ms.append(np.array([[-1.0, 0.0, W - 1 + 0.15 * ti], [0.0, -1.0, H - 1 + 0.1 * ti]]))
        self.assertGreater(bm.sensor_spread(Ms, t, 900.0, 700.0, [-0.3, 0.2]), 0.8)
        self.assertLess(bm.sensor_spread(Ms, t, 500.0, 400.0, [0.15, 0.1]), bm.CAMERA_RATIO)


if __name__ == "__main__":
    unittest.main()
