"""Skyline Scan star finding on the guide camera's coarse, dark frames.

An ASI120MM-S (12-bit, values in steps of 16) at gain 0 read exactly 32 in over half its pixels:
the noise came out as 0, fell back to 1 count, and noise passed as stars (421 behind solid trees, 1015 for ~110).
These frames copy that: a quantized dark sky, a bright column, and (or not) real stars."""
from __future__ import annotations

import unittest

import _path  # noqa: F401
import numpy as np
from acave_api.horizon import SCAN_CORE_SNR, level_columns
from acave_api.stars import detect, sky_noise

H, W, STEP = 960, 1280, 16


def coarse_sky(seed: int, stars: int = 0, column: bool = True) -> np.ndarray:
    """The guide camera at gain 0: a sky ~2 values up, noise ~0.6 of a step (over half the pixels on one value, as
    on a real night), stored x16."""
    r = np.random.default_rng(seed)
    e = 2.0 + r.normal(0, 0.55, (H, W))
    e += r.standard_t(3, (H, W)) * 0.25          # the heavy tail that made noise clumps look like stars
    if column:
        e[:, 965] += 3.0                          # a bright column
        e[:, 400:440] += 0.4                      # banding
    yy, xx = np.mgrid[-6:7, -6:7]
    for y, x, b in zip(r.integers(10, H - 10, stars), r.integers(10, W - 10, stars), r.uniform(60, 600, stars)):
        e[y - 6:y + 7, x - 6:x + 7] += b * np.exp(-(yy ** 2 + xx ** 2) / (2 * 1.3 ** 2)) / (2 * np.pi * 1.3 ** 2)
    return (np.clip(np.round(e), 0, 4095) * STEP).astype(np.uint16)


def scan(img: np.ndarray) -> list:
    return detect(level_columns(img), 65535.0, max_stars=3000, min_core_snr=SCAN_CORE_SNR)


class ScanStarTests(unittest.TestCase):
    def test_noise_of_a_coarse_dark_sky_is_not_one_count(self):
        img = coarse_sky(1, column=False).astype(np.float32)
        bg = float(np.median(img))
        self.assertEqual(float(np.median(np.abs(img - bg))), 0.0)   # the case that broke it
        self.assertGreater(sky_noise(img, bg), STEP * 0.5)

    def test_noise_of_a_fine_camera_is_its_deviation(self):
        r = np.random.default_rng(2)
        img = (1000 + r.normal(0, 20, (400, 400))).astype(np.float32)
        self.assertAlmostEqual(sky_noise(img, float(np.median(img))), 20, delta=1.5)

    def test_behind_trees_no_stars(self):
        for seed in (3, 4, 5):
            self.assertLess(len(scan(coarse_sky(seed))), 12)        # the scan's "open sky" line

    def test_open_sky_keeps_its_stars(self):
        found = scan(coarse_sky(6, stars=120))
        self.assertGreater(len(found), 90)
        self.assertLess(len(found), 140)

    def test_focusing_is_unchanged_without_the_gate(self):
        """min_core_snr defaults off: what focusing sees on an ordinary frame does not change."""
        r = np.random.default_rng(7)
        img = 1000 + r.normal(0, 20, (300, 300))
        yy, xx = np.mgrid[-6:7, -6:7]
        for y, x in ((50, 50), (150, 200), (250, 100)):
            img[y - 6:y + 7, x - 6:x + 7] += 3000 * np.exp(-(yy ** 2 + xx ** 2) / (2 * 2.0 ** 2))
        self.assertEqual(len(detect(img.astype(np.uint16))), 3)


if __name__ == "__main__":
    unittest.main()
