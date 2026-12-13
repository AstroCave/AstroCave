"""The deconvolution gate -- deconvolution only when the master has
enough sharp (>=8x sky noise), round stars and real faint structure. Without it the companion ran it on every picture."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "processing" / "acave_processing" / "pipeline"))
import blurx_gate  # noqa: E402


def master(path, stars=200, sky=200.0, star_peak=6000.0, ecc=0.0, nebula=0.0, seed=0):
    """A synthetic linear master as a float FITS: `stars` Gaussian stars (optionally elongated by `ecc`), optional
    broad `nebula` signal, and read noise. Mirrors test_grade.frame."""
    rng = np.random.default_rng(seed)
    h, w = 500, 700
    img = np.full((h, w), sky, np.float32)
    yy, xx = np.mgrid[:h, :w]
    pos = np.random.default_rng(7).uniform([30, 30], [h - 30, w - 30], (stars, 2))
    sigma = 1.8
    for (y, x) in pos:
        sy, sx = sigma * (1 + ecc), sigma
        img += star_peak * np.exp(-((yy - y) ** 2 / (2 * sy ** 2) + (xx - x) ** 2 / (2 * sx ** 2)))
    if nebula > 0:                               # a broad, soft extended glow across the middle
        cy, cx = h / 2, w / 2
        img += nebula * np.exp(-(((yy - cy) / (h / 3)) ** 2 + ((xx - cx) / (w / 3)) ** 2))
    img += rng.normal(0, 20, img.shape)
    fits.PrimaryHDU(np.clip(img, 0, None).astype(np.float32)).writeto(path, overwrite=True)
    return Path(path)


class BlurXGate(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def test_a_rich_round_field_with_structure_uses_blurx(self):
        p = master(self.d / "rich.fits", stars=250, nebula=800.0, ecc=0.0, seed=1)
        g = blurx_gate.decide(p, "auto")
        self.assertTrue(g["use_bxt"], g["say"])
        self.assertEqual(g["reasons"], [])
        self.assertGreaterEqual(g["sharp_stars"], blurx_gate.MIN_SHARP)

    def test_trailed_stars_keep_blurx_and_say_so(self):
        # Measured: the deconvolution tool rounds trailed stars (ecc 0.75 -> 0.33 on real data), so a trail never skips it
        p = master(self.d / "trail.fits", stars=250, nebula=800.0, ecc=1.6, seed=2)
        g = blurx_gate.decide(p, "auto")
        self.assertTrue(g["use_bxt"], g["say"])
        self.assertEqual(g["reasons"], [])
        self.assertIn("elongated", g["note"])

    def test_an_empty_noisy_field_skips_blurx(self):
        p = master(self.d / "empty.fits", stars=3, nebula=0.0, seed=3)
        g = blurx_gate.decide(p, "auto")
        self.assertFalse(g["use_bxt"], g["say"])
        self.assertTrue(any("stars" in r for r in g["reasons"]), g["reasons"])

    def test_structure_is_advisory_not_a_veto(self):
        # a star-rich, round, low-nebulosity field (a cluster / bare galaxy field): deconvolution still runs; the structure
        # number is logged but never said (on real masters it did not tell nebula from bare sky)
        p = master(self.d / "cluster.fits", stars=250, nebula=0.0, ecc=0.0, seed=6)
        g = blurx_gate.decide(p, "auto")
        self.assertTrue(g["use_bxt"], g["say"])
        self.assertTrue(g["low_structure"])
        self.assertIn("extended_frac", g)
        self.assertEqual(g["note"], "")

    def test_on_and_off_force_the_decision(self):
        empty = master(self.d / "empty2.fits", stars=3, nebula=0.0, seed=4)
        rich = master(self.d / "rich2.fits", stars=250, nebula=800.0, seed=5)
        self.assertTrue(blurx_gate.decide(empty, "on")["use_bxt"])      # forced on despite a poor master
        self.assertFalse(blurx_gate.decide(rich, "off")["use_bxt"])     # forced off despite a good master

    def test_an_unreadable_master_does_not_crash(self):
        bad = self.d / "missing.xisf"
        g = blurx_gate.decide(bad, "auto")
        self.assertFalse(g["use_bxt"])
        self.assertTrue(any("could not measure" in r for r in g["reasons"]))
        # ...but --blurx on still forces it even when the master cannot be read
        self.assertTrue(blurx_gate.decide(bad, "on")["use_bxt"])


if __name__ == "__main__":
    unittest.main()
