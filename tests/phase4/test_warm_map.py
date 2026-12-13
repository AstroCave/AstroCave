"""The master darks' warm pixels are patched in every light, a matching dark or not."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _path  # noqa: F401
import numpy as np

try:
    from acave_transients import align, calib
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False


@unittest.skipUnless(HAVE, "engine not importable here")
class WarmMap(unittest.TestCase):
    def test_warm_pixels_from_the_masters_are_patched(self):
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            rng = np.random.default_rng(1)
            dark = (500 + rng.normal(0, 1.5, (120, 160))).astype(np.float32)
            dark[40, 61] += 2400          # very warm (S1's pixel: ~2400 a minute)
            dark[80, 100] += 10           # a little warm: under 30 a minute, left alone
            np.save(cache / "dark_60s_g100_o10_b1_-20C_20261107_25.npy", dark)
            with mock.patch.object(calib, "CACHE", cache):
                calib._warm.clear()
                m = calib.warm_map((120, 160))
                self.assertTrue(m[40, 61])
                self.assertFalse(m[80, 100])
                self.assertLess(m.mean(), 0.001)
                self.assertIsNone(calib.warm_map((100, 160)))     # another camera (height): no map
                light = (800 + rng.normal(0, 3, (120, 160))).astype(np.float32)
                light[40, 61] += 1500     # the warm pixel in a light with no matching dark
                n = align.lone_hot(light, m)
                self.assertGreaterEqual(n, 1)
                self.assertLess(abs(light[40, 61] - 800), 20)
                self.assertTrue(list(cache.glob("warm_120x160_*.npy")))   # cached on disk


class WhyNoDark(unittest.TestCase):
    """Lights 6248 wide, darks 6240: "no matching darks" now says the size is what differs."""

    def test_size_only(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from astropy.io import fits
        from acave_transients import calib
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "Autorun"
            (root / "Dark").mkdir(parents=True); (root / "Light" / "M 33").mkdir(parents=True)
            hdr = {"INSTRUME": "ZWO CCD ASI2600MC Pro", "EXPTIME": 60.0, "GAIN": 100.0, "OFFSET": 50.0,
                   "XBINNING": 1, "CCD-TEMP": -20.0}
            d = fits.PrimaryHDU(np.zeros((8, 10), np.uint16)); d.header.update(hdr)
            d.writeto(root / "Dark" / "Dark_60s_20261119-190816_0001.fit")
            l = fits.PrimaryHDU(np.zeros((8, 12), np.uint16)); l.header.update(hdr)
            light = root / "Light" / "M 33" / "Light_M 33_60s_20261206-173744_0001.fit"
            l.writeto(light)
            old = calib.CACHE
            calib.CACHE = Path(t) / "masters"
            try:
                self.assertIsNone(calib.pick_set(light))
                why = calib.why_no_dark(light)
            finally:
                calib.CACHE = old
            self.assertIn("10x8, these lights 12x8", why)
            self.assertIn("take new 60 s darks", why)


class LargerDarkCut(unittest.TestCase):
    """Lights 6240 wide, darks 6248 (such nights were once used raw): the dark's top-left part
    is used (the rig's rule); a dark of the exact size is preferred."""

    def _write(self, path, shape, hdr, value=0):
        from astropy.io import fits
        h = fits.PrimaryHDU(np.full(shape, value, np.uint16)); h.header.update(hdr); h.writeto(path)

    def test_cut_and_exact_first(self):
        hdr = {"INSTRUME": "ZWO CCD ASI2600MC Pro", "EXPTIME": 180.0, "GAIN": 100.0, "OFFSET": 10.0,
               "XBINNING": 1, "CCD-TEMP": -20.0}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "Autorun"
            (root / "Dark").mkdir(parents=True); (root / "Light" / "M 33").mkdir(parents=True)
            big = np.arange(8 * 20, dtype=np.uint16).reshape(8, 20)
            from astropy.io import fits
            for i in range(3):
                h = fits.PrimaryHDU(big); h.header.update(hdr)
                h.writeto(root / "Dark" / f"Dark_180s_20261031-2224{i}7_000{i}.fit")
            light = root / "Light" / "M 33" / "Light_M 33_180s_20261101-185448_0001.fit"
            self._write(light, (8, 12), hdr)
            with mock.patch.object(calib, "CACHE", Path(t) / "masters"):
                calib._mem.clear()
                name, files = calib.pick_set(light)
                self.assertTrue(name.endswith("_cut12x8"), name)
                self.assertEqual(len(files), 3)
                _, a = calib.master_for(light)
                self.assertEqual(a.shape, (8, 12))
                self.assertTrue(np.array_equal(a, big[:, :12].astype(np.float32)))   # the left part, not shifted
                self._write(root / "Dark" / "Dark_180s_20261030-200000_0001.fit", (8, 12), hdr, 7)
                name2, files2 = calib.pick_set(light)    # an exact-size dark (older) wins over the cut one
                self.assertFalse(name2.endswith("_cut12x8"), name2)
                self.assertEqual(files2[0].name, "Dark_180s_20261030-200000_0001.fit")
                self._write(root / "Dark" / "Dark_180s_20261031-230000_0009.fit", (8, 40), hdr)
                self.assertTrue(all(f.name != "Dark_180s_20261031-230000_0009.fit" for f in calib.pick_set(light)[1]))
