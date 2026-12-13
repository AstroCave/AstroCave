"""Framing: survey pictures kept on the Pi, refreshed when old or asked, trimmed to a size cap."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
import urllib.parse
from pathlib import Path

import _path  # noqa: F401
from acave_api.framing import FramingImages
from acave_devices.errors import ConfigError

JPEG = b"\xff\xd8\xff\xe0" + b"x" * 1000


class FramingTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.urls: list[str] = []
        self.offline = False
        self.f = FramingImages(self.d, fetch=self.fetch, max_mb=0.0035)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def fetch(self, url):
        if self.offline:
            raise OSError("network unreachable")
        self.urls.append(url)
        return JPEG

    def test_kept_reused_and_refreshed(self):
        data, info = self.f.image(40.9097, 62.4496, 6.5)
        self.assertEqual((data, info["cached"]), (JPEG, False))
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.urls[0]).query)
        self.assertEqual(set(q), {"hips", "width", "height", "fov", "projection", "coordsys", "ra", "dec", "format"})
        self.assertEqual(q["hips"], ["CDS/P/DSS2/color"])           # only the sky position and field go out
        _, info = self.f.image(40.91, 62.45, 6.5)                    # a nearby request: the same picture
        self.assertTrue(info["cached"])
        self.assertEqual(len(self.urls), 1)
        _, info = self.f.image(40.9097, 62.4496, 6.5, refresh=True)  # asked for: fetched again
        self.assertFalse(info["cached"])
        self.assertEqual(len(self.urls), 2)
        old = time.time() - 400 * 86400                               # a year and more: fetched again
        for p in (self.d / "framing").glob("*.jpg"):
            os.utime(p, (old, old))
        self.f.image(40.9097, 62.4496, 6.5)
        self.assertEqual(len(self.urls), 3)

    def test_offline_uses_the_kept_copy_or_says_why(self):
        self.f.image(10.0, 20.0, 2.0)
        old = time.time() - 400 * 86400
        for p in (self.d / "framing").glob("*.jpg"):
            os.utime(p, (old, old))
        self.offline = True
        data, info = self.f.image(10.0, 20.0, 2.0)
        self.assertTrue(info["stale"])
        self.assertEqual(data, JPEG)
        with self.assertRaisesRegex(ConfigError, "offline"):
            self.f.image(200.0, -30.0, 2.0)

    def test_size_cap_and_checks(self):
        for i in range(5):                                            # 3.5 kB cap, 1 kB pictures: oldest go
            self.f.image(10.0 * i, 0.0, 1.0)
        self.assertLessEqual(len(list((self.d / "framing").glob("*.jpg"))), 3)
        for bad in ((400, 0, 1), (10, 95, 1), (10, 0, 0.001), (10, 0, 50)):
            with self.assertRaises(ConfigError):
                self.f.image(*bad)
        with self.assertRaises(ConfigError):
            self.f.image(10, 0, 1, survey="sdss")

    def test_keeps_the_solved_frame_apart_from_the_cap(self):
        pv = self.d / "preview.jpg"
        pv.write_bytes(JPEG)
        self.f.keep_solved(pv, {"ra_deg": 40.9, "dec_deg": 62.45, "rotation_deg": -106.67, "scale_arcsec_px": 4.46},
                           3.87, 2.59)
        for i in range(6):
            self.f.image(10.0 * i, 0.0, 1.0)
        self.assertTrue((self.d / "framing" / "solved.jpg").exists())
        self.assertEqual(self.f.status()["solved"]["rotation_deg"], -106.67)


if __name__ == "__main__":
    unittest.main()
