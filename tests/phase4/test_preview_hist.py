import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
import numpy as np
from acave_api import fits
from acave_api.camera import fast_readout, full_depth
from acave_api.preview import HIST_BINS, bright_disk, hist_file, histogram, make_preview, stats_file


class HistogramTests(unittest.TestCase):
    def test_colour_frame_counts_each_colour_from_its_own_cells(self):
        a = np.zeros((400, 600), np.uint16)
        a[0::2, 0::2] = 60000          # R (RGGB)
        a[0::2, 1::2] = a[1::2, 0::2] = 30000
        a[1::2, 1::2] = 65535          # B: saturated
        h = histogram(a, 65535.0, "RGGB")
        self.assertEqual((h["bins"], h["full"]), (HIST_BINS, 65535.0))
        self.assertEqual(int(np.argmax(h["r"])), 60000 * HIST_BINS // 65536)
        self.assertEqual(int(np.argmax(h["g"])), 30000 * HIST_BINS // 65536)
        self.assertEqual(int(np.argmax(h["b"])), HIST_BINS - 1)   # saturation lands in the last bin
        self.assertEqual(sum(h["g"]), 2 * sum(h["r"]))
        self.assertNotIn("l", h)

    def test_mono_frame_and_sampling(self):
        a = np.random.default_rng(1).integers(0, 256, (2000, 3000)).astype(np.uint8)
        h = histogram(a, 255.0)
        self.assertEqual(list(h), ["full", "bins", "l"])
        self.assertLess(sum(h["l"]), 600_000)                 # sampled, not every pixel
        self.assertGreater(min(h["l"]), 0.5 * max(h["l"]))     # flat stays flat

    def test_a_preview_writes_its_histogram_beside_it(self):
        d = Path(tempfile.mkdtemp())
        img = np.full((60, 80), 1000, np.uint16)
        fits.write_image(d / "f.fits", img, {"BAYERPAT": ("RGGB", ""), "EXPTIME": (0.002, ""), "GAIN": (100, ""),
                                             "XBINNING": (2, ""), "FILTER": ("Raw", "")})
        st = make_preview(d / "f.fits", d / "main.jpg", measure_stars=False)
        self.assertEqual(st["used"]["bits"], 16)                 # what the frame was taken with, for its caption
        self.assertEqual(json.loads(stats_file(d / "main.jpg").read_text())["used"]["gain"], 100)   # kept for a restart
        self.assertEqual((st["used"]["exposure_s"], st["used"]["gain"], st["used"]["bin"], st["used"]["filter"]),
                         (0.002, 100, 2, "Raw"))
        h = json.loads(hist_file(d / "main.jpg").read_text())
        self.assertEqual(h["full"], 65535.0)
        self.assertEqual(int(np.argmax(h["r"])), 1000 * HIST_BINS // 65536)


class DisplayTests(unittest.TestCase):
    def test_the_sun_is_shown_straight_and_stars_stretched(self):
        """A Sun at 67 % must not look burnt out under the night stretch."""
        yy, xx = np.mgrid[0:600, 0:800]
        sun = np.full((600, 800), 300, np.uint16)
        sun[(xx - 400) ** 2 + (yy - 300) ** 2 < 120 ** 2] = 44000
        self.assertTrue(bright_disk(sun))
        stars = np.random.default_rng(2).normal(800, 30, (600, 800)).astype(np.uint16)
        for x, y in np.random.default_rng(3).integers(10, 590, (300, 2)):
            stars[y - 2:y + 3, x - 2:x + 3] = 65535          # 300 saturated stars
        self.assertFalse(bright_disk(stars))
        # offset 10 lifted a night sky to 108 ADU, the stars ~200 (a few brighter): half the brightest
        # was under the sky, the whole frame counted as a "disk" and the preview came out blue
        lifted = np.random.default_rng(4).normal(108, 6, (600, 800)).astype(np.uint16)
        for x, y in np.random.default_rng(5).integers(10, 590, (200, 2)):
            lifted[y - 1:y + 2, x - 1:x + 2] = 200
        self.assertFalse(bright_disk(lifted))
        d = Path(tempfile.mkdtemp())
        fits.write_image(d / "sun.fits", sun)
        st = make_preview(d / "sun.fits", d / "sun.jpg", measure_stars=False)
        self.assertEqual(st["display"], "linear")
        from PIL import Image
        a = np.asarray(Image.open(d / "sun.jpg"))
        self.assertLess(int(a[300, 700]), 20)                 # the sky beside the Sun stays dark (no glow lifted)
        self.assertGreater(int(a[300, 400]), 230)             # the disk at its own level


class FastReadoutTests(unittest.TestCase):
    def test_switches_only_when_the_camera_has_it_and_it_differs(self):
        log = []
        props = {"CCD_CONTROLS": {"Gain": 100, "HighSpeedMode": 1}}
        c = SimpleNamespace(get=lambda d, n: SimpleNamespace(values=props[n]) if n in props else None,
                            set=lambda d, n, v, timeout=0: (log.append(v), props[n].update(v)))
        fast_readout(c, "Cam", False, 1.0)
        fast_readout(c, "Cam", False, 1.0)
        self.assertEqual(log, [{"HighSpeedMode": 0}])         # once; the gain untouched
        props["CCD_CONTROLS"] = {"Gain": 100}                 # a camera without it
        fast_readout(c, "Cam", True, 1.0)
        self.assertEqual(len(log), 1)


class FullDepthTests(unittest.TestCase):
    def test_still_frames_go_back_to_16_bits(self):
        """A solar recording can leave the ASI2600MC at 8 bits and the next still frames were 8-bit."""
        log = []
        props = {"CCD_VIDEO_FORMAT": {"ASI_IMG_RAW8": True, "ASI_IMG_RGB24": False, "ASI_IMG_RAW16": False}}
        c = SimpleNamespace(get=lambda d, n: SimpleNamespace(values=props[n]) if n in props else None,
                            set=lambda d, n, v, timeout=0: (log.append(v), props[n].update(
                                {k: k in v for k in props[n]})))
        full_depth(c, "Cam", 1.0)
        full_depth(c, "Cam", 1.0)
        self.assertEqual(log, [{"ASI_IMG_RAW16": True}])   # once
        self.assertTrue(props["CCD_VIDEO_FORMAT"]["ASI_IMG_RAW16"])
        props["CCD_VIDEO_FORMAT"] = {"MONO8": True}           # another driver: left alone
        full_depth(c, "Cam", 1.0)
        self.assertEqual(len(log), 1)


if __name__ == "__main__":
    unittest.main()
