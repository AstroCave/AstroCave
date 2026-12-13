"""Identifying filters: the same stars through each slot, light let through per colour."""

from __future__ import annotations

import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from acave_api import filterid, fits

H, W = 400, 600   # raw (Bayer) pixels
# what each slot lets through, per colour (red, green, blue): a measured wheel plus a guess
WHEEL = {"LPro": (0.80, 0.62, 0.75), "AntT": (0.05, 0.03, 0.035), "Slot 3": (0.06, 0.004, 0.002),
         "Slot 4": (0.0, 0.0, 0.0), "Raw": (1.0, 1.0, 1.0)}


def sky_raw(trans, seed):
    """An RGGB frame of a fixed star field seen through a filter letting ``trans`` (r, g, b) through, with a
    bright sky (moonlight) and the camera's offset."""
    rng = np.random.default_rng(seed)
    srng = np.random.default_rng(42)
    rgb = np.zeros((H // 2, W // 2, 3))
    yy, xx = np.mgrid[0:H // 2, 0:W // 2]
    for _ in range(30):
        x, y, f = srng.uniform(15, W // 2 - 15), srng.uniform(15, H // 2 - 15), srng.uniform(2e4, 1.5e5)
        colour = srng.uniform(0.6, 1.4, 3)
        star = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.3 ** 2))
        rgb += star[..., None] * f / (2 * np.pi * 1.3 ** 2) * colour * np.array(trans)
    rgb += 600 * np.array(trans) + 1000            # sky through the filter, plus the offset (not filtered)
    raw = np.zeros((H, W))
    raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2] = rgb[..., 0], rgb[..., 1], rgb[..., 1], rgb[..., 2]
    raw += rng.normal(0, 8, raw.shape)
    return np.clip(raw, 0, 65535).astype(np.uint16)


class FakeWheel:
    def __init__(self, names, slot):
        self.names, self.slot, self.moves = names, slot, []

    def status(self):
        return {"device": "EFW", "connected": True, "names": self.names, "slot": self.slot,
                "filter": self.names[self.slot - 1]}

    def set_slot(self, slot):
        self.moves.append(slot)
        self.slot = slot

    def wait_for(self, slot, timeout_s=60.0):
        assert self.slot == slot


class FakeCamera:
    def __init__(self, wheel, folder):
        self.wheel, self.folder, self.capture, self.n = wheel, Path(folder), None, 0

    @contextmanager
    def exclusive(self, timeout=0.0):
        yield "CAM"

    def configure(self, dev, kind, gain, offset, binning):
        pass

    def frame(self, dev, cap, index, keep=False):
        self.n += 1
        p = self.folder / f"f{self.n}.fit"
        fits.write_image(p, sky_raw(WHEEL[self.wheel.names[self.wheel.slot - 1]], self.n), {"BAYERPAT": ("RGGB", "")})
        cap.path = str(p)


class Classify(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(filterid.classify(1.0, [1.0, 1.0, 1.0])[0], "clear")
        self.assertEqual(filterid.classify(0.7, [0.8, 0.62, 0.75])[0], "broadband")
        self.assertEqual(filterid.classify(0.04, [0.05, 0.03, 0.035])[0], "multiband")
        self.assertEqual(filterid.classify(0.03, [0.09, 0.004, 0.002])[0], "ha")
        self.assertEqual(filterid.classify(0.03, [0.003, 0.08, 0.06])[0], "oiii")
        self.assertEqual(filterid.classify(0.001, [0.0, 0.0, 0.0])[0], "dark")
        self.assertEqual(filterid.classify(0.05, None)[0], "narrowband")   # mono camera

    def test_measured_on_a_rig(self):
        """ASI2600MC through a real wheel, against Raw."""
        self.assertEqual(filterid.classify(0.349, [0.227, 0.335, 0.448])[0], "broadband")   # light-pollution filter
        self.assertEqual(filterid.classify(0.018, [0.017, 0.018, 0.018])[0], "multiband")   # tri-band filter
        self.assertEqual(filterid.classify(0.44, [0.386, 0.479, 0.479])[0], "broadband")    # slot 3
        self.assertEqual(filterid.classify(0.0, [0.0, 0.0, 0.0])[0], "dark")                # slot 4


class Run(unittest.TestCase):
    def test_identifies_each_slot_and_puts_the_filter_back(self):
        with tempfile.TemporaryDirectory() as d:
            wheel = FakeWheel(list(WHEEL), 2)                     # imaging through AntT
            fid = filterid.FilterIdentify(FakeCamera(wheel, d), wheel, exposure_s=1.0)
            run = fid.start()
            for _ in range(600):
                if run.state != "running":
                    break
                time.sleep(0.05)
            self.assertEqual(run.state, "done", run.error)
            self.assertEqual(run.reference, 5)                    # Raw: measured first, against itself
            self.assertEqual(wheel.moves[0], 5)
            kinds = {r["name"]: r["kind"] for r in run.slots}
            self.assertEqual(kinds, {"LPro": "broadband", "AntT": "multiband", "Slot 3": "ha", "Slot 4": "dark",
                                     "Raw": "reference"})
            lpro = next(r for r in run.slots if r["name"] == "LPro")
            self.assertAlmostEqual(lpro["colour_pct"][0], 80, delta=5)   # the moonlit sky does not bias it
            self.assertEqual(wheel.slot, 2)                       # the imaging filter is back
            self.assertEqual(list(Path(d).iterdir()), [])         # frames removed

    def test_no_stars_says_where_to_point(self):
        with tempfile.TemporaryDirectory() as d:
            wheel = FakeWheel(["Raw", "Cap"], 1)
            WHEEL["Cap"] = (0.0, 0.0, 0.0)
            wheel.names = ["Cap", "Raw"]
            wheel.slot = 1
            cam = FakeCamera(wheel, d)
            fid = filterid.FilterIdentify(cam, wheel, exposure_s=1.0)
            fid.min_stars = 1000                                  # as if the frame held clouds only
            run = fid.start()
            for _ in range(200):
                if run.state != "running":
                    break
                time.sleep(0.05)
            self.assertEqual(run.state, "failed")
            self.assertIn("star field", run.error)
            self.assertEqual(wheel.slot, 1)


if __name__ == "__main__":
    unittest.main()
