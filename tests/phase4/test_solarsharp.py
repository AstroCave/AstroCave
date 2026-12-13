"""Sharpened Sun pictures and the spot box (acave_api/solarsharp.py, solar.py)."""
import json
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

import _path  # noqa: F401
from acave_api import solar, solarsharp
from acave_devices.errors import ConfigError
from test_sunreport import H, W, sun, write_ser


def edge_width(img, y, x0, x1):
    """10-90 % width (px) of the darkest dip along a row: smaller is sharper."""
    row = img[y, x0:x1].astype(float)
    lo, hi = row.min(), np.median(row)
    depth = hi - lo
    inside = np.nonzero(row < hi - 0.5 * depth)[0]
    return float(len(inside))


class Deconvolution(unittest.TestCase):
    def test_a_blurred_spot_comes_back_narrower_and_darker(self):
        yy, xx = np.indices((128, 128)).astype(np.float32)
        sharp = np.full((128, 128), 1000.0, np.float32)
        sharp *= 1 - 0.7 * np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / (2 * 2.0 ** 2))
        blurred = nd.gaussian_filter(sharp, 1.6)
        out = solarsharp.deconvolve(blurred, 1.6, 25)
        self.assertLess(out[64, 64], blurred[64, 64] - 20)       # the core darker again
        self.assertLess(edge_width(out, 64, 40, 88), edge_width(blurred, 64, 40, 88))
        self.assertAlmostEqual(float(np.median(out)), 1000.0, delta=5)   # the quiet Sun unchanged

    def test_the_colour_sensor_grid_is_taken_out_before_sharpening(self):
        yy, xx = np.indices((64, 64))
        checker = 1000.0 + 40.0 * ((xx + yy) % 2 * 2 - 1)    # a 2-pixel pattern, as a Bayer stack leaves
        out = solarsharp.no_grid(checker)
        self.assertLess(float(np.ptp(out[4:-4, 4:-4])), 1.0)   # gone (the reflected edges aside)

    def test_the_grid_filter_only_for_a_colour_sensor(self):
        """A mono ASI432MM must not lose its finest detail to the colour-grid filter."""
        import struct
        d = Path(tempfile.mkdtemp())
        mono = d / "sun_mono.ser"
        write_ser(mono, [np.zeros((H, W), np.uint16)], datetime(2026, 11, 24, 14, 0, tzinfo=timezone.utc))
        self.assertFalse(solarsharp.ser_is_colour(mono))
        colour = d / "sun_colour.ser"
        b = bytearray(mono.read_bytes())
        struct.pack_into("<i", b, 18, 8)   # ColorID 8: RGGB
        colour.write_bytes(bytes(b))
        self.assertTrue(solarsharp.ser_is_colour(colour))
        self.assertTrue(solarsharp.ser_is_colour(d / "missing.ser"))   # unknown: filtered (the safe side)

    def test_the_strengths_are_known(self):
        self.assertEqual(set(solarsharp.STRENGTHS), {"gentle", "strong"})


class Service(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        day = self.tmp / "data" / "Sun" / "2026-11-09"
        day.mkdir(parents=True)
        self.ser = day / "sun_2026-11-09@13-45-28.ser"
        write_ser(self.ser, [sun(seed=i) for i in range(12)], datetime(2026, 11, 9, 13, 45, 28, tzinfo=timezone.utc))
        self.s = solarsharp.SolarSharpen(self.tmp / "data")

    def test_three_files_next_to_the_recording_and_the_recording_untouched(self):
        before = self.ser.read_bytes()
        self.s.start("Sun/2026-11-09/sun_2026-11-09@13-45-28.ser", "gentle")
        for _ in range(400):
            if self.s.job.state != "working":
                break
            time.sleep(0.05)
        self.assertEqual(self.s.job.state, "done", self.s.job.error)
        names = sorted(p.name for p in self.ser.parent.iterdir())
        stem = self.ser.stem
        for x in ("_stack.tif", "_sharp.tif", "_sharp.png"):
            self.assertIn(stem + x, names)
        self.assertEqual(self.ser.read_bytes(), before)
        from PIL import Image
        with Image.open(self.ser.parent / (stem + "_sharp.tif")) as im:
            self.assertIn(im.mode, ("I;16", "I;16B", "I;16L", "I"))   # 16 bit
        self.assertTrue(self.s.picture("Sun/2026-11-09/sun_2026-11-09@13-45-28.ser").is_file())

    def test_written_solar_north_up_from_the_recordings_orientation(self):
        # a dark mark at the picture's right (x+) with solar north at 90 deg (right): turned 270 deg
        # clockwise it must land at the top
        img = np.full((101, 101), 1000.0, np.float32)
        img[45:56, 85:96] = 100.0
        out = solarsharp.north_up(img, {"rotate_deg": 270.0, "mirrored": False})
        y, x = np.unravel_index(int(np.argmin(out)), out.shape)
        self.assertLess(y, out.shape[0] * 0.25)
        self.assertAlmostEqual(x, out.shape[1] / 2, delta=8)
        # mirrored first: a mark on the right goes left, then 90 deg clockwise takes left to the top
        out = solarsharp.north_up(img, {"rotate_deg": 90.0, "mirrored": True})
        y, x = np.unravel_index(int(np.argmin(out)), out.shape)
        self.assertLess(y, out.shape[0] * 0.25)
        self.assertIs(solarsharp.north_up(img, None), img)
        # the job turns the pictures when the recording has an orientation, and says so
        self.ser.with_name(self.ser.name + ".orientation.json").write_text(json.dumps({"rotate_deg": 108.2,
                                                                                         "mirrored": False}))
        self.s.start("Sun/2026-11-09/sun_2026-11-09@13-45-28.ser", "gentle")
        for _ in range(400):
            if self.s.job.state != "working":
                break
            time.sleep(0.05)
        self.assertEqual(self.s.job.state, "done", self.s.job.error)
        self.assertIn("solar north up (turned 108.2 deg)", self.s.job.step)
        from PIL import Image
        with Image.open(self.ser.parent / (self.ser.stem + "_sharp.tif")) as im:
            self.assertIn("solar north up", im.tag_v2.get(270, ""))

    def test_only_sun_recordings_and_known_strengths(self):
        for bad in ("../x.ser", "Autorun/x.ser", "Sun/../../etc/passwd", "Sun/2026-11-09/none.ser"):
            with self.assertRaises(ValueError):
                self.s.start(bad)
        with self.assertRaisesRegex(ValueError, "strength"):
            self.s.start("Sun/2026-11-09/sun_2026-11-09@13-45-28.ser", "max")


class SpotBox(unittest.TestCase):
    def test_a_box_round_a_point_stays_on_the_sensor_with_an_even_corner(self):
        self.assertEqual(solar.box_frame(3000, 2000, 384, 6248, 4176), (2808, 1808, 384, 384))
        x, y, w, h = solar.box_frame(10, 4170, 400, 6248, 4176)   # near a corner: pushed back on
        self.assertEqual((x, y, w), (0, 4176 - 384, 384))
        self.assertEqual(x % 2 + y % 2, 0)
        with self.assertRaises(ConfigError):
            solar.box_frame(100, 100, 64, 6248, 4176)          # too small
        with self.assertRaises(ConfigError):
            solar.box_frame(100, 100, 4096, 1088, 1088)        # larger than the sensor

    def test_the_darkest_spot_is_found_not_the_limb(self):
        x, y, dark = solar.darkest_spot(sun().astype(np.float32))
        from test_sunreport import SPOTS
        self.assertLess(min(np.hypot(x - sx, y - sy) for sx, sy, _d in SPOTS), 10)   # on a spot, not the limb
        self.assertGreater(dark, 0.1)   # smoothed: small spots read shallower than their cores

    def test_a_frame_dimmed_by_cloud_is_never_the_one_used(self):
        # a nearly black frame can look "sharpest" (its noise blown up) and the sky was taken for a spot
        from acave_api import sunreport as sr
        good = sun().astype(np.uint16)
        dark = (np.random.default_rng(1).integers(0, 3, good.shape)).astype(np.uint16)
        data = np.stack([good, dark, good, dark])
        self.assertEqual(sr.clear_frames(data, range(4)), [0, 2])
        with self.assertRaisesRegex(ValueError, "dark"):
            sr.clear_frames(np.zeros((2, 50, 50), np.uint16), range(2))

    def test_black_is_not_a_spot(self):
        img = sun().astype(np.float32)
        img[300:340, 100:140] = 0.0          # a black hole inside the disk: sky or a dead patch, not a spot
        found = solar.darkest_spot(img)
        self.assertTrue(found is None or found[2] < 0.9)

    @staticmethod
    def _grainy_disk(seed=3):
        """A 640 px solar-scope disk with limb darkening, granulation-like blotches and read noise."""
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(seed)
        yy, xx = np.indices((640, 640)).astype(np.float32)
        rho = np.hypot(xx - 320, yy - 320) / 219
        disk = np.where(rho < 1, 3000.0 * (0.4 + 0.6 * np.sqrt(np.clip(1 - rho ** 2, 0, 1))), 30.0)
        grain = 1 + 0.02 * gaussian_filter(rng.standard_normal(disk.shape), 2.0) / 0.14
        return (disk * grain + rng.normal(0, 15, disk.shape)).astype(np.float32), xx, yy

    def test_a_small_spot_is_found(self):
        """5-12 px spots read under the cut at sigma 3, so the spot box was skipped on clear disks with spots in view."""
        img, xx, yy = self._grainy_disk()
        img *= np.where(np.hypot(xx - 355, yy - 383) < 3.5, 0.8, 1.0)          # a 7 px spot, 20 % dark
        found = solar.darkest_spot(img)
        self.assertIsNotNone(found)
        self.assertLess(np.hypot(found[0] - 355, found[1] - 383), 4)

    def test_granulation_and_noise_alone_are_not_a_spot(self):
        for seed in (3, 4, 5):
            self.assertIsNone(solar.darkest_spot(self._grainy_disk(seed)[0]), seed)

    def test_the_spot_box_looks_past_a_sharpest_frame_that_hides_the_spot(self):
        """The sharpest frame can have the spot blurred away while the next ones have it."""
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from test_promview import write_ser
        from datetime import datetime, timezone
        base = Path(tempfile.mkdtemp())
        day = base / "Sun" / "2026-12-04"
        day.mkdir(parents=True)
        rng = np.random.default_rng(9)
        frames = []
        for i in range(12):
            img, xx, yy = self._grainy_disk(seed=20 + i)
            img = img[160:480, 160:480] * 255.0 / 3200.0
            if i == 0:   # sharpest: crisp noise everywhere, and the spot washed out by seeing
                img = img + rng.normal(0, 25, img.shape)
            else:
                img = img * np.where(np.hypot(xx[160:480, 160:480] - 355, yy[160:480, 160:480] - 383) < 4, 0.75, 1.0)
            frames.append(np.clip(img, 0, 255))
        ser = day / "sun_2026-12-04@16-26-49.ser"
        write_ser(ser, frames, datetime(2026, 12, 4, 16, 26, 49, tzinfo=timezone.utc))
        ser.with_name(ser.name + ".orientation.json").write_text(json.dumps({"roi": [1000, 500, 320, 320]}))
        svc = solar.SolarService.__new__(solar.SolarService)
        svc.dir = base / "solar-records"
        box = svc.spot_box(384)
        self.assertLess(abs(box["x"] - (1000 + 195)) + abs(box["y"] - (500 + 223)), 6, box)

    def test_no_spot_on_a_clean_disk(self):
        yy, xx = np.indices((400, 400)).astype(np.float32)
        rho = np.hypot(xx - 200, yy - 200) / 150
        clean = np.where(rho < 1, 3000.0 * (0.4 + 0.6 * np.sqrt(np.clip(1 - rho ** 2, 0, 1))), 30.0)
        self.assertIsNone(solar.darkest_spot(clean))




class PatchStack(unittest.TestCase):
    """Limb patches take the whole-disk shift only; one resample per frame."""

    def test_the_limb_stays_round_and_where_it_is(self):
        from acave_api import mpstack
        rng = np.random.default_rng(3)
        frames = []
        for i in range(24):   # the disk wanders by sub-pixel amounts, as seeing moves it
            dy, dx = rng.uniform(-2.5, 2.5, 2)
            frames.append(np.clip(nd.shift(sun(seed=i, blur=0.3).astype(np.float32), (dy, dx), order=3), 0, 65535)
                          .astype(np.uint16))
        d = Path(tempfile.mkdtemp())
        ser = d / "sun_patch.ser"
        write_ser(ser, frames, datetime(2026, 11, 24, 14, 0, tzinfo=timezone.utc))
        img, used, n = mpstack.stack(ser, keep=1.0)
        self.assertEqual(n, 24)

        def limb(a):   # the filled disk's edge (the threshold leaves holes inside the disk: not the limb)
            a = np.asarray(a, np.float64)
            disk = nd.binary_fill_holes(a > 0.5 * np.percentile(a, 99.5))
            lab, k = nd.label(disk)
            disk = lab == 1 + int(np.argmax(nd.sum(disk, lab, range(1, k + 1))))
            cy, cx = nd.center_of_mass(disk)
            ys, xs = np.nonzero(disk ^ nd.binary_erosion(disk))
            r = np.hypot(ys - cy, xs - cx)
            return float(np.std(r)), float(np.median(r)), (cy, cx)
        sd, rad, (cy, cx) = limb(img)
        _, rad1, (cy1, cx1) = limb(sun(seed=0, blur=0.3))   # one frame where the disk was drawn
        self.assertLess(sd, 1.0)                              # round: one radius all the way round
        self.assertAlmostEqual(rad, rad1, delta=1.0)          # the same size as a single frame
        self.assertLess(np.hypot(cy - cy1, cx - cx1), 2.5)    # and where the frames had it


if __name__ == "__main__":
    unittest.main()
