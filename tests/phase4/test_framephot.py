"""Known variables are measured on every single frame (framephot.py), and the frame loader's hot-pixel
test no longer takes the middle out of stars (it cost G 11-13 stars 0.15-0.4 mag, a different share in every frame)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

import _path  # noqa: F401
from acave_transients import align, framephot, variables
from acave_transients.photometry import Star

COLOUR = np.array([[0.6, 1.0], [1.0, 0.5]], np.float32)   # RGGB: what a star's light does on each colour of pixel


def raw_frame(stars, shape=(600, 800), shift=(0.0, 0.0), sky=400.0, noise=6.0, seed=0, fwhm=2.2, hot=()):
    """A raw Bayer frame: stars [(x, y, light)] in raw pixels (their light summed over all colours), hot pixels
    [(x, y, level)]."""
    rng = np.random.default_rng(seed)
    h, w = shape
    a = np.full(shape, sky, np.float32) * np.tile(COLOUR, (h // 2, w // 2)) + rng.normal(0, noise, shape).astype(np.float32)
    s = fwhm / 2.3548
    yy, xx = np.mgrid[-8:9, -8:9]
    for x, y, f in stars:
        x, y = x + shift[0], y + shift[1]
        xi, yi = int(round(x)), int(round(y))
        if not (9 < xi < w - 9 and 9 < yi < h - 9):
            continue
        g = np.exp(-((xx - (x - xi)) ** 2 + (yy - (y - yi)) ** 2) / (2 * s * s))
        g = g / g.sum() * f
        col = np.tile(COLOUR, (h // 2 + 1, w // 2 + 1))[yi - 8:yi + 9, xi - 8:xi + 9]
        a[yi - 8:yi + 9, xi - 8:xi + 9] += g * col / COLOUR.mean()
    for x, y, v in hot:
        a[y, x] += v
    return a


def light(lum, x, y, r=5):
    p = lum[y - 12:y + 13, x - 12:x + 13]
    yy, xx = np.mgrid[-12:13, -12:13]
    rr = np.hypot(xx, yy)
    return float(p[rr <= r].sum() - np.median(p[rr > 8]) * (rr <= r).sum())


def lum_of(a):
    return a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]


class HotPixels(unittest.TestCase):
    def test_a_stars_middle_is_left_alone_whatever_its_brightness(self):
        stars = [(100 + 60 * i, 120 + 37 * (i % 9), f) for i, f in enumerate(np.geomspace(800, 400000, 11))]
        a = raw_frame(stars, seed=1)
        before = a.copy()
        n = align.lone_hot(a)
        for x, y, f in stars:
            b0, b1 = light(lum_of(before), int(x) // 2, int(y) // 2), light(lum_of(a), int(x) // 2, int(y) // 2)
            self.assertAlmostEqual(b1 / b0, 1.0, delta=0.005, msg=f"a star of {f:.0f} lost light")
        self.assertLess(n, 20)

    def test_the_old_superpixel_test_would_have_cut_them(self):
        """What 0.13.337 did, kept here as the measure of the fault."""
        from scipy import ndimage
        stars = [(200, 200, 200000.0), (400, 300, 60000.0)]
        lum = lum_of(raw_frame(stars, seed=2))
        med = ndimage.median_filter(lum, 3)
        d = lum - med
        s = 1.4826 * np.median(np.abs(d[::4, ::4])) + 1e-6
        hot = d > 8 * s
        lone = hot & (ndimage.maximum_filter(np.where(hot, 0, d), 3) < 3 * s)
        cut = lum.copy(); cut[lone] = med[lone]
        self.assertLess(light(cut, 100, 100) / light(lum, 100, 100), 0.9)

    def test_lone_hot_pixels_go(self):
        hot = [(151, 90, 3000.0), (300, 411, 800.0), (640, 222, 20000.0)]
        a = raw_frame([], seed=3, hot=hot)
        clean = raw_frame([], seed=3)
        self.assertEqual(align.lone_hot(a), 3)
        for x, y, _ in hot:
            self.assertLess(abs(a[y, x] - clean[y, x]), 40.0)

    def test_the_loader_reports_clipped_pixels(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.clip(raw_frame([(300, 200, 3.0e6), (500, 400, 5000.0)], seed=4), 0, 65535).astype(np.uint16)
            p = Path(d) / "f.fit"
            fits.PrimaryHDU(a).writeto(p)
            sat: list = []
            lum = align.luminance(p, calibrate=False, sat=sat)
            self.assertEqual(sat[0].shape, lum.shape)
            self.assertTrue(sat[0][100, 150])
            self.assertFalse(sat[0][200, 250])


def field_of(n=260, seed=5, shape=(600, 800)):
    """Comparison stars spread over the lum grid: rows (x, y, G) in reference (superpixel) pixels."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        x, y = rng.uniform(40, shape[1] // 2 - 40), rng.uniform(40, shape[0] // 2 - 40)
        if all(np.hypot(x - a, y - b) > 14 for a, b, _ in pts):
            pts.append((x, y, rng.uniform(11.2, 14.8)))
    return np.array(pts)


def flux_of(g):
    return 10 ** (-0.4 * (np.asarray(g) - 25.0))


def fake_nights(comps, var_mags, n_frames=10, noise=0.02, seed=6):
    """measure_night()-shaped nights: var_mags = {night: [per-frame magnitudes of each variable]} ([F, V])."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, (night, vm) in enumerate(sorted(var_mags.items())):
        vm = np.asarray(vm, float)
        F = len(vm)
        tr = rng.uniform(0.6, 1.0, F)[:, None]                         # thin cloud, frame by frame
        fc = flux_of(comps[:, 2])[None, :] * tr * (1 + rng.normal(0, noise, (F, len(comps))))
        fv = flux_of(vm) * tr * (1 + rng.normal(0, noise, vm.shape))
        fl = np.hstack([fc, fv]).astype(np.float32)
        out[night] = {"jd": 2461000.5 + k + np.arange(F) * 70 / 86400.0, "flux": fl, "err": (0.01 * fl).astype(np.float32),
                      "clip": np.zeros(fl.shape, bool), "frames": [f"{night}_{i}.fit" for i in range(F)], "left_out": {}}
    return out


class Reduce(unittest.TestCase):
    def setUp(self):
        self.comps = field_of()
        self.stars = [dict(v, ra=10.0, dec=60.0, type="EW", max="13.0", min="13.4") for v in self._stars()]

    @staticmethod
    def _stars():
        return       [{"name": "EW Test", "x": 200.0, "y": 150.0, "max_mag": 13.0, "min_mag": 13.4, "amp": 0.4,
                       "period": 0.5, "epoch": 2461000.0},
                      {"name": "Steady Test", "x": 120.0, "y": 90.0, "max_mag": 13.5, "min_mag": 13.55, "amp": 0.05},
                      {"name": "Other Band Test", "x": 300.0, "y": 210.0, "max_mag": 11.0, "min_mag": 11.8, "amp": 0.8},
                      {"name": "Running Test", "x": 250.0, "y": 100.0, "max_mag": 13.0, "min_mag": 13.6, "amp": 0.6}]

    def nights(self, n_frames=10):
        run = np.linspace(0, 0.25, n_frames)
        return fake_nights(self.comps, {
            "2026-11-19": np.column_stack([np.full(n_frames, 13.05), np.full(n_frames, 13.52), np.full(n_frames, 13.0), np.full(n_frames, 13.2)]),
            "2026-11-20": np.column_stack([np.full(n_frames, 13.35), np.full(n_frames, 13.52), np.full(n_frames, 13.0), 13.2 + run]),
            "2026-11-21": np.column_stack([np.full(n_frames, 13.05), np.full(n_frames, 13.52), np.full(n_frames, 13.0), np.full(n_frames, 13.2)])})

    def test_a_third_of_a_magnitude_between_nights_is_a_change_and_a_steady_star_is_not(self):
        models = framephot.reduce(self.stars, self.comps, self.nights(), (150.0, 68.0))
        for v in self.stars:
            framephot.judge(v)
        ew, steady = self.stars[0], self.stars[1]
        self.assertEqual(len(ew["points"]), 3)
        self.assertTrue(ew["changed"])
        self.assertAlmostEqual(ew["spread"], 0.30, delta=0.04)
        self.assertLess(max(p["err"] for p in ew["points"]), 0.03)       # the stacks' way had +-0.1 here
        self.assertFalse(steady["changed"])
        self.assertAlmostEqual(steady["mean_mag"], 13.52, delta=0.03)
        self.assertIn("phase", ew["points"][0])
        self.assertEqual(ew["points"][0]["frames"], 10)
        self.assertLess(max(b for _, b in models["2026-11-20"]["change"]), 0.03)

    def test_a_star_steadily_off_its_catalogue_range_is_not_an_event(self):
        framephot.reduce(self.stars, self.comps, self.nights(), (150.0, 68.0))
        v = self.stars[2]
        framephot.judge(v)
        self.assertFalse(v["far"])
        self.assertFalse(v["changed"])
        self.assertAlmostEqual(v["offset"], 1.2, delta=0.05)
        self.assertIn("not a change", v["note"])

    def test_a_run_through_one_night_is_said(self):
        framephot.reduce(self.stars, self.comps, self.nights(), (150.0, 68.0))
        v = self.stars[3]
        framephot.judge(v)
        self.assertEqual([w["night"] for w in v["within"]], ["2026-11-20"])
        self.assertAlmostEqual(v["within"][0]["mag"], 0.25, delta=0.05)
        self.assertTrue(v["changed"])
        self.assertIn("fading during 2026-11-20", v["note"])
        self.assertEqual(self.stars[1]["within"], [])

    def test_a_run_no_larger_than_the_stars_own_frame_errors_is_not_said(self):
        # M 74: mag-15 stars at +-0.2-0.3 a frame "changed 0.6 mag in 11 minutes" (judged by brighter stars)
        nights = self.nights()
        for d in nights.values():
            d["err"][:, -1] = 0.25 * d["flux"][:, -1]
        framephot.reduce(self.stars, self.comps, nights, (150.0, 68.0))
        self.assertEqual(self.stars[3]["within"], [])

    def test_a_clipped_frame_is_not_used(self):
        nights = self.nights()
        nc = len(self.comps)
        nights["2026-11-20"]["clip"][:, nc + 1] = True                  # the steady star, clipped all night
        nights["2026-11-20"]["flux"][:, nc + 1] *= 0.6
        framephot.reduce(self.stars, self.comps, nights, (150.0, 68.0))
        v = self.stars[1]
        framephot.judge(v)
        self.assertEqual([p["night"] for p in v["points"]], ["2026-11-19", "2026-11-21"])
        self.assertEqual(v["clipped"], 1)
        self.assertFalse(v["changed"])

    def test_the_curve_and_the_csv(self):
        framephot.reduce(self.stars, self.comps, self.nights(), (150.0, 68.0))
        for v in self.stars:
            framephot.judge(v)
        rows = framephot.csv_rows({"stars": self.stars})
        self.assertEqual(rows[0][:3], ["name", "night", "hjd_utc"])
        self.assertEqual(len(rows), 1 + 4 * 30)
        g = framephot.svg(self.stars[0])
        self.assertTrue(g.startswith("<svg") and g.count("<circle") == 30)
        page = variables.html({"stars": self.stars, "nights": ["2026-11-19", "2026-11-20", "2026-11-21"], "measured": 4,
                               "in_field": 4, "method": "frames", "frames": 30, "precision_mag": 0.02,
                               "shows_changes_from_mag": 0.14, "frame_precision_mag": 0.03}, str)
        self.assertIn("frame by frame", page)
        self.assertIn("<svg", page)
        self.assertNotIn("{prec}", page)


class WholePass(unittest.TestCase):
    """Real files: raw frames written to disk, matched to the reference, measured where the camera recorded them."""

    def test_frames_on_disk_are_measured_and_kept(self):
        comps = field_of(n=150, seed=8)
        zero = 23.5
        f_of = lambda g: 10 ** (-0.4 * (g - zero))  # noqa: E731
        var = (200.3, 150.6)
        to_pixel = lambda ra, dec: (ra, dec)  # noqa: E731 - the "sky" is the reference picture itself
        field = [Star(x, y, g) for x, y, g in comps] + [Star(var[0], var[1], 13.0)]
        vlist = [{"name": "EW Disk", "ra": var[0], "dec": var[1], "type": "EW", "max": "13.0", "min": "13.4", "period": 0.5,
                  "epoch": 2461000.0, "band": "V"}]
        with tempfile.TemporaryDirectory() as d:
            files = {}
            ref_lum = None
            for k, (night, vmag) in enumerate((("2026-11-19", 13.0), ("2026-11-20", 13.3))):
                files[night] = []
                for i in range(5):
                    shift = (1.7 * i + 3.0 * k, -1.1 * i + 2.0 * k)
                    stars = [(2 * x + 0.5, 2 * y + 0.5, f_of(g)) for x, y, g in comps] + [(2 * var[0] + 0.5, 2 * var[1] + 0.5, f_of(vmag))]
                    a = np.clip(raw_frame(stars, shift=shift, seed=100 + 10 * k + i), 0, 65535).astype(np.uint16)
                    p = Path(d) / f"Light_{night}_{i}.fit"
                    h = fits.Header(); h["DATE-OBS"] = f"{night}T02:{10 + 2 * i:02d}:00.000"; h["EXPTIME"] = 60.0
                    fits.PrimaryHDU(a, h).writeto(p)
                    files[night].append(str(p))
                    if ref_lum is None:
                        ref_lum = align.luminance(p, calibrate=False)
            ref_bg = ref_lum - align.background(ref_lum)
            ref_stars = align.stars(ref_lum, 4000)
            cache = Path(d) / "cache"
            said = []
            out = framephot.monitor(vlist, field, to_pixel, ref_bg, 1e9, files, ref_stars, (150.0, 68.0), cache, 1, said.append)
            self.assertEqual(out["method"], "frames")
            self.assertEqual(out["frames"], 10)
            v = out["stars"][0]
            self.assertEqual([p["frames"] for p in v["points"]], [5, 5])
            self.assertAlmostEqual(v["points"][1]["mag"] - v["points"][0]["mag"], 0.30, delta=0.05)
            self.assertTrue(v["changed"], v["note"])
            self.assertTrue((cache / "2026-11-19.frames.npz").exists())
            again = framephot.monitor(vlist, field, to_pixel, ref_bg, 1e9, files, ref_stars, (150.0, 68.0), cache, 1, said.append)
            self.assertIn("2 nights from the cache", said[-1])
            self.assertEqual(again["stars"][0]["points"], v["points"])


if __name__ == "__main__":
    unittest.main()
