"""spectrakit: the Star Analyser module any host can use. Its decisions on synthetic frames, its whole
procedure against a simulated sky (a host that only renders where the star would fall), the reference stars against
AstroCave's own star catalogue, and the command line."""
import json
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from spectrakit import capture, host as skhost, reference

CEIL = 65520.0


def render(shape, star, rate, seconds, direction=-1, slope=-0.05, length=1100, bg=1200.0):
    """A grating frame: the star's zero order at ``star`` (if on the sensor) and its spectrum ``length`` px to one
    side, the spectrum's peak ``rate`` counts a second above the sky."""
    a = np.full(shape, bg)
    sx, sy = star
    if -60 < sx < shape[1] + 60 and -60 < sy < shape[0] + 60:
        yy, xx = np.indices(shape)
        dist = (xx - sx) * direction
        trace = sy + slope * dist
        a += rate * seconds * np.exp(-0.5 * ((yy - trace) / 2) ** 2) * ((dist >= 80) & (dist <= length))
        a += 400000 * seconds * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / 8)
    return np.minimum(a, CEIL)


class SkyHost:
    """A telescope that only exists on paper: centring lands within a few arcsec of the aim, and a test frame shows
    the star where the true (hidden) camera orientation puts it."""
    tolerance_arcsec = 60.0

    def __init__(self, axes=(1, -1, 1), rotation=30.0, scale=2.0, star=(5.5, 20.0), rate=60000.0, memory=None,
                 shape=(900, 1600)):
        self.axes, self.rotation, self.scale, self.star, self.rate, self.shape = axes, rotation, scale, star, rate, shape
        self.memory = dict(memory or {})
        self.pointing = None
        self.centres, self.frames, self.notes, self.on_grating = [], [], [], False

    def centre(self, ra, dec, label):
        self.on_grating = False
        ra2, dec2 = capture.offset_point(ra, dec, 4.0, -3.0)   # a few arcsec off, as a real centring
        self.pointing = {"ra_hours": ra2, "dec_deg": dec2, "scale_arcsec_px": self.scale, "rotation_deg": self.rotation}
        self.centres.append(label)
        return dict(self.pointing)

    def grating(self):
        self.on_grating = True

    def where(self):
        c = (self.shape[1] / 2, self.shape[0] / 2)
        return capture.predict(self.star, self.pointing, c, self.axes)

    def test_frame(self, seconds):
        assert self.on_grating, "test frames go through the grating"
        self.frames.append(seconds)
        return render(self.shape, self.where(), self.rate, seconds), {"EXPTIME": seconds}, CEIL

    def note(self, text, level="info"):
        self.notes.append(text)

    def stopped(self):
        return False

    def remember(self, memory):
        self.memory = dict(memory)


class Decisions(unittest.TestCase):
    def test_a_test_frame_finds_the_star_its_side_and_how_bright_the_spectrum_is(self):
        m = capture.measure(render((900, 1600), (1400, 450), 30000.0, 1.0), {}, CEIL)
        self.assertTrue(m["spectrum"])
        self.assertLess(math.hypot(m["star"][0] - 1400, m["star"][1] - 450), 5)
        self.assertEqual(m["direction"], -1)
        self.assertAlmostEqual(m["slope"], -0.05, delta=0.01)
        self.assertAlmostEqual(m["fraction"], 30000 / (CEIL - 1200), delta=0.03)   # the spectrum, never the star
        self.assertGreater(m["reach"][1], 1000)
        self.assertFalse(m["cut_off"])

    def test_the_star_nearest_where_it_is_expected_is_taken(self):
        a = np.maximum(render((900, 1600), (1400, 300), 30000.0, 1.0), render((900, 1600), (700, 650), 30000.0, 2.0))
        self.assertLess(abs(capture.measure(a, {}, CEIL)["star"][0] - 700), 3)                 # the brighter one
        self.assertLess(abs(capture.measure(a, {}, CEIL, (1390, 310), 100)["star"][0] - 1400), 3)

    def test_the_exposure_brings_the_spectrum_to_about_sixty_percent(self):
        def m(frac, clipped=0):
            return {"spectrum": True, "fraction": frac, "clipped": clipped}
        self.assertEqual(capture.next_exposure(m(0.6), 2.0)[0], 2.0)
        self.assertAlmostEqual(capture.next_exposure(m(0.2), 2.0)[0], 6.0)
        self.assertAlmostEqual(capture.next_exposure(m(0.9), 2.0)[0], 1.33)
        self.assertAlmostEqual(capture.next_exposure(m(0.99, clipped=40), 2.0)[0], 0.6)   # clipped: well down
        self.assertEqual(capture.next_exposure(None, 2.0)[0], 6.0)                        # nothing seen: longer
        self.assertEqual(capture.next_exposure(None, 200.0)[0], capture.MAX_EXPOSURE_S)

    def test_the_star_goes_to_the_edge_opposite_its_spectrum(self):
        self.assertEqual(capture.goal((900, 1600), -1, 0.0, 150)[0], 1450)
        self.assertEqual(capture.goal((900, 1600), 1, 0.0, 150)[0], 150)
        # a trace sloping down to the left (-0.05 rows per px out): the star sits low so the trace stays central
        self.assertGreater(capture.goal((900, 1600), -1, -0.05, 150)[1], 450)

    def test_sky_and_pixel_offsets_agree_for_every_camera_orientation(self):
        star, centre = (5.5, 20.0), (800, 450)
        for cand in capture.CANDIDATES:
            with self.subTest(cand=cand):
                ra, dec = capture.aim_for(star, (1400, 300), centre, 2.0, 30.0, cand)
                seen = capture.predict(star, {"ra_hours": ra, "dec_deg": dec, "scale_arcsec_px": 2.0,
                                              "rotation_deg": 30.0}, centre, cand)
                self.assertLess(math.hypot(seen[0] - 1400, seen[1] - 300), 0.5)

    def test_one_diagonal_move_tells_how_the_camera_lies(self):
        star, centre = (5.5, 20.0), (800, 450)
        for true in capture.CANDIDATES:
            with self.subTest(true=true):
                ra, dec = capture.aim_for(star, (1100, 650), centre, 2.0, 30.0, capture.CANDIDATES[0])
                solved = {"ra_hours": ra, "dec_deg": dec, "scale_arcsec_px": 2.0, "rotation_deg": 30.0}
                seen = capture.predict(star, solved, centre, true)
                cand, miss = capture.learn_mapping(star, solved, centre, seen)
                self.assertEqual(cand, true)
                self.assertLess(miss, 0.5)


class Procedure(unittest.TestCase):
    def test_the_star_is_put_at_the_edge_with_the_exposure_set_whatever_way_the_camera_lies(self):
        for axes in capture.CANDIDATES:
            with self.subTest(axes=axes):
                h = SkyHost(axes=axes, rate=60000.0)
                p = skhost.prepare(h, "Vega", *h.star, seconds=1.0)
                self.assertTrue(p.placed)
                self.assertEqual(p.direction, -1)
                self.assertGreater(p.star_px[0], 1600 - 220)   # the right edge: the spectrum runs left
                self.assertLess(math.hypot(p.star_px[0] - p.goal_px[0], p.star_px[1] - p.goal_px[1]), 60)
                self.assertTrue(capture.PEAK_LOW <= p.fraction <= capture.PEAK_HIGH, p.fraction)
                self.assertLess(p.exposure_s, 1.0)            # 1 s clipped the spectrum: shorter
                self.assertEqual(tuple(h.memory["axes"]), axes)
                self.assertFalse(p.cut_off)

    def test_what_was_learnt_is_used_next_time(self):
        h = SkyHost(memory={"axes": [1, -1, 1]})
        p = skhost.prepare(h, "Altair", *h.star, seconds=0.5)
        self.assertTrue(p.placed)
        self.assertEqual(len(h.centres), 2)   # the target, then the star to the edge: no learning move

    def test_no_spectrum_at_any_exposure_says_so(self):
        h = SkyHost(rate=0.0)
        h.star_glow = 0
        with self.assertRaises(capture.NoSpectrum):
            skhost.prepare(h, "nothing", *h.star, seconds=100.0)

    def test_a_stop_ends_it(self):
        h = SkyHost()
        h.stopped = lambda: True
        with self.assertRaises(skhost.Stopped):
            skhost.prepare(h, "Vega", *h.star, seconds=1.0)


class ReferenceStars(unittest.TestCase):
    def test_the_list_matches_astrocaves_star_catalogue_and_is_a_type(self):
        cat = json.loads((_path.PHASE4 / "acave_api" / "static" / "sky" / "stars.json").read_text())
        rows = [r for r in (cat if isinstance(cat, list) else cat.get("stars", [])) if isinstance(r, list)]
        for name, ra, dec, mag, sp in reference.STARS:
            with self.subTest(name):
                hit = [r for r in rows if str(r[4]).split(" \u00b7 ")[0] == name]
                self.assertTrue(hit, f"{name} not in stars.json")
                r = hit[0]
                self.assertLess(abs(r[0] - ra * 15), 0.05)
                self.assertLess(abs(r[1] - dec), 0.05)
                self.assertLess(abs(r[2] - mag), 0.15)
                self.assertLess(r[3], 0.35)       # B-V: white (A-type), not a yellow or red star
                self.assertTrue(sp.startswith("A"))

    def test_one_up_near_the_targets_altitude_is_chosen(self):
        when = datetime(2026, 11, 14, 3, 0, tzinfo=timezone.utc)
        s = reference.choose(39.0, -84.0, 50.0, when)
        self.assertIsNotNone(s)
        self.assertGreaterEqual(s["alt_deg"], 30)
        alt, _ = reference.altaz(s["ra_hours"], s["dec_deg"], 39.0, -84.0, when)
        self.assertAlmostEqual(alt, s["alt_deg"], delta=0.2)
        self.assertIsNone(reference.choose(39.0, -84.0, 50.0, when, min_alt=89.0))
        # a local horizon of 80 deg everywhere leaves nothing
        self.assertIsNone(reference.choose(39.0, -84.0, 50.0, when, horizon=lambda az: 80.0))

    def test_vega_overhead_in_the_evening_from_ohio(self):
        # 2026-11-14 00:00 UTC: Vega in the west, about 55-60 deg up from 39 N 84 W
        alt, az = reference.altaz(18.61565, 38.78369, 39.0, -84.0, datetime(2026, 11, 14, 0, 0, tzinfo=timezone.utc))
        self.assertTrue(45 < alt < 70, alt)
        self.assertTrue(250 < az < 310, az)


class CommandLine(unittest.TestCase):
    def run_cli(self, *args):
        p = subprocess.run([sys.executable, "-m", "spectrakit", *args], capture_output=True, text=True,
                           cwd=str(_path.PHASE4), timeout=120)
        return p.returncode, json.loads(p.stdout)

    def test_decisions_come_back_as_json(self):
        code, out = self.run_cli("goal", "--shape", "900", "1600", "--direction", "-1", "--slope", "0", "--margin", "150")
        self.assertEqual((code, out["star_px"][0]), (0, 1450))
        code, out = self.run_cli("aim", "--star", "5.5", "20", "--want", "1400", "450", "--centre", "800", "450",
                                 "--scale", "2", "--rotation", "0", "--axes", "1", "1", "1")
        self.assertEqual(code, 0)
        self.assertAlmostEqual(out["dec_deg"], 20.0, delta=0.01)
        code, out = self.run_cli("reference", "--lat", "39", "--lon", "-84", "--min-alt", "-90")
        self.assertEqual(code, 0)
        self.assertIn(out["name"], [s[0] for s in reference.STARS])

    def test_a_frame_is_measured_from_its_file(self):
        sys.path.insert(0, str(Path(__file__).parent))
        from test_spectro import fits   # noqa: PLC0415 - the same tiny FITS writer
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.fit"
            fits(p, render((900, 1600), (1400, 450), 30000.0, 1.0), {"INSTRUME": "'ZWO ASI585MC Pro'"})
            code, out = self.run_cli("exposure", str(p), "--seconds", "1")
            self.assertEqual(code, 0, out)
            self.assertTrue(out["right"])
            self.assertEqual(out["measure"]["direction"], -1)
            code, out = self.run_cli("measure", str(Path(d) / "missing.fit"))
            self.assertEqual(code, 2)
            self.assertIn("error", out)


if __name__ == "__main__":
    unittest.main()
