"""Known variables are measured on every usable night (the search itself reports only what is new), from
the whole VSX kept on this computer."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_transients import variables, vsxlocal
from acave_transients.inject import add
from acave_transients.photometry import Star

PX = 1000.0   # pixels per degree in these pictures
to_pixel = lambda ra, dec: (ra * PX, dec * PX)  # noqa: E731


def picture(stars, scale=1.0, seed=0, shape=(700, 900)):
    """stars: [(x, y, G)]; light = scale x 10^(-0.4 (G - 20))."""
    rng = np.random.default_rng(seed)
    img = rng.normal(0.0, 3.0, shape).astype(np.float32)
    xy = np.array([(x, y) for x, y, _ in stars], float)
    f = np.array([scale * 10 ** (-0.4 * (g - 20.0)) for _, _, g in stars])
    return add(img, xy, f, 3.0)


class Monitor(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.comps = [(float(x), float(y), float(g)) for x, y, g in
                      zip(rng.uniform(60, 840, 40), rng.uniform(60, 640, 40), rng.uniform(11.5, 14.5, 40))]
        self.field = [Star(x / PX, y / PX, g, f"Gaia {i}") for i, (x, y, g) in enumerate(self.comps)]
        self.vsx = [{"name": "ES Test", "ra": 0.450, "dec": 0.350, "type": "EW", "max": "12.00", "min": "12.40",
                     "period": 0.5, "epoch": 2461360.0, "band": "V"},
                    {"name": "Steady Test", "ra": 0.250, "dec": 0.200, "type": "ROT", "max": "13.00", "min": "13.03",
                     "period": None, "epoch": None, "band": "G"},
                    {"name": "Too Faint", "ra": 0.650, "dec": 0.500, "type": "M", "max": "17.5", "min": "<21",
                     "period": None, "epoch": None, "band": "V"},
                    {"name": "U Gem Test", "ra": 0.700, "dec": 0.150, "type": "UG", "max": "14.0", "min": "14.6",
                     "period": None, "epoch": None, "band": "V"}]
        self.field += [Star(0.450, 0.350, 12.0, "Gaia ES"), Star(0.250, 0.200, 13.0, "Gaia steady"), Star(0.700, 0.150, 14.3, "Gaia UG")]

    def nights(self, es=(12.0, 12.4), ug=(14.3, 14.3)):
        out = {}
        for i, (n, scale) in enumerate((("2026-11-20", 1.0), ("2026-11-21", 2.3))):   # the second night twice as deep
            stars = self.comps + [(450, 350, es[i]), (250, 200, 13.0), (700, 150, ug[i])]
            out[n] = picture(stars, scale, seed=10 + i)
        return out

    def run_monitor(self, **kw):
        imgs = self.nights(**kw)
        ref = imgs["2026-11-20"]
        return variables.monitor(self.vsx, self.field, to_pixel, ref, 1e9, imgs,
                                 {"2026-11-20": 2461365.1, "2026-11-21": 2461366.35}, say=lambda s: None)

    def test_an_eclipsing_binary_is_measured_each_night_and_its_change_said(self):
        r = self.run_monitor()
        by = {v["name"]: v for v in r["stars"]}
        self.assertNotIn("Too Faint", by)
        es = by["ES Test"]
        self.assertEqual(len(es["points"]), 2)
        self.assertAlmostEqual(es["points"][0]["mag"], 12.0, delta=0.06)
        self.assertAlmostEqual(es["points"][1]["mag"], 12.4, delta=0.06)   # the deeper night's own zero point
        self.assertTrue(es["changed"])
        self.assertIn("0.4", es["note"])
        self.assertAlmostEqual(es["points"][0]["phase"], 0.2, delta=0.001)
        self.assertFalse(by["Steady Test"]["changed"])
        self.assertEqual(r["changed"], 1)
        self.assertEqual(r["stars"][0]["name"], "ES Test")                 # the changed ones first

    def test_a_star_far_brighter_than_its_catalogue_maximum_is_said_apart(self):
        r = self.run_monitor(ug=(14.3, 11.2))                              # an outburst
        ug = {v["name"]: v for v in r["stars"]}["U Gem Test"]
        self.assertTrue(ug["far"])
        self.assertIn("BRIGHTER", ug["note"])
        self.assertEqual(r["stars"][0]["name"], "U Gem Test")

    def test_a_variable_is_never_a_comparison_star_and_the_report_section_lists_them(self):
        c = variables.comparison_stars(self.field, self.vsx, to_pixel, (700, 900), np.zeros((700, 900)), 1e9)
        self.assertEqual(len(c), 40)
        import html as _h
        page = variables.html(self.run_monitor(), _h.escape)
        self.assertIn("ES Test", page)
        self.assertIn("Changed: 1", page)
        self.assertIn("not AAVSO-ready", page)

class MeasuredErrors(unittest.TestCase):
    """On real nights star colour shifts each star's level by a fixed 0.1-0.2 mag, and long
    exposures clip bright stars. Errors come from the comparison stars' own night-to-night behaviour."""

    def setUp(self):
        rng = np.random.default_rng(8)
        n = 220
        self.xy = np.column_stack([rng.uniform(60, 1340, n), rng.uniform(60, 940, n)])
        self.g = rng.uniform(11.2, 15.0, n)
        self.colour = rng.normal(0.0, 0.15, n)             # fixed per star: our light against Gaia G
        self.field = [Star(x / PX, y / PX, g, f"Gaia {i}") for i, ((x, y), g) in enumerate(zip(self.xy, self.g))]
        self.vsx = [{"name": "Steady Red", "ra": 0.700, "dec": 0.500, "type": "ROT", "max": "12.80", "min": "12.83",
                     "period": None, "epoch": None, "band": "G"},
                    {"name": "Eclipser", "ra": 0.400, "dec": 0.300, "type": "EA", "max": "13.00", "min": "13.90",
                     "period": 2.0, "epoch": 2461366.35, "band": "V"},
                    {"name": "Bright One", "ra": 1.000, "dec": 0.700, "type": "SR", "max": "11.60", "min": "11.90",
                     "period": None, "epoch": None, "band": "V"}]
        self.field += [Star(0.700, 0.500, 12.8, "g1"), Star(0.400, 0.300, 13.0, "g2"), Star(1.000, 0.700, 11.6, "g3")]

    def night(self, seed, scale, eclipser=13.0, clip_brighter_than=None):
        true = self.g + self.colour
        stars = [(x, y, m) for (x, y), m in zip(self.xy, true)] + [(700, 500, 12.8 + 0.3), (400, 300, eclipser), (1000, 700, 11.6)]
        if clip_brighter_than is not None:                # clipped stars lose light, the brighter the more
            stars = [(x, y, m + max(0.0, clip_brighter_than - m) * 0.8) for x, y, m in stars]
        return picture(stars, scale, seed=seed, shape=(1000, 1400))

    def test_a_stars_colour_is_not_a_change_and_a_real_eclipse_is(self):
        imgs = {"2026-11-19": self.night(1, 1.0), "2026-11-20": self.night(2, 1.7), "2026-11-21": self.night(3, 1.2, eclipser=13.9)}   # a deep eclipse
        r = variables.monitor(self.vsx, self.field, to_pixel, imgs["2026-11-19"], 1e9, imgs,
                              {"2026-11-19": 2461364.3, "2026-11-20": 2461365.3, "2026-11-21": 2461366.35}, say=lambda s: None)
        by = {v["name"]: v for v in r["stars"]}
        red = by["Steady Red"]                             # 0.3 mag off Gaia's level every night: colour, not a change
        self.assertFalse(red["changed"], red)
        self.assertAlmostEqual(red["points"][0]["mag"], 13.1, delta=0.12)
        self.assertLess(red["points"][0]["err"], 0.08)     # the change error has no colour in it ...
        self.assertGreater(red["points"][0]["err_level"], 0.09)   # ... the level error has
        ecl = by["Eclipser"]
        self.assertTrue(ecl["changed"], ecl)
        self.assertEqual(ecl["points"][-1]["phase"], 0.0)  # faint at phase 0: in eclipse
        self.assertEqual(r["changed"], 1)

    def test_a_night_that_clips_bright_stars_measures_nothing_brighter(self):
        imgs = {"2026-11-19": self.night(1, 1.0), "2026-11-20": self.night(2, 3.0, clip_brighter_than=12.4)}
        r = variables.monitor(self.vsx, self.field, to_pixel, imgs["2026-11-19"], 1e9, imgs,
                              {"2026-11-19": 2461364.3, "2026-11-20": 2461365.3}, say=lambda s: None)
        self.assertGreater(r["measured_error"]["2026-11-20"]["bright"], 12.0)
        self.assertLess(r["measured_error"]["2026-11-19"]["bright"], 11.0)
        bright = {v["name"]: v for v in r["stars"]}["Bright One"]
        self.assertEqual([p["night"] for p in bright["points"]], ["2026-11-19"])
        self.assertFalse(bright["changed"])

    def test_a_flat_topped_star_is_left_out_of_that_night(self):
        base = self.night(1, 20.0)
        sharp = self.night(2, 20.0)
        x, y = 1000, 700                                  # the Bright One, clipped on the second night
        top = float(np.sort(sharp[y - 3:y + 4, x - 3:x + 4].ravel())[-1]) * 0.35
        sharp[y - 4:y + 5, x - 4:x + 5] = np.minimum(sharp[y - 4:y + 5, x - 4:x + 5], top)
        imgs = {"2026-11-19": base, "2026-11-20": sharp}
        r = variables.monitor(self.vsx, self.field, to_pixel, base, 1e9, imgs,
                              {"2026-11-19": 2461364.3, "2026-11-20": 2461365.3}, say=lambda s: None)
        bright = {v["name"]: v for v in r["stars"]}["Bright One"]
        self.assertEqual([p["night"] for p in bright["points"]], ["2026-11-19"])
        self.assertEqual(bright["clipped"], 1)
        self.assertFalse(bright["changed"])

    def test_a_past_supernova_is_not_measured(self):
        sn = [{"name": "SN 2018ivc", "ra": 0.5, "dec": 0.5, "type": "SN II", "max": "14.6", "min": "<22", "period": None,
               "epoch": None, "band": "V"}]
        self.assertEqual(variables.pick(sn, self.field, to_pixel, (1000, 1400), np.zeros((1000, 1400)), 1e9), [])


    def test_a_bare_amplitude_is_not_a_minimum(self):
        """M 108: NSVS 2601262 max 13.2, min "0.95" (an amplitude without brackets) was said to be
        "12.8 mag FAINTER than its catalogue minimum (0.95)"; it must not be."""
        v = [{"name": "NSVS 2601262", "ra": 0.5, "dec": 0.5, "type": "RRAB", "max": "13.2", "min": "0.95",
              "period": None, "epoch": None, "band": "V"}]
        got = variables.pick(v, [], to_pixel, (1000, 1400), np.zeros((1000, 1400)), 1e9)
        self.assertEqual(len(got), 1)
        self.assertIsNone(got[0]["min_mag"])
        self.assertAlmostEqual(got[0]["amp"], 0.95)

class LocalVsx(unittest.TestCase):
    def test_built_from_the_published_file_and_asked_by_cone(self):
        d = Path(tempfile.mkdtemp())
        with open(d / "vsx_csv.dat", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["#OID", "Name", "VarFlag", "RAdeg", "DEdeg", "Type", "LimitFlagOnMax", "MagMax", "MaxUncertaintyFlag",
                        "MaxPassband", "MinIsAmplitude", "LimitFlagOnMin", "MagMin", "MinUncertaintyFlag", "MinPassband",
                        "Epoch", "EpochUncertaintyFlag", "LimitFlagOnPeriod", "Period", "PeriodUncertaintyFlag", "SpectralType"])
            w.writerow([1, "VX Cet", 0, "39.89671", "-0.26225", "EA/SD:", "", "11.0", "", "V", "", "", "11.5", "", "V", "2454348.806", "", "", "2.72073", "", ""])
            w.writerow([2, "SN 2018ivc", 0, "40.67200", "-0.00886", "SN II", "", "14.6", "", "V", "", "<", "22", "", "V", "", "", "", "", "", ""])
            w.writerow([3, "ZTF amp", 0, "0.00056", "+62.10163", "BY", "", "16.571", "", "r", "Y", "", "0.078", "", "r", "", "", "", "1.94", "", ""])
            w.writerow([4, "Far South", 0, "10.0", "-75.0", "L", "", "9", "", "V", "", "", "10", "", "V", "", "", "", "", "", ""])
            w.writerow([5, "Wraps", 0, "359.99", "+62.10", "M", "", "9", "", "V", "", "", "10", "", "V", "", "", "", "300", "", ""])
        db = d / "vsx.sqlite"
        self.assertEqual(vsxlocal.build(d / "vsx_csv.dat", db, say=lambda s: None), 4)   # the far south is left out
        got = vsxlocal.cone(40.3, -0.1, 0.6, db)
        self.assertEqual(sorted(v["name"] for v in got), ["SN 2018ivc", "VX Cet"])
        vx = [v for v in got if v["name"] == "VX Cet"][0]
        self.assertEqual((vx["type"], vx["max"], vx["min"], vx["period"]), ("EA/SD:", "11.0", "11.5", 2.72073))
        self.assertEqual([v for v in got if v["name"] == "SN 2018ivc"][0]["min"], "<22")
        over = vsxlocal.cone(0.0, 62.1, 0.1, db)                                           # across RA 0
        self.assertEqual(sorted(v["name"] for v in over), ["Wraps", "ZTF amp"])
        self.assertEqual([v for v in over if v["name"] == "ZTF amp"][0]["min"], "(0.078)")
        self.assertTrue(vsxlocal.available(db))
        self.assertEqual(vsxlocal.info(db)["stars"], "4")

    def test_the_search_asks_this_computers_copy_first(self):
        from unittest import mock
        from acave_transients import search
        with mock.patch.object(vsxlocal, "available", lambda *a: True), \
                mock.patch.object(vsxlocal, "cone", lambda ra, dec, r: [{"name": "local"}]), \
                mock.patch.object(search, "_vsx_cone_once", lambda *a: 1 / 0):
            self.assertEqual(search.vsx_cone(23.5, 31.3, 1.7), [{"name": "local"}])


if __name__ == "__main__":
    unittest.main()
