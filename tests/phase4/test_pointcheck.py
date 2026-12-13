"""A point marked on a blink page is labelled from the catalogues (VSX, SkyBoT, Gaia) so a known variable,
an asteroid or a catalogued star is never taken for a discovery. Catalogue answers are faked here (no network)."""

from __future__ import annotations

import unittest
from unittest import mock

import _path  # noqa: F401
from acave_api import pointcheck

VSX_TSV = "#\n_r\tName\tType\tmax\tmin\n-----\t----\t----\t---\t---\n 1.93\tES UMa  \tEW  \t 10.990\t 11.380\n"
GAIA_TSV = "#\n_r\tGmag\n-----\t-----\n 1.10\t11.901\n"
EMPTY_TSV = "#\n_r\tName\n-----\t----\n"
SKYBOT_JSON = ('[{"Num": 619, "Name": "Triberga", "RA (hms)": "02 43 59.78", "DEC (dms)": "+00 20 41.4", "Class": "MB>Middle",'
               ' "VMag (mag)": 13.1}]')


def fake(answers):
    def get(url, timeout=30.0):
        for key, txt in answers.items():
            if key in url:
                return txt
        raise OSError("no answer")
    return get


class PointCheck(unittest.TestCase):
    def setUp(self):
        pointcheck._cache.clear()

    def test_a_known_variable_is_named(self):
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": VSX_TSV, "gaiadr3": GAIA_TSV})):
            r = pointcheck.check(148.618899, 69.22338)
        self.assertEqual(r["verdict"], "variable")
        self.assertIn("ES UMa", r["label"])

    def test_an_asteroid_is_named_with_skybots_own_number(self):
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": EMPTY_TSV, "gaiadr3": EMPTY_TSV, "skybot": SKYBOT_JSON})):
            r = pointcheck.check(40.999067, 0.344831, 2461366.565)
        self.assertEqual(r["verdict"], "asteroid")
        self.assertIn("(619) Triberga", r["label"])

    def test_a_catalogued_star_is_not_new_and_nothing_is_unknown_worth_a_follow_up(self):
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": EMPTY_TSV, "gaiadr3": GAIA_TSV, "skybot": "[]"})):
            self.assertEqual(pointcheck.check(40.349232, -0.478823, 2461366.5)["verdict"], "star")
        pointcheck._cache.clear()
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": EMPTY_TSV, "gaiadr3": EMPTY_TSV, "skybot": "[]"})):
            self.assertEqual(pointcheck.check(1.0, 1.0, 2461366.5)["verdict"], "unknown")

    def test_a_catalogue_that_does_not_answer_is_said_not_hidden(self):
        with mock.patch.object(pointcheck, "_get", fake({"gaiadr3": EMPTY_TSV})):
            r = pointcheck.check(1.0, 1.0)
        self.assertEqual(r["verdict"], "unchecked")
        self.assertIn("VSX", r["failed"])


    def test_a_faint_comet_passing_is_named_but_not_the_answer(self):
        faint = ('[{"Num": "", "Name": "C/2020 K7", "RA (hms)": "00 40 04.46", "DEC (dms)": "+40 16 23.6", "Class": "Comet",'
                 ' "VMag (mag)": 20.6}]')
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": EMPTY_TSV, "gaiadr3": GAIA_TSV, "skybot": faint})):
            r = pointcheck.check(10.01857, 40.27322, 2461365.5)
        self.assertEqual(r["verdict"], "star")
        self.assertIn("faint comet C/2020 K7", r["label"])
        self.assertIn("too faint", r["label"])


    def test_a_star_too_faint_to_show_is_not_the_answer(self):
        faint_gaia = "#\n_r\tGmag\n-----\t-----\n 1.30\t21.170\n"
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": EMPTY_TSV, "gaiadr3": faint_gaia, "skybot": "[]"})):
            r = pointcheck.check(182.95119, 47.34679, 2461360.9)
        self.assertEqual(r["verdict"], "unknown")
        self.assertIn("too faint to show", r["label"])

class OwnCopies(unittest.TestCase):
    """VizieR can answer with empty tables for an evening. The rig keeps each square degree it was asked
    about (VSX, Gaia to G 18.5) and answers later checks there from its own copy, with no network."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        pointcheck._cache.clear(); pointcheck._tiles.clear(); pointcheck._fetching.clear()
        self.dir = Path(tempfile.mkdtemp())
        self.old = pointcheck.CACHE_DIR
        pointcheck.CACHE_DIR = self.dir

    def tearDown(self):
        pointcheck.CACHE_DIR = self.old
        pointcheck._tiles.clear(); pointcheck._fetching.clear()

    def keep(self, kind, ra, dec, rows):
        import json, time
        b, k, *_ = pointcheck._tile_key(ra, dec)
        pointcheck._tile_path(kind, b, k).write_text(json.dumps({"fetched": time.time(), "rows": rows}))

    def test_answered_from_the_rigs_copy_with_the_network_down(self):
        ra, dec = 148.618899, 69.22338
        self.keep("vsx", ra, dec, [[ra + 0.0005, dec, "ES UMa", "EW", "10.990", "11.380"], [ra + 0.2, dec, "far", "M", "9", "12"]])
        self.keep("gaia", ra, dec, [[ra, dec + 0.0003, 11.9]])
        def down(url, timeout=30.0):
            raise OSError("no network")
        with mock.patch.object(pointcheck, "_get", down):
            r = pointcheck.check(ra, dec)
        self.assertEqual(r["verdict"], "variable")
        self.assertIn("ES UMa", r["label"])
        self.assertEqual(r["failed"], [])
        self.assertEqual(r["gaia"]["G"], 11.9)

    def test_no_star_in_the_copy_is_unknown_not_unchecked_when_the_network_is_down(self):
        ra, dec = 10.2, 41.3
        self.keep("vsx", ra, dec, [[ra + 0.3, dec, "far", "M", "9", "12"]])
        self.keep("gaia", ra, dec, [[ra + 0.3, dec, 12.0]])
        def down(url, timeout=30.0):
            raise OSError("no network")
        with mock.patch.object(pointcheck, "_get", down):
            r = pointcheck.check(ra, dec)
        self.assertEqual(r["verdict"], "unknown")
        self.assertEqual(r["failed"], [])

    def test_a_square_degree_is_fetched_behind_the_first_check_and_an_empty_answer_is_not_kept(self):
        import time
        ra, dec = 40.67, -0.01
        tile_vsx = "#\nRAJ2000\tDEJ2000\tName\tType\tmax\tmin\n---\n40.6700\t-0.0100\tVX Cet\tEA/SD:\t10.3\t11.0\n"
        tile_gaia = "#\nRA_ICRS\tDE_ICRS\tGmag\n---\n40.6701\t-0.0100\t10.4\n"
        def get(url, timeout=30.0):
            if "c.rd" in url:
                return tile_vsx if "vsx" in url else tile_gaia
            return EMPTY_TSV          # the small online question: VizieR's empty answer
        with mock.patch.object(pointcheck, "_get", get):
            first = pointcheck.check(ra, dec)
            for _ in range(100):
                b, k, *_x = pointcheck._tile_key(ra, dec)
                if pointcheck._tile_path("vsx", b, k).exists() and pointcheck._tile_path("gaia", b, k).exists():
                    break
                time.sleep(0.02)
            pointcheck._cache.clear()
            again = pointcheck.check(ra, dec)
        self.assertEqual(first["verdict"], "unknown")       # VizieR's empty answer
        self.assertEqual(again["verdict"], "variable")      # the rig's copy knows better
        self.assertIn("VX Cet", again["label"])
        pointcheck._fetching.clear()
        with mock.patch.object(pointcheck, "_get", lambda url, timeout=30.0: EMPTY_TSV):
            with self.assertRaises(ValueError):
                pointcheck._fetch_tile("vsx", 200.5, 10.5, 0.75)


class GaiaDR4(unittest.TestCase):
    """Gaia lookups: DR4 at ESA's archive first, DR3 on VizieR when ESA
    does not answer; the label says which release answered, and a square degree kept from DR3 is renewed from DR4."""

    def setUp(self):
        pointcheck._cache.clear(); pointcheck._tiles.clear(); pointcheck._fetching.clear()

    def test_dr4_answers_first_and_is_named(self):
        dr4 = "r,phot_g_mean_mag\n5.113682899556792,15.467746\n"
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": EMPTY_TSV, "gaiadr4": dr4, "skybot": "[]"})):
            r = pointcheck.check(10.01857, 40.27322, 2461365.5)
        self.assertEqual(r["verdict"], "star")
        self.assertEqual(r["gaia"], {"sep_arcsec": 5.1, "G": 15.47, "cat": "DR4"})
        self.assertIn("Gaia DR4 G 15.47", r["label"])

    def test_an_empty_dr4_table_is_no_star_even_when_dr3_has_one(self):
        def get(url, timeout=30.0):
            if "gaiadr4" in url:
                return "r,phot_g_mean_mag\n"
            return GAIA_TSV if "gaiadr3" in url else EMPTY_TSV
        with mock.patch.object(pointcheck, "_get", get):
            r = pointcheck.check(1.0, 1.0)
        self.assertIsNone(r["gaia"])

    def test_a_slow_dr4_does_not_hold_the_check_dr3_answers_and_is_not_kept(self):
        import time
        def slow_dr4(ra, dec, arcsec):
            time.sleep(1.5)
            return [["5.1", "15.47"]]
        with mock.patch.object(pointcheck, "RACE_S", 0.2), \
             mock.patch.object(pointcheck, "_gaia_dr4_near", slow_dr4), \
             mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": VSX_TSV, "gaiadr3": GAIA_TSV})):   # VSX answers (no retry wait)
            t0 = time.time()
            r = pointcheck.check(40.349232, -0.478823)
            took = time.time() - t0
        self.assertLess(took, 1.2)
        self.assertEqual(r["gaia"]["cat"], "DR3")
        self.assertEqual(pointcheck._cache, {})          # the next check asks DR4 again

    def test_dr4_is_kept_ahead_around_the_survey_targets(self):
        import json, tempfile
        from pathlib import Path
        old = pointcheck.CACHE_DIR
        pointcheck.CACHE_DIR = Path(tempfile.mkdtemp())
        asked = []
        def get(url, timeout=30.0):
            asked.append(url)
            return "ra,dec,phot_g_mean_mag\n10.6,41.2,12.0\n"
        try:
            with mock.patch.object(pointcheck, "_get", get):
                r = pointcheck.prefetch([(10.68, 41.27), (10.70, 41.30)])      # M 31 twice: each square degree once
                n = len(asked)
                again = pointcheck.prefetch([(10.68, 41.27)])
            self.assertEqual(r["failed"], 0)
            self.assertGreaterEqual(r["kept"], 9)
            self.assertEqual(r["kept"], n)
            self.assertEqual(again["kept"], 0)                                  # already DR4 and fresh: not asked again
            self.assertEqual(again["already"], len(pointcheck._tiles_around(10.68, 41.27, pointcheck.PREFETCH_HALF_DEG)))
            b, k, *_ = pointcheck._tile_key(10.68, 41.27)
            self.assertEqual(json.loads(pointcheck._tile_path("gaia", b, k).read_text())["cat"], "DR4")
            with mock.patch.object(pointcheck, "_get", get):
                stopped = pointcheck.prefetch([(200.0, -20.0)], stop=lambda: True)
            self.assertTrue(stopped["stopped"])
        finally:
            pointcheck.CACHE_DIR = old
            pointcheck._tiles.clear(); pointcheck._fetching.clear()

    def test_esa_down_falls_back_to_dr3_and_says_so(self):
        busy = "<html><head><title>503 Service Unavailable</title></head></html>"
        with mock.patch.object(pointcheck, "_get", fake({"B%2Fvsx": EMPTY_TSV, "gaiadr4": busy, "gaiadr3": GAIA_TSV})):
            r = pointcheck.check(40.349232, -0.478823)
        self.assertEqual(r["gaia"]["cat"], "DR3")
        self.assertIn("Gaia DR3 G 11.9", r["label"])

    def test_a_square_degree_comes_from_dr4_and_a_dr3_copy_is_renewed(self):
        import json, tempfile, time
        from pathlib import Path
        old = pointcheck.CACHE_DIR
        pointcheck.CACHE_DIR = Path(tempfile.mkdtemp())
        try:
            ra, dec = 40.67, -0.01
            b, k, *_ = pointcheck._tile_key(ra, dec)
            pointcheck._tile_path("gaia", b, k).write_text(json.dumps({"fetched": time.time(), "rows": [[ra, dec, 10.4]]}))
            tile4 = "ra,dec,phot_g_mean_mag\n40.6701,-0.0100,10.38\n"
            with mock.patch.object(pointcheck, "_get", fake({"gaiadr4": tile4})):
                self.assertEqual(pointcheck.gaia(ra, dec)["cat"], "DR3")      # the old copy still answers at once
                for _ in range(200):
                    d = json.loads(pointcheck._tile_path("gaia", b, k).read_text())
                    if d.get("cat") == "DR4":
                        break
                    time.sleep(0.02)
                self.assertEqual(d["cat"], "DR4")
                self.assertEqual(d["rows"], [[40.6701, -0.01, 10.38]])
                self.assertEqual(pointcheck.gaia(ra, dec), {"sep_arcsec": 0.4, "G": 10.38, "cat": "DR4"})
        finally:
            pointcheck.CACHE_DIR = old
            pointcheck._tiles.clear(); pointcheck._fetching.clear()


if __name__ == "__main__":
    unittest.main()
