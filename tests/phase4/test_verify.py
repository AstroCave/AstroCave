"""Verify a candidate in new frames (the TESS follow-up, step 4)."""
import json
import unittest

import _path  # noqa: F401
from acave_transients import verify


def night(n, mag=None, limit=None, flags=()):
    r = {"night": n, "mid_utc": f"{n}T04:00:00Z", "reportable": mag is not None, "detected": mag is not None,
         "flags": list(flags), "frames": "30 x 60 s"}
    if mag is not None:
        r.update(mag=mag, err=0.12)
    if limit is not None:
        r["limit"] = limit
    return r


NOTHING = {"vsx": [], "simbad": [], "gaia": [], "tns": [], "skybot": [], "errors": []}


class VerifyTests(unittest.TestCase):
    def test_new_and_unknown_gets_a_tns_draft_with_the_last_non_detection(self):
        rows = [night("2026-10-01", limit=18.4), night("2026-10-20", limit=18.1), night("2026-11-12", mag=16.2),
                night("2026-11-13", mag=16.3)]
        res = verify.run("TESS M31 a", 10.7, 41.3, "2026-11-01", {"rows": rows}, NOTHING, "71 mm refractor + ASI2600MC",
                         "F. Observer")
        self.assertEqual(res["verdict"]["kind"], "report to TNS")
        d = res["tns_draft"]
        self.assertEqual(d["discovery_datetime"], "2026-11-12 04:00:00")
        self.assertEqual(d["non_detection"]["obsdate"], "2026-10-20 04:00:00")   # the last night it was not there
        self.assertEqual(d["non_detection"]["limiting_flux"], "18.1")
        self.assertEqual(len(d["photometry"]), 2)
        page = verify.report(res, "<html><body><p>follow</p></body></html>")
        self.assertIn("TNS discovery report", page)
        self.assertIn("<p>follow</p>", page)
        self.assertNotIn("<script", page)
        json.dumps(res)   # stored as the job's result

    def test_shallow_history_is_not_called_new(self):
        res = verify.run("x", 1, 2, "2026-11-01", {"rows": [night("2026-10-20", limit=16.4), night("2026-11-12", mag=16.2)]},
                         NOTHING)
        self.assertEqual(res["compare"]["kind"], "seen, history shallow")
        self.assertIsNone(res["tns_draft"])

    def test_always_there_brightened_and_not_seen(self):
        same = verify.compare([night("2026-10-01", mag=15.1), night("2026-11-12", mag=15.2)], "2026-11-01")
        self.assertEqual(same["kind"], "always there")
        up = verify.compare([night("2026-10-01", mag=17.0), night("2026-11-12", mag=15.2)], "2026-11-01")
        self.assertEqual(up["kind"], "brightened")
        gone = verify.compare([night("2026-11-12", limit=18.0)], "2026-11-01")
        self.assertEqual(gone["kind"], "not seen")
        self.assertIn("fainter than 18.0", gone["text"])
        self.assertEqual(verify.compare([night("2026-10-01", mag=15)], "2026-11-01")["kind"], "no new nights")

    def test_a_filter_night_is_never_used(self):
        rows = [night("2026-10-01", limit=19.5, flags=["filter: triband"]), night("2026-11-12", mag=16.2)]
        self.assertEqual(verify.compare(rows, "2026-11-01")["kind"], "seen, history shallow")

    def test_failed_look_ups_never_give_a_tns_draft(self):
        rows = {"rows": [night("2026-10-01", limit=18.4), night("2026-11-12", mag=16.2)]}
        res = verify.run("x", 1, 2, "2026-11-01", rows, {**NOTHING, "errors": ["VSX: 404", "SIMBAD: 404"]})
        self.assertEqual(res["identified"]["kind"], "unchecked")
        self.assertIsNone(res["tns_draft"])
        self.assertIn("not checked", res["verdict"]["text"])

    def test_catalogues_decide_asteroid_known_variable_and_star(self):
        rows = {"rows": [night("2026-10-01", limit=18.4), night("2026-11-12", mag=16.2)]}
        ast = verify.run("x", 1, 2, "2026-11-01", rows, {**NOTHING, "skybot": [{"name": "(1234) Rock"}]})
        self.assertEqual(ast["verdict"]["kind"], "asteroid")
        vsx = verify.run("x", 1, 2, "2026-11-01", rows, {**NOTHING, "vsx": [{"name": "V1 And", "type": "M"}]},
                         aavso_text="#TYPE=EXTENDED\n")
        self.assertEqual(vsx["verdict"]["kind"], "report to AAVSO")
        self.assertTrue(vsx["aavso"])
        self.assertIsNone(vsx["tns_draft"])
        star = verify.run("x", 1, 2, "2026-11-01", rows, {**NOTHING, "gaia": [{"source_id": 7, "gmag": 16.0,
                                                                               "sep_arcsec": 0.4}]})
        self.assertEqual(star["verdict"]["kind"], "variable star?")


class VizierDistanceTests(unittest.TestCase):
    """VizieR's _r has no unit and follows the query radius's; an arcsec search read 60x too far."""

    def test_the_distance_follows_the_query_radius(self):
        import astropy.units as u
        from astropy.table import Table

        from acave_tess.crossmatch import _r_to_arcsec
        t = Table({"_r": [0.47]})
        self.assertEqual(_r_to_arcsec(t, 8 * u.arcsec), 1.0)
        self.assertEqual(_r_to_arcsec(t, 2 * u.arcmin), 60.0)
        self.assertEqual(_r_to_arcsec(t, 0.1 * u.deg), 3600.0)
        self.assertEqual(_r_to_arcsec(t), 60.0)                      # no radius: VizieR's default, arcmin
        t["_r"].unit = u.arcsec
        self.assertEqual(_r_to_arcsec(t, 2 * u.arcmin), 1.0)        # a unit given wins


if __name__ == "__main__":
    unittest.main()
