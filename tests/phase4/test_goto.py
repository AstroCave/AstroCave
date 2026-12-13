"""Go-To: precession, coordinate parsing, the slew itself and its refusals, the calibration spot."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
from acave_api import astro
from acave_devices.errors import ConfigError, DeviceError
from helpers import MountFixture, wait


class AstroTests(unittest.TestCase):
    def test_precession(self):
        t = datetime(2026, 10, 20, tzinfo=timezone.utc)  # 26.8 years after J2000
        ra, dec = astro.precess_from_j2000(0.0, 0.0, t)
        self.assertAlmostEqual(ra * 3600, 3.075 * 26.8, delta=1.0)        # ~3.07 s of RA per year
        self.assertAlmostEqual(dec * 3600, 20.04 * 26.8, delta=5.0)       # ~20" of Dec per year
        ra, dec = astro.precess_from_j2000(2.53, 89.264, t)              # Polaris moves a lot in RA
        self.assertGreater(ra, 2.9)
        self.assertAlmostEqual(dec, 89.37, delta=0.05)

    def test_parsing(self):
        self.assertAlmostEqual(astro.parse_hours("5 35 17.3"), 5.58814, places=4)
        self.assertAlmostEqual(astro.parse_hours("5h35m17s"), 5.58806, places=4)
        self.assertAlmostEqual(astro.parse_degrees("-5 23 28"), -5.39111, places=4)
        self.assertAlmostEqual(astro.parse_degrees("-0:30:00"), -0.5)
        self.assertEqual(astro.parse_degrees(41.27), 41.27)
        for bad in ("25", "abc", "1 2 3 4"):
            with self.assertRaises(ValueError):
                astro.parse_hours(bad)


class GotoTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"dec": 89.0, "slew_s": 0.6})
        self.m, self.srv = self.f.mount, self.f.server

    def tearDown(self):
        self.f.close()

    def test_calibration_spot(self):
        t = self.m.calibration_target()
        self.assertEqual(t["dec_deg"], 0.0)
        self.assertAlmostEqual(t["ha_hours"], 0.5, places=3)
        self.assertAlmostEqual(t["alt_deg"], 44.0, delta=1.5)  # site latitude 45
        self.assertEqual(t["problem"], "")
        op = self.m.goto(t["ra_hours"], t["dec_deg"], confirm=True, label="the calibration spot", wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertIn("tracking", op.step)
        eod = self.srv.mount("EQUATORIAL_EOD_COORD").values
        self.assertAlmostEqual(eod["DEC"], 0.0, places=3)
        self.assertTrue(self.srv.mount("TELESCOPE_TRACK_STATE").values["TRACK_ON"])

    def test_the_calibration_spot_is_on_the_targets_side(self):
        """Calibrate at the closest meridian / equator point of the object's quadrant."""
        from acave_api import astro as ast
        _, lon = self.m._site(self.m.device())   # noqa: SLF001
        east = ast.ra_from_ha(self.m.clock(), lon, -3.0)    # a target rising in the east (like Orion)
        west = ast.ra_from_ha(self.m.clock(), lon, 2.0)
        t = self.m.calibration_target(east, 5.0)
        self.assertAlmostEqual(t["ha_hours"], -0.5, places=3)
        self.assertEqual(t["dec_deg"], 0.0)
        self.assertIn("east of the meridian", t["label"])
        t = self.m.calibration_target(west, 30.0)
        self.assertAlmostEqual(t["ha_hours"], 0.5, places=3)
        self.assertEqual(self.m.calibration_target()["ha_hours"], 0.5)   # no target: west, as before

    def test_a_calibration_spot_behind_the_trees_moves_toward_the_target(self):
        from acave_api import astro as ast
        _, lon = self.m._site(self.m.device())   # noqa: SLF001
        east = ast.ra_from_ha(self.m.clock(), lon, -3.0)
        real = self.m.describe_target
        def trees(ra, dec, label="", **kw):   # Dec 0 east of the meridian is behind the trees
            d = real(ra, dec, label, **kw)
            if dec < 15 and ast.hour_angle(self.m.clock(), lon, ra) < 0:
                d["problem"] = "below your horizon line"
            return d
        self.m.describe_target = trees
        t = self.m.calibration_target(east, 40.0)
        self.assertEqual(t["problem"], "")
        self.assertEqual(t["dec_deg"], 20.0)               # the first clear step toward the target's +40
        self.assertAlmostEqual(t["ha_hours"], -0.5, places=3)

    def test_refusals(self):
        t = self.m.calibration_target()
        with self.assertRaises(DeviceError):
            self.m.goto(t["ra_hours"], 0.0)  # not confirmed
        low = self.m.describe_target((t["ra_hours"] + 6.0) % 24, -40.0)  # well below the horizon
        self.assertIn("altitude", low["problem"])
        with self.assertRaises(DeviceError):
            self.m.goto(low["ra_hours"], low["dec_deg"], confirm=True)
        with self.assertRaises(ConfigError):
            self.m.goto(25.0, 0.0, confirm=True)
        self.m.save_park()
        with self.assertRaises(DeviceError):
            self.m.goto(t["ra_hours"], 0.0, confirm=True)  # parked
        self.assertFalse(self.f.sent("EQUATORIAL_EOD_COORD"))

    def test_stop_cancels_a_goto(self):
        self.srv.slew_s = 3.0
        t = self.m.calibration_target()
        op = self.m.goto(t["ra_hours"], 0.0, confirm=True)
        wait(lambda: self.f.sent("EQUATORIAL_EOD_COORD"), what="slew sent")
        self.m.stop()
        wait(lambda: op.state in ("cancelled", "failed") and op.finished_utc, what="stopped")
        self.assertGreater(self.srv.mount("EQUATORIAL_EOD_COORD").values["DEC"], 80.0)  # never got there

    def test_j2000_is_precessed(self):
        t = self.m.calibration_target()
        self.m.goto(t["ra_hours"], 10.0, confirm=True, j2000=True, wait=True)
        eod = self.srv.mount("EQUATORIAL_EOD_COORD").values
        # 26 years of precession move every position by about 0.36 deg (how much of it is in Dec depends on RA)
        self.assertGreater(astro.separation_deg(eod["RA"], eod["DEC"], t["ra_hours"], 10.0), 0.3)


class GotoApiTests(unittest.TestCase):
    def test_routes(self):
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        f = MountFixture({"dec": 89.0})
        try:
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            spot = c.get("/api/mount/calibration-spot").json()
            self.assertEqual(spot["dec_deg"], 0.0)
            r = c.post("/api/mount/goto/check", json={"ra": "0 0 0", "dec": "-80", "epoch": "JNow"})
            self.assertIn("altitude", r.json()["problem"])
            self.assertEqual(c.post("/api/mount/goto", json={"ra": "x", "dec": 0}).status_code, 400)
            self.assertEqual(c.post("/api/mount/goto-calibration-spot", json={}).status_code, 409)  # unconfirmed
            r = c.post("/api/mount/goto-calibration-spot", json={"confirm": True})
            self.assertEqual(r.status_code, 200, r.text)
            wait(lambda: c.get("/api/mount").json()["operation"]["state"] == "done", what="goto done")
        finally:
            f.close()


    def test_no_goto_in_the_middle_of_a_plan_unless_confirmed(self):
        """A sky-map click must not send the mount to Uranus in the middle of a plan."""
        from unittest import mock
        from acave_api.app import create_app
        from acave_api.sequence import SequenceService
        from fastapi.testclient import TestClient
        f = MountFixture({"dec": 10.0})
        try:
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            running = {"state": "running", "step": "M 33: light 180 s", "plan": {"name": "M 33"}}
            with mock.patch.object(SequenceService, "status", return_value=running):
                body = {"ra": 1.0, "dec": 20.0, "epoch": "JNow", "label": "Uranus", "confirm": True}
                r = c.post("/api/mount/goto", json=body)
                self.assertEqual(r.status_code, 409, r.text)
                self.assertIn("plan running: M 33", r.json()["detail"])
                r = c.post("/api/mount/goto", json={**body, "during_plan": True})   # a person confirmed
                self.assertNotIn("plan running", r.text)   # past the plan guard (the usual checks still apply)
        finally:
            f.close()

if __name__ == "__main__":
    unittest.main()
