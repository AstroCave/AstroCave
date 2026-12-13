"""Satellite intercept tracking: leapfrog Go Tos along a pass, inside the safe sky only."""

from __future__ import annotations

import unittest
from datetime import timedelta

import _path  # noqa: F401
import numpy as np
from acave_api import astro
from acave_api.sattrack import SatTracker, radec_from_altaz
from acave_devices.errors import DeviceError
from helpers import MountFixture, wait


class FakeTraffic:
    """One satellite crossing the south: altitude peaks 60 deg at t0, azimuth sweeps east to west."""

    def __init__(self, t0, half_s=40.0):
        self.t0, self.half = t0, half_s

    def sat_path(self, name, times):
        dt = np.array([(t - self.t0).total_seconds() for t in times])
        alt = 60.0 - 50.0 * (np.abs(dt) / self.half) ** 1.5
        az = 180.0 + dt * 1.2
        return alt, az % 360, np.ones(len(times), bool)


class SatTrackTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"slew_s": 0.3})
        self.f.mount.unpark()
        wait(lambda: self.f.mount.time_synced(), what="mount clock")
        self.traffic = FakeTraffic(astro.now() + timedelta(seconds=6))
        self.t = SatTracker(self.f.mount, self.traffic)
        self.t.settings.lead_s, self.t.settings.after_s, self.t.settings.window_min = 2.0, 0.0, 2.0

    def tearDown(self):
        self.t.stop()
        self.f.close()

    def test_radec_round_trip(self):
        t = astro.now()
        ra, dec = radec_from_altaz(t, 45.0, 290.0, 50.0, 120.0)
        alt, az = astro.altaz(astro.hour_angle(t, 290.0, ra), dec, 45.0)
        self.assertAlmostEqual(alt, 50.0, places=4)
        self.assertAlmostEqual(az, 120.0, places=4)

    def test_pass_info_and_leapfrog_along_the_pass(self):
        p = self.t.pass_info("ISS (ZARYA)")
        self.assertTrue(p["trackable"], p)
        self.assertGreater(p["speed_deg_s"], 0.5)
        with self.assertRaises(DeviceError):
            self.t.start("ISS (ZARYA)")                       # needs confirming
        self.t.start("ISS (ZARYA)", confirm=True)
        wait(lambda: self.t.run.jumps >= 3, timeout=40, what="three jumps along the pass")
        gotos = self.f.sent("EQUATORIAL_EOD_COORD")
        self.assertGreaterEqual(len(gotos), 3)
        self.assertGreater(len({round(g["RA"], 3) for g in gotos}), 2)   # it moved along the pass
        self.t.stop()
        wait(lambda: self.t.run.state != "running", what="stopped")

    def test_pass_behind_the_trees_is_refused(self):
        self.f.mount.horizon_alt = lambda az: 70.0             # a wall higher than the pass
        p = self.t.pass_info("ISS (ZARYA)")
        self.assertFalse(p["trackable"])
        self.assertIn("horizon", p["why"])
        with self.assertRaises(DeviceError):
            self.t.start("ISS (ZARYA)", confirm=True)
        self.assertEqual(self.f.sent("EQUATORIAL_EOD_COORD"), [])

    def test_stops_where_the_horizon_cuts_the_pass(self):
        # trees in the west (az > 200) up to 70 deg: tracking ends when the pass goes behind them
        self.f.mount.horizon_alt = lambda az: 70.0 if 200 < az < 300 else 0.0
        self.t.start("ISS (ZARYA)", confirm=True)
        wait(lambda: self.t.run.state != "running", timeout=60, what="tracking to end")
        self.assertEqual(self.t.run.state, "done", self.t.run.error)
        self.assertIn("left the safe sky", self.t.run.step)
        for g in self.f.sent("EQUATORIAL_EOD_COORD"):           # no jump ever aimed behind the trees
            alt, az = astro.altaz(astro.hour_angle(astro.now(), 290.0, g["RA"]), g["DEC"], 45.0)
            self.assertFalse(200 < az < 300 and alt < 70)



class FakeCap:
    def __init__(self):
        self.state, self.saved = "done", 4


class FakeCamera:
    def __init__(self):
        self.calls = []

    def expose(self, seconds, save="none", target="", count=1, **kw):
        self.calls.append((seconds, save, target, count))
        return FakeCap()

    def abort(self):
        pass


class CaptureAndPassTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"slew_s": 0.3})
        self.f.mount.unpark()
        wait(lambda: self.f.mount.time_synced(), what="mount clock")

    def tearDown(self):
        self.f.close()

    def test_burst_of_frames_at_each_crossing(self):
        cam = FakeCamera()
        t = SatTracker(self.f.mount, FakeTraffic(astro.now() + timedelta(seconds=6)), camera=cam)
        t.settings.lead_s, t.settings.after_s, t.settings.window_min = 2.0, 0.0, 2.0
        t.settings.capture, t.settings.pre_s, t.settings.post_s = True, 0.5, 0.5
        try:
            t.start("ISS (ZARYA)", confirm=True)
            wait(lambda: t.run.frames >= 4, timeout=40, what="frames from a crossing")
        finally:
            t.stop()
        sec, save, target, count = cam.calls[0]
        self.assertEqual((save, target), ("preview", "SAT ISS (ZARYA)"))
        self.assertGreaterEqual(count, 1)

    def test_passes_from_a_real_orbit_and_one_alert_per_pass(self):
        from acave_api.traffic import TrafficService
        iss = (b"ISS (ZARYA)\n1 25544U 98067A   26294.50000000  .00016717  00000-0  30000-3 0  9990\n"
               b"2 25544  51.6400 200.0000 0006703  90.0000 270.0000 15.50000000400000\n")
        tr = TrafficService(self.f.cfg, self.f.mount, None, fetch=lambda url, timeout=20: iss)
        tr.update_settings({"groups": ["stations"]})
        t = SatTracker(self.f.mount, tr)
        ps = t.passes(hours=24, min_alt=0)
        self.assertIsInstance(ps, list)
        for p in ps:
            self.assertEqual(p["id"], "25544")
            self.assertLessEqual(p["start_utc"], p["max_utc"])
        soon = astro.now() + timedelta(minutes=5)
        fake = {"id": "25544", "name": "ISS (ZARYA)", "start_utc": soon.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "max_alt": 55.0, "max_az": 180.0, "minutes": 6.0, "above_horizon": True}
        t.passes = lambda **kw: [fake]
        t.check_alerts()
        self.assertIn("ISS (ZARYA) pass", t.alert["text"])
        first = t.alert
        t.check_alerts()
        self.assertIs(t.alert, first)                                   # once per pass


if __name__ == "__main__":
    unittest.main()
