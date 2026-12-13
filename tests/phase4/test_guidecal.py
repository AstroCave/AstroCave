"""Guide calibration round trip: PHD2 lost its calibration and the scope is near the pole."""

from __future__ import annotations

import unittest

import _path  # noqa: F401
from acave_api import astro
from acave_api.guidecal import GuideCalibration
from acave_devices.errors import DeviceError
from helpers import MountFixture


class FakeGuide:
    def __init__(self, calibrated=False):
        self.calibrated, self.calls, self.decs = calibrated, [], []
        self.mount = None

    def guide(self, on, recalibrate=False):
        self.calls.append(("guide", on, recalibrate))
        if on:
            self.decs.append(self.mount.status()["position"]["dec_deg"])
            if recalibrate:
                self.calibrated = True

    def wait_settled(self, timeout_s, cancelled, progress=None):
        return "cancelled" if cancelled() else ""


class GuideCalTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"dec": 40.0})
        self.m = self.f.mount
        self.m.unpark()
        self.g = FakeGuide()
        self.g.mount = self.m
        self.cal = GuideCalibration(self.m, self.g)

    def tearDown(self):
        self.f.close()

    def go(self, dec, label="M 76"):
        ra = astro.ra_from_ha(astro.now(), 290.0, -1.0)
        op = self.m.goto(ra, dec, confirm=True, label=label, wait=True)
        self.assertEqual(op.state, "done", op.error)
        return ra

    def test_needed_only_uncalibrated_near_the_pole(self):
        self.go(30.0)
        self.assertFalse(self.cal.needed())                       # PHD2 can calibrate here itself
        self.go(65.0)
        self.assertTrue(self.cal.needed())
        self.g.calibrated = True
        self.assertFalse(self.cal.needed())

    def test_round_trip_calibrates_at_dec_0_and_comes_back(self):
        ra = self.go(65.0)
        with self.assertRaisesRegex(DeviceError, "confirming"):
            self.cal.start(False)
        self.cal.run_here(resume_guiding=True)
        self.assertEqual(self.cal.run.state, "done", self.cal.run.error)
        self.assertTrue(self.g.calibrated)
        self.assertIn(("guide", True, True), self.g.calls)          # recalibrated ...
        self.assertAlmostEqual(self.g.decs[0], 0.0, delta=0.5)    # ... at Dec 0
        self.assertAlmostEqual(self.g.decs[-1], 65.0, delta=0.5)  # then guiding back on the target
        pos = self.m.status()["position"]
        self.assertLess(astro.separation_deg(pos["ra_hours"], pos["dec_deg"], ra, 65.0), 0.2)
        self.assertEqual(self.m.last_goto["label"], "M 76")       # the Target field shows the target again

    def test_stop_cancels_it(self):
        self.go(65.0)
        self.cal.cancel()
        self.g.wait_settled = lambda t, c, progress=None: (self.cal.cancel(), "cancelled")[1]
        with self.assertRaisesRegex(DeviceError, "stopped"):
            self.cal.run_here(resume_guiding=True)
        self.assertEqual(self.cal.run.state, "cancelled")


if __name__ == "__main__":
    unittest.main()
