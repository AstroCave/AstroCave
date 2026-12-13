"""The guide graph's history: every step with its pulses, and the events that explain its jumps."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.guide import GuideService
from helpers import make_config


class GuideHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.g = GuideService(make_config(Path(self.tmp.name)), port=1)  # not started: events fed by hand

    def tearDown(self):
        self.tmp.cleanup()

    def step(self, ra, dec, **kw):
        self.g._event({"Event": "GuideStep", "RADistanceRaw": ra, "DECDistanceRaw": dec, "SNR": 40.0, **kw})

    def test_steps_pulses_settling_and_marks(self):
        t0 = time.time() - 0.1
        self.g._event({"Event": "StartGuiding"})
        self.g._event({"Event": "SettleBegin"})
        self.step(1.2, -0.8, RADuration=300, RADirection="East", DECDuration=150, DECDirection="North")
        self.g._event({"Event": "SettleDone", "Status": 0})
        self.step(0.2, 0.1, RADuration=40, RADirection="West", RALimited=True)
        self.g._event({"Event": "GuidingDithered", "dx": 3.0, "dy": -2.5})
        self.g._event({"Event": "StarLost", "SNR": 2.1})
        h = self.g.history_since(t0)
        self.assertEqual(len(h["steps"]), 2)
        first, second = h["steps"]
        self.assertEqual(first[1:8], [1.2, -0.8, -300, 150, 40.0, 1, 0])   # east is minus; settling flagged
        self.assertEqual(second[3:8], [40, 0, 40.0, 0, 1])                # west plus; at the pulse limit
        self.assertEqual([m[1] for m in h["marks"]], ["start", "settled", "dither", "star lost"])
        self.assertEqual(h["marks"][2][2], "+3.0, -2.5 px")
        self.assertEqual(self.g.history_since(h["now"] + 1)["steps"], [])  # only what is newer
        self.assertEqual(self.g.rms()["steps"], 1)                         # RMS still leaves out settling

    def test_settings_checked_before_phd2_is_asked(self):
        from acave_devices.errors import DeviceError
        for args, why in ((("ra", "aggression", 5.0), "0-2"), (("ra", "maxDuration", 1.0), "cannot be changed"),
                          (("x", "aggression", 0.5), "axis")):
            with self.assertRaisesRegex(DeviceError, why):
                self.g.set_guide_param(*args)
        with self.assertRaisesRegex(DeviceError, "Auto, North"):
            self.g.set_dec_mode("east")


if __name__ == "__main__":
    unittest.main()


class GuideTroubleTests(unittest.TestCase):
    """Under a passing cloud a guide star can go from SNR ~140 to 14 and jumped about; the guide-camera
    event watch took the jumps for meteors and an aircraft. While guiding is in trouble the pictures are not used."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.g = GuideService(make_config(Path(self.tmp.name)), port=1)

    def tearDown(self):
        self.tmp.cleanup()

    def steps(self, snr, n=1):
        for _ in range(n):
            self.g._event({"Event": "GuideStep", "RADistanceRaw": 0.1, "DECDistanceRaw": 0.1, "SNR": snr})

    def test_clear_guiding_is_trusted(self):
        self.steps(140.0, 20)
        self.assertEqual(self.g.guide_trouble(), "")

    def test_a_faded_star_is_trouble(self):
        self.steps(140.0, 20)
        self.steps(14.0)
        self.assertIn("faded", self.g.guide_trouble())

    def test_a_lost_star_is_trouble_for_a_while_after(self):
        self.steps(140.0, 20)
        self.g._event({"Event": "StarLost", "SNR": 3.0})
        self.steps(140.0)                        # back on the star at once: still not trusted for a minute
        self.assertIn("lost", self.g.guide_trouble())
        self.g._star_lost_t -= 61
        self.assertEqual(self.g.guide_trouble(), "")


class GuideLastErrorTests(GuideHistoryTests):
    """An evening settle failure still showed the next morning and looked current."""

    def test_error_has_its_time_and_clears_on_a_clean_settle(self):
        self.g._event({"Event": "SettleDone", "Status": 1, "Error": "timed-out waiting for guider to settle"})
        self.assertIn("did not settle", self.g.last_error)
        self.assertTrue(self.g.last_error_utc.endswith("Z"))
        self.g._event({"Event": "SettleDone", "Status": 0})
        self.assertEqual((self.g.last_error, self.g.last_error_utc), ("", ""))
        self.assertTrue(any("did not settle" in a["text"] for a in self.g.alerts))   # still in the alert history

    def test_cleared_by_a_good_calibration(self):
        self.g._event({"Event": "CalibrationFailed", "Reason": "star lost"})
        self.assertTrue(self.g.last_error_utc)
        self.g._event({"Event": "CalibrationComplete"})
        self.assertEqual(self.g.last_error, "")
