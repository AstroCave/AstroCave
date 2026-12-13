"""PHD2's guide logs read back per mount: replaying, analysing and refilling the graph."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.guidelog import GuideLogs, calibration_check, mount_name, parse, rescaled
from helpers import make_config

DATA = Path(__file__).parent / "data" / "phd2_guidelog.txt"
NAME = "PHD2_GuideLog_2026-10-22_173357"


class ParseTests(unittest.TestCase):
    def setUp(self):
        self.s = parse(DATA.read_text(), NAME)

    def test_sessions_with_their_mount_and_settings(self):
        am5, am3 = self.s
        self.assertEqual(am5["id"], f"{NAME}:11")
        self.assertEqual(am5["mount_name"], "ZWO AM5")
        self.assertEqual(am3["mount_name"], "ZWO AM3")
        self.assertEqual(am5["pixel_scale"], 6.45)
        self.assertEqual(am5["exposure_ms"], 2000)
        self.assertEqual(am5["params"], {"ra": {"hysteresis": 0.35, "aggression": 0.65, "minMove": 0.2},
                                         "dec": {"minMove": 0.2, "aggression": 1.0, "fastSwitch": True},
                                         "dec_mode": "Auto"})
        self.assertEqual(am3["params"]["dec_mode"], "North")
        self.assertEqual((am5["dec"], am5["pier"], am5["cal_dec"]), (20.9, "East", 20.9))
        self.assertEqual((am5["ra"], am5["ha"]), (7.51, 0.11))   # where it pointed: for polar alignment
        self.assertTrue(am5.get("calibrated"))
        self.assertEqual(mount_name("INDI Mount [ZWO AM5]"), "ZWO AM5")

    def test_steps_and_marks(self):
        st = self.s[0]["steps"]
        self.assertEqual(len(st), 5)                                   # the two dropped frames are not steps
        t0 = self.s[0]["start"]
        self.assertAlmostEqual(st[0][0] - t0, 6.4, places=1)
        self.assertEqual(st[0][1:], [11.33, 3.354, 2500, -1780, 273.4, 1, 1])  # settling, at the RA pulse limit
        self.assertEqual(st[1][3:5], [-1200, 157])                      # east is -, north is +
        self.assertEqual([s[6] for s in st], [1, 1, 0, 0, 0])
        kinds = [m[1] for m in self.s[0]["marks"]]
        self.assertEqual(kinds, ["calibrated", "start", "settled", "dither", "star lost", "stopped"])
        self.assertIn("1.234", self.s[0]["marks"][3][2])


class MountMatchTests(unittest.TestCase):
    """A PHD2 profile that says 120 mm for a 200 mm guide scope (50 mm f/4): its calibrations then
    read 10.5-12.6"/s against the AM5's 0.5x guide rate (7.5"/s), and every arcsecond was 67 % too big."""

    def setUp(self):
        self.am5 = parse(DATA.read_text(), NAME)[0]

    def test_calibration_rates_are_read(self):
        self.assertEqual(self.am5["norm_rates"], {"ra": 10.5, "dec": 12.1, "ortho": 2.0})
        self.assertEqual(self.am5["focal_mm"], 120)

    def test_arcseconds_for_the_real_guide_focal_length(self):
        s = rescaled(self.am5, 200)
        self.assertEqual(s["pixel_scale"], 3.87)
        self.assertEqual((s["logged_pixel_scale"], s["logged_focal_mm"], s["focal_mm"]), (6.45, 120, 200))
        self.assertEqual(s["norm_rates"]["ra"], 6.3)
        self.assertEqual(s["steps"], self.am5["steps"])                 # the pixels are what PHD2 measured
        self.assertIs(rescaled(self.am5, None), self.am5)
        self.assertIs(rescaled(self.am5, 121), self.am5)                # within 2 %: as logged

    def test_calibration_checked_against_the_mounts_guide_rate(self):
        bad = calibration_check(self.am5["norm_rates"], 0.5)           # with the wrong 120 mm
        self.assertFalse(bad["ok"])
        self.assertFalse(bad["recalibrate"])                            # a scale problem, not a broken calibration
        self.assertIn("focal length", bad["notes"][0])
        good = calibration_check(rescaled(self.am5, 200)["norm_rates"], 0.5)
        self.assertTrue(good["ok"], good["notes"])
        self.assertEqual(good["expected"], 7.52)
        broken = calibration_check({"ra": 228.0, "dec": 7.0, "ortho": 37.5}, 0.5)  # near the pole
        self.assertTrue(broken["recalibrate"])
        self.assertEqual(len(broken["notes"]), 2)
        self.assertIsNone(calibration_check(None, 0.5))
        self.assertIsNone(calibration_check(self.am5["norm_rates"], None))

    def test_sessions_are_listed_with_the_real_scale(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        shutil.copy(DATA, d / f"{NAME}.txt")
        logs = GuideLogs(d, d)
        logs.true_focal = lambda: 200.0
        s = logs.sessions("ZWO AM5", days=10000, min_frames=1)[0]
        self.assertEqual((s["pixel_scale"], s["logged_focal_mm"]), (3.87, 120))
        self.assertEqual(logs.session(s["id"], "ZWO AM5")["pixel_scale"], 3.87)


class GuideLogsTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        (self.d / "PHD2").mkdir()
        self.f = self.d / "PHD2" / f"{NAME}.txt"
        shutil.copy(DATA, self.f)
        self.logs = GuideLogs(self.d / "PHD2", self.d / "state")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_only_this_mounts_sessions(self):
        am5 = self.logs.sessions("ZWO AM5", days=10000, min_frames=1)
        self.assertEqual([s["mount_name"] for s in am5], ["ZWO AM5"])
        self.assertEqual(am5[0]["frames"], 5)
        self.assertEqual(am5[0]["lost"], 1)
        self.assertEqual(am5[0]["rms"]["unit"], "arcsec")
        self.assertEqual([s["mount_name"] for s in self.logs.sessions("ZWO AM3", days=10000, min_frames=1)], ["ZWO AM3"])
        self.assertEqual(self.logs.sessions("", days=10000, min_frames=1), [])          # mount unknown: none
        self.assertEqual(self.logs.mounts(days=10000), {"ZWO AM5": 1, "ZWO AM3": 1})
        sid = am5[0]["id"]
        self.assertIsNotNone(self.logs.session(sid, "ZWO AM5"))
        self.assertIsNone(self.logs.session(sid, "ZWO AM3"))                              # not another mount's
        self.assertIsNone(self.logs.session("../../etc/passwd:1"))

    def test_recent_fills_the_graph_for_its_mount_with_saved_setting_marks(self):
        now = time.time()
        os.utime(self.f, (now, now))
        am5 = parse(DATA.read_text(), NAME)[0]
        self.logs.save_mark([am5["start"] + 18, "setting", "RA hysteresis 0.35 → 0.1"])
        self.logs.save_mark([am5["start"] - 9999, "setting", "another time"])
        hours = (now - am5["start"]) / 3600 + 1
        # the log is weeks old and marks are kept 14 days; keep the test from ageing out of that window
        from acave_api import guidelog as gl
        old_days, gl.MARKS_DAYS = gl.MARKS_DAYS, (now - am5["start"]) / 86400 + gl.MARKS_DAYS
        try:
            steps, marks = self.logs.recent("ZWO AM5", hours)
        finally:
            gl.MARKS_DAYS = old_days
        self.assertEqual(len(steps), 5)
        self.assertIn("setting", [m[1] for m in marks])
        self.assertNotIn("another time", [m[2] for m in marks])
        s3, _ = self.logs.recent("ZWO AM3", hours + 48)
        self.assertEqual(len(s3), 2)
        self.assertEqual(self.logs.recent("ZWO AM2", hours), ([], []))

    def test_guide_service_backfills_once_for_the_mount(self):
        from acave_api.guide import GuideService
        now = time.time()
        os.utime(self.f, (now, now))
        g = GuideService(make_config(self.d), port=1)
        g.logs = self.logs
        hours = (now - parse(DATA.read_text(), NAME)[0]["start"]) / 3600 + 1
        g.backfill("ZWO AM3", hours)
        self.assertEqual([s[1] for s in g.history], [0.3, 0.3])     # only the AM3's own guiding
        g = GuideService(make_config(self.d), port=1)
        g.logs = self.logs
        g.backfill("ZWO AM5", hours)
        self.assertEqual(len(g.history), 5)
        g.backfill("ZWO AM5", hours)                                # the graph has data: not again
        self.assertEqual(len(g.history), 5)
        g._mark("setting", "RA aggression 65 % → 55 %")             # noqa: SLF001 - saved for the next restart
        self.assertEqual(self.logs.saved_marks()[-1][2], "RA aggression 65 % → 55 %")


if __name__ == "__main__":
    unittest.main()
