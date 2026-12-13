"""Editing PHD2's saved settings file: one key changes, everything else (calibration...) stays."""

import os
import socket
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_guide import phd2conf, profile
from acave_guide.errors import AcaveGuideError, ConfigError

SAMPLE = """ConfigVersion=2001
currentProfile=1
[profile/1]
name=AstroCave
[profile/1/guider/multistar]
enabled=0
[profile/1/scope/calibration]
timestamp=Tue Oct 20 21:28:47 2026
xAngle=2.595
"""


class Phd2ConfTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name) / ".PHDGuidingV2"
        self.p.write_text(SAMPLE)
        self.free_port = socket.socket()
        self.free_port.bind(("127.0.0.1", 0))
        self.port = self.free_port.getsockname()[1]  # bound but not listening: "PHD2 not running"

    def tearDown(self):
        self.free_port.close()
        self.tmp.cleanup()

    def test_turns_multistar_on_and_keeps_the_rest(self):
        ino = os.stat(self.p).st_ino
        r = phd2conf.set_option("multistar", True, self.p, 1, self.port)
        self.assertEqual((r["was"], r["now"]), ("0", "1"))
        text = self.p.read_text()
        self.assertEqual(phd2conf.get_value(text, "profile/1/guider/multistar", "enabled"), "1")
        self.assertIn("xAngle=2.595", text)  # the calibration is untouched
        self.assertEqual(text.count("enabled="), 1)
        self.assertEqual(os.stat(self.p).st_ino, ino)  # edited in place: owner/mode kept

    def test_adds_a_missing_group(self):
        self.p.write_text("ConfigVersion=2001\n[profile/1]\nname=AstroCave\n")
        phd2conf.set_option("multistar", True, self.p, 1, self.port)
        self.assertEqual(phd2conf.get_value(self.p.read_text(), "profile/1/guider/multistar", "enabled"), "1")

    def test_refuses_while_phd2_runs(self):
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        try:
            with self.assertRaises(AcaveGuideError):
                phd2conf.set_option("multistar", True, self.p, 1, srv.getsockname()[1])
        finally:
            srv.close()
        self.assertEqual(self.p.read_text(), SAMPLE)
        with self.assertRaises(ConfigError):
            phd2conf.set_option("turbo", True, self.p, 1, self.port)

    def test_calibration_is_restored_after_a_restart(self):
        # PHD2 restarted during an install can forget its calibration; guiding then needs a new one
        r = phd2conf.set_option("restore_calibration", True, self.p, 1, self.port)
        text = self.p.read_text()
        self.assertEqual(phd2conf.get_value(text, "profile/1", "AutoLoadCalibration"), "1")
        self.assertEqual(phd2conf.get_value(text, "profile/1/scope/calibration", "xAngle"), "2.595")  # kept
        self.assertEqual(r["now"], "1")
        from acave_guide.config import GuideCfg
        self.assertIn("/profile/1/AutoLoadCalibration\t3\t1", profile.render(GuideCfg()))

    def test_calibration_step_follows_phd2s_own_calculator(self):
        # PHD2's default 750 ms on a 120 mm guide scope: ~29 steps a direction, a slow calibration
        from acave_guide.config import GuideCfg
        self.assertEqual(profile.calibration_step_ms(120, 3.75, 0.5), 1800)          # 12 steps of 25 px total
        self.assertEqual(profile.calibration_step_ms(120, 3.75, 0.5, dec_deg=60), 3600)   # capped at 6 steps
        self.assertIn("/profile/1/scope/CalibrationDuration\t3\t1800", profile.render(GuideCfg()))
        r = phd2conf.set_option("calibration_step_ms", 1800, self.p, 1, self.port)
        self.assertEqual(phd2conf.get_value(self.p.read_text(), "profile/1/scope", "CalibrationDuration"), "1800")
        self.assertEqual(r["now"], "1800")
        with self.assertRaises(ConfigError):
            phd2conf.set_option("calibration_step_ms", 5, self.p, 1, self.port)

    def test_guide_focal_length_is_changed_keeping_the_calibration(self):
        # A 200 mm guide scope with PHD2 set to 120 mm: every arcsecond was 67 % too big
        r = phd2conf.set_option("focal_length_mm", 200, self.p, 1, self.port)
        text = self.p.read_text()
        self.assertEqual(phd2conf.get_value(text, "profile/1/frame", "focalLength"), "200")
        self.assertEqual(phd2conf.get_value(text, "profile/1/scope/calibration", "xAngle"), "2.595")  # kept
        self.assertEqual(r["now"], "200")
        with self.assertRaises(ConfigError):
            phd2conf.set_option("focal_length_mm", 5, self.p, 1, self.port)

    def test_new_profiles_have_multistar_on(self):
        from acave_guide.config import GuideCfg
        self.assertIn("/profile/1/guider/multistar/enabled\t2\t1", profile.render(GuideCfg()))


if __name__ == "__main__":
    unittest.main()
