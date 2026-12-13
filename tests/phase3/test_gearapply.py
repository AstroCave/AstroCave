"""The web page's request to point PHD2 at the rig's guide gear: validated, guiding.toml and PHD2's profile
updated with PHD2 stopped, and PHD2 always started again."""

import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_guide import gearapply
from acave_guide.errors import ConfigError

ROOT = Path(__file__).resolve().parents[2]
PROFILE = """ConfigVersion=2001
currentProfile=1
[profile/1/camera]
LastMenuChoice=INDI Camera [ZWO CCD ASI120MM-S]
pixelsize=3.75
[profile/1/indi]
INDIcam=ZWO CCD ASI120MM-S
INDImount=ZWO AM5
[profile/1/frame]
focalLength=120
[profile/1/scope/calibration]
xRate=0.0123
"""


class GearApplyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.proposed, self.result = d / "phd2-gear.proposed", d / "phd2-gear.json"
        self.guiding, self.phd2 = d / "guiding.toml", d / ".PHDGuidingV2"
        self.guiding.write_text((ROOT / "phase3/config/guiding.toml.example").read_text())
        self.phd2.write_text(PROFILE)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def run_apply(self, req):
        self.proposed.write_text(json.dumps(req))
        return gearapply.apply_proposed(self.proposed, self.guiding, self.phd2, self.result,
                                        run=lambda cmd, check=False: self.calls.append(cmd[1:]),
                                        running=lambda: False)

    def test_a_new_guide_camera_and_scope(self):
        """A fresh package install once named the author's ASI120MM-S in PHD2's profile."""
        out = self.run_apply({"camera": "ZWO CCD ASI220MM Mini", "pixel_size_um": 4.0, "focal_length_mm": 200})
        self.assertTrue(out["ok"], out)
        p = self.phd2.read_text()
        self.assertIn("INDIcam=ZWO CCD ASI220MM Mini", p)
        self.assertIn("LastMenuChoice=INDI Camera [ZWO CCD ASI220MM Mini]", p)
        self.assertIn("pixelsize=4", p)
        self.assertIn("focalLength=200", p)
        self.assertIn("xRate=0.0123", p)                                   # the calibration is kept
        g = self.guiding.read_text()
        self.assertIn('camera = "ZWO CCD ASI220MM Mini"', g)
        self.assertIn("focal_length_mm = 200", g)
        self.assertIn("[solver.setups.main]", g)                           # the rest of the file is kept
        self.assertTrue((self.guiding.parent / "guiding.toml.bak").exists())
        self.assertEqual(self.calls, [["stop", "acave-phd2.service"], ["start", "acave-phd2.service"]])
        self.assertFalse(self.proposed.exists())
        self.assertTrue(json.loads(self.result.read_text())["ok"])

    def test_refused_requests_change_nothing_and_phd2_keeps_running(self):
        before = self.phd2.read_text()
        for bad in ({"camera": "x\n[profile/1]\nevil=1"}, {"focal_length_mm": 9}, {"pixel_size_um": "big"}, {}):
            out = self.run_apply(bad)
            self.assertFalse(out["ok"], bad)
        self.assertEqual(self.phd2.read_text(), before)
        self.assertNotIn(["stop", "acave-phd2.service"], self.calls)
        self.assertEqual(self.calls, [["start", "acave-phd2.service"]] * 4)  # started (a no-op if running)

    def test_check(self):
        self.assertEqual(gearapply.check({"mount": "ZWO AM5", "focal_length_mm": 199.6}),
                         {"mount": "ZWO AM5", "focal_length_mm": 200})
        with self.assertRaises(ConfigError):
            gearapply.check({"mount": True})
        with self.assertRaises(ConfigError):
            gearapply.check({"camera": "ZWO CCD ASI120MM-S\n"})             # no line break slips into a file


if __name__ == "__main__":
    unittest.main()
