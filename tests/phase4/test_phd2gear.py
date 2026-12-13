"""PHD2 follows the rig's guide gear: asked only when it differs, never mid-guide, never twice for a refusal."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.phd2gear import Phd2Gear, profile_values

PROFILE = """[profile/1/camera]
pixelsize=3.75
[profile/1/indi]
INDIcam=ZWO CCD ASI120MM-S
INDImount=ZWO AM5
[profile/1/frame]
focalLength=120
"""


class Phd2GearTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / ".PHDGuidingV2").write_text(PROFILE)
        self.want = {"camera": "ZWO CCD ASI120MM-S", "mount": "ZWO AM5", "pixel_size_um": 3.75, "focal_length_mm": 120}
        self.state = "Stopped"
        self.g = Phd2Gear(self.d, lambda: dict(self.want), lambda: self.state, profile=self.d / ".PHDGuidingV2")

    def tearDown(self):
        self.tmp.cleanup()

    def proposal(self):
        p = self.d / "phd2-gear.proposed"
        return json.loads(p.read_text()) if p.exists() else None

    def test_read_profile(self):
        self.assertEqual(profile_values(PROFILE), {"camera": "ZWO CCD ASI120MM-S", "mount": "ZWO AM5",
                                                   "pixel_size_um": 3.75, "focal_length_mm": 120.0})

    def test_matching_gear_asks_nothing(self):
        self.g.step()
        self.assertIsNone(self.proposal())

    def test_a_different_guide_camera_and_scope(self):
        """A fresh install's PHD2 profile must not name a camera the rig does not have (ASI120MM-S)."""
        self.want.update(camera="ZWO CCD ASI220MM Mini", pixel_size_um=4.0, focal_length_mm=200)
        self.state = "Guiding"
        self.g.step()
        self.assertIsNone(self.proposal())                                   # never mid-guide
        self.assertIn("guiding", self.g.status()["note"])
        self.state = "Stopped"
        self.g.step()
        self.assertEqual(self.proposal(), {"camera": "ZWO CCD ASI220MM Mini", "pixel_size_um": 4.0,
                                           "focal_length_mm": 200})
        (self.d / "phd2-gear.proposed").unlink()                             # refused by the root unit:
        self.g.step()
        self.assertIsNone(self.proposal())                                   # not asked again in a loop
        self.want["focal_length_mm"] = 250                                   # the gear changed: asked again
        self.g.step()
        self.assertEqual(self.proposal()["focal_length_mm"], 250)

    def test_unknown_values_are_left_alone(self):
        self.want = {"camera": None, "mount": "ZWO AM5"}                     # guide camera unplugged
        self.g.step()
        self.assertIsNone(self.proposal())


if __name__ == "__main__":
    unittest.main()
