"""Which camera is main and which is guide when the template names no model (a new user's "ZWO CCD")."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
from acave_api.roles import CameraRoles


class Hub:
    def __init__(self, cams):
        self.cams = cams   # name -> (cooled, width, height)

    def devices(self):
        return set(self.cams) | {"ZWO AM5"}

    def snapshot(self):
        return [(d, "CCD_EXPOSURE") for d in self.cams]

    def values(self, dev, name):
        c = self.cams.get(dev)
        return {"CCD_MAX_X": c[1], "CCD_MAX_Y": c[2]} if c and name == "CCD_INFO" else {}

    def prop(self, dev, name):
        c = self.cams.get(dev)
        return object() if c and c[0] and name == "CCD_COOLER" else None


class Cfg:
    def __init__(self, tmp, main="ZWO CCD", guide="ZWO CCD"):
        self.state_dir = Path(tmp)
        roles = {"main_camera": [main], "guide_camera": [guide]}
        self.devices = SimpleNamespace(device=lambda role: SimpleNamespace(prefixes=roles[role]))


class RolesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_generic_template_picks_the_cooled_camera_as_main(self):
        hub = Hub({"ZWO CCD ASI120MM-S": (False, 1280, 960), "ZWO CCD ASI2600MC Pro": (True, 6248, 4176)})
        r = CameraRoles(hub, Cfg(self.tmp.name))
        self.assertEqual(r.device_for("main_camera"), "ZWO CCD ASI2600MC Pro")
        self.assertEqual(r.device_for("guide_camera"), "ZWO CCD ASI120MM-S")

    def test_no_cooler_the_bigger_sensor_is_main(self):
        hub = Hub({"ZWO CCD ASI462MC": (False, 1936, 1096), "ZWO CCD ASI585MC": (False, 3840, 2160)})
        r = CameraRoles(hub, Cfg(self.tmp.name))
        self.assertEqual((r.device_for("main_camera"), r.device_for("guide_camera")),
                         ("ZWO CCD ASI585MC", "ZWO CCD ASI462MC"))

    def test_a_person_choice_wins_and_one_camera_is_main_only(self):
        hub = Hub({"ZWO CCD ASI120MM-S": (False, 1280, 960), "ZWO CCD ASI2600MC Pro": (True, 6248, 4176)})
        r = CameraRoles(hub, Cfg(self.tmp.name))
        r.assign("ZWO CCD ASI120MM-S", "ZWO CCD ASI2600MC Pro")
        self.assertEqual((r.device_for("main_camera"), r.device_for("guide_camera")),
                         ("ZWO CCD ASI120MM-S", "ZWO CCD ASI2600MC Pro"))
        solo = CameraRoles(Hub({"ZWO CCD ASI533MC Pro": (True, 3008, 3008)}), Cfg(self.tmp.name + "/x"))
        self.assertEqual((solo.device_for("main_camera"), solo.device_for("guide_camera")),
                         ("ZWO CCD ASI533MC Pro", None))                # one camera: no guide camera


if __name__ == "__main__":
    unittest.main()
