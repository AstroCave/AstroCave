"""Rig profiles: two rigs taking turns on one Pi keep their own filter names, focus offsets and focal length."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
from acave_api.profiles import RigProfiles


@dataclass
class AfSet:
    use_filter_offsets: bool = False
    offsets: dict = field(default_factory=dict)
    exposures_by_filter: dict = field(default_factory=dict)
    exposure_s: float = 3.0


class Af:
    def __init__(self):
        self.settings = AfSet()

    def update_settings(self, ch):
        self.settings = AfSet(**{**asdict(self.settings), **ch})


@dataclass
class Opt:
    main_focal_mm: float = 0.0
    main_aperture_mm: float = 0.0


class Optics:
    def __init__(self):
        self.optics = Opt()

    def update(self, ch):
        self.optics = Opt(**{**asdict(self.optics), **ch})


class Wheel:
    def __init__(self, names):
        self.dev, self._names, self.renames = "ZWO EFW", list(names), 0

    def find(self):
        return self.dev

    def names(self, dev):
        return list(self._names)

    def rename(self, names):
        self._names, self.renames = list(names), self.renames + 1


class RigProfileTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.cam = SimpleNamespace(name="ZWO CCD ASI585MC Pro")
        self.cam.find = lambda: self.cam.name
        self.wheel = Wheel(["Red", "Green", "Blue", "IR/UV", "SA2"])
        self.af, self.opt = Af(), Optics()
        self.opt.update({"main_focal_mm": 1092.4})
        self.af.update_settings({"use_filter_offsets": True, "offsets": {"4": 0, "5": 120}})
        self.p = RigProfiles(SimpleNamespace(state_dir=self.d), self.cam, self.wheel, self.af, self.opt)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_two_rigs_take_turns(self):
        self.p.check()                                            # the first rig: keeps what was there
        self.assertEqual(self.p.current, "ZWO CCD ASI585MC Pro")
        self.assertEqual(self.opt.optics.main_focal_mm, 1092.4)
        # the other rig: its own wheel, scope and focus; nothing of the first rig's carried over
        self.cam.name, self.wheel._names = "ZWO CCD ASI2600MC Pro", ["Red", "Green", "Blue", "IR/UV", "SA2"]
        self.p.check()
        self.assertEqual(self.opt.optics.main_focal_mm, 0.0)       # unknown: plate solving measures it
        self.assertEqual(self.af.settings.offsets, {})
        self.p.set_profile("ZWO CCD ASI2600MC Pro", {"filter_names": ["LPro", "AntT", "Slot 3", "Slot 4", "Raw"]})
        self.assertEqual(self.wheel._names, ["LPro", "AntT", "Slot 3", "Slot 4", "Raw"])
        self.opt.update({"main_focal_mm": 348.0})
        self.p.remember()                                          # e.g. measured by a plate solve
        # the first rig back: its names, focal length and offsets return
        self.cam.name = "ZWO CCD ASI585MC Pro"
        self.p.check()
        self.assertEqual(self.wheel._names, ["Red", "Green", "Blue", "IR/UV", "SA2"])
        self.assertEqual((self.opt.optics.main_focal_mm, self.af.settings.offsets), (1092.4, {"4": 0, "5": 120}))
        # and the other rig again, after a restart
        again = RigProfiles(SimpleNamespace(state_dir=self.d), self.cam, self.wheel, self.af, self.opt)
        self.cam.name = "ZWO CCD ASI2600MC Pro"
        again.check()
        self.assertEqual((self.wheel._names[0], self.opt.optics.main_focal_mm), ("LPro", 348.0))

    def test_names_are_only_pushed_once_per_connection(self):
        self.p.check()
        n = self.wheel.renames
        for _ in range(3):
            self.p.check()
        self.assertEqual(self.wheel.renames, n)                    # a person's own rename is not fought


if __name__ == "__main__":
    unittest.main()
