"""Pictures at every Home and park : one set at the start and one at the end, kept for good."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.motionpics import MotionPictures


class Pictures(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.op = {"name": "", "state": "idle", "started_utc": ""}
        self.notes = []
        self.mp = MotionPictures(Path(self.d.name), lambda: self.op,
                                 lambda: [{"name": "Astrocam", "url": "http://cam/0"}, {"name": "Green", "url": "http://cam/1"}],
                                 lambda: {"pier_side": "PIER_WEST", "alt_deg": -1.9, "az_deg": 0.6},
                                 lambda kind, text, who, **d: self.notes.append((kind, text, d)),
                                 fetch=lambda url: b"\xff\xd8jpeg" + url.encode(), clock=lambda: 1796499000.0)

    def run_op(self, name, end="done", step="parked (0.03 deg)"):
        self.mp.step()
        self.op = {"name": name, "state": "running", "started_utc": "2026-12-05T19:39:36Z", "step": "starting"}
        self.mp.step(); self.mp.step()
        self.op = {**self.op, "state": end, "step": step}
        self.mp.step(); self.mp.step()

    def test_a_park_gets_a_start_and_an_end_set(self):
        self.run_op("park")
        files = sorted(p.name for p in (Path(self.d.name) / "Events" / "Mount").rglob("*.jpg"))
        self.assertEqual([f.split("_", 1)[1] for f in files],
                         ["park_end_0.jpg", "park_end_1.jpg", "park_start_0.jpg", "park_start_1.jpg"])
        self.assertEqual(len(self.notes), 2)
        self.assertIn("PIER_WEST", self.notes[1][1])
        self.assertIn("done: parked (0.03 deg)", self.notes[1][1])

    def test_other_moves_and_a_camera_away(self):
        self.run_op("goto")
        self.assertEqual(self.notes, [])
        self.mp.fetch = lambda url: (_ for _ in ()).throw(OSError("away")) if url.endswith("1") else b"x"
        self.run_op("home", end="failed", step="")
        self.assertEqual(len(list((Path(self.d.name) / "Events" / "Mount").rglob("*_home_*.jpg"))), 2)

    def test_an_operation_that_ended_before_the_watcher_is_not_pictured(self):
        self.op = {"name": "park", "state": "done", "started_utc": "2026-12-05T10:00:00Z"}
        self.mp.step()
        self.assertEqual(self.notes, [])


if __name__ == "__main__":
    unittest.main()
