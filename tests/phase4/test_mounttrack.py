"""The mount's own record while guiding: marks, untracked frames and tags."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.mounttrack import MountTrack, marks, tags, untracked


def tm(ha=-0.5, pier="PIER_EAST", tracking=True, slewing=False, alt=60.0, dec=20.0):
    return {"device": "ZWO AM5", "ha_hours": ha, "dec_deg": dec, "alt_deg": alt, "az_deg": 180.0, "pier_side": pier,
            "tracking": tracking, "slewing": slewing, "guide_rate": 0.5}


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


class MountTrackTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.now = Clock()
        self.reading: dict | None = tm()
        self.got: list = []
        self.track = MountTrack(self.d, lambda: self.reading, every_s=10, clock=self.now)
        self.track.on_mark = self.got.append

    def step(self, reading, n=1):
        for _ in range(n):
            self.reading = reading
            self.track.sample()
            self.now.t += 10

    def test_a_night_with_a_slew_a_flip_and_tracking_stopped(self):
        self.step(None, 3)                                   # no mount: nothing
        self.step(tm(tracking=False), 2)                     # idle: nothing recorded
        self.assertEqual(self.track.rows, type(self.track.rows)())
        t_slew = self.now.t
        self.step(tm(tracking=False, slewing=True), 3)       # goto
        self.step(tm(ha=-0.1), 30)                           # guiding east of the meridian
        t_flip = self.now.t
        self.step(tm(ha=0.2, pier="PIER_WEST", slewing=True), 3)
        self.step(tm(ha=0.3, pier="PIER_WEST", alt=55), 30)
        t_stop = self.now.t
        self.step(tm(tracking=False, pier="PIER_WEST"), 5)   # stopped: one row, then nothing
        rows = list(self.track.rows)
        self.assertEqual(len(rows), 3 + 30 + 3 + 30 + 1)
        texts = [m[2] for m in marks(rows)]
        self.assertEqual(texts, ["tracking started", "slewing", "pier side East → West (meridian flip)",
                                 "tracking stopped"])
        self.assertEqual([m[2] for m in self.got], texts[:3] + ["tracking stopped"])   # live, for the graph
        spans = untracked(rows, 10)
        self.assertEqual(len(spans), 3)
        self.assertTrue(spans[0][0] <= t_slew and spans[0][1] >= t_slew + 20)
        self.assertTrue(spans[1][0] <= t_flip <= spans[1][1])
        self.assertTrue(spans[2][0] <= t_stop)
        tg = tags(rows)
        self.assertEqual((tg["pier"], tg["flipped"], tg["alt"], tg["guide_rate"]), (["East", "West"], True, [55.0, 60.0], 0.5))
        # saved per mount, and read back after a restart
        f = self.d / "mount-track-zwo-am5.jsonl"
        self.assertEqual(len(f.read_text().splitlines()), len(rows))
        again = MountTrack(self.d, lambda: None, every_s=10, clock=self.now)
        s = again.summary("ZWO AM5", t_slew, t_stop)
        self.assertTrue(s["recorded"])
        self.assertIn("pier side East → West (meridian flip)", [m[2] for m in s["marks"]])
        self.assertEqual(again.summary("ZWO AM3", t_slew, t_stop)["recorded"], False)  # another mount's: none

    def test_old_rows_are_trimmed(self):
        f = self.d / "mount-track-zwo-am5.jsonl"
        old = [self.now.t - 20 * 86400, 0, 0, 0, 0, "E", 1, 0, 0.5]
        f.write_text(json.dumps(old) + "\n")
        self.step(tm(), 2)
        self.assertEqual(len(f.read_text().splitlines()), 2)


class TelemetryTests(unittest.TestCase):
    def test_the_mount_service_reports_from_indis_copy(self):
        from helpers import MountFixture
        f = MountFixture()
        self.addCleanup(f.close)
        tmv = f.mount.telemetry()
        self.assertEqual((tmv["guide_rate"], tmv["tracking"], tmv["slewing"]), (0.5, False, False))
        self.assertIn("EAST", tmv["pier_side"].upper())
        self.assertIsNotNone(tmv["ha_hours"])


if __name__ == "__main__":
    unittest.main()
