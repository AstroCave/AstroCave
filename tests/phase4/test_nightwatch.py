"""The run watcher, phone alerts and the night's report."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

import _path  # noqa: F401
from acave_api import nightreport
from acave_api.nightwatch import NightWatch
from acave_api.notify import Notifier, clean
from acave_devices.errors import ConfigError


def plan(state="running", step="M 31: light 300 s × 10", left=10, error="", end_action="park", guide=True):
    return {"state": state, "step": step, "error": error, "frames_left": left, "current": [0, 0],
            "started_utc": "2026-11-17T22:45:00Z", "finished_utc": "2026-11-18T01:00:00Z" if state != "running" else "",
            "log": [{"utc": "2026-11-17T23:10:00Z", "text": "M 31: recovering (1 of 3): back to the same position",
                     "level": "warn"}],
            "plan": {"name": "Tonight", "options": {"guide": guide, "end_action": end_action},
                     "targets": [{"name": "M 31", "group": "", "enabled": True,
                                  "rows": [{"kind": "light", "filter": 3, "exposure_s": 300, "count": 12,
                                            "done": 12 - left, "enabled": True}]}]}}


class Rig:
    def __init__(self):
        self.t = 1_000_000.0
        self.p = plan(state="waiting", step="starting at ...")
        self.cam = {"cooler_on": True, "temperature_c": -20.0, "cooler_target_c": -20.0}
        self.g = {"state": "Guiding"}
        self.is_parked, self.free = True, 100.0
        self.alarms, self.reports = [], []

    def watch(self):
        return NightWatch(lambda: self.p, lambda: self.cam, lambda: self.g, lambda: self.is_parked,
                          lambda: self.free, lambda text, level: self.alarms.append((level, text)),
                          lambda p: self.reports.append(p["state"]), clock=lambda: self.t)

    def run(self, w, minutes, every=1):
        for _ in range(int(minutes / every)):
            self.t += every * 60
            w.check()


class Watching(unittest.TestCase):
    def setUp(self):
        self.r = Rig()
        self.w = self.r.watch()
        self.w.check()
        self.r.p = plan()

    def test_a_failure_raises_an_alarm_and_writes_the_report(self):
        self.r.run(self.w, 2)
        self.r.p = plan(state="failed", error="PHD2 is stopped")
        self.r.run(self.w, 1)
        self.assertIn(("bad", "The plan failed: PHD2 is stopped"), self.r.alarms)
        self.assertEqual(self.r.reports, ["failed"])
        self.r.run(self.w, 5)
        self.assertEqual(self.r.reports, ["failed"])   # once

    def test_a_stall_is_raised_once_and_cleared(self):
        self.r.run(self.w, 26)   # 3 x 300 s + 10 min = 25 min
        stalls = [a for a in self.r.alarms if "not moved" in a[1]]
        self.assertEqual(len(stalls), 1)
        self.r.p = plan(left=9)
        self.r.run(self.w, 1)
        self.assertIn(("ok", "The plan is moving again"), self.r.alarms)

    def test_a_frame_every_few_minutes_is_not_a_stall(self):
        for left in range(10, 0, -1):
            self.r.p = plan(left=left)
            self.r.run(self.w, 5)
        self.assertFalse([a for a in self.r.alarms if "not moved" in a[1]])

    def test_the_cooler_warming_and_off(self):
        self.r.cam = {"cooler_on": True, "temperature_c": -10.0, "cooler_target_c": -20.0}
        self.r.run(self.w, 9)
        self.assertFalse(self.r.alarms)
        self.r.run(self.w, 2)
        self.assertTrue(any("above its set point" in t for _, t in self.r.alarms))
        self.assertTrue(any("°F" in t for _, t in self.r.alarms))
        self.r.cam = {"cooler_on": False}
        self.r.run(self.w, 3)
        self.assertTrue(any("cooler is off" in t for _, t in self.r.alarms))

    def test_the_cooler_off_is_turned_back_on(self):
        """A plan restarted with the cooler off (61 F) gets the cooler turned on, not only a warning."""
        calls = []

        def on():
            calls.append(1)
            self.r.cam = {"cooler_on": True, "temperature_c": 16.0, "cooler_target_c": -20.0}
        self.w.cooler_on = on
        self.r.cam = {"cooler_on": False}
        self.r.run(self.w, 3)
        self.assertEqual(calls, [1])
        self.assertTrue(any("turned it back on" in t for _, t in self.r.alarms))

    def test_guiding_lost_while_taking_frames(self):
        self.r.g = {"state": "Stopped"}
        for left in (10, 9, 8):
            self.r.p = plan(left=left)
            self.r.run(self.w, 4)
        self.assertTrue(any("Guiding has not been running" in t for _, t in self.r.alarms))

    def test_no_guiding_alarm_during_a_go_to(self):
        self.r.g = {"state": "Stopped"}
        self.r.p = plan(step="M 31: Go To and centring")
        self.r.run(self.w, 15)
        self.assertFalse([a for a in self.r.alarms if "Guiding" in a[1]])

    def test_not_parked_after_a_parking_plan(self):
        self.r.p = plan(state="done", left=0)
        self.r.is_parked = False
        self.r.run(self.w, 16)
        self.assertTrue(any("not parked" in t for _, t in self.r.alarms))

    def test_a_plan_stopped_before_it_began_has_no_report(self):
        r = Rig()
        w = r.watch()
        w.check()   # waiting
        r.p = plan(state="stopped", step="stopped by request")
        r.run(w, 1)
        self.assertEqual(r.reports, [])

    def test_low_disk(self):
        self.r.free = 3.0
        self.r.run(self.w, 2)
        self.assertEqual(sum("GB free" in t for _, t in self.r.alarms), 1)


class Phone(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.sent = []
        self.t = 1_000_000.0
        self.n = Notifier(Path(self.d.name), rig_name=lambda: "pier1",
                          send=lambda title, text, level: self.sent.append((title, text, level)), clock=lambda: self.t)

    def flush(self):
        time.sleep(0.2)

    def test_off_until_turned_on_and_the_topic_is_long_and_private(self):
        self.assertFalse(self.n.send("Problem", "x", "bad"))
        topic = self.n.settings.topic
        self.assertGreaterEqual(len(topic), 20)
        self.assertEqual(self.n.status()["settings"]["topic"], "(hidden)")
        self.assertEqual(json.loads((Path(self.d.name) / "notify.json").read_text())["topic"], topic)

    def test_levels_repeats_and_redaction(self):
        self.n.update({"enabled": True})
        self.assertFalse(self.n.send("Note", "fine again", "ok"))
        self.assertTrue(self.n.send("Problem", "camera at 192.168.1.231 lost, lat 40.1", "bad"))
        self.assertFalse(self.n.send("Problem", "camera at 192.168.1.231 lost, lat 40.1", "bad"))   # a repeat
        self.assertTrue(self.n.send("Night report", "12 of 12 frames", "report"))
        self.flush()
        # each alert goes out on its own thread: find it by title, not by order (the order is not fixed)
        prob = [m for m in self.sent if m[0] == "pier1: Problem"]
        self.assertEqual(len(prob), 1)
        self.assertNotIn("10.33", prob[0][1])
        self.assertNotIn("40.1", prob[0][1])
        self.n.update({"min_level": "bad"})
        self.assertFalse(self.n.send("Warning", "cooler", "warn"))
        self.assertTrue(self.n.send("Night report", "another night", "report"))

    def test_bad_settings_are_refused(self):
        with self.assertRaises(ConfigError):
            self.n.update({"server": "ftp://x"})
        with self.assertRaises(ConfigError):
            self.n.update({"topic": "short"})

    def test_clean(self):
        self.assertEqual(clean("at 192.168.1.2"), "at (address hidden)")


class Report(unittest.TestCase):
    def test_the_report_counts_frames_guiding_and_whats_left(self):
        p = plan(state="done", left=2)
        q = [{"t0": 1_795_000_000 + i, "target": "M 31", "quality": "good" if i < 9 else "check"} for i in range(10)]
        from datetime import datetime
        lo = datetime.fromisoformat("2026-11-17T22:45:00+00:00").timestamp()
        q = [{**r, "t0": lo + 600 + i * 300} for i, r in enumerate(q)]
        alarms = [{"utc": "2026-11-17T23:30:00Z", "text": "Guiding has not been running", "level": "warn"},
                  {"utc": "2026-11-16T23:30:00Z", "text": "last night", "level": "bad"}]
        r = nightreport.build(p, q, alarms, ZoneInfo("America/New_York"), "pier1", {"mosaics": []})
        self.assertEqual((r["frames_taken"], r["frames_planned"]), (10, 12))
        self.assertEqual(r["guiding"], {"good": 9, "check": 1})
        self.assertEqual(len(r["alerts"]), 1)
        self.assertEqual(r["left"][0]["name"], "M 31")
        self.assertEqual(r["date"], "2026-11-17")
        self.assertIn("10 of 12 frames", r["summary"])
        with tempfile.TemporaryDirectory() as d:
            path = nightreport.write(Path(d), r, ZoneInfo("America/New_York"))
            self.assertEqual(path.name, "Night-2026-11-17.html")
            self.assertIn("recovering", path.read_text())
            self.assertTrue(path.with_suffix(".json").exists())


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class Api(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)

    def tearDown(self):
        self.f.close()

    def test_settings_and_status(self):
        j = self.c.get("/api/notify").json()
        self.assertFalse(j["settings"]["enabled"])
        self.assertTrue(j["subscribe"].startswith("https://ntfy.sh/acave-"))
        j = self.c.post("/api/notify/settings", json={"enabled": True, "min_level": "bad"}).json()
        self.assertTrue(j["settings"]["enabled"])
        self.assertEqual(self.c.post("/api/notify/settings", json={"topic": "x"}).status_code, 400)
        self.assertIn("watching", self.c.get("/api/nightwatch").json())


if __name__ == "__main__":
    unittest.main()
