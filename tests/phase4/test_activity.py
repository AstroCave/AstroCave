"""The day record: months later, look at the activity for a day, ask the advisor about it, and replay it."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

import _path  # noqa: F401
from acave_api.activity import ActivityLog, clean

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None


class Record(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        # 30 Dec 2026, 21:00 local
        self.t = [datetime(2026, 12, 30, 21, 0).timestamp()]
        self.a = ActivityLog(self.d, clock=lambda: self.t[0])

    def at(self, hours):
        self.t[0] = datetime(2026, 12, 30, 21, 0).timestamp() + hours * 3600

    def test_a_night_runs_noon_to_noon_and_files_link_back(self):
        self.a.record("plan", "Orion R1C7: light 300 s", "the plan")
        self.at(2)
        self.a.record("focus", "done · 31721", "AstroCave")
        self.at(2.2)
        self.a.record("file", "Light Frame: Light_Orion_R1C7_0001.fit", "the camera",
                      file="Autorun/Light/Orion R1C7/Light_Orion_R1C7_20261230-231200_0001.fit",
                      header={"FOCPOS": 31721, "FILTER": "AntT"}, audit="ok")
        self.at(5)                            # 2 am on the 31st: still the night of the 30th
        self.a.record("mount", "park · done", "AstroCave")
        night = self.a.day("2026-12-30", night=True)
        self.assertEqual([e["kind"] for e in night["entries"]], ["plan", "focus", "file", "mount"])
        self.assertEqual(self.a.day("2026-12-30")["count"], 3)      # the calendar day ends at midnight
        self.assertEqual(self.a.day("2026-12-30", night=True, kinds=["file"])["count"], 1)
        story = self.a.file_story("Light_Orion_R1C7_20261230-231200_0001.fit")
        self.assertTrue(story["found"])
        self.assertEqual(story["entry"]["details"]["header"]["FOCPOS"], 31721)
        self.assertIn("focus", [e["kind"] for e in story["entries"]])     # what was done before it
        self.assertEqual(self.a.days()[0]["date"], "2026-12-31")

    def test_secrets_never_written(self):
        e = self.a.record("action", "POST /api/notify/settings -> 200", "you", password="x", topic="acave-abc",
                          nested={"api_key": "k", "ok": 1})
        self.assertEqual(e["details"]["password"], "(hidden)")
        self.assertEqual(e["details"]["topic"], "(hidden)")
        self.assertEqual(e["details"]["nested"]["api_key"], "(hidden)")
        raw = next(self.d.rglob("*.jsonl")).read_text()
        self.assertNotIn("acave-abc", raw)
        self.assertEqual(clean({"token": 1})["token"], "(hidden)")

    def test_never_raises_when_the_disk_fails(self):
        a = ActivityLog(Path("/dev/null/nowhere"))
        self.assertEqual(a.record("note", "x")["text"], "x")


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class OnTheRig(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_commands_and_journal_land_in_the_day_and_the_advisor_may_read_it(self):
        self.client.post("/api/journal", json={"text": "flat panel set up", "author": "you"})
        self.client.post("/api/sequence/stop", json={})
        time.sleep(0.2)
        d = self.client.get("/api/activity").json()
        texts = [e["text"] for e in d["entries"]]
        self.assertTrue(any("flat panel set up" in t for t in texts), texts)
        self.assertTrue(any("POST /api/sequence/stop" in t for t in texts), texts)
        self.assertTrue(self.client.get("/api/activity/days").json()["days"])
        from acave_api.assistant.actions import read_allowed
        self.assertTrue(read_allowed("/api/activity?date=2026-12-30&night=true"))
        self.assertTrue(read_allowed("/api/activity/file?path=x.fit"))
        self.assertEqual(self.client.get("/api/activity?date=not-a-day").status_code, 400)
        # The raw day file, for the backup off the rig
        day = self.client.get("/api/activity/days").json()["days"][0]["date"]
        raw = self.client.get("/api/activity/raw", params={"date": day})
        self.assertEqual(raw.status_code, 200)
        self.assertIn("flat panel set up", raw.text)
        self.assertEqual(self.client.get("/api/activity/raw", params={"date": "1999-01-01"}).status_code, 404)
        self.assertEqual(self.client.get("/api/activity/raw", params={"date": "../x"}).status_code, 400)

    def test_item105_path_close_and_reopen_are_in_the_day_record(self):
        paths = self.client.app.state.paths
        paths.create_job = lambda *a, **k: {"id": "j1"}
        paths.request("M 106 F3-F2 line", "M 106")
        self.assertEqual(self.client.post("/api/transients/paths/close", json={"target": "M 106 F3-F2 line path"}).status_code, 400)
        r = self.client.post("/api/transients/paths/close", json={"target": "M 106 F3-F2 line path", "reason": "closed: F3 and F2 dismissed"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["state"], "closed")
        self.assertEqual(self.client.post("/api/transients/paths/close", json={"target": "nope", "reason": "x"}).status_code, 404)
        self.assertEqual(self.client.get("/api/transients/paths", params={"show": "open"}).json()["entries"], [])
        self.assertEqual(len(self.client.get("/api/transients/paths", params={"show": "closed"}).json()["entries"]), 1)
        self.assertEqual(len(self.client.get("/api/transients/paths").json()["entries"]), 1)
        self.assertEqual(self.client.post("/api/transients/paths/reopen", json={"target": "M 106 F3-F2 line path"}).status_code, 200)
        texts = [e["text"] for e in self.client.get("/api/activity").json()["entries"]]
        self.assertTrue(any("Path follow-up M 106 F3-F2 line path closed: closed: F3 and F2 dismissed" in t for t in texts), texts)
        self.assertTrue(any("Path follow-up M 106 F3-F2 line path reopened" in t for t in texts), texts)

    def test_item107_a_sky_warning_is_in_the_day_record(self):
        from acave_api.camera import Capture
        app = self.client.app
        asked = []
        app.state.replies.ask = lambda *a, **k: asked.append(a) or "x"
        w = app.state.weather if hasattr(app.state, "weather") else None
        if w is None:
            self.skipTest("weather not on app.state")
        w.update_settings({"hold_star_drop": True})
        w._stars["T"] = [100, 100, 100]  # noqa: SLF001
        w._before_frame("cam", Capture("x", "exposing", "light", 1.0, "autorun", "T", "", index=3,  # noqa: SLF001
                                       stats={"stars": 5, "hfr": 5.1, "median": 900.0}))
        self.assertEqual(asked[0][0], "Sky warning")
        self.assertIn("park", asked[0][3])
        texts = [e["text"] for e in self.client.get("/api/activity").json()["entries"]]
        self.assertTrue(any("Sky check (T)" in t and "5 stars" in t for t in texts), texts)


if __name__ == "__main__":
    unittest.main()


class Replay(unittest.TestCase):
    """A replay of the sky as a fully annotated mp4."""

    def entries(self):
        t0 = datetime(2026, 12, 30, 21, 0).timestamp()
        es = []
        for i in range(0, 40):
            es.append({"t": t0 + i * 60, "kind": "track", "who": "AstroCave", "text": "pointing",
                       "details": {"alt": 20 + i, "az": 90 + i * 3, "pier": "EAST", "rms": 0.7, "ccd_c": -20, "focus": 31721,
                                   "parked": False}})
        es.append({"t": t0 + 300, "kind": "plan", "who": "the plan", "text": "Orion R1C7: light 300 s"})
        es.append({"t": t0 + 900, "kind": "file", "who": "the camera", "text": "light: x.fit",
                   "details": {"file": "Autorun/Light/x.fit", "header": {"OBJECT": "Orion R1C7", "FILTER": "AntT",
                                                                        "EXPTIME": 300, "FOCPOS": 31721}, "audit": "ok"}})
        es.append({"t": t0 + 1200, "kind": "alarm", "who": "AstroCave", "text": "guiding lost"})
        return sorted(es, key=lambda e: e["t"])

    def test_a_frame_draws_and_a_video_is_made(self):
        import shutil
        from PIL import Image
        from acave_api import replay
        es = self.entries()
        img = replay.frame(es, es[-1]["t"], "pier1 · night of 2026-12-30", [[0, 10], [90, 25], [180, 5], [270, 15]],
                           lambda rel: Image.new("RGB", (300, 200), (50, 50, 50)),
                           lambda t: [Image.new("RGB", (320, 180), (20, 40, 60))], 120)
        self.assertEqual(img.size, (1280, 720))
        if not shutil.which("ffmpeg"):
            self.skipTest("no ffmpeg here")
        out = Path(tempfile.mkdtemp()) / "Replays" / "test.mp4"
        replay.render(es, out, "test", [], lambda rel: None, lambda t: [], step_s=300, fps=4)
        self.assertTrue(out.is_file() and out.stat().st_size > 1000)
        with self.assertRaises(ValueError):
            replay.render([], out, "x", [], lambda r: None, lambda t: [])

    def test_the_background_job_reports_and_lists(self):
        from acave_api.replay import Replays
        d = Path(tempfile.mkdtemp())
        calls = []

        def fake_render(entries, out, title, horizon, thumb, sky, step_s, progress=None):
            calls.append(len(entries))
            progress(1, 1)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x" * 2000)
            return out
        r = Replays(d, render_fn=fake_render)
        r.start("pier1-2026-12-30-night", self.entries, "t", [], None, None)
        for _ in range(50):
            if r.status()["job"]["state"] != "running":
                break
            time.sleep(0.05)
        st = r.status()
        self.assertEqual(st["job"]["state"], "done", st)
        self.assertEqual(st["videos"][0]["file"], "Replays/pier1-2026-12-30-night.mp4")
