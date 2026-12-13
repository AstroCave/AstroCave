"""The day record back-filled from what the rig kept before it existed."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import backfill, fits
from acave_api.activity import ActivityLog


class Backfill(unittest.TestCase):
    def setUp(self):
        self.data = Path(tempfile.mkdtemp())
        self.state = Path(tempfile.mkdtemp())
        self.live_t = datetime(2026, 11, 26, 13, 0).timestamp()
        self.log = ActivityLog(self.data, clock=lambda: self.live_t)
        self.log.record("action", "first live entry")
        (self.state / "journal").mkdir()
        (self.state / "journal" / "journal-2026.jsonl").write_text(
            json.dumps({"utc": "2026-11-17T13:39:09Z", "author": "pier1 chat", "kind": "problem",
                        "text": "guide camera USB resets"}) + "\n"
            + json.dumps({"utc": "2026-11-27T13:00:00Z", "author": "x", "kind": "note", "text": "after live"}) + "\n"
            + "not json\n")
        (self.state / "assistant-audit.jsonl").write_text(
            json.dumps({"utc": "2026-11-18T02:47:01Z", "what": "user message", "chars": 74}) + "\n"
            + json.dumps({"utc": "2026-11-18T02:47:04Z", "what": "read", "path": "/api/status"}) + "\n"
            + json.dumps({"utc": "2026-11-18T02:47:12Z", "what": "ai turn", "api_key": "sk-secret"}) + "\n"
            + json.dumps({"utc": "2026-11-18T02:48:00Z", "what": "action", "text": "a field named text"}) + "\n")
        (self.state / "autofocus-history.json").write_text(json.dumps(
            [{"position": 34945, "hfr": 1.574, "filter": "LPro", "utc": "2026-11-17T03:02:08Z", "reason": "colder"}]))
        light = self.data / "Autorun" / "Light" / "M 31"
        light.mkdir(parents=True)
        fits.write_image(light / "Light_M31_60s_20261119-210000_0001.fit", np.zeros((4, 4), np.uint16),
                         {"IMAGETYP": ("Light Frame", ""), "OBJECT": ("M 31", ""), "EXPTIME": (60.0, ""),
                          "DATE-OBS": ("2026-11-20T02:00:00.500", ""), "SITELAT": (44.5, ""), "FOCPOS": (31721, "")})
        # The data folder's subfolders can be links onto the USB stick
        stick = Path(tempfile.mkdtemp()) / "Moon"
        stick.mkdir()
        fits.write_image(stick / "Moon_20261116-171000.fit", np.zeros((2, 2), np.uint16), {"IMAGETYP": ("Light Frame", ""), "DATE-OBS": ("2026-11-16T22:10:00", "")})
        (self.data / "Moon").symlink_to(stick, target_is_directory=True)
        (self.data / "Moon2").symlink_to(stick, target_is_directory=True)   # the same folder twice: walked once
        survey = self.data / "SkySurvey"
        survey.mkdir()
        fits.write_image(survey / "tile.fits", np.zeros((2, 2), np.uint16))
        sun = self.data / "Sun" / "2026-11-09"
        sun.mkdir(parents=True)
        ser = sun / "sun_x.ser"
        ser.write_bytes(b"LUCAM-RECORDER" + b"\0" * 200)
        (sun / "sun_x.ser.json").write_text(json.dumps({"DATE-OBS": "2026-11-09T19:41:46", "EXPTIME": 0.004,
                                                        "SITELONG": -68.0}))
        (self.state / "mount-track-zwo-am5.jsonl").write_text("".join(
            json.dumps([1794000000 + 10 * i, -6.0, 90.0, 46.0, 0.0, "W", 1, 0, 0.5]) + "\n" for i in range(13)))
        rep = self.data / "Reports" / "Night"
        rep.mkdir(parents=True)
        (rep / "night_2026-11-21.html").write_text("<p>report</p>")
        sl = self.data / "Sun" / "SunLogs"
        sl.mkdir(parents=True)
        (sl / "sunlog_2026-11-12.html").write_text("<p>sun</p>")
        old = datetime(2026, 11, 22, 9, 0).timestamp()
        os.utime(rep / "night_2026-11-21.html", (old, old))
        os.utime(sl / "sunlog_2026-11-12.html", (old, old))

    def entries(self, day, kinds=None):
        return self.log.day(day, kinds=kinds)["entries"]

    def test_fills_each_source_into_its_own_day(self):
        out = backfill.run(self.log, self.data, self.state, clock=lambda: self.live_t)
        self.assertEqual(out["counts"]["journal"], 1)          # the entry after the live start is left out
        self.assertEqual(out["counts"]["advisor audit"], 3)    # its reads are left out
        self.assertEqual(out["counts"]["autofocus history"], 1)
        self.assertEqual(out["counts"]["file headers"], 3)     # light + SER + the linked Moon frame once; not the survey
        self.assertEqual(out["counts"]["mount track"], 3)      # 13 rows 10 s apart -> one a minute
        self.assertEqual(out["counts"]["reports"], 2)            # Reports/ + Sun/SunLogs
        self.assertFalse(out["errors"])
        j = self.entries("2026-11-17", ["note"])
        self.assertEqual(j[0]["who"], "pier1 chat")
        self.assertEqual(j[0]["details"]["backfill"], "journal")

    def test_frames_keep_their_header_without_the_site(self):
        backfill.run(self.log, self.data, self.state, clock=lambda: self.live_t)
        day = datetime.fromtimestamp(backfill._utc("2026-11-20T02:00:00.5")).date().isoformat()
        f = [e for e in self.entries(day, ["file"]) if e["details"]["file"].endswith("Light_M31_60s_20261119-210000_0001.fit")][0]
        self.assertEqual(f["details"]["header"]["FOCPOS"], 31721)
        self.assertNotIn("SITELAT", f["details"]["header"])
        story = self.log.file_story("Autorun/Light/M 31/Light_M31_60s_20261119-210000_0001.fit")
        self.assertTrue(story["found"])
        sday = datetime.fromtimestamp(backfill._utc("2026-11-09T19:41:46")).date().isoformat()
        s = self.entries(sday, ["file"])[0]
        self.assertNotIn("SITELONG", json.dumps(s))

    def test_no_secrets(self):
        backfill.run(self.log, self.data, self.state, clock=lambda: self.live_t)
        text = "".join(p.read_text() for p in self.log.root.glob("*/*/*.jsonl"))
        self.assertNotIn("sk-secret", text)

    def test_once_then_force_replaces_not_doubles(self):
        a = backfill.run(self.log, self.data, self.state, clock=lambda: self.live_t)
        b = backfill.run(self.log, self.data, self.state, clock=lambda: self.live_t)
        self.assertIn("skipped", b)
        c = backfill.run(self.log, self.data, self.state, force=True, clock=lambda: self.live_t)
        self.assertEqual(c["removed_before"], sum(a["counts"].values()))
        self.assertEqual(c["counts"], a["counts"])
        live = [e for p in self.log.root.glob("*/*/*.jsonl") for e in map(json.loads, p.read_text().splitlines())
                if "backfill" not in (e.get("details") or {})]
        self.assertEqual([e["text"] for e in live], ["first live entry"])

    def test_track_entries_feed_the_replay(self):
        backfill.run(self.log, self.data, self.state, clock=lambda: self.live_t)
        day = datetime.fromtimestamp(1794000000).date().isoformat()
        tr = self.entries(day, ["track"])
        self.assertEqual(tr[0]["details"]["alt"], 46.0)
        self.assertEqual(tr[0]["details"]["pier"], "PIER_WEST")


if __name__ == "__main__":
    unittest.main()
