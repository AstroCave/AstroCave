"""AAVSO solar report drafts (acave_api/sunreport.py): a synthetic Sun with known spots, written as a
real SER file, through stacking, counting, grouping, zones and AAVSO's CSV rules."""
import json
import struct
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from acave_api import sunreport as sr

W = H = 800
CX = CY = 400.0
R = 300.0
# spots (x, y, depth): a 3-spot group north-west, a lone spot near the centre, a 2-spot group south-east
SPOTS = [(560, 230, 0.55), (572, 238, 0.6), (566, 222, 0.65),
         (410, 395, 0.5),
         (250, 560, 0.6), (258, 566, 0.6)]


def sun(seed=0, blur=0.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((H, W)).astype(np.float32)
    rho = np.hypot(xx - CX, yy - CY) / R
    mu = np.sqrt(np.clip(1 - rho ** 2, 0, 1))
    img = np.where(rho < 1, 3000.0 * (0.4 + 0.6 * mu), 30.0)
    for x, y, depth in SPOTS:
        img *= 1 - depth * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.2 ** 2))
    img += rng.normal(0, 8 + blur * 20, img.shape)
    return np.clip(img, 0, 65535).astype(np.uint16)


def write_ser(path: Path, frames: list[np.ndarray], t0: datetime):
    head = bytearray(178)
    head[:14] = b"LUCAM-RECORDER"
    struct.pack_into("<7i", head, 14, 0, 0, 0, W, H, 16, len(frames))      # mono, 16 bit
    ticks = int((t0 - datetime(1, 1, 1, tzinfo=timezone.utc)) / timedelta(microseconds=1)) * 10
    struct.pack_into("<q", head, 170, ticks)
    with open(path, "wb") as f:
        f.write(head)
        for fr in frames:
            f.write(fr.astype("<u2").tobytes())


class Counting(unittest.TestCase):
    def test_spots_groups_and_suggested_zones(self):
        res = sr.count(sun().astype(np.float32), north_deg=0.0, b0=0.0)
        self.assertAlmostEqual(res["disk"]["r"], R, delta=3)
        groups = res["groups"]
        self.assertEqual(len(groups), 3)
        self.assertEqual(sum(g["detected_spots"] for g in groups), 6)
        self.assertTrue(all(g["spots"] is None for g in groups))   # the observer's own count, at first empty
        by_spots = {g["detected_spots"]: g for g in groups}
        self.assertEqual(by_spots[3]["zone"], "N")      # up = solar north here
        self.assertEqual(by_spots[1]["zone"], "C")      # within half the radius of the centre
        self.assertEqual(by_spots[2]["zone"], "S")
        self.assertTrue(by_spots[3]["position"].startswith("N"))
        self.assertIn("W", by_spots[3]["position"])     # right = west when north is up

    def test_north_turned_moves_the_hemispheres(self):
        res = sr.count(sun().astype(np.float32), north_deg=180.0, b0=0.0)   # solar north points down
        by_spots = {g["detected_spots"]: g for g in res["groups"]}
        self.assertEqual(by_spots[3]["zone"], "S")
        self.assertEqual(by_spots[2]["zone"], "N")


class Csv(unittest.TestCase):
    def draft(self, **kw):
        d = {"time_utc": "2026-11-06 14:35:00", "seeing": "G", "visual": True, "groups": [
            {"n": 1, "spots": 1, "zone": "N", "kept": True}, {"n": 2, "spots": 1, "zone": "C", "kept": True},
            {"n": 3, "spots": 7, "zone": "C", "kept": True}, {"n": 4, "spots": 1, "zone": "S", "kept": True},
            {"n": 5, "spots": 3, "zone": "S", "kept": False}]}
        d.update(kw)
        return d

    def test_the_row_follows_aavso_rules(self):
        self.assertEqual(sr.csv_row(self.draft()), ["2026-11-06 14:35:00", 4, 10, 1, 1, 2, 8, 1, 1, "G"])
        text = sr.to_csv([self.draft()])
        self.assertEqual(text.splitlines()[0], "time_utc,groups,sunspots,ng,ns,cg,cs,sg,ss,seeing")

    def test_only_eyepiece_counts_are_accepted(self):
        # AAVSO's sunspot number is counted by eye; a count read off a picture is refused
        with self.assertRaisesRegex(ValueError, "eyepiece"):
            sr.csv_row(self.draft(visual=False))
        empty = self.draft(); empty["groups"][1]["spots"] = None
        with self.assertRaisesRegex(ValueError, "group 2: type the spots"):
            sr.csv_row(empty)

    def test_seeing_zone_and_future_are_refused(self):
        with self.assertRaisesRegex(ValueError, "seeing"):
            sr.csv_row(self.draft(seeing=""))
        bad = self.draft(); bad["groups"][0]["zone"] = "X"
        with self.assertRaisesRegex(ValueError, "zone"):
            sr.csv_row(bad)
        with self.assertRaisesRegex(ValueError, "future"):
            sr.csv_row(self.draft(time_utc="2099-01-01 00:00:00"))


class Service(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        day = self.tmp / "data" / "Sun" / "2026-11-06"
        day.mkdir(parents=True)
        self.ser = day / "sun_2026-11-06@14-34-54.ser"
        t0 = datetime(2026, 11, 6, 14, 34, 54, tzinfo=timezone.utc)
        frames = [sun(seed=i, blur=(i % 5) / 4) for i in range(25)]
        write_ser(self.ser, frames, t0)
        (day / (self.ser.name + ".orientation.json")).write_text(json.dumps(
            {"solar_north_deg": 0.0, "mirrored": False, "rotate_deg": 0.0, "utc": "2026-11-06T14:35:30Z"}))
        self.s = sr.SunReports(self.tmp / "data", self.tmp / "state")

    def make(self):
        self.s.start("Sun/2026-11-06/sun_2026-11-06@14-34-54.ser")
        for _ in range(200):
            if self.s.job.state != "working":
                break
            time.sleep(0.05)
        self.assertEqual(self.s.job.state, "done", self.s.job.error)
        return self.s.draft(self.ser.stem)

    def test_a_draft_from_a_recording(self):
        d = self.make()
        self.assertEqual(d["time_utc"], "2026-11-06 14:34:54")          # the SER header's start time
        self.assertEqual(len(d["groups"]), 3)
        self.assertEqual(d["image"], {"w": W, "h": H})
        self.assertFalse(d["confirmed"])
        self.assertTrue(self.s.image(self.ser.stem).is_file())
        self.assertTrue(self.s.status()["recordings"][0]["draft"])

    def test_only_confirmed_drafts_go_into_the_csv(self):
        d = self.make()
        with self.assertRaisesRegex(ValueError, "no confirmed drafts"):
            self.s.csv()
        with self.assertRaisesRegex(ValueError, "eyepiece"):
            self.s.save(d["stem"], {"confirmed": True})                 # not without "counted at the eyepiece"
        with self.assertRaisesRegex(ValueError, "type the spots"):
            self.s.save(d["stem"], {"confirmed": True, "visual": True, "seeing": "F"})   # the counts are still empty
        groups = [{"n": g["n"], "spots": g["detected_spots"], "zone": g["zone"], "kept": True} for g in d["groups"]]
        groups.append({"n": 9, "spots": 2, "zone": "S", "kept": True, "position": "near the limb"})   # the observer adds one
        with self.assertRaisesRegex(ValueError, "seeing"):
            self.s.save(d["stem"], {"groups": groups, "visual": True, "seeing": "", "confirmed": True})
        saved = self.s.save(d["stem"], {"groups": groups, "seeing": "F", "visual": True, "confirmed": True})
        self.assertTrue(saved["confirmed"])
        line = self.s.csv().splitlines()[1].split(",")
        self.assertEqual(line[1:3], ["4", "8"])                            # 3 found + 1 added; 6 + 2 spots
        self.assertEqual(line[-1], "F")

    def test_an_eyepiece_count_needs_no_recording(self):
        d = self.s.start_eyepiece("2026-11-09 14:05:00")
        self.assertEqual(d["stem"], "eyepiece_2026-11-09@14-05-00")
        self.assertEqual(self.s.status()["eyepiece"][0]["stem"], d["stem"])
        saved = self.s.save(d["stem"], {"groups": [{"n": 1, "spots": 5, "zone": "N"}, {"n": 2, "spots": 1, "zone": "S"}],
                                        "seeing": "G", "confirmed": True})
        self.assertTrue(saved["confirmed"])
        self.assertEqual(self.s.csv().splitlines()[1], "2026-11-09 14:05:00,2,6,1,5,0,0,1,1,G")
        with self.assertRaisesRegex(ValueError, "future"):
            self.s.start_eyepiece("2099-01-01 00:00:00")

    def test_a_spot_box_is_not_offered_for_a_draft(self):
        box = self.ser.with_name("spot_2026-11-06@14-40-00.ser")
        box.write_bytes(self.ser.read_bytes()[:2000])
        self.assertEqual([r["ser"].split("/")[-1] for r in self.s.recordings()], [self.ser.name])

    def test_paths_outside_the_sun_folder_are_refused(self):
        for bad in ("../state/x.ser", "/etc/passwd", "Sun/../../x.ser", "Autorun/x.ser"):
            with self.assertRaises(ValueError):
                self.s.start(bad)
        with self.assertRaises(ValueError):
            self.s.draft("../x")


if __name__ == "__main__":
    unittest.main()
