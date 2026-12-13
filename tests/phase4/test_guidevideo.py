"""Guide camera recording: the time-lapse files, and things moving through the field (meteors, satellites)."""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from acave_api.guidevideo import GuideRecorder, background, find_faint_streak, find_streak
from acave_devices.errors import ConfigError
from PIL import Image

H, W = 480, 640   # a guide view frame (ASI120MM-S at 960 px wide would be 960 x 720)


def sky(seed: int, shift=(0, 0), streak=None, noise=6.0) -> np.ndarray:
    """A stretched guide frame: 40 fixed stars, sky noise, maybe a straight streak (x0, y0, x1, y1)."""
    rng, srng = np.random.default_rng(seed), np.random.default_rng(7)
    img = 30 + rng.normal(0, noise, (H, W))
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(40):
        x, y, f = srng.uniform(10, W - 10) + shift[0], srng.uniform(10, H - 10) + shift[1], srng.uniform(60, 200)
        img += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
    if streak:
        x0, y0, x1, y1 = streak
        for t in np.linspace(0, 1, 400):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            img[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2] += 70
    return np.clip(img, 0, 255)


def half(a: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(np.uint8)).reduce(2), dtype=np.float32)


class Streaks(unittest.TestCase):
    def test_a_meteor_is_found(self):
        ev = find_streak(half(sky(1)), half(sky(2, streak=(100, 80, 420, 300))))
        self.assertIsNotNone(ev)
        self.assertAlmostEqual(ev["x"] * 2, 260, delta=12)
        self.assertAlmostEqual(ev["y"] * 2, 190, delta=12)
        self.assertGreater(ev["length"] * 2, 300)
        self.assertAlmostEqual(ev["angle"], 34.5, delta=3)   # atan(220/320)

    def test_noise_twinkle_and_guiding_are_not(self):
        self.assertIsNone(find_streak(half(sky(1)), half(sky(2))))                     # noise only
        self.assertIsNone(find_streak(half(sky(1)), half(sky(2, shift=(1.2, -0.8)))))  # a guide correction
        cur = sky(3)
        cur[200:203, 300:303] += 200                                                    # a cosmic ray
        self.assertIsNone(find_streak(half(sky(1)), half(cur)))
        self.assertIsNone(find_streak(half(sky(1)), half(sky(2) + 60)))                 # the whole field (cloud)
        self.assertIsNone(find_streak(half(sky(1)), half(sky(2, shift=(25, 10)))))     # a slew
        self.assertIsNone(find_streak(half(sky(1))[:100], half(sky(2))))                # size changed


def faint_line(a, amp, x0, y0, x1, y1, width=1.2):
    """A trail ``amp`` grey levels bright: at 6, about the sky noise per pixel."""
    yy, xx = np.mgrid[0:H, 0:W]
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    dist = np.abs((xx - x0) * dy - (yy - y0) * dx) / L
    t = ((xx - x0) * dx + (yy - y0) * dy) / L ** 2
    return np.clip(a + amp * np.exp(-dist ** 2 / (2 * width ** 2)) * ((t >= 0) & (t <= 1)), 0, 255)


class FaintStreaks(unittest.TestCase):
    """A background from several frames (McGarvey et al. 2011) and a line search (Suk & Simberova
    2026) find trails the pixel-by-pixel finder misses."""

    def setUp(self):
        self.bg = background([half(sky(s)) for s in range(10, 15)])

    def test_a_trail_at_the_noise_level_is_found_whole(self):
        cur = half(faint_line(sky(99), 6, 100, 80, 420, 300))
        self.assertIsNone(find_streak(self.bg, cur))                       # too faint pixel by pixel
        ev = find_faint_streak(self.bg, cur, 12.5)
        self.assertIsNotNone(ev)
        self.assertTrue(ev["faint"])
        ends = sorted([(ev["x0"] * 2, ev["y0"] * 2), (ev["x1"] * 2, ev["y1"] * 2)])
        self.assertAlmostEqual(ends[0][0], 100, delta=15)
        self.assertAlmostEqual(ends[1][0], 420, delta=20)
        self.assertAlmostEqual(ev["angle"], 34.5, delta=3)

    def test_noise_and_guide_corrections_make_no_lines(self):
        for s in range(40):
            r = np.random.default_rng(s)
            cur = half(sky(100 + s, shift=(r.uniform(-1.5, 1.5), r.uniform(-1.5, 1.5))))
            self.assertIsNone(find_streak(self.bg, cur), s)
            self.assertIsNone(find_faint_streak(self.bg, cur, 12.5), s)

    def test_row_and_column_banding_make_no_meteors(self):
        """Most recorded "meteors" (18 of 21 once) were a camera row or column a touch brighter than the frames
        before, adding up along itself: exactly horizontal or vertical lines with nothing in the sky."""
        for s in range(10):
            cur = half(sky(200 + s))
            cur[60 + 17 * s, :] += 3.0           # one row brighter by half the noise, all the way across
            self.assertIsNone(find_faint_streak(self.bg, cur, 12.5), f"row {s}")
            cur = half(sky(300 + s))
            cur[:, 50 + 23 * s] += 3.0           # a column
            self.assertIsNone(find_faint_streak(self.bg, cur, 12.5), f"column {s}")
            cur = half(sky(400 + s)) + np.linspace(-2, 2, H // 2)[:, None]   # a gradient of row levels
            self.assertIsNone(find_faint_streak(self.bg, cur, 12.5), f"gradient {s}")
        # a real faint trail lying along a row is still found (it brightens a small part of the row)
        cur = half(faint_line(sky(500), 8, 150, 200, 330, 201))
        self.assertIsNotNone(find_faint_streak(self.bg, cur, 12.5))

    def test_the_moon_in_the_field_stops_the_faint_search(self):
        """The Moon's shifting edge must not give "meteors"."""
        yy, xx = np.mgrid[0:H // 2, 0:W // 2]
        moon = ((xx - 140) ** 2 + (yy - 120) ** 2 < 60 ** 2).astype(np.float32) * 225
        bg = background([np.clip(half(sky(s)) + moon, 0, 255) for s in range(10, 15)])
        moved = ((xx - 141.5) ** 2 + (yy - 120) ** 2 < 60 ** 2).astype(np.float32) * 225
        self.assertIsNone(find_faint_streak(bg, np.clip(half(sky(99)) + moved, 0, 255), 12.5))

    def test_something_in_one_background_frame_is_left_out(self):
        frames = [half(sky(s)) for s in range(10, 14)] + [half(sky(14, streak=(60, 400, 560, 90)))]
        self.assertIsNotNone(find_streak(background(frames), half(sky(20, streak=(60, 400, 560, 90)))))


class FakeEncoder:
    def __init__(self, path):
        self.path, self.frames = Path(path), []
        self.path.write_bytes(b"")

    def write(self, jpeg):
        self.frames.append(jpeg)
        with open(self.path, "ab") as f:
            f.write(jpeg)

    def close(self):
        return ""


class Recorder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.data, self.state = t / "data", t / "state"
        self.data.mkdir()
        self.state.mkdir()
        self.now = 1_792_900_000.0
        self.r = GuideRecorder(self.data, self.state, ffmpeg="ffmpeg", clock=lambda: self.now)
        self.encoders = []

        def enc(path, fps):
            e = FakeEncoder(path)
            e.fps = fps
            self.encoders.append(e)
            return e
        self.r._encoder = enc  # noqa: SLF001

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_tracked_satellite_goes_in_the_crossings_list(self):
        """The ISS caught by the satellite tracker must be in the crossings list."""
        from acave_api.crossguard import crossing_rows
        pic, clip = b"\xff\xd8 a jpeg", b"an mp4"
        e = self.r.add_catch("ISS (ZARYA)", self.now, "25544", 0.262, 120.0, pic, clip)
        self.assertEqual((self.data / "GuideVideo" / e["file"]).read_bytes() if (self.data / "GuideVideo" / e["file"]).exists()
                         else (self.r.dir / e["file"]).read_bytes(), pic)
        self.assertEqual((self.r.dir / e["clip"]).read_bytes(), clip)
        rows = crossing_rows(self.r.index["events"], [])
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["name"], r["norad"], r["kind"], r["certainty"], r["direction"]), ("ISS (ZARYA)", "25544",
                                                                                            "satellite", "identified", "ESE"))
        self.assertEqual((r["speed_deg_s"], r["clip"]), (0.262, e["clip"]))
        again = GuideRecorder(self.data, self.state)
        self.assertEqual(len([x for x in again.index["events"] if x.get("tracked")]), 1)   # kept on disk
        self.r.status()   # a catch has no "video": the status must not crash (KeyError), nor the panel with it

    def jpeg(self, a) -> Path:
        p = self.state / "guide_camera.jpg"
        Image.fromarray(a.astype(np.uint8)).save(p, "JPEG", quality=92)
        return p

    def feed(self, frames, step=2.0, info=None):
        for a in frames:
            self.r.process(self.jpeg(a).read_bytes(), self.now, info or {"state": "Guiding"})
            self.now += step

    def test_records_stamps_and_finds_the_meteor(self):
        frames = [sky(k) for k in range(5)] + [sky(5, streak=(60, 400, 560, 90))] + [sky(k) for k in range(6, 9)]
        self.feed(frames)
        st = self.r.status()
        self.assertEqual(st["state"], "recording")
        self.assertEqual(st["current"]["frames"], 9)
        self.assertEqual(len(self.encoders), 1)
        first = np.asarray(Image.open(io.BytesIO(self.encoders[0].frames[0])).convert("L"))
        self.assertGreater(first[:16, :200].std(), 20)                # the date/time stamp is drawn
        self.assertEqual(len(st["events"]), 1)                        # the streak, and only that
        e = st["events"][0]
        self.assertEqual(e["video"], st["current"]["path"])
        self.assertAlmostEqual(e["video_s"], 0.5)                     # frame 6 at 10 fps
        self.assertAlmostEqual(e["x"], 310, delta=15)
        self.assertTrue(self.r.path_of(e["file"]).exists())
        self.assertEqual(self.r.brief()["events"], 1)

    def test_no_events_while_guiding_is_in_trouble(self):
        """A cloud faded the guide star and it jumped about; the watch must not log "meteors"."""
        frames = [sky(k) for k in range(5)] + [sky(5, streak=(60, 400, 560, 90))] + [sky(k) for k in range(6, 9)]
        self.feed(frames, info={"state": "Guiding", "trouble": "the guide star faded (SNR 14, was 140): cloud?"})
        self.assertEqual(self.r.status()["events"], [])

    def test_a_track_from_the_guide_star_is_not_an_event(self):
        """A false "meteor" and "aircraft" both began on the guide star (it jumped under failed guiding)."""
        frames = [sky(k) for k in range(5)] + [sky(5, streak=(60, 400, 560, 90))] + [sky(k) for k in range(6, 9)]
        self.feed(frames, info={"state": "Guiding", "star_xy": [120.0, 800.0], "src_width": 1280})   # (60, 400) here
        self.assertEqual(self.r.status()["events"], [])
        self.feed(frames, info={"state": "Guiding", "star_xy": [900.0, 200.0], "src_width": 1280})   # star elsewhere
        self.assertEqual(len(self.r.status()["events"]), 1)

    def test_streaks_are_classified_and_a_continuation_relabels_the_first(self):
        class Fake:
            def __init__(self):
                self.calls, self.last = [], None

            def classify(self, ev, info, size, pointing, t):
                self.calls.append((ev, info, size, pointing))
                if len(self.calls) == 1:
                    return {"kind": "meteor", "label": "meteor: Orionids (ORI)", "shower": {"code": "ORI"},
                            "speed_min_deg_s": 0.2}
                return {"kind": "satellite", "label": "satellite not in the catalogue", "speed_deg_s": 0.4,
                        "update": {"id": self.last, "kind": "satellite", "label": "satellite not in the catalogue"}}

            def remember_id(self, eid):
                self.last = eid
        self.r.classifier, self.r.pointing = Fake(), lambda: {"ra_hours": 5.7, "dec_deg": -2.4}
        self.feed([sky(1), sky(2, streak=(60, 400, 300, 250)), sky(3, streak=(340, 225, 600, 62)), sky(4)],
                  info={"state": "Guiding", "exposure_ms": 2000})
        ev = self.r.status()["events"]                        # newest first
        self.assertEqual([e["kind"] for e in ev], ["satellite", "satellite"])
        self.assertEqual(ev[0]["continues"], ev[1]["id"])
        self.assertEqual(ev[1]["continued_by"], ev[0]["id"])
        self.assertNotIn("shower", ev[1])                     # a satellite is not "from the Orionids"
        self.assertNotIn("speed_min_deg_s", ev[1])
        # the pictures say what they were, and so does a .json beside each
        first = self.r.path_of(ev[1]["file"])
        with Image.open(first) as im:
            exif, im_size = im.getexif(), im.size
        self.assertTrue(exif[0x010E].startswith("satellite not in the catalogue"), exif[0x010E])   # relabelled
        self.assertEqual(exif[0x0131], "AstroCave guide camera")
        side = json.loads(first.with_suffix(".json").read_text())
        self.assertEqual(side["kind"], "satellite")
        self.assertTrue(side["summary"].startswith("satellite"))
        self.assertEqual(im_size, (W, H))                                 # still a whole picture
        lines = self.r.events_between(self.now - 100, self.now)
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(x) <= 68 and "satellite" in x for x in lines), lines)
        self.assertEqual(self.r.events_between(self.now + 10, self.now + 20), [])
        self.r.delete(ev[1]["file"])
        self.assertFalse(first.with_suffix(".json").exists())             # the sidecar goes with its picture
        e0, info, size, point = self.r.classifier.calls[0]
        self.assertEqual(size, (W, H))
        self.assertAlmostEqual(min(e0["x0"], e0["x1"]), 60, delta=12)    # full-size JPEG pixels
        self.assertEqual(point["ra_hours"], 5.7)

    def test_reclassify_old_events(self):
        """Events kept before 0.13.80 had only centre, length and angle: worked out again from those."""
        from acave_api.transients import TransientClassifier
        self.r.index["events"] = [
            {"utc": "2026-10-25T09:58:35Z", "x": 300, "y": 300, "length_px": 150, "angle_deg": 0.0,
             "file": "x/events/event_a.jpg", "video": "x/v.mp4", "kind": "unknown"},   # no id: kept before ids
            {"id": "b", "utc": "2026-10-25T09:58:37Z", "x": 480, "y": 300, "length_px": 150, "angle_deg": 0.0,
             "file": "x/events/b.jpg", "video": "x/v.mp4", "kind": "unknown"}]
        self.r.classifier = TransientClassifier(None, lambda: (46.0, -68.0))
        info = {"exposure_ms": 2000, "pixel_scale": 3.87, "src_width": 1280, "cal": {"xAngle": 0.0, "yAngle": 90.0}}
        out = self.r.reclassify(info, {"ra_hours": 5.7055, "dec_deg": -2.446})
        self.assertEqual(out["events"], 2)
        a, b = self.r.index["events"]
        self.assertEqual((a["kind"], b["kind"]), ("satellite", "satellite"))   # one object over two frames
        self.assertEqual(b["continues"], "a")
        self.assertAlmostEqual(b["pa_deg"], 90, delta=3)
        self.assertAlmostEqual(b["speed_deg_s"], 180 * 2 * 3.87 / 3600 / 2, delta=0.01)
        self.assertEqual(a["pointing"]["ra_hours"], 5.7055)

    def test_a_streaks_picture_is_plate_solved_and_the_solve_reused_while_pointing_stays(self):
        """PHD2's calibration angles can give a mirrored map; the picture's own solve is used instead."""
        from acave_api.transients import TransientClassifier
        calls = []

        def solver(path, ra, dec, radius, fov):
            calls.append((Path(path).suffix, ra, dec, radius, round(fov, 3)))
            self.assertTrue(Path(path).is_file())
            return {"solved": True, "ra_deg": 85.5, "dec_deg": -2.4, "cd": [2.06e-3, 0.0, 0.0, 2.06e-3]}
        self.r.solver = solver
        self.r.classifier = TransientClassifier(None, lambda: (46.0, -68.0))
        self.r.pointing = lambda: {"ra_hours": 5.7, "dec_deg": -2.4}
        info = {"state": "Guiding", "exposure_ms": 2000, "pixel_scale": 3.87, "src_width": 1280,
                "cal": {"xAngle": 0.0, "yAngle": 90.0}}
        self.feed([sky(k) for k in range(4)] + [sky(4, streak=(60, 400, 560, 90))] + [sky(k) for k in range(5, 9)]
                  + [sky(9, streak=(100, 60, 500, 420))] + [sky(10)], info=info)
        ev = self.r.status()["events"]
        self.assertEqual(len(ev), 2)
        self.assertEqual(len(calls), 1, calls)                       # the second streak used the same solve
        self.assertEqual(calls[0][0], ".jpg")
        self.assertAlmostEqual(calls[0][1], 85.5)                    # the mount's position as the hint
        self.assertAlmostEqual(calls[0][4], 480 * 2 * 3.87 / 3600, places=3)   # the picture's height
        self.assertTrue(all(e["geom"]["wcs"]["cd"][0] == 2.06e-3 for e in ev))
        self.assertTrue(all(e.get("sky_map") == "plate solve" for e in ev), [e.get("sky_map") for e in ev])
        self.assertFalse((self.r.dir / ".solve.jpg").exists())       # the copy it solved is gone

    def test_a_failed_solve_falls_back_to_phd2(self):
        from acave_api.transients import TransientClassifier

        def solver(*_a):
            raise RuntimeError("too few stars")
        self.r.solver = solver
        self.r.classifier = TransientClassifier(None, lambda: (46.0, -68.0))
        self.r.pointing = lambda: {"ra_hours": 5.7, "dec_deg": -2.4}
        info = {"state": "Guiding", "exposure_ms": 2000, "pixel_scale": 3.87, "src_width": 1280,
                "cal": {"xAngle": 0.0, "yAngle": 90.0}}
        self.feed([sky(k) for k in range(4)] + [sky(4, streak=(60, 400, 560, 90))] + [sky(5)], info=info)
        e = self.r.status()["events"][0]
        self.assertNotIn("wcs", e["geom"])
        self.assertEqual(e["sky_map"], "PHD2 calibration")

    def test_reclassify_solves_the_kept_pictures(self):
        from acave_api.transients import TransientClassifier
        pic = self.r.dir / "x" / "events" / "event_c.jpg"
        pic.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(sky(1).astype(np.uint8)).save(pic, "JPEG")
        self.r.index["events"] = [{"id": "c", "utc": "2026-11-19T22:10:53Z", "file": "x/events/event_c.jpg",
                                   "video": "x/v.mp4", "kind": "satellite", "x": 300, "y": 200, "length_px": 100,
                                   "angle_deg": 30.0, "size": [W, H], "pointing": {"ra_hours": 0.737, "dec_deg": 41.4},
                                   "geom": {"exposure_ms": 2000, "pixel_scale": 3.87, "src_width": 1280,
                                            "cal": {"xAngle": 153.4, "yAngle": 57.4}}}]
        seen = []
        self.r.solver = lambda path, *a: (seen.append(Path(path).name),
                                          {"solved": True, "ra_deg": 10.47, "dec_deg": 41.28, "cd": [2e-3, 0, 0, -2e-3]})[1]
        self.r.classifier = TransientClassifier(None, lambda: (46.0, -68.0))
        self.r.reclassify()
        e = self.r.index["events"][0]
        self.assertEqual(seen, ["event_c.jpg"])
        self.assertIn("wcs", e["geom"])
        self.assertEqual(e["sky_map"], "plate solve")
        self.r.reclassify()                                          # solved once: kept with the event
        self.assertEqual(seen, ["event_c.jpg"])

    def test_settling_or_slewing_frames_are_not_compared(self):
        self.feed([sky(1)])
        self.feed([sky(2, streak=(60, 400, 560, 90))], info={"state": "Guiding", "settling": True})
        self.r.busy = lambda: True
        self.feed([sky(3, streak=(60, 90, 560, 400))])
        self.assertEqual(self.r.status()["events"], [])

    def test_frames_around_a_slew_are_not_compared(self):
        """The slewing flag can lag: a jump in where the mount points also counts (and the frames after it)."""
        pos = {"ra_hours": 5.7053, "dec_deg": -2.516}
        self.r.pointing = lambda: dict(pos)
        self.feed([sky(1)], info={"state": "Guiding", "exposure_ms": 2000})
        pos.update(ra_hours=0.5, dec_deg=89.9)                       # it went home in between
        self.feed([sky(2, streak=(60, 400, 560, 90))], info={"state": "Guiding", "exposure_ms": 2000})
        self.feed([sky(3, streak=(60, 90, 560, 400))], info={"state": "Guiding", "exposure_ms": 2000})
        self.assertEqual(self.r.status()["events"], [])
        self.feed([sky(k) for k in range(4, 8)], info={"state": "Guiding", "exposure_ms": 2000})   # still again
        self.feed([sky(8, streak=(60, 400, 560, 90))], info={"state": "Guiding", "exposure_ms": 2000})
        self.assertEqual(len(self.r.status()["events"]), 1)

    def test_parked_or_not_tracking_finds_nothing(self):
        self.r.on_sky = lambda: False                                # roof closed, mount parked
        self.feed([sky(1), sky(2, streak=(60, 400, 560, 90))])
        self.assertEqual(self.r.status()["events"], [])
        self.assertEqual(self.r.status()["current"]["frames"], 2)    # still recorded

    def test_nothing_is_recorded_while_parked(self):
        self.r.parked = lambda: True
        self.assertFalse(self.r.wants_frames())             # PHD2 is not asked for frames for it either
        self.r.add_frame(self.jpeg(sky(1)), {"state": "Looping"})
        self.assertEqual(len(self.r._q), 0)                  # noqa: SLF001
        self.assertEqual(self.r.status()["state"], "parked")

    def test_new_file_each_hour_and_after_a_gap(self):
        self.feed([sky(k) for k in range(9)], step=500)  # every 500 s: 0 ... 4000 s, a new file past the hour
        self.now += 3600                                 # PHD2 stopped for an hour
        self.feed([sky(9)])
        self.assertEqual(len(self.encoders), 3)
        recs = self.r.status()["recordings"]
        self.assertEqual(len(recs), 3)
        self.assertEqual(sum(1 for r in recs if r["recording"]), 1)
        self.assertEqual(sorted(r["frames"] for r in recs), [1, 1, 8])

    def test_old_recordings_go_first(self):
        old = self.data / "GuideVideo" / "2026-10-01" / "guide_20261001_220000.mp4"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"x" * 1000)
        os.utime(old, (self.now - 20 * 86400, self.now - 20 * 86400))
        mid = self.data / "GuideVideo" / "2026-10-20" / "guide_20261020_220000.mp4"
        mid.parent.mkdir(parents=True)
        mid.write_bytes(b"x" * 1000)
        os.utime(mid, (self.now - 5 * 86400, self.now - 5 * 86400))
        self.feed([sky(1)])                              # opening a file cleans up
        self.assertFalse(old.exists())                   # past 14 days
        self.assertFalse(old.parent.exists())
        self.assertTrue(mid.exists())

    def test_files_only_from_the_folder(self):
        self.feed([sky(1)])
        rel = self.r.status()["recordings"][0]["path"]
        for bad in ("../state/guide-video.json", "/etc/passwd", "x.mp4"):
            with self.assertRaises(ConfigError):
                self.r.path_of(bad)
        with self.assertRaises(ConfigError):
            self.r.delete(rel)                           # being recorded
        self.r._close()  # noqa: SLF001
        self.r.delete(rel)
        self.assertEqual(self.r.status()["recordings"], [])

    def test_save_the_last_minutes(self):
        """The last 3 minutes of the guide scope as a video."""
        with self.assertRaises(ConfigError):
            self.r.clip(3)                                   # nothing yet
        five = [sky(k) for k in range(5)]                    # built once: a small PC needs minutes for 600
        self.feed([five[k % 5] for k in range(300)], step=2.0)   # 10 minutes of guiding
        out = self.r.clip(3)
        self.assertEqual(out["frames"], 90)                  # 3 min of 2 s frames
        self.assertTrue(out["path"].startswith("Clips/clip_"))
        clip_enc = self.encoders[-1]
        self.assertEqual(len(clip_enc.frames), 90)
        self.assertEqual(clip_enc.frames[-1], self.encoders[0].frames[-1])   # ends with the newest frame
        st = self.r.status()
        self.assertEqual([c["path"] for c in st["clips"]], [out["path"]])
        self.assertTrue(all("Clips/" not in r["path"] for r in st["recordings"]))
        self.assertEqual(st["recent"]["frames"], 300)
        self.feed([five[k % 5] for k in range(300)], step=2.0)   # 10 more minutes: only the last 15 kept
        self.assertEqual(self.r.status()["recent"]["frames"], 451)
        self.assertEqual(self.r.clip(15)["frames"], 450)    # the clock is 2 s past the newest
        for bad in (0, 16):
            with self.assertRaises(ConfigError):
                self.r.clip(bad)

    def test_settings(self):
        with self.assertRaises(ConfigError):
            self.r.update_settings({"fps": 0})
        with self.assertRaises(ConfigError):
            self.r.update_settings({"nope": 1})
        self.r.update_settings({"enabled": False})
        self.assertFalse(self.r.wants_frames())
        self.assertEqual(self.r.status()["state"], "off")
        self.assertFalse(GuideRecorder(self.data, self.state).settings.enabled)   # kept on disk
        self.r.add_frame(self.jpeg(sky(1)))
        self.assertEqual([q for q in self.r._q if q[0]], [])  # noqa: SLF001 - off: no frame queued

    def test_no_ffmpeg(self):
        r = GuideRecorder(self.data, self.state, ffmpeg="")
        r.ffmpeg = ""
        self.assertFalse(r.wants_frames())
        self.assertIn("ffmpeg", r.status()["error"])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg not installed")
class RealFfmpeg(unittest.TestCase):
    def test_a_playable_mp4_even_before_it_is_closed(self):
        with tempfile.TemporaryDirectory() as d:
            data, state = Path(d) / "data", Path(d) / "state"
            data.mkdir()
            state.mkdir()
            frames = [Image.fromarray(sky(k).astype(np.uint8)) for k in range(10)]   # built first: a slow PC
            r = GuideRecorder(data, state).start()                                   # must feed within a minute
            clip = None
            try:
                p = state / "f.jpg"
                for k in range(120):
                    frames[k % 10].save(p, "JPEG")
                    r.add_frame(p, {"state": "Guiding"})
                    time.sleep(0.02)
                    for _ in range(100):      # a camera's pace: never more than the queue holds (e.g. ~24 frames/s)
                        if len(r._q) < 10:    # noqa: SLF001
                            break
                        time.sleep(0.01)
                for _ in range(200):
                    cur = r.brief()["current"]
                    if cur and cur["frames"] == 120:
                        break
                    time.sleep(0.05)
                rel = r.status()["current"]["path"]
                f = r.dir / rel
                for _ in range(100):
                    if f.exists() and f.stat().st_size > 1000:
                        break
                    time.sleep(0.1)
                time.sleep(0.5)
                # still being written: the fragments so far play
                probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                        "-show_entries", "stream=codec_name,width,height,nb_read_frames",
                                        "-of", "csv=p=0", str(f)], capture_output=True, text=True, timeout=60)
                self.assertTrue(probe.stdout.startswith("h264,640,480"), probe.stdout + probe.stderr)
                # one 5 s fragment (50 frames); ffmpeg 6.1 (Ubuntu 24.04) may hold its newest frame back until the next one
                self.assertGreaterEqual(int(probe.stdout.strip().split(",")[-1]), 45)
                clip = r.clip(1, fps=5)
            finally:
                r.stop()
            probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                    "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(f)],
                                   capture_output=True, text=True, timeout=60)
            self.assertEqual(probe.stdout.strip(), "120")
            self.assertLess(f.stat().st_size, 120 * 40_000)       # compact: well under the JPEGs' size
            self.assertEqual(r.status()["recordings"][0]["frames"], 120)
            probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                    "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0",
                                    str(r.dir / clip["path"])], capture_output=True, text=True, timeout=60)
            self.assertEqual(probe.stdout.strip(), "120")           # all fed within the last minute


if __name__ == "__main__":
    unittest.main()
