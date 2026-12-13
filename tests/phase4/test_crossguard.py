"""The crossing guard: a guide-camera streak during a light frame ends it; it is taken again once the object has
passed (the frame only pauses while something transits, then resumes)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
from acave_api.crossguard import CrossingGuard, combine


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = Clock()
        self.stop = False
        self.g = CrossingGuard(Path(self.tmp.name), lambda: 2.3, aborted=lambda: self.stop,
                               clock=self.clock, sleep=self.clock.sleep)
        self.cap = SimpleNamespace(id="c1", index=1, target="M 33", state="exposing")

    def test_a_satellite_during_the_frame_ends_it_and_the_retake_waits_till_it_has_passed(self):
        self.g.before_attempt("cam", self.cap)                      # the frame starts
        self.clock.t += 40
        self.g.event({"kind": "satellite", "label": "satellite not in the catalogue", "speed_deg_s": 0.04})
        why = self.g.guard("cam", self.cap)
        self.assertIn("crossed the guide camera", why)
        self.assertEqual(self.g.guard("cam", self.cap), "")          # acted on once
        start = self.clock.t
        self.g.before_attempt("cam", self.cap)                      # the retake: waits ~ 2 x 2.3 / 0.04 + 10 s
        self.assertAlmostEqual(self.clock.t - start, 2 * 2.3 / 0.04 + 10, delta=2.5)
        self.assertEqual(self.cap.state, "exposing")                # put back after the wait
        self.assertEqual(self.g.status()["log"][-1]["frame"], 1)

    def test_a_frame_well_along_is_kept(self):
        """Keep a frame 60 % or more through (the stack takes the trail out)."""
        cap = SimpleNamespace(id="c2", index=1, target="Cygnus", state="exposing", seconds=300.0)
        self.g.before_attempt("cam", cap)
        self.clock.t += 200                                          # 67 % through
        self.g.event({"kind": "satellite", "label": "satellite not in the catalogue", "speed_deg_s": 0.04})
        self.assertEqual(self.g.guard("cam", cap), "")
        self.assertIn("kept: 67% through", self.g.status()["log"][-1]["done"])
        cap3 = SimpleNamespace(id="c3", index=1, target="Cygnus", state="exposing", seconds=300.0)
        self.g.before_attempt("cam", cap3)
        self.clock.t += 60                                           # 20 % through: ended and retaken
        self.g.event({"kind": "aircraft", "label": "aircraft", "speed_deg_s": 0.5})
        self.assertIn("crossed the guide camera", self.g.guard("cam", cap3))

    def test_a_meteor_is_a_short_wait_and_a_static_streak_is_ignored(self):
        self.g.before_attempt("cam", self.cap)
        self.g.event({"kind": "static", "label": "hot pixel"})
        self.assertEqual(self.g.guard("cam", self.cap), "")
        self.g.event({"kind": "meteor", "label": "meteor: Northern Taurid"})
        self.assertTrue(self.g.guard("cam", self.cap))
        start = self.clock.t
        self.g.before_attempt("cam", self.cap)
        self.assertLessEqual(self.clock.t - start, 16)

    def test_a_crossing_before_the_frame_began_does_not_end_it(self):
        self.g.event({"kind": "satellite", "speed_deg_s": 0.5})
        self.clock.t += 30                                           # long gone (2 x 2.3 / 0.5 + 10 = 19 s)
        self.g.before_attempt("cam", self.cap)
        self.assertEqual(self.g.guard("cam", self.cap), "")

    def test_a_busy_sky_never_stops_the_night(self):
        for _ in range(2):
            self.g.before_attempt("cam", self.cap)
            self.g.event({"kind": "satellite", "speed_deg_s": 1.0})
            self.assertTrue(self.g.guard("cam", self.cap))
        self.g.before_attempt("cam", self.cap)
        self.g.event({"kind": "satellite", "speed_deg_s": 1.0})
        self.assertEqual(self.g.guard("cam", self.cap), "")          # third time: kept for the stack
        self.assertIn("kept", self.g.status()["log"][-1]["done"])

    def test_keep_mode_and_stop(self):
        self.g.update_settings({"mode": "keep"})
        self.g.before_attempt("cam", self.cap)
        self.g.event({"kind": "satellite", "speed_deg_s": 0.04})
        self.assertEqual(self.g.guard("cam", self.cap), "")
        self.g.update_settings({"mode": "retake"})
        self.g.event({"kind": "unknown"})
        self.stop = True                                             # Stop pressed: no waiting
        start = self.clock.t
        self.g.before_attempt("cam", self.cap)
        self.assertEqual(self.clock.t, start)
        again = CrossingGuard(Path(self.tmp.name), lambda: 2.0)
        self.assertEqual(again.settings.mode, "retake")              # kept on disk
        with self.assertRaises(Exception):
            self.g.update_settings({"mode": "pause"})

    def test_combined_with_the_flip_guard(self):
        g = combine(lambda d, c: "", None, lambda d, c: "flip limit")
        self.assertEqual(g("cam", self.cap), "flip limit")



class RowsTests(unittest.TestCase):
    def test_the_list_shows_name_direction_speed_time_and_what_was_done(self):
        from acave_api.crossguard import compass, crossing_rows
        events = [
            {"utc": "2026-11-02T01:37:56Z", "kind": "satellite", "label": "satellite not in the catalogue",
             "speed_deg_s": 0.047, "pa_deg": 243.1, "direction_known": True, "constellation": "Triangulum",
             "file": "2026-11-01/events/event_20261101_203756.jpg"},
            {"utc": "2026-11-02T02:24:31Z", "kind": "meteor", "label": "meteor: Northern Taurid (NTA)",
             "speed_min_deg_s": 0.165, "pa_deg": 279.3, "direction_known": True,
             "shower": {"name": "Northern Taurid"}, "entry": {"heading_az": 294.5}},
            {"utc": "2026-11-02T02:30:00Z", "kind": "static", "label": "hot pixel"},
            {"utc": "2026-11-02T02:31:00Z", "kind": "satellite", "satellite": {"name": "STARLINK-1234", "norad": 4},
             "speed_deg_s": 0.6, "pa_deg": 10, "direction_known": False}]
        log = [{"utc": "2026-11-02T01:37:56Z", "done": "frame ended; taken again in about 108 s"}]
        rows = crossing_rows(events, log)
        self.assertEqual([r["name"] for r in rows], ["STARLINK-1234", "Northern Taurid meteor",
                                                     "satellite not in the catalogue"])   # newest first, no static
        sat = rows[2]
        self.assertEqual((sat["direction"], sat["speed_deg_s"], sat["guard"][:11]), ("WSW", 0.047, "frame ended"))
        self.assertEqual((rows[1]["heading"], rows[1]["speed_at_least"]), ("WNW", True))
        self.assertEqual(rows[0]["direction"], "")                   # direction not known: not guessed
        self.assertEqual(compass(0), "N")
        self.assertEqual(compass(90), "E")
        self.assertEqual(len(crossing_rows(events, log, since=rows[0]["t"])), 1)

    def test_one_row_per_object_with_its_clip_and_video(self):
        from acave_api.crossguard import crossing_rows
        events = [
            {"id": "a", "utc": "2026-11-02T03:54:17Z", "kind": "satellite", "label": "tumbling satellite",
             "speed_deg_s": 0.012, "pa_deg": 270, "direction_known": True, "clip": "d/events/event_a.mp4",
             "video": "d/guide_1.mp4", "video_s": 12.5},
            {"id": "b", "utc": "2026-11-02T03:54:24Z", "kind": "satellite", "continues": "a", "speed_deg_s": 0.013,
             "pa_deg": 268, "direction_known": True}]
        log = [{"utc": "2026-11-02T03:54:17Z", "done": "frame ended"}, {"utc": "2026-11-02T03:54:24Z", "done": "kept"}]
        rows = crossing_rows(events, log)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["sightings"], r["speed_deg_s"], r["guard"]), (2, 0.013, "frame ended; kept"))
        self.assertEqual((r["clip"], r["video"], r["video_s"]), ("d/events/event_a.mp4", "d/guide_1.mp4", 12.5))

    def test_how_sure_each_label_is(self):
        from acave_api.crossguard import certainty, crossing_rows
        self.assertEqual(certainty({"kind": "satellite", "satellite": {"name": "STARLINK-1"}}), "identified")
        self.assertEqual(certainty({"kind": "aircraft", "aircraft": {"callsign": "DAL12"}}), "identified")
        self.assertEqual(certainty({"kind": "satellite", "speed_deg_s": 0.06}), "probable")
        self.assertEqual(certainty({"kind": "aircraft", "speed_min_deg_s": 0.2}), "guess")
        self.assertEqual(certainty({"kind": "meteor?", "label": "meteor, or a satellite (one frame only)"}), "guess")
        self.assertEqual(certainty({"kind": "uap"}), "unexplained")
        rows = crossing_rows([
            {"id": "a", "utc": "2026-11-02T04:00:00Z", "kind": "satellite", "speed_deg_s": 0.1},
            {"id": "b", "utc": "2026-11-02T04:00:05Z", "kind": "uap", "continues": "a", "label": "UAP: turned 90 deg"}], [])
        self.assertEqual((len(rows), rows[0]["kind"], rows[0]["certainty"]), (1, "uap", "unexplained"))


if __name__ == "__main__":
    unittest.main()
