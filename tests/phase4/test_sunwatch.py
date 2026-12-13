"""Sun watch: a clear spell held for hold_s starts a session; it stops and parks at the end."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.sunwatch import SunWatch
from acave_devices.errors import ConfigError, DeviceError

T0 = 1_762_790_400.0   # 2026-11-10 16:00 UTC


class Rig:
    def __init__(self, sky):
        self.sky = sky                 # f(t) -> reading
        self.t = T0
        self.calls, self.active, self.alt = [], False, 30.0
        self.centre_result = (True, "done")
        self.parked = None
        self.video_frozen_at = None

    def confirm_solar(self):
        self.active = True
        self.calls.append("confirm")

    def solar_active(self):
        return self.active

    def sun_alt(self):
        return self.alt(self.t) if callable(self.alt) else self.alt

    def goto_sun(self, ignore_horizon=False):
        self.calls.append("goto past the line" if ignore_horizon else "goto")

    def watch_video(self, exposure_ms, fps):
        pass

    def video_frames(self):   # a live video sending 2 frames a second, unless frozen
        if self.video_frozen_at is not None and self.t >= self.video_frozen_at:
            return int(self.video_frozen_at * 2)
        return int(self.t * 2)

    def restart_video(self, exposure_ms, fps):
        self.calls.append("restart video")
        self.video_frozen_at = None

    def reading(self):
        return self.sky(self.t)

    def centre(self):
        self.calls.append("centre")
        self.t += 20
        return self.centre_result(self) if callable(self.centre_result) else self.centre_result

    def record(self, frames, box=None, factor=1.0, kind=None):
        self.calls.append(("box" if box else kind or "disk", frames) + ((factor,) if kind else ()))
        self.t += 25
        return {"state": "done", "file": f"/data/Sun/sun_{int(self.t)}.ser", "written": frames, "fps": 120}

    def spot_box(self):
        return {"x": 100, "y": 200, "size": 384}

    def park(self):
        self.calls.append("park")
        return True, "parked"


def clear(t):
    return {"fresh": True, "brightness": 1.0, "covered": -0.05, "state": "clear", "why": "the Sun is bright"}


def cloudy(t):
    return {"fresh": True, "brightness": 0.3, "covered": 0.4, "state": "cloud", "why": "cloud across 40 % of the disk"}


class Base(unittest.TestCase):
    def make(self, sky, **settings):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.rig = Rig(sky)
        w = SunWatch(Path(self.d.name), self.rig, clock=lambda: self.rig.t, sleep=self.tick)
        if settings:
            w.update_settings(settings)
        self.w = w
        return w

    def tick(self, s):
        self.rig.t += s
        if self.rig.t - T0 > 4 * 3600:
            raise AssertionError("the watch never ended")

    def run_watch(self, end_after_s=3600, **kw):
        self.w.start(True, end_utc=__import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                  __import__("time").gmtime(T0 + end_after_s)), **kw)
        self.w._thread.join(10)   # noqa: SLF001
        self.assertFalse(self.w.running())


class FrozenVideo(Base):
    def test_a_frozen_watching_video_is_restarted(self):
        """The watching video can freeze (still "on", no new frames) after the page's Live/View
        buttons, leaving the watch in clear sunshine with no fresh readings. It restarts the video."""
        def sky(t):   # readings stop being fresh once the video freezes, until it is restarted
            if self.rig.video_frozen_at is not None and t >= self.rig.video_frozen_at:
                return {"fresh": False, "brightness": 1.0, "covered": None, "state": "clear", "why": "the Sun is bright"}
            return clear(t)
        self.make(sky, every_min=10, max_recordings=2)
        self.rig.video_frozen_at = T0 + 5
        self.run_watch()
        self.assertIn("restart video", self.rig.calls)
        self.assertLess(self.rig.calls.index("restart video"), self.rig.calls.index("centre"))
        self.assertEqual(self.w.stopped_why, "2 recordings taken")
        self.assertTrue(any("no new frame" in e["text"] for e in self.w.log))

    def test_a_moving_video_is_left_alone(self):
        self.make(clear, every_min=10, max_recordings=2)
        self.run_watch()
        self.assertNotIn("restart video", self.rig.calls)


class Item51(Base):
    """A false "no new frame for 170 s" after the flip's search held the camera, and a mount
    that stopped tracking 15 minutes before the meridian, hidden by keep-centred."""

    def test_a_gap_while_the_watch_was_elsewhere_is_not_a_stall(self):
        from acave_api import sunwatch as sw
        self.make(clear)
        frames = [100]
        self.rig.video_frames = lambda: frames[0]
        s = self.w.settings
        self.w._check_video(s)                 # noqa: SLF001  baseline
        self.rig.t += 170                      # the camera was lent (a Centre / flip) and nobody checked
        self.w._check_video(s)                 # noqa: SLF001
        self.assertNotIn("restart video", self.rig.calls)
        for _ in range(int(sw.VIDEO_STALL_S / sw.GLANCE_S) + 2):   # still checked every glance: a real stall
            self.rig.t += sw.GLANCE_S
            self.w._check_video(s)             # noqa: SLF001
        self.assertIn("restart video", self.rig.calls)

    def test_a_mount_not_tracking_is_said_and_turned_back_on(self):
        self.make(clear)
        state = {"on": False, "tries": 0}
        self.rig.tracking = lambda: state["on"]

        def track_on():
            state["tries"] += 1
            state["on"] = True
        self.rig.track_on = track_on
        self.rig.sun_ha = lambda: -0.25
        self.w._check_tracking()               # noqa: SLF001
        self.assertEqual(state["tries"], 1)
        texts = [e["text"] for e in self.w.log]
        self.assertTrue(any("stopped tracking (15 min before the Sun crosses the meridian)" in t for t in texts), texts)
        self.assertTrue(any("tracking back on" in t for t in texts))

    def test_a_refusal_is_said_and_not_hammered(self):
        self.make(clear)
        tries = []
        self.rig.tracking = lambda: False

        def track_on():
            tries.append(self.rig.t)
            raise DeviceError("the mount refused to start tracking: it stops itself at its meridian limit")
        self.rig.track_on = track_on
        self.w._check_tracking()               # noqa: SLF001
        self.rig.t += 10
        self.w._check_tracking()               # noqa: SLF001  within a minute: not again
        self.assertEqual(len(tries), 1)
        self.assertTrue(any("meridian flip takes over" in e["text"] for e in self.w.log))
        self.rig.t += 61
        self.w._check_tracking()               # noqa: SLF001
        self.assertEqual(len(tries), 2)

    def test_nothing_said_while_it_says_nothing(self):
        self.make(clear)
        self.rig.tracking = lambda: None       # parked, moving, flipping: not a question
        self.rig.track_on = lambda: self.fail("must not turn tracking on")
        self.w._check_tracking()               # noqa: SLF001
        self.assertFalse(any("tracking" in e["text"] for e in self.w.log))


class Trigger(Base):
    def test_needs_the_words_and_a_high_sun(self):
        w = self.make(clear)
        with self.assertRaises(DeviceError):
            w.start(False)
        self.rig.alt = 5.0
        with self.assertRaises(DeviceError):
            w.start(True)
        self.assertEqual(self.rig.calls, [])

    def test_a_clear_spell_held_starts_a_session_then_waits_every_min(self):
        self.make(clear, every_min=10, max_recordings=2)
        self.run_watch()
        disk = [c for c in self.rig.calls if isinstance(c, tuple)]
        self.assertEqual(disk, [("disk", 300), ("box", 3000)] * 2)
        self.assertEqual(self.rig.calls[:3], ["confirm", "goto", "centre"])
        self.assertEqual(self.rig.calls[-1], "park")                     # Home first, then park
        self.assertEqual(self.w.stopped_why, "2 recordings taken")
        r = self.w.recordings
        self.assertIn("spot_box", r[0])
        gap = (int(r[1]["file"].split("_")[1].split(".")[0]) - int(r[0]["file"].split("_")[1].split(".")[0]))
        self.assertGreaterEqual(gap, 600)                                # every 10 min at most

    def test_a_short_gap_is_not_a_spell(self):
        # bright for 10 s in every minute: never held 15 s
        self.make(lambda t: clear(t) if (t - T0) % 60 < 10 else cloudy(t))
        self.run_watch(end_after_s=600)
        self.assertNotIn("centre", self.rig.calls)
        self.assertEqual(self.w.stopped_why, "the end time")
        self.assertEqual(self.rig.calls[-1], "park")

    def test_bright_but_not_whole_does_not_count(self):
        self.make(lambda t: {**clear(t), "covered": 0.1})
        self.run_watch(end_after_s=300)
        self.assertNotIn("centre", self.rig.calls)

    def test_stale_readings_do_not_count(self):
        self.make(lambda t: {**clear(t), "fresh": False})
        self.run_watch(end_after_s=300)
        self.assertFalse([c for c in self.rig.calls if isinstance(c, tuple)])   # no recording from stale readings
        self.assertEqual(self.w.recordings, [])


class Ending(Base):
    def test_cloud_during_centring_goes_back_to_watching(self):
        self.make(clear, max_recordings=1)
        n = {"k": 0}

        def centre(rig):
            n["k"] += 1
            return (False, "the Sun is much dimmer than before (cloud?)") if n["k"] < 5 else (True, "done")
        self.rig.centre_result = centre
        self.run_watch()
        self.assertEqual(len(self.w.recordings), 1)                      # cloud never counts as a failure

    def test_a_poor_centring_is_done_again_before_recording(self):
        """After a meridian flip the centring can end 8.9' off, so the spot box finds no spot."""
        self.make(clear, max_recordings=1)
        n = {"k": 0}

        def centre(rig):
            n["k"] += 1
            return (True, "done: centred: 8.9 arcmin from the middle") if n["k"] == 1 else \
                (True, "done: centred: 1.4 arcmin from the middle; mount synced to the Sun")
        self.rig.centre_result = centre
        self.run_watch()
        self.assertEqual(len(self.w.recordings), 1)
        self.assertEqual(self.rig.calls.count("centre"), 2)
        self.assertLess(self.rig.calls.index("centre", 1), self.rig.calls.index(("disk", 300)))

    def test_centring_tries_again_at_most_twice(self):
        self.make(clear, max_recordings=1)
        self.rig.centre_result = (True, "done: centred: 6.0 arcmin from the middle")
        self.run_watch()
        self.assertEqual(len(self.w.recordings), 1)          # it records anyway: the disk is still worth having
        self.assertEqual(self.rig.calls.count("centre"), 3)

    def test_a_prominence_recording_follows_the_spot_box(self):
        """The most from each session: the limb overexposed for prominences."""
        self.make(clear, max_recordings=1, prom_frames=300, prom_factor=4)
        self.run_watch()
        rec = [c for c in self.rig.calls if isinstance(c, tuple)]
        self.assertEqual(rec, [("disk", 300), ("box", 3000), ("prom", 300, 4.0)])
        self.assertIn("prom", self.w.recordings[0])

    def test_each_prominence_recording_gets_its_picture_in_the_background(self):
        """The prominence view is made automatically (promview.py makes it; a failure is a note, never a stop)."""
        from unittest import mock
        made = []

        def fake_make(path):
            made.append(str(path))
            return {"tif": str(path) + "_prom.tif", "png": str(path) + "_prom.png", "used": 100, "frames": 300}
        with mock.patch("acave_api.promview.make", fake_make):
            self.make(clear, max_recordings=1, prom_frames=300, prom_factor=4)
            self.run_watch()
            for _ in range(100):
                if any("prominence picture:" in n["text"] for n in self.w.log):
                    break
                time.sleep(0.02)
        self.assertEqual(len(made), 1)
        self.assertTrue(any("prominence picture:" in n["text"] for n in self.w.log))
        self.assertEqual(self.w.recordings[0]["prom_picture"], made[0] + "_prom.tif")

    def test_no_prominence_recording_by_default(self):
        self.make(clear, max_recordings=1)
        self.run_watch()
        self.assertFalse(any(isinstance(c, tuple) and c[0] == "prom" for c in self.rig.calls))

    def test_centring_failing_three_times_stops_and_parks(self):
        self.make(clear)
        self.rig.centre_result = (False, "the mount did not move")
        self.run_watch()
        self.assertEqual(self.w.state, "failed")
        self.assertEqual(self.rig.calls.count("centre"), 3)
        self.assertEqual(self.rig.calls[-1], "park")

    def test_low_sun_stops(self):
        self.make(cloudy)
        self.rig.alt = lambda t: 30.0 - (t - T0) / 60.0                 # a degree a minute
        self.run_watch()
        self.assertTrue(self.w.stopped_why.startswith("the Sun is low"))

    def test_it_may_start_up_to_seven_minutes_early_and_records_only_at_the_minimum(self):
        """Scopes should be in place 5-7 minutes before the window. A start refused at 11.5 deg until the Sun
        reached 12 would only begin the slew at the window."""
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = lambda t: 11.0 + (t - T0) / 300.0                # 12 deg after 5 minutes
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        self.run_watch()
        self.assertEqual(self.rig.calls[:3], ["confirm", "goto", "centre"])   # in place and centred early
        first = next(i for i, c in enumerate(self.rig.calls) if isinstance(c, tuple))
        self.assertTrue(any("in place early" in e["text"] for e in self.w.log))
        self.assertGreater(first, 2)
        self.assertEqual(self.w.stopped_why, "1 recordings taken")

    def test_a_briefly_busy_camera_is_waited_out(self):
        """Another tool's still can make the watch's video start fail 16 s in; the watch must not stop."""
        self.make(clear, every_min=10, max_recordings=1)
        busy_until = T0 + 30
        def watch_video(exposure_ms, fps):
            if self.rig.t < busy_until:
                raise DeviceError("the camera is busy (an exposure, autofocus or a recording)")
        self.rig.watch_video = watch_video
        self.run_watch()
        self.assertEqual(self.w.stopped_why, "1 recordings taken")
        self.assertTrue(any("camera is busy" in e["text"] for e in self.w.log))

    def test_too_early_is_still_refused(self):
        self.make(clear)
        self.rig.alt = lambda t: 0.0 + (t - T0) / 900.0                 # 12 deg in 3 hours
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        with self.assertRaises(DeviceError) as e:
            self.w.start(True)
        self.assertIn("2 hours", str(e.exception))

    def test_an_hour_early_it_waits_on_the_rig_then_goes_7_minutes_before(self):
        """A "go" refused at 11 deg and then under the trees would need retrying again and again."""
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = lambda t: 5.0 + (t - T0) / 600.0                 # 12 deg in 70 minutes
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        gone = []
        self.rig.goto_sun = lambda ignore_horizon=False: (gone.append(self.rig.t), self.rig.calls.append("goto"))
        self.run_watch(end_after_s=3 * 3600)
        self.assertEqual(len(gone), 1)
        self.assertAlmostEqual(gone[0] - T0, 70 * 60 - 7 * 60, delta=60)  # 7 minutes before it reaches 12 deg
        self.assertEqual(self.w.stopped_why, "1 recordings taken")

    def test_a_go_to_refused_by_the_trees_is_tried_again(self):
        """A tree line above the minimum altitude: "A tree line sits at 12.5 deg ... the watch refused to start: the Sun is at 11.3 deg"."""
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = lambda t: 11.0 + (t - T0) / 300.0                # 12 deg after 5 minutes, the line at 12.5
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        self.rig.sun_and_line = lambda times: [(self.rig.alt(t), 137.0, 12.5) for t in times]
        tries = []
        def goto(ignore_horizon=False):
            tries.append(self.rig.t)
            if self.rig.alt(self.rig.t) < 12.5 and not ignore_horizon:
                raise DeviceError("refusing the goto: the Sun is below the horizon line (12.5 deg at az 137)")
            self.rig.calls.append("goto")
        self.rig.goto_sun = goto
        self.run_watch()
        self.assertGreater(len(tries), 1)
        self.assertIn("goto", self.rig.calls)
        self.assertTrue(any("Go To waits" in e["text"] for e in self.w.log))
        self.assertEqual(self.w.stopped_why, "1 recordings taken")

    def test_within_a_degree_of_the_learned_line_it_goes_anyway(self):
        """A learned horizon line 1 deg too high: "behind the local horizon (altitude 16; trees up to 16 at azimuth 150)" while the
        Sun was in full view. "go" had to be said twice."""
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = 15.9
        self.rig.sun_and_line = lambda times: [(15.9 + (t - self.rig.t) / 600, 151.0, 16.0) for t in times]  # rising
        tries = []
        def goto(ignore_horizon=False):
            tries.append(ignore_horizon)
            if not ignore_horizon:
                raise DeviceError("refusing the goto: the target is behind the local horizon (altitude 16 deg; trees "
                                  "or buildings up to 16 deg at azimuth 150)")
        self.rig.goto_sun = goto
        self.w._clear_at = lambda: self.rig.t + 60     # the lower limb clears the line in a minute
        self.run_watch()
        self.assertEqual(tries, [False, True])          # one refusal, then at once past the line
        self.assertTrue(any("within its 1 deg" in e["text"] for e in self.w.log))
        self.assertEqual(self.w.stopped_why, "1 recordings taken")

    def test_far_under_the_line_it_waits_until_the_user_says_go_now(self):
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = 14.0
        self.rig.sun_and_line = lambda times: [(14.0 + (t - self.rig.t) / 600, 140.0, 16.0) for t in times]
        tries = []
        def goto(ignore_horizon=False):
            tries.append((self.rig.t, ignore_horizon))
            if not ignore_horizon:
                raise DeviceError("refusing the goto: the target is behind the local horizon (altitude 14 deg; trees "
                                  "or buildings up to 16 deg at azimuth 140)")
        self.rig.goto_sun = goto
        self.w._clear_at = lambda: self.rig.t + 60
        def tick(sec):
            self.tick(sec)
            if len(tries) == 3 and not self.w._go_now:   # noqa: SLF001 - a person says "go now"
                self.w.go_now()
        self.w.sleep = tick
        self.run_watch()
        self.assertEqual([p for _t, p in tries], [False, False, False, True])
        self.assertTrue(any("go now" in e["text"] for e in self.w.log))

    def test_go_now_counts_over_the_minimum_altitude(self):
        """A person sees the Sun clear and says go; the watch must not sit "in place early" waiting for 12 deg
        (min_alt_deg lowered by hand). "go now" is a person's word that it is clear: record now."""
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = lambda t: 8.0 + (t - T0) / 600.0                 # 12 deg in 40 minutes
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        self.run_watch(go_now=True)
        first = next(i for i, c in enumerate(self.rig.calls) if isinstance(c, tuple))
        self.assertLess(self.rig.calls.index("goto past the line"), first)
        self.assertEqual(self.w.stopped_why, "1 recordings taken")
        self.assertLess(self.rig.t - T0, 15 * 60)                        # long before the Sun reached 12 deg

    def test_without_go_now_a_low_sun_still_waits_for_the_minimum(self):
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = lambda t: 8.0 + (t - T0) / 600.0
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        self.run_watch()
        self.assertGreater(self.rig.t - T0, 30 * 60)

    def test_go_now_counts_over_the_covered_test_but_not_over_cloud(self):
        """A clean disk read "something is across 20-31 % of the disk ... partly
        behind trees". With a person's go now the covered share does not hold a bright Sun back."""
        def odd(t):
            return {"fresh": True, "brightness": 1.0, "covered": 0.25, "state": "trees",
                    "why": "something is across 25 % of the disk, 0.1 deg from your horizon line"}
        self.make(odd, every_min=10, max_recordings=1)
        self.run_watch(go_now=True)
        self.assertEqual(self.w.stopped_why, "1 recordings taken")
        self.make(cloudy, every_min=10, max_recordings=1)
        self.run_watch(go_now=True, end_after_s=600)
        self.assertEqual(self.w.stopped_why, "the end time")             # dim: cloud is still cloud
        self.assertFalse(any(isinstance(c, tuple) for c in self.rig.calls))

    def test_the_users_word_runs_out(self):
        from acave_api import sunwatch as sw
        self.make(clear)
        self.assertFalse(self.w._user_says_clear())   # noqa: SLF001 - no go now: no word
        self.w._user_clear_until = self.rig.t + sw.USER_CLEAR_S   # noqa: SLF001 - as go now sets it
        self.assertTrue(self.w._user_says_clear())    # noqa: SLF001
        self.rig.t += sw.USER_CLEAR_S + 1
        self.assertFalse(self.w._user_says_clear())   # noqa: SLF001

    def test_go_now_while_waiting_in_place_records_now(self):
        """Go now moved it to the Sun, bright and whole, then "in place early: recordings
        start in 34 min"; a second go now did not end it. Only stop + restart did."""
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = lambda t: 8.0 + (t - T0) / 600.0                 # 12 deg in 40 minutes
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        said = []
        def tick(sec):
            self.tick(sec)
            if self.w.step.startswith("in place early") and not said and self.rig.t - T0 > 60:
                said.append(self.rig.t)
                self.w.go_now()
        self.w.sleep = tick
        self.run_watch()
        self.assertTrue(said)
        self.assertEqual(self.w.stopped_why, "1 recordings taken")
        self.assertLess(self.rig.t - said[0], 5 * 60)

    def test_a_lower_minimum_while_waiting_in_place_counts_at_once(self):
        self.make(clear, every_min=10, max_recordings=1)
        self.rig.alt = lambda t: 8.0 + (t - T0) / 600.0
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        changed = []
        def tick(sec):
            self.tick(sec)
            if self.w.step.startswith("in place early") and not changed and self.rig.t - T0 > 60:
                changed.append(self.rig.t)
                self.w.update_settings({"min_alt_deg": 8})
        self.w.sleep = tick
        self.run_watch()
        self.assertTrue(changed)
        self.assertLess(self.rig.t - changed[0], 5 * 60)
        self.assertTrue(any("recordings start now" in e["text"] for e in self.w.log))

    def test_go_now_needs_a_running_watch(self):
        self.make(clear)
        with self.assertRaises(DeviceError):
            self.w.go_now()

    def test_stopped_while_waiting_never_moves(self):
        self.make(clear)
        self.rig.alt = lambda t: 5.0 + (t - T0) / 600.0
        self.rig.sun_alt_at = lambda t: self.rig.alt(t)
        def tick(sec):
            self.rig.t += sec
            if self.rig.t - T0 > 600:
                self.w.stop()
        self.w.sleep = tick
        self.w.start(True)
        self.w._thread.join(10)   # noqa: SLF001
        self.assertEqual(self.w.stopped_why, "stopped by the user")
        self.assertNotIn("goto", self.rig.calls)
        self.assertNotIn("park", self.rig.calls)

    def test_trees_for_five_minutes_stop(self):
        self.make(lambda t: {**cloudy(t), "state": "trees", "why": "behind the trees"})
        self.run_watch()
        self.assertEqual(self.w.stopped_why, "the Sun has gone behind the trees")

    def test_behind_the_horizon_line_for_the_day_stops_and_parks(self):
        """The Sun goes behind the trees (az 199, line 22.6). A count of 12 used to stop the watch
        too early. Now the line ends it, and no count does."""
        self.make(cloudy)
        self.rig.sun_and_line = lambda times: [(30.0 - (t - T0) / 600.0, 200.0, 25.0) for t in times]
        self.run_watch(end_after_s=3 * 3600)
        self.assertTrue(self.w.stopped_why.startswith("the Sun has gone behind the horizon line"), self.w.stopped_why)
        self.assertGreaterEqual(self.rig.t - T0, 2838)   # the lower limb reaches 25 at 4.73 deg down: 2838 s
        self.assertLess(self.rig.t - T0, 2838 + 60)
        self.assertEqual(self.rig.calls[-1], "park")

    def test_a_tree_with_a_gap_after_it_is_waited_out(self):
        self.make(cloudy)
        def line(times):   # behind a tree for the first 30 min, then clear until the end time
            return [(30.0, 200.0, 40.0 if t < T0 + 1800 else 10.0) for t in times]
        self.rig.sun_and_line = line
        self.run_watch(end_after_s=3600)
        self.assertEqual(self.w.stopped_why, "the end time")

    def test_no_count_limit_by_default(self):
        self.make(clear, every_min=1)
        self.assertEqual(self.w.settings.max_recordings, 0)
        self.run_watch(end_after_s=3600)
        self.assertEqual(self.w.stopped_why, "the end time")
        self.assertGreater(len(self.w.recordings), 12)

    def test_start_refused_when_behind_the_line_for_the_rest_of_the_day(self):
        self.make(cloudy)
        self.rig.sun_and_line = lambda times: [(20.0 - (t - T0) / 600.0, 200.0, 25.0) for t in times]
        with self.assertRaises(DeviceError) as cm:
            self.w.start(True)
        self.assertIn("horizon line", str(cm.exception))

    def test_dawn_early_start_is_not_called_the_end_of_the_day(self):
        """Sun 0.4 deg and rising behind 24.8 deg trees; the early start was refused as
        "behind the horizon line for the day" (it stopped at the first point under 12 deg). It clears at 9:22."""
        self.make(cloudy)
        # rising 4 deg an hour from 0.4; the trees 24.8 deg for 2 h, then a 15.7 deg line
        self.rig.sun_and_line = lambda times: [(0.4 + (t - T0) / 900.0, 124.0 if t < T0 + 7200 else 151.0,
                                                24.8 if t < T0 + 7200 else 15.7) for t in times]
        self.assertEqual(self.w._behind_line_for_the_day(), "")

    def test_low_and_rising_all_day_behind_the_line_still_ends(self):
        self.make(cloudy)
        self.rig.sun_and_line = lambda times: [(5.0 + (t - T0) / 3600.0, 124.0, 60.0) for t in times]
        self.assertIn("horizon line", self.w._behind_line_for_the_day())

    def test_the_users_stop_leaves_the_mount(self):
        self.make(cloudy)
        orig = self.tick

        def tick(s):
            orig(s)
            if self.rig.t - T0 > 120:
                self.w.stop()
        self.w.sleep = tick
        self.run_watch()
        self.assertEqual(self.w.stopped_why, "stopped by the user")
        self.assertNotIn("park", self.rig.calls)

    def test_no_park_when_asked(self):
        self.make(cloudy, park_at_end=False)
        self.run_watch(end_after_s=120)
        self.assertNotIn("park", self.rig.calls)

    def test_park_turned_off_during_the_watch_counts_on_a_failure(self):
        """park_at_end turned off during the watch, then a camera drop ends solar mode: the
        watch must not park anyway (its settings were once read only at the start)."""
        self.make(clear)
        orig, real = self.tick, self.rig.reading
        state = {"off": False}

        def tick(s):
            orig(s)
            if self.rig.t - T0 > 60 and not state["off"]:
                state["off"] = True
                self.w.update_settings({"park_at_end": False})
        self.w.sleep = tick

        def reading():
            if state["off"]:
                raise DeviceError("solar mode ended: the camera dropped off")
            return real()
        self.rig.reading = reading
        self.run_watch()
        self.assertEqual(self.w.state, "failed")
        self.assertNotIn("park", self.rig.calls)


class Overcast(Base):
    def test_an_even_overcast_is_not_bright_against_the_clear_suns_own_level(self):
        # a clear morning teaches the level (per ms); later an even overcast: whole, "bright" lately, but 0.3 of it
        w = self.make(lambda t: {**clear(t), "kind": "video2", "level": 0.12})
        for _ in range(20):
            w.brightness(w.rig.reading())
        dull = {**clear(0), "kind": "video2", "level": 0.036}
        self.assertAlmostEqual(w.brightness(dull), 0.3, places=2)
        self.assertEqual(w.brightness({**clear(0)}), 1.0)               # no level: the sky watch's alone
        again = SunWatch(Path(self.d.name), self.rig)                    # kept across days
        again._refs_saved = 0                                           # noqa: SLF001
        w._save()                                                       # noqa: SLF001
        again = SunWatch(Path(self.d.name), self.rig)
        self.assertAlmostEqual(again.brightness(dull), 0.3, places=2)

    def test_one_odd_bright_frame_does_not_set_the_level(self):
        w = self.make(clear)
        for k in range(30):
            w.brightness({**clear(0), "kind": "video2", "level": 0.36 if k == 7 else 0.12})
        self.assertAlmostEqual(w.brightness({**clear(0), "kind": "video2", "level": 0.12}), 1.0, places=2)


class Cirrus(Base):
    def test_a_slow_cirrus_fade_does_not_drag_the_clear_level_down(self):
        """Level 198, then 17 minutes later cirrus had it at 125 (63 %) and the watch still said "bright and
        whole: a session". Its clear level was only the last 2 minutes of readings, which followed the fade down."""
        w = self.make(clear)
        level = 0.198
        for k in range(17 * 30):                         # 17 minutes of readings every 2 s, fading to 63 %
            self.rig.t += 2
            lv = level * (1 - 0.37 * k / (17 * 30))
            w.brightness({**clear(0), "kind": "video2", "level": lv})
        self.assertLess(w.brightness({**clear(0), "kind": "video2", "level": 0.125}), 0.7)

    def test_a_low_morning_sun_is_not_judged_against_noon(self):
        w = self.make(clear)
        self.rig.alt = 35.0
        for _ in range(40):
            self.rig.t += 61
            w.brightness({**clear(0), "kind": "video2", "level": 0.20})
        self.rig.alt = 10.0                                # next morning, low: dimmer through more air, but clear
        low = 0.20 * 10 ** (-0.4 * 0.15 * (5.6 - 1.2))     # about 0.15 mag per airmass at the site
        self.assertGreater(w.brightness({**clear(0), "kind": "video2", "level": low}), 0.8)


class Settings(Base):
    def test_page_text_and_limits_and_kept(self):
        w = self.make(cloudy)
        w.update_settings({"hold_s": "20", "spot_box_frames": "0", "park_at_end": "false"})
        self.assertEqual((w.settings.hold_s, w.settings.spot_box_frames, w.settings.park_at_end), (20.0, 0, False))
        with self.assertRaises(ConfigError):
            w.update_settings({"hold_s": 2})
        with self.assertRaises(ConfigError):
            w.update_settings({"launch": 1})
        again = SunWatch(Path(self.d.name), self.rig)
        self.assertEqual(again.settings.hold_s, 20.0)


class FocusRig(Rig):
    """A focuser warming 1 C every 10 min (about 1.8 F), with Focus the Sun."""
    def __init__(self, sky, focus_ok=True):
        super().__init__(sky)
        self.pos, self.focus_ok = 34273, focus_ok

    def focuser(self):
        return {"position": self.pos, "temperature_c": 8.3 + (self.t - T0) / 600.0}

    def focus(self, near=False):
        self.calls.append("focus")
        self.nears = getattr(self, "nears", []) + [near]
        self.t += 120
        if self.focus_ok:
            self.pos -= 40
            return True, "done: in focus"
        self.pos -= getattr(self, "left_away", 0)   # a failed scan can leave the focuser far away
        return False, "failed: no sunspot"

    def focus_back(self, position):
        self.calls.append(("focus_back", position))
        if getattr(self, "back_fails", False):
            raise RuntimeError("Failed to set position. Error: 5")
        self.pos = position


class Refocus(Base):
    def make_focus(self, focus_ok=True, **settings):
        self.make(clear, **settings)
        self.rig = self.w.rig = FocusRig(clear, focus_ok)
        return self.w

    def test_refocuses_between_sessions_when_the_focuser_warmed(self):
        self.make_focus(every_min=10, max_recordings=6, refocus_change_f=5, start_focus_steps=0)
        self.run_watch(end_after_s=3 * 3600)
        calls = self.rig.calls
        self.assertIn("focus", calls)
        for i, c in enumerate(calls):   # never inside a session: always just before a centring
            if c == "focus":
                self.assertEqual(calls[i + 1], "centre")
        kinds = [e["kind"] for e in self.w.focus_log]
        self.assertEqual(kinds[0], "start")
        self.assertIn("refocus", kinds)
        e = self.w.focus_log[kinds.index("refocus")]
        self.assertEqual(e["position"], 34233)
        self.assertGreater(e["temperature_f"], self.w.focus_log[0]["temperature_f"] + 5)   # reported in F
        self.assertIn("warmed", e["why"])
        self.assertIn("focus_log", self.w.status())

    def test_no_refocus_when_off_or_the_temperature_holds(self):
        self.make_focus(every_min=10, max_recordings=2, refocus_change_f=0, start_focus_steps=0)
        self.run_watch()
        self.assertNotIn("focus", self.rig.calls)
        self.make(clear, every_min=10, max_recordings=2)   # a rig without a focuser: as before
        self.run_watch()
        self.assertEqual(self.w.focus_log[0]["temperature_f"], None)

    def test_a_failed_refocus_does_not_stop_the_watch_and_waits_before_trying_again(self):
        self.make_focus(focus_ok=False, every_min=10, max_recordings=6, refocus_change_f=5, start_focus_steps=0)
        self.run_watch(end_after_s=3 * 3600)
        self.assertEqual(len(self.w.recordings), 6)
        fails = [e for e in self.w.focus_log if e["kind"] == "failed"]
        self.assertTrue(fails)
        self.assertLess(self.rig.calls.count("focus"), 6)   # not before every session

    def test_a_refocus_scans_near_the_focus_it_has(self):
        """A refocus once scanned +-3000 steps from a good focus"""
        self.make_focus(every_min=10, max_recordings=6, refocus_change_f=5, start_focus_steps=0)
        self.run_watch(end_after_s=3 * 3600)
        self.assertTrue(self.rig.nears)
        self.assertTrue(all(self.rig.nears))

    def test_a_failed_refocus_puts_the_focuser_back(self):
        """A failed refocus can leave the EAF 3100 steps away, blurring every later session"""
        self.make_focus(focus_ok=False, every_min=10, max_recordings=6, refocus_change_f=5, start_focus_steps=0)
        self.rig.left_away = 3100
        self.run_watch(end_after_s=3 * 3600)
        self.assertIn(("focus_back", 34273), self.rig.calls)
        self.assertEqual(self.rig.pos, 34273)
        self.assertEqual(len(self.w.recordings), 6)

    def test_focus_that_cannot_be_put_back_stops_the_watch(self):
        self.make_focus(focus_ok=False, every_min=10, max_recordings=6, refocus_change_f=5, start_focus_steps=0)
        self.rig.left_away, self.rig.back_fails = 3100, True
        n = len(self.w.recordings)
        self.run_watch(end_after_s=3 * 3600)
        self.assertIn("could not be put back", self.w.stopped_why)
        before = [i for i, c in enumerate(self.rig.calls) if c == "focus"][0]
        self.assertNotIn(("box", 3000), self.rig.calls[before:])    # nothing recorded after it

    def test_focuses_at_the_first_clear_spell_when_far_from_the_last_sun_focus(self):
        """The watch once started 322 steps from the last Sun focus and never focused."""
        self.make_focus(every_min=10, max_recordings=2, refocus_change_f=0)
        self.w.remember_focus(34273 + 322)              # the last good Sun focus
        self.run_watch()
        calls = self.rig.calls
        self.assertLess(calls.index("focus"), calls.index("centre"))   # before the first session
        self.assertEqual(calls[calls.index("focus") + 1], "centre")
        e = [x for x in self.w.focus_log if x["kind"] == "refocus"][0]
        self.assertIn("322 steps from the last Sun focus", e["why"])
        self.assertEqual(self.rig.calls.count("focus"), 1)
        self.assertEqual(self.w.last_focus["position"], 34233)   # the new focus kept for the next start
        w2 = SunWatch(Path(self.d.name), self.rig)                # and over a restart
        self.assertEqual(w2.last_focus["position"], 34233)

    def test_no_automatic_focus_without_a_sun_focus_on_record(self):
        """A "no Sun focus on record" once started a focus that ran the EAF from 702 to 0 and dropped
        the USB. Only a real reference starts one."""
        self.make_focus(every_min=10, max_recordings=2, refocus_change_f=0)
        self.run_watch()
        self.assertNotIn("focus", self.rig.calls)

    def test_no_focus_at_the_start_when_close_to_the_last_sun_focus(self):
        self.make_focus(every_min=10, max_recordings=2, refocus_change_f=0)
        self.w.remember_focus(34273 + 40)
        self.run_watch()
        self.assertNotIn("focus", self.rig.calls)

    def test_the_setting_has_limits(self):
        w = self.make(clear)
        with self.assertRaises(ConfigError):
            w.update_settings({"refocus_change_f": 50})


def off_frame(t):   # a Go To landed off the disk: the glow is bright, but no whole disk is ever measured
    return {"fresh": False, "brightness": 1.0, "covered": None, "state": "clear", "why": "the Sun is bright"}


class OffFrame(Base):
    def test_bright_with_no_disk_centres_to_find_the_sun_then_records(self):
        found = {"at": None}

        def sky(t):
            return clear(t) if found["at"] is not None and t >= found["at"] else off_frame(t)

        def centre(rig):
            if found["at"] is None:
                found["at"] = rig.t       # the search found and centred it
            return True, "done"
        self.make(sky, max_recordings=1)
        self.rig.centre_result = centre
        self.run_watch()
        self.assertEqual(self.w.recordings[0]["frames"], 300)
        self.assertTrue(any("no whole disk" in l["text"] for l in self.w.log))
        first = self.rig.calls.index("centre")
        self.assertNotIsInstance(self.rig.calls[first - 1], tuple)   # the find came before any recording

    def test_a_failed_find_waits_ten_minutes_before_trying_again(self):
        self.make(off_frame)
        self.rig.centre_result = (False, "failed: no Sun in the camera's view")
        self.run_watch(end_after_s=1500)                       # 25 min
        self.assertEqual(self.rig.calls.count("centre"), 3)    # at ~1, ~12 and ~23 min, not every glance
        self.assertTrue(any("tried again in 10 min" in l["text"] for l in self.w.log))


class Paused(Base):
    def test_a_centre_started_by_hand_pauses_the_watch(self):
        self.make(clear, max_recordings=1)
        held = {"until": T0 + 300}
        videos = []
        self.rig.busy = lambda: "Centre" if self.rig.t < held["until"] else ""
        self.rig.watch_video = lambda e, f: videos.append(self.rig.t)
        self.run_watch()
        self.assertTrue(videos and min(videos) >= held["until"])   # no video started under the hand centring
        self.assertEqual(len(self.w.recordings), 1)


class GoToMissAndOwnership(Base):
    """A Go To that ended off the Sun is searched, never parked; a Centre by hand owns
    the mount until it ends."""

    def test_a_missed_go_to_hands_over_to_the_search_and_never_parks(self):
        self.make(clear, max_recordings=1)
        def missed():
            self.rig.calls.append("goto")
            raise DeviceError("Go To the Sun: failed the mount stopped 3.6 deg from the target")
        self.rig.goto_sun = missed
        self.run_watch()
        self.assertEqual(self.rig.calls[1:3], ["goto", "centre"])   # the search, at once
        self.assertEqual(len(self.w.recordings), 1)
        self.assertNotEqual(self.w.state, "failed")
        self.assertNotIn("park", self.rig.calls[:3])

    def test_a_search_that_never_finds_the_sun_does_not_park(self):
        self.make(clear)
        self.rig.centre_result = (False, "failed: Sun not in the field within 8 deg of where it started")
        self.run_watch()
        self.assertEqual(self.w.state, "failed")
        self.assertNotIn("park", self.rig.calls)

    def test_the_go_to_waits_for_a_centre_by_hand_and_adopts_it(self):
        self.make(clear, max_recordings=1)
        held = {"until": T0 + 120}
        self.rig.busy = lambda: "Centre" if self.rig.t < held["until"] else ""
        self.rig.centred_recently = lambda: True
        self.run_watch()
        self.assertNotIn("goto", self.rig.calls)   # the hand Centre had the Sun: adopted, no Go To over it
        self.assertEqual(len(self.w.recordings), 1)


class Item100(Base):
    """Two sessions failed "the mount stops tracking at the meridian limit in 0 s"
    before the idle flip; both rigs then sat "waiting for the Sun: no reading yet" for 25 min with the video on."""

    MERIDIAN = (False, "failed: exposure 1.0 ms · the mount stops tracking at the meridian limit in 0 s: frame 1 "
                       "stopped so it does not trail")

    def test_a_centring_refused_at_the_meridian_flips_at_once_and_is_not_a_failure(self):
        self.make(clear, max_recordings=1)
        tries = {"flip": 0}

        def centre(rig):
            return (True, "centred: 0.3 arcmin from the middle") if "flip" in rig.calls else self.MERIDIAN

        def flip():
            tries["flip"] += 1
            if tries["flip"] == 1:   # the Sun not far enough past the meridian yet
                raise DeviceError("Sun is not far enough past the meridian yet: Possible in 1 min")
            self.rig.calls.append("flip")
            return True, "done: flipped"
        self.rig.centre_result = centre
        self.rig.meridian_flip = flip
        self.run_watch()
        self.assertEqual(self.w.stopped_why, "1 recordings taken")
        self.assertEqual(tries["flip"], 2)
        self.assertLess(self.rig.calls.index("flip"), self.rig.calls.index(("disk", 300)))
        self.assertEqual(self.rig.calls.count("park"), 1)   # only the end of the watch
        self.assertTrue(any("flipping now" in e["text"] for e in self.w.log))

    def test_without_a_flip_the_old_counting_holds(self):
        self.make(clear)
        self.rig.centre_result = self.MERIDIAN
        self.run_watch()
        self.assertEqual(self.w.state, "failed")

    def test_no_reading_for_ten_minutes_with_the_video_on_is_told_once(self):
        told = []
        self.make(lambda t: {"fresh": False, "brightness": None, "covered": None, "state": "unknown", "why": ""})
        self.w.on_alert = told.append
        self.run_watch(end_after_s=1800)
        self.assertEqual(len(told), 1, told)
        self.assertIn("no reading of the Sun for 10 min", told[0])
        self.assertTrue(any("no reading of the Sun" in e["text"] and e["level"] == "warn" for e in self.w.log))

    def test_no_alert_while_the_reading_says_why(self):
        told = []
        self.make(cloudy)
        self.w.on_alert = told.append
        self.run_watch(end_after_s=1800)
        self.assertEqual(told, [])


    def test_a_full_drive_is_told_once_on_the_phone(self):
        """The spot box and prominences were skipped for space, told only in the log."""
        told = []
        self.make(clear)
        real = self.rig.record

        def record(frames, box=None, factor=1.0, kind=None):
            if box or kind:
                raise RuntimeError("384 frames need 0.1 GB; the drive has 2.1 GB free (2 GB must stay free)")
            out = real(frames, box, factor, kind)
            out["note"] = "the drive is nearly full: recorded on the Pi's card (40.0 GB free there)"
            return out
        self.rig.record = record
        self.w.on_alert = told.append
        self.run_watch(end_after_s=3600)
        self.assertGreaterEqual(len(self.w.recordings), 2)
        self.assertEqual(len(told), 1, told)
        self.assertIn("nearly full", told[0])

    def test_no_space_alert_when_there_is_room(self):
        told = []
        self.make(clear)
        self.w.on_alert = told.append
        self.run_watch(end_after_s=3600)
        self.assertEqual(told, [])

if __name__ == "__main__":
    unittest.main()
