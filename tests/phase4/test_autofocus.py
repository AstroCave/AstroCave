"""Star measurement, autofocus (V-curve), its triggers and filter offsets, camera roles, live view."""

from __future__ import annotations

import json
import threading
import unittest

import _path  # noqa: F401
import numpy as np
from acave_api.accessories import FocuserService, WheelService
from acave_api.autofocus import AutofocusService
from acave_api.camera import CameraService
from acave_api.roles import CameraRoles
from acave_api.stars import measure
from acave_devices.errors import ConfigError, DeviceError
from fake_rig import CAM, EAF, GCAM, FakeRigServer
from helpers import MountFixture, wait


def gaussian_field(sigma: float, n: int = 6, hot: bool = False) -> np.ndarray:
    rng = np.random.default_rng(3)
    img = rng.normal(1000, 15, (200, 300))
    yy, xx = np.mgrid[0:200, 0:300]
    for i in range(n):
        y, x = 30 + 25 * i, 40 + 40 * i
        img += 20000 / sigma ** 2 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
    if hot:
        img[100, 250] = 60000  # a single hot pixel
    return img


class StarTests(unittest.TestCase):
    def test_hfr_of_gaussian_stars(self):
        for sigma in (1.5, 2.5):
            m = measure(gaussian_field(sigma))
            self.assertEqual(m["stars"], 6)
            self.assertAlmostEqual(m["hfr"], sigma * np.sqrt(np.pi / 2), delta=0.25 * sigma)  # mean radius

    def test_faint_small_stars_are_not_inflated_by_noise(self):
        """Short binned focus frames: faint, small stars. The noise must not turn every star into ~2/3 of
        the box (which made focus curves flat)."""
        rng = np.random.default_rng(5)
        yy, xx = np.mgrid[0:300, 0:400]
        for sigma in (0.8, 1.2, 2.0):
            img = rng.normal(500, 12, (300, 400))
            for i in range(30):
                y, x = 20 + (i // 6) * 55, 25 + (i % 6) * 65
                peak = 12 * 12 * (1 + i % 3)          # 12-36 x the noise at the peak
                img += peak * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
            m = measure(img)
            self.assertGreaterEqual(m["stars"], 20)
            self.assertAlmostEqual(m["hfr"], sigma * np.sqrt(np.pi / 2), delta=0.25 * sigma + 0.2)

    def test_focus_curve_has_a_minimum_with_faint_stars(self):
        rng = np.random.default_rng(6)
        yy, xx = np.mgrid[0:200, 0:300]
        hfrs = []
        for sigma in (3.0, 2.0, 1.2, 2.0, 3.0):              # through focus
            img = rng.normal(500, 12, (200, 300))
            for i in range(12):
                y, x = 25 + (i // 4) * 60, 30 + (i % 4) * 75
                img += 3000 / sigma ** 2 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma ** 2))
            hfrs.append(measure(img)["hfr"])
        self.assertEqual(int(np.argmin(hfrs)), 2)
        self.assertGreater(hfrs[0] - hfrs[2], 1.0)          # a clear V, not a flat line

    def test_hot_pixels_and_empty_frames(self):
        self.assertEqual(measure(gaussian_field(2.0, hot=True))["stars"], 6)
        self.assertEqual(measure(np.random.default_rng(1).normal(1000, 15, (100, 100))), {"stars": 0, "hfr": None})


class AfFixture(unittest.TestCase):
    server_kwargs: dict = {}

    def setUp(self):
        self.f = MountFixture(dict(self.server_kwargs), server_cls=FakeRigServer)
        cfg = self.f.cfg
        cfg.data_dir, cfg.camera.min_free_mb = self.f.tmp / "data", 0
        self.srv = self.f.server
        self.roles = CameraRoles(self.f.hub, cfg)
        self.cam = CameraService(self.f.hub, cfg, roles=self.roles)
        self.foc, self.wheel = FocuserService(self.f.hub, cfg), WheelService(self.f.hub, cfg)
        self.af = AutofocusService(cfg, self.cam, self.foc, self.wheel)
        self.af.update_settings({"exposure_s": 0.05, "step": 100, "points": 4, "binning": 1})
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="camera set up")

    def tearDown(self):
        self.f.close()

    def pos(self):
        return self.foc.status()["position"]


class AutofocusTests(AfFixture):
    def test_not_while_the_mount_moves(self):
        """An autofocus must not run while a Skyline Scan slews the mount around."""
        self.af.blocked = lambda: "a Skyline Scan is moving the mount"
        with self.assertRaises(DeviceError) as cm:
            self.af.start()
        self.assertIn("Skyline Scan", str(cm.exception))

    def test_a_restart_in_the_middle_puts_the_focuser_back(self):
        """A restart mid-autofocus can leave the focuser 800 steps out of focus."""
        start = self.pos()
        self.af.inprogress_file.write_text(json.dumps({"start_position": start, "utc": "x"}))
        self.foc.move_to(start + 400)
        wait(lambda: self.pos() == start + 400, what="moved away")
        self.af.restore_interrupted(wait_s=10)
        wait(lambda: self.pos() == start, what="back where the autofocus started")
        wait(lambda: not self.af.inprogress_file.exists(), what="note removed")

    def test_a_finished_run_leaves_no_note(self):
        self.af.start(wait=True)
        self.assertFalse(self.af.inprogress_file.exists())

    def test_finds_focus(self):
        run = self.af.start(wait=True)
        self.assertEqual(run.state, "done", run.error)
        coarse = [q for q in run.points if q.get("pass") != 2]
        fine = [q for q in run.points if q.get("pass") == 2]
        self.assertEqual(len(coarse), 9)  # 2 * 4 + 1 (the check frame is not a point)
        self.assertEqual(len(fine), 5)    # the fine pass: half the step around the first result
        self.assertEqual(sorted({b["position"] - a["position"] for a, b in zip(fine, fine[1:])}), [50])
        self.assertTrue(run.fit["fine_pass"]["used"], run.fit)
        self.assertAlmostEqual(run.result["position"], 25900, delta=30)
        self.assertAlmostEqual(self.pos(), run.result["position"], delta=1)
        self.assertGreater(run.fit["r2"], 0.8)
        self.assertEqual(self.af.history[-1]["position"], run.result["position"])

    def test_several_frames_per_point(self):
        self.af.update_settings({"frames_per_point": 3, "fine_pass": False})
        run = self.af.start(wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(len(run.points), 9)
        self.assertTrue(all("spread" in q for q in run.points))          # 3 frames each, median kept
        self.assertAlmostEqual(run.result["position"], 25900, delta=40)
        with self.assertRaises(ConfigError):
            self.af.update_settings({"frames_per_point": 9})

    def test_extends_the_scan_when_focus_is_beyond_it(self):
        self.srv.best_focus = 26250  # beyond 25685 + 4 * 100
        run = self.af.start(wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertGreater(max(p["position"] for p in run.points), 26085)
        self.assertAlmostEqual(run.result["position"], 26250, delta=50)

    def test_backlash_approaches_from_below(self):
        self.af.update_settings({"backlash": 50})
        self.af.start(wait=True)
        moves = [v["FOCUS_ABSOLUTE_POSITION"] for d, n, v in self.srv.world.log if d == EAF]
        self.assertEqual(moves[:2], [25235.0, 25285.0])  # overshoot below the first point, then up to it

    def test_failure_returns_to_the_start(self):
        self.srv.no_stars = True
        run = self.af.start(wait=True)
        self.assertEqual(run.state, "failed")
        self.assertIn("stars", run.error)
        self.assertEqual(self.pos(), 25685)

    def test_cancel(self):
        self.af.update_settings({"exposure_s": 0.5})
        run = self.af.start()
        wait(lambda: len(run.points) >= 1, what="a point")
        self.af.cancel()
        wait(lambda: run.state == "cancelled" and run.finished_utc, what="cancelled")
        wait(lambda: self.pos() == 25685, what="back at the start")

    def test_camera_busy(self):
        self.af.update_settings({"exposure_s": 0.5})
        self.af.start()
        with self.assertRaises(DeviceError):
            self.cam.expose(1)
        self.af.cancel()

    def test_settings_checked_and_kept(self):
        with self.assertRaises(ConfigError):
            self.af.update_settings({"step": 0})
        with self.assertRaises(ConfigError):
            self.af.update_settings({"color": "red"})
        self.af.update_settings({"exposures_by_filter": {"4": 8}, "offsets": {"1": 0, "4": 120}})
        again = AutofocusService(self.f.cfg, self.cam, self.foc, self.wheel)
        self.assertEqual((again.settings.exposures_by_filter, again.settings.offsets), ({"4": 8.0}, {"1": 0, "4": 120}))


class TriggerTests(AfFixture):
    def test_before_autorun_and_every_frames(self):
        self.af.update_settings({"before_autorun": True, "every_frames": 2})
        cap = self.cam.expose(0.05, save="autorun", target="M42", count=3, wait=True)
        self.assertEqual((cap.state, cap.saved), ("done", 3), cap.error)
        reasons = [h["reason"] for h in self.af.history]
        self.assertEqual(reasons, ["before Autorun", "every 2 frames"])

    def test_before_autorun_once_per_plan(self):
        """A plan used to refocus before every target on the same filter, with the temperature steady."""
        self.af.update_settings({"before_autorun": True, "temp_change_c": 1.0, "recent_min": 0})
        started = "2000-01-01T00:00:00Z"
        self.af.plan_started = lambda: started
        for target in ("M 31", "NGC 7000"):
            cap = self.cam.expose(0.05, save="autorun", target=target, count=1, wait=True)
            self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual([h["reason"] for h in self.af.history], ["before Autorun"])
        started = "2999-01-01T00:00:00Z"                           # a new plan: focus again at its start
        self.cam.expose(0.05, save="autorun", target="M 31", count=1, wait=True)
        self.assertEqual(len(self.af.history), 2)

    def test_a_recent_focus_is_not_repeated_at_a_plan_start(self):
        """A plan's start-up focus is left out when a focus minutes ago still holds."""
        self.af.update_settings({"before_autorun": True, "recent_min": 30})
        self.af.start(wait=True)                                   # focused by hand just now
        n = len(self.af.history)
        self.af.plan_started = lambda: "2999-01-01T00:00:00Z"
        cap = self.cam.expose(0.05, save="autorun", target="M 31", count=1, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(len(self.af.history), n)                  # not focused again
        self.assertIn("nothing moved since", self.af.status()["skipped"]["why"])

    def test_a_recent_focus_does_not_hold_once_the_focuser_moved(self):
        self.af.update_settings({"before_autorun": True, "recent_min": 30})
        self.af.start(wait=True)
        n = len(self.af.history)
        self.foc.move_to(self.pos() + 300)                         # moved by hand afterwards
        wait(lambda: abs(self.foc.status()["position"] - self.af.history[-1]["position"]) > 2, what="moved")
        self.af.plan_started = lambda: "2999-01-01T00:00:00Z"
        self.cam.expose(0.05, save="autorun", target="M 31", count=1, wait=True)
        self.assertEqual(len(self.af.history), n + 1)
        self.assertEqual(self.af.history[-1]["reason"], "before Autorun")

    def test_recent_setting_checked(self):
        with self.assertRaises(ConfigError):
            self.af.update_settings({"recent_min": -1})

    def test_temperature_trigger(self):
        self.af.update_settings({"temp_change_c": 1.0})
        self.af.start(wait=True)
        t = self.srv.dev(EAF, "FOCUS_TEMPERATURE")
        t.values["TEMPERATURE"] = 3.0
        self.srv._push(EAF, "FOCUS_TEMPERATURE")
        wait(lambda: self.foc.status()["temperature_c"] == 3.0, what="temperature")
        self.cam.expose(0.05, save="autorun", target="M42", count=2, wait=True)
        self.assertTrue(self.af.history[-1]["reason"].startswith("temperature 2.6 C colder"))

    def test_full_refocus_when_the_filter_changes(self):
        # Measured: IR/UV focus 35740, Raw (no filter) 35033: each filter needs its own focus
        self.af.update_settings({"on_filter_change": True})
        self.af.start(wait=True)                                   # focused on filter 1
        n = len(self.af.history)
        self.cam.expose(0.05, save="autorun", target="M42", count=2, wait=True)
        self.assertEqual(len(self.af.history), n)                  # same filter: no refocus
        self.wheel.set_slot(4)
        wait(lambda: self.wheel.status()["slot"] == 4, what="filter 4")
        cap = self.cam.expose(0.05, save="autorun", target="M42", count=2, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(len(self.af.history), n + 1)              # refocused once, before the first frame
        self.assertTrue(self.af.history[-1]["reason"].startswith("filter changed to"))
        self.assertEqual(self.af.history[-1]["filter"], self.wheel.status()["filter"])

    def test_the_temperature_threshold_comes_from_the_focal_ratio(self):
        """Refocus only when the temperature shifts 1-2 C (fast optics) or 2-3 C (slower)."""
        self.af.f_ratio = lambda: 4.9            # a fast refractor
        self.assertEqual(self.af.temp_threshold_c(), 1.5)
        self.af.f_ratio = lambda: 7.0            # a slower refractor
        self.assertEqual(self.af.temp_threshold_c(), 2.5)
        self.af.f_ratio = lambda: 0.0            # optics not set up
        self.assertEqual(self.af.temp_threshold_c(), 2.0)
        self.af.update_settings({"temp_change_c": 1.2})   # set by hand: kept
        self.assertEqual(self.af.temp_threshold_c(), 1.2)
        self.af.update_settings({"temp_change_c": 0, "temp_auto": False})
        self.assertEqual(self.af.temp_threshold_c(), 0.0)
        self.assertIn("temp_threshold_c", self.af.status())

    def test_with_filter_offsets_a_filter_change_is_not_a_refocus(self):
        """No need to autofocus on each object; the offsets carry the focus."""
        self.af.update_settings({"on_filter_change": True, "use_filter_offsets": True, "offsets": {"1": 0, "4": 120}})
        self.af.start(wait=True)
        n = len(self.af.history)
        self.wheel.set_slot(4)
        wait(lambda: self.wheel.status()["slot"] == 4, what="filter 4")
        self.assertEqual(self.af._filter_moved(), "")   # noqa: SLF001
        self.cam.expose(0.05, save="autorun", target="M42", count=1, wait=True)
        self.assertEqual(len(self.af.history), n)

    def test_filter_offsets(self):
        self.af.update_settings({"use_filter_offsets": True, "offsets": {"1": 0, "4": 120}})
        self.wheel.set_slot(4)
        wait(lambda: self.pos() == 25805, what="moved by the offset")
        self.wheel.set_slot(1)
        wait(lambda: self.pos() == 25685, what="moved back")


class RolesAndLiveTests(AfFixture):
    def test_swap_main_and_guide(self):
        self.assertEqual((self.roles.device_for("main_camera"), self.roles.device_for("guide_camera")), (CAM, GCAM))
        with self.assertRaises(ConfigError):
            self.roles.assign(CAM, CAM)
        self.roles.assign(GCAM, CAM)
        self.assertEqual((self.roles.device_for("main_camera"), self.roles.device_for("guide_camera")), (GCAM, CAM))
        # the old main camera gets its frames sent to INDI clients (PHD2) again; the new one saves to disk
        wait(lambda: self.srv.dev(CAM, "UPLOAD_MODE").values["UPLOAD_CLIENT"], what="old main released")
        wait(lambda: self.srv.dev(GCAM, "UPLOAD_MODE").values["UPLOAD_LOCAL"], what="new main set up")
        self.assertEqual(CameraRoles(self.f.hub, self.f.cfg).assigned, {"main_camera": GCAM, "guide_camera": CAM})

    def test_guide_camera_live_view_gives_frames_back(self):
        g = CameraService(self.f.hub, self.f.cfg, role="guide_camera", roles=self.roles)
        g.start_live(0.05, gain=50)
        wait(lambda: g.live["frames"] >= 3, what="live frames")
        self.assertTrue(g.preview_file.exists())
        g.stop_live(wait=True)
        self.assertTrue(self.srv.dev(GCAM, "UPLOAD_MODE").values["UPLOAD_CLIENT"])  # PHD2 can read it again
        self.assertEqual(self.srv.dev(GCAM, "CCD_CONTROLS").values["Gain"], 50.0)
        self.assertGreaterEqual(g.live["stats"]["stars"], 5)

    def test_phd2_and_direct_view_never_share_the_guide_camera(self):
        from acave_api.app import create_app
        from acave_api.guide import GuideService
        from test_guide_view import Phd2WithFrames
        phd = Phd2WithFrames(self.f.tmp)
        guide = GuideService(self.f.cfg, port=phd.port).start()
        try:
            wait(lambda: guide.connected, what="PHD2")
            app = create_app(self.f.cfg, self.f.hub, self.f.mount, camera=self.cam, guide=guide)
            gcam = app.state.services["guide_camera"]
            # A direct frame while PHD2 started looping gave PHD2 an exposure error: while PHD2 is
            # connected it owns the guide camera, idle or not
            with self.assertRaisesRegex(DeviceError, "PHD2 is running"):
                gcam.start_live(0.2)
            guide.loop(True)
            self.assertEqual(guide.app_state, "Looping")
            guide.loop(False)
            phd.close()                                            # PHD2 gone: AstroCave may run the camera itself
            wait(lambda: not guide.connected, timeout=10, what="PHD2 gone")
            gcam.start_live(0.2)
            wait(lambda: gcam.live["frames"] >= 1, what="direct frames")
            gcam.stop_live(wait=True)
        finally:
            guide.stop()
            phd.close()

    def test_live_view_stops_when_nobody_looks(self):
        self.f.cfg.camera.live_timeout_s = 0.5
        self.cam.start_live(0.05)
        wait(lambda: not self.cam.live["on"], timeout=5, what="live view timed out")

    def test_a_shot_replaces_live_view(self):
        self.cam.start_live(0.2)
        wait(lambda: self.cam.live["frames"] >= 1, what="live")
        cap = self.cam.expose(0.05, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertFalse(self.cam.live["on"])


class ShortStopFocuser:
    """A focuser that stops ``short`` steps short of its target, ``times`` times, saying it arrived (seen on the EAF);
    one poll of "moving" per move."""

    def __init__(self, pos: int, short: int, times: int) -> None:
        self.pos, self.short, self.times, self.moves, self._busy = pos, short, times, [], False

    def move_to(self, position: int) -> dict:
        self.moves.append(position)
        if self.times > 0:
            self.times -= 1
            position += self.short if position < self.pos else -self.short
        self.pos, self._busy = position, True
        return {"target": position}

    def status(self) -> dict:
        busy, self._busy = self._busy, False
        return {"position": float(self.pos), "moving": busy, "alert": False}


class SlowStartFocuser:
    """A focuser that sits at its old place, not "moving", for ``delay`` polls after a command, then arrives (seen on
    the EAF at 28 F). Asked again while it has not arrived, it refuses (error 5) and reports Alert; the first move
    still finishes."""

    def __init__(self, pos: int, delay: int) -> None:
        self.pos, self.delay, self.moves, self.target, self.polls, self.alert = pos, delay, [], None, 0, False

    def move_to(self, position: int) -> dict:
        self.moves.append(position)
        if self.target is not None and self.pos != self.target:
            self.alert = True
        else:
            self.target, self.polls = position, 0
        return {"target": position}

    def status(self) -> dict:
        self.polls += 1
        if self.target is not None and self.polls > self.delay:
            self.pos = self.target
        return {"position": float(self.pos), "moving": False, "alert": self.alert}


class FocuserMoveTests(unittest.TestCase):
    def service(self, foc: ShortStopFocuser) -> AutofocusService:
        af = AutofocusService.__new__(AutofocusService)
        af.focuser, af.sleep, af._cancel = foc, lambda s: None, threading.Event()
        return af

    def test_a_short_stop_is_asked_again(self):
        foc = ShortStopFocuser(34626, short=86, times=1)
        self.service(foc)._move_one(31626)
        self.assertEqual(foc.pos, 31626)
        self.assertEqual(foc.moves, [31626, 31626])

    def test_a_focuser_that_keeps_stopping_short_fails_at_once(self):
        foc = ShortStopFocuser(34626, short=86, times=99)
        with self.assertRaisesRegex(DeviceError, "stopped at 31712, not 31626"):
            self.service(foc)._move_one(31626)
        self.assertEqual(len(foc.moves), 3)


    def test_a_slow_start_is_waited_for_not_asked_again(self):
        foc = SlowStartFocuser(34773, delay=45)   # ~9 s at 0.2 s a poll
        self.service(foc)._move_one(31773)
        self.assertEqual(foc.pos, 31773)
        self.assertEqual(foc.moves, [31773])

    def test_a_refused_second_ask_waits_for_the_first_move(self):
        foc = SlowStartFocuser(34773, delay=130)   # slower than the wait: asked again, refused, still arrives
        self.service(foc)._move_one(31773)
        self.assertEqual(foc.pos, 31773)
        self.assertEqual(foc.moves, [31773, 31773])

    def test_a_long_move_goes_in_steps_of_1000_or_less(self):
        """A 3100-step move failed with EAF error 5 (after a slip it can fail beyond ~1000 steps)."""
        foc = ShortStopFocuser(30728, short=0, times=0)
        self.service(foc)._move_to(27594)
        self.assertEqual(foc.pos, 27594)
        self.assertEqual(foc.moves, [29728, 28728, 27728, 27594])
        foc = ShortStopFocuser(30728, short=0, times=0)
        self.service(foc)._move_to(30500)
        self.assertEqual(foc.moves, [30500])


if __name__ == "__main__":
    unittest.main()


class RestoreReadBack(unittest.TestCase):
    """After a failed run the focuser is read back; off = a second try, then said."""

    def _af(self, positions):
        import threading
        from types import SimpleNamespace as NS
        from acave_api import autofocus as afm
        af = object.__new__(afm.AutofocusService)
        af._cancel = threading.Event()
        af.camera = NS(_abort=threading.Event())
        self.moves = []
        af._move = lambda pos, approach=False: self.moves.append(pos)
        seq = iter(positions)
        af.focuser = NS(status=lambda: {"position": next(seq)})
        return af, afm.AfRun(id="t", reason="test")

    def test_back_first_time(self):
        af, run = self._af([31741])
        run.start_position, run.error = 31740, "exposure error"
        af._restore(run)
        self.assertEqual(self.moves, [31740])
        self.assertEqual(run.error, "exposure error")

    def test_still_off_after_two_tries_is_said(self):
        af, run = self._af([30940, 30940])
        run.start_position, run.error = 31740, "exposure error"
        af._restore(run)
        self.assertEqual(self.moves, [31740, 31740])
        self.assertIn("the focuser is at 30940, not back at the start position 31740", run.error)
