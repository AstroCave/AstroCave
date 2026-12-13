"""Meridian flip during Autorun: stop at the meridian when off; wait, flip, centre, guide again when on."""

from __future__ import annotations

import unittest

import _path  # noqa: F401
from acave_api import astro
from acave_api.camera import CameraService
from acave_api.center import CenterService
from acave_api.flip import FlipService
from fake_rig import CAM, FakeRigServer
from helpers import MountFixture, wait


class FakeGuide:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self._phase = "guiding"

    def phase(self) -> str:
        return self._phase

    def guide(self, on: bool, recalibrate: bool = False) -> None:
        self.calls.append(("guide", on, recalibrate))
        self._phase = "guiding" if on else "stopped"

    def guide_and_settle(self, timeout_s, cancelled, progress=None, recalibrate=False) -> str:
        self.guide(True, recalibrate=recalibrate)
        return self.wait_settled(timeout_s, cancelled, progress)

    def wait_settled(self, timeout_s, cancelled, progress=None) -> str:
        self.calls.append(("settle",))
        self.timeouts = getattr(self, "timeouts", []) + [timeout_s]
        if progress:
            progress("PHD2 settling: 0.40 px from the lock position (3 s of up to 240 s)")
        return ""


class FlipTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"pier_follows_ha": True, "dec": 30.0}, server_cls=FakeRigServer)
        self.f.cfg.data_dir, self.f.cfg.camera.min_free_mb = self.f.tmp / "data", 0
        self.srv = self.f.server
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.solved = 0
        self.centerer = CenterService(self.f.cfg, self.f.mount, self.cam, solver=self.solver)
        self.centerer.update_settings({"exposure_s": 0.05})
        self.guide = FakeGuide()
        self.flip = FlipService(self.f.cfg, self.f.mount, self.cam, self.centerer, self.guide)
        self.flip.settings.margin_s = 20.0   # a frame must end 20 s before the limit
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="camera")
        self.f.mount.unpark()

    def tearDown(self):
        self.f.close()

    def solver(self, path, ra_deg, dec_deg, radius):
        self.solved += 1
        eod = self.srv.mount("EQUATORIAL_EOD_COORD").values
        ra, dec = astro.precess_to_j2000(eod["RA"], eod["DEC"], astro.now())
        return {"ra_deg": ra * 15, "dec_deg": dec, "scale_arcsec_px": 1.1, "rotation_deg": 0.0}

    def go_to_ha(self, ha_hours: float) -> None:
        ra = astro.ra_from_ha(astro.now(), 290.0, ha_hours)
        op = self.f.mount.goto(ra, 30.0, confirm=True, label="M 1", wait=True)
        self.assertEqual(op.state, "done", op.error)

    def gotos(self) -> int:
        return len(self.f.sent("EQUATORIAL_EOD_COORD"))

    def test_off_stops_the_autorun_at_the_meridian(self):
        self.flip.settings.enabled = False   # on by default: this test is about "off"
        self.go_to_ha(-0.003)   # 11 s before the meridian, looking east
        self.assertTrue(self.srv.mount("TELESCOPE_PIER_SIDE").values["PIER_WEST"])
        cap = self.cam.expose(0.05, save="autorun", target="M 1", count=3, wait=True)
        self.assertEqual(cap.state, "failed")
        self.assertIn("meridian", cap.error)
        self.assertEqual(cap.saved, 0)
        self.assertEqual(self.gotos(), 1)   # nothing moved

    def test_flips_centres_and_guides_again(self):
        self.flip.update_settings({"enabled": True, "flip_after_min": 0.5})
        self.flip.settings.flip_after_min = 0.02   # 1.2 s past the meridian (tests only)
        self.go_to_ha(-0.0005)
        cap = self.cam.expose(0.05, save="autorun", target="M 1", count=2, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(cap.saved, 2)
        self.assertEqual(self.flip.flips, 1)
        self.assertEqual(self.flip.run.state, "done")
        self.assertTrue(self.srv.mount("TELESCOPE_PIER_SIDE").values["PIER_EAST"])   # the other side now
        self.assertEqual(self.gotos(), 2)
        self.assertGreaterEqual(self.solved, 1)
        self.assertEqual(self.guide.calls, [("guide", False, False), ("guide", True, False), ("settle",)])
        self.assertEqual(self.guide.timeouts, [240.0])                     # no recalibration: the normal wait
        self.assertEqual(self.cam.capture.id, cap.id)   # the page shows the Autorun again

    def test_no_flip_when_already_west(self):
        self.flip.update_settings({"enabled": True})
        self.go_to_ha(0.2)
        cap = self.cam.expose(0.05, save="autorun", target="M 1", count=2, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(self.flip.flips, 0)
        self.assertEqual(self.gotos(), 1)

    def test_stop_while_waiting_cancels(self):
        self.flip.update_settings({"enabled": True, "flip_after_min": 5})
        self.go_to_ha(-0.001)
        cap = self.cam.expose(0.05, save="autorun", target="M 1", count=2)
        wait(lambda: self.flip.run.state == "waiting", what="the flip to wait for the meridian")
        self.assertIn("flip in", self.flip.run.step)
        self.assertTrue(self.flip.status()["outlook"]["flip_ahead"])
        self.cam.abort()
        wait(lambda: cap.state == "aborted", what="the Autorun to stop")
        self.assertEqual(self.flip.run.state, "cancelled")
        self.assertEqual(self.gotos(), 1)

    def test_check_runs_after_holds(self):
        """A hold before the frame (weather, satellites, dither) can bring the meridian close: checked after it."""
        self.flip.settings.enabled = False   # with flip off the Autorun must stop (on by default)
        self.go_to_ha(-0.02)   # 72 s before the meridian: fine when the hooks start
        self.cam.before_frame.append(lambda dev, cap: self.go_to_ha(-0.003) or False)   # the "hold" ends 11 s before
        cap = self.cam.expose(0.05, save="autorun", target="M 1", count=1, wait=True)
        self.assertEqual(cap.state, "failed")
        self.assertIn("meridian", cap.error)
        self.assertEqual(cap.saved, 0)

    def test_frame_running_into_the_limit_is_stopped_then_flipped_and_retaken(self):
        self.flip.update_settings({"enabled": True, "flip_after_min": 0.5, "guard_s": 10})
        self.flip.settings.flip_after_min = 0.02
        real = self.flip.before_frame
        calls = []

        def misses_once(dev, cap):   # e.g. a clock error: the first check lets a frame start too late
            calls.append(1)
            return False if len(calls) == 1 else real(dev, cap)

        self.cam.last_check[:] = [misses_once]
        self.go_to_ha(-12.5 / 3600)   # 12.5 s before the mount stops tracking
        cap = self.cam.expose(4.0, save="autorun", target="M 1", count=1, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(cap.saved, 1)                   # the stopped frame was not kept; its retake was
        self.assertEqual(self.flip.flips, 1)
        self.assertTrue(self.srv.mount("TELESCOPE_PIER_SIDE").values["PIER_EAST"])
        self.assertEqual(len(list((self.f.tmp / "data").rglob("Light_M 1_*.fit"))), 1)

    def test_manual_frame_into_the_limit_is_stopped(self):
        self.flip.update_settings({"guard_s": 10})
        self.go_to_ha(-12.5 / 3600)
        cap = self.cam.expose(4.0, save="preview", target="M 1", wait=True)
        self.assertEqual(cap.state, "failed")
        self.assertIn("does not trail", cap.error)

    def test_mount_driver_limit(self):
        self.assertEqual(self.flip.limit_min("ZWO AM5"), 0.0)   # the AM3 here: stops at the meridian
        with self.srv.lock:
            self.srv.mount("MERIDIAN_LIMIT").values["LIMIT"] = 5.0
            self.srv._set("MERIDIAN_LIMIT")  # noqa: SLF001
        wait(lambda: self.f.hub.values("ZWO AM5", "MERIDIAN_LIMIT").get("LIMIT") == 5.0, what="MERIDIAN_LIMIT")
        self.assertEqual(self.flip.limit_min("ZWO AM5"), 20.0)   # 5 deg = 20 minutes
        self.go_to_ha(-0.003)
        cap = self.cam.expose(0.05, save="autorun", target="M 1", count=1, wait=True)
        self.assertEqual(cap.state, "done", cap.error)   # 20 min of tracking left: no stop

class DefaultsTests(unittest.TestCase):
    def test_flip_is_on_by_default(self):
        """Flipping is on by default: a mount left without meridian flips runs into its limit."""
        from acave_api.flip import FlipSettings
        s = FlipSettings()
        self.assertTrue(s.enabled)
        self.assertTrue(s.flip_when_idle)


class WatchingTests(unittest.TestCase):
    """Watching a target (no imaging) past the meridian: without a flip the mount stops itself at its limit."""

    solver, go_to_ha, gotos, tearDown = FlipTests.solver, FlipTests.go_to_ha, FlipTests.gotos, FlipTests.tearDown

    def setUp(self):
        FlipTests.setUp(self)
        self.flip.settings.flip_after_min = 0.02   # 1.2 s past the meridian (tests only)

    def stop_tracking(self):
        tr = self.srv.mount("TELESCOPE_TRACK_STATE")
        tr.values = {"TRACK_ON": False, "TRACK_OFF": True}
        self.srv._set("TELESCOPE_TRACK_STATE")
        wait(lambda: not self.f.mount.status()["tracking"], what="tracking off")

    def ha(self):
        return self.f.mount.status()["position"]["ha_hours"]

    def run_watch(self, timeout=30):
        def step():
            self.flip.check_idle()
            return self.flip.run.state in ("done", "failed")
        wait(step, timeout=timeout, what="flip finished")

    def test_watching_flips_when_switched_on(self):
        self.flip.settings.flip_when_idle = True
        self.go_to_ha(-0.0005)
        self.assertTrue(self.srv.mount("TELESCOPE_PIER_SIDE").values["PIER_WEST"])
        self.assertIn("watch", self.flip.status())                  # the page can warn
        self.run_watch()
        self.assertEqual(self.flip.run.state, "done", self.flip.run.error)
        self.assertTrue(self.srv.mount("TELESCOPE_PIER_SIDE").values["PIER_EAST"])
        self.assertGreaterEqual(self.solved, 1)                    # re-centred, camera taken without an Autorun

    def test_a_person_can_hold_the_automatic_flip(self):
        """Automatic flips while watching are on, but a person must always be able to say no."""
        self.flip.settings.flip_when_idle = True
        self.go_to_ha(-0.0005)
        self.flip.hold(True)
        before = self.gotos()
        wait(lambda: self.ha() > 0.001, timeout=10, what="past the flip point")
        for _ in range(3):
            self.flip.check_idle()
        self.assertEqual((self.flip.run.state, self.gotos()), ("idle", before))   # held: no flip
        self.assertEqual(self.flip.status()["held"]["why"], "you asked not to flip it")
        self.flip.hold(False)                                        # allowed again
        self.run_watch()
        self.assertEqual(self.flip.run.state, "done", self.flip.run.error)

    def test_never_the_same_target_twice_within_the_hour(self):
        self.flip.settings.flip_when_idle = True
        self.go_to_ha(-0.0005)
        self.run_watch()
        self.assertEqual(self.flip.run.state, "done", self.flip.run.error)
        n = self.gotos()
        # whatever made it look due again (a wrong pier side, a clock jump): it holds instead of looping
        w = {"mdev": "ZWO AM5", "pos": {}, "ra": self.flip.run.target["ra_hours"], "dec": self.flip.run.target["dec_deg"],
             "label": "again", "ha": 0.1, "ready_in_min": -1.0, "tracking": True}
        self.flip._watch_state = lambda: w                           # noqa: SLF001
        self.flip.check_idle()
        self.assertEqual(self.gotos(), n)
        self.assertIn("within the hour", self.flip.held["why"])

    def test_mount_stopping_itself_at_its_limit_still_flips(self):
        self.flip.settings.flip_when_idle = True
        self.go_to_ha(-0.0005)
        self.flip.check_idle()                                     # sees it tracking
        wait(lambda: self.ha() > 0.0, timeout=10, what="past the meridian")
        self.stop_tracking()                                       # the mount's own stop at limit 0
        self.run_watch()
        self.assertEqual(self.flip.run.state, "done", self.flip.run.error)
        self.assertTrue(self.srv.mount("TELESCOPE_PIER_SIDE").values["PIER_EAST"])

    def test_not_when_switched_off_or_you_stopped_it_elsewhere(self):
        self.flip.settings.flip_when_idle = False   # on by default: this part is about "off"
        self.go_to_ha(-0.0005)
        self.flip.check_idle()
        wait(lambda: self.ha() > 0.001, timeout=10, what="past the flip point")
        for _ in range(3):
            self.flip.check_idle()
        self.assertEqual((self.flip.run.state, self.gotos()), ("idle", 1))   # off: warns only
        self.assertEqual(self.flip.status()["watch"]["ready_in_min"] <= 0, True)
        # you stopped tracking well before the mount's limit (here 10 min past): left alone even when switched on
        self.flip.settings.flip_when_idle, self.flip.settings.track_past_min = True, 10.0
        self.stop_tracking()
        for _ in range(3):
            self.flip.check_idle()
        self.assertEqual((self.flip.run.state, self.gotos()), ("idle", 1))
        self.assertNotIn("watch", self.flip.status())

    def test_home_park_or_stop_leave_the_mount_alone(self):
        """Past the meridian, with flipping while watching on, Home was once followed by a flip back to
        the old target (the stop at home looked like the mount's own limit stop), three times; Park was refused."""
        self.flip.settings.flip_when_idle = True
        self.go_to_ha(-0.0005)
        wait(lambda: self.ha() > 0.001, timeout=10, what="past the flip point")
        self.assertIsNotNone(self.flip._watch_state())  # noqa: SLF001 - watched: due for a flip
        op = self.f.mount.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        if self.f.mount.status()["tracking"]:
            self.stop_tracking()
        before = self.gotos()
        for _ in range(4):
            self.flip.check_idle()
        self.assertEqual((self.flip.run.state, self.gotos()), ("idle", before))
        self.assertNotIn("watch", self.flip.status())
        # a new Go To: watched again
        self.go_to_ha(-0.0005)
        self.assertIn("watch", self.flip.status())
        # Stop pressed during a slew: left alone too
        self.f.mount.op.state = "cancelled"
        self.assertNotIn("watch", self.flip.status())

    def test_following_the_sun_in_solar_mode(self):
        """The flip's goto was once refused for the Sun limit (solar mode on) and the mount stopped at the
        meridian. It now flips with a solar goto to where the Sun is now, and centres the disk without plate solving."""
        self.flip.settings.flip_when_idle = True
        ra = astro.ra_from_ha(astro.now(), 290.0, -0.0005)
        op = self.f.mount.goto(ra, 30.0, confirm=True, label="the Sun", wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.f.mount.sun_ok = lambda: True
        asked, after, real = [], [], self.f.mount.goto

        def goto(*a, **k):
            asked.append(k.get("sun_ok"))
            return real(*a, **k)
        self.f.mount.goto = goto
        self.flip.sun_radec = lambda: (astro.ra_from_ha(astro.now(), 290.0, 0.0), 30.0)
        self.flip.sun_after = lambda: after.append(1)
        self.run_watch()
        self.assertEqual(self.flip.run.state, "done", self.flip.run.error)
        self.assertEqual(asked, [True])                              # a solar goto
        self.assertEqual(after, [1])                                 # solar tracking + Sun centring
        self.assertEqual(self.solved, 0)                             # no plate solve of the Sun

    def test_following_the_moon(self):
        """A flip following the Moon once plate-solved it and left
        sidereal tracking. It now goes to where the Moon is now, sets lunar tracking again, and does not solve."""
        self.flip.settings.flip_when_idle = True
        ra = astro.ra_from_ha(astro.now(), 290.0, -0.0005)
        op = self.f.mount.goto(ra, 10.0, confirm=True, label="the Moon", wait=True)
        self.assertEqual(op.state, "done", op.error)
        asked, after, real = [], [], self.f.mount.goto

        def goto(*a, **k):
            asked.append((round(a[1], 3), k.get("sun_ok")))
            return real(*a, **k)
        self.f.mount.goto = goto
        self.flip.moon_radec = lambda: (astro.ra_from_ha(astro.now(), 290.0, 0.0), 10.2)   # it moved a little
        self.flip.moon_after = lambda: after.append("lunar")
        self.run_watch()
        self.assertEqual(self.flip.run.state, "done", self.flip.run.error)
        self.assertEqual(asked, [(10.2, False)])                     # to where the Moon is now, not a solar goto
        self.assertEqual(after, ["lunar"])                           # lunar tracking again
        self.assertEqual(self.solved, 0)                             # no plate solve of the Moon

    def test_flip_now_on_request(self):
        from acave_devices.errors import DeviceError
        self.go_to_ha(-0.0005)                                      # 2 s before the meridian
        self.flip.check_idle()
        with self.assertRaisesRegex(DeviceError, "confirming"):
            self.flip.flip_now(False)
        with self.assertRaisesRegex(DeviceError, "not far enough past"):
            self.flip.flip_now(True)
        wait(lambda: self.ha() > 0.0004, timeout=10, what="past the flip point")
        self.flip.flip_now(True)
        wait(lambda: self.flip.run.state in ("done", "failed"), timeout=30, what="flip")
        self.assertEqual(self.flip.run.state, "done", self.flip.run.error)


if __name__ == "__main__":
    unittest.main()
