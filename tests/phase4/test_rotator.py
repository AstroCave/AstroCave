"""Camera rotator (ZWO CAA as indi_asi_rotator): cable-safe routing, refusals, done-means-done, framing."""

from __future__ import annotations

import threading
import unittest

import _path  # noqa: F401
from acave_api import rotator as rotmod
from acave_api.rotator import RotatorService, wrap180
from acave_devices.errors import ConfigError, DeviceError
from fake_rig import ROT, FakeRigServer
from helpers import MountFixture, wait


class Cap:
    state = "idle"


class Cam:
    def __init__(self):
        self.capture, self.last_check = Cap(), []


class Sky:
    """What plate solving would say: sky = sign * rotator + offset (+180 on the other pier side)."""

    def __init__(self, server, sign=-1, offset=40.0):
        self.server, self.sign, self.offset, self.calls = server, sign, offset, 0

    def __call__(self):
        self.calls += 1
        pier = self.server.mount("TELESCOPE_PIER_SIDE").values
        flip = 180.0 if pier["PIER_WEST"] else 0.0
        return {"rotation_deg": (self.sign * self.server.rot_angle() + self.offset + flip) % 360}


class RotatorTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"rotator": True}, server_cls=FakeRigServer)
        wait(lambda: self.f.hub.values(ROT, "ABS_ROTATOR_ANGLE"), what="rotator")
        self.srv = self.f.server
        self.cam = Cam()
        self.sky = Sky(self.srv)
        self.r = RotatorService(self.f.hub, self.f.cfg, self.cam, self.f.mount, self.sky)

    def tearDown(self):
        self.r.stop()
        self.f.close()

    def sent(self, name):
        return [v for d, n, v in self.srv.world.log if d == ROT and n == name]

    def test_found_without_configuration_and_status(self):
        st = self.r.status()
        self.assertEqual((st["device"], st["angle"], st["moving"], st["temperature_c"]), (ROT, 10.0, False, 7.5))

    def test_never_turns_through_the_cable_cut(self):
        # at 10 deg, going to 350: the short way crosses 0 (the cut); AstroCave goes the long way, in steps
        with self.assertRaises(DeviceError):
            self.r.move_to(350, confirm=False)                  # needs confirming
        run = self.r.move_to(350, confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertAlmostEqual(self.srv.rot_angle(), 350.0, places=3)
        self.assertEqual(len(self.sent("ABS_ROTATOR_ANGLE")), 4)       # 340 deg in steps of at most 90
        self.assertFalse([a for a in self.srv.rot_path if a < 9.9 or a > 350.1])  # never near 0 on the way

    def test_outside_the_allowed_range_or_while_exposing_is_refused(self):
        self.r.update_settings({"cut_deg": 0, "min_deg": 0, "max_deg": 270})
        with self.assertRaisesRegex(DeviceError, "allowed range"):
            self.r.move_to(300, confirm=True)
        self.cam.capture.state = "exposing"
        with self.assertRaisesRegex(DeviceError, "exposing"):
            self.r.move_to(100, confirm=True)
        self.assertEqual(self.sent("ABS_ROTATOR_ANGLE"), [])
        for bad in ({"min_deg": 300, "max_deg": 100}, {"step_deg": 200}, {"after_flip": "spin"}, {"x": 1}):
            with self.assertRaises(ConfigError):
                self.r.update_settings(bad)
        with self.assertRaises(ConfigError):
            self.r.move_to(float("nan"), confirm=True)

    def test_driver_refusal_and_a_stuck_rotator_fail_clearly(self):
        self.srv.dev(ROT, "ROTATOR_LIMITS").values["ROTATOR_LIMITS_VALUE"] = 200.0   # the CAA's max degree
        run = self.r.move_to(250, confirm=True, wait=True)
        self.assertEqual(run.state, "failed")
        self.assertIn("refused", run.error)
        self.srv.dev(ROT, "ABS_ROTATOR_ANGLE").state = "Ok"
        self.srv.rot_stuck = True
        old = rotmod.STALL_S
        rotmod.STALL_S = 1.0
        try:
            run = self.r.move_to(60, confirm=True, wait=True)
        finally:
            rotmod.STALL_S = old
        self.assertEqual(run.state, "failed")
        self.assertIn("status unknown", run.error)                      # never "done" on a guess

    def test_stop_and_the_autorun_waits_for_a_move(self):
        self.srv.rot_speed = 20.0
        run = self.r.move_to(150, confirm=True)
        wait(lambda: self.r._moving.is_set(), what="moving")  # noqa: SLF001
        started = threading.Event()
        threading.Thread(target=lambda: (self.cam.last_check[0]("cam", None), started.set()), daemon=True).start()
        self.assertFalse(started.wait(0.5))                             # the frame waits for the rotator
        self.r.stop()
        wait(lambda: run.state != "running", what="stopped")
        self.assertEqual(run.state, "cancelled")
        self.assertTrue(self.sent("ROTATOR_ABORT_MOTION"))
        self.assertTrue(started.wait(2))                                # and goes once it has stopped

    def test_calibrate_then_frame_to_a_sky_angle_mirror_reversed(self):
        run = self.r.frame(100, confirm=True, wait=True)                # calibrates first (two solves)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(self.r.cal.sign, -1)                           # a diagonal/mirror: reversed
        self.assertAlmostEqual(abs(wrap180(self.sky()["rotation_deg"] - 100)), 0, delta=0.5)
        self.assertEqual(self.r.status()["sky_deg"], 100.0)
        # the camera slips 2 deg in its clamp: framing notices on the sky and corrects
        self.sky.offset += 2.0
        run = self.r.frame(130, confirm=True, wait=True)
        self.assertEqual(run.state, "done", run.error)
        self.assertEqual(len(run.tries), 2)
        self.assertAlmostEqual(abs(wrap180(self.sky()["rotation_deg"] - 130)), 0, delta=0.5)
        again = RotatorService(self.f.hub, self.f.cfg, Cam(), self.f.mount, self.sky)   # kept across restarts
        self.assertEqual((again.cal.sign, again.last_sky), (-1, 130.0))

    def test_meridian_flip_keeps_the_mapping_and_can_restore_the_framing(self):
        self.r.frame(100, confirm=True, wait=True)
        before = self.srv.rot_angle()
        pier = self.srv.mount("TELESCOPE_PIER_SIDE")
        pier.values = {"PIER_WEST": True, "PIER_EAST": False}                # the flip
        self.srv._set("TELESCOPE_PIER_SIDE")  # noqa: SLF001
        wait(lambda: self.f.mount.status()["position"]["pier_side"] == "PIER_WEST", what="pier side")
        self.assertEqual(self.r.after_flip(), "")                        # default: leave it
        self.assertAlmostEqual(self.r.status()["sky_deg"], 280.0, delta=0.5)  # the picture turned 180
        self.r.update_settings({"after_flip": "restore"})
        note = self.r.after_flip()
        self.assertIn("same framing", note)
        self.assertAlmostEqual(abs(wrap180(self.srv.rot_angle() - before)), 180, delta=0.5)
        self.assertAlmostEqual(self.r.status()["sky_deg"], 100.0, delta=0.5)

    def test_reversing_the_direction_voids_the_sky_calibration_and_dial_shows_the_reach(self):
        self.r.frame(100, confirm=True, wait=True)
        st = self.r.status()
        self.assertEqual(len(st["sky_allowed"]), 180)                       # every 2 deg, for the framing dial
        self.assertTrue(all(st["sky_allowed"]))                             # full 0-360 range: all reachable
        self.r.update_settings({"cut_deg": 0, "min_deg": 0, "max_deg": 180})
        self.assertIn(False, self.r.status()["sky_allowed"])                 # half the sky angles out of reach
        rev = self.srv.dev(ROT, "ROTATOR_REVERSE")
        rev.values = {"INDI_ENABLED": not rev.values.get("INDI_ENABLED", False),
                      "INDI_DISABLED": bool(rev.values.get("INDI_ENABLED", False))}
        self.srv._push(ROT, "ROTATOR_REVERSE")  # noqa: SLF001
        wait(lambda: self.r.status()["cal"] is None, what="calibration voided")

    def test_sync_clears_the_sky_calibration(self):
        self.r.frame(100, confirm=True, wait=True)
        self.r.sync(0)
        wait(lambda: self.srv.rot_angle() == 0.0, what="sync")
        self.assertIsNone(self.r.cal)


class PlanAndApiTests(unittest.TestCase):
    def test_plan_target_with_a_camera_angle(self):
        from acave_api.sequence import Plan, SequenceService, Target, check
        p = Plan(targets=[Target(name="M 31", ra_hours=0.7, dec_deg=41.3, rotation_deg=400.0)])
        with self.assertRaises(ConfigError):
            check(p)
        f = MountFixture()
        try:
            from unittest import mock
            seq = SequenceService(f.cfg, f.mount, mock.MagicMock(), mock.MagicMock())
            calls = []

            class Rot:
                def find(self):
                    return "ZWO CAA"

                def frame(self, sky, confirm=False, wait=False):
                    calls.append((sky, confirm, wait))

                    class R:
                        state, error = "done", ""
                    return R()
            seq.rotator = Rot()
            seq._frame(Target(name="M 31", rotation_deg=37.0))  # noqa: SLF001
            self.assertEqual(calls, [(37.0, True, True)])
        finally:
            f.close()

    def test_api(self):
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        f = MountFixture({"rotator": True}, server_cls=FakeRigServer)
        try:
            wait(lambda: f.hub.values(ROT, "ABS_ROTATOR_ANGLE"), what="rotator")
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            self.assertEqual(c.get("/api/rotator").json()["device"], ROT)
            self.assertEqual(c.post("/api/rotator/move", json={"angle": 90}).status_code, 409)   # not confirmed
            self.assertEqual(c.post("/api/rotator/move", json={"angle": "x"}).status_code, 400)
            f.server.rot_speed = 10.0
            r = c.post("/api/rotator/move", json={"angle": 90, "confirm": True})
            self.assertEqual(r.json()["state"], "running", r.text)
            c.post("/api/mount/stop")                                   # STOP stops the rotator too
            wait(lambda: c.get("/api/rotator").json()["run"]["state"] == "cancelled", what="cancelled")
            self.assertEqual(c.get("/api/status").json()["rotator"]["device"], ROT)
            self.assertEqual(c.post("/api/rotator/settings", json={"after_flip": "restore"}).json()["after_flip"],
                             "restore")
        finally:
            f.close()

    def test_the_last_camera_field_is_used_when_the_camera_is_away(self):
        """The sky map must keep the camera outline with no camera connected (or no angle known)."""
        import json
        from pathlib import Path
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        f = MountFixture()
        try:
            (Path(f.cfg.state_dir) / "camera_field.json").write_text(
                json.dumps({"width_deg": 3.88, "height_deg": 2.59, "angle_deg": 85.8}))
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            cf = c.get("/api/status").json()["camera_field"]
            self.assertEqual((cf["width_deg"], cf["height_deg"], cf["angle_deg"]), (3.88, 2.59, 85.8))
            self.assertEqual(cf["angle_source"], "last known")
            self.assertIn("camera not connected", cf["size_source"])
        finally:
            f.close()


if __name__ == "__main__":
    unittest.main()
