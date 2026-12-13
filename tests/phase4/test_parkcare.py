"""Parked for the night: the camera cooler goes off after a while, never mid-frame, never on a short park."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.parkcare import ParkCare, plan_holds_cooler
from acave_devices.errors import ConfigError


class Cam:
    def __init__(self):
        self.cooler, self.capture = True, {"id": "", "state": "idle"}

    def status(self):
        return {"device": "ZWO CCD ASI2600MC Pro", "cooler_on": self.cooler, "capture": dict(self.capture)}

    def set_cooler(self, on, target_c=None):
        self.cooler = on


class ParkCareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now, self.parked, self.cam = 0.0, False, Cam()
        self.pc = ParkCare(Path(self.tmp.name), lambda: self.parked, [self.cam], clock=lambda: self.now)

    def tearDown(self):
        self.tmp.cleanup()

    def tick(self, minutes):
        self.now += minutes * 60
        self.pc.step()

    def test_cooler_off_after_ten_minutes_parked(self):
        """A cooler left running at 42 % for hours, parked under the closed roof."""
        self.parked = True
        self.tick(0)
        self.tick(5)
        self.assertTrue(self.cam.cooler)                  # a short park between targets: still cooling
        self.tick(6)
        self.assertFalse(self.cam.cooler)
        self.assertEqual(self.pc.status()["done"], ["ZWO CCD ASI2600MC Pro cooler"])

    def test_cooling_turned_on_while_parked_is_left_on(self):
        """Cool to target pressed while parked (for darks) must not be switched off minutes later."""
        self.parked = True
        self.tick(0)
        self.tick(11)
        self.assertFalse(self.cam.cooler)                 # the night's cooler: off after the park
        self.cam.cooler = True                            # a person: Cool to target, for darks
        self.tick(1)
        self.tick(30)
        self.assertTrue(self.cam.cooler)
        self.assertEqual(self.pc.status()["kept"], ["ZWO CCD ASI2600MC Pro"])
        self.parked = False                               # a new park starts the rule again
        self.tick(1)
        self.parked = True
        self.tick(0)
        self.tick(11)
        self.assertFalse(self.cam.cooler)

    def test_a_held_cooler_is_never_switched_off_by_park_care(self):
        """Cooled for flats (unparked), then parked by hand: park care must not switch the cooler off ten minutes
        later. A cooler a person turned on goes off only when a person turns it off."""
        self.pc.hold("flats")                             # cooler on, unparked
        self.tick(1)
        self.parked = True                                # a person parks by hand
        self.tick(0)
        self.tick(30)
        self.assertTrue(self.cam.cooler)
        self.assertEqual(self.pc.status()["held"]["by"], "flats")
        self.parked = False                               # unpark/park again: still held
        self.tick(1)
        self.parked = True
        self.tick(0)
        self.tick(30)
        self.assertTrue(self.cam.cooler)
        pc2 = ParkCare(Path(self.tmp.name), lambda: True, [self.cam], clock=lambda: self.now)   # a restart
        self.assertEqual(pc2.held["by"], "flats")
        pc2.step(); self.now += 30 * 60; pc2.step()
        self.assertTrue(self.cam.cooler)
        pc2.release("cooler off (page/API)")              # the person turns it off: the old rule again
        self.cam.cooler = True
        pc3 = ParkCare(Path(self.tmp.name), lambda: True, [self.cam], clock=lambda: self.now)
        self.assertEqual(pc3.held, {})
        pc3.step(); self.now += 11 * 60; pc3.step()
        self.assertFalse(self.cam.cooler)

    def test_a_restart_does_not_forget_a_cooler_turned_on_while_parked(self):
        """Cooled to -20 C while parked, then an update restarted AstroCave: park care must remember and not switch
        the cooler off."""
        self.parked = True
        self.tick(0)
        self.tick(11)
        self.cam.cooler = True                            # a person: cool to -20 C, while parked
        self.tick(1)
        self.pc = ParkCare(Path(self.tmp.name), lambda: self.parked, [self.cam], clock=lambda: self.now)   # restarted
        self.tick(0)
        self.tick(30)
        self.assertTrue(self.cam.cooler)                  # still left on
        self.parked = False                               # unparked: the choice is done with
        self.tick(1)
        again = ParkCare(Path(self.tmp.name), lambda: True, [self.cam], clock=lambda: self.now)
        self.assertEqual(again.kept, [])

    def test_a_running_plan_keeps_it_cooling_even_between_frames(self):
        """The cooler does not turn off in park while darks and bias are taken."""
        running = [True]
        self.pc = ParkCare(Path(self.tmp.name), lambda: self.parked, [self.cam], clock=lambda: self.now,
                           plan_running=lambda: running[0])
        self.parked = True
        self.tick(0)
        for _ in range(12):   # a plan waiting 60 min (between batches, for a start time): the camera idle
            self.tick(5)
            self.assertTrue(self.cam.cooler)
        running[0] = False    # the plan is over: the usual 10 minutes, then off
        self.tick(5)
        self.assertTrue(self.cam.cooler)
        self.tick(6)
        self.assertFalse(self.cam.cooler)

    def test_darks_while_parked_keep_it_cooling(self):
        """Darks and bias are taken parked (under the roof, by day): batches with gaps between them."""
        self.parked = True
        self.tick(0)
        for _ in range(4):                                # 9 min of darks, then a 6 min gap, four times
            self.cam.capture = {"id": "d", "state": "exposing"}
            self.tick(9)
            self.cam.capture = {"id": "d", "state": "done"}
            self.tick(6)
            self.assertTrue(self.cam.cooler)
        self.tick(5)                                      # idle 11 min, parked all along: now off
        self.assertFalse(self.cam.cooler)
        self.assertGreaterEqual(self.pc.status()["camera_idle_min"], 10)

    def test_unparking_resets_and_a_busy_camera_is_left_alone(self):
        self.parked = True
        self.tick(0)
        self.tick(8)
        self.parked = False
        self.tick(1)
        self.parked = True
        self.tick(0)
        self.tick(8)
        self.assertTrue(self.cam.cooler)                  # the clock started again at the new park
        self.cam.capture = {"id": "x", "state": "exposing"}
        self.tick(5)
        self.assertTrue(self.cam.cooler)                  # taking frames (darks under the roof): left on

    def test_switched_off_or_bad_settings(self):
        self.pc.update_settings({"cooler_off_when_parked": False})
        self.parked = True
        self.tick(0)
        self.tick(60)
        self.assertTrue(self.cam.cooler)
        with self.assertRaises(ConfigError):
            self.pc.update_settings({"after_min": -1})
        again = ParkCare(Path(self.tmp.name), lambda: True, [self.cam])
        self.assertFalse(again.settings.cooler_off_when_parked)          # kept across restarts


if __name__ == "__main__":
    unittest.main()


class PlanHoldsCoolerTests(unittest.TestCase):
    """Plan stopped for cloud, mount parked: park care must not switch the cooler off after 10 min."""

    def setUp(self):
        from datetime import datetime, timezone
        self.now = datetime(2026, 11, 24, 3, 0, tzinfo=timezone.utc)

    def st(self, state, left=40, end="2026-11-24T08:30:00Z", stopped="2026-11-24T01:50:00Z"):
        return {"state": state, "frames_left": left, "finished_utc": stopped,
                "plan": {"options": {"end_utc": end}}}

    def test_running_and_waiting_hold(self):
        for state in ("running", "starting", "waiting"):
            self.assertTrue(plan_holds_cooler(self.st(state), self.now))

    def test_stopped_mid_night_holds_until_the_end_time(self):
        self.assertTrue(plan_holds_cooler(self.st("stopped"), self.now))
        self.assertTrue(plan_holds_cooler(self.st("failed"), self.now))
        self.assertFalse(plan_holds_cooler(self.st("stopped", end="2026-11-24T02:00:00Z"), self.now))

    def test_stopped_without_end_time_holds_twelve_hours(self):
        self.assertTrue(plan_holds_cooler(self.st("stopped", end=""), self.now))
        self.assertFalse(plan_holds_cooler(self.st("stopped", end="", stopped="2026-11-23T13:00:00Z"), self.now))

    def test_done_or_nothing_left_lets_go(self):
        self.assertFalse(plan_holds_cooler(self.st("done"), self.now))
        self.assertFalse(plan_holds_cooler(self.st("stopped", left=0), self.now))
        self.assertFalse(plan_holds_cooler({"state": "idle"}, self.now))

    def loaded(self, kinds=("light",), start=""):
        return {"state": "idle", "frames_left": 30, "plan": {"options": {"start_utc": start, "end_utc": ""},
                "targets": [{"enabled": True, "rows": [{"kind": k, "enabled": True} for k in kinds]}]}}

    def test_loaded_plan_holds_at_night_only(self):
        # at night with planned sessions the cooler stays on when parked; otherwise off
        self.assertTrue(plan_holds_cooler(self.loaded(), self.now, sun_alt_deg=-30.0))
        self.assertFalse(plan_holds_cooler(self.loaded(), self.now, sun_alt_deg=20.0))
        self.assertFalse(plan_holds_cooler(self.loaded(), self.now))          # Sun unknown: no hold

    def test_planned_darks_hold_by_day(self):
        self.assertTrue(plan_holds_cooler(self.loaded(("dark", "bias")), self.now, sun_alt_deg=30.0))
        self.assertFalse(plan_holds_cooler(self.loaded(("dark", "light")), self.now, sun_alt_deg=30.0))

    def test_midday_session_about_to_start_holds(self):
        self.assertTrue(plan_holds_cooler(self.loaded(start="2026-11-24T03:40:00Z"), self.now, sun_alt_deg=40.0))
        self.assertFalse(plan_holds_cooler(self.loaded(start="2026-11-24T06:00:00Z"), self.now, sun_alt_deg=40.0))

    def test_finished_plan_lets_go_even_at_night(self):
        self.assertFalse(plan_holds_cooler(self.st("done"), self.now, sun_alt_deg=-30.0))

    def test_park_care_keeps_the_cooler_for_a_stopped_plan(self):
        with tempfile.TemporaryDirectory() as d:
            cam, now = Cam(), [0.0]
            st = self.st("stopped")
            pc = ParkCare(Path(d), lambda: True, [cam], clock=lambda: now[0],
                          plan_running=lambda: plan_holds_cooler(st, self.now))
            for _ in range(8):
                now[0] += 600
                pc.step()
            self.assertTrue(cam.cooler)
