import json
import threading
import time
import unittest
from unittest import mock

import _path  # noqa: F401
from acave_devices.errors import ConfigError, DeviceError
from acave_api.mount import MountService
from fake_indiserver import _vec
from fake_mount import FakeMountServer
from helpers import MountFixture, wait


class MountTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture()
        self.m, self.srv = self.f.mount, self.f.server

    def tearDown(self):
        self.f.close()

    def eod(self):
        return self.srv.mount("EQUATORIAL_EOD_COORD").values

    def test_clock_set_from_pi_on_connect(self):
        sent = self.f.sent("TIME_UTC")
        self.assertEqual(len(sent), 1)
        self.assertRegex(sent[0]["UTC"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$")
        self.assertRegex(sent[0]["OFFSET"], r"^-?\d+\.\d\d$")

    def test_site_sent_with_the_clock(self):
        """A ZWO mount without its site and time refuses gotos ("not synced"): both go on connect."""
        site = self.f.sent("GEOGRAPHIC_COORD")
        self.assertEqual(len(site), 1)
        self.assertAlmostEqual(float(site[0]["LAT"]), float(self.srv.mount("GEOGRAPHIC_COORD").values["LAT"]))

    def test_clock_set_again_when_another_app_changes_the_zone(self):
        from datetime import datetime

        from fake_indiserver import MOUNT, _vec
        local = datetime.now().astimezone().utcoffset().total_seconds() / 3600.0
        p = self.srv.world.devices[MOUNT]["TIME_UTC"]
        p.values = {"UTC": "2026-10-25T00:08:03", "OFFSET": f"{local - 1:.2f}"}   # the ZWO app's standard-time zone
        self.srv._broadcast(_vec("set", MOUNT, "TIME_UTC", p))
        wait(lambda: len(self.f.sent("TIME_UTC")) == 2, what="clock set again")
        self.assertAlmostEqual(float(self.f.sent("TIME_UTC")[1]["OFFSET"]), local)

    def test_clock_set_again_after_mount_power_loss(self):
        from fake_indiserver import MOUNT, _vec
        p = self.srv.world.devices[MOUNT]["TIME_UTC"]
        p.values = {"UTC": "2000-01-01T00:07:52", "OFFSET": "0.00"}   # the mount restarted without power
        self.srv._broadcast(_vec("set", MOUNT, "TIME_UTC", p))
        wait(lambda: len(self.f.sent("TIME_UTC")) == 2, what="clock set again")
        self.assertTrue(self.f.sent("TIME_UTC")[1]["UTC"].startswith("20"))
        self.assertFalse(self.f.sent("TIME_UTC")[1]["UTC"].startswith("2000"))

    def test_status(self):
        st = self.m.status()
        self.assertEqual(st["device"], "ZWO AM5")
        self.assertTrue(st["connected"])
        self.assertAlmostEqual(st["position"]["dec_deg"], 40.0)
        self.assertEqual(st["position"]["pier_side"], "PIER_EAST")
        from acave_api import astro as _astro
        r2000, d2000 = _astro.precess_to_j2000(st["position"]["ra_hours"], st["position"]["dec_deg"], _astro.now())
        self.assertAlmostEqual(st["position"]["ra_j2000_hours"], r2000, places=4)   # the sky map's frame
        self.assertAlmostEqual(st["position"]["dec_j2000_deg"], d2000, places=3)
        self.assertIsNone(st["park"]["position"])
        self.assertIn("sun", st)
        # The roof controller and the roof script judge "parked" from exactly these fields (2° park
        # tolerance); renaming one would make every roof move abort (or worse). Keep them.
        for k in ("connected", "slewing", "tracking"):
            self.assertIn(k, st)
        self.assertIn("parked", st["park"])
        self.assertIn("alt_deg", st["position"]); self.assertIn("az_deg", st["position"])

    def test_nudge_moves_a_little_and_stops(self):
        dec0 = self.eod()["DEC"]
        self.m.nudge("north", 0.5, "60x")
        self.assertFalse(self.srv.motion_active())
        moved = self.eod()["DEC"] - dec0
        self.assertGreater(moved, 0.05)   # 60x sidereal for 0.5 s ~ 0.125 deg
        self.assertLess(moved, 0.3)
        ns = self.f.sent("TELESCOPE_MOTION_NS")
        self.assertEqual(ns[-1], {"MOTION_NORTH": False, "MOTION_SOUTH": False})
        rate = self.srv.mount("TELESCOPE_SLEW_RATE").values
        self.assertTrue(rate["8x"])  # element "8x" is labelled 60x

    def test_nudge_that_does_not_move_is_reported(self):
        self.srv.frozen = True                 # e.g. still parked inside the mount
        r = self.m.nudge("north", 1.0, "60x")
        self.assertIn("Unpark", r["warning"])
        self.assertLess(r["moved_deg"], 0.01)
        self.assertTrue(any("did not move" in a["text"] for a in self.m.alarms))

    def test_west_nudge_at_the_pole_is_not_a_false_alarm(self):
        from fake_indiserver import MOUNT, _vec
        p = self.srv.world.devices[MOUNT]["EQUATORIAL_EOD_COORD"]
        p.values = {"RA": p.values["RA"], "DEC": 89.99}   # at home: an RA move barely changes the pointing
        self.srv._broadcast(_vec("set", MOUNT, "EQUATORIAL_EOD_COORD", p))
        wait(lambda: abs(self.m.status()["position"]["dec_deg"] - 89.99) < 1e-6, what="at the pole")
        r = self.m.nudge("west", 1.0, "60x")
        self.assertNotIn("warning", r)
        self.assertGreater(r["moved_deg"], 0.05)

    def test_nudge_limits(self):
        with self.assertRaises(ConfigError):
            self.m.nudge("north", 11.0)         # over max_nudge_s
        with self.assertRaises(ConfigError):
            self.m.nudge("north", 1.0, "3000x")  # not one of nudge_rates
        with self.assertRaises(ConfigError):
            self.m.nudge("up", 1.0)
        self.assertEqual(self.f.sent("TELESCOPE_MOTION_NS"), [])

    def test_fast_nudge_refused_near_the_sun(self):
        from fake_indiserver import MOUNT, _vec
        from acave_api import astro as _astro
        self.m.mcfg.sun_avoid_deg = 20.0   # the fixture turns it off
        sra, sdec = _astro.sun_radec(_astro.now())
        p = self.srv.world.devices[MOUNT]["EQUATORIAL_EOD_COORD"]
        p.values = {"RA": sra, "DEC": max(-60.0, min(60.0, sdec + 25.0))}   # 25 deg from the Sun
        self.srv._broadcast(_vec("set", MOUNT, "EQUATORIAL_EOD_COORD", p))
        wait(lambda: abs(self.m.status()["position"]["dec_deg"] - p.values["DEC"]) < 1e-6, what="near the Sun")
        with self.assertRaisesRegex(DeviceError, "from the Sun"):
            self.m.nudge("north", 2.0, "1440x")   # 12 deg either way along Dec: 13 deg from the Sun one way
        self.assertEqual(self.f.sent("TELESCOPE_MOTION_NS"), [])
        self.m.nudge("north", 0.5, "60x")         # slow moves are not checked (at most 0.75 deg)
        self.m.sun_ok = lambda: True              # solar mode: the Sun limit is lifted
        self.m.nudge("north", 0.2, "1440x")

    def test_watchdog_stops_a_runaway_move(self):
        self.m.sleep = lambda s: time.sleep(4.0)  # the caller hangs mid-move
        self.m.nudge("west", 1.0, "1x")
        self.assertTrue(any("time limit" in a["text"] for a in self.m.alarms))
        self.assertTrue(self.f.sent("TELESCOPE_ABORT_MOTION"))

    def test_save_park_and_park_returns_without_home(self):
        pos = self.m.save_park()
        self.assertTrue(self.m.parked)
        self.assertEqual(pos.pier_side, "PIER_EAST")
        saved = json.loads((self.f.tmp / "mount-park.json").read_text())
        saved = saved["mounts"][saved["current"]]                # one reference per mount
        self.assertTrue(saved["parked"])
        self.assertAlmostEqual(saved["position"]["dec_deg"], 40.0)
        with self.assertRaises(DeviceError):
            self.m.nudge("north", 0.5)         # parked: no motion
        self.m.unpark()
        self.m.nudge("north", 1.0, "60x")      # move away a little
        self.assertFalse(self.m.status()["park"]["at_park"])
        op = self.m.park(wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertTrue(self.m.parked)
        st = self.m.status()
        self.assertTrue(st["park"]["at_park"])
        self.assertFalse(st["tracking"])
        self.assertEqual(self.srv.homed, 0)
        self.assertNotIn({"PARK": True, "UNPARK": False}, self.f.sent("TELESCOPE_PARK"))

    def test_park_not_verified_when_mount_lands_elsewhere(self):
        self.m.save_park()
        self.m.unpark()
        self.srv.goto_lands_off_deg = 2.0
        op = self.m.park(wait=True)
        self.assertEqual(op.state, "failed")
        self.assertIn("not verified", op.error)
        self.assertFalse(self.m.parked)

    def test_park_needs_saved_position(self):
        with self.assertRaises(DeviceError):
            self.m.park()

    def test_guard_stops_driver_park_which_goes_home(self):
        self.f.hub.call(lambda c: c.send("ZWO AM5", "TELESCOPE_PARK", {"PARK": True}))  # e.g. another client
        wait(lambda: self.f.sent("TELESCOPE_ABORT_MOTION"), what="guard abort")
        time.sleep(1.0)
        self.assertLess(self.eod()["DEC"], 89.0)  # never reached home
        self.assertTrue(any("HOME" in a["text"] for a in self.m.alarms))

    def test_guard_stops_home(self):
        self.f.hub.call(lambda c: c.send("ZWO AM5", "TELESCOPE_HOME", {"GO": True}))
        wait(lambda: self.f.sent("TELESCOPE_ABORT_MOTION"), what="guard abort")
        time.sleep(1.0)
        self.assertLess(self.eod()["DEC"], 89.0)

    def test_stop_cancels_park(self):
        self.srv.slew_s = 2.0
        self.m.save_park()
        self.m.unpark()
        self.m.nudge("south", 0.5, "60x")
        self.m.park()
        wait(lambda: "slewing" in self.m.op.step, what="park slew")
        self.m.stop()
        wait(lambda: self.m.op.state != "running", what="park end")
        self.assertEqual(self.m.op.state, "cancelled")
        self.assertFalse(self.m.parked)

    def test_park_state_survives_restart(self):
        self.m.save_park()
        from acave_api.mount import MountService
        again = MountService(self.f.hub, self.f.cfg)
        self.assertTrue(again.parked)
        self.assertAlmostEqual(again.park_pos.dec_deg, 40.0)


    def test_a_stuck_home_is_stopped_and_the_mount_freed(self):
        """A Home's thread stopped hearing from the driver and held the mount "busy (home)" for
        30 min; the Sun watch was refused. Past its time limit (+2 min) it is failed, said, and the lock freed."""
        from datetime import timedelta
        from acave_api.mount import Operation
        self.assertTrue(self.m._busy.acquire(blocking=False))
        old = (self.m.clock() - timedelta(seconds=self.m.mcfg.park_timeout_s + 300)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.m.op = Operation("home", "running", "moving to home", started_utc=old)
        st = self.m.status()
        self.assertEqual(st["operation"]["state"], "failed")
        self.assertIn("no progress", st["operation"]["error"])
        self.assertFalse(self.m._busy.locked())
        self.m._busy.release()                      # the stuck thread's own late release: ignored
        self.assertTrue(self.m._busy.acquire(blocking=False))
        self.m._busy.release()

    def test_a_running_home_inside_its_time_is_left_alone(self):
        from acave_api.mount import Operation
        self.assertTrue(self.m._busy.acquire(blocking=False))
        self.m.op = Operation("home", "running", "moving to home", started_utc=self.m._utc())
        self.assertEqual(self.m.status()["operation"]["state"], "running")
        self.assertTrue(self.m._busy.locked())
        self.m._busy.release()


class MountParkTests(unittest.TestCase):
    """AstroCave's patched ZWO driver: Park = the mount's own stored park position."""

    def setUp(self):
        self.f = MountFixture({"patched": True})
        self.m, self.srv = self.f.mount, self.f.server

    def tearDown(self):
        self.f.close()

    def test_park_from_far_away_goes_by_home_once_the_roof_is_open(self):
        """The mount's own park from the Sun near the meridian took the long way round."""
        self.m.save_park()
        self.m.unpark()
        for _ in range(3):
            self.m.nudge("south", 2.0, "720x")                   # 18 deg away
        with self.assertRaises(DeviceError) as cm:
            self.m.park(wait=True)                               # Home raises the scope: not without the roof
        self.assertIn("roof is open", str(cm.exception))
        self.assertEqual(self.srv.homed, 0)
        op = self.m.park(wait=True, roof_open=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertEqual(self.srv.homed, 1)                      # home first...
        self.assertIn({"PARK": True, "UNPARK": False}, self.f.sent("TELESCOPE_PARK"))   # ...then the mount's park
        self.assertTrue(self.m.parked)
        self.assertTrue(self.m.status()["park"]["at_park"])

    def test_park_from_home_needs_no_roof_question(self):
        """At Home with the roof closed, Park asked to confirm the roof is open; nothing rises."""
        self.m.save_park()
        self.m.unpark()
        for _ in range(3):
            self.m.nudge("south", 2.0, "720x")
        self.assertEqual(self.m.home(confirm=True, wait=True).state, "done")
        op = self.m.park(wait=True)                              # no roof_open
        self.assertEqual(op.state, "done", op.error)
        self.assertTrue(self.m.parked)

    def test_park_from_home_after_a_reconnect_still_asks(self):
        self.m.save_park()
        self.m.unpark()
        for _ in range(3):
            self.m.nudge("south", 2.0, "720x")
        self.assertEqual(self.m.home(confirm=True, wait=True).state, "done")
        self.m.reconnected = True                                # where it says it points is not trusted
        with self.assertRaises(DeviceError):
            self.m.park(wait=True)

    def test_park_by_home_from_a_mount_the_driver_parked_itself(self):
        """After a failed park the driver had parked the mount on its own; Park (by Home) then failed
        at once with "Cannot home while parked". The driver's park flag is cleared first (no motion), then Home."""
        self.m.save_park()
        self.m.unpark()
        for _ in range(3):
            self.m.nudge("south", 2.0, "720x")
        p = self.srv.mount("TELESCOPE_PARK")
        p.values, p.state = {"PARK": True, "UNPARK": False}, "Ok"   # the driver's own park, behind AstroCave's back
        self.srv._set("TELESCOPE_PARK")   # noqa: SLF001 - the driver tells its clients
        wait(lambda: self.f.hub.values("ZWO AM5", "TELESCOPE_PARK").get("PARK"), what="the driver's park seen")
        op = self.m.park(wait=True, roof_open=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertEqual(self.srv.homed, 1)
        self.assertTrue(self.m.parked)

    def test_a_home_that_is_not_the_pole_stops_the_park(self):
        self.m.save_park()
        self.m.unpark()
        for _ in range(3):
            self.m.nudge("south", 2.0, "720x")
        self.m._go_home = lambda dev: {"dec_deg": 40.0, "alt_deg": 20.0, "az_deg": 10.0}   # noqa: SLF001 - lost
        op = self.m.park(wait=True, roof_open=True)
        self.assertEqual(op.state, "failed")
        self.assertIn("not the pole", op.error)
        self.assertFalse(self.m.parked)
        self.assertNotIn({"PARK": True, "UNPARK": False}, self.f.sent("TELESCOPE_PARK"))
        self.m.nudge("north", 0.2, "1x")                         # the mount is free again

    def test_park_by_the_mounts_own_route_when_asked(self):
        self.m.save_park()
        self.m.unpark()
        for _ in range(3):
            self.m.nudge("south", 2.0, "720x")
        op = self.m.park(wait=True, direct=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertEqual(self.srv.homed, 0)

    def test_method_and_replies_reported(self):
        st = self.m.status()["park"]
        self.assertEqual(st["method"], "mount")
        self.assertEqual(st["mount_replies"]["PARK_STATUS"], "0#")

    def test_park_uses_the_mount_park_and_checks_the_reference(self):
        self.m.save_park()                      # reference = where the mount parks
        self.m.unpark()
        self.assertIn({"PARK": False, "UNPARK": True}, self.f.sent("TELESCOPE_PARK"))  # :Spu# in the driver
        self.m.nudge("south", 1.0, "60x")
        op = self.m.park(wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertIn("by the mount", op.step)
        self.assertTrue(self.m.parked)
        self.assertEqual(self.srv.homed, 0)
        self.assertEqual(self.f.sent("EQUATORIAL_EOD_COORD"), [])   # no goto: the mount drove itself
        self.assertEqual(self.f.sent("TELESCOPE_ABORT_MOTION"), [])  # the guard leaves the mount's park alone

    def test_saving_a_park_position_stores_it_in_the_mount_too(self):
        """Set park here once only moved AstroCave's reference; the mount went on parking at its old spot."""
        self.m.save_park()
        self.m.unpark()
        self.m.nudge("south", 1.0, "60x")
        moved = self.m.save_park()
        self.assertIn({"PARK_CURRENT": True, "PARK_DEFAULT": False, "PARK_WRITE_DATA": False, "PARK_PURGE_DATA": False},
                      self.f.sent("TELESCOPE_PARK_OPTION"))
        eod = self.srv.mount("EQUATORIAL_EOD_COORD").values
        self.assertAlmostEqual(self.srv.mount_park[1], eod["DEC"], places=3)
        self.m.unpark()
        self.m.nudge("north", 1.0, "60x")
        op = self.m.park(wait=True)
        self.assertEqual(op.state, "done", op.error)                     # back at the new one, and verified
        self.assertAlmostEqual(self.m.park_pos.dec_deg, moved.dec_deg)

    def test_a_park_position_the_mount_refuses_is_not_saved(self):
        self.m.save_park()
        before = self.m.park_pos
        self.srv.sp01_reply = "5"                                         # "home first"
        self.m.unpark()
        self.m.nudge("south", 1.0, "60x")
        with self.assertRaisesRegex(DeviceError, "did not take the new park position"):
            self.m.save_park()
        self.assertEqual(self.m.park_pos, before)

    def test_park_here_goes_to_the_point_then_saves_it(self):
        self.m.save_park()
        self.m.unpark()
        with self.assertRaisesRegex(DeviceError, "confirming"):
            self.m.park_here(30.0, 200.0)
        with self.assertRaisesRegex(DeviceError, "no lower than"):
            self.m.park_here(-8.0, 200.0, confirm=True)
        self.m.park_here(-1.0, 200.0, confirm=True)                       # under the Go To limit: a park may be
        wait(lambda: self.m.parked and abs(self.m.park_pos.alt_deg + 1.0) < 0.5, timeout=30, what="new park saved")
        self.assertAlmostEqual(self.m.park_pos.az_deg, 200.0, delta=0.5)
        time.sleep(0.5)                                                   # its file written before the folder goes

    def test_park_from_tracking_stops_tracking_first(self):
        self.m.save_park()
        self.m.unpark()
        self.m.nudge("south", 1.0, "60x")
        self.m.set_tracking(True)
        op = self.m.park(wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertTrue(self.m.status()["park"]["at_park"])

    def test_mount_park_elsewhere_is_not_parked(self):
        self.m.save_park()
        self.m.unpark()
        self.srv.mount_park = (3.0, 30.0)       # the park position stored in the mount changed
        self.m.stopped_elsewhere_after_s, self.m.stopped_elsewhere_still_s = 2.0, 1.0
        op = self.m.park(wait=True)
        self.assertEqual(op.state, "failed")
        self.assertIn("from AstroCave's reference", op.error)
        self.assertIn("Set park here", op.error)
        self.assertFalse(self.m.parked)

    def test_park_without_reference(self):
        op = self.m.park(wait=True, direct=True)  # the mechanics, by the mount's own route
        self.assertEqual(op.state, "done", op.error)
        self.assertIn("no AstroCave reference", op.step)

    def test_stuck_driver_park_state_is_cleared_first(self):
        park = self.srv.mount("TELESCOPE_PARK")
        park.state = "Busy"                     # left "parking" by an earlier, confused run
        self.srv._set("TELESCOPE_PARK")
        wait(lambda: self.f.hub.prop("ZWO AM5", "TELESCOPE_PARK").state == "Busy", what="busy park state")
        op = self.m.park(wait=True, direct=True)  # the mechanics, by the mount's own route
        self.assertEqual(op.state, "done", op.error)
        self.assertTrue(self.f.sent("TELESCOPE_ABORT_MOTION"))

    def test_home_still_guarded(self):
        self.f.hub.call(lambda c: c.send("ZWO AM5", "TELESCOPE_HOME", {"GO": True}))
        wait(lambda: self.f.sent("TELESCOPE_ABORT_MOTION"), what="guard abort")


class CustomParkOptionTests(unittest.TestCase):
    """A fresh install had the ZWO driver's custom park off, so Park meant Home (which can hit a
    moving roof). AstroCave now switches it on once a park position exists, as an option (on by default)."""

    def make(self):
        self.f = MountFixture({"patched": "upstream", "custom": False})
        self.addCleanup(self.f.close)
        self.m, self.srv = self.f.mount, self.f.server

    def custom(self):
        return bool(self.f.hub.values("ZWO AM5", "CUSTOM_PARK_POSITION").get("SET"))

    def test_no_park_position_yet_leaves_it_off(self):
        self.make()
        time.sleep(0.5)
        self.assertFalse(self.custom())
        self.assertFalse(self.m.status()["park"]["custom_park"]["driver"])
        self.assertTrue(self.m.status()["park"]["custom_park"]["option"])

    def test_saving_a_park_position_switches_it_on_and_stores_it_in_the_mount(self):
        self.make()
        self.m.save_park()
        wait(self.custom, what="custom park on")
        self.assertIn({"PARK_CURRENT": True, "PARK_DEFAULT": False, "PARK_WRITE_DATA": False, "PARK_PURGE_DATA": False},
                      self.f.sent("TELESCOPE_PARK_OPTION"))
        self.assertEqual(self.m.status()["park"]["method"], "mount")

    def test_a_saved_park_position_switches_it_on_when_the_option_is_turned_on(self):
        self.make()
        self.m.set_options({"custom_park": False})
        self.m.save_park()
        time.sleep(0.5)
        self.assertFalse(self.custom())                           # off: left as the driver had it
        self.m.set_options({"custom_park": True})
        wait(self.custom, what="custom park switched on by the option")
        again = MountService(self.f.hub, self.f.cfg)              # the choice is kept across restarts
        self.assertTrue(again.options["custom_park"])


class MountOwnStatusTests(unittest.TestCase):
    """The mount's own status replies (AstroCave's lx200am5 0002 patch): a stall stops it, unhomed parks wait."""

    def setUp(self):
        self.f = MountFixture({"patched": True, "status_raw": True})
        self.m, self.srv = self.f.mount, self.f.server

    def tearDown(self):
        self.f.close()

    def reply(self, gu=None, gh=None):
        p = self.srv.mount("MOUNT_STATUS_RAW")
        if gu is not None:
            p.values["GU"] = gu
        if gh is not None:
            p.values["GH"] = gh
        self.srv._set("MOUNT_STATUS_RAW")

    def test_a_mount_the_app_parked_is_shown_and_a_dead_move_says_why(self):
        """Parked by the ZWO app, every move "did not move the mount" with no reason."""
        self.m.unpark()
        self.reply(gu="nGCM000001995")                                     # the mount's own state: 5 = parked
        wait(lambda: self.m.status().get("firmware_parked"), what="firmware park seen")
        self.assertIn("ZWO app", self.m.status()["firmware_park_note"])
        self.srv.app_parked = True                                         # the fake ignores moves, as a real mount did
        out = self.m.nudge("north", 1.0, "20x")
        if out.get("warning"):                                             # the fake may or may not freeze
            self.assertIn("parked itself", out["warning"])

    def test_unpark_releases_the_mounts_own_park_or_warns(self):
        self.m.unpark()
        self.reply(gu="nGCM000001995")
        wait(lambda: self.m.firmware_parked(), what="firmware park seen")
        threading.Timer(1.0, lambda: self.reply(gu="nNGCM000001990")).start()
        self.m.unpark()                                                    # released and checked
        self.assertFalse(self.m.firmware_parked())
        self.reply(gu="nGCM000001995")
        wait(lambda: self.m.firmware_parked(), what="firmware park seen again")
        self.m.unpark()                                                    # not released: a warning, not an error
        self.assertIn("did not release", self.m.alarms[-1]["text"])

    def test_set_park_here_releases_the_mounts_own_park_first(self):
        """Set park here on a mount locked in its own park failed ("TELESCOPE_PARK_OPTION
        reported Alert"). It releases the lock first (nothing moves), then saves."""
        self.m.unpark()
        self.reply(gu="nGCM000001995")
        wait(lambda: self.m.firmware_parked(), what="firmware park seen")
        threading.Timer(1.0, lambda: self.reply(gu="nNGCM000001990")).start()
        self.m.save_park()
        self.assertFalse(self.m.firmware_parked())
        self.assertTrue(self.m.parked)

    def test_the_mounts_own_park_at_the_park_position_counts_as_parked(self):
        """The AM5 said parked and sat 0.01 deg from the park, AstroCave's flag said not parked."""
        self.m.save_park()                     # the park is here
        self.m.unpark()
        self.assertFalse(self.m.parked)
        self.reply(gu="nGCM000001995")          # the mount parks itself here (its own word)
        wait(lambda: self.m.firmware_parked(), what="firmware park seen")
        wait(lambda: self.m.status()["park"]["parked"], what="counted as parked")
        self.assertTrue(self.m.parked)

    def test_unpark_uses_the_network_link_when_the_driver_cannot(self):
        """The ZWO app's own Unpark (":Spu#") over the mount's network link."""
        self.m.unpark()
        self.reply(gu="nGCM000001995")
        wait(lambda: self.m.firmware_parked(), what="firmware park seen")
        sent = []

        def release():
            sent.append(":Spu#")
            self.reply(gu="nNGCM000001990")
            wait(lambda: not self.m.firmware_parked(), what="released")
            return True
        self.m.link_release = release
        self.m.unpark()
        self.assertEqual(sent, [":Spu#"])
        self.assertFalse(self.m.firmware_parked())
        self.assertFalse(any("did not release" in a["text"] for a in self.m.alarms))

    def test_a_parked_mount_moved_by_the_app_no_longer_counts_as_parked(self):
        """The ZWO app took the mount Home and back; AstroCave said parked the whole time."""
        import acave_api.mount as mm
        old_far, mm.PARK_FAR_S = mm.PARK_FAR_S, 0.3   # a far reading must last; short here
        self.addCleanup(setattr, mm, "PARK_FAR_S", old_far)
        self.m.save_park()
        self.m.park(wait=True, roof_open=True)
        self.assertTrue(self.m.parked)
        self.assertTrue(self.m.status()["park"]["parked"])
        p = self.srv.mount("EQUATORIAL_EOD_COORD")                 # the app moves it (not through AstroCave)
        p.values = {"RA": (p.values["RA"] + 3.0) % 24, "DEC": 60.0}
        self.srv._set("EQUATORIAL_EOD_COORD")   # noqa: SLF001
        wait(lambda: not self.m.status()["park"]["parked"], what="no longer parked")
        self.assertIn("no longer counts as parked", self.m.alarms[-1]["text"])

    def test_a_moment_far_from_the_park_does_not_unpark(self):
        """After a restart, the driver's first reading after reconnecting said 126 deg from the
        park for a moment; the mount never moved. A far reading that does not last keeps "parked"."""
        self.m.save_park()
        self.m.park(wait=True, roof_open=True)
        p = self.srv.mount("EQUATORIAL_EOD_COORD")
        was = dict(p.values)
        p.values = {"RA": (was["RA"] + 8.0) % 24, "DEC": 10.0}       # the blip
        self.srv._set("EQUATORIAL_EOD_COORD")   # noqa: SLF001
        time.sleep(0.5)
        self.assertTrue(self.m.status()["park"]["parked"])
        p.values = was                                                # the real reading: at the park
        self.srv._set("EQUATORIAL_EOD_COORD")   # noqa: SLF001
        time.sleep(0.5)
        self.assertTrue(self.m.status()["park"]["parked"])
        self.assertFalse(any("no longer counts as parked" in a["text"] for a in self.m.alarms))

    def test_the_mirror_pose_no_longer_counts_as_parked(self):
        """The parked flag: the park's sky point on the other pier side."""
        import acave_api.mount as mm
        old_far, mm.PARK_FAR_S = mm.PARK_FAR_S, 0.3   # a far reading must last; short here
        self.addCleanup(setattr, mm, "PARK_FAR_S", old_far)
        self.m.save_park()
        self.m.park(wait=True, roof_open=True)
        self.assertTrue(self.m.status()["park"]["parked"])
        want = self.m.park_pos.pier_side
        other = "PIER_WEST" if want == "PIER_EAST" else "PIER_EAST"
        ps = self.srv.mount("TELESCOPE_PIER_SIDE")
        ps.values = {"PIER_WEST": other == "PIER_WEST", "PIER_EAST": other == "PIER_EAST"}
        self.srv._set("TELESCOPE_PIER_SIDE")   # noqa: SLF001
        wait(lambda: not self.m.status()["park"]["parked"], what="no longer parked")
        self.assertIn("mirror pose", self.m.alarms[-1]["text"])

    def _drift(self):
        p = self.srv.mount("EQUATORIAL_EOD_COORD")
        p.values = {"RA": (p.values["RA"] + 0.5) % 24, "DEC": p.values["DEC"]}   # 7.5 deg in hour angle
        self.srv._set("EQUATORIAL_EOD_COORD")   # noqa: SLF001

    def test_a_frozen_reading_does_not_unpark(self):
        """With cables changed, the driver's link broke ("Broken pipe", "Error reading RA/DEC") behind
        "connected"; its last RA stood still and the hour angle ran on with the clock: "moved 5 deg while parked"."""
        self.m.save_park()
        self.m.park(wait=True, roof_open=True)
        dev = self.m.device()
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
        self.m.hub.messages.append({"device": dev, "text": "[ERROR] Serial write error: Write Error: Broken pipe.",
                                    "timestamp": ts})
        self.assertIn("Broken pipe", self.m.link_stale())
        self._drift()
        time.sleep(1.0)
        st = self.m.status()
        self.assertTrue(st["park"]["parked"])
        self.assertIn("not reading the mount", st["stale"])
        self.assertFalse(any("no longer counts as parked" in a["text"] for a in self.m.alarms))
        old = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 600))   # a complaint long ago: not stale
        self.m.hub.messages.clear()
        self.m.hub.messages.append({"device": dev, "text": "[ERROR] Error reading RA/DEC.", "timestamp": old})
        self.assertEqual(self.m.link_stale(), "")

    def test_a_mount_that_says_parked_is_not_moved(self):
        """The mount's own word (parked) wins over an odd reading."""
        self.m.save_park()
        self.m.park(wait=True, roof_open=True)
        self.reply(gu="nGCM000001995")
        wait(lambda: self.m.status().get("firmware_parked"), what="firmware park seen")
        self._drift()
        time.sleep(1.0)
        self.assertTrue(self.m.status()["park"]["parked"])

    def test_status_decoded(self):
        self.reply(gu="NGCM018000291")
        wait(lambda: (self.m.status()["mount_status"] or {}).get("state") == "tracking", what="status read")
        st = self.m.status()["mount_status"]
        self.assertEqual((st["tracking"], st["homed"], st["stalled"], st["mode"]), (True, True, False, "equatorial"))

    def test_a_stall_stops_the_mount_and_waits_for_a_person(self):
        self.m.unpark()
        n = len(self.f.sent("TELESCOPE_ABORT_MOTION"))
        self.reply(gu="NGsCM018000291")                                   # a motor stalled: something in the way
        wait(lambda: self.m.stall is not None, what="stall seen")
        self.assertGreater(len(self.f.sent("TELESCOPE_ABORT_MOTION")), n)  # stopped at once
        self.assertIn("stalled", self.m.alarms[-1]["text"])
        with self.assertRaises(DeviceError):
            self.m.nudge("north", 1.0, "60x")
        with self.assertRaises(DeviceError):
            self.m.park()
        self.reply(gu="nNGCM000000990")
        with self.assertRaises(DeviceError):
            self.m.clear_stall()                                           # needs confirming
        self.m.clear_stall(True)
        self.m.nudge("north", 0.5, "60x")                                  # moves again

    def test_park_is_not_refused_over_the_home_flag(self):
        """:Gh# read 0 with the mount parked after a Home earlier: its meaning is unconfirmed, and a
        refused Park is worse than one checked on arrival."""
        self.m.save_park()
        self.m.unpark()
        self.reply(gh="0")
        wait(lambda: (self.m.status()["mount_status"] or {}).get("home_raw") == "0", what="home flag read")
        op = self.m.park(wait=True)
        self.assertEqual(op.state, "done", op.error)


class MeridianLimitTests(unittest.TestCase):
    """The AM3 stops tracking at its meridian limit and then answers tracking commands with Alert."""

    def setUp(self):
        self.f = MountFixture({"patched": True})
        self.m, self.srv = self.f.mount, self.f.server
        ts = self.srv.mount("TELESCOPE_TRACK_STATE")
        ts.values, ts.state = {"TRACK_ON": False, "TRACK_OFF": True}, "Alert"
        self.srv._set("TELESCOPE_TRACK_STATE")
        orig = self.srv._handle

        def refuse_tracking(conn, tag, a, kids):
            if a.get("name") == "TELESCOPE_TRACK_STATE":
                self.srv.world.log.append((a["device"], a["name"], {}))
                return self.srv._alert("TELESCOPE_TRACK_STATE")
            return orig(conn, tag, a, kids)

        self.srv._handle = refuse_tracking
        wait(lambda: self.f.hub.prop("ZWO AM5", "TELESCOPE_TRACK_STATE").state == "Alert", what="alert seen")

    def tearDown(self):
        self.f.close()

    def test_park_and_home_still_work(self):
        op = self.m.park(wait=True, direct=True)  # the mechanics, by the mount's own route
        self.assertEqual(op.state, "done", op.error)
        self.m.unpark()
        op = self.m.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)

    def test_tracking_refusal_is_explained(self):
        with self.assertRaises(DeviceError) as cm:
            self.m.set_tracking(True)
        self.assertIn("meridian limit", str(cm.exception))


class HomeTests(unittest.TestCase):
    """The user's Home button: confirmed, not stopped by AstroCave's own guard, refused while parked."""

    def setUp(self):
        self.f = MountFixture({"slew_s": 1.0})
        self.m, self.srv = self.f.mount, self.f.server

    def tearDown(self):
        self.f.close()

    def test_needs_confirmation(self):
        with self.assertRaises(DeviceError):
            self.m.home()
        self.assertFalse(self.f.sent("TELESCOPE_HOME"))

    def test_confirmed_home_reaches_home(self):
        self.m.set_tracking(True)
        op = self.m.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertIn("at home", op.step)
        self.assertEqual(self.srv.mount("EQUATORIAL_EOD_COORD").values["DEC"], 90.0)
        self.assertEqual(self.srv.homed, 1)
        self.assertFalse(self.f.sent("TELESCOPE_ABORT_MOTION"))  # the guard left it alone
        self.assertEqual(self.m.alarms, [])
        self.assertIn({"TRACK_ON": False, "TRACK_OFF": True}, self.f.sent("TELESCOPE_TRACK_STATE"))

    def test_guard_is_back_after_home(self):
        self.m.home(confirm=True, wait=True)
        self.f.hub.call(lambda c: c.send("ZWO AM5", "TELESCOPE_HOME", {"GO": True}))  # another program
        wait(lambda: self.f.sent("TELESCOPE_ABORT_MOTION"), what="guard abort")

    def test_refused_while_parked(self):
        self.m.save_park()
        with self.assertRaises(DeviceError):
            self.m.home(confirm=True)

    def test_stop_cancels_home(self):
        op = self.m.home(confirm=True)
        wait(lambda: self.f.sent("TELESCOPE_HOME"), what="home sent")
        self.m.stop()
        wait(lambda: op.state == "cancelled", what="cancelled")
        self.assertLess(self.srv.mount("EQUATORIAL_EOD_COORD").values["DEC"], 89.0)
        time.sleep(0.5)  # the driver's HOME can stay Busy after the abort (it does on the AM5)
        self.assertFalse([a for a in self.m.alarms if "something started" in a["text"]])  # it was AstroCave's own home


class SyncLostTests(unittest.TestCase):
    """A Home and a Park drop the AM3/AM5's sync; when, is kept on disk so the Sun's pointing
    offset is applied to the first Sun Go To after them, across a restart too."""

    def setUp(self):
        self.f = MountFixture({"patched": True})
        self.m, self.srv = self.f.mount, self.f.server

    def tearDown(self):
        self.f.close()

    def test_home_and_park_mark_the_sync_lost_and_it_survives_a_restart(self):
        self.assertEqual(self.m.sync_lost_utc, "")          # unparked, nothing recorded: not known lost
        self.assertEqual(self.m.home(confirm=True, wait=True).state, "done")
        first = self.m.sync_lost_utc
        self.assertTrue(first)
        self.assertEqual(json.loads(self.m.sync_file.read_text())["why"], "Home")
        self.assertEqual(self.m.status()["sync_lost_utc"], first)
        self.m.save_park()
        self.m.unpark()
        for _ in range(3):
            self.m.nudge("south", 2.0, "720x")
        time.sleep(1.1)
        self.assertEqual(self.m.park(wait=True, roof_open=True).state, "done")
        self.assertGreater(self.m.sync_lost_utc, first)
        self.assertEqual(json.loads(self.m.sync_file.read_text())["why"], "Park")
        again = MountService(self.f.hub, self.f.cfg)          # an install / restart
        self.assertEqual(again.sync_lost_utc, self.m.sync_lost_utc)

    def test_a_parked_mount_with_nothing_recorded_counts_as_lost(self):
        self.m.save_park()   # parked here, as a rig is when the release with this is installed
        self.m.sync_file.unlink(missing_ok=True)
        again = MountService(self.f.hub, self.f.cfg)
        self.assertTrue(again.sync_lost_utc)


class StaleHomeServer(FakeMountServer):
    """The driver still shows HOME Busy from a Home finished earlier (it does on the AM5), the mount at rest."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.mount("TELESCOPE_HOME").values["GO"] = True
        self.mount("TELESCOPE_HOME").state = "Busy"


class StaleHomeTests(unittest.TestCase):
    def test_a_left_over_busy_home_is_not_a_new_command(self):
        """An API restart saw HOME still Busy from an earlier Home and stopped the parked mount."""
        f = MountFixture(server_cls=StaleHomeServer)
        try:
            time.sleep(0.5)
            self.assertFalse(f.sent("TELESCOPE_ABORT_MOTION"))
            self.assertFalse([a for a in f.mount.alarms if "something started" in a["text"]])
        finally:
            f.close()


class ParkMethodTests(unittest.TestCase):
    def test_mount_method_needs_patched_driver(self):
        f = MountFixture(park_method="mount")
        try:
            with self.assertRaises(DeviceError):
                f.mount.park()
            self.assertIn("Custom Park on", f.mount.status()["park"]["method_problem"])
        finally:
            f.close()

    def test_upstream_driver_with_custom_park_on_parks_itself(self):
        f = MountFixture({"patched": "upstream"})
        try:
            self.assertEqual(f.mount.status()["park"]["method"], "mount")
            f.mount.unpark()
            op = f.mount.park(wait=True, direct=True)  # the mechanics, by the mount's own route
            self.assertEqual(op.state, "done", op.error)
            self.assertFalse(f.sent("EQUATORIAL_EOD_COORD"))   # the mount's own park, no AstroCave goto
        finally:
            f.close()

    def test_upstream_driver_that_would_go_home_is_not_trusted(self):
        for kw in ({"custom": False}, {"route": "VIA_HOME"}):    # custom park off; previous pin's route via home
            f = MountFixture({"patched": "upstream", **kw})
            try:
                self.assertEqual(f.mount.status()["park"]["method"], "acave", kw)
            finally:
                f.close()

    def test_previous_pin_with_direct_route_is_still_trusted(self):
        f = MountFixture({"patched": "upstream", "route": "DIRECT"})
        try:
            self.assertEqual(f.mount.status()["park"]["method"], "mount")
        finally:
            f.close()

    def test_acave_method_overrides_patched_driver(self):
        f = MountFixture({"patched": True}, park_method="acave")
        try:
            f.mount.save_park()
            f.mount.unpark()
            op = f.mount.park(wait=True)
            self.assertEqual(op.state, "done", op.error)
            self.assertTrue(f.sent("EQUATORIAL_EOD_COORD"))  # AstroCave's own goto
            self.assertEqual(f.mount.status()["park"]["method"], "acave")
        finally:
            f.close()


class HomeAllowedTests(unittest.TestCase):
    def test_guard_off_when_home_is_safe(self):
        f = MountFixture(home_is_safe=True)
        try:
            f.hub.call(lambda c: c.send("ZWO AM5", "TELESCOPE_HOME", {"GO": True}))
            wait(lambda: f.server.mount("EQUATORIAL_EOD_COORD").values["DEC"] == 90.0, what="home")
            self.assertEqual(f.sent("TELESCOPE_ABORT_MOTION"), [])
        finally:
            f.close()


class PerMountParkTests(unittest.TestCase):
    """A different mount on the same rig is checked against the old mount's park reference (here 22.8 deg off)."""

    def setUp(self):
        self.f = MountFixture()
        self.srv, self.m = self.f.server, self.f.mount

    def tearDown(self):
        self.f.close()

    def model(self, name):
        from fake_indiserver import P
        self.srv.world.devices["ZWO AM5"]["MOUNT_FIRMWARE"] = P("Text", {"MODEL": name, "VERSION": "1.8.8"}, perm="ro")
        self.srv._broadcast(_vec("def", "ZWO AM5", "MOUNT_FIRMWARE", self.srv.mount("MOUNT_FIRMWARE")))
        wait(lambda: self.m.mount_key == f"ZWO AM5/{name}", what=f"{name} identified")

    def test_each_mount_keeps_its_own_park_reference(self):
        self.model("AM3")
        am3 = self.m.save_park()
        self.model("AM5")                                       # the other rig's mount on the same Pi
        self.assertIsNone(self.m.park_pos)
        self.assertEqual(self.m.status()["park"]["other_mounts"], ["ZWO AM5/AM3"])
        self.model("AM3")
        self.assertEqual(self.m.park_pos, am3)
        again = MountService(self.f.hub, self.f.cfg)            # kept across restarts
        self.assertEqual(again._refs["ZWO AM5/AM3"]["position"]["ha_hours"], am3.ha_hours)  # noqa: SLF001

    def old_file(self, ha, dec):
        (self.f.cfg.state_dir / "mount-park.json").write_text(json.dumps({"position": {
            "ha_hours": ha, "dec_deg": dec, "pier_side": "PIER_EAST", "alt_deg": 0.4, "az_deg": 337.5,
            "saved_utc": "2026-10-21T20:25:08Z"}, "parked": True}))

    def parked_at_reference(self):
        """Park the fake mount (in its own firmware) where it is, and return that (HA, Dec)."""
        p = self.srv.mount("TELESCOPE_PARK")
        p.values = {"PARK": True, "UNPARK": False}
        self.srv._set("TELESCOPE_PARK")
        wait(lambda: self.f.hub.values("ZWO AM5", "TELESCOPE_PARK").get("PARK"), what="parked")
        pos = self.m._position("ZWO AM5")  # noqa: SLF001
        return pos["ha_hours"], pos["dec_deg"]

    def test_old_reference_goes_to_the_mount_parked_on_it(self):
        ha, dec = self.parked_at_reference()
        self.old_file(ha, dec)
        m = MountService(self.f.hub, self.f.cfg)
        wait(lambda: m.mount_key, what="identified")
        self.assertIsNotNone(m.park_pos)
        self.assertIsNone(m._unclaimed)  # noqa: SLF001

    def test_a_claim_put_off_for_want_of_a_position_is_decided_later(self):
        # The mount had no position on the first pass, and the claim was never tried again
        ha, dec = self.parked_at_reference()
        self.old_file(ha, dec)
        from acave_devices.errors import DeviceError as DE
        real, calls = MountService._position, {"n": 0}
        def late(svc, dev):
            calls["n"] += 1
            if calls["n"] == 1:
                raise DE("no position yet")
            return real(svc, dev)
        with mock.patch.object(MountService, "_position", late):
            m = MountService(self.f.hub, self.f.cfg)
            wait(lambda: m.park_pos is not None, what="claimed on a later pass")
        self.assertIsNone(m._unclaimed)  # noqa: SLF001
        self.assertGreaterEqual(calls["n"], 2)

    def test_old_reference_is_kept_from_a_mount_parked_elsewhere(self):
        ha, dec = self.parked_at_reference()
        self.old_file((ha + 1.5) % 24, dec)                     # 20+ deg away: another mount's park
        m = MountService(self.f.hub, self.f.cfg)
        wait(lambda: m.mount_key, what="identified")
        self.assertIsNone(m.park_pos)
        self.assertIsNotNone(m.status()["park"]["unclaimed"])


if __name__ == "__main__":
    unittest.main()


class DriverCatchUpTests(unittest.TestCase):
    """A Go To a second after Unpark was refused: the driver still said parked."""

    def test_waits_for_the_driver_to_say_unparked(self):
        from types import SimpleNamespace
        from acave_api.mount import MountService
        m = MountService.__new__(MountService)
        reads = {"n": 0}

        def prop(dev, name):
            reads["n"] += 1
            return SimpleNamespace(values={"PARK": reads["n"] < 4}, state="Ok")   # catches up on the 4th look
        m.hub, m.sleep = SimpleNamespace(prop=prop), lambda s: None
        self.assertFalse(m._driver_parked("AM5", wait_s=5.0))
        self.assertGreaterEqual(reads["n"], 4)
        reads["n"] = -10**6                                                       # never catches up
        self.assertTrue(m._driver_parked("AM5", wait_s=0.0))


class PierFlipZone(unittest.TestCase):
    """At a north park (alt -1.9, az 359.7) the RA move ended at HA +11.97 h, not -11.95 h, and the
    mount reported the other pier side: "park not verified". Near HA +-12 h the sky position decides."""

    def mount(self):
        from types import SimpleNamespace
        from acave_api.mount import MountService, ParkPosition
        m = MountService.__new__(MountService)
        m.park_pos = ParkPosition(-11.95, 0.5, "PIER_WEST", -1.5, 359.5, "")
        m.mcfg = SimpleNamespace(park_tolerance_deg=2.0)
        return m

    def test_the_flip_zone_uses_alt_az(self):
        m = self.mount()
        at_park = {"ha_hours": 11.97, "pier_side": "PIER_EAST", "alt_deg": -1.94, "az_deg": 359.7}
        self.assertTrue(m._pier_ok(at_park))   # noqa: SLF001
        elsewhere = {**at_park, "alt_deg": 20.0, "az_deg": 10.0}
        self.assertFalse(m._pier_ok(elsewhere))   # noqa: SLF001

    def test_another_side_away_from_ha_12_is_refused(self):
        m = self.mount()
        self.assertFalse(m._pier_ok({"ha_hours": 6.0, "pier_side": "PIER_EAST", "alt_deg": -1.5, "az_deg": 359.5}))  # noqa: SLF001
        self.assertTrue(m._pier_ok({"ha_hours": 6.0, "pier_side": "PIER_WEST", "alt_deg": 50, "az_deg": 10}))  # noqa: SLF001

    def test_the_mirror_pose_at_the_same_hour_angle_is_not_the_park(self):
        """At the saved hour angle on the other pier side is the mirror pose (scope west
        of the pier: "West side is wrong"; the park is scope east, PIER_WEST). The side may differ only across +-12 h."""
        m = self.mount()
        mirror = {"ha_hours": -11.95, "pier_side": "PIER_EAST", "alt_deg": -1.5, "az_deg": 359.5}
        self.assertFalse(m._pier_ok(mirror))   # noqa: SLF001
        self.assertFalse(m._pier_ok({**mirror, "ha_hours": 12.05 - 24.0}))   # noqa: SLF001  (-11.95 again)
        self.assertTrue(m._pier_ok({**mirror, "ha_hours": 11.97}))   # noqa: SLF001  (crossed the line)
        self.assertTrue(m._pier_ok({**mirror, "pier_side": "PIER_WEST"}))   # noqa: SLF001

    def _route(self, sides, ra_turn=""):
        """_park_axes_on_side with the moves stubbed: each run lands on the next of ``sides``."""
        m = self.mount()
        m.park_pos.ra_turn = ra_turn
        from types import SimpleNamespace
        m.op = SimpleNamespace(step="")
        m._save = lambda: None
        state = {"dec": 90.0, "side": "", "runs": [], "homes": 0}
        def pos(dev):
            return {"ha_hours": -11.95, "dec_deg": state["dec"], "pier_side": state["side"], "alt_deg": -1.5,
                    "az_deg": 359.5}
        def run(dev, force=None):
            way = force or "east"   # unforced, this mount's Home reading turns it east
            state["runs"].append(force)
            state["dec"], state["side"] = 0.5, sides[len(state["runs"]) - 1]
            return way
        def home(dev):
            state["homes"] += 1
            state["dec"], state["side"] = 90.0, ""
            return pos(dev)
        m._position, m._park_by_axes, m._go_home = pos, run, home
        return m, state

    def test_the_wrong_side_goes_home_and_comes_down_the_other_way(self):
        """A morning park came down scope-west (PIER_EAST); it goes back to Home and
        turns the RA axis the other way, and keeps that way for the next park."""
        m, st = self._route(["PIER_EAST", "PIER_WEST"])
        m._park_axes_on_side("AM3")   # noqa: SLF001
        self.assertEqual(st["runs"], [None, "west"])
        self.assertEqual(st["homes"], 1)
        self.assertEqual(m.park_pos.ra_turn, "west")

    def test_the_kept_way_is_used_from_home(self):
        m, st = self._route(["PIER_WEST"], ra_turn="west")
        m._park_axes_on_side("AM3")   # noqa: SLF001
        self.assertEqual(st["runs"], ["west"])
        self.assertEqual(st["homes"], 0)

    def test_both_ways_wrong_stops_at_home(self):
        from acave_api.mount import DeviceError
        m, st = self._route(["PIER_EAST", "PIER_EAST", "PIER_EAST"])
        with self.assertRaises(DeviceError) as e:
            m._park_axes_on_side("AM3")   # noqa: SLF001
        self.assertIn("both ways", str(e.exception))
        self.assertEqual(st["runs"], [None, "west"])

    def test_a_failed_park_releases_the_mounts_own_lock(self):
        """Locked in its own park and "not parked": the page could do nothing."""
        m = self.mount()
        locked = [True]
        m.firmware_parked = lambda dev=None: locked[0]
        m.unpark = lambda: locked.__setitem__(0, False)
        self.assertIn("released", m._release_after_failed_park("AM5"))   # noqa: SLF001
        self.assertFalse(locked[0])
        locked[0] = True
        m.unpark = lambda: None                                          # the lock holds
        self.assertIn("ZWO app", m._release_after_failed_park("AM5"))   # noqa: SLF001


class MountConnectionTests(unittest.TestCase):
    """The mount by USB or its network, as the user chooses."""

    def setUp(self):
        self.f = MountFixture({"patched": True})
        self.m, self.srv = self.f.mount, self.f.server
        self.m.sleep = lambda s: time.sleep(min(s, 0.05))

    def tearDown(self):
        self.f.close()

    def test_switch_to_the_network_and_back_and_the_choice_is_kept(self):
        self.assertEqual(self.m.connection_pref()["via"], "usb")          # the choice, before any is made
        now = self.m.switch_connection("network", "192.168.1.227", 4030, "/dev/zwo-mount")
        self.assertEqual(now["via"], "network")
        self.assertEqual(now["address"], "192.168.1.227:4030")
        self.assertEqual(self.m.connection_pref()["via"], "network")
        self.assertIn("network", self.m.alarms[-1]["text"])
        w = self.srv.world
        w.devices["ZWO AM5"]["DEVICE_BAUD_RATE"].values = {"9600": True, "115200": False}   # as the real driver keeps
        now = self.m.switch_connection("usb", usb_port=w.mount_port_expected)
        self.assertEqual(now["via"], "usb")
        self.assertEqual(self.m.connection_pref()["via"], "usb")

    def test_not_while_tracking_and_not_without_an_address(self):
        self.m.unpark()
        with self.assertRaises(DeviceError):
            self.m.switch_connection("network", "")
        p = self.srv.mount("TELESCOPE_TRACK_STATE")
        p.values = {"TRACK_ON": True, "TRACK_OFF": False}
        self.srv._set("TELESCOPE_TRACK_STATE")   # noqa: SLF001
        wait(lambda: self.f.hub.values("ZWO AM5", "TELESCOPE_TRACK_STATE").get("TRACK_ON"), what="tracking seen")
        with self.assertRaisesRegex(DeviceError, "tracking"):
            self.m.switch_connection("network", "192.168.1.227")


    def test_one_switch_at_a_time(self):
        """The page and the start-up keeper switched at once; the mount was left offline."""
        import threading as _th
        self.m._switch_lock.acquire()
        try:
            with self.assertRaisesRegex(DeviceError, "under way"):
                self.m.switch_connection("network", "192.168.1.227")
        finally:
            self.m._switch_lock.release()
        self.assertEqual(self.m.switch_connection("network", "192.168.1.227")["via"], "network")
        self.assertGreater(self.m.switched_at, 0)
        del _th
