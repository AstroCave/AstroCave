"""A mount that comes back somewhere other than where it last pointed.

A ZWO mount that loses power powers up believing it is at home. A Go To worked out from there can drive the scope
into the mount, so the mount maker's own software asks for Home first after that. Now AstroCave keeps each mount's last position, and a mount that comes back far from
it is refused Go To and Park until it has been homed (AstroCave's Home, or the mount's own software)."""
import unittest
from unittest import mock

import _path  # noqa: F401
from acave_api import astro
from acave_api import mount as mountmod
from acave_devices.errors import DeviceError
from fake_indiserver import MOUNT, _vec
from helpers import MountFixture, wait


class LostPositionTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(mountmod, "POS_SETTLE_S", 0.0)
        p.start()
        self.addCleanup(p.stop)
        self.f = MountFixture({"slew_s": 0.5, "status_raw": True})
        self.addCleanup(self.f.close)
        self.m, self.srv = self.f.mount, self.f.server
        wait(lambda: self.m._last_pos, what="the first position written down")
        self.key = next(iter(self.m._last_pos))

    def come_back_from(self, ha_hours: float, dec_deg: float) -> None:
        """As after losing power: the last position written down is elsewhere, and the mount (re)connects."""
        self.m._last_pos[self.key] = {"ha_hours": ha_hours, "dec_deg": dec_deg, "utc": "2026-11-12T15:10:00Z"}
        self.m._pos_checked_for = ""   # a new connection

    def here(self) -> tuple[float, float]:
        v = self.srv.mount("EQUATORIAL_EOD_COORD").values
        return astro.hour_angle(astro.now(), 290.0, v["RA"]), v["DEC"]

    def test_the_last_position_is_kept_on_disk(self):
        self.assertTrue(self.m.pos_file.exists())
        ha, dec = self.here()
        last = self.m._last_pos[self.key]
        self.assertLess(astro.separation_deg(ha, dec, last["ha_hours"], last["dec_deg"]), 0.3)
        self.assertIsNone(self.m.status()["position_lost"])

    def test_back_where_it_was_is_trusted(self):
        ha, dec = self.here()
        self.come_back_from(ha + 0.05, dec + 0.5)   # tracking for a few minutes, a little off: within 3 deg
        wait(lambda: self.m._pos_checked_for, what="the check")
        self.assertIsNone(self.m.position_lost)

    def test_a_mount_that_lost_its_position_is_refused_go_to_and_park(self):
        """Last on the Sun (HA -1 h, Dec -18), back believing it was at home."""
        self.come_back_from(-1.0, -17.8)
        wait(lambda: self.m.position_lost, what="lost position noticed")
        self.assertGreater(self.m.position_lost["separation_deg"], 3)
        self.assertTrue(any("STOPPED" in a["text"] for a in self.m.alarms))
        with self.assertRaisesRegex(DeviceError, "home it first"):
            self.m.goto(15.19, -17.8, confirm=True, label="the Sun", check_horizon=False)
        with self.assertRaisesRegex(DeviceError, "home it first"):
            self.m.park()
        self.assertFalse(self.f.sent("EQUATORIAL_EOD_COORD"))   # nothing was sent to move it
        self.assertTrue(self.m.status()["position_lost"])

    def test_the_wrong_position_is_not_written_down(self):
        self.come_back_from(-1.0, -17.8)
        wait(lambda: self.m.position_lost, what="lost position noticed")
        import time
        time.sleep(0.5)
        self.assertAlmostEqual(self.m._last_pos[self.key]["ha_hours"], -1.0, places=3)   # still the last trusted one

    def test_homing_with_astrocave_trusts_it_again(self):
        self.come_back_from(-1.0, -17.8)
        wait(lambda: self.m.position_lost, what="lost position noticed")
        op = self.m.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertIsNone(self.m.position_lost)
        ha, _ = self.here()
        ra_south = (self.srv.mount("EQUATORIAL_EOD_COORD").values["RA"] + ha) % 24   # on the meridian, high up
        op = self.m.goto(ra_south, 45.0, confirm=True, check_horizon=False, wait=True)   # allowed again
        self.assertEqual(op.state, "done", op.error)

    def test_homing_with_the_mounts_own_software_trusts_it_again(self):
        """The mount homed from the mount maker's app moves, then reports H (at home)."""
        self.come_back_from(-1.0, -17.8)
        wait(lambda: self.m.position_lost, what="lost position noticed")
        with self.srv.lock:
            eod = self.srv.mount("EQUATORIAL_EOD_COORD")
            eod.values, eod.state = {"RA": eod.values["RA"], "DEC": 90.0}, "Ok"
            self.srv._broadcast(_vec("set", MOUNT, "EQUATORIAL_EOD_COORD", eod))
            st = self.srv.mount("MOUNT_STATUS_RAW")
            st.values = {"GU": "nNHGCM000000990", "GH": "1"}
            self.srv._broadcast(_vec("set", MOUNT, "MOUNT_STATUS_RAW", st))
        wait(lambda: self.m.position_lost is None, what="trusted after the mount's own home")

    def test_a_flag_at_home_without_moving_does_not_count(self):
        """A ZWO mount powered up away from home says H (it believes it is home): that alone proves nothing."""
        self.come_back_from(-1.0, -17.8)
        wait(lambda: self.m.position_lost, what="lost position noticed")
        with self.srv.lock:
            st = self.srv.mount("MOUNT_STATUS_RAW")
            st.values = {"GU": "nNHGCM000000990", "GH": "1"}
            self.srv._broadcast(_vec("set", MOUNT, "MOUNT_STATUS_RAW", st))
        import time
        time.sleep(0.5)
        self.assertIsNotNone(self.m.position_lost)


if __name__ == "__main__":
    unittest.main()


class ReconnectTests(unittest.TestCase):
    """A mount's USB can drop mid-session and come back where it was; a Go To must not be sent without homing first. Now any reconnection means Home before Go To."""

    def setUp(self):
        p = mock.patch.object(mountmod, "POS_SETTLE_S", 0.0)
        p.start()
        self.addCleanup(p.stop)
        self.f = MountFixture({"slew_s": 0.5, "status_raw": True})
        self.addCleanup(self.f.close)
        self.m, self.srv = self.f.mount, self.f.server
        wait(lambda: self.m._last_pos, what="the first position written down")

    def drop_and_return(self):
        for on in (False, True):
            with self.srv.lock:
                conn = self.srv.mount("CONNECTION")
                conn.values = {"CONNECT": on, "DISCONNECT": not on}
                self.srv._broadcast(_vec("set", MOUNT, "CONNECTION", conn))
            import time
            time.sleep(0.4)

    def test_first_connection_is_not_a_reconnection(self):
        self.assertIsNone(self.m.reconnected)
        self.assertGreater(self.m.connected_at, 0)

    def test_a_reconnection_refuses_go_to_until_homed(self):
        self.drop_and_return()
        wait(lambda: self.m.reconnected, what="reconnection noticed")
        self.assertIsNone(self.m.position_lost)   # it came back where it was: only the reconnection
        with self.assertRaisesRegex(DeviceError, "home it first"):
            self.m.goto(4.0, 45.0, confirm=True, check_horizon=False)
        self.assertTrue(any("reconnected" in a["text"] for a in self.m.alarms))
        op = self.m.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertIsNone(self.m.reconnected)

    def test_park_after_a_reconnection_goes_by_home(self):
        self.m.save_park()
        self.m.unpark()
        self.drop_and_return()
        wait(lambda: self.m.reconnected, what="reconnection noticed")
        with self.assertRaisesRegex(DeviceError, "Home first"):
            self.m.park()   # by Home needs the roof confirmed open
        op = self.m.park(roof_open=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertGreaterEqual(self.srv.homed, 1)   # it went home first
        self.assertIsNone(self.m.reconnected)

    def test_directions_learned_before_a_reconnection_are_stale(self):
        import time
        before = time.time()
        self.drop_and_return()
        wait(lambda: self.m.reconnected, what="reconnection noticed")
        self.assertGreater(self.m.connected_at, before)


class ParkByAxesTests(unittest.TestCase):
    """A park below the horizon (due north, alt -1.9) that the mount does not store itself. Its own Go To there
    would take its own route, so the rule is single-axis moves from home. From the pole one Dec button goes down
    the park's side and the other goes over the pole (on some mounts that is "south")."""

    def make(self, swap_ns):
        p = mock.patch.object(mountmod, "POS_SETTLE_S", 0.0)
        p.start()
        self.addCleanup(p.stop)
        self.f = MountFixture({"slew_s": 0.3, "status_raw": True, "swap_ns": swap_ns}, min_goto_alt_deg=5.0,
                              nudge_rates=["0.25x", "0.5x", "1x", "2x", "4x", "8x", "20x", "60x", "720x", "1440x"])
        self.addCleanup(self.f.close)
        self.m, self.srv = self.f.mount, self.f.server
        # stand where the park is (due north, below the horizon: HA 12 h, Dec 43 at latitude 45) and save it there
        lst_ha = astro.hour_angle(astro.now(), 290.0, 0.0)   # the hour angle of RA 0 now
        with self.srv.lock:
            eod = self.srv.mount("EQUATORIAL_EOD_COORD")
            eod.values = {"RA": (lst_ha - 11.95) % 24, "DEC": 43.0}
            self.srv._broadcast(_vec("set", MOUNT, "EQUATORIAL_EOD_COORD", eod))
        wait(lambda: abs(self.m._position("ZWO AM5")["dec_deg"] - 43.0) < 0.01, what="at the park pose")
        self.m.save_park()
        self.assertLess(self.m.park_pos.alt_deg, 5.0)
        self.m.unpark()
        # then somewhere up in the sky (as after a night's work)
        with self.srv.lock:
            eod.values = {"RA": (lst_ha + 1.0) % 24, "DEC": 30.0}
            self.srv._broadcast(_vec("set", MOUNT, "EQUATORIAL_EOD_COORD", eod))
        wait(lambda: abs(self.m._position("ZWO AM5")["dec_deg"] - 30.0) < 0.01, what="up in the sky")
        q = mock.patch.object(mountmod, "PARK_AXIS_RATE", "1440x")   # 6 deg a second: a shorter test
        q.start()
        self.addCleanup(q.stop)

    def check(self, swap_ns):
        self.make(swap_ns)
        n_goto = len(self.f.sent("EQUATORIAL_EOD_COORD"))
        op = self.m.park(roof_open=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertGreaterEqual(self.srv.homed, 1)                               # home first
        self.assertEqual(len(self.f.sent("EQUATORIAL_EOD_COORD")), n_goto)     # and no Go To after it
        pos = self.m._position("ZWO AM5")
        self.assertLess(self.m._park_error_deg(pos), 0.5)

    def test_park_below_the_horizon_by_single_axes(self):
        self.check(False)

    def test_the_other_dec_button_goes_down_this_side(self):
        self.check(True)

    def test_a_second_park_from_near_the_park_does_not_dip_past_it(self):
        """Park again from 1 deg off: the 2 s test move at the fast rate took the scope 6 deg past
        the park (alt -8, under the roof) before it came back."""
        self.check(False)
        decs = []
        real = self.m._axis_burst
        def burst(dev, direction, seconds, rate):
            real(dev, direction, seconds, rate)
            decs.append(self.m._position("ZWO AM5")["dec_deg"])
        self.m._axis_burst = burst
        self.m.unpark()
        op = self.m.park(roof_open=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertTrue(decs)                                    # it went by the axes, not by Home
        self.assertGreater(min(decs), self.m.park_pos.dec_deg - 1.5)
        self.assertLess(self.m._park_error_deg(self.m._position("ZWO AM5")), 0.5)


    def test_a_kept_way_turns_the_ra_axis_that_way_from_home(self):
        """From Home the RA axis turns the way kept with the park, even the long way round."""
        for way in ("east", "west"):
            with self.subTest(way=way):
                self.make(False)
                self.m.park_pos.ra_turn = way
                ras = []
                real = self.m._axis_burst
                def burst(dev, direction, seconds, rate, real=real, ras=ras):
                    if direction in ("east", "west"):
                        ras.append(direction)
                    real(dev, direction, seconds, rate)
                self.m._axis_burst = burst
                op = self.m.park(roof_open=True, wait=True)
                self.assertEqual(op.state, "done", op.error)
                self.assertEqual(ras[0], way)
                self.assertLess(self.m._park_error_deg(self.m._position("ZWO AM5")), 0.5)
                self.f.close()

    def test_the_long_part_goes_at_the_fastest_rate_in_fewer_steps(self):
        """Slow incremental park moves are avoided: from home the long Dec
        move at 1440x, then 720x, then 60x for the last degree; still within half a degree."""
        self.make(False)
        rates = []
        real = self.m._axis_burst
        def burst(dev, direction, seconds, rate):
            rates.append(rate)
            real(dev, direction, seconds, rate)
        self.m._axis_burst = burst
        op = self.m.park(roof_open=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertLess(self.m._park_error_deg(self.m._position("ZWO AM5")), 0.5)
        self.assertIn("1440x", rates)
        self.assertLessEqual(len(rates), 16)

    def test_a_park_reports_how_long_each_phase_took(self):
        """The park timed from the press, by the scope's moves: Home, the RA axis, the Dec test,
        the Dec axis, RA again and the stop each timed, with their bursts, in the park's own result."""
        self.make(False)
        op = self.m.park(roof_open=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        phases = [p["phase"] for p in op.timing]
        self.assertEqual(phases[:1], ["Home"])
        for ph in ("RA axis", "Dec axis", "stop and verify"):
            self.assertIn(ph, phases)
        self.assertIn("; took ", op.step)
        self.assertIn("RA axis", op.step)
        self.assertGreater(sum(p["bursts"] for p in op.timing), 0)

    def test_the_descent_never_passes_the_park(self):
        """Measured: the fast burst rolled on and went 0.5 deg past the park before coming back.
        Each stage now stops short: the Dec never goes below the park's on the way down."""
        self.make(False)
        decs = []
        real = self.m._axis_burst
        def burst(dev, direction, seconds, rate):
            real(dev, direction, seconds, rate)
            decs.append(self.m._position("ZWO AM5")["dec_deg"])
        self.m._axis_burst = burst
        op = self.m.park(roof_open=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        tgt = self.m.park_pos.dec_deg
        self.assertGreater(min(decs), tgt - 0.1, decs)


import time  # noqa: E402


class StaleHomeFlagTests(unittest.TestCase):
    """The driver's HOME can still be "Ok" from an earlier Home; a park's Home counted as done after
    one second at Dec 76 (still moving), and AstroCave's own guard then stopped it as another program's Home.
    A park's Home must wait for the pole instead."""

    def test_home_waits_for_the_pole_not_the_stale_flag(self):
        p = mock.patch.object(mountmod, "POS_SETTLE_S", 0.0)
        p.start()
        self.addCleanup(p.stop)
        f = MountFixture({"slew_s": 2.0, "status_raw": True})
        self.addCleanup(f.close)
        f.server.stale_home_ok = True
        op = f.mount.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertGreaterEqual(f.mount._position("ZWO AM5")["dec_deg"], 89.0)   # really at the pole
        self.assertFalse(f.sent("TELESCOPE_ABORT_MOTION"))                    # and its own guard left it alone


class HomeFromAWrongParkTests(unittest.TestCase):
    """After losing power: flagged parked, but 55.6 deg from its park position by its own reading (the scope had
    not moved). AstroCave's Home refused ("unpark it first"); it was homed in the mount maker's app."""

    def setUp(self):
        p = mock.patch.object(mountmod, "POS_SETTLE_S", 0.0)
        p.start()
        self.addCleanup(p.stop)
        self.f = MountFixture({"slew_s": 0.5, "status_raw": True})
        self.addCleanup(self.f.close)
        self.m = self.f.mount

    def park_at(self, ha_off: float) -> None:
        pos = self.m._position("ZWO AM5")
        self.m.park_pos = mountmod.ParkPosition(pos["ha_hours"] + ha_off, pos["dec_deg"], "", 0.0, 0.0, "")
        self.m.parked = True

    def test_home_is_allowed_when_the_park_flag_and_the_position_disagree(self):
        self.park_at(5.2)                       # 78 deg of hour angle away from where it reads
        op = self.m.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)
        self.assertFalse(self.m.parked)

    def test_home_is_still_refused_when_truly_at_park(self):
        self.park_at(0.0)
        with self.assertRaisesRegex(DeviceError, "unpark"):
            self.m.home(confirm=True)


class ParkedByItsOwnAppTests(unittest.TestCase):
    """The mount parked from the mount maker's app; AstroCave's Park then sent Home, which a mount
    parked there ignores. The page said "moving to home" for four minutes, then "did not reach home within 240 s"."""

    def setUp(self):
        for name, val in (("POS_SETTLE_S", 0.0), ("HOME_START_S", 1.0)):
            p = mock.patch.object(mountmod, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.f = MountFixture({"slew_s": 0.5, "status_raw": True})
        self.addCleanup(self.f.close)
        self.m, self.srv = self.f.mount, self.f.server

    def app_parks(self) -> None:
        self.srv.app_parked = True
        p = self.srv.mount("MOUNT_STATUS_RAW")
        p.values = {"GU": "nGM000000995", "GH": "1"}          # a real mount's reply: state 5, parked
        self.srv._set("MOUNT_STATUS_RAW")   # noqa: SLF001
        wait(lambda: (self.m.mount_status("ZWO AM5") or {}).get("state") == "parked", what="the mount's parked state seen")

    def test_home_is_given_up_at_once_and_says_why(self):
        self.app_parks()
        t0 = time.monotonic()
        op = self.m.home(confirm=True, wait=True)
        self.assertEqual(op.state, "failed")
        self.assertIn("ZWO's app", op.error)
        self.assertIn("ignores Home", op.error)
        self.assertLess(time.monotonic() - t0, 15.0)            # not the 240 s of the park timeout

    def test_a_mount_that_starts_is_not_given_up(self):
        p = self.srv.mount("MOUNT_STATUS_RAW")
        p.values = {"GU": "nGM000000995", "GH": "1"}          # says parked, but moves when asked: Home goes on
        self.srv._set("MOUNT_STATUS_RAW")   # noqa: SLF001
        op = self.m.home(confirm=True, wait=True)
        self.assertEqual(op.state, "done", op.error)

    def test_the_lost_position_alarm_goes_when_the_position_is_trusted_again(self):
        self.m._alarm("STOPPED: the mount came back 48 deg from where it last pointed (a power loss?)")
        self.m._alarm("park failed: something else")
        self.m._position_found("ZWO AM5", 1.0, 80.0, "the mount was homed by its own software")
        self.assertEqual([a["text"] for a in self.m.alarms], ["park failed: something else"])
