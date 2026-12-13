import tomllib
import unittest

from _path import EXAMPLE
from acave_guide import profile
from acave_guide.config import GuidingConfig, parse
from acave_guide.errors import ConfigError, Phd2Error, Timeout
from acave_guide.phd2 import GuideStats, Phd2Client
from fake_phd2 import FakePhd2


class ConfigTests(unittest.TestCase):
    def test_example_parses_and_fov_matches_asi585_at_1093mm(self):
        cfg = parse(tomllib.loads(EXAMPLE.read_text()))
        self.assertAlmostEqual(cfg.solver.fov_deg(), 0.328, places=2)
        self.assertEqual(cfg.guide.camera, "ZWO CCD ASI120MM-S")

    def test_unknown_key_lists_valid_keys(self):
        with self.assertRaises(ConfigError) as cm:
            parse({"guide": {"focal": 100}})
        self.assertIn("focal_length_mm", str(cm.exception))

    def test_bad_exposure(self):
        with self.assertRaises(ConfigError):
            parse({"guide": {"exposure_ms": 10}})


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.text = profile.render(GuidingConfig().guide, "gear")
        self.lines = self.text.splitlines()

    def test_header_and_tab_format(self):
        self.assertEqual(self.lines[0], "PHD Config 1")
        for line in self.lines[1:]:
            key, typ, _val = line.split("\t", 2)
            self.assertTrue(key.startswith("/"), line)
            self.assertIn(typ, {"1", "2", "3", "4"}, line)

    def test_gear_uses_indi_device_names_as_phd2_expects(self):
        self.assertIn("/profile/1/camera/LastMenuChoice\t1\tINDI Camera [ZWO CCD ASI120MM-S]", self.lines)
        self.assertIn("/profile/1/scope/LastMenuChoice\t1\tINDI Mount [ZWO AM5]", self.lines)
        self.assertIn("/profile/1/indi/INDIport\t3\t7624", self.lines)

    def test_no_wizard_no_updates_server_on(self):
        self.assertIn("/ConfigVersion\t3\t2001", self.lines)
        self.assertIn("/Update/enabled\t2\t0", self.lines)
        self.assertIn("/ServerMode\t2\t1", self.lines)

    def test_current_profile_selection(self):
        self.assertIn("/currentProfile\t3\t2", profile.render(GuidingConfig().guide, "simulator").splitlines())
        with self.assertRaises(ValueError):
            profile.render(GuidingConfig().guide, "nope")

    def test_simulator_profile_lowers_min_hfd_only_for_the_simulator(self):
        # seen on a rig: the simulator's fixed star kernel sits at PHD2's 1.5 px minimum -> "low HFD" drops
        lines = profile.render(GuidingConfig().guide).splitlines()
        self.assertIn("/profile/2/guider/StarMinHFD\t4\t1", lines)
        self.assertEqual([ln for ln in lines if "StarMinHFD" in ln], ["/profile/2/guider/StarMinHFD\t4\t1"])

    def test_tabs_in_names_are_escaped(self):
        g = GuidingConfig().guide
        g.camera = "odd\tname"
        self.assertIn("INDI Camera [odd\\tname]", profile.render(g))


class Phd2ClientTests(unittest.TestCase):
    def setUp(self):
        self.srv = FakePhd2()
        self.c = Phd2Client("127.0.0.1", self.srv.port, 3).connect()
        self.c._read(0.3)

    def tearDown(self):
        self.c.close()
        self.srv.close()

    def test_version_event_and_state(self):
        self.assertEqual(self.c.version, "2.6.14")
        self.assertEqual(self.c.state(), "Stopped")

    def test_select_profile_disconnects_first(self):
        self.c.set_connected(True)
        self.c.select_profile("AstroCave Simulator")
        methods = [r["method"] for r in self.srv.requests]
        self.assertLess(methods.index("set_connected", methods.index("get_connected")), methods.index("set_profile"))
        self.assertEqual(self.srv.profile, 2)

    def test_unknown_profile(self):
        with self.assertRaises(Phd2Error):
            self.c.select_profile("missing")

    def test_rpc_error_raises(self):
        with self.assertRaises(Phd2Error) as cm:
            self.c.call("guide", {"settle": {}})
        self.assertIn("not connected", str(cm.exception))

    def test_guide_calibrates_settles_and_counts_steps(self):
        self.c.set_connected(True)
        stats = GuideStats()
        ev = self.c.guide(1.5, 10, 60, stats=stats)
        self.assertEqual(ev["Status"], 0)
        self.assertTrue(self.srv.calibrated)
        self.assertGreaterEqual(stats.steps, 3)
        s = stats.summary(arcsec_per_px=6.45)
        self.assertAlmostEqual(s["rms_total_px"], 0.5, places=2)
        self.assertAlmostEqual(s["rms_total_arcsec"], 3.22, places=1)
        guide_req = next(r for r in self.srv.requests if r["method"] == "guide")
        self.assertEqual(guide_req["params"]["settle"], {"pixels": 1.5, "time": 10, "timeout": 60})

    def test_settle_failure_raises_with_phd2_message(self):
        self.srv.settle_ok = False
        self.c.set_connected(True)
        with self.assertRaises(Phd2Error) as cm:
            self.c.guide(1.5, 10, 5)
        self.assertIn("timed-out", str(cm.exception))

    def test_dither(self):
        self.c.set_connected(True)
        self.assertEqual(self.c.dither(3.0, 1.5, 10, 30)["Status"], 0)
        req = next(r for r in self.srv.requests if r["method"] == "dither")
        self.assertEqual(req["params"]["amount"], 3.0)

    def test_stop_waits_for_exposure_so_disconnect_is_accepted(self):
        # PHD2: stop_capture returns at once; set_connected(false) is refused until capture ends
        self.c.set_connected(True)
        self.c.call("loop")
        self.c.stop()
        self.assertEqual(self.srv.state, "Stopped")
        self.c.set_connected(False)
        self.assertFalse(self.srv.connected)

    def test_stop_times_out_clearly(self):
        self.srv.stop_delay = 5
        self.c.call("loop")
        with self.assertRaises(Timeout) as cm:
            self.c.stop(timeout=0.5)
        self.assertIn("stop_capture", str(cm.exception))


class SelftestTests(unittest.TestCase):
    def test_builtin_and_indi_selftests_against_fake(self):
        from acave_guide.cli import selftest, selftest_indi
        srv = FakePhd2()
        try:
            with Phd2Client("127.0.0.1", srv.port, 3) as c:
                c._read(0.3)
                res = selftest(c, GuidingConfig(), 0.5)
                self.assertTrue(res["ok"], res)
                self.assertEqual(srv.profile, profile.SIM_ID)
                self.assertFalse(srv.connected)
                res = selftest_indi(c, 0.5)
                self.assertTrue(res["ok"], res)
                self.assertEqual(srv.profile, profile.INDI_SIM_ID)
        finally:
            srv.close()

    def test_builtin_selftest_reports_but_tolerates_a_settle_timeout(self):
        # seen on a rig: the PHD2 simulator guided but did not settle within 1.5 px in time
        from acave_guide.cli import selftest
        srv = FakePhd2(settle_ok=False)
        try:
            with Phd2Client("127.0.0.1", srv.port, 3) as c:
                c._read(0.3)
                res = selftest(c, GuidingConfig(), 0.5)
                self.assertTrue(res["ok"], res)
                self.assertFalse(res["settle"]["ok"])
                self.assertIn("settle", res["settle"]["error"])
                self.assertEqual(res["settle"]["while_settling"]["steps"], 3)
        finally:
            srv.close()

    def test_teardown_failure_keeps_the_guiding_result(self):
        from acave_guide.cli import selftest
        srv = FakePhd2()
        srv.stop_delay = 60   # capture never ends within the stop timeout
        try:
            with Phd2Client("127.0.0.1", srv.port, 3) as c:
                c._read(0.3)
                c.stop = lambda timeout=0.5: Phd2Client.stop(c, timeout)  # type: ignore[method-assign]
                res = selftest(c, GuidingConfig(), 0.5)
                self.assertTrue(res["ok"], res)
                self.assertIn("stop_capture", res["teardown_error"])
                self.assertIn("rms_total_px", res["stats"])
        finally:
            srv.close()

    def test_phd2_not_running_is_clear(self):
        with self.assertRaises(Phd2Error) as cm:
            Phd2Client("127.0.0.1", 1, 1).connect()
        self.assertIn("acave-phd2", str(cm.exception))
