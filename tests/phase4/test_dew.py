"""Dew heater control: probe checks, the heat curve, time-proportional switching of a DC port."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.dew import CameraHeaters, DewService, dew_point_c, parse_heater, probes
from acave_devices.errors import ConfigError
from fake_indiserver import _vec
from helpers import MountFixture, make_config, wait

BOX = "SVBONY PowerBox"
DEW = '[dew]\nheater = "dc:5"\ncycle_s = 100\nmin_switch_s = 15\n'


class FakeHub:
    """Two cameras: one with a sensor-window heater (ASI2600MC Pro), one without (ASI120MM-S)."""

    def __init__(self):
        self.props = {("ZWO CCD ASI2600MC Pro", "CCD_CONTROLS"): {"Gain": 100, "AntiDewHeater": 0},
                      ("ZWO CCD ASI2600MC Pro", "CCD_COOLER"): {"COOLER_ON": False, "COOLER_OFF": True},
                      ("ZWO CCD ASI120MM-S", "CCD_CONTROLS"): {"Gain": 50}}
        self.sent = []

    def devices(self):
        return {d for d, _ in self.props}

    def values(self, dev, name):
        return dict(self.props.get((dev, name), {}))

    def call(self, fn):
        hub = self

        class C:
            def set(self, dev, name, vals, timeout=None):
                hub.sent.append((dev, name, vals))
                hub.props[(dev, name)].update(vals)
        return fn(C())


class CameraHeaterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.hub = FakeHub()
        self.ch = CameraHeaters(self.hub, make_config(Path(self.tmp.name)))
        self.dry = {"ambient": {"temp_c": 10.0, "humidity": 40.0, "dew_point_c": -3.0}}

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_cameras_that_have_one(self):
        self.assertEqual(self.ch.cameras(), ["ZWO CCD ASI2600MC Pro"])

    def test_on_with_the_cooler_off_without_it(self):
        """A cooler running at 42 % with the camera's window heater off."""
        self.ch.step(self.dry)
        self.assertEqual(self.hub.sent, [])                               # warm window, dry air: stays off
        self.hub.props[("ZWO CCD ASI2600MC Pro", "CCD_COOLER")]["COOLER_ON"] = True
        self.ch.step(self.dry)
        self.assertEqual(self.hub.sent[-1], ("ZWO CCD ASI2600MC Pro", "CCD_CONTROLS", {"AntiDewHeater": 1}))
        self.hub.props[("ZWO CCD ASI2600MC Pro", "CCD_COOLER")]["COOLER_ON"] = False
        self.ch.step(self.dry)
        self.assertEqual(self.hub.sent[-1][2], {"AntiDewHeater": 0})

    def test_kept_on_while_a_cold_sensor_warms_up(self):
        """Cooler off, sensor still below the dew point: the window would fog as it warms."""
        damp = {"ambient": {"temp_c": 10.0, "humidity": 55.0, "dew_point_c": 1.2}}
        self.hub.props[("ZWO CCD ASI2600MC Pro", "CCD_TEMPERATURE")] = {"CCD_TEMPERATURE_VALUE": -10.0}
        self.ch.step(damp)
        self.assertEqual(self.hub.sent[-1][2], {"AntiDewHeater": 1})
        self.assertIn("still cold", self.ch.status()[0]["reason"])
        self.hub.props[("ZWO CCD ASI2600MC Pro", "CCD_TEMPERATURE")] = {"CCD_TEMPERATURE_VALUE": 8.0}
        self.ch.step(damp)
        self.assertEqual(self.hub.sent[-1][2], {"AntiDewHeater": 0})  # warmed through, air 8.8 °C from dew

    def test_on_near_the_dew_point_and_a_held_mode(self):
        damp = {"ambient": {"temp_c": 5.0, "humidity": 95.0, "dew_point_c": 4.3}}
        self.ch.step(damp)
        self.assertEqual(self.hub.sent[-1][2], {"AntiDewHeater": 1})
        self.ch.set_mode("ZWO CCD ASI2600MC Pro", "off")                    # a person decides
        self.ch.step(damp)
        self.assertEqual(self.hub.sent[-1][2], {"AntiDewHeater": 0})
        again = CameraHeaters(self.hub, self.ch.cfg)                         # kept across restarts
        self.assertEqual(again.modes["ZWO CCD ASI2600MC Pro"], "off")
        with self.assertRaises(ConfigError):
            self.ch.set_mode("ZWO CCD ASI120MM-S", "on")                     # it has none


class ProbeTests(unittest.TestCase):
    def test_unplugged_probes(self):
        for amb in ({"SHT40_TEMP": 2.0, "SHT40_HUMI": 2.0, "DEW_POINT": -42.6},   # seen on a real SV241
                    {"SHT40_TEMP": 2.0, "SHT40_HUMI": -54.0, "DEW_POINT": -100.0}):  # also seen
            self.assertEqual(probes({"DS18B20_TEMP": -127.0, **amb}), {"lens_temp_c": None, "ambient": None})

    def test_plugged_probes_and_computed_dew_point(self):
        p = probes({"DS18B20_TEMP": 4.5, "SHT40_TEMP": 6.5, "SHT40_HUMI": 80.0, "DEW_POINT": 3.2})
        self.assertEqual((p["lens_temp_c"], p["ambient"]["dew_point_c"]), (4.5, 3.2))
        p = probes({"SHT40_TEMP": 10.0, "SHT40_HUMI": 70.0, "DEW_POINT": -100.0})
        self.assertAlmostEqual(p["ambient"]["dew_point_c"], 4.8, delta=0.1)
        self.assertAlmostEqual(dew_point_c(20.0, 50.0), 9.3, delta=0.1)

    def test_parse_heater(self):
        self.assertEqual(parse_heater("dc:5"), ("dc", 5))
        self.assertEqual(parse_heater("pwm:2"), ("pwm", 2))
        self.assertIsNone(parse_heater(""))
        for bad in ("dc:6", "pwm:3", "usb:1", "dc", "5"):
            with self.assertRaises(ConfigError):
                parse_heater(bad)


class _Hub:
    connected = True

    def values(self, device, name):
        return {}


class CurveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = [0.0]
        self.dew = DewService(_Hub(), make_config(Path(self.tmp.name), DEW), clock=lambda: self.now[0])
        self.h = self.dew.heaters[0]

    def tearDown(self):
        self.tmp.cleanup()

    def amb(self, t, dp, lens=None):
        return {"lens_temp_c": lens, "ambient": {"temp_c": t, "humidity": 80.0, "dew_point_c": dp}}

    def test_auto_curve(self):
        self.assertEqual(self.dew.target(self.h, self.amb(10.0, 2.0))[0], 0.0)    # 8 C margin
        self.assertEqual(self.dew.target(self.h, self.amb(6.0, 2.0))[0], 50.0)    # 4 C: halfway between 2 and 6
        self.assertEqual(self.dew.target(self.h, self.amb(3.0, 2.0))[0], 100.0)   # 1 C
        pct, why = self.dew.target(self.h, self.amb(10.0, 2.0, lens=4.0))         # the lens probe wins
        self.assertEqual(pct, 100.0)
        self.assertIn("lens 4.0", why)

    def test_no_probe_fixed_and_off(self):
        pct, why = self.dew.target(self.h, {"lens_temp_c": None, "ambient": None})
        self.assertEqual(pct, 50.0)
        self.assertIn("no ambient probe", why)
        self.dew.set_mode("fixed", 30)
        self.assertEqual(self.dew.target(self.h, {})[0], 30.0)
        self.dew.set_mode("off")
        self.assertEqual(self.dew.target(self.h, self.amb(3.0, 2.0))[0], 0.0)

    def test_mode_is_remembered(self):
        self.dew.set_mode("fixed", 70)
        again = DewService(_Hub(), self.dew.cfg)
        self.assertEqual((again.heaters[0].mode, again.heaters[0].fixed_percent), ("fixed", 70.0))
        with self.assertRaises(ConfigError):
            self.dew.set_mode("max")
        with self.assertRaises(ConfigError):
            self.dew.set_mode("fixed", 120)

    def test_time_proportional_window(self):
        d, h, self.now[0] = self.dew, self.h, 1000.0
        h.window_start = 1000.0
        on = [d._want_on(h, 40.0, 1000.0 + t) for t in range(0, 100, 5)]
        self.assertEqual(on, [t < 40 for t in range(0, 100, 5)])   # 40 s of every 100 s
        self.assertTrue(d._want_on(h, 40.0, 1100.0))                   # the next window starts on
        self.assertFalse(any(d._want_on(h, 10.0, 1200.0 + t) for t in range(0, 100, 5)))  # < min_switch_s: off
        self.assertTrue(all(d._want_on(h, 90.0, 1300.0 + t) for t in range(0, 100, 5)))   # gap < min_switch_s: on


class LiveTests(unittest.TestCase):
    """Against the simulated power box (6.5 C, 80 %, dew point 3.2 C)."""

    def setUp(self):
        self.f = MountFixture(extra='[dew]\nheater = "dc:5"\ncycle_s = 1\nmin_switch_s = 0\n')
        conn = self.f.server.world.devices[BOX]["CONNECTION"]
        conn.values = {"CONNECT": True, "DISCONNECT": False}
        self.f.server._broadcast(_vec("set", BOX, "CONNECTION", conn))
        self.dew = DewService(self.f.hub, self.f.cfg, period_s=0.05).start()

    def tearDown(self):
        self.dew.stop()
        self.f.close()

    def port5(self):
        return self.f.hub.values(BOX, "POWER_CHANNELS").get("POWER_CHANNEL_5")

    def test_switches_the_dc_port(self):
        h = self.dew.heaters[0]
        wait(lambda: h.reason.startswith("ambient 6.5"), what="auto reading")
        self.assertAlmostEqual(h.percent, 67.5)   # 3.3 C above the dew point
        self.dew.set_mode("fixed", 100)
        wait(lambda: self.port5() is True, what="heater on")
        self.dew.set_mode("off")
        wait(lambda: self.port5() is False, what="heater off")
        sent = [v for d, n, v in self.f.server.world.log if d == BOX and n == "POWER_CHANNELS"]
        self.assertTrue(all(v["POWER_CHANNEL_1"] is False for v in sent))  # only port 5 is touched
        self.assertTrue(self.dew.manages("dc", 5))
        self.assertFalse(self.dew.manages("dc", 4) or self.dew.manages("dew", 5))


class TwoHeaters(unittest.TestCase):
    """One RCA heater on the main scope, one on the guide scope, each with its own mode."""

    def setUp(self):
        self.f = MountFixture(extra='[dew]\nheaters = { "Main scope" = "pwm:1", "Guide scope" = "pwm:2" }\n')
        conn = self.f.server.world.devices[BOX]["CONNECTION"]
        conn.values = {"CONNECT": True, "DISCONNECT": False}
        self.f.server._broadcast(_vec("set", BOX, "CONNECTION", conn))
        self.dew = DewService(self.f.hub, self.f.cfg, period_s=0.05).start()

    def tearDown(self):
        self.dew.stop()
        self.f.close()

    def duty(self):
        return self.f.hub.values(BOX, "DEW_DUTY_CYCLES")

    def test_each_heater_has_its_own_setting(self):
        self.dew.set_mode("fixed", 80, heater="Main scope")
        self.dew.set_mode("fixed", 30, heater="pwm:2")
        wait(lambda: self.duty().get("DEW_CHANNEL_1") == 80 and self.duty().get("DEW_CHANNEL_2") == 30,
             what="both duty cycles")
        self.dew.set_mode("off", heater="pwm:2")
        wait(lambda: self.duty().get("DEW_CHANNEL_2") == 0, what="guide heater off")
        self.assertEqual(self.duty().get("DEW_CHANNEL_1"), 80)
        st = self.dew.status()
        self.assertEqual([(h["name"], h["mode"]) for h in st["heaters"]],
                         [("Main scope", "fixed"), ("Guide scope", "off")])
        self.assertTrue(self.dew.manages("dew", 1) and self.dew.manages("dew", 2))
        self.assertFalse(self.dew.manages("dc", 5))
        again = DewService(self.f.hub, self.f.cfg)
        self.assertEqual([(h.mode, h.fixed_percent) for h in again.heaters], [("fixed", 80.0), ("off", 30.0)])
        with self.assertRaises(ConfigError):
            self.dew.set_mode("auto", heater="pwm:3")

    def test_old_single_setting_applies_to_every_heater(self):
        (self.f.cfg.state_dir / "dew.json").write_text('{"mode": "fixed", "fixed_percent": 40}')
        again = DewService(self.f.hub, self.f.cfg)
        self.assertEqual([(h.mode, h.fixed_percent) for h in again.heaters], [("fixed", 40.0), ("fixed", 40.0)])


class ConfigTests(unittest.TestCase):
    def test_bad_dew_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            for extra in ('[dew]\nheater = "dc:9"\n', '[dew]\nmode = "max"\n',
                          '[dew]\nfull_below_c = 6\noff_above_c = 2\n', '[dew]\ncycle_s = 10\nmin_switch_s = 8\n',
                          '[dew]\nheaters = { a = "pwm:1", b = "pwm:1" }\n', '[dew]\nheaters = { a = "pwm:4" }\n'):
                with self.assertRaises(ConfigError, msg=extra):
                    make_config(Path(tmp), extra)


if __name__ == "__main__":
    unittest.main()
