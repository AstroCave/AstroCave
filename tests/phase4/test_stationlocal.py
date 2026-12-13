"""A weather station on the local network: Ecowitt gateway read, Ecowitt and Wunderground pushes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import _path  # noqa: F401
from acave_api import stationlocal
from acave_api.weather import WeatherService
from acave_devices.errors import ConfigError

LIVE = {"common_list": [{"id": "0x02", "val": "41.0", "unit": "F"}, {"id": "0x07", "val": "80%"},
                        {"id": "0x03", "val": "35.2", "unit": "F"}, {"id": "0x0B", "val": "5.0 mph"},
                        {"id": "0x0C", "val": "9.0 mph"}, {"id": "0x0A", "val": "270"}, {"id": "0x15", "val": "0.00 W/m2"}],
        "rain": [{"id": "0x0E", "val": "0.04 in/Hr"}, {"id": "0x10", "val": "0.10 in"}],
        "wh25": [{"intemp": "68.0", "unit": "F", "inhumi": "40%", "abs": "29.50 inHg", "rel": "29.92 inHg"}]}
ECOWITT_PUSH = {"PASSKEY": "ABCDEF0123456789", "stationtype": "GW2000A_V3.1.0", "tempf": "41.0", "humidity": "80",
                "windspeedmph": "5.0", "windgustmph": "9.0", "winddir": "270", "baromrelin": "29.92",
                "rainratein": "0.000", "dailyrainin": "0.100", "solarradiation": "0.00", "uv": "0", "model": "GW2000A"}
WU_PUSH = {"ID": "KXYZ", "PASSWORD": "secret", "tempf": "41.0", "dewptf": "35.2", "humidity": "80", "baromin": "29.92",
           "windspeedmph": "5", "windgustmph": "9", "winddir": "270", "rainin": "0.04", "dailyrainin": "0.1",
           "softwaretype": "WeeWX 5.1"}


class Parse(unittest.TestCase):
    def test_ecowitt_gateway_live_data_to_metric(self):
        r = stationlocal.from_ecowitt_live(LIVE)
        self.assertEqual((r["temp_c"], r["humidity"], r["dew_c"]), (5.0, 80.0, 1.78))
        self.assertAlmostEqual(r["wind_kmh"], 8.05, places=1)
        self.assertAlmostEqual(r["pressure_hpa"], 1013.2, places=0)
        self.assertAlmostEqual(r["rain_rate_mm"], 1.02, places=1)

    def test_pushes_to_metric_and_secrets_dropped(self):
        e = stationlocal.from_push(ECOWITT_PUSH)
        self.assertEqual(e["temp_c"], 5.0)
        self.assertAlmostEqual(e["dew_c"], 1.78, delta=0.2)   # computed (Magnus): Ecowitt sends none
        self.assertEqual(e["model"], "GW2000A")
        w = stationlocal.from_push(WU_PUSH)
        self.assertEqual(w["dew_c"], 1.78)
        for r in (e, w):
            self.assertNotIn("ABCDEF0123456789", json.dumps(r))
            self.assertNotIn("secret", json.dumps(r))

    def test_a_gateway_off_the_local_network_is_refused(self):
        with self.assertRaises(ValueError):
            stationlocal.pull("ecowitt", "8.8.8.8", fetch=lambda u: b"{}")
        self.assertEqual(stationlocal.pull("ecowitt", "192.168.1.50", fetch=lambda u: json.dumps(LIVE).encode())["temp_c"], 5.0)


class Service(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        cfg = SimpleNamespace(state_dir=Path(self.d.name))
        self.w = WeatherService(cfg, site=lambda: (45.0, -70.0), fetch=lambda url, timeout=15: json.dumps(LIVE).encode())

    def test_push_only_when_chosen_local_and_from_its_address(self):
        with self.assertRaises(ConfigError):
            self.w.receive(ECOWITT_PUSH, "192.168.1.50", "Ecowitt")
        self.w.update_settings({"station_kind": "push", "station_host": "192.168.1.50"})
        with self.assertRaises(ConfigError):
            self.w.receive(ECOWITT_PUSH, "203.0.113.9", "Ecowitt")
        with self.assertRaises(ConfigError):
            self.w.receive(ECOWITT_PUSH, "192.168.1.77", "Ecowitt")
        r = self.w.receive(ECOWITT_PUSH, "192.168.1.50", "Ecowitt")
        self.assertEqual(self.w.station()["temp_c"], r["temp_c"])
        self.assertTrue(self.w.status()["local_station"]["fresh"])

    def test_ecowitt_pull_and_settings_checked(self):
        with self.assertRaises(ConfigError):
            self.w.update_settings({"station_kind": "ecowitt"})
        with self.assertRaises(ConfigError):
            self.w.update_settings({"station_kind": "ecowitt", "station_host": "ecowitt.example.com"})
        self.w.update_settings({"station_kind": "ecowitt", "station_host": "192.168.1.50"})
        self.w._pull_station()
        self.assertEqual(self.w.station()["temp_c"], 5.0)
        self.assertIn("Ecowitt", self.w.station()["source"])


class Haze(unittest.TestCase):
    def test_words_and_hourly_rows(self):
        from acave_api.weather import haze_word
        self.assertEqual([haze_word(x) for x in (None, 0.05, 0.15, 0.3, 0.9)],
                         [None, "clean", "light haze", "hazy", "smoke or heavy haze"])
        d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        from datetime import datetime, timezone
        w = WeatherService(SimpleNamespace(state_dir=Path(d.name)), site=lambda: (45.0, -70.0),
                           clock=lambda: datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc))
        w.gfs = {"time": ["2026-12-06T00:00", "2026-12-06T01:00"], "cloud_cover": [10, 20]}
        w.air = {"time": ["2026-12-06T00:00", "2026-12-06T01:00"], "aerosol_optical_depth": [0.05, 0.45]}
        rows = w.hours(2)
        self.assertEqual([r.get("haze") for r in rows], ["clean", "smoke or heavy haze"])


if __name__ == "__main__":
    unittest.main()
