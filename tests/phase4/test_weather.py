"""Weather forecast (GFS via Open-Meteo, 7Timer), Autorun cloud holds, and the launch list."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api.camera import CameraService
from acave_api.launches import LaunchService, distance_azimuth
from acave_api.weather import WeatherService
from fake_rig import CAM, FakeRigServer
from helpers import MountFixture, wait


def gfs(cloud: int) -> bytes:
    t0 = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    times = [(t0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(72)]
    keys = ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m", "wind_gusts_10m",
            "relative_humidity_2m", "dew_point_2m", "temperature_2m", "precipitation_probability")
    hourly = {"time": times, "cloud_cover": [cloud] * 72, **{k: [5] * 72 for k in keys}}
    return json.dumps({"hourly": hourly}).encode()


def seventimer() -> bytes:
    init = (datetime.now(timezone.utc) - timedelta(hours=3)).strftime("%Y%m%d%H")
    return json.dumps({"init": init, "dataseries": [{"timepoint": 3 * i, "cloudcover": 1, "seeing": 3,
                                                     "transparency": 2} for i in range(1, 25)]}).encode()


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.f = MountFixture({"dec": 40.0}, server_cls=FakeRigServer)
        self.f.cfg.data_dir, self.f.cfg.camera.min_free_mb = self.f.tmp / "data", 0
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.urls, self.cloud = [], 90
        self.slept = 0.0
        site = lambda: self.f.mount._site("ZWO AM5")  # noqa: E731, SLF001
        self.w = WeatherService(self.f.cfg, site, self.cam, fetch=self.fetch, sleep=self.sleep)
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="camera")

    def tearDown(self):
        self.f.close()

    def sleep(self, s):
        self.slept += s
        if self.slept >= 120:
            self.cloud = 10   # it clears after two minutes of holding
            self.w.gfs_at = 0

    def fetch(self, url, timeout=15):
        self.urls.append(url)
        return gfs(self.cloud) if "open-meteo" in url else seventimer()

    def test_forecast_rows_and_rounded_site(self):
        self.w.refresh()
        self.assertIn("latitude=45.0&longitude=-70.0", self.urls[0])   # site 45 N, 290 E, rounded to 0.25
        rows = self.w.hours(24)
        self.assertEqual(len(rows), 24)
        self.assertEqual(rows[0]["cloud_cover"], 90)
        self.assertEqual(rows[0]["seeing"], '0.75-1"')
        self.assertIn("dark", rows[0])
        self.assertEqual(self.w.cloud_now(), 90.0)

    def test_autorun_warns_under_forecast_cloud_never_holds(self):
        """The cloud check warns (page + phone) and the frames go on."""
        warned = []
        self.w.on_warn = lambda text, info: warned.append((text, info))
        self.w.update_settings({"hold_cloud_pct": 50, "max_hold_min": 30})
        cap = self.cam.expose(0.05, save="autorun", target="T", count=2, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(cap.saved, 2)
        self.assertEqual(self.slept, 0)   # never waited
        self.assertEqual(len(warned), 1, warned)   # once per target and reason, not every frame
        self.assertIn("forecast cloud cover 90%", warned[0][0])
        self.assertIn("plan goes on", warned[0][0])
        st = self.w.status()
        self.assertEqual(st["holding"], "")
        self.assertEqual(st["sky_warning"]["target"], "T")

    def test_star_drop_warning_has_the_frame_numbers(self):
        warned = []
        self.w.on_warn = lambda text, info: warned.append((text, info))
        self.w.update_settings({"hold_star_drop": True})
        self.w._stars["T"] = [100, 110, 90]  # noqa: SLF001
        from acave_api.camera import Capture
        cap = Capture("x", "exposing", "light", 1.0, "autorun", "T", "", index=2,
                      stats={"stars": 12, "hfr": 4.6, "median": 812.0})
        self.assertFalse(self.w._before_frame("cam", cap))  # noqa: SLF001
        self.assertEqual(len(warned), 1)
        self.assertIn("12 stars", warned[0][0])
        self.assertIn("HFR 4.60 px", warned[0][0])
        self.assertIn("sky 812 ADU", warned[0][0])
        self.assertEqual(warned[0][1]["hfr"], 4.6)
        self.assertEqual(self.slept, 0)

    def test_star_drop_hold(self):
        self.w.update_settings({"hold_star_drop": True})
        hist = self.w._stars.setdefault("T", [])  # noqa: SLF001
        hist += [100, 110, 90]
        from acave_api.camera import Capture
        cap = Capture("x", "exposing", "light", 1.0, "autorun", "T", "", index=2, stats={"stars": 12})
        self.assertIn("clouds", self.w._why_hold(cap))  # noqa: SLF001
        cap.stats = {"stars": 95}
        self.assertEqual(self.w._why_hold(cap), "")  # noqa: SLF001


def models(per_hour) -> bytes:
    """Four models' cloud, hour by hour from now: per_hour(i) -> (gfs, ecmwf, gem, icon, rain%)."""
    t0 = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [(t0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(48)]
    h = {"time": times}
    for j, m in enumerate(("gfs_seamless", "ecmwf_ifs025", "gem_seamless", "icon_seamless")):
        h[f"cloud_cover_{m}"] = [per_hour(i)[j] for i in range(48)]
        h[f"precipitation_probability_{m}"] = [per_hour(i)[4] if j == 1 else 0 for i in range(48)]
        for k in ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m", "wind_gusts_10m",
                  "relative_humidity_2m", "dew_point_2m", "temperature_2m"):
            h[f"{k}_{m}"] = [5] * 48
    return json.dumps({"hourly": h}).encode()


class HourlyModelsTests(unittest.TestCase):
    """An hourly forecast read sensibly (clear in the evening, rain chances rising after midnight): four models' middle value each hour, their spread, and tonight's clear stretches by name."""

    def make(self, per_hour):
        import tempfile
        from types import SimpleNamespace
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        w = WeatherService(SimpleNamespace(state_dir=Path(self.tmp.name)), lambda: (45.0, 290.0), None,
                           fetch=lambda url, timeout=15: models(per_hour) if "open-meteo" in url else seventimer())
        w.refresh(force=True)
        return w

    def test_each_hour_is_the_models_middle_with_their_spread(self):
        w = self.make(lambda i: (90, 10, 0, 20, 0))   # GFS alone says cloudy
        r = w.hours(1)[0]
        self.assertEqual(r["cloud_cover"], 15)
        self.assertEqual((r["cloud_min"], r["cloud_max"]), (0, 90))
        self.assertEqual(r["cloud_models"]["ECMWF"], 10)

    def test_tonight_names_its_clear_stretches_and_when_rain_comes(self):
        w = self.make(lambda i: (5, 5, 5, 5, 0) if i < 6 else (80, 85, 70, 90, 60))
        dark = [r for r in w.hours(48) if r.get("dark")]
        if not dark:
            self.skipTest("no dark hours in the next two days here")
        t = w.summary()
        self.assertIn("windows", t)
        for x in t["windows"]:
            self.assertTrue(x["agree"])
            self.assertLessEqual(x["hours"], 6)
        # tonight only: the first run of dark hours (run after midnight, when tonight's last dark hours are
        # dry and only tomorrow night's have rain, which "tonight" rightly leaves out)
        hours, tonight = w.hours(48), []
        for r in hours[next(i for i, r in enumerate(hours) if r.get("dark")):]:
            if not r.get("dark"):
                break
            tonight.append(r)
        if any(r["precipitation_probability"] >= 30 for r in tonight):
            self.assertIsNotNone(t["rain_from"])


KEY = "0123456789abcdef0123456789abcdef"


def wu_now() -> bytes:
    return json.dumps({"observations": [{"stationID": "KABCDEF12", "obsTimeUtc": "2026-11-20T12:00:00Z", "lat": 45.12,
                                         "lon": -69.98, "humidity": 70, "winddir": 270,
                                         "metric": {"temp": 2.5, "dewpt": -2.0, "windSpeed": 8.0, "windGust": 15.0,
                                                    "pressure": 1015.2, "precipRate": 0.0, "precipTotal": 0.0}}]}).encode()


def wu_daily() -> bytes:   # the day part already past: its slot is null
    return json.dumps({"daypart": [{"daypartName": [None, "Tonight", "Saturday", "Saturday night"],
                                    "dayOrNight": [None, "N", "D", "N"], "cloudCover": [None, 12, 40, 85],
                                    "precipChance": [None, 2, 10, 60], "narrative": [None, "Clear. Low -6C.", "", ""],
                                    "wxPhraseLong": [None, "Clear", "Partly Cloudy", "Rain"],
                                    "temperature": [None, -6, 4, 1], "windSpeed": [None, 8, 12, 20]}]}).encode()


class WundergroundTests(unittest.TestCase):
    """A choice of forecast: Open-Meteo or another (a home weather station's online feed)."""

    def setUp(self):
        import tempfile
        from types import SimpleNamespace
        self.tmp = tempfile.TemporaryDirectory()
        cfg = SimpleNamespace(state_dir=Path(self.tmp.name))
        self.urls, self.fail = [], False
        self.w = WeatherService(cfg, lambda: (45.0, 290.0), None, fetch=self.fetch)

    def tearDown(self):
        self.tmp.cleanup()

    def fetch(self, url, timeout=15):
        self.urls.append(url)
        if "open-meteo" in url:
            return gfs(20)
        if "7timer" in url:
            return seventimer()
        if self.fail:
            raise OSError(f"HTTP Error 401: Unauthorized for {url}")
        if "/pws/" in url:
            return wu_now()
        d = json.loads(wu_daily())
        if "units=e" in url:
            d["daypart"][0]["narrative"] = [None, "Clear. Low 21F.", "", ""]
        return json.dumps(d).encode()

    def test_the_key_is_kept_apart_and_never_shown(self):
        st = self.w.update_settings({"source": "wunderground", "wu_station": "kabcdef12", "wu_key": KEY})
        self.assertEqual(st["wu_station"], "KABCDEF12")
        self.assertNotIn(KEY, json.dumps(st))
        self.assertEqual(oct(self.w.wu_key_file.stat().st_mode & 0o777), "0o600")
        self.w.refresh(force=True)
        self.assertNotIn(KEY, json.dumps(self.w.status()))
        self.assertTrue(self.w.status()["wu_key_set"])
        self.fail = True                                   # an error that quotes the URL with the key in it
        self.w.refresh(force=True)
        err = self.w.status()["wunderground"]["error"]
        self.assertIn("401", err)
        self.assertNotIn(KEY, err)
        self.w.update_settings({"wu_key_clear": True})
        self.assertFalse(self.w.status()["wu_key_set"])

    def test_tonight_and_the_station_come_from_wunderground(self):
        self.w.update_settings({"source": "wunderground", "wu_station": "KABCDEF12", "wu_key": KEY})
        self.w.refresh(force=True)
        wu = self.w.status()["wunderground"]
        self.assertEqual(wu["station"]["temp_c"], 2.5)
        self.assertEqual((wu["tonight"]["name"], wu["tonight"]["cloud_pct"], wu["tonight"]["rain_pct"]), ("Tonight", 12, 2))
        self.assertEqual([p["name"] for p in wu["parts"]], ["Tonight", "Saturday", "Saturday night"])
        self.assertEqual((wu["tonight"]["words"], wu["tonight"]["words_us"]), ("Clear. Low -6C.", "Clear. Low 21F."))
        daily = next(u for u in self.urls if "/forecast/daily/" in u)
        self.assertIn("geocode=45.12,-69.98", daily)       # the station's own place
        self.assertTrue(self.w.hours(4))                   # the hourly timeline stays on Open-Meteo

    def test_open_meteo_alone_sends_nothing_to_wunderground(self):
        self.w.refresh(force=True)
        self.assertFalse([u for u in self.urls if "weather.com" in u])
        self.assertIsNone(self.w.status()["wunderground"])
        with self.assertRaises(Exception):
            self.w.update_settings({"source": "darksky"})
        with self.assertRaises(Exception):
            self.w.update_settings({"wu_key": "not a key!"})


class LaunchTests(unittest.TestCase):
    def test_distance_and_notes(self):
        d, az = distance_azimuth(46.0, -68.0, 28.56, -80.58)   # the site to Cape Canaveral
        self.assertAlmostEqual(d, 2240, delta=40)
        self.assertAlmostEqual(az, 210, delta=5)
        net = (datetime.now(timezone.utc) + timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
        raw = {"results": [{"name": "Falcon 9 | Test", "net": net, "status": {"abbrev": "Go"},
                            "pad": {"name": "SLC-40", "latitude": "28.56", "longitude": "-80.58",
                                    "location": {"name": "Cape Canaveral"}}, "mission": {"orbit": {"abbrev": "LEO"}}}]}
        calls = []
        ls = LaunchService(lambda: (46.0, 292.0), fetch=lambda url, timeout=20: calls.append(url) or json.dumps(raw).encode())
        items = ls.upcoming()
        ls.upcoming()
        self.assertEqual(len(calls), 1)   # cached for 6 hours
        self.assertEqual(items[0]["pad"], "SLC-40")
        self.assertAlmostEqual(items[0]["distance_km"], 2240, delta=40)


if __name__ == "__main__":
    unittest.main()
