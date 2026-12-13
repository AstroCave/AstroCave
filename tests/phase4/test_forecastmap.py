"""The forecast map, offline."""
import io
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _path  # noqa: F401
import numpy as np

from acave_api import forecastmap as fm


def tiff(value: float, w: int, h: int) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    g = np.full((h, w), value, np.float32)
    g[: h // 2] += 1.0   # a little structure
    Image.fromarray(g, "F").save(buf, "TIFF")
    return buf.getvalue()


class FakeGeoMet:
    """Capabilities with three hourly times from now; a constant field per coverage; a satellite PNG."""

    VALUES = {"HRDPS.CONTINENTAL_NT": 80.0, "RDPS_10km_TotalCloudCover": 20.0, "GDPS_15km_TotalCloudCover": 30.0,
              "RDPS_10km_SkyTransparencyIndex": 4.0, "RDPS_10km_SeeingIndex": 3.0, "RDPS_10km_AirTemp_2m": 0.0,
              "RDPS_10km_DewPointDepression_2m": 1.0, "RDPS_10km_WindSpeed_10m": 5.0, "RDPS_10km_WindSpeed_250mb": 60.0,
              "RAQDPS.EAtm_PM2.5-WildfireSmokePlume": 0.0, "HRDPS.CONTINENTAL_MGB": 1.0}

    def __init__(self, now: datetime):
        self.now, self.asked = now, []

    def __call__(self, url: str, timeout: int = 90) -> bytes:
        self.asked.append(url)
        import json as _json
        if "open-meteo" in url:
            lats = url.split("latitude=")[1].split("&")[0].split(",")
            model = url.split("models=")[1].split("&")[0]
            t0 = (self.now - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
            times = [(t0 + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M") for k in range(4)]
            v = 10.0 if model == "gfs_seamless" else 90.0
            return _json.dumps([{"latitude": float(a), "hourly": {"time": times, "cloud_cover": [v] * 4}} for a in lats]).encode()
        if "swpc" in url:
            t0 = self.now.replace(hour=0, minute=0, second=0, microsecond=0)
            return _json.dumps([{"time_tag": (t0 + timedelta(hours=3 * k)).strftime("%Y-%m-%dT%H:%M:%S"), "kp": 2.0 + k,
                                 "observed": "predicted", "noaa_scale": None} for k in range(8)]).encode()
        if "GetCapabilities" in url:
            t0 = (self.now - timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
            ts = ",".join((t0 + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ") for k in range(4))
            return f'<x><Dimension name="time" units="ISO8601">{ts}</Dimension></x>'.encode()
        if "GetMap" in url:
            from PIL import Image
            buf = io.BytesIO()
            Image.new("RGBA", (8, 8), (255, 255, 255, 128)).save(buf, "PNG")
            return buf.getvalue()
        cov = url.split("coverageid=")[1].split("&")[0]
        w = int(url.split("scalesize=lon(")[1].split(")")[0])
        h = int(url.split(",lat(")[1].split(")")[0])
        return tiff(self.VALUES[cov], w, h)


class ForecastMapTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.now = datetime(2026, 12, 8, 2, 30, tzinfo=timezone.utc)
        self.geo = FakeGeoMet(self.now)
        self.fm = fm.ForecastMap(self.dir, lambda: (46.0, 292.2), get=self.geo, clock=lambda: self.now)

    def test_the_site_never_leaves(self):
        self.fm.refresh()
        self.assertTrue(self.geo.asked)
        self.assertTrue(any("open-meteo" in u for u in self.geo.asked))
        for u in self.geo.asked:
            self.assertNotIn("46.0", u)
            self.assertNotIn("67.8", u)
            self.assertNotIn("292", u)
        self.assertEqual(self.fm.box, (40, 52, -77, -58))   # whole degrees around the site

    def test_layers_pictures_and_agreement(self):
        self.fm.refresh()
        info = self.fm.info()
        self.assertEqual(info["state"]["error"], "")
        for layer in ("cloud", "transp", "seeing", "smoke", "jet", "temp", "dewdep", "wind", "agree", "sat", "gfscloud",
                      "nbmcloud"):
            self.assertTrue(info["frames"].get(layer), layer)
            t = info["frames"][layer][0]
            self.assertIsNotNone(self.fm.image(layer, t), layer)
        self.assertNotIn("rdpscloud", info["frames"])   # inputs to the agreement are not offered as layers
        self.assertEqual(self.fm.image("cloud", info["frames"]["cloud"][0]).suffix, ".webp")
        self.assertIsNone(self.fm.image("../etc", "x"))   # no paths from the request
        self.assertTrue(info["site_xy"][0] > 0)

    def test_point_panel_has_every_row_with_the_sun_and_moon(self):
        self.fm.refresh()
        p = self.fm.point()
        self.assertTrue(p["site"])
        r = p["rows"][0]
        self.assertEqual(r["cloud"], 81.0 if r["cloud"] > 80 else 80.0)
        self.assertAlmostEqual(r["temp"], 32.0, delta=2)        # 0 C (+1 above the middle) shown in F
        self.assertAlmostEqual(r["wind"], 11.2, delta=2.5)      # 5 m/s in mph
        self.assertAlmostEqual(r["jet"], 117, delta=3)          # 60 m/s in knots
        self.assertGreaterEqual(r["spread"], 79)                # GFS 10 vs NBM 90 (and HRDPS 80, RDPS 20)
        self.assertEqual(r["gfscloud"], 10.0)
        self.assertEqual(r["nbmcloud"], 90.0)
        self.assertEqual(r["kp"], 2.0)                          # 00-03 UTC block (01:00 is the first hour)
        for k in ("sun_alt", "moon_alt", "moon_lit", "dark"):
            self.assertIn(k, r)
        self.assertEqual(r["dark"], "night")                    # 02:30 UTC at the site in December
        q = self.fm.point(45.0, 294.0)
        self.assertFalse(q["site"])
        self.assertEqual(q["where"], [45.0, -66.0])

    def test_upcoming_frames_are_fetched_again_after_a_new_model_run(self):
        self.fm.refresh()
        n = len(self.geo.asked)
        self.fm.refresh()
        self.assertEqual(len([u for u in self.geo.asked[n:] if "GetCoverage" in u]), 0)   # all fresh
        for f in (self.dir / "forecastmap" / "cloud").glob("*.npy"):
            import os
            os.utime(f, (f.stat().st_mtime - 7 * 3600,) * 2)
        self.fm.refresh()
        again = [u for u in self.geo.asked if "GetCoverage" in u and "HRDPS.CONTINENTAL_NT" in u]
        self.assertGreater(len(again), 4)   # upcoming hours asked for again; the past hour is not

    def test_fetch_now_reports_running_and_new_maps(self):
        self.assertTrue(self.fm.refresh_now()["ok"])
        self.assertTrue(self.fm.state["running"])          # the page's first look sees it at once
        self.fm._now_thread.join(60)
        st = self.fm.state
        self.assertFalse(st["running"])
        self.assertGreater(st["new"], 0)
        self.fm.refresh_now(); self.fm._now_thread.join(60)
        self.assertEqual(self.fm.state["new"], 0)           # nothing newer: the page says the maps are current

    def test_north_america_on_demand_and_a_far_point(self):
        self.fm.refresh()
        self.assertEqual(self.fm.info()["wide"], {})                  # nothing wide until a viewer asks
        n = len(self.geo.asked)
        self.fm._wide_fetch("cloud")
        wide = [u for u in self.geo.asked[n:] if "GetCoverage" in u]
        self.assertTrue(wide)
        for u in wide:
            self.assertIn("subset=lat(20,60)", u)                     # the fixed North America box, never the site
            self.assertIn("subset=lon(-130,-50)", u)
        ts = self.fm.info()["wide"]["cloud"]
        self.assertTrue(ts)
        self.assertEqual(self.fm.image("na_cloud", ts[0]).suffix, ".webp")
        self.assertIsNone(self.fm.image("na_etc", ts[0]))
        p = self.fm.point(33.5, 263.0)                                # Texas: outside the site box
        self.assertTrue(p["rows"])
        self.assertIn("cloud", p["rows"][0])
        again = fm.ForecastMap(self.dir, lambda: (46.0, 292.2), get=self.geo, clock=lambda: self.now)
        again._wide_scan("cloud")
        self.assertEqual(again.wide["cloud"], ts)                    # found on disk after a restart

    def test_want_wide_starts_once_and_refuses_unknown_layers(self):
        self.assertFalse(self.fm.want_wide("../x")["ok"])
        self.fm.want_wide("cloud")
        t = self.fm._wide_thread
        self.fm.want_wide("cloud")
        self.assertIs(self.fm._wide_thread, t)
        self.fm.stop(); t.join(30)

    def test_street_base_from_cached_tiles(self):
        from PIL import Image
        asked = []
        def fetch(url):
            asked.append(url)
            buf = io.BytesIO(); Image.new("RGB", (256, 256), (200, 100, 50)).save(buf, "PNG"); return buf.getvalue()
        b = fm.street(self.dir / "tiles", "osm", 44.0, 47.0, -70.0, -66.0, 400, 300, fetch=fetch)
        im = Image.open(io.BytesIO(b))
        self.assertEqual(im.size, (400, 300))
        self.assertTrue(asked and all(u.startswith("https://tile.openstreetmap.org/") for u in asked))
        n = len(asked)
        fm.street(self.dir / "tiles", "osm", 44.0, 47.0, -70.0, -66.0, 400, 300, fetch=fetch)
        self.assertEqual(len(asked), n)                               # the second look comes from the cache
        with self.assertRaises(ValueError):
            fm.street(self.dir / "tiles", "evil", 44.0, 47.0, -70.0, -66.0, 400, 300, fetch=fetch)

    def test_off_fetches_nothing(self):
        self.fm.set_enabled(False)
        self.fm.refresh()
        self.assertEqual(self.geo.asked, [])
        again = fm.ForecastMap(self.dir, lambda: (46.0, 292.2), get=self.geo)
        self.assertFalse(again.state["enabled"])   # remembered


if __name__ == "__main__":
    unittest.main()
