"""Satellites and aircraft: crossing prediction, aircraft feeds, and the Autorun wait."""

from __future__ import annotations

import json
import time
from datetime import timedelta
import unittest
import _path  # noqa: F401
import numpy as np
from acave_api import astro, traffic
from acave_api.camera import CameraService
from acave_api.traffic import Satrec, SatrecArray, TrafficService, closest_approach, unit
from fake_rig import CAM, FakeRigServer
from helpers import MountFixture, wait


class Geometry(unittest.TestCase):
    def test_closest_approach_between_samples(self):
        # an object jumping 8 deg per sample passes 0.2 deg from the centre between two samples
        alt = np.array([[50.2, 50.2, 50.2]])
        az = np.array([[172.0, 180.0 + 0.0, 188.0]]) - 4.0   # samples at 168, 176, 184: centre at 180
        centre = unit(np.full(3, 50.0), np.full(3, 180.0))
        ang, k = closest_approach(unit(alt, az), centre)
        self.assertLess(ang[0], 0.3)   # 0.2 deg off, plus up to ~0.07 deg from using the chord between samples
        self.assertGreater(k[0], 1.0)


ISS = ("1 25544U 98067A   26304.75703383  .00006360  00000-0  12291-3 0  9994",
       "2 25544  51.6332 344.2755 0007028 332.5119  27.5497 15.49131714592920")


@unittest.skipIf(Satrec is None, "needs python3-sgp4")
class SourceTests(unittest.TestCase):
    """When CelesTrak stops answering (not even ping), Space-Track, then SatNOGS, stand in."""

    def make(self, celestrak_ok=False, spacetrack=None, satnogs_ok=True):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        self.urls = []

        def fetch(url, timeout=20):
            self.urls.append(url)
            if "celestrak" in url:
                if celestrak_ok:
                    return f"ISS (ZARYA)\n{ISS[0]}\n{ISS[1]}\n".encode()
                raise OSError("timed out")
            if "satnogs" in url and satnogs_ok:
                return json.dumps([{"tle0": "0 ISS (ZARYA)", "tle1": ISS[0], "tle2": ISS[1]},
                                   {"tle0": "0 SOME CUBESAT", "tle1": ISS[0].replace("25544", "99999"),
                                    "tle2": ISS[1].replace("25544", "99999")}]).encode()
            raise OSError("down")
        t = TrafficService(SimpleNamespace(state_dir=Path(tempfile.mkdtemp())), None, None, fetch=fetch)
        t.settings.groups = ["stations"]
        t.spacetrack_check = lambda: ""
        if spacetrack is not None:
            t.set_spacetrack("me@example.org", "secret")
            t.spacetrack_fetch = spacetrack
        return t

    def test_a_refused_login_is_said_even_when_satnogs_stands_in(self):
        """Space-Track refusing the login: SatNOGS's 33 satellites must not come up with nothing saying why."""
        def refused(q):
            raise ValueError("Space-Track refused the login: check the user name (e-mail) and password")
        t = self.make(spacetrack=refused)
        t.load_tles()
        self.assertEqual(t.tle_sources, {"stations": "SatNOGS (partial)"})
        self.assertIn("refused the login", t.tle_error)

    def test_saving_a_login_tries_it(self):
        t = self.make()
        t.spacetrack_check = lambda: "Space-Track refused the login: check the user name (e-mail) and password"
        out = t.set_spacetrack("me@example.org", "wrong")
        self.assertEqual((out["spacetrack_set"], out["login_ok"]), (True, False))
        self.assertIn("refused", out["login_error"])
        self.assertNotIn("wrong", json.dumps(out))

    def test_a_working_login_fetches_the_stand_in_lists_again(self):
        t = self.make()
        t.load_tles()                                            # SatNOGS: no login yet
        self.assertEqual(t.tle_sources, {"stations": "SatNOGS (partial)"})
        t.spacetrack_fetch = lambda q: f"0 ISS (ZARYA)\n{ISS[0]}\n{ISS[1]}\n".encode()
        self.assertTrue(t.set_spacetrack("me@example.org", "right")["login_ok"])
        t.load_tles()
        self.assertEqual(t.tle_sources, {"stations": "Space-Track"})

    def test_where_each_list_came_from_is_kept_over_a_restart(self):
        from types import SimpleNamespace
        t = self.make()
        t.load_tles()
        again = TrafficService(SimpleNamespace(state_dir=t.dir.parent), None, None, fetch=lambda u, timeout=20: b"")
        self.assertEqual(again.tle_sources, {"stations": "SatNOGS (partial)"})

    def test_a_stand_in_list_is_tried_again_sooner(self):
        import os
        import time
        from acave_api.traffic import TLE_RETRY_S
        t = self.make()
        t.load_tles()
        f = t.dir / "stations.txt"
        old = time.time() - TLE_RETRY_S - 60                    # older than the retry wait, far from 12 h
        os.utime(f, (old, old))
        before = len(self.urls)
        t.load_tles(force=True)
        self.assertGreater(len(self.urls), before)               # asked again

    def test_celestrak_first(self):
        t = self.make(celestrak_ok=True, spacetrack=lambda q: self.fail("not needed"))
        t.load_tles()
        self.assertEqual((t._sat_names, t.tle_sources), (["ISS (ZARYA)"], {"stations": "CelesTrak"}))  # noqa: SLF001

    def test_space_track_when_celestrak_is_silent(self):
        asked = []
        t = self.make(spacetrack=lambda q: asked.append(q) or f"0 ISS (ZARYA)\n{ISS[0]}\n{ISS[1]}\n".encode())
        t.load_tles()
        self.assertEqual(t._sat_names, ["ISS (ZARYA)"])          # noqa: SLF001 - "0 " dropped from the name
        self.assertEqual(t.tle_sources, {"stations": "Space-Track"})
        self.assertIn("25544", asked[0])
        self.assertEqual(t.tle_error, "")

    def test_rocket_bodies_come_from_space_track_only(self):
        """Spent upper stages in low orbit, a group only Space-Track can give."""
        asked = []
        rb = f"0 SL-16 R/B\n{ISS[0].replace('25544', '22285')}\n{ISS[1].replace('25544', '22285')}\n".encode()
        t = self.make(celestrak_ok=True, spacetrack=lambda q: asked.append(q) or rb)
        t.settings.groups = ["rocket-bodies"]
        t.load_tles()
        self.assertEqual(t._sat_names, ["SL-16 R/B"])            # noqa: SLF001
        self.assertEqual(t.tle_sources, {"rocket-bodies": "Space-Track"})
        self.assertIn("ROCKET%20BODY", asked[0])
        self.assertFalse(any("celestrak" in u for u in self.urls))   # never asked CelesTrak for it
        # without a login: said plainly, nothing loaded, and no stand-in list
        t2 = self.make(celestrak_ok=True)
        t2.settings.groups = ["rocket-bodies"]
        t2.load_tles()
        self.assertEqual(t2._sat_names, [])                       # noqa: SLF001
        self.assertIn("Space-Track login", t2.tle_error)

    def test_satnogs_without_a_login_cut_to_the_group(self):
        t = self.make()
        t.load_tles()
        self.assertEqual(t._sat_names, ["ISS (ZARYA)"])          # noqa: SLF001 - the cubesat is not a station
        self.assertEqual(t.tle_sources, {"stations": "SatNOGS (partial)"})

    def test_nothing_answers(self):
        t = self.make(satnogs_ok=False, spacetrack=lambda q: (_ for _ in ()).throw(OSError("no")))
        t.load_tles()
        self.assertEqual(t._sat_names, [])                       # noqa: SLF001
        for src in ("CelesTrak", "Space-Track", "SatNOGS"):
            self.assertIn(src, t.tle_error)

    def test_the_bright_list_is_not_asked_of_space_track(self):
        """"large radar size" must not stand in for CelesTrak's ~150 brightest (it gave 19 207)."""
        t = self.make(spacetrack=lambda q: self.fail("no Space-Track query for visual"))
        t.settings.groups = ["visual"]
        t.load_tles()
        self.assertEqual(t._sat_names, [])                       # noqa: SLF001 - no real bright list yet: none

    def test_the_bright_list_falls_back_only_to_its_own_satellites(self):
        """"visual" must not take SatNOGS's whole list (14 000): the pass alerts froze AstroCave."""
        t = self.make()
        t.settings.groups = ["visual"]
        t.dir.mkdir(parents=True, exist_ok=True)
        (t.dir / "visual.txt").write_text(f"ISS (ZARYA)\n{ISS[0]}\n{ISS[1]}\n")   # the last real (CelesTrak) list
        import os
        os.utime(t.dir / "visual.txt", (0, 0))                                      # old: refreshed now
        t.load_tles()
        self.assertEqual(t._sat_names, ["ISS (ZARYA)"])          # noqa: SLF001 - not the cubesat
        self.assertEqual(t.tle_sources, {"visual": "SatNOGS (partial)"})

    def test_a_whole_catalogue_saved_as_the_bright_list_is_left_out(self):
        t = self.make(satnogs_ok=False)
        t.settings.groups = ["visual"]
        t.dir.mkdir(parents=True, exist_ok=True)
        rows = "".join(f"SAT {n}\n{ISS[0].replace('25544', str(n))}\n{ISS[1].replace('25544', str(n))}\n"
                       for n in range(30000, 30500))
        (t.dir / "visual.txt").write_text(rows)                                     # 500: a fallback's dump
        t.load_tles()
        self.assertEqual(t._sat_names, [])                       # noqa: SLF001
        self.assertIn("whole catalogue", t.tle_error)

    def test_the_login_stays_on_the_pi(self):
        import stat
        t = self.make(spacetrack=lambda q: b"")
        self.assertEqual(stat.S_IMODE(t.st_file.stat().st_mode), 0o600)
        self.assertNotIn("secret", json.dumps(t.set_spacetrack("me@example.org", "secret")))
        self.assertFalse(t.set_spacetrack("", "")["spacetrack_set"])


class TrafficTests(unittest.TestCase):
    def setUp(self):
        import acave_api.traffic as tr
        old = tr.DODGE_MIN_S
        tr.DODGE_MIN_S = 0.0   # the tests' frames are 0.05 s standing in for real ones (short frames skip)
        self.addCleanup(setattr, tr, "DODGE_MIN_S", old)
        self.f = MountFixture({"dec": 40.0}, server_cls=FakeRigServer)
        self.f.cfg.data_dir, self.f.cfg.camera.min_free_mb = self.f.tmp / "data", 0
        self.cam = CameraService(self.f.hub, self.f.cfg)
        self.urls: list[str] = []
        self.feed = b"{}"
        self.t = TrafficService(self.f.cfg, self.f.mount, self.cam, fetch=self.fetch, sleep=lambda s: None)
        wait(lambda: self.f.hub.values(CAM, "UPLOAD_MODE").get("UPLOAD_LOCAL"), what="camera")
        self.f.mount.unpark()

    def tearDown(self):
        self.f.close()

    def fetch(self, url, timeout=10):
        self.urls.append(url)
        return self.feed

    def fake_satellite(self, crosses_at_s: float | None):
        """A satellite that sweeps through the field centre at a given time (or misses by 5 deg)."""
        pos = self.f.mount.status()["position"]

        def sat_altaz(times, arr=None, site=None, index=None):
            t0 = times[0]
            s = np.array([(t - t0).total_seconds() for t in times])
            at = crosses_at_s if crosses_at_s is not None else 0.0
            alt = pos["alt_deg"] + (s - at) * 0.5 + (0 if crosses_at_s is not None else 5.0)
            az = np.full(len(times), pos["az_deg"])
            n = 1 if index is None else len(index)
            return np.repeat(alt[None, :], n, 0), np.repeat(az[None, :], n, 0), np.ones((n, len(times)), bool)
        self.t.sat_altaz = sat_altaz
        self.t._sat_names = ["TESTSAT 1"]  # noqa: SLF001

    def test_the_coarse_screen_gives_the_same_crossings(self):
        """19,721 satellites took 6-20 s a check on a Pi; a 20 s coarse screen first, same answers."""
        self.t.update_settings({"fov_radius_deg": 0.5, "margin_deg": 0.1, "aircraft": "off"})
        pos = self.f.mount.status()["position"]
        rng = np.random.default_rng(3)
        n = 400
        # 400 satellites in straight lines across the sky at 0.2-1.5 deg/s; a few pass through the field
        a0 = rng.uniform(-60, 60, n); z0 = rng.uniform(-60, 60, n)
        va = rng.uniform(-1.0, 1.0, n); vz = rng.uniform(-1.5, 1.5, n)
        hit = [7, 123, 301]
        for k, tc in zip(hit, (40.0, 155.0, 260.0)):
            a0[k], z0[k] = -va[k] * tc, -vz[k] * tc
        calls = []

        def sat_altaz(times, arr=None, site=None, index=None):
            t0 = times[0]
            s = np.array([(t - t0).total_seconds() for t in times])
            idx = np.arange(n) if index is None else np.array(index, int)
            calls.append(len(idx))
            alt = pos["alt_deg"] + a0[idx, None] + va[idx, None] * s[None, :]
            az = pos["az_deg"] + (z0[idx, None] + vz[idx, None] * s[None, :]) / max(0.2, np.cos(np.radians(pos["alt_deg"])))
            return alt, az, np.ones((len(idx), len(times)), bool)
        self.t.sat_altaz = sat_altaz
        self.t._sat_names = [f"SAT {i}" for i in range(n)]   # noqa: SLF001
        self.f.mount.status = lambda: {"connected": True, "tracking": False, "position": pos}
        screened = sorted(h["name"] for h in self.t.crossings(300.0))
        fine_rows = calls[-1]
        self.t._near_field = lambda times, centre, limit, count: list(range(count))   # noqa: SLF001 - everything
        full = sorted(h["name"] for h in self.t.crossings(300.0))
        self.assertEqual(screened, full)
        self.assertTrue({f"SAT {k}" for k in hit} <= set(full))
        self.assertLess(fine_rows, n / 2)   # a crowded test sky; on the real sky most satellites are far from the field

    def test_predicts_a_satellite_crossing(self):
        self.t.update_settings({"fov_radius_deg": 0.5, "margin_deg": 0.1, "aircraft": "off"})
        self.fake_satellite(30.0)
        hits = self.t.crossings(60.0)
        self.assertEqual([h["name"] for h in hits], ["TESTSAT 1"])
        self.assertAlmostEqual(hits[0]["in_s"], 30.0, delta=2.5)
        self.fake_satellite(None)
        self.assertEqual(self.t.crossings(60.0), [])

    def test_celestrak_not_updated_is_up_to_date_and_failures_back_off(self):
        import io
        import os
        import time as _t
        import urllib.error
        from acave_api import traffic as tmod
        if tmod.Satrec is None:
            self.skipTest("sgp4 not installed")
        self.t.update_settings({"groups": ["stations"]})
        f = self.t.dir / "stations.txt"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("ISS (ZARYA)\n"
                     "1 25544U 98067A   26295.50000000  .00016717  00000-0  10270-3 0  9005\n"
                     "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537\n")
        old = _t.time() - 13 * 3600
        os.utime(f, (old, old))
        calls = []

        def not_updated(url, timeout=20):
            calls.append(url)
            raise urllib.error.HTTPError(url, 403, "Forbidden", None, io.BytesIO(
                b"GP data has not updated since your last successful\ndownload of GROUP=stations"))
        self.t.fetch = not_updated
        self.t.load_tles(force=True)
        self.assertEqual(self.t.tle_error, "")                         # was shown as an error before
        self.assertGreater(f.stat().st_mtime, old + 3600)             # cache marked fresh: no retry for 12 h
        self.assertEqual(self.t._sat_names, ["ISS (ZARYA)"])           # noqa: SLF001

        os.utime(f, (old, old))
        def down(url, timeout=20):
            calls.append(url)
            raise OSError("network unreachable")
        self.t.fetch = down
        self.t.load_tles(force=True)
        self.assertIn("network unreachable", self.t.tle_error)
        n = len(calls)
        self.t.load_tles(force=True)                                   # e.g. an API restart soon after
        self.assertEqual(len(calls), n)                                # backs off instead of asking again

    def test_readsb_aircraft_overhead(self):
        lat, lon = self.f.mount._site("ZWO AM5")  # noqa: SLF001
        self.feed = json.dumps({"now": astro.now().timestamp(), "aircraft": [
            {"hex": "abc123", "flight": "ACA123 ", "lat": lat, "lon": lon - 360, "alt_geom": 33000, "gs": 0,
             "track": 90, "seen_pos": 0.0},
            {"hex": "gnd", "lat": lat, "lon": lon, "alt_baro": "ground"}]}).encode()
        self.t.update_settings({"aircraft": "url", "aircraft_url": "http://adsb.local/data/aircraft.json",
                                "satellites": False})
        sky = self.t.sky()
        self.assertEqual(len(sky["aircraft"]), 1)
        a = sky["aircraft"][0]
        self.assertEqual(a["callsign"], "ACA123")
        self.assertGreater(a["alt"], 89.0)                    # straight overhead
        self.assertAlmostEqual(a["dist_km"], 10.06, delta=0.05)

    def test_observatory_height_matters_for_nearby_aircraft(self):
        lat, lon = self.f.mount._site("ZWO AM5")  # noqa: SLF001
        self.feed = json.dumps({"now": astro.now().timestamp(), "aircraft": [   # 10 km north, 1 km up
            {"hex": "low1", "lat": lat + 0.09, "lon": lon - 360, "alt_geom": 3281, "gs": 0, "track": 0,
             "seen_pos": 0.0}]}).encode()
        self.t.update_settings({"aircraft": "url", "aircraft_url": "http://adsb.local/data/aircraft.json",
                                "satellites": False})
        at_sea_level = self.t.sky()["aircraft"][0]["alt"]
        self.t.height_source = lambda: 300.0                   # the observatory 300 m up (GPS)
        self.t.aircraft_utc = 0
        up_high = self.t.sky()["aircraft"][0]["alt"]
        self.assertAlmostEqual(at_sea_level - up_high, 1.7, delta=0.3)   # the plane sits ~1.7 deg lower
        self.t.height_source = lambda: (_ for _ in ()).throw(RuntimeError("no mount"))
        self.assertAlmostEqual(self.t._height_km(), 0.0)  # noqa: SLF001 - no height: sea level

    def test_adsblol_point_query(self):
        lat, lon = self.f.mount._site("ZWO AM5")  # noqa: SLF001
        self.feed = json.dumps({"now": astro.now().timestamp() * 1000, "ac": [
            {"hex": "c00e25", "flight": "ACA639  ", "lat": lat + 0.3, "lon": lon - 360, "alt_geom": 38900, "gs": 412.7,
             "track": 276.5, "geom_rate": 32, "seen_pos": 0.3}]}).encode()
        self.t.update_settings({"aircraft": "adsblol", "satellites": False})
        sky = self.t.sky()
        self.assertTrue(self.urls[-1].startswith("https://api.adsb.lol/v2/point/"))
        parts = self.urls[-1].rsplit("/", 3)[1:]
        self.assertEqual(float(parts[0]), round(lat * 2) / 2)   # rounded site only
        self.assertEqual(parts[2], "120")
        self.assertEqual([a["callsign"] for a in sky["aircraft"]], ["ACA639"])
        self.assertAlmostEqual(sky["aircraft"][0]["alt"], 19.4, delta=0.5)   # 33 km away, 11.9 km up, Earth curving

    def test_sky_map_at_another_place_shows_that_places_aircraft(self):
        lat, lon = self.f.mount._site("ZWO AM5")  # noqa: SLF001
        tokyo = (35.68, 139.69)
        self.feed = json.dumps({"now": astro.now().timestamp() * 1000, "ac": [   # over Tokyo, 10 km up
            {"hex": "86d5a1", "flight": "JAL5", "lat": tokyo[0], "lon": tokyo[1], "alt_geom": 32808, "gs": 0,
             "track": 0, "seen_pos": 0.0}]}).encode()
        self.t.update_settings({"aircraft": "adsblol", "satellites": False})
        sky = self.t.sky(*tokyo)
        parts = self.urls[-1].rsplit("/", 3)[1:]
        self.assertEqual((float(parts[0]), float(parts[1])), (35.5, 139.5))   # asked about Tokyo, rounded
        self.assertEqual(sky["site"], {"lat": tokyo[0], "lon": tokyo[1]})
        self.assertGreater(sky["aircraft"][0]["alt"], 89.0)                    # overhead in Tokyo
        self.assertEqual(self.t.aircraft, [])                                  # the telescope's list is untouched
        n = len(self.urls)
        self.t.sky(*tokyo)
        self.assertEqual(len(self.urls), n)                                    # cached for that place
        self.t.sky(51.51, -0.13)                                               # London: asks again
        self.assertEqual(float(self.urls[-1].rsplit("/", 3)[1]), 51.5)
        home = self.t.sky(lat, lon)                                            # the telescope's own site
        self.assertIsNone(home["site"])
        self.assertEqual(float(self.urls[-1].rsplit("/", 3)[1]), round(lat * 2) / 2)
        self.t.update_settings({"aircraft": "url", "aircraft_url": "http://adsb.local/data/aircraft.json"})
        self.assertIn("near the telescope", " ".join(self.t.sky(*tokyo)["errors"]))

    @unittest.skipIf(Satrec is None, "python3-sgp4 not installed")
    def test_satellites_are_seen_from_the_chosen_place(self):
        iss = ("ISS (ZARYA)", "1 25544U 98067A   26295.50000000  .00016717  00000-0  30000-3 0  9990",
               "2 25544  51.6400 120.0000 0005000  90.0000 270.0000 15.50000000400000")
        self.t._use([iss[1:]], [iss[0]], ["stations"], ["25544"])  # noqa: SLF001
        times = [astro.now()]
        home = self.t.sat_altaz(times)[0][0, 0]
        far = self.t.sat_altaz(times, site=(-33.87, 151.21, 0.0))[0][0, 0]
        self.t._site = lambda: (-33.87, 151.21)  # noqa: SLF001 - as if the telescope stood in Sydney
        self.assertAlmostEqual(far, self.t.sat_altaz(times)[0][0, 0], places=6)
        self.assertNotAlmostEqual(far, home, places=2)

    @unittest.skipIf(Satrec is None, "python3-sgp4 not installed")
    def test_the_worker_process_gives_the_same_positions(self):
        """Positions are worked out in a worker process (a crossing check held AstroCave ~30 s); in blocks
        (~16 000 at once took >1 GB on the Pi). Same answers as here, for all or some satellites."""
        from acave_api import satworker
        line1 = "1 25544U 98067A   26295.50000000  .00016717  00000-0  30000-3 0  9990"
        pairs = [(line1, f"2 25544  51.6400 {20 * k:8.4f} 0005000  90.0000 {35 * k % 360:8.4f} 15.50000000400000")
                 for k in range(7)]
        times = [astro.now() + timedelta(seconds=10 * k) for k in range(5)]
        self.t._use(pairs, [f"S{k}" for k in range(7)], ["visual"] * 7, [str(k) for k in range(7)])  # noqa: SLF001
        from acave_api import traffic as tmod
        self.t.worker = None
        old_block, tmod.SAT_BLOCK = tmod.SAT_BLOCK, 3                # here in blocks of 3, the worker's of 1000
        here, some_here = self.t.sat_altaz(times), self.t.sat_altaz(times, index=[5, 1])
        tmod.SAT_BLOCK = old_block
        self.t.worker = satworker.SatWorker()
        self.addCleanup(self.t.worker.close)
        there, some_there = self.t.sat_altaz(times), self.t.sat_altaz(times, index=[5, 1])
        for a, b in zip(here, there):
            self.assertEqual(a.shape, (7, 5))
            np.testing.assert_allclose(a, b)
        for a, b in zip(some_here, some_there):
            self.assertEqual(a.shape, (2, 5))
            np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(some_there[0], there[0][[5, 1]])
        self.t.worker._known.clear()       # as if the worker had been restarted: it asks for the list again
        self.t.worker._reset()
        np.testing.assert_allclose(self.t.sat_altaz(times)[0], here[0])

    def test_opensky_box_is_rounded_and_budgeted(self):
        self.feed = json.dumps({"time": 0, "states": []}).encode()
        self.t.update_settings({"aircraft": "opensky", "satellites": False, "opensky_daily_budget": 1})
        self.t.refresh_aircraft(0)
        url = self.urls[-1]
        lat, _ = self.f.mount._site("ZWO AM5")  # noqa: SLF001
        q = dict(kv.split("=") for kv in url.split("?")[1].split("&"))
        self.assertEqual(float(q["lamin"]) + 1.5, round(lat * 2) / 2)   # only a rounded box leaves the Pi
        self.t.aircraft_utc = 0
        self.t.refresh_aircraft(0)
        self.assertEqual(len(self.urls), 1)                   # budget of one used up
        self.assertIn("budget", self.t.aircraft_error)

    def test_autorun_waits_for_the_crossing(self):
        self.t.update_settings({"avoid": True, "max_wait_s": 60, "aircraft": "off"})
        calls = []

        notes = []

        def crossings(seconds, start=None):
            calls.append(seconds)
            if self.cam.capture.note:
                notes.append(self.cam.capture.note)
            return [{"kind": "satellite", "name": "TESTSAT", "in_s": 3.0, "miss_deg": 0.1}] if len(calls) == 1 else []
        self.t.crossings = crossings
        cap = self.cam.expose(0.05, save="autorun", target="T", count=1, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(len(calls), 2)                       # checked, waited, checked again, then shot
        # the page says what it is waiting for, not only "waiting"
        self.assertEqual(notes, ["satellite TESTSAT crosses the field in 3 s: starting in 7 s"])
        self.assertEqual(cap.note, "")
        self.assertEqual(cap.saved, 1)


    def test_an_unavoidable_crossing_does_not_hold_the_frame(self):
        # a crossing that cannot be dodged must not hold the frame the whole 60 s only to take it anyway
        self.t.update_settings({"avoid": True, "max_wait_s": 60, "aircraft": "off"})
        calls = []

        def crossings(seconds, start=None):   # a train of satellites every 6 s: never a clear 5 s
            calls.append(seconds)
            return [{"kind": "satellite", "name": f"S{k}", "in_s": 1.0 + 6 * k, "miss_deg": 0.1}
                    for k in range(int(seconds / 6) + 1)]
        self.t.crossings = crossings
        t0 = time.monotonic()
        cap = self.cam.expose(0.05, save="autorun", target="T", count=1, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(len(calls), 1)                       # looked once, saw no gap, started
        self.assertLess(time.monotonic() - t0, 8.0)

    def test_a_hold_says_what_it_was_for(self):
        """The dodge is meant to be part of the features: it says what it dodged."""
        self.t.update_settings({"avoid": True, "max_wait_s": 60, "aircraft": "off"})
        said, calls = [], []
        self.t.on_dodge = said.append

        def crossings(seconds, start=None):
            calls.append(seconds)
            return [{"kind": "satellite", "name": "STARLINK-1234", "in_s": 2.0, "miss_deg": 0.4}] if len(calls) == 1 else []
        self.t.crossings = crossings
        cap = self.cam.expose(0.05, save="autorun", target="M 31", count=1, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(len(said), 1)
        self.assertIn("M 31 frame", said[0])
        self.assertIn("STARLINK-1234 (0.4° away)", said[0])
        self.assertIn("waited 6 s", said[0])
        self.assertEqual(self.t.status()["dodges"][-1]["objects"][0]["name"], "STARLINK-1234")

    def test_least_busy_start(self):
        sat = lambda s: {"kind": "satellite", "name": "X", "in_s": s, "miss_deg": 0.1}   # noqa: E731
        # three crossings in the next 40 s, then one more at 90 s: a 300 s frame cannot be clear, but starting at 44 s
        # leaves only the last one in it (a 60 s budget: no clear window)
        best, n_best, n_now = traffic.least_busy_start([sat(5), sat(20), sat(40), sat(90)], 300, 60)
        self.assertEqual((best, n_best, n_now), (44.0, 1, 4))
        # an even train: no start is better than now
        train = [sat(1.0 + 6 * k) for k in range(60)]
        best, n_best, n_now = traffic.least_busy_start(train, 30, 60)
        self.assertEqual(best, 0.0)

    def test_a_long_frame_may_wait_longer(self):
        self.t.update_settings({"avoid": True, "max_wait_s": 60, "aircraft": "off"})
        asked = []

        def crossings(seconds, start=None):
            asked.append(seconds)
            return []
        self.t.crossings = crossings
        cap = self.cam.expose(0.05, save="autorun", target="T", count=1, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertAlmostEqual(asked[0], 0.05 + 5 + 60, places=1)    # a short frame: the usual 60 s
        from types import SimpleNamespace
        asked.clear()
        self.t._before_frame("cam", SimpleNamespace(seconds=300.0, index=1, target="Cygnus", state="", note=""))  # noqa: SLF001
        self.assertAlmostEqual(asked[0], 300 + 5 + 150, places=1)    # 300 s: up to 150 s

    def test_the_next_frames_satellites_are_worked_out_ahead(self):
        """A check over a 300 s frame took tens of seconds and every frame started that late.
        The satellites for the next frame are worked out while this one exposes; the frame then uses them at once."""
        self.t.update_settings({"aircraft": "off", "fov_radius_deg": 1.0, "margin_deg": 0.1})
        base = self.f.mount.status
        self.f.mount.status = lambda: {**base(), "tracking": True}   # imaging: the mount tracks
        self.fake_satellite(40.0)                     # sweeps through the field 40 s after the check's start
        now = [self.t.clock()]
        self.t.clock = lambda: now[0]
        self.t._prefetch(now[0], 200.0)              # noqa: SLF001
        wait(lambda: self.t._pre is not None, what="the check ahead")   # noqa: SLF001
        live = []
        self.t.crossings = lambda *a, **k: live.append(a) or []
        now[0] += timedelta(seconds=10)               # the next frame comes 10 s later
        hits = self.t._frame_hits(120.0)              # noqa: SLF001
        self.assertEqual(live, [])                    # nothing worked out now
        self.assertTrue(self.t.ahead_used)
        self.assertEqual([h["name"] for h in hits], ["TESTSAT 1"])
        self.assertAlmostEqual(hits[0]["in_s"], 30.0, delta=2.5)   # 40 s from the check's start = 30 s from now
        self.assertTrue(self.t.status()["last_check"]["ahead"])
        # not covering the time asked (the frame and its wait run past what was worked out): checked now
        self.t._frame_hits(250.0)                     # noqa: SLF001
        self.assertEqual(len(live), 1)
        # another place in the sky (a new target): checked now, never the old field's answer
        real = self.f.mount.status
        moved = lambda: {**real(), "position": {**real()["position"], "dec_deg": real()["position"]["dec_deg"] + 1}}  # noqa: E731
        self.f.mount.status = moved
        self.t._frame_hits(60.0)                      # noqa: SLF001
        self.assertEqual(len(live), 2)
        self.f.mount.status = real
        # too old: checked now
        self.t._pre["made"] -= traffic.PREFETCH_MAX_AGE_S + 1   # noqa: SLF001
        self.t._frame_hits(60.0)                      # noqa: SLF001
        self.assertEqual(len(live), 3)

    def test_a_frame_run_works_out_the_next_frame_ahead(self):
        self.t.update_settings({"avoid": True, "max_wait_s": 60, "aircraft": "off"})
        asked = []
        self.t._prefetch = lambda start, seconds: asked.append(seconds)   # noqa: SLF001
        self.t.crossings = lambda *a, **k: []
        cap = self.cam.expose(0.05, save="autorun", target="T", count=3, wait=True)
        self.assertEqual(cap.state, "done", cap.error)
        self.assertEqual(len(asked), 2)               # before frames 1 and 2 (none after the last)

    def test_clear_start(self):
        sat = lambda s: {"kind": "satellite", "name": "X", "in_s": s, "miss_deg": 0.1}   # noqa: E731
        self.assertEqual(traffic.clear_start([], 30, 60), 0.0)
        self.assertEqual(traffic.clear_start([sat(50)], 30, 60), 0.0)        # after the frame: no wait
        self.assertEqual(traffic.clear_start([sat(10)], 30, 60), 14.0)       # just past it
        self.assertEqual(traffic.clear_start([sat(10), sat(30)], 30, 60), 34.0)
        self.assertEqual(traffic.clear_start([sat(10), sat(50)], 30, 60), 14.0)   # 14..44 is clear of 46..54
        self.assertIsNone(traffic.clear_start([sat(10)], 30, 5))             # the wait would be too long



class ShortFrames(unittest.TestCase):
    def test_millisecond_frames_are_never_held(self):
        """40 Moon frames of 4 ms each waited minutes for "LES 6 (+7 more)"."""
        import acave_api.traffic as tr
        from types import SimpleNamespace as NS
        t = tr.TrafficService.__new__(tr.TrafficService)
        t.settings = NS(avoid=True, max_wait_s=60.0)
        t.crossings = lambda seconds: (_ for _ in ()).throw(AssertionError("no prediction for a 4 ms frame"))
        self.assertFalse(t._before_frame("cam", NS(seconds=0.004, index=1, target="Moon", state="", note="")))  # noqa: SLF001

if __name__ == "__main__":
    unittest.main()
