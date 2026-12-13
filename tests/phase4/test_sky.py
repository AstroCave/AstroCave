"""Sky atlas: catalogue search, visibility tonight, the API routes and map data."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
from acave_api import astro
from acave_api.sky import SkyCatalog, dark_mask, where
from helpers import MountFixture


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = SkyCatalog()

    def first(self, q):
        return self.c.search(q, 5)[0]["name"]

    def test_search(self):
        self.assertEqual(self.first("M31"), "M 31")
        self.assertEqual(self.first("m 31"), "M 31")
        self.assertEqual(self.first("NGC 224"), "M 31")            # an alias finds the Messier entry
        self.assertEqual(self.first("ngc0224"), "M 31")
        self.assertEqual(self.first("Andromeda Galaxy"), "M 31")
        self.assertEqual(self.first("orion nebula"), "M 42")
        self.assertEqual(self.first("NGC 7000"), "NGC 7000")
        self.assertEqual(self.first("horsehead"), "B 33")
        self.assertEqual(self.first("Vega"), "Vega")
        self.assertEqual(self.first("M102"), "M 101")              # OpenNGC: M102 is M101
        self.assertEqual(self.c.search("", 5), [])
        self.assertEqual(self.c.search("zzzz-nothing", 5), [])

    def test_nearest_object_to_a_solved_centre(self):
        # the Target field after a plate solve: the most prominent object in the field, not just the closest
        self.assertEqual(self.c.nearest(0.7123, 41.27, 1.3)["name"], "M 31")      # M 32 and M 110 are closer to some spots
        self.assertIsNone(self.c.nearest(12.0, -89.5, 0.05))

    def test_catalogue_contents(self):
        ms = {o["name"] for o in self.c.objects if o["name"].startswith("M ")}
        self.assertEqual(len(ms), 109)
        m31 = self.c.get("M31")
        self.assertAlmostEqual(m31["ra"], 0.7123, places=3)
        self.assertAlmostEqual(m31["dec"], 41.269, places=2)
        self.assertEqual(self.c.get("M 42")["id"], "M42")
        objs = self.c.map_objects()
        names = [o[1] for o in objs]
        self.assertTrue(all(f"M {n}" in names for n in (1, 31, 42, 45, 101)))
        orion = {o[1] for o in objs if o[1] in ("B 33", "NGC 2024", "NGC 1977", "NGC 2174", "IC 434")}
        self.assertEqual(len(orion), 5)                             # Horsehead, Flame, Running Man, Monkey Head
        self.assertTrue(2000 < len(objs) < 4000)

    def test_visibility(self):
        t = datetime(2026, 10, 21, 2, 0, tzinfo=timezone.utc)   # 22:00 EDT
        lat, lon = 46.0, 292.0
        m31 = where(self.c.get("M31"), lat, lon, t, 15.0)
        self.assertAlmostEqual(m31["max_alt_deg"], 85.4, delta=0.1)   # Dec of date 41.43 (J2000 41.27 + precession)
        self.assertGreater(m31["alt_deg"], 50)                      # high in the east on an October evening
        self.assertGreater(m31["dark_hours_above_limit"], 6)
        dark = dark_mask(lat, lon, t)
        self.assertTrue(dark[0])                                     # 22:00 local in October is dark
        crux = where({"ra": 12.45, "dec": -60.0}, lat, lon, t, 15.0, dark)
        self.assertEqual(crux["dark_hours_above_limit"], 0)          # never rises at 46 N


class EphemerisTests(unittest.TestCase):
    """Against values from Astropy's built-in ephemeris for 2026-10-21 02:00 UTC (checked when written)."""

    def test_planets_and_moon(self):
        from acave_api import astro
        t = datetime(2026, 10, 21, 2, 0, tzinfo=timezone.utc)
        for name, ra, dec in (("Mars", 9.029, 18.36), ("Jupiter", 9.670, 14.64), ("Saturn", 0.663, 1.34),
                              ("Venus", 13.834, -18.78)):
            r, d = astro.planet_radec(name, t)
            self.assertLess(astro.separation_deg(r, d, ra, dec), 0.1, name)  # within 6 arcmin
        m = astro.moon(t)
        self.assertAlmostEqual(m["illumination"], 0.73, delta=0.02)
        self.assertTrue(m["waxing"])

    def test_precession_round_trip(self):
        t = astro.now()
        for ra, dec in ((5.919, 7.407), (0.01, 89.2), (23.99, -60.0)):
            r2, d2 = astro.precess_to_j2000(*astro.precess_from_j2000(ra, dec, t), t)
            self.assertLess(astro.separation_deg(ra, dec, r2, d2) * 3600, 0.5)

    def test_bortle_from_sqm(self):
        from acave_api.sky import sqm_to_bortle
        self.assertEqual([sqm_to_bortle(v) for v in (22.0, 21.9, 21.7, 21.0, 20.0, 19.0, 18.5, 18.0, 17.0)],
                         [1, 2, 3, 4, 5, 6, 7, 8, 9])


class SkyApiTests(unittest.TestCase):
    def test_routes(self):
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        f = MountFixture()
        try:
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            site = c.get("/api/sky/site").json()
            self.assertEqual((site["lat"], site["lon"], site["source"]), (45.0, 290.0, "telescope"))
            away = c.get("/api/sky/site", params={"lat": -33.87, "lon": 151.21}).json()   # Sydney: view only
            self.assertEqual((away["lat"], away["lon"], away["source"], away["horizon"]), (-33.87, 151.21, "custom", []))
            west = c.get("/api/sky/site", params={"lat": 40.7, "lon": -74.0}).json()
            self.assertAlmostEqual(west["lon"], 286.0)
            self.assertEqual(c.get("/api/sky/site", params={"lat": 95, "lon": 0}).status_code, 400)
            self.assertEqual(c.get("/api/sky/site", params={"lat": 10}).status_code, 400)
            south = c.get("/api/sky/tonight", params={"limit": 3, "lat": -33.87, "lon": 151.21}).status_code
            self.assertEqual(south, 200)
            self.assertIn("goto", c.get("/api/sky/object/M42", params={"lat": -33.87, "lon": 151.21}).json())
            self.assertIn("transit_utc", c.get("/api/sky/object/M42", params={"lat": -33.87, "lon": 151.21}).json()["details"])
            m31 = c.get("/api/sky/object/M31", params={"lat": -33.87, "lon": 151.21}).json()["more"]
            self.assertEqual(m31["hubble"], "Sb"); self.assertAlmostEqual(m31["bv"], 0.85)
            d = c.get("/api/sky/details", params={"ra": 5.9195, "dec": 7.407, "lat": -33.87, "lon": 151.21}).json()
            self.assertEqual(d["constellation"], "Orion")
            self.assertEqual(c.get("/api/sky/details", params={"ra": 25, "dec": 0}).status_code, 400)
            r = c.get("/api/sky/deepstars", params={"ra": 83.8, "dec": -5.4, "r": 2, "mag": 11})
            self.assertEqual(r.status_code, 200); self.assertEqual(len(r.content) % 12, 0)   # float32 triples (none without a database)
            self.assertEqual(c.get("/api/sky/deepstars", params={"ra": 400, "dec": 0}).status_code, 400)
            self.assertFalse(c.get("/api/gps").json()["has_fix"])   # no gpsd in tests
            self.assertEqual(c.post("/api/gps/mount-site", json={"confirm": True}).status_code, 409)
            hits = c.get("/api/sky/search", params={"q": "pleiades"}).json()["results"]
            self.assertEqual(hits[0]["name"], "M 45")
            self.assertIn("alt_deg", hits[0])
            o = c.get("/api/sky/object/M45").json()
            self.assertEqual(o["name"], "M 45")
            self.assertIn("problem", o["goto"])
            self.assertEqual(len(o["curve"]), 41)   # 4 h before, then 16 h
            later = c.get("/api/sky/object/M45", params={"at": "2026-12-01T03:00:00Z"}).json()
            self.assertEqual(later["curve"][8][0], "2026-12-01T03:00:00Z")   # the chosen time, 4 h in
            self.assertEqual(c.get("/api/sky/object/M45", params={"at": "soon"}).status_code, 400)
            self.assertEqual(c.get("/api/sky/tonight", params={"limit": 5, "at": "2026-12-01T03:00:00Z"}).status_code, 200)
            self.assertEqual(c.get("/api/sky/object/nothing-like-this").status_code, 404)
            best = c.get("/api/sky/tonight", params={"limit": 5}).json()["objects"]
            self.assertLessEqual(len(best), 5)
            every = c.get("/api/sky/tonight", params={"limit": 140}).json()["objects"]
            self.assertTrue({b["kind"] for b in every} <= {"deep sky", "planet", "comet"})
            deep = [b for b in every if b["kind"] == "deep sky"]
            self.assertTrue(deep and all(b["name"].startswith("M ") for b in deep))   # the Messier list is kept
            self.assertTrue(all(b["id"].startswith("planet:") for b in every if b["kind"] == "planet"))
            hours = [b["dark_hours"] for b in every]
            self.assertEqual(hours, sorted(hours, reverse=True))
            self.assertGreater(len(c.get("/api/sky/map-objects").json()), 109)
            self.assertEqual(c.get("/sky/stars.json").status_code, 200)
            self.assertEqual(c.get("/sky/../app.py").status_code, 404)
            self.assertEqual(c.get("/sky/mw.json").status_code, 200)
            r = c.get("/sky/sky_4k.jpg")
            self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
            self.assertEqual(len(site["planets"]), 7)
            self.assertTrue(0 <= site["moon"]["illumination"] <= 1)
            r = c.post("/api/sky/quality", json={"sqm": 21.6, "note": "atlas zone 3a"})
            q = r.json()
            self.assertEqual({k: q[k] for k in ("sqm", "bortle", "note", "source")},
                             {"sqm": 21.6, "bortle": 4, "note": "atlas zone 3a", "source": "manual"})
            self.assertTrue(q["utc"].endswith("Z"))
            self.assertEqual(c.get("/api/sky/site").json()["quality"]["sqm"], 21.6)
            self.assertEqual(c.post("/api/sky/quality", json={"bortle": 12}).status_code, 400)
            self.assertEqual(c.post("/api/sky/quality", json={"bortle": 3}).json()["sqm"], 21.79)
            objs = {o[1]: o for o in c.get("/api/sky/map-objects").json()}
            self.assertEqual(objs["B 33"][7], "Horsehead Nebula")
            self.assertEqual(objs["M 31"][10], 0)                    # always shown
            self.assertEqual(len(objs["M 31"]), 11)
            stars = c.get("/sky/stars.json").json()
            self.assertIn("Betelgeuse · α Ori", [st[4] for st in stars])
        finally:
            f.close()


class DetailsTests(unittest.TestCase):
    """The object panel's details against a desktop planetarium program for IC 1805, 19 Oct 2026 06:41:10 UTC (from a
    screenshot). The site is the one that gives that program's sidereal time and altitude."""

    def setUp(self):
        from acave_api import sky
        self.sky = sky
        self.t = datetime(2026, 10, 19, 6, 41, 10, tzinfo=timezone.utc)
        self.ra, self.dec = 2 + 32 / 60 + 44.64 / 3600, 61 + 27 / 60 + 0.7 / 3600
        lst = 2 + 54 / 60 + 51.6 / 3600
        self.lon = ((lst - astro.gmst_hours(self.t)) * 15 + 540) % 360 - 180
        self.lat = min((abs(sky.details(self.ra, self.dec, la / 100, self.lon, self.t)["alt_apparent_deg"] - 59.8005), la / 100)
                       for la in range(2500, 5000))[1]

    def test_matches_stellarium(self):
        d = self.sky.details(self.ra, self.dec, self.lat, self.lon, self.t)
        self.assertAlmostEqual(d["ra_date"], 2 + 34 / 60 + 48.05 / 3600, delta=0.5 / 3600)
        self.assertAlmostEqual(d["ha_hours"], 20 / 60 + 3.52 / 3600, delta=0.5 / 3600)
        self.assertAlmostEqual(d["az_deg"], 355.2543, delta=0.01)
        self.assertAlmostEqual(d["galactic"][0], 134.7304, delta=0.002)
        self.assertAlmostEqual(d["galactic"][1], 0.9210, delta=0.002)
        self.assertAlmostEqual(d["ecliptic"][0], 58.8088, delta=0.002)
        self.assertAlmostEqual(d["ecliptic"][1], 43.5029, delta=0.002)
        self.assertAlmostEqual(d["parallactic_deg"], 171.486, delta=0.05)
        self.assertTrue(d["circumpolar"])
        self.assertEqual(d["constellation"], "Cassiopeia")
        self.assertAlmostEqual(d["sun"]["alt_deg"], -61.80, delta=0.2)

    def test_rise_set_and_never_rises(self):
        d = self.sky.details(5.9195, 7.407, 40.0, -75.0, self.t)    # Betelgeuse: rises and sets
        self.assertIn("rise_utc", d); self.assertIn("set_utc", d)
        self.assertNotIn("circumpolar", d)
        r, tr, st = (datetime.fromisoformat(d[k].replace("Z", "+00:00")) for k in ("rise_utc", "transit_utc", "set_utc"))
        for x in (r, tr, st):
            self.assertTrue(self.t <= x <= self.t + __import__("datetime").timedelta(hours=24))
        self.assertTrue(self.sky.details(6.399, -52.7, 40.0, -75.0, self.t).get("never_rises"))   # Canopus from 40 N

    def test_airmass(self):
        self.assertAlmostEqual(self.sky.airmass(90), 1.0, places=2)
        self.assertAlmostEqual(self.sky.airmass(30), 1.995, delta=0.01)
        self.assertIsNone(self.sky.airmass(-1))


if __name__ == "__main__":
    unittest.main()
