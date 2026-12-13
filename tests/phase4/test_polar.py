"""Polar alignment from guiding: a simulated mount with a known polar error, guided by a simple guider."""

from __future__ import annotations

import json
import math
import unittest

import _path  # noqa: F401
import numpy as np
from acave_api import polar

W = polar.W


def rot(axis: np.ndarray, ang: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * kx + (1 - math.cos(ang)) * kx @ kx


def enu(alt: float, az: float) -> np.ndarray:
    a, z = math.radians(alt), math.radians(az)
    return np.array([math.cos(a) * math.sin(z), math.cos(a) * math.cos(z), math.sin(a)])


def star_enu(ha_h: float, dec: float, lat: float) -> np.ndarray:
    h, d, p = math.radians(ha_h * 15), math.radians(dec), math.radians(lat)
    return np.array([-math.cos(d) * math.sin(h), math.cos(p) * math.sin(d) - math.sin(p) * math.cos(d) * math.cos(h),
                     math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(h)])


def simulate(lat: float, alt_err: float, az_err: float, ha0: float, dec: float, minutes: float,
             start: float = 1.0e9, seed: int = 1, scale: float = 3.87, rate: float = 7.52, refraction: bool = True,
             noise: float = 0.3) -> dict:
    """A guiding session: the physical pole end of the axis ``alt_err`` arcmin too high and ``az_err`` arcmin
    (on the sky) east of the pole; a star at (ha0, dec); 2 s frames; a guider that corrects 70 % of the offset."""
    north = lat >= 0
    p = enu(abs(lat), 0.0 if north else 180.0)  # the true pole the axis should point at
    turn = az_err / 60 / math.cos(math.radians(lat))
    axis = enu(abs(lat) + alt_err / 60, (turn if north else 180.0 - turn) % 360)
    north_end = axis if north else -axis  # Dec is measured from the north end
    sky_axis = p if north else -p          # the sky turns about the north celestial pole (west-going: -W)
    s0 = star_enu(ha0, dec, lat)
    rng = np.random.default_rng(seed)
    steps, sent = [], 0.0
    for i in range(int(minutes * 30)):
        t = i * 2.0
        s = rot(sky_axis, -W * t) @ s0
        if refraction:
            alt = math.degrees(math.asin(s[2]))
            horiz = math.hypot(s[0], s[1])
            a2 = math.radians(alt + polar.refraction_arcsec(alt) / 3600)
            s = np.array([s[0] / horiz * math.cos(a2), s[1] / horiz * math.cos(a2), math.sin(a2)])
        star = math.degrees(math.asin(float(s @ north_end))) * 3600  # the star's Dec on the mount (arcsec)
        if i == 0:
            star0 = star
        rel = star - star0 - sent * rate                  # the star's Dec relative to where the mount points
        off = -rel / scale + rng.normal(0, noise)          # PHD2: + is south of the lock position
        pulse = round(-0.7 * off * scale / rate * 1000)    # ms, north + (towards the star)
        steps.append([start + t, 0.0, round(off, 3), 0, pulse, 30.0, 0, 0])
        sent += pulse / 1000
    return {"id": "sim", "start": start, "steps": steps, "marks": [[start, "start", ""]], "pixel_scale": scale,
            "dec": dec, "ha": ha0}


class PolarFromGuiding(unittest.TestCase):
    def solve(self, lat, alt_err, az_err, targets, **kw):
        rates = []
        for k, (ha0, dec) in enumerate(targets):
            rates += polar.drift_rates(simulate(lat, alt_err, az_err, ha0, dec, 60, start=1e9 + k * 1e4, seed=k, **kw),
                                       lat, 7.52)
        return polar.fit(rates, lat)

    def test_recovers_both_errors_with_targets_east_and_west(self):
        for lat in (45.0, -33.9):
            with self.subTest(lat=lat):
                r = self.solve(lat, 6.0, -4.0, [(-4.0, 10.0), (0.0, 30.0), (4.0, -10.0)])
                self.assertTrue(r["alt_known"] and r["az_known"], r)
                self.assertAlmostEqual(r["alt_arcmin"], 6.0, delta=0.5)
                self.assertAlmostEqual(r["az_arcmin"], -4.0, delta=0.5)

    def test_meridian_only_measures_azimuth(self):
        r = self.solve(45.0, 5.0, 3.0, [(-0.5, 20.0)])
        self.assertTrue(r["az_known"], r)
        self.assertAlmostEqual(r["az_arcmin"], 3.0, delta=0.6)
        self.assertFalse(r["alt_known"])
        tips = polar.advice(r, 45.0)
        self.assertIn("east or west", tips[0])
        self.assertIn("points 3", tips[1])
        self.assertIn("to the west", tips[1])

    def test_refraction_is_taken_out(self):
        targets = [(-4.5, 0.0), (4.0, 0.0)]   # low in the east and west: refraction changes fast
        self.assertLess(self.solve(45.0, 0.0, 0.0, targets)["total_arcmin"], 0.6)
        r = self.solve(45.0, 0.0, 0.0, targets, refraction=False)   # what refraction alone would have looked like
        self.assertGreater(r["total_arcmin"], 0.6, r)

    def test_dithers_and_lost_stars_break_stretches(self):
        s = simulate(45.0, 4.0, 0.0, -3.0, 10.0, 40)
        t0 = s["start"]
        s["marks"] += [[t0 + 600, "dither", "x"], [t0 + 1500, "star lost", ""]]
        for x in s["steps"]:
            if t0 + 600 < x[0] < t0 + 640:
                x[6] = 1   # settling after the dither
        st = polar.stretches(s["steps"], s["marks"])
        for c in st:
            self.assertFalse(any(c[0][0] < m < c[-1][0] for m in (t0 + 600, t0 + 1500)))
        self.assertTrue(all(c[-1][0] - c[0][0] <= polar.CHUNK_S[1] for c in st))

    def test_bad_guiding_is_left_out(self):
        good = simulate(45.0, 3.0, 2.0, -0.2, 20.0, 30)
        bad = simulate(45.0, 3.0, 2.0, -0.2, 20.0, 30, noise=4.0)   # 15" RMS: clouds or wind
        self.assertTrue(polar.drift_rates(good, 45.0, 7.52))
        self.assertEqual(polar.drift_rates(bad, 45.0, 7.52), [])

    def test_night_by_night_from_the_logs(self):
        import tempfile
        from pathlib import Path

        class Logs:
            def __init__(self, sessions):
                self.s = {x["id"]: x for x in sessions}

            def sessions(self, mount, days=14, min_frames=10):
                return [{"id": k} for k in self.s] if mount == "ZWO AM5" else []

            def session(self, sid, mount=None):
                return self.s[sid]
        night1 = [simulate(45.0, 6.0, -4.0, ha, dec, 60, start=1.80e9 + k * 4000, seed=k)
                  for k, (ha, dec) in enumerate([(-4.0, 10.0), (0.0, 30.0), (4.0, -10.0)])]
        for k, x in enumerate(night1):
            x["id"] = f"n1:{k}"
        later = simulate(45.0, 1.0, 1.0, 0.0, 30.0, 60, start=1.80e9 + 86400 * 2)
        later["id"] = "n2:0"
        with tempfile.TemporaryDirectory() as d:
            clock = [1.80e9 + 86400 * 2 + 4000]
            pa = polar.PolarFromGuiding(Logs(night1 + [later]), Path(d), lambda: "ZWO AM5", lambda: (45.0, 280.0),
                                        lambda: 7.52, clock=lambda: clock[0])
            st = pa.status()
            json.dumps(st)   # plain types only: the API sends it as JSON
            self.assertEqual(len(st["nights"]), 2)
            first = st["nights"][1]
            self.assertAlmostEqual(first["alt_arcmin"], 6.0, delta=0.5)
            self.assertEqual(st["latest"]["night"], st["nights"][0]["night"])
            pa.realigned()   # moved the mount: the earlier guiding no longer counts
            st = pa.status()
            self.assertIsNone(st["latest"])
            self.assertTrue(all(n["stretches"] == 0 for n in st["nights"]))

    def test_not_enough_guiding(self):
        r = polar.fit([], 45.0)
        self.assertFalse(r["enough"])
        self.assertEqual(polar.advice(r, 45.0), [])


class RealLogFormat(unittest.TestCase):
    def test_reads_phd2_logs(self):
        import shutil
        import tempfile
        from pathlib import Path

        from acave_api.guidelog import GuideLogs
        data = Path(__file__).parent / "data" / "phd2_guidelog.txt"
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "PHD2").mkdir()
            shutil.copy(data, Path(d) / "PHD2" / "PHD2_GuideLog_2026-10-22_173357.txt")
            logs = GuideLogs(Path(d) / "PHD2")
            pa = polar.PolarFromGuiding(logs, Path(d), lambda: "ZWO AM5", lambda: (45.0, 280.0), lambda: None)
            st = pa.status(days=36500)
            self.assertEqual(st["mount"], "ZWO AM5")
            self.assertIn("nights", st)


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class PolarApi(unittest.TestCase):
    def test_routes(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        f = MountFixture()
        try:
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            j = c.get("/api/polar").json()
            self.assertIn("nights", j)
            self.assertIsNone(j["latest"])
            self.assertIn("since", c.post("/api/polar/realigned").json())
            self.assertTrue(c.get("/api/polar").json()["since"])
        finally:
            f.close()


if __name__ == "__main__":
    unittest.main()
