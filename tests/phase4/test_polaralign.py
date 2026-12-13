"""Polar alignment with plate solves: a simulated mount with a known polar error, its RA turns and the knobs."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
import numpy as np
from acave_api import astro, polaralign as pa
from acave_api.polar import W, refraction_arcsec
from acave_devices.errors import DeviceError

T0 = 1.80e9
LAT, LON = 45.0, 280.0


def true_axis(lat: float, alt_err: float, az_err: float) -> np.ndarray:
    """The mount's axis (north end) with its elevated end ``alt_err`` arcmin too high and ``az_err`` arcmin
    (on the sky) east of the pole."""
    north = lat >= 0
    turn = az_err / 60 / math.cos(math.radians(lat))
    end = pa.enu(abs(lat) + alt_err / 60, (turn if north else 180.0 - turn) % 360)
    return end if north else -end


def ideal(ha_h: float, dec: float, lat: float) -> np.ndarray:
    h, d, p = math.radians(ha_h * 15), math.radians(dec), math.radians(lat)
    return np.array([-math.cos(d) * math.sin(h), math.cos(p) * math.sin(d) - math.sin(p) * math.cos(d) * math.cos(h),
                     math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(h)])


def to_j2000(b: np.ndarray, t: float, lat: float, lon: float) -> tuple[float, float]:
    """What a plate solve reports for a camera physically pointing along ``b`` at time t."""
    alt, az = pa.altaz_of(b)
    alt -= refraction_arcsec(alt) / 3600  # the star seen there sits lower in truth
    for _ in range(3):
        alt = pa.altaz_of(b)[0] - refraction_arcsec(alt) / 3600
    v = pa.enu(alt, az)
    p = math.radians(lat)
    dec = math.degrees(math.asin(math.sin(p) * v[2] + math.cos(p) * v[1]))
    ha = math.degrees(math.atan2(-v[0], math.cos(p) * v[2] - math.sin(p) * v[1])) / 15
    when = datetime.fromtimestamp(t, timezone.utc)
    ra = (astro.lst_hours(when, lon) - ha) % 24
    return astro.precess_to_j2000(ra, dec, when)


class SimMount:
    """A mount whose RA axis is ``axis``; its own coordinates (ra, dec) are where it thinks it points."""

    def __init__(self, axis: np.ndarray, ra: float, dec: float, pier: str, lat: float = LAT, lon: float = LON):
        self.axis, self.ra, self.dec, self.pier, self.lat, self.lon = axis, ra, dec, pier, lat, lon
        self.t = T0
        self.parked, self.tracking, self.gotos = False, True, []
        self.auto_pier = False   # True: a goto picks the normal pier side for the target's hour angle
        p = pa.pole(lat)
        c = np.cross(p, axis)
        self.tilt = pa.rot(c, math.asin(min(1.0, np.linalg.norm(c)))) if np.linalg.norm(c) > 1e-12 else np.eye(3)
        self.knobs = np.eye(3)

    def when(self) -> datetime:
        return datetime.fromtimestamp(self.t, timezone.utc)

    def ha(self) -> float:
        return astro.wrap_hours(astro.lst_hours(self.when(), self.lon) - self.ra)

    def pointing(self) -> np.ndarray:
        return self.knobs @ self.tilt @ ideal(self.ha(), self.dec, self.lat)

    def status(self) -> dict:
        return {"connected": True, "tracking": self.tracking,
                "position": {"ra_hours": self.ra, "dec_deg": self.dec, "ha_hours": self.ha(), "pier_side": self.pier}}

    def describe_target(self, ra, dec, label=""):
        ha = astro.wrap_hours(astro.lst_hours(self.when(), self.lon) - ra)
        alt, az = astro.altaz(ha, dec, self.lat)
        return {"alt_deg": alt, "az_deg": az, "problem": "" if alt > 15 else "too low"}

    def goto(self, ra, dec, confirm=False, label="", wait=False):
        assert confirm
        self.gotos.append((ra, dec))
        self.t += 30
        self.ra, self.dec = ra, dec
        if self.auto_pier:
            self.pier = "PIER_EAST" if self.ha() >= 0 else "PIER_WEST"

        class Op:
            state, error = "done", ""
        return Op()

    def stop(self):
        pass


class SimCenter:
    def __init__(self, mount: SimMount, noise_arcsec: float = 0.0, seed: int = 0):
        self.m, self.noise, self.rng = mount, noise_arcsec, np.random.default_rng(seed)
        self._cancel = __import__("threading").Event()
        self.on_frame = None

    def solve_for_alignment(self):
        self.m.t += 8
        if self.on_frame:
            self.on_frame(self.m)
        b = self.m.pointing()
        if self.noise:
            b = pa.rot(np.cross(b, self.rng.normal(size=3)), math.radians(self.noise / 3600)) @ b
        ra, dec = to_j2000(b, self.m.t, self.m.lat, self.m.lon)
        return {"ra_deg": ra * 15, "dec_deg": dec}, self.m.t


class Geometry(unittest.TestCase):
    def test_axis_from_three_centres(self):
        for lat in (45.0, -33.9):
            with self.subTest(lat=lat):
                a = true_axis(lat, 7.0, -5.0)
                b0 = pa.enu(40.0, 170.0 if lat > 0 else 10.0)
                pts = [pa.rot(a, -math.radians(25 * k)) @ b0 for k in range(3)]
                e = pa.errors(pa.axis_from_points(pts, lat), lat)
                self.assertAlmostEqual(e["alt_arcmin"], 7.0, delta=0.05)
                self.assertAlmostEqual(e["az_arcmin"], -5.0, delta=0.05)

    def test_knob_turn_follows_the_axis(self):
        a = true_axis(LAT, 6.0, 4.0)
        ref = pa.enu(50.0, 180.0)
        # the observer lowers the axis 6' and turns it 4' west (about the vertical: 4'/cos(lat) of azimuth)
        q = pa.rot(np.array([0.0, 0.0, 1.0]), math.radians(4 / 60 / math.cos(math.radians(LAT)))) \
            @ pa.rot(np.array([1.0, 0.0, 0.0]), math.radians(-6 / 60))
        now = q @ pa.rot(a, -W * 300) @ ref   # 5 minutes of tracking, knobs turned somewhere in between
        new, _, _, sep = pa.knob_turn(a, ref, now, 300)
        e = pa.errors(new, LAT)
        self.assertLess(e["total_arcmin"], 0.1, e)
        self.assertGreater(sep, 0.2)


class Run(unittest.TestCase):
    def make(self, alt_err=8.0, az_err=-6.0, pier="PIER_EAST", ra_offset_h=-0.5, noise=0.0, lat=LAT):
        m = SimMount(true_axis(lat, alt_err, az_err), 0.0, 20.0 if lat > 0 else -20.0, pier, lat=lat)
        m.ra = (astro.lst_hours(m.when(), LON) - ra_offset_h) % 24   # hour angle ra_offset_h
        c = SimCenter(m, noise)
        far = (0.0, -85.0 if lat > 0 else 85.0, 0.0)   # the Moon well away (tests that need it move it)
        return m, c, pa.PolarAlign(m, c, lambda: (lat, LON), sleep=lambda s: None, moon=lambda: far)

    def wait(self, run, states):
        import time
        for _ in range(400):
            if run.state in states:
                return
            time.sleep(0.02)
        self.fail(f"run stuck in {run.state}: {run.step} {run.error}")

    def test_needs_confirming_and_keeps_the_pier_side(self):
        m, _, p = self.make(pier="PIER_WEST", ra_offset_h=0.3)   # past the meridian, not flipped yet
        with self.assertRaises(DeviceError):
            p.start(False)
        plan = p.plan(25)
        self.assertEqual(plan["direction"], "east")   # turning west would make the mount flip
        self.assertGreater(plan["moves"][1]["ra_hours"], plan["moves"][0]["ra_hours"])
        self.assertIn("only its RA axis", plan["text"])

    def test_measures_then_follows_the_knobs(self):
        for lat in (45.0, -33.9):
            with self.subTest(lat=lat):
                m, c, p = self.make(lat=lat, noise=1.0, pier="PIER_EAST", ra_offset_h=0.4)
                run = p.start(True, 25, "here")
                self.wait(run, ("adjusting", "failed"))
                self.assertEqual(run.state, "adjusting", run.error)
                self.assertEqual(len(m.gotos), 3)   # out, out, back
                self.assertTrue(all(d == m.gotos[0][1] for _, d in m.gotos))   # the Dec axis never moved
                self.assertAlmostEqual(run.result["alt_arcmin"], 8.0, delta=0.6)
                self.assertAlmostEqual(run.result["az_arcmin"], -6.0, delta=0.6)
                self.assertEqual([round(x) for x in run.result["turns_deg"]], [25, 25])
                # the observer fixes it: the knobs turn the whole mount (axis and camera) onto the pole
                fix = (pa.rot(np.array([0.0, 0.0, 1.0]), math.radians(-6 / 60 / math.cos(math.radians(lat)) * (1 if lat > 0 else -1)))
                       @ pa.rot(np.array([1.0, 0.0, 0.0]), math.radians(-8 / 60 * (1 if lat > 0 else -1))))
                c.on_frame = lambda mm: setattr(mm, "knobs", fix)
                frames = run.live.get("frames", 0)
                for _ in range(400):
                    if run.live.get("frames", 0) >= frames + 3:
                        break
                    __import__("time").sleep(0.02)
                p.stop()
                self.wait(run, ("done",))
                self.assertLess(run.live["total_arcmin"], 0.4, run.live)

    def test_slews_to_a_starting_point_first(self):
        for lat in (45.0, -33.9):
            with self.subTest(lat=lat):
                m, c, p = self.make(lat=lat)
                m.dec = 85.0 if lat > 0 else -85.0   # near the pole (the home position): no use for the measurement
                m.auto_pier = True
                plan = p.plan(25)
                self.assertTrue(plan["goto"], plan)
                self.assertFalse(plan["problem"])
                self.assertIn("starting point near the meridian", plan["text"])
                g = plan["goto"]
                self.assertTrue(40 <= g["alt_deg"] <= 60, g)
                self.assertTrue(abs(g["az_deg"] - (180 if lat > 0 else 0)) < 30 or abs(g["az_deg"] - 360) < 30, g)
                with self.assertRaises(DeviceError):
                    p.plan(25, "here")   # starting near the pole is refused
                run = p.start(True, 25)
                self.wait(run, ("adjusting", "failed"))
                self.assertEqual(run.state, "adjusting", run.error)
                self.assertEqual(len(m.gotos), 4)   # the starting point, out, out, back
                self.assertAlmostEqual(m.gotos[0][1], g["dec_deg"])
                self.assertAlmostEqual(run.result["alt_arcmin"], 8.0, delta=0.3)
                self.assertAlmostEqual(run.result["az_arcmin"], -6.0, delta=0.3)
                p.stop()
                self.wait(run, ("done",))

    def test_keeps_away_from_the_moon(self):
        """A 98 % Moon in the south-east: turns to the east would run into its glare."""
        m, c, p = self.make()
        m.dec = 85.0
        lst = m.ra + m.ha()
        p.moon = lambda: ((lst + 2.0) % 24, 6.0, 0.98)   # 2 h east of the meridian, near the turns going east
        plan = p.plan(25)
        self.assertFalse(plan["problem"], plan)
        self.assertTrue(all(mv["moon_deg"] >= pa.moon_limit_deg(0.98) for mv in plan["moves"]), plan["moves"])
        self.assertEqual(plan["pier_side"], "PIER_EAST")   # the west side: turns go west, away from the Moon
        # pointing near the Moon itself: refused, and why
        m.dec, m.ra = 6.0, (lst + 1.0) % 24
        self.assertIn("from the Moon", p.plan(25, "here")["problem"])

    def test_a_good_spot_needs_no_slew(self):
        _, _, p = self.make(ra_offset_h=-0.5)
        self.assertIsNone(p.plan(25)["goto"])

    def test_a_flip_or_a_dec_move_fails_the_run(self):
        m, _, p = self.make()
        real = m.goto

        def flipping(*a, **k):
            op = real(*a, **k)
            m.pier = "PIER_WEST"
            return op
        m.goto = flipping
        run = p.start(True, 25)
        self.wait(run, ("failed",))
        self.assertIn("pier side", run.error)


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class Api(unittest.TestCase):
    def test_routes_need_confirming(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        f = MountFixture({"dec": 20.0})
        try:
            f.mount.unpark()
            c = TestClient(create_app(f.cfg, f.hub, f.mount))
            j = c.get("/api/polar/align").json()
            self.assertEqual(j["run"]["state"], "idle")
            self.assertIn("text", j["plan"], j)
            self.assertIn("only its RA axis", j["plan"]["text"])
            r = c.post("/api/polar/align/start", json={"step_deg": 25})
            self.assertGreaterEqual(r.status_code, 400)
            self.assertIn("confirm", r.text)
            self.assertEqual(c.post("/api/polar/align/stop").json()["run"]["state"], "idle")
        finally:
            f.close()


if __name__ == "__main__":
    unittest.main()
