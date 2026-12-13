"""What flew through the guide camera: sky position, direction, speed, and satellite / aircraft / meteor."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
import numpy as np
from acave_api import astro, transients
from acave_api.guidevideo import find_streak
from acave_api.transients import (Geometry, TransientClassifier, active_showers, position_angle, shower_member,
                                  _vec)

SITE = (46.0, -68.0)
T = datetime(2026, 10, 25, 9, 30, 0, tzinfo=timezone.utc)
# ASI120MM-S on the 200 mm guide scope, binned 1: 1280 px wide, the view's JPEG 960 wide; PHD2 calibration
INFO = {"exposure_ms": 2000, "pixel_scale": 3.87, "src_width": 1280, "cal": {"xAngle": 0.0, "yAngle": 90.0}}
SIZE = (960, 720)
POINT = {"ra_hours": 5.70, "dec_deg": -2.4}   # B 33, the Horsehead


class FakeTraffic:
    """Satellites at given alt/az paths (rows: start, middle, end of the exposure)."""

    def __init__(self, paths, names):
        self.paths, self._sat_names = paths, names
        self._sat_ids = [str(40000 + i) for i in range(len(names))]
        self._sat_groups = ["starlink"] * len(names)
        self.aircraft = []

    def sat_altaz(self, times):
        """The same paths at every lag tried (the classifier asks for start/middle/end at a few frame lags), unless
        ``at_lag`` puts each path only at one lag (index into transients' lags) and somewhere far away otherwise."""
        blocks = []
        for j in range(len(times) // 3):
            rows = [p if getattr(self, "at_lag", None) in (None, j) else [(5.0, 10.0)] * 3 for p in self.paths]
            blocks.append(rows)
        alt = np.concatenate([np.array([[r[k][0] for k in range(3)] for r in b]) for b in blocks], axis=1)
        az = np.concatenate([np.array([[r[k][1] for k in range(3)] for r in b]) for b in blocks], axis=1)
        return alt, az, np.ones_like(alt, bool)


class Geometry_(unittest.TestCase):
    def test_pixels_to_sky(self):
        g = Geometry(960, 720, 1280 / 960, 3.87, 0.0, 90.0, 85.5, -2.4)   # +RA (east) right, south down
        ra, dec = g.radec(480, 360)
        self.assertAlmostEqual(ra, 85.5, places=6)
        self.assertAlmostEqual(dec, -2.4, places=6)
        ra, dec = g.radec(480 + 300, 360)           # 400 camera px east = 0.43 deg
        self.assertAlmostEqual((ra - 85.5) * math.cos(math.radians(-2.4)), 400 * 3.87 / 3600, places=3)
        ra, dec = g.radec(480, 360 - 300)           # up: north
        self.assertAlmostEqual(dec + 2.4, 400 * 3.87 / 3600, places=3)
        self.assertAlmostEqual(g.radius_deg(), 0.86, delta=0.01)   # the ASI120 on 200 mm: 1.38 x 1.03 deg

    def test_a_plate_solve_maps_the_picture_mirror_and_all(self):
        """The guide picture's own solve (ASTAP counts a JPEG's rows from the bottom) replaces PHD2."""
        s = 2e-3   # deg per JPEG pixel
        wcs = {"crval1": 85.5, "crval2": -2.4, "crpix1": 320.5, "crpix2": 240.5, "cd": [s, 0.0, 0.0, s], "w": 640, "h": 480}
        g = Geometry(640, 480, 2.0, 3.87, 0.0, 0.0, 85.5, -2.4, wcs)
        ra, dec = g.radec(319.5, 239.5)                        # the middle
        self.assertAlmostEqual(ra, 85.5, places=4)
        self.assertAlmostEqual(dec, -2.4, places=4)
        ra, dec = g.radec(319.5 + 100, 239.5)                  # right: +x is east in this solve
        self.assertAlmostEqual((ra - 85.5) * math.cos(math.radians(-2.4)), 100 * s, places=4)
        ra, dec = g.radec(319.5, 239.5 - 100)                  # up the picture: the solve's +y, here north
        self.assertAlmostEqual(dec + 2.4, 100 * s, places=4)
        half = Geometry(320, 240, 4.0, 3.87, 0.0, 0.0, 85.5, -2.4, wcs)   # the same solve on a half-size picture
        self.assertAlmostEqual(half.radec(159.75, 119.75 - 50)[1] + 2.4, 100 * s, places=3)
        self.assertAlmostEqual(g.radius_deg(), 400 * s, places=6)

    def test_solved_wcs_takes_astaps_answer_to_the_date(self):
        sol = {"solved": True, "ra_deg": 10.4703, "dec_deg": 41.2794, "cd": [2.06e-3, -3.03e-4, -3.03e-4, -2.06e-3]}
        w = transients.solved_wcs(sol, (640, 480), datetime(2026, 11, 19, 22, 10, tzinfo=timezone.utc))
        self.assertEqual((w["crpix1"], w["crpix2"], w["w"], w["h"]), (320.5, 240.5, 640, 480))
        self.assertAlmostEqual(w["crval1"], 10.4703, delta=0.5)   # precessed: about a third of a degree
        self.assertNotAlmostEqual(w["crval1"], 10.4703, places=2)
        self.assertIsNone(transients.solved_wcs({"solved": True}, (640, 480), T))

    def test_position_angle(self):
        self.assertAlmostEqual(position_angle(10, 0, 10, 1), 0.0)     # north
        self.assertAlmostEqual(position_angle(10, 0, 11, 0), 90.0)    # east


class Showers(unittest.TestCase):
    def test_active_now(self):
        codes = {s["code"] for s in active_showers(T)}
        self.assertTrue({"ORI", "STA", "NTA"} <= codes)
        self.assertNotIn("PER", codes)
        self.assertIn("QUA", {s["code"] for s in active_showers(datetime(2027, 1, 2, tzinfo=timezone.utc))})
        ori = next(s for s in active_showers(T) if s["code"] == "ORI")
        self.assertAlmostEqual(ori["ra"], 95 + 0.7 * 4.4, delta=0.3)   # drifted 4 days past the peak

    def test_orionid_or_sporadic(self):
        ori = next(s for s in active_showers(T) if s["code"] == "ORI")
        r = _vec(ori["ra"], ori["dec"])
        # a streak 20-23 deg from the radiant, on a line through it (moving away)
        a = _vec(ori["ra"] - 20, ori["dec"] - 5)
        d = a - r
        b = a + 0.15 * d / np.linalg.norm(d)
        b = b / np.linalg.norm(b)
        sh = shower_member(a, b, T)
        self.assertEqual(sh["code"], "ORI")
        self.assertEqual(sh["moving_away_from"], "start")
        # across the line to the radiant: not a member
        n = np.cross(r, a)
        c = a + 0.05 * n / np.linalg.norm(n)
        self.assertIsNone(shower_member(a, c / np.linalg.norm(c), T))


class Classify(unittest.TestCase):
    def setUp(self):
        self.c = TransientClassifier(None, lambda: SITE)
        self.g = Geometry(960, 720, 1280 / 960, 3.87, 0.0, 90.0, POINT["ra_hours"] * 15, POINT["dec_deg"])

    def altaz_of(self, x, y, t=T):
        ra, dec = self.g.radec(x, y)
        return astro.altaz(astro.hour_angle(t, SITE[1], ra / 15), dec, SITE[0])

    def ev(self, x0, y0, x1, y1, **kw):
        return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "x": (x0 + x1) / 2, "y": (y0 + y1) / 2, **kw}

    def test_a_catalogued_satellite_is_named_with_its_speed(self):
        # STARLINK-9999 crossing left to right during the 2 s exposure; another one elsewhere in the sky
        path = [self.altaz_of(200, 400), self.altaz_of(480, 360), self.altaz_of(760, 320)]
        far = [(30.0, 100.0), (30.1, 100.2), (30.2, 100.4)]
        self.c.traffic = FakeTraffic([far, path], ["OTHER", "STARLINK-9999"])
        out = self.c.classify(self.ev(250, 393, 710, 327), INFO, SIZE, POINT, T.timestamp() + 1)
        self.assertEqual(out["kind"], "satellite", out)
        self.assertEqual(out["satellite"]["name"], "STARLINK-9999")
        self.assertEqual(out["satellite"]["norad"], "40001")
        self.assertTrue(out["direction_known"])
        self.assertAlmostEqual(out["pa_deg"], 82, delta=3)                # east, a little north (up the image)
        self.assertAlmostEqual(out["speed_deg_s"], 560 * 1280 / 960 * 3.87 / 3600 / 2, delta=0.03)
        self.assertIn("alt", out["start"])

    def test_a_frame_that_arrived_late_still_finds_its_satellite(self):
        """The frame is fetched a second or two after it ended; the satellite is where it was then."""
        path = [self.altaz_of(200, 400), self.altaz_of(480, 360), self.altaz_of(760, 320)]
        tr = FakeTraffic([path], ["STARLINK-31317"])
        tr.at_lag = 2   # lags 0, 1, 2, 3 s: only 2 s earlier does it lie on the streak
        self.c.traffic = tr
        out = self.c.classify(self.ev(250, 393, 710, 327), INFO, SIZE, POINT, T.timestamp() + 1)
        self.assertEqual(out["kind"], "satellite", out)
        self.assertEqual(out["satellite"]["name"], "STARLINK-31317")
        self.assertEqual(out["satellite"]["lag_s"], 2.0)
        self.assertEqual(out["sky_map"], "PHD2 calibration")

    def test_two_frames_on_one_line_are_one_object(self):
        first = self.c.classify(self.ev(100, 300, 400, 300), INFO, SIZE, POINT, T.timestamp())
        self.assertEqual(first["kind"], "meteor?")
        self.assertFalse(first["direction_known"])
        self.c.remember_id("A")
        second = self.c.classify(self.ev(520, 300, 820, 300), INFO, SIZE, POINT, T.timestamp() + 2.5)
        self.assertEqual(second["kind"], "satellite")
        self.assertEqual(second["update"]["id"], "A")
        self.assertAlmostEqual(second["pa_deg"], 90, delta=3)              # it moved east
        self.assertAlmostEqual(second["speed_deg_s"], 420 * 1280 / 960 * 3.87 / 3600 / 2.5, delta=0.01)

    def _track(self):
        """An object moving east at 80 px/s (0.115 deg/s), seen twice 2.5 s apart: a satellite so far."""
        self.c.classify(self.ev(100, 300, 250, 300), INFO, SIZE, POINT, T.timestamp())
        self.c.remember_id("A")
        out = self.c.classify(self.ev(300, 300, 450, 300), INFO, SIZE, POINT, T.timestamp() + 2.5)
        self.assertEqual(out["kind"], "satellite")
        self.c.remember_id("B")

    def test_it_carries_on_straight_and_steady_so_no_uap(self):
        self._track()
        out = self.c.classify(self.ev(500, 300, 650, 300), INFO, SIZE, POINT, T.timestamp() + 5)
        self.assertEqual(out["kind"], "satellite", out)

    def test_a_sharp_turn_is_a_uap(self):
        """An object that moves faster, or in a direction contrary to normal craft, is flagged."""
        self._track()
        out = self.c.classify(self.ev(565, 310, 565, 460), INFO, SIZE, POINT, T.timestamp() + 5)   # now heading down
        self.assertEqual(out["kind"], "uap", out)
        self.assertIn("turned", out["label"])
        self.assertAlmostEqual(out["uap"]["turn_deg"], 90, delta=8)
        self.assertEqual(out["update"]["id"], "B")

    def test_a_sudden_speed_jump_is_a_uap(self):
        """40 px/s (its 2 s streaks 80 px long), then 160 px/s (a 320 px streak): 4x, in both measures."""
        t = T.timestamp()
        self.c.classify(self.ev(100, 300, 180, 300), INFO, SIZE, POINT, t)
        self.c.remember_id("A")
        self.assertEqual(self.c.classify(self.ev(200, 300, 280, 300), INFO, SIZE, POINT, t + 2.5)["kind"], "satellite")
        self.c.remember_id("B")
        out = self.c.classify(self.ev(400, 300, 720, 300), INFO, SIZE, POINT, t + 4.5)
        self.assertEqual(out["kind"], "uap", out)
        self.assertIn("sped up 4", out["label"])

    def test_a_jump_only_in_where_the_middles_fell_is_not_a_uap(self):
        t = T.timestamp()
        self.c.classify(self.ev(100, 300, 180, 300), INFO, SIZE, POINT, t)
        self.c.remember_id("A")
        self.c.classify(self.ev(200, 300, 280, 300), INFO, SIZE, POINT, t + 2.5)
        self.c.remember_id("B")
        out = self.c.classify(self.ev(520, 300, 600, 300), INFO, SIZE, POINT, t + 4.5)   # same 80 px streak
        self.assertNotEqual(out["kind"], "uap", out)

    def test_a_blinking_aircraft_whose_dashes_jump_about_is_not_a_uap(self):
        """One blinking aircraft, its dashed streaks' middles jumping back and forth along its
        line, was once labelled UAP four times ("sped up 17x", "turned 179 deg"). Its streaks' own lengths were steady."""
        t = T.timestamp()
        kinds = []
        for i, (x0, x1) in enumerate([(100, 360), (130, 390), (110, 370), (190, 450), (150, 410), (240, 500)]):
            out = self.c.classify(self.ev(x0, 300, x1, 300, dashed=True), INFO, SIZE, POINT, t + 2.0 * i)
            self.c.remember_id(str(i))
            kinds.append(out["kind"])
        self.assertNotIn("uap", kinds, kinds)
        self.assertEqual(kinds[-1], "aircraft", kinds)                      # 260 px in 2 s: 0.19 deg/s
        self.assertAlmostEqual(out["speed_deg_s"], 260 * 1280 / 960 * 3.87 / 3600 / 2, delta=0.01)

    def test_a_slow_blinking_object_is_a_tumbling_satellite_not_an_aircraft(self):
        self.c.classify(self.ev(100, 300, 112, 300, dashed=True), INFO, SIZE, POINT, T.timestamp())
        out = self.c.classify(self.ev(120, 300, 132, 300, dashed=True), INFO, SIZE, POINT, T.timestamp() + 2.5)
        self.assertEqual(out["kind"], "satellite", out)                     # 8 px/s: 0.011 deg/s
        self.assertIn("tumbling", out["label"])

    def test_the_same_streak_in_the_same_place_is_a_light_not_the_sky(self):
        """Roof closed: blinking 'aircraft' that did not move (0.005 deg/s) - an LED."""
        self.c.classify(self.ev(100, 100, 400, 300, dashed=True), INFO, SIZE, POINT, T.timestamp())
        self.c.remember_id("L")
        out = self.c.classify(self.ev(101, 100, 401, 301, dashed=True), INFO, SIZE, POINT, T.timestamp() + 6)
        self.assertEqual(out["kind"], "static")
        self.assertEqual(out["update"]["kind"], "static")

    def test_blinking_is_an_aircraft_and_one_frame_is_a_meteor(self):
        self.assertEqual(self.c.classify(self.ev(100, 100, 500, 400, dashed=True), INFO, SIZE, POINT,
                                         T.timestamp())["kind"], "aircraft")
        out = self.c.classify(self.ev(100, 600, 300, 650, flare=True), INFO, SIZE, POINT, T.timestamp() + 60)
        self.assertEqual(out["kind"], "meteor")
        self.assertGreater(out["speed_min_deg_s"], 0.1)                    # only a lower limit from one frame

    def ori(self, t=T):
        return next(s for s in active_showers(t) if s["code"] == "ORI")

    def test_a_shower_meteor_says_how_it_entered_the_air(self):
        """Pointing 15 deg south of the Orionid radiant, a streak straight down the image (south, away from it)."""
        ori = self.ori()
        point = {"ra_hours": ori["ra"] / 15, "dec_deg": ori["dec"] - 15}
        out = self.c.classify(self.ev(480, 200, 480, 500), INFO, SIZE, point, T.timestamp() + 1)
        self.assertEqual(out["kind"], "meteor", out)
        self.assertEqual(out["shower"]["code"], "ORI")
        alt, az = astro.altaz(astro.hour_angle(T, SITE[1], ori["ra"] / 15), ori["dec"], SITE[0])
        en = out["entry"]
        self.assertGreater(alt, 15)                                          # 05:30 local: Orion high in the south
        self.assertAlmostEqual(en["angle_deg"], alt, delta=0.2)              # the radiant's altitude at mid-exposure
        self.assertAlmostEqual(en["heading_az"], (az + 180) % 360, delta=0.2)
        self.assertFalse(en["grazing"])

    def test_a_low_radiant_makes_an_earthgrazer_and_none_below_the_horizon(self):
        day = datetime(2026, 10, 25, tzinfo=timezone.utc)
        times = [day.replace(hour=h // 6, minute=h % 6 * 10) for h in range(24 * 6)]
        alts = {t: self.c.entry(self.ori(t), t) for t in times}
        low = [e for e in alts.values() if e and e["angle_deg"] < 15]
        self.assertTrue(low and all(e["grazing"] for e in low))             # rising in the evening: grazing
        self.assertTrue(any(e is None for e in alts.values()))              # set in the afternoon: no entry
        self.assertIsNone(TransientClassifier(None, None).entry(self.ori(), T))   # no site: unknown

    def test_a_sporadic_meteor_gets_its_constellation_and_the_most_its_entry_angle_could_be(self):
        """One camera cannot give a sporadic meteor's entry angle; it can bound it."""
        out = self.c.classify(self.ev(100, 600, 300, 650, flare=True), INFO, SIZE, POINT, T.timestamp() + 60)
        self.assertEqual(out["kind"], "meteor")
        self.assertNotIn("shower", out)
        self.assertEqual(out["constellation"], "Orion")                  # pointing at the Horsehead
        self.assertEqual((out["start"]["con"], out["end"]["con"]), ("Orion", "Orion"))   # a fireball report asks
        self.assertTrue(out["whole_trail"])
        most = out["entry_most"]
        self.assertTrue(0 < most["max_deg"] <= 90)
        self.assertIn("second station", most["why"])
        self.assertNotIn("entry", out)
        self.assertIsNone(TransientClassifier(None, None).entry_most(_vec(85, 0), _vec(86, 0), T))   # no site
        brief = transients.brief({**out, "utc": "2026-10-25T09:31:00Z"})
        self.assertLessEqual(len(brief), 68)
        self.assertTrue(brief.startswith("09:31:00Z meteor Orion >"), brief)
        self.assertIn("entry <=", brief)
        line = transients.describe(out)
        self.assertIn("in Orion", line)
        self.assertIn("at most", line)

    def test_a_shower_meteor_line_says_its_shower_and_entry(self):
        ori = self.ori()
        point = {"ra_hours": ori["ra"] / 15, "dec_deg": ori["dec"] - 15}
        out = self.c.classify(self.ev(480, 200, 480, 500), INFO, SIZE, point, T.timestamp() + 1)
        b = transients.brief({**out, "utc": "2026-10-25T09:30:01Z"})
        self.assertTrue(b.startswith("09:30:01Z meteor ORI"), b)
        self.assertIn(f"entry {out['entry']['angle_deg']:g}d", b)
        self.assertNotIn("entry_most", out)

    def test_no_calibration_no_sky(self):
        out = self.c.classify(self.ev(100, 100, 500, 400), {**INFO, "cal": {}}, SIZE, POINT, T.timestamp())
        self.assertEqual(out["kind"], "unknown")


class StreakShape(unittest.TestCase):
    def base(self):
        rng = np.random.default_rng(3)
        return 30 + rng.normal(0, 3, (240, 320)), 30 + rng.normal(0, 3, (240, 320))

    def test_ends_and_a_flare(self):
        prev, cur = self.base()
        for t in np.linspace(0, 1, 300):
            x, y = 40 + t * 200, 50 + t * 100
            cur[int(y), int(x)] += 40 + (200 if 0.7 < t < 0.75 else 0)   # it flared near the end
        ev = find_streak(prev, cur, 6.0, 12)
        self.assertIsNotNone(ev)
        ends = sorted([(ev["x0"], ev["y0"]), (ev["x1"], ev["y1"])])
        self.assertAlmostEqual(ends[0][0], 40, delta=6)
        self.assertAlmostEqual(ends[1][0], 240, delta=6)
        self.assertTrue(ev["flare"])
        self.assertFalse(ev["dashed"])
        self.assertFalse(ev["touches_edge"])

    def test_blinking_lights(self):
        prev, cur = self.base()
        for t in np.linspace(0, 1, 300):
            if int(t * 10) % 2 == 0:                                        # on, off, on, off...
                x, y = 30 + t * 260, 120
                cur[y - 1:y + 2, int(x)] += 60
        ev = find_streak(prev, cur, 6.0, 12)
        self.assertIsNotNone(ev)
        self.assertTrue(ev["dashed"], ev)
        self.assertGreaterEqual(ev["segments"], 3)


if __name__ == "__main__":
    unittest.main()
