"""The Moon: seen from the site (parallax), and where to zoom for focus."""
import math
import unittest
from datetime import datetime, timezone

import _path  # noqa: F401
import numpy as np
from acave_api import astro
from acave_api.solarfocus import detail_sharpness, moon_point

T = datetime(2026, 11, 2, 7, 27, 57, tzinfo=timezone.utc)
LAT, LON = 46.0, -68.0


class Parallax(unittest.TestCase):
    def test_the_moon_sits_lower_by_about_its_parallax_times_the_cosine_of_its_altitude(self):
        m = astro.moon(T)
        self.assertTrue(0.88 < m["parallax_deg"] < 1.02, m["parallax_deg"])
        ra, dec = astro.topocentric(m["ra"], m["dec"], m["parallax_deg"], LAT, LON, T)
        alt0, _ = astro.altaz(astro.hour_angle(T, LON, m["ra"]), m["dec"], LAT)
        alt1, _ = astro.altaz(astro.hour_angle(T, LON, ra), dec, LAT)
        self.assertAlmostEqual(alt0 - alt1, m["parallax_deg"] * math.cos(math.radians(alt0)), delta=0.03)
        self.assertAlmostEqual(alt0, 37.6, delta=1.0)    # where a real rig found it

    def test_a_far_body_does_not_move(self):
        ra, dec = astro.topocentric(5.0, 20.0, 0.0, LAT, LON, T)
        self.assertAlmostEqual(ra, 5.0, places=9)
        self.assertAlmostEqual(dec, 20.0, places=9)


class MoonFocus(unittest.TestCase):
    def half_moon(self, blur=0):
        h, w = 300, 400
        y, x = np.mgrid[0:h, 0:w]
        img = np.full((h, w), 5.0)
        disk = (x - 200) ** 2 + (y - 150) ** 2 < 100 ** 2
        lit = disk & (x > 200)
        img[lit] = 180.0
        for cx, cy in ((215, 120), (220, 175), (235, 150)):   # craters near the terminator
            img[(x - cx) ** 2 + (y - cy) ** 2 < 36] = 60.0
        if blur:
            k = np.ones(2 * blur + 1) / (2 * blur + 1)
            img = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, img)
            img = np.apply_along_axis(lambda c: np.convolve(c, k, "same"), 0, img)
        return img

    def test_sharper_scores_higher(self):
        self.assertGreater(detail_sharpness(self.half_moon(), 1)[0], detail_sharpness(self.half_moon(3), 1)[0])

    def test_the_zoom_goes_to_the_lit_part_with_detail(self):
        x, y = moon_point(self.half_moon())
        self.assertGreater(x, 0.5)                          # the lit half, not the dark sky
        self.assertTrue(0.12 <= y <= 0.88)

    def test_nothing_there(self):
        self.assertIsNone(moon_point(np.zeros((100, 100))))


class MoonCentre(unittest.TestCase):
    def test_a_half_moon_is_not_taken_for_trees_across_the_sun(self):
        from acave_api.suncentre import COVERED, SunCentre
        c = SunCentre(None, None, lambda: 3.76)
        disk = {"x": 1.0, "y": 1.0, "px": 100, "peak": 200.0, "covered": 0.68}   # a real Moon, 45 % lit
        self.assertGreaterEqual(c._phase(disk)["covered"], COVERED)       # no phase known: as the Sun
        c.lit = lambda: 0.449
        self.assertLess(c._phase(disk)["covered"], COVERED)
        c.lit = lambda: 0.449
        self.assertGreaterEqual(c._phase({**disk, "covered": 0.9})["covered"], COVERED)   # trees across it too
        c.lit = lambda: 1.0
        self.assertEqual(c._phase(disk)["covered"], 0.68)



class MoonFrame(unittest.TestCase):
    def test_a_moon_recording_is_a_square_round_the_moon_not_the_whole_sensor(self):
        from acave_api.solar import moon_diameter_arcmin, sun_frame
        d = moon_diameter_arcmin(T)
        self.assertTrue(29.3 < d < 33.6, d)                  # its range over a month
        px = d * 60 / 2.22                                    # 2.22 arcsec a pixel
        x, y, w, h = sun_frame(px, 6248, 4176, spare=1.35)
        self.assertEqual(w, h)
        self.assertEqual(w % 64, 0)
        self.assertTrue(px * 1.35 <= w < px * 1.35 + 64)
        self.assertEqual((x % 2, y % 2), (0, 0))


if __name__ == "__main__":
    unittest.main()
