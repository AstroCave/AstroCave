"""The geostationary belt warning."""
import math
import unittest

import _path  # noqa: F401
from acave_api import astro


class GeoBelt(unittest.TestCase):
    def test_on_the_meridian_it_matches_the_closed_form(self):
        for lat in (25.0, 40.0, 45.0, 52.0):
            phi = math.radians(lat)
            want = -math.degrees(math.atan(astro.EARTH_RADIUS_KM * math.sin(phi)
                                           / (astro.GEO_RADIUS_KM - astro.EARTH_RADIUS_KM * math.cos(phi))))
            self.assertAlmostEqual(astro.geo_belt_dec(0.0, lat), want, places=3)
        self.assertAlmostEqual(astro.geo_belt_dec(0.0, 40.0), -6.3, delta=0.15)   # mid-northern site: about -6 deg

    def test_symmetric_and_rising_toward_the_horizons_and_mirrored_south(self):
        self.assertAlmostEqual(astro.geo_belt_dec(-2.0, 40.0), astro.geo_belt_dec(2.0, 40.0), places=6)
        self.assertGreater(astro.geo_belt_dec(3.0, 40.0), astro.geo_belt_dec(0.0, 40.0))
        self.assertAlmostEqual(astro.geo_belt_dec(1.0, -35.0), -astro.geo_belt_dec(1.0, 35.0), places=6)
        self.assertIsNone(astro.geo_belt_dec(9.0, 40.0))                              # no satellite there

    def test_orion_belt_and_sword_is_in_it(self):
        belt = astro.geo_belt_dec(-1.5, 40.0)      # Orion in the east at Dec -5.3
        self.assertLessEqual(abs(-5.3 - belt), 2.0)
        self.assertGreater(abs(41.3 - belt), 2.0)  # M 31: nowhere near


if __name__ == "__main__":
    unittest.main()
