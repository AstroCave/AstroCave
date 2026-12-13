import unittest
from datetime import UTC, datetime

import _path  # noqa: F401
from acave_api import astro


class AstroTests(unittest.TestCase):
    def test_gmst_j2000(self):
        # GMST at 2000-01-01 12:00 UT is 18.697374558 h
        self.assertAlmostEqual(astro.gmst_hours(datetime(2000, 1, 1, 12, tzinfo=UTC)), 18.697374558, places=5)

    def test_naive_datetime_refused(self):
        with self.assertRaises(ValueError):
            astro.julian_date(datetime(2000, 1, 1))

    def test_ha_ra_roundtrip(self):
        t = datetime(2026, 10, 20, 14, 0, tzinfo=UTC)
        for ha in (-11.9, -3.25, 0.0, 6.5, 11.99):
            ra = astro.ra_from_ha(t, 292.0, ha)
            self.assertAlmostEqual(astro.hour_angle(t, 292.0, ra), ha, places=9)
        self.assertAlmostEqual(astro.hour_angle(t, -68.0, astro.ra_from_ha(t, 292.0, 2.0)), 2.0, places=9)

    def test_altaz(self):
        alt, az = astro.altaz(0.0, 90.0, 46.0)  # the pole sits at the latitude, due north
        self.assertAlmostEqual(alt, 46.0, places=6)
        self.assertAlmostEqual(min(az, 360 - az), 0.0, places=4)
        alt, az = astro.altaz(0.0, 0.0, 46.0)   # equator on the meridian: south, 90 - lat
        self.assertAlmostEqual(alt, 44.0, places=6)
        self.assertAlmostEqual(az, 180.0, places=6)
        alt, az = astro.altaz(12.0, 44.0, 46.0)  # horizontal, pointing north (ZWO's default park)
        self.assertAlmostEqual(alt, 0.0, places=6)
        self.assertAlmostEqual(min(az, 360 - az), 0.0, places=4)
        _, az = astro.altaz(-3.0, 0.0, 46.0)     # east of the meridian
        self.assertLess(az, 180.0)

    def test_sun(self):
        ra, dec = astro.sun_radec(datetime(2026, 3, 20, 14, 46, tzinfo=UTC))  # March equinox
        self.assertAlmostEqual(dec, 0.0, delta=0.05)
        self.assertAlmostEqual(min(ra, 24 - ra), 0.0, delta=0.02)
        _, dec = astro.sun_radec(datetime(2026, 6, 21, 8, 24, tzinfo=UTC))  # June solstice
        self.assertAlmostEqual(dec, 23.44, delta=0.05)

    def test_separation(self):
        self.assertAlmostEqual(astro.separation_deg(0, 0, 6, 0), 90.0)
        self.assertAlmostEqual(astro.separation_deg(1, 89.0, 13, 89.0), 2.0, places=6)

    def test_sun_orientation_through_the_year(self):
        """The Sun's P angle swings +-26.3 deg (most east in early October, west in early April), B0 +-7.25."""
        for day, p, b0 in (("2026-10-10", 26.3, 6.2), ("2026-04-06", -26.3, -6.2), ("2026-07-07", 0.4, 3.6),
                           ("2026-01-05", -0.2, -3.5), ("2026-10-31", 24.5, 4.4)):
            got = astro.sun_orientation(datetime.fromisoformat(day + "T18:00:00+00:00"))
            self.assertAlmostEqual(got[0], p, delta=0.3, msg=day)
            self.assertAlmostEqual(got[1], b0, delta=0.3, msg=day)


if __name__ == "__main__":
    unittest.main()
