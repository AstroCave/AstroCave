import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import _path  # noqa: F401
from acave_api import astro
from acave_api.sky import MyTargets, SkyCatalog, constellation, galactic, where


class FrameTests(unittest.TestCase):
    T = datetime(2026, 10, 28, 3, 0, tzinfo=UTC)

    def test_refraction_is_half_a_degree_at_the_horizon_and_inverts(self):
        self.assertAlmostEqual(astro.refraction_deg(0.0), 0.48, delta=0.05)
        self.assertLess(astro.refraction_deg(45.0), 0.02)
        for h in (-1.5, 0.0, 2.0, 10.0, 45.0, 89.0):
            self.assertAlmostEqual(astro.unrefract_deg(h + astro.refraction_deg(h)), h, places=4)

    def test_catalogue_positions_are_precessed_before_alt_az(self):
        # Vega, J2000: about 0.36 deg of precession by 2026; the alt/az must be the mount's (of date) one
        ra, dec = 18.6156, 38.7837
        a1 = astro.altaz_j2000(ra, dec, self.T, 46.0, -70.0)
        r2, d2 = astro.precess_from_j2000(ra, dec, self.T)
        a2 = astro.altaz(astro.hour_angle(self.T, -70.0, r2), d2, 46.0)
        self.assertAlmostEqual(a1[0], a2[0], places=6)
        naive = astro.altaz(astro.hour_angle(self.T, -70.0, ra), dec, 46.0)
        self.assertGreater(abs(naive[0] - a1[0]) + abs(naive[1] - a1[1]), 0.05)   # the old way was off
        w = where({"ra": ra, "dec": dec}, 46.0, -70.0, self.T, 15.0)
        self.assertAlmostEqual(w["alt_deg"], round(a1[0], 1), delta=0.06)


class AroundTests(unittest.TestCase):
    def test_constellations_of_known_stars(self):
        for ra, dec, c in [(18.6156, 38.7837, "Lyr"), (2.5303, 89.2641, "UMi"), (16.49, -26.43, "Sco"),
                           (13.42, -11.16, "Vir"), (9.46, -8.66, "Hya"), (21.1466, -88.956, "Oct"),
                           (0.1398, 29.09, "And"), (12.443, -63.1, "Cru"), (5.9195, 7.407, "Ori")]:
            self.assertEqual(constellation(ra, dec)["id"], c, (ra, dec))

    def test_galactic(self):
        lg, b = galactic(17.7611, -29.0078)     # Sgr A*: the galactic centre
        self.assertLess(min(lg, 360 - lg), 0.1)
        self.assertLess(abs(b), 0.1)

    def test_around_lists_nearest_first(self):
        near = SkyCatalog().around(0.7123, 41.269, 1.0)
        self.assertEqual(near[0]["id"], "M31")
        self.assertEqual([o["sep_arcmin"] for o in near], sorted(o["sep_arcmin"] for o in near))

    def test_my_targets_are_kept(self):
        f = Path(tempfile.mkdtemp()) / "mytargets.json"
        m = MyTargets(f)
        t = m.add("Dark patch", 20.5, 40.1, "nothing catalogued")
        self.assertEqual(t["con"], "Cyg")
        m.update(t["id"], note="saw a faint glow")
        self.assertEqual(MyTargets(f).items[0]["note"], "saw a faint glow")
        with self.assertRaises(ValueError):
            m.add("", 1.0, 2.0)
        m.delete(t["id"])
        self.assertEqual(MyTargets(f).items, [])


if __name__ == "__main__":
    unittest.main()
