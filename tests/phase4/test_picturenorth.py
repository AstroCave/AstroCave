"""Which way north points in the picture, from a plate solve (Sun pictures north up without the Sun)."""
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.picturenorth import PictureNorth, VerifiedNorth, from_cd, recordings_north, solar_up

S = 1.5e-4   # degrees per pixel


class FromCdTests(unittest.TestCase):
    def test_north_up_east_left(self):
        # rows top-down: y grows downward, so north (up) is -y; east (left) is -x
        self.assertEqual(from_cd([-S, 0, 0, -S]), {"north_deg": 0.0, "east_deg": 270.0, "mirrored": False})

    def test_turned_and_mirrored(self):
        self.assertEqual(from_cd([0, -S, S, 0]), {"north_deg": 90.0, "east_deg": 0.0, "mirrored": False})
        self.assertEqual(from_cd([S, 0, 0, -S]), {"north_deg": 0.0, "east_deg": 90.0, "mirrored": True})


class NowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rot, self.pier = [97.0], ["PIER_WEST"]
        self.pn = PictureNorth(self.tmp, lambda: self.rot[0], lambda: self.pier[0])

    def test_kept_across_restarts_and_half_round_after_a_flip(self):
        self.assertIsNone(self.pn.now())
        self.pn.solved({"ra_deg": 1.0, "cd": [-S, 0, 0, -S]})
        again = PictureNorth(self.tmp, lambda: self.rot[0], lambda: self.pier[0])
        self.assertEqual((again.now()["north_deg"], again.now()["east_deg"]), (0.0, 270.0))
        self.pier[0] = "PIER_EAST"
        self.assertEqual((again.now()["north_deg"], again.now()["east_deg"]), (180.0, 90.0))

    def test_unknown_once_the_rotator_turns(self):
        self.pn.solved({"cd": [-S, 0, 0, -S]})
        self.rot[0] = 97.3
        self.assertIsNotNone(self.pn.now())
        self.rot[0] = 127.0
        self.assertIsNone(self.pn.now())

    def test_a_solve_without_cd_changes_nothing(self):
        self.pn.solved({"ra_deg": 1.0})
        self.assertIsNone(self.pn.now())

    def test_the_sun_checks_the_solve(self):
        solve = {"north_deg": 358.0, "mirrored": False}
        self.assertEqual(PictureNorth.check({"north_deg": 2.0, "mirrored": False}, solve),
                         {"north_off_deg": 4.0, "mirror_agrees": True, "agree": True})
        self.assertFalse(PictureNorth.check({"north_deg": 2.0, "mirrored": True}, solve)["agree"])
        self.assertIsNone(PictureNorth.check(None, solve))


class SolarUpTests(unittest.TestCase):
    """Solar north up: the turn that shows the Sun solar north up, east left."""

    def test_the_morning_of_1_nov_against_sdo(self):
        """Pier west (the night solve was pier east: half round), P 24.35: the sunspot at 173 deg in the picture,
        0.83 of the radius out, lay 77.6 deg from solar north toward east; SDO showed it at 76.6 deg."""
        from acave_api.picturenorth import solar_up
        o = solar_up({"north_deg": (94.9 + 180) % 360, "mirrored": False}, 24.35)
        self.assertAlmostEqual(o["solar_north_deg"], 250.55, delta=0.1)
        spot_from_north_toward_east = (o["solar_north_deg"] - 173.0) % 360   # unmirrored: east is anticlockwise
        self.assertAlmostEqual(spot_from_north_toward_east, 76.6, delta=2.0)
        self.assertEqual(o["css"], "rotate(109.5deg)")                         # turns 250.5 deg to straight up

    def test_the_source_and_check_go_with_the_turn(self):
        from acave_api.picturenorth import solar_up
        up = solar_up({"north_deg": 94.6, "mirrored": False, "source": "Sun centring", "checked": True,
                       "measured_utc": "2026-11-09T13:20:00Z", "rotator_deg": 97.0, "solve_off_deg": 31.0}, 22.7)
        self.assertEqual((up["checked"], up["measured_utc"], up["rotator_deg"], up["solve_off_deg"]),
                         (True, "2026-11-09T13:20:00Z", 97.0, 31.0))
        self.assertNotIn("warning", up)

    def test_mirrored_pictures_are_flipped_first(self):
        from acave_api.picturenorth import solar_up
        o = solar_up({"north_deg": 30.0, "mirrored": True}, 10.0)
        self.assertEqual((o["solar_north_deg"], o["css"]), (40.0, "rotate(40.0deg) scaleX(-1)"))
        self.assertIsNone(solar_up(None, 10.0))
        self.assertIsNone(solar_up({"north_deg": 30.0, "mirrored": False}, None))


if __name__ == "__main__":
    unittest.main()


class VerifiedTests(unittest.TestCase):
    """An SDO fit (mirrored, then 144.8 deg anticlockwise; P 15.48) wins for recordings over
    the centring's measure (52.1 solar, not mirrored), which is right for the stills but not for the recordings."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rot = [None]
        self.v = VerifiedNorth(self.tmp, lambda: self.rot[0])
        self.v.set("PIER_WEST", 199.7, True, "SDO HMI fit", measured={"north_deg": 67.6, "mirrored": False})

    def test_the_verified_turn_is_used_for_recordings(self):
        measure = {"north_deg": 67.6, "mirrored": False, "measured_utc": "2026-12-02T13:48:59Z"}
        o = solar_up(recordings_north(self.v.for_pier("PIER_WEST"), measure), 15.48)
        self.assertTrue(o["mirrored"])
        self.assertAlmostEqual(o["rotate_deg"], 215.2, delta=0.1)   # = mirror, then 144.8 anticlockwise
        self.assertEqual(o["css"], "rotate(215.2deg) scaleX(-1)")
        self.assertNotIn("warning", o)
        self.assertIn("SDO-verified", o["source"])

    def test_the_other_day_measure_agrees_through_the_learned_turn(self):
        # a centring's measure (north 64.8, not mirrored) predicts the recordings within 3 deg of the verified one
        cmp = VerifiedNorth.compare(self.v.for_pier("PIER_WEST"), {"north_deg": 64.8, "mirrored": False})
        self.assertTrue(cmp["agree"])
        self.assertLess(abs(cmp["off_deg"]), 3.0)
        self.assertTrue(cmp["predicted"]["mirrored"])

    def test_a_disagreeing_measure_is_a_warning_never_used(self):
        o = recordings_north(self.v.for_pier("PIER_WEST"), {"north_deg": 100.0, "mirrored": False})
        self.assertEqual(o["north_deg"], 199.7)
        self.assertIn("differs from the SDO-verified orientation", o["warning"])
        o = recordings_north(self.v.for_pier("PIER_WEST"), {"north_deg": 67.6, "mirrored": True})
        self.assertIn("the mirror", o["warning"])

    def test_the_other_pier_side_is_half_round_and_kept_across_restarts(self):
        again = VerifiedNorth(self.tmp)
        east = again.for_pier("PIER_EAST")
        self.assertEqual(east["north_deg"], 19.7)
        self.assertTrue(east["from_other_pier"])
        self.assertEqual(east["measured"]["north_deg"], 247.6)
        self.assertTrue(VerifiedNorth.compare(east, {"north_deg": 247.6, "mirrored": False})["agree"])

    def test_nothing_verified_keeps_the_measure_and_a_turned_rotator_voids_it(self):
        self.assertEqual(recordings_north(None, {"north_deg": 1.0, "mirrored": False}),
                         {"north_deg": 1.0, "mirrored": False})
        other = self.tmp / "rotator-rig"
        other.mkdir()
        v = VerifiedNorth(other, lambda: self.rot[0])
        self.rot[0] = 10.0
        v.set("PIER_WEST", 10.0, False, "fit")
        self.rot[0] = 40.0
        self.assertIsNone(v.for_pier("PIER_WEST"))
        with self.assertRaises(ValueError):
            v.set("WEST", 1.0, False, "fit")
