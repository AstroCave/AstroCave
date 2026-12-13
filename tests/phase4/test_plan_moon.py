"""A bright Moon close to a target passes it over (M 74 with the Moon 91 % lit, 3 deg away)."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

import _path  # noqa: F401
from acave_api import astro, sequence
from acave_api.sequence import Row, Target

WHEN = datetime(2026, 11, 22, 1, 49, tzinfo=timezone.utc)   # M 74's turn that night


def runner(names=("LPro", "AntT", "Dark", "Slot 4", "Raw")):
    r = sequence.SequenceService.__new__(sequence.SequenceService)
    r.wheel = SimpleNamespace(status=lambda: {"names": list(names)})
    r._site_now = lambda: (45.0, -69.0)
    return r


class MoonRule(unittest.TestCase):
    def setUp(self):
        m = astro.moon(WHEN)
        # put the target 3 deg from the Moon that night, like M 74
        self.near = dict(ra_hours=m["ra"] + 3.0 / 15.0 / max(0.2, __import__("math").cos(__import__("math").radians(m["dec"]))),
                         dec_deg=m["dec"])

    def test_broadband_is_passed_over_and_says_why(self):
        t = Target(name="M 74", **self.near, rows=[Row(kind="light", filter=5, exposure_s=60, count=10)])
        why = runner()._moon_in_the_way(t, WHEN)
        self.assertIn("passed over", why)
        self.assertIn("shoot even with the Moon", why)

    def test_narrowband_or_the_users_tick_is_taken(self):
        t = Target(name="Orion", **self.near, rows=[Row(kind="light", filter=2, exposure_s=300, count=10)])
        self.assertEqual(runner()._moon_in_the_way(t, WHEN), "", "a narrowband filter: fine with the Moon")
        t2 = Target(name="M 74", **self.near, moon_ok=True, rows=[Row(kind="light", filter=5, exposure_s=60, count=10)])
        self.assertEqual(runner()._moon_in_the_way(t2, WHEN), "")

    def test_far_from_the_moon_is_taken(self):
        m = astro.moon(WHEN)
        t = Target(name="far", ra_hours=(m["ra"] + 12) % 24, dec_deg=-m["dec"], rows=[Row(kind="light", filter=5)])
        self.assertEqual(runner()._moon_in_the_way(t, WHEN), "")


if __name__ == "__main__":
    unittest.main()
