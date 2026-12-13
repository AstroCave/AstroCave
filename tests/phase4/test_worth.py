"""Is a candidate worth a night? (the TESS follow-up, step 2)"""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api import worth

SITE = (40.0, -82.0)   # Ohio-ish
NIGHT = (datetime(2026, 11, 11, 0, 0, tzinfo=timezone.utc), datetime(2026, 11, 11, 11, 0, tzinfo=timezone.utc))
NOW = datetime(2026, 11, 10, 23, 0, tzinfo=timezone.utc)
FLOOR = lambda az: 20.0  # noqa: E731
MEASURED = {"mag": 18.0, "measured": True, "nights": 12, "why": "median of 12 nights"}


def cand(**kw):
    c = {"id": "j-1", "ra": 10.68, "dec": 41.27, "night": "2026-11-01", "kinds": ["TESS: supernova"],
         "flags": ["TESS sector 98", "score 0.91", "peak ≈ T 15.0", "UNKNOWN"]}
    c.update(kw)
    return c


class WorthTests(unittest.TestCase):
    def test_a_recent_bright_supernova_near_m31_is_worth_a_look(self):
        w = worth.assess(cand(), NOW, NIGHT, SITE, FLOOR, MEASURED)
        self.assertEqual(w["verdict"], "observe", w)
        self.assertAlmostEqual(w["expected_mag"], 15.3, places=1)        # 10 days at 0.03 mag a day
        self.assertGreater(w["hours_up"], 5)
        self.assertEqual(w["frames"], 20)                                   # 2+ mag to spare
        self.assertTrue(any("faded" in r for r in w["reasons"]))

    def test_an_old_faint_one_is_too_faint(self):
        w = worth.assess(cand(night="2026-07-01", flags=["peak ≈ T 16.5"]), NOW, NIGHT, SITE, FLOOR, MEASURED)
        self.assertEqual(w["verdict"], "too faint", w)

    def test_a_flare_weeks_ago_is_gone_and_a_southern_target_is_not_up(self):
        self.assertEqual(worth.assess(cand(kinds=["TESS: flare"]), NOW, NIGHT, SITE, FLOOR, MEASURED)["verdict"], "gone")
        w = worth.assess(cand(dec=-70.0), NOW, NIGHT, SITE, FLOOR, MEASURED)
        self.assertEqual(w["verdict"], "not up")

    def test_no_site_says_so(self):
        self.assertEqual(worth.assess(cand(), NOW, NIGHT, None, FLOOR, MEASURED)["verdict"], "unknown")

    def test_the_rigs_limit_comes_from_its_own_nights_and_says_when_it_is_an_estimate(self):
        with tempfile.TemporaryDirectory() as d:
            rep = Path(d)
            self.assertFalse(worth.rig_limit(rep, [])["measured"])
            rows = [{"limit": v, "flags": []} for v in (17.2, 17.9, 18.4)] + [{"limit": 20.0, "flags": ["filter: triband"]}]
            (rep / "a").mkdir()
            (rep / "a" / "result.json").write_text(json.dumps({"rows": rows}))
            lim = worth.rig_limit(rep, [{"id": "a", "kind": "follow", "state": "done"}])
            self.assertEqual((lim["mag"], lim["measured"], lim["nights"]), (17.9, True, 3))   # the median, filter left out


if __name__ == "__main__":
    unittest.main()
