"""Comets: MPC orbits kept on the Pi, positions checked against JPL Horizons."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api import astro
from acave_api.comets import Comets, parse, position

# three lines of the MPC's CometEls.txt
LINES = (Path(__file__).parent / "data" / "comet_lines.txt").read_text()
T = datetime(2026, 10, 23, 6, 0, tzinfo=timezone.utc)
# JPL Horizons, geocentric astrometric J2000 at T: RA hours, Dec deg
JPL = {"1P/Halley": (8.3452, 2.765), "C/2025 A1 (Lemmon)": (11.2922, 30.272)}


def filler(n=120):   # enough orbits for the sanity check, faint so they never show
    base = LINES.splitlines()[0]
    return "\n".join(base[:102] + f"C/2099 X{i} (Filler)".ljust(56) + base[158:] for i in range(n)).replace(
        base[91:95], "30.0", n)


class CometTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.calls = 0
        self.offline = False

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def fetch(self, url):
        self.calls += 1
        if self.offline:
            raise OSError("network unreachable")
        return (LINES + "\n" + filler()).encode()

    def test_positions_match_jpl(self):
        cs = {c["name"]: c for c in parse(LINES)}
        for name, (ra, dec) in JPL.items():
            p = position(cs[name], T)
            self.assertLess(astro.separation_deg(p["ra"], p["dec"], ra, dec) * 60, 0.3, name)
        self.assertAlmostEqual(position(cs["1P/Halley"], T)["mag"], 25.6, delta=0.3)

    def test_kept_weekly_and_used_offline(self):
        c = Comets(self.d, fetch=self.fetch)
        c.refresh()
        self.assertEqual((self.calls, len(c.orbits)), (1, 123))
        c.refresh()
        self.assertEqual(self.calls, 1)                            # fresh: not fetched again
        self.offline = True
        c2 = Comets(self.d, fetch=self.fetch, max_age_days=0)
        c2.refresh()                                               # old and offline: the kept copy carries on
        self.assertEqual(len(c2.orbits), 123)
        self.assertIn("could not update", c2.error)

    def test_visible_search_and_detail(self):
        c = Comets(self.d, fetch=self.fetch)
        c.refresh()
        names = [o["name"] for o in c.visible(T, 12)]
        self.assertEqual(names, ["161P/Hartley-IRAS"])            # Halley (25) and the fillers are too faint
        self.assertEqual(c.search("halley", T)[0]["id"], "comet:1p-halley")
        d = c.detail("comet:161p-hartley-iras", T)
        self.assertEqual(len(d["path"]), 15)
        self.assertGreater(d["motion_arcmin_h"], 1)


if __name__ == "__main__":
    unittest.main()
