"""Which of the observer's own pictures cover a position (the TESS follow-up, step 1)."""
import tempfile
import unittest
from pathlib import Path

from astropy.io import fits

import _path  # noqa: F401

from acave_transients import coverage


def frame(path: Path, **head) -> None:
    """A frame's header only (the index reads headers, never the pixels): full-size frames would be 50 MB each."""
    h = fits.Header([("SIMPLE", True), ("BITPIX", 16), ("NAXIS", 2), ("NAXIS1", head.pop("NAXIS1", 8)),
                     ("NAXIS2", head.pop("NAXIS2", 8))])
    for k, v in head.items():
        h[k] = v
    path.write_bytes(h.tostring().encode())


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        # M 31 with a 348 mm refractor on the ASI2600MC: 348 mm, 3.76 um, 6248 x 4176 px -> 3.87 x 2.59 deg
        m31 = self.root / "pier1" / "M 31" / "2025-10-11"
        m31.mkdir(parents=True)
        for i, d in enumerate(("2025-10-11T02:00:00", "2025-10-11T05:00:00")):
            frame(m31 / f"Light_M 31_300.0s_Bin1_2600MC_gain100_20251011-0{2 + 3 * i}0000_-10.0C_000{i}.fit",
                  RA=10.6847, DEC=41.2687, FOCALLEN=348.0, XPIXSZ=3.76, XBINNING=1, NAXIS1=6248, NAXIS2=4176,
                  **{"DATE-OBS": d})
        # M 33 by INDI: sexagesimal pointing
        m33 = self.root / "Live" / "M 33"
        m33.mkdir(parents=True)
        frame(m33 / "Preview_M 33_10.0s_0001.fit", OBJCTRA="01 33 50.9", OBJCTDEC="+30 39 37", FOCALLEN=348.0,
              XPIXSZ=7.52, XBINNING=2, NAXIS1=3124, NAXIS2=2088, **{"DATE-OBS": "2025-11-02T03:00:00"})
        (self.root / "notes").mkdir()
        (self.root / "notes" / "readme.txt").write_text("x")

    def test_the_field_and_pointing_are_read_from_the_headers(self):
        folders = {f.target: f for f in coverage.index([self.root])}
        self.assertEqual(set(folders), {"M 31", "M 33"})
        m31, m33 = folders["M 31"], folders["M 33"]
        self.assertAlmostEqual(m31.width_deg, 3.87, places=1)
        self.assertAlmostEqual(m31.height_deg, 2.59, places=1)
        self.assertEqual((m31.frames, m31.nights), (2, ["2025-10-11"]))
        self.assertAlmostEqual(m33.ra, 23.462, places=2)                 # 01 33 50.9 -> 23.46 deg
        self.assertAlmostEqual(m33.dec, 30.66, places=2)
        self.assertAlmostEqual(m33.width_deg, 3.87, places=1)              # 2x2 binned: the same field

    def test_inside_edge_or_not_covered(self):
        folders = coverage.index([self.root])
        nova = coverage.covering(9.70235, 40.768861, folders)               # Nova M31 2025-10a: 0.85 deg off
        self.assertEqual([(h["target"], h["where"]) for h in nova], [("M 31", "inside")])
        corner = coverage.covering(10.6847 + 2.0, 41.2687 + 0.8, folders)   # beyond the inscribed circle
        self.assertEqual([h["where"] for h in corner], ["edge"])
        self.assertEqual(coverage.covering(200.0, -30.0, folders), [])
        t = coverage.by_target(nova)
        self.assertEqual((t[0]["target"], t[0]["frames"], t[0]["nights"]), ("M 31", 2, ["2025-10-11"]))

    def test_a_cached_folder_is_not_read_again(self):
        cache = self.root / "cache.json"
        coverage.index([self.root], cache)
        calls = []
        old = coverage.read_folder
        coverage.read_folder = lambda p, n: calls.append(p) or old(p, n)
        self.addCleanup(setattr, coverage, "read_folder", old)
        self.assertEqual(len(coverage.index([self.root], cache)), 2)
        self.assertEqual(calls, [])

    def test_a_plate_solution_wins_over_the_mounts_pointing(self):
        d = self.root / "Solved"
        d.mkdir()
        frame(d / "Light_NGC 7000_60s_0001.fit", RA=300.0, DEC=40.0, NAXIS1=1000, NAXIS2=800, CTYPE1="RA---TAN",
              CTYPE2="DEC--TAN", CRVAL1=314.7, CRVAL2=44.3, CRPIX1=500.5, CRPIX2=400.5, CD1_1=-0.0006, CD1_2=0.0,
              CD2_1=0.0, CD2_2=0.0006)
        f = coverage.read_folder(d, [p.name for p in d.iterdir()])
        self.assertTrue(f.solved)
        self.assertAlmostEqual(f.ra, 314.7, places=2)
        self.assertAlmostEqual(f.width_deg, 0.6, places=2)


class ArchiveCheckTests(unittest.TestCase):
    """The whole check with the follow pipeline stood in for (its own tests cover it)."""

    setUp = CoverageTests.setUp

    def run_check(self, ra, dec, rows_by_target):
        from acave_transients import archive
        calls, said = [], []

        def follow(target, folders, out):
            calls.append((target, folders))
            return rows_by_target.get(target, {"error": "no frames"})
        res = archive.run("TESS 123", ra, dec, [self.root], self.root / "work" / "job", follow,
                          lambda s, p, line: said.append(s))
        return res, calls, said, archive.report(res)

    def test_seen_in_the_old_pictures(self):
        rows = {"M 31": {"rows": [
            {"night": "2025-10-09", "mid_utc": "2025-10-09T04:00:00Z", "reportable": True, "detected": False,
             "limit": 18.2, "flags": []},
            {"night": "2025-10-11", "mid_utc": "2025-10-11T04:00:00Z", "reportable": True, "detected": True,
             "mag": 16.31, "err": 0.15, "flags": []}]}}
        res, calls, said, page = self.run_check(9.70235, 40.768861, rows)
        self.assertEqual([c[0] for c in calls], ["M 31"])
        self.assertEqual(res["verdict"]["kind"], "seen")
        self.assertIn("16.31 on 2025-10-11", res["verdict"]["text"])
        self.assertEqual(said[:2], ["indexing", "coverage"])
        self.assertIn("fainter than 18.2", page)
        self.assertNotIn("<script", page)

    def test_only_limits_and_a_filter_night_left_out(self):
        rows = {"M 31": {"rows": [
            {"night": "a", "reportable": True, "detected": False, "limit": 17.5, "flags": []},
            {"night": "b", "reportable": False, "detected": False, "limit": 19.9, "flags": ["filter: triband"]}]}}
        res, *_ = self.run_check(9.70235, 40.768861, rows)
        self.assertEqual(res["verdict"]["kind"], "limits")
        self.assertIn("fainter than 17.5", res["verdict"]["text"])   # the filtered night's deeper limit is not used

    def test_not_covered_runs_nothing(self):
        res, calls, *_ = self.run_check(200.0, -30.0, {})
        self.assertEqual(calls, [])
        self.assertEqual(res["verdict"]["kind"], "not covered")


if __name__ == "__main__":
    unittest.main()
