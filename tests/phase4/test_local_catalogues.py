"""Local catalogue copies: MPCORB asteroid orbits, GCVS, and their renewal."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _path  # noqa: F401

try:
    import numpy as np  # noqa: F401
    from astropy.time import Time  # noqa: F401
    from acave_transients import gcvslocal, mpcorblocal, refresh
    HAVE = True
except ImportError:
    HAVE = False

HEAD = "MPCORB header\n" + "-" * 60 + "\n"
# (7419) 1991 PN13 as in an MPCORB copy (epoch K2669)
L7419 = ("07419   12.82  0.15 K2669 337.20031   47.35529  335.41441   12.46639  0.1871197  0.22751435   2.6574403  0 "
         "E2026-X49  3950  27 1950-2026 0.73 M-v 3Ek MPCORBFIT  0000   (7419) 1991 PN13          20261202\n")


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Mpcorb(unittest.TestCase):
    def test_packed_epoch(self):
        self.assertEqual(mpcorblocal.unpack_epoch("K2669"), 2461200.5)    # 2026-06-09 0h
        self.assertEqual(mpcorblocal.unpack_epoch("K26CA"), 2461384.5)    # 2026-12-10

    def test_an_orbit_lands_where_the_search_saw_it(self):
        """M 33: the search measured (7419) at 22.919751 +31.354753; SkyBoT agreed."""
        with tempfile.TemporaryDirectory() as d:
            src, arr = Path(d) / "MPCORB.DAT.gz", Path(d) / "m.npz"
            with gzip.open(src, "wt") as f:
                f.write(HEAD + L7419)
            self.assertEqual(mpcorblocal.build(src, arr, say=lambda *a: None), 1)
            mpcorblocal._cache.clear()
            got = mpcorblocal.cone(22.92, 31.355, 0.2, 2461361.582930, 21.0, path=arr)
            self.assertEqual([g["name"] for g in got], ["(7419) 1991 PN13"])
            self.assertEqual(got[0]["number"], 7419)
            from acave_transients.search import _sep
            self.assertLess(_sep(got[0]["ra"], got[0]["dec"], 22.919751, 31.354753), 20.0)
            self.assertLess(abs(got[0]["vmag"] - 15.8), 1.5)
            self.assertEqual(mpcorblocal.cone(100.0, 10.0, 1.0, 2461361.58, 21.0, path=arr), [])


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Gcvs(unittest.TestCase):
    def test_build_and_cone_with_reference(self):
        cat = ("GCVS\tRAJ2000\tDEJ2000\tVarType\tmagMax\tMin1\tflt\tEpoch\tYear\tPeriod\tSpType\tRef1\tRef2\n"
               "\t\"h:m:s\"\t\"d:m:s\"\t\t\t\t\t\t\t\t\t\t\n"
               "TW Tri    \t01 36 37.01\t+32 00 40.0\tUGZ\t13.300\t17.000\tp\t\t\t28.0\t\t08533\t08533\n")
        refs = "recno\tRef\tText\n9016\t08533\tN.E.Kurochkin, Astron Tsirk N1023, 1978.\n"
        with tempfile.TemporaryDirectory() as d:
            c, r, db = Path(d) / "c.tsv", Path(d) / "r.tsv", Path(d) / "g.sqlite"
            c.write_text(cat); r.write_text(refs)
            self.assertEqual(gcvslocal.build(c, r, db, say=lambda *a: None), 1)
            got = gcvslocal.cone(24.154, 32.011, 0.01, path=db)
            self.assertEqual(got[0]["name"], "TW Tri")
            self.assertEqual(got[0]["references"], ["N.E.Kurochkin, Astron Tsirk N1023, 1978."])


@unittest.skipUnless(HAVE, "engine libraries not installed here")
class Renewal(unittest.TestCase):
    def test_a_failed_download_keeps_the_old_copy(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(mpcorblocal, "FOLDER", Path(d)), \
                mock.patch.object(mpcorblocal, "ARRAYS", Path(d) / "mpcorb.npz"), \
                mock.patch.object(gcvslocal, "DB", Path(d) / "gcvs.sqlite"):
            (Path(d) / "mpcorb.npz").write_bytes(b"old")
            self.assertIn("gcvs", refresh.due())
            with mock.patch.object(refresh, "_get", side_effect=OSError("offline")):
                lines = refresh.run(everything=True, say=lambda *a: None)
            self.assertTrue(all("old copy stays in use" in x for x in lines[:2]), lines)
            self.assertEqual((Path(d) / "mpcorb.npz").read_bytes(), b"old")

    def test_too_few_orbits_is_refused(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(mpcorblocal, "FOLDER", Path(d)), \
                mock.patch.object(mpcorblocal, "SOURCE", Path(d) / "MPCORB.DAT.gz"), \
                mock.patch.object(mpcorblocal, "ARRAYS", Path(d) / "mpcorb.npz"):
            (Path(d) / "mpcorb.npz").write_bytes(b"old")

            def fake_get(url, dest, timeout=0):
                with gzip.open(dest, "wt") as f:
                    f.write(HEAD + L7419)
            with mock.patch.object(refresh, "_get", side_effect=fake_get):
                with self.assertRaises(ValueError):
                    refresh.renew_mpcorb()
            self.assertEqual((Path(d) / "mpcorb.npz").read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
