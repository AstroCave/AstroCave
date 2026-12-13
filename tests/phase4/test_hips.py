import io
import unittest
import urllib.error
from pathlib import Path
from tempfile import TemporaryDirectory

import _path  # noqa: F401
import numpy as np
from acave_api import hips
from PIL import Image


def jpeg(color=(40, 40, 60), star=None) -> bytes:
    a = np.full((hips.TILE, hips.TILE, 3), color, np.uint8)
    if star:
        c, r = star
        a[max(0, r - 3):r + 4, max(0, c - 3):c + 4] = 255
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=95)
    return b.getvalue()


class HealpixTests(unittest.TestCase):
    def test_base_faces(self):
        f, _, _ = hips.face_xy(np.array([0.0, 45.0, 45.0, 0.0]), np.array([0.0, 89.0, -89.0, 0.0]))
        self.assertEqual(f.tolist()[:3], [4, 0, 8])        # equator at RA 0: face 4; poles: faces 0-3 / 8-11

    def test_nested_cells_nest_inside_their_parents(self):
        rng = np.random.default_rng(3)
        ra, dec = rng.uniform(0, 360, 500), np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
        p3, _, _ = hips.tile_of(3, ra, dec)
        p6, _, _ = hips.tile_of(6, ra, dec)
        self.assertTrue(np.all(p6 // 64 == p3))               # nested: each order-3 cell holds 64 order-6 cells
        self.assertTrue(np.all((p3 >= 0) & (p3 < 12 * 4 ** 3)))


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def engine(self, fetch):
        def f(url):
            self.calls.append(url)
            return fetch(url)
        return hips.SurveyEngine(Path(self.tmp.name), fetch=f)

    def test_a_star_lands_where_it_belongs(self):
        """The star drawn into a tile at the pixel of (RA 56.871, Dec 24.105) comes out at the view's centre."""
        ra, dec, order = 56.871, 24.105, 6
        npix, col, row = hips.tile_of(order, np.array([ra]), np.array([dec]))
        star_tile, at = int(npix[0]), (int(col[0]), int(row[0]))
        eng = self.engine(lambda url: jpeg(star=at if f"Npix{star_tile}." in url else None))
        data, info = eng.render(ra, dec, 0.0, -90.0, 2 / np.radians(58.6 / 512 / 2 ** order), 200, 160, "dss",
                                soft=0)
        img = np.asarray(Image.open(io.BytesIO(data)).convert("L"), float)
        ys, xs = np.nonzero(img > 0.6 * img.max())
        r, c = ys.mean(), xs.mean()                          # the star's centre
        self.assertEqual(info["order"], order)
        self.assertLessEqual(abs(c - 100), 2)
        self.assertLessEqual(abs(r - 80), 2)

    def test_next_mirror_when_one_is_down_and_tiles_are_kept(self):
        def fetch(url):
            if url.startswith("https://skies.esac.esa.int"):
                raise urllib.error.URLError("timed out")
            return jpeg()
        eng = self.engine(fetch)
        eng.render(10.0, 41.0, 0, -90, 3000, 64, 64, "dss")
        self.assertTrue(any("cds.unistra.fr" in u for u in self.calls))
        n = len(self.calls)
        eng._mem.clear(), eng._views.clear()
        eng.render(10.0, 41.0, 0, -90, 3000, 64, 64, "dss")
        self.assertEqual(len(self.calls), n)                    # kept on the Pi: nothing fetched again
        self.assertTrue(list(Path(self.tmp.name).rglob("Npix*.jpg")))

    def test_a_dead_server_costs_nothing_when_auto_picks(self):
        def fetch(url):
            if "cds.unistra.fr" in url:
                raise urllib.error.URLError("timed out")
            return jpeg()
        eng = self.engine(fetch)
        _, info = eng.render(10.0, 41.0, 0, -90, 30000, 64, 64, "auto")
        self.assertEqual(info["survey"], "dss")
        self.assertFalse(any("Pan-STARRS" in u and "properties" not in u for u in self.calls))   # no tile waited on it

    def test_outside_a_survey_is_not_retried_on_every_mirror(self):
        def fetch(url):
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        eng = self.engine(fetch)
        self.assertIsNone(eng.tile("dss", 3, 5))
        self.assertEqual(len(self.calls), 1)

    def test_offline_and_nothing_kept_says_so(self):
        def fetch(url):
            raise urllib.error.URLError("offline")
        eng = self.engine(fetch)
        with self.assertRaisesRegex(Exception, "no tiles"):
            eng.render(10.0, 41.0, 0, -90, 3000, 64, 64, "dss")

    def test_auto_falls_back_to_dss_when_pan_starrs_has_no_tiles(self):
        def fetch(url):
            if "Pan-STARRS" in url and "properties" not in url:
                raise urllib.error.URLError("timed out")
            return jpeg()
        eng = self.engine(fetch)
        eng._alive["panstarrs"] = 1e18                                # its check answered, its tiles do not
        _, info = eng.render(10.0, 41.0, 0, -90, 30000, 64, 64, "auto")
        self.assertEqual(info["survey"], "dss")

    def test_auto_prefers_pan_starrs_where_it_reaches(self):
        eng = self.engine(lambda url: jpeg())
        self.assertEqual(eng.pick("auto", 40.0, 2.0), "dss")            # not checked yet: DSS now, a check starts
        for _ in range(100):
            if eng._alive.get("panstarrs"):
                break
            import time
            time.sleep(0.01)
        self.assertEqual(eng.pick("auto", 40.0, 2.0), "panstarrs")
        self.assertEqual(eng.pick("auto", -45.0, 2.0), "dss")      # south of its coverage
        eng._alive.clear()
        eng._down = {m: 1e18 for m in hips.SURVEYS["panstarrs"]["mirrors"]}
        self.assertEqual(eng.pick("auto", 40.0, 2.0), "dss")       # unreachable: DSS


if __name__ == "__main__":
    unittest.main()
