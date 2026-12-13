import io
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from acave_api.pano import Panorama, fit, skyline
from PIL import Image

LINE = [[0, 42.0], [30, 23.0], [60, 22.0], [90, 28.5], [135, 8.5], [180, 12.1], [210, 24.5], [225, 24.4],
        [240, 10.5], [270, 23.0], [300, 61.3], [330, 60.0]]


def line_at(az):
    from acave_api.pano import _line_grid
    g = _line_grid(LINE, 0.5)
    return g[(np.round(np.asarray(az) % 360 / 0.5).astype(int)) % g.size]


def photo(w, h, az0, hfov, v, y0):
    """A panorama: blue sky above the horizon line, dark green ground below, as a camera at the pier sees it."""
    cols = np.arange(w)
    az = (az0 + cols * hfov / w) % 360
    sky_row = y0 - line_at(az) / v
    rows = np.arange(h)[:, None]
    img = np.empty((h, w, 3), np.uint8)
    ground = rows >= sky_row[None, :]
    img[...] = (130, 170, 230)
    img[ground] = (30, 60, 25)
    return img


def jpeg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return b.getvalue()


class FitTests(unittest.TestCase):
    def test_a_photo_sphere_is_turned_to_north(self):
        w, h = 2048, 1024
        v, y0 = 180.0 / h, h / 2
        img = photo(w, h, 37.0, 360.0, v, y0)
        f = fit(skyline(img), w, h, LINE, full=True)
        self.assertAlmostEqual(f["az0"], 37.0, delta=1.0)
        self.assertAlmostEqual(f["v"], v, delta=0.01)
        self.assertAlmostEqual(f["y0"], y0, delta=8)
        self.assertTrue(f["good"], f)

    def test_a_partial_panorama_finds_its_width_and_direction(self):
        w, h = 1600, 500
        img = photo(w, h, 150.0, 120.0, 0.12, 420.0)
        f = fit(skyline(img), w, h, LINE, full=False)
        self.assertAlmostEqual(f["az0"], 150.0, delta=2.0)
        self.assertAlmostEqual(f["hfov"], 120.0, delta=4.0)
        self.assertTrue(f["good"], f)


class LayerTests(unittest.TestCase):
    def test_upload_align_and_draw_the_ground_not_the_sky(self):
        tmp = Path(tempfile.mkdtemp())
        p = Panorama(tmp, lambda: LINE)
        st = p.save(jpeg(photo(2048, 1024, 37.0, 360.0, 180 / 1024, 512)))
        self.assertTrue(st["photo"])
        self.assertAlmostEqual(st["az0"], 37.0, delta=1.0)
        # the whole sky, the zenith in the middle (the map's own view): ground at the rim only
        png = p.render(view_alt=90.0, view_az=180.0, k=190.0, cx=200.0, w=400, h=400)
        a = np.asarray(Image.open(io.BytesIO(png)))[..., 3]
        self.assertEqual(a[200, 200], 0)                     # the zenith: sky, transparent
        self.assertGreater((a > 200).sum(), 1000)            # the trees round the edge: drawn
        # looking level at azimuth 135 (the line is 8.5 deg there): the middle row is the horizon
        png = p.render(view_alt=0.0, view_az=135.0, k=400.0, cx=200.0, w=400, h=400)
        a = np.asarray(Image.open(io.BytesIO(png)))[..., 3]
        self.assertGreater(a[210, 200], 200)                 # 3 deg down: ground
        self.assertEqual(a[150, 200], 0)                     # 14 deg up, over the 8.5 deg trees: sky
        p.adjust(az0=40.0)
        self.assertFalse(p.status()["auto"])
        self.assertEqual(Panorama(tmp, lambda: LINE).status()["az0"], 40.0)   # kept
        p.delete()
        self.assertFalse(p.status()["photo"])

    def test_refuses_what_is_not_a_panorama(self):
        p = Panorama(Path(tempfile.mkdtemp()), lambda: LINE)
        with self.assertRaises(Exception):
            p.save(b"not a picture")
        with self.assertRaises(Exception):
            p.save(jpeg(np.zeros((800, 400, 3), np.uint8)))   # taller than wide


if __name__ == "__main__":
    unittest.main()
