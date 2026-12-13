"""Lights graded against the night's own median before stacking."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "processing" / "acave_processing" / "pipeline"))
import grade  # noqa: E402


def frame(path, sigma=1.6, stars=120, sky=600.0, guide="good", seed=0, ecc=0.0):
    rng = np.random.default_rng(seed)
    h, w = 400, 600
    img = np.full((h, w), sky, np.float32)
    yy, xx = np.mgrid[:h, :w]
    pos = np.random.default_rng(99).uniform([20, 20], [h - 20, w - 20], (stars, 2))   # the same sky each frame
    for (y, x) in pos:
        sy, sx = sigma * (1 + ecc), sigma
        img += 3000 * np.exp(-((yy - y) ** 2 / (2 * sy ** 2) + (xx - x) ** 2 / (2 * sx ** 2)))
    img += rng.normal(0, 12, img.shape)
    hd = fits.PrimaryHDU(np.clip(img, 0, 65535).astype(np.uint16))
    hd.header["GUIDEQ"] = guide
    hd.writeto(path, overwrite=True)
    return path


class Grade(unittest.TestCase):
    def test_the_odd_frames_go_and_say_why(self):
        d = Path(tempfile.mkdtemp())
        files = [frame(d / f"L{i:02d}.fits", seed=i) for i in range(10)]
        files.append(frame(d / "blur.fits", sigma=3.0, seed=20))
        files.append(frame(d / "cloud.fits", stars=30, seed=21))
        files.append(frame(d / "guide.fits", guide="bad", seed=22))
        files.append(frame(d / "trail.fits", ecc=1.5, seed=23))
        rows = [grade.measure(p, 500.0) for p in files]
        keep, why = grade.grade(rows)
        out = {w.split(":")[0] for w in why}
        self.assertEqual(out, {"blur.fits", "cloud.fits", "guide.fits", "trail.fits"})
        self.assertEqual(len(keep), 10)
        self.assertTrue(any("wide" in w for w in why if w.startswith("blur")))

    def test_a_fault_every_frame_shares_rejects_nothing(self):
        d = Path(tempfile.mkdtemp())
        files = [frame(d / f"L{i:02d}.fits", ecc=0.6, seed=i) for i in range(10)]   # all elongated alike: optics
        keep, why = grade.grade([grade.measure(p, 500.0) for p in files])
        self.assertEqual((len(keep), why), (10, []))

    def test_a_bad_night_keeps_everything_and_says_so(self):
        rows = [{"file": f"f{i}", "sky": 100, "stars": 100, "fwhm": 3.0, "ecc": 0.2, "guide": "bad" if i < 5 else "good"}
                for i in range(10)]
        keep, why = grade.grade(rows)
        self.assertEqual(len(keep), 10)
        self.assertIn("night was like that", why[0])


if __name__ == "__main__":
    unittest.main()
