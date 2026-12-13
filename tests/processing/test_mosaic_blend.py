"""The mosaic blend: two panels whose skies differ by a SLOPE along the join (panels from different
nights, each with its own gradient model) come out without a step at the join; panels that already match are left
as they were."""
from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PIPE = HERE.parents[2] / "processing" / "acave_processing" / "pipeline"
sys.path.insert(0, str(PIPE))
from xisf_read import read  # noqa: E402

H, W, PH = 900, 1400, 520   # canvas, and each panel's height: rows 0-519 and 380-899, an overlap of 140 rows
SKY, NOISE = 0.02, 0.0015


def write_xisf(path, img):
    img = np.ascontiguousarray(img, dtype=np.float32)
    c, h, w = img.shape
    pos = 4096
    hd = (f'<?xml version="1.0" encoding="UTF-8"?><xisf version="1.0" xmlns="http://www.pixinsight.com/xisf">'
          f'<Image geometry="{w}:{h}:{c}" sampleFormat="Float32" bounds="0:1" colorSpace="RGB" '
          f'location="attachment:{pos}:{img.nbytes}"></Image></xisf>').encode()
    with open(path, "wb") as f:
        f.write(b"XISF0100" + struct.pack("<II", len(hd), 0) + hd + b"\0" * (pos - 16 - len(hd)) + img.tobytes())


def sky(seed, seeing=1.0):
    """The same sky for both panels (stars included), each panel with its own noise. seeing: the stars' width (sigma,
    px); each star's total light is the same whatever the seeing, as on the sky."""
    r = np.random.default_rng(1)
    base = np.full((H, W), SKY, np.float32)
    ys, xs = r.integers(8, H - 8, 1500), r.integers(8, W - 8, 1500)
    yy, xx = np.mgrid[-7:8, -7:8]
    for y, x, b in zip(ys, xs, r.uniform(0.05, 0.6, 1500)):
        base[y - 7:y + 8, x - 7:x + 8] += b * np.exp(-(yy ** 2 + xx ** 2) / (2.0 * seeing ** 2)) / seeing ** 2
    return base + np.random.default_rng(seed).normal(0, NOISE, (H, W)).astype(np.float32)


def panels(tilt, seeing=1.0, cloud=0.0):
    top = np.zeros((3, H, W), np.float32); bot = np.zeros((3, H, W), np.float32)
    a, b = sky(2), sky(3, seeing)
    if cloud:   # nebula in the upper panel only, across part of the join (as through a different filter)
        yy, xx = np.mgrid[0:H, 0:W]
        a = a + (cloud * np.exp(-(((yy - 450) / 60.0) ** 2 + ((xx - 500) / 90.0) ** 2))).astype(np.float32)
    # the lower panel: the same sky, plus a slope from left to right along the join (none when tilt is 0)
    ramp = (np.linspace(-1, 1, W, dtype=np.float32) * tilt)[None, :]
    for c in range(3):
        top[c, :PH] = a[:PH]
        bot[c, H - PH:] = (b + ramp)[H - PH:]
    return top, bot


def step_at_join(img):
    """The largest difference in sky level across the join: per 100 px column band, the median of the rows just
    above the middle of the overlap against the rows just below it, in units of the noise."""
    g = img[1]
    mid = (PH + H - PH) // 2 - 0   # the middle of the overlap in the output (not cropped: both panels span the width)
    out = []
    for x in range(0, g.shape[1] - 100, 100):
        above = np.median(g[mid - 120:mid - 70, x:x + 100]); below = np.median(g[mid + 70:mid + 120, x:x + 100])
        out.append(abs(above - below))
    return max(out) / NOISE


class BlendTests(unittest.TestCase):
    def blend(self, tilt, seeing=1.0, cloud=0.0, sky="off"):
        d = Path(tempfile.mkdtemp())
        top, bot = panels(tilt, seeing, cloud)
        write_xisf(d / "panel_1-1_ra.xisf", top); write_xisf(d / "panel_2-1_ra.xisf", bot)
        r = subprocess.run([sys.executable, str(PIPE / "mosaic_blend.py"), str(d / "out.xisf"), str(d / "panel_1-1_ra.xisf"),
                            str(d / "panel_2-1_ra.xisf"), "--feather", "60", "--sky", sky],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return np.asarray(read(d / "out.xisf")), r.stdout

    def test_a_slope_along_the_join_leaves_no_seam_with_the_sky_plane(self):
        img, log = self.blend(tilt=0.004, sky="plane")   # +-2.7 x the noise from one end of the join to the other
        self.assertEqual(img.shape, (3, H, W))
        self.assertIn("x sky noise", log)
        self.assertLess(step_at_join(img), 0.25, log)

    def test_matching_panels_are_left_alone(self):
        img, log = self.blend(tilt=0.0)
        self.assertLess(step_at_join(img), 0.25, log)
        self.assertAlmostEqual(float(np.median(img[1])), SKY, delta=NOISE / 5)

    def test_softer_stars_do_not_change_the_scale(self):
        """The lower panel in worse seeing (stars 1.8x wider, peaks 3x lower, the same light): matched by the
        stars' light its scale stays ~1, so its sky and nebula are not brightened (by peaks the old blend made it 1.62)."""
        img, log = self.blend(tilt=0.0, seeing=1.8)
        line = next(l for l in log.splitlines() if "panel_2-1" in l)
        scale = float(line.split("[(")[1].split(",")[0])
        self.assertAlmostEqual(scale, 1.0, delta=0.05, msg=log)
        self.assertLess(step_at_join(img), 0.25, log)

    def test_nebula_in_one_panel_is_not_carried_into_the_other(self):
        """Nebula across the join in the upper panel only (a filter difference): the lower panel away from the
        join keeps its own sky (the first block-by-block surface ran such differences down the panel as bands),
        with the sky plane as well as without."""
        for sky in ("off", "plane"):
            img, log = self.blend(tilt=0.0, cloud=0.01, sky=sky)   # ~7 x the noise at its peak
            far = img[1, 700:880]
            cols = np.array([np.median(far[:, x:x + 100]) for x in range(0, W - 100, 100)])
            self.assertLess(float(cols.max() - cols.min()) / NOISE, 0.3, log)
            self.assertAlmostEqual(float(np.median(far)), SKY, delta=NOISE / 4)


if __name__ == "__main__":
    unittest.main()
