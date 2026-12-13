"""The area every frame covers (two nights turned 56 deg apart left lines at the edges of the stack)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "processing" / "acave_processing" / "pipeline"))
import common_area  # noqa: E402


def frame(h, w, angle_deg=0.0, shift=(0, 0)):
    """A registered frame: 1 inside a rectangle turned by angle about the centre, 0 outside."""
    yy, xx = np.mgrid[:h, :w].astype(float)
    cy, cx = h / 2 + shift[0], w / 2 + shift[1]
    t = np.radians(angle_deg)
    u = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
    v = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
    return ((np.abs(u) < w / 2) & (np.abs(v) < h / 2)).astype(np.float32)[None].repeat(3, 0)


class CommonAreaTests(unittest.TestCase):
    def test_largest_rectangle(self):
        m = np.zeros((10, 10), bool); m[2:7, 1:9] = True; m[0:10, 4:6] = True
        self.assertEqual(common_area.largest_rectangle(m), (2, 1, 7, 9))
        self.assertIsNone(common_area.largest_rectangle(np.zeros((4, 4), bool)))

    def test_one_framing_keeps_the_usual_trim(self):
        self.assertIsNone(common_area.crop_rect(common_area.covered_mask([frame(100, 150), frame(100, 150, shift=(1, 1))])))

    def test_two_nights_turned_56_degrees_crop_to_the_shared_part(self):
        f = [frame(200, 300), frame(200, 300, 56.0)]
        r = common_area.crop_rect(common_area.covered_mask(f))
        self.assertIsNotNone(r)
        self.assertLess(r["w"] * r["h"], 0.7)
        h, w = 200, 300   # every pixel of the crop is covered by both nights
        y0, y1 = int((r["cy"] - r["h"] / 2) * h), int((r["cy"] + r["h"] / 2) * h)
        x0, x1 = int((r["cx"] - r["w"] / 2) * w), int((r["cx"] + r["w"] / 2) * w)
        self.assertTrue(common_area.covered_mask(f)[y0:y1, x0:x1].all())


if __name__ == "__main__":
    unittest.main()
