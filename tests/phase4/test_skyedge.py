"""The sky's edge in one frame: trees and roofs from where the stars are missing, not from how many there are."""

from __future__ import annotations

import math
import unittest

import _path  # noqa: F401
import numpy as np
from acave_api.skyedge import block_medians, find_edge, find_silhouette, judge
from acave_api.stars import detect, measure

W, H = 1280, 960


def field(n, rng, density=None):
    """``n`` random stars, optionally thinned by ``density(x, y)`` (0..1)."""
    xs, ys = rng.uniform(0, W, n * 3), rng.uniform(0, H, n * 3)
    keep = rng.uniform(0, 1, len(xs)) < (density(xs, ys) if density else 1.0)
    return xs[keep][:n], ys[keep][:n]


class Edges(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_clear_sky(self):
        xs, ys = field(150, self.rng)
        self.assertEqual(find_edge(xs, ys, W, H)["kind"], "clear")

    def test_haze_is_not_a_tree(self):
        """A hazy night thins the stars everywhere: few stars, but no edge."""
        xs, ys = field(25, self.rng)
        self.assertEqual(find_edge(xs, ys, W, H)["kind"], "clear")

    def test_milky_way_gradient_is_not_a_tree(self):
        xs, ys = field(200, self.rng, lambda x, y: 0.3 + 0.7 * x / W)   # three times denser on one side
        self.assertEqual(find_edge(xs, ys, W, H)["kind"], "clear")

    def test_too_few_stars_is_dark(self):
        xs, ys = field(5, self.rng)
        self.assertEqual(find_edge(xs, ys, W, H)["kind"], "dark")

    def test_treeline_across_the_lower_part(self):
        # image y grows downwards: trees fill the bottom 40% (y > 576); the sky is up (-y, up_deg 270)
        xs, ys = field(200, self.rng)
        sky = ys < 0.6 * H
        r = find_edge(xs[sky], ys[sky], W, H)
        self.assertEqual(r["kind"], "edge", r)
        self.assertEqual(r["up_deg"], 270)
        self.assertAlmostEqual(r["offset_px"], -(0.6 * H - H / 2), delta=H / 16)   # 96 px below the centre
        self.assertAlmostEqual(r["empty_frac"], 0.4, delta=0.07)

    def test_a_tilted_roof_edge(self):
        # the camera turned 30 degrees: the edge runs at a slant, the sky towards up_deg 300
        a = math.radians(300)
        ux, uy = math.cos(a), math.sin(a)
        xs, ys = field(250, self.rng)
        s = (xs - W / 2) * ux + (ys - H / 2) * uy                  # distance towards the sky from the centre
        r = find_edge(xs[s > 150], ys[s > 150], W, H)
        self.assertEqual(r["kind"], "edge", r)
        self.assertLessEqual(abs(r["up_deg"] - 300), 10)
        self.assertAlmostEqual(r["offset_px"], 150, delta=H / 12)

    def test_hazy_and_behind_trees(self):
        xs, ys = field(60, self.rng)                               # a hazy frame, half behind trees
        sky = ys < 0.5 * H
        self.assertEqual(find_edge(xs[sky], ys[sky], W, H)["kind"], "edge")


def lit_frame(sky, tree, edge_frac, tilt=0.0, nstars=6, grad=0.15, seed=1):
    """A frame lit by twilight or the Moon: a sky gradient and vignetting, trees darker across the bottom."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = sky * (1 + grad * (xx / W - 0.5)) * (1 - 0.06 * (((xx - W / 2) / W * 2) ** 2 + ((yy - H / 2) / H * 2) ** 2))
    e = H * (1 - edge_frac) + math.tan(math.radians(tilt)) * (xx - W / 2)
    a = np.where(yy > e, tree * (1 + 0.05 * np.sin(xx / 37) * np.cos(yy / 29)), a)
    a = a + rng.normal(0, max(sky * 0.01, 5), a.shape)
    xs, ys = [], []
    for _ in range(nstars):
        x, y = rng.uniform(20, W - 20), rng.uniform(20, max(30, H * (1 - edge_frac) - 20))
        a += 4000 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4.5)
        xs.append(x), ys.append(y)
    return a.astype(np.float32), xs, ys


class Silhouette(unittest.TestCase):
    def test_twilight_trees_without_stars(self):
        img, xs, ys = lit_frame(8000, 5500, 0.4, nstars=0)
        r = judge(xs, ys, W, H, block_medians(img))
        self.assertEqual((r["kind"], r["source"], r["up_deg"]), ("edge", "silhouette", 270))
        self.assertAlmostEqual(r["offset_px"], -(0.6 * H - H / 2), delta=30)

    def test_moonlit_tilted_edge(self):
        img, xs, ys = lit_frame(3000, 2400, 0.7, tilt=20)
        r = judge(xs, ys, W, H, block_medians(img))
        self.assertEqual(r["source"], "silhouette")
        self.assertAlmostEqual(r["offset_px"], 0.3 * H - H / 2 + H * 0.4, delta=30)   # 192 px above the centre

    def test_a_brightness_gradient_is_not_a_tree(self):
        img, xs, ys = lit_frame(8000, 8000, 0.0, nstars=0, grad=0.5)
        self.assertIsNone(find_silhouette(block_medians(img), W, H))

    def test_trees_barely_darker_leave_it_to_the_stars(self):
        img, xs, ys = lit_frame(600, 590, 0.4)
        self.assertIsNone(find_silhouette(block_medians(img), W, H))

    def test_stars_on_the_dark_side_mean_it_is_not_a_tree(self):
        img, _, _ = lit_frame(3000, 2400, 0.4, nstars=0)
        rng = np.random.default_rng(3)
        xs, ys = rng.uniform(0, W, 60), rng.uniform(0, H, 60)          # stars everywhere: thin cloud, not trees
        self.assertNotEqual(judge(xs, ys, W, H, block_medians(img)).get("source"), "silhouette")


class Detect(unittest.TestCase):
    def test_positions_and_the_same_count_as_before(self):
        rng = np.random.default_rng(1)
        img = rng.normal(1000, 10, (300, 400)).astype(np.float32)
        yy, xx = np.mgrid[0:300, 0:400]
        stars = [(50.3, 60.7), (200.0, 150.2), (330.6, 250.4)]
        for x, y in stars:
            img += 3000 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.5 ** 2))
        found = detect(img)
        self.assertEqual(len(found), 3)
        for x, y in stars:
            self.assertTrue(any(abs(fx - x) < 0.5 and abs(fy - y) < 0.5 for fx, fy, _ in found))
        self.assertEqual(measure(img)["stars"], 3)


if __name__ == "__main__":
    unittest.main()


class DaylightTests(unittest.TestCase):
    def frame(self, top, bottom, split=0.5, noise=0.004, seed=1):
        rng = np.random.default_rng(seed)
        img = np.full((600, 900), top, np.float32)
        img[int(600 * split):, :] = bottom
        return np.clip(img + rng.normal(0, noise, img.shape), 0, 1).astype(np.float32)

    def test_trees_against_daylight_are_an_edge(self):
        from acave_api.skyedge import block_medians, judge_day
        img = self.frame(0.5, 0.06, split=0.6)          # sky above, trees below 60 % down
        r = judge_day(block_medians(img), 900, 600, 1 / 0.001, 450.0)
        self.assertEqual((r["kind"], r["source"]), ("edge", "silhouette"))

    def test_a_step_in_the_dark_is_not_the_skyline(self):
        """Frames black on both sides (shade, a wall) are not edges by day."""
        from acave_api.skyedge import block_medians, judge_day
        img = self.frame(0.012, 0.002, split=0.5, noise=0.0003)
        r = judge_day(block_medians(img), 900, 600, 1 / 0.001, 450.0)
        self.assertEqual(r["kind"], "dark")

    def test_bright_sky_through_bare_branches_is_not_open_sky(self):
        """Frames through leafless trees can be bright enough to pass for sky (horizon 0 under a tree)."""
        from acave_api.skyedge import block_medians, judge_day
        img = self.frame(0.45, 0.45)
        for i in range(0, 900, 37):                     # a mesh of dark branches across the whole frame
            img[:, i:i + 9] *= 0.25
        for j in range(0, 600, 29):
            img[j:j + 7, :] *= 0.3
        r = judge_day(block_medians(img), 900, 600, 1 / 0.001, 450.0, fine=block_medians(img, 64))
        self.assertEqual(r["kind"], "dark")
        self.assertGreater(r["roughness"], 0.05)

    def test_open_sky_or_all_trees(self):
        from acave_api.skyedge import block_medians, judge_day
        sky, trees = self.frame(0.45, 0.45), self.frame(0.05, 0.05)
        self.assertEqual(judge_day(block_medians(sky), 900, 600, 1 / 0.001, 450.0)["kind"], "clear")
        self.assertEqual(judge_day(block_medians(trees), 900, 600, 1 / 0.001, 450.0)["kind"], "dark")
        self.assertEqual(judge_day(block_medians(sky), 900, 600, 1 / 0.001, None)["kind"], "clear")   # no reference yet
