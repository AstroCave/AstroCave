"""Mosaic checks before stacking: one camera angle per panel, and even depth across panels."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PIPE = Path(__file__).resolve().parents[2] / "processing" / "acave_processing" / "pipeline"
sys.path.insert(0, str(PIPE))
from angle_groups import angle_diff, one_angle  # noqa: E402
from coverage import depth_check, panel_depth  # noqa: E402


class AngleGroups(unittest.TestCase):
    def test_a_flip_is_the_same_angle(self):
        self.assertAlmostEqual(angle_diff(181.0, 2.0), 1.0)
        self.assertAlmostEqual(angle_diff(181.0, 92.0), 89.0)

    def test_the_largest_angle_group_is_stacked(self):
        # IC 1805 1-1: 31 frames at one angle, 24 a quarter turn off
        lights = [f"a{i}" for i in range(31)] + [f"b{i}" for i in range(24)]
        ang = {**{f"a{i}": 181.0 for i in range(31)}, **{f"b{i}": 92.0 for i in range(24)}}
        keep, note = one_angle(lights, ang.get)
        self.assertEqual(keep, lights[:31])
        self.assertIn("leaving out 24", note)

    def test_frames_without_an_angle_are_kept_with_a_note(self):
        keep, note = one_angle(["x", "y", "z"], {"x": 10.0}.get)
        self.assertEqual(keep, ["x", "y", "z"])
        self.assertIn("2 of 3", note)


class EvenDepth(unittest.TestCase):
    def test_even_panels_pass(self):
        self.assertEqual(depth_check({"1-1": 3600, "1-2": 3300, "2-1": 3000}), [])

    def test_the_approved_baseline_passes(self):
        # IC 1805: 31, 20, 20, 18 frames of 300 s, approved with no join showing
        self.assertEqual(depth_check({"1-1": 31 * 300, "1-2": 20 * 300, "2-1": 20 * 300, "2-2": 18 * 300}), [])

    def test_a_thin_panel_is_named(self):
        w = depth_check({"1-1": 55 * 120, "1-2": 20 * 120, "2-1": 54 * 120})
        self.assertEqual(len(w), 1)
        self.assertIn("1-2 has 40 min against 110 min in 1-1", w[0])
        self.assertIn("66 % noisier", w[0])

    def test_an_empty_panel_is_a_hole(self):
        self.assertTrue(any("hole" in x for x in depth_check({"1-1": 600, "1-2": 0})))

    def test_depth_fills_a_missing_exposure_with_the_median(self):
        exp = {"a": 120, "b": 120, "c": None, "d": 300}
        self.assertEqual(panel_depth(list(exp), exp.get), 120 + 120 + 120 + 300)


if __name__ == "__main__":
    unittest.main()
