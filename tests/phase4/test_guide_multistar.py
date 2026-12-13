"""PHD2's multi-star list read from its debug log, for the guide view's circles."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.guide import MultiStarLog, parse_multistar

LOG = """21:55:43.275 00.000 1 AutoFind returns star at [966, 346] 33.4 Mass 276710 SNR 120.4
21:55:43.277 00.001 1 MultiStar: List (3): {966.30, 345.56}(120.4), {542.49, 321.57}(113.3), {1023.61, 347.60}(90.0)
22:05:19.062 00.000 1 single-star, 2 included, MultiStar: {-0.11, -0.21}, one-star: {0.21, -0.04}
22:05:21.570 00.000 1 refined, 2 included, MultiStar: {-0.38, -0.31}, one-star: {-0.23, -0.12}
"""


class MultiStarTests(unittest.TestCase):
    def test_list_and_last_use(self):
        ms = parse_multistar(LOG)
        self.assertEqual(ms["stars"][0], [966.3, 345.56, 120.4])
        self.assertEqual(len(ms["stars"]), 3)
        self.assertEqual((ms["used"], ms["included"]), ("multi", 2))

    def test_main_star_only(self):
        ms = parse_multistar(LOG.replace("refined, 2", "single-star, 2"))
        self.assertEqual(ms["used"], "single")

    def test_no_list_no_circles(self):
        self.assertIsNone(parse_multistar("22:05 refined, 8 included, MultiStar: {0, 0}\n"))

    def test_newest_debug_log(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "PHD2_DebugLog_2026-11-22_090000.txt").write_text("nothing\n")
            (Path(d) / "PHD2_DebugLog_2026-11-23_092716.txt").write_text(LOG)
            self.assertEqual(len(MultiStarLog(Path(d)).read()["stars"]), 3)
            self.assertIsNone(MultiStarLog(Path(d) / "missing").get())


if __name__ == "__main__":
    unittest.main()
