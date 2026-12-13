"""acave_tess: the TESS search the processing computer runs for a "tess" job.

The pieces the rig relies on run everywhere (stdlib only); the synthetic end-to-end search needs numpy, scipy and
astropy and is skipped without them (the rig's own Python has none of them: acave_tess never runs there).
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from _path import PHASE4
from acave_tess import job


class Pieces(unittest.TestCase):
    def test_every_line_starts_with_the_time(self):
        buf = io.StringIO()
        out = job.Stamped(buf)
        out.write("[1/2] M101 S48: 3 candidates\n\nshortlist: 1")
        out.write(" candidate\n")
        lines = buf.getvalue().split("\n")
        self.assertRegex(lines[0], r"^\d\d:\d\d:\d\d \[1/2\] M101")
        self.assertEqual(lines[1], "")
        self.assertRegex(lines[2], r"^\d\d:\d\d:\d\d shortlist: 1 candidate$")

    def test_plots_go_inside_the_page(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "plots").mkdir()
            (Path(d) / "plots" / "001_M101_S48.png").write_bytes(b"\x89PNG fake")
            page = job.inline_plots('<img src="plots/001_M101_S48.png"><img src="plots/gone.png">', Path(d))
        self.assertIn('src="data:image/png;base64,iVBORyBmYWtl"', page)
        self.assertIn('src="plots/gone.png"', page, "a missing plot is left as it was")

    def test_model_search_order(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "vetter.joblib"
            self.assertNotEqual(job.find_model(str(m)), str(m), "a model that is not there is not used")
            m.write_bytes(b"x")
            self.assertEqual(job.find_model(str(m)), str(m))

    def test_the_summary_says_what_was_missing(self):
        s = {"field": "M 101", "ra": 210.8, "dec": 54.35, "sectors": [48], "candidates": 4, "shortlisted": 1,
             "reviewed": 1, "model": False, "tns": False, "errors": ["sector 75: too few frames"]}
        b = job.summary_block(s)
        self.assertIn("No vetting model", b)
        self.assertIn("TNS was not asked", b)
        self.assertIn("sector 75: too few frames", b)


class Service(unittest.TestCase):
    def test_asks_for_tess_jobs_only_when_it_can_run_them(self):
        from acave_transients import service
        why = service.tess_ready()
        self.assertEqual("tess" in service.kinds(), not why, why)
        self.assertEqual(service.kinds()[:2], ["follow", "search"])


HAVE_SCIENCE = all(importlib.util.find_spec(m) for m in ("numpy", "scipy", "astropy"))


@unittest.skipUnless(HAVE_SCIENCE, "numpy, scipy and astropy (the processing computer's Python)")
class Synthetic(unittest.TestCase):
    def test_finds_the_supernova_and_the_flare(self):
        p = subprocess.run([sys.executable, "-m", "acave_tess.selftest"], cwd=str(PHASE4), capture_output=True,
                           text=True, timeout=600)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("ALL SYNTHETIC TESTS PASSED", p.stdout)


if __name__ == "__main__":
    unittest.main()
