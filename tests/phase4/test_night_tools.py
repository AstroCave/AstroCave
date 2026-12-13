"""Track stacks and the blind movers search as jobs: the job kinds, and a long night queues both."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401

from acave_api.transientjobs import ConfigError, TransientJobs


class Kinds(unittest.TestCase):
    def test_night_needed_and_summaries(self):
        with tempfile.TemporaryDirectory() as d:
            tj = TransientJobs(Path(d))
            with self.assertRaises(ConfigError):
                tj.create("blindmove", "M 33", "M 33")
            j = tj.create("blindmove", "M 33", "M 33", since="2026-11-01")
            t = tj.create("trackstack", "M 33", "M 33", since="2026-11-01")
            got = {}
            for _ in range(2):
                c = tj.claim("proc1", ["blindmove", "trackstack"])
                res = ({"movers": [{"x": 1}], "unknown": [], "recovered_blind": ["(32497) 2000 XF18"]} if c["kind"] == "blindmove"
                       else {"asteroids": [{"V_predicted": 16.5, "seen": True}, {"V_predicted": 18.7, "seen": True},
                                           {"V_predicted": 19.1, "seen": False}]})
                got[c["kind"]] = tj.finish(c["id"], token=c["token"], report_html="<h1>r</h1>", result=res)["summary"]
            self.assertEqual(got["blindmove"], {"movers": 1, "unknown": 0, "recovered": ["(32497) 2000 XF18"]})
            self.assertEqual(got["trackstack"]["seen"], 2)
            self.assertEqual(got["trackstack"]["faintest_seen"], 18.7)
            self.assertIsNone(tj.claim("proc1", ["search"]))


if __name__ == "__main__":
    unittest.main()
