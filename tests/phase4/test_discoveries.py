"""Discoveries: repeated finds filed apart from the reports, a Follow queued for each, status kept."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.discoveries import Discoveries

TW = {"ra": 24.154051, "dec": 32.011015, "nights": ["2026-11-16", "2026-12-04"], "identified": True,
      "known": [{"catalogue": "VSX", "name": "TW Tri", "type": "UGZ", "max": "13.0", "min": "17.2",
                 "gcvs": {"references": ["N.E.Kurochkin, Astron Tsirk N1023, 1978."]}}],
      "spots": [{"change_mag": 14.0}, {"change_mag": 14.8}]}
LPV = {"ra": 22.71606, "dec": 31.647551, "nights": ["2026-12-01", "2026-12-04"], "identified": True,
       "known": [{"catalogue": "VSX", "name": "AM Psc", "type": "M", "max": "11", "min": "15"}], "spots": []}
NEW = {"ra": 23.5, "dec": 30.5, "nights": ["2026-11-19", "2026-12-04"], "identified": False, "known": [],
       "spots": [{"change_mag": 16.2}]}
ONCE = {"ra": 23.6, "dec": 30.6, "nights": ["2026-12-04"], "identified": False, "known": [], "spots": []}


class Filing(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        root = Path(self.d.name)
        self.jobs = root / "jobs"
        (self.jobs / "s1").mkdir(parents=True)
        (self.jobs / "s1" / "report.html").write_text("<html>search</html>")
        (self.jobs / "s1" / "blink.html").write_text("<html>blink</html>")
        self.queued, self.alarms = [], []
        self.disc = Discoveries(root / "data", self.jobs, queue=lambda *a: self.queued.append(a),
                                clock=lambda: 1796467905.0, alarm=self.alarms.append)

    def search(self):
        return self.disc.on_job({"id": "s1", "kind": "search", "frames_target": "M 33"},
                                {"sources": [TW, LPV, NEW, ONCE]})

    def test_repeated_finds_are_filed_and_followed(self):
        made = self.search()
        self.assertEqual(sorted(e["status"] for e in made), ["known variable caught", "new candidate"])
        names = {e["name"] for e in made}
        self.assertIn("TW Tri", names, "named from the catalogue")
        self.assertNotIn("AM Psc", names, "a slow long-period variable is not a discovery")
        self.assertEqual(len(made), 2, "one night only is not filed")
        self.assertEqual(sorted(q[2] for q in self.queued)[1], "TW Tri")
        self.assertTrue(all(q[0] == "follow" and q[1] == "M 33" for q in self.queued))
        self.assertEqual(len(self.alarms), 2)
        tw = next(e for e in self.disc.list() if e["name"] == "TW Tri")
        self.assertIn("search-s1.html", tw["files"]); self.assertIn("blink-s1.html", tw["files"])
        self.assertEqual(tw["catalogue"]["gcvs"]["references"][0][:13], "N.E.Kurochkin")
        self.assertTrue(tw["folder"].startswith("2026-12-05 TW Tri (M 33)"))

    def test_the_same_object_again_is_not_a_second_entry_or_a_second_follow(self):
        self.search(); self.queued.clear()
        self.assertEqual(self.search(), [])
        self.assertEqual(self.queued, [])
        self.assertEqual(len(self.disc.list()), 2)

    def test_a_follow_at_the_position_is_filed_in(self):
        self.search()
        (self.jobs / "f1").mkdir()
        (self.jobs / "f1" / "report.html").write_text("follow")
        (self.jobs / "f1" / "aavso.txt").write_text("#TYPE=EXTENDED")
        self.disc.on_job({"id": "f1", "kind": "follow", "ra_deg": 24.15419, "dec_deg": 32.01112},
                         {"filter_code": "TG", "rows": [{"reportable": True, "detected": True, "mag": 14.03},
                                                        {"reportable": True, "detected": True, "mag": 16.19}]})
        tw = next(e for e in self.disc.list() if e["name"] == "TW Tri")
        self.assertIn("aavso-f1.txt", tw["files"])
        f = [j for j in tw["jobs"] if j["id"] == "f1"][0]
        self.assertEqual((f["filter"], f["brightest"], f["faintest"]), ("TG", 14.03, 16.19))

    def test_status_needs_a_reason_and_keeps_history(self):
        self.search()
        eid = next(e["id"] for e in self.disc.list() if e["status"] == "new candidate")
        with self.assertRaises(ValueError):
            self.disc.set_status(eid, "ruled out", "", "you")
        with self.assertRaises(ValueError):
            self.disc.set_status(eid, "deleted", "x", "you")
        e = self.disc.set_status(eid, "ruled out", "a satellite glint, both nights", "you")
        self.assertEqual([h["status"] for h in e["history"]], ["new candidate", "ruled out"])
        d, saved = self.disc.get(eid)
        self.assertEqual(json.loads((d / "entry.json").read_text())["status"], "ruled out")
        self.assertTrue(d.exists(), "ruled out is kept with its evidence")


if __name__ == "__main__":
    unittest.main()
