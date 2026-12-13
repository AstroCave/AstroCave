"""The plan is lengthened or shortened by the forecast, as a proposal applied on a person's word."""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api import planweather as pw

NOW = datetime(2026, 12, 2, 6, 40, tzinfo=timezone.utc)   # 1:40 am EST


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%MZ")


def rows(cloud_by_hour, models=4):
    """cloud_by_hour: {hours after 06:00: pct}; every model says the same value."""
    out = []
    for h in range(0, 8):
        c = cloud_by_hour.get(h, 5)
        out.append({"utc": iso(NOW.replace(minute=0) + timedelta(hours=h)), "cloud_cover": c,
                    "cloud_models": {f"M{i}": c for i in range(models)}})
    return out


DAWN = NOW.replace(hour=10, minute=44)


class Decide(unittest.TestCase):
    def test_cloud_before_the_end_shortens_to_the_cloud_time(self):
        d = pw.decide(NOW, DAWN, DAWN, DAWN, rows({2: 90, 3: 95, 4: 95}), [])
        self.assertEqual(d["kind"], "shorten")
        self.assertEqual(d["new_end_utc"], "2026-12-02T08:00:00Z")
        self.assertGreaterEqual(d["confidence"], 0.7)

    def test_one_cloudy_hour_between_clear_ones_does_not_end_the_night(self):
        self.assertNotEqual(pw.decide(NOW, DAWN, DAWN, DAWN, rows({2: 90}), [])["kind"], "shorten")

    def test_models_that_disagree_change_nothing(self):
        r = rows({2: 90, 3: 90, 4: 90})
        for x in r[2:5]:
            x["cloud_models"] = {"GFS": 90, "ECMWF": 10, "GEM": 90, "ICON": 10}
        self.assertNotEqual(pw.decide(NOW, DAWN, DAWN, DAWN, r, [])["kind"], "shorten")

    def test_a_sky_camera_alone_never_shortens(self):
        sky = pw.sky_warnings([{"utc": iso(NOW), "author": "Guardian", "text": "Cloud arriving from the S in ~18 min"}], NOW)
        self.assertEqual(len(sky), 1)
        d = pw.decide(NOW, DAWN, DAWN, DAWN, rows({}), sky)
        self.assertEqual(d["kind"], "none")
        self.assertIn("one source", d["why"])

    def test_unknown_sky_is_never_a_warning(self):
        self.assertEqual(pw.sky_warnings([{"utc": iso(NOW), "author": "sky", "text": "Sky Unknown: cloud arriving in ~5 min?"}], NOW), [])

    def test_camera_and_forecast_agree_the_earlier_time_wins(self):
        sky = pw.sky_warnings([{"utc": iso(NOW), "author": "Guardian", "text": "Cloud arriving from the S in ~60 min"}], NOW)
        d = pw.decide(NOW, DAWN, DAWN, DAWN, rows({2: 90, 3: 95}), sky)
        self.assertEqual(d["kind"], "shorten")
        self.assertEqual(d["new_end_utc"], "2026-12-02T07:40:00Z")
        self.assertTrue(any("sky camera" in e["source"] for e in d["evidence"]))

    def test_clear_past_the_projection_extends_30_minutes_at_a_time(self):   # projection 09:09Z, dawn 10:44Z
        """30 minutes more at a time, the sky looked at before each step."""
        d = pw.decide(NOW, DAWN, NOW.replace(hour=9, minute=9), DAWN, rows({}), [])
        self.assertEqual(d["kind"], "extend")
        self.assertEqual(d["new_end_utc"], "2026-12-02T09:39:00Z")
        self.assertEqual(d["clear_until_utc"], "2026-12-02T10:44:00Z")
        self.assertEqual(d["fill_from_utc"], "2026-12-02T09:09:00Z")

    def test_clear_until_cloud_extends_only_to_the_cloud(self):
        d = pw.decide(NOW, NOW.replace(hour=9, minute=35), NOW.replace(hour=9, minute=35), DAWN, rows({4: 90, 5: 90}), [])
        self.assertEqual(d["kind"], "extend")
        self.assertEqual(d["new_end_utc"], "2026-12-02T10:00:00Z", "the cloud comes before the 30-minute step")

    def test_a_bad_sky_check_holds_the_extension(self):
        d = pw.decide(NOW, DAWN, NOW.replace(hour=9, minute=9), DAWN, rows({}), [], "rain at the station")
        self.assertEqual(d["kind"], "none")
        self.assertIn("rain at the station", d["why"])

    def test_a_plan_running_to_dawn_needs_nothing(self):
        self.assertEqual(pw.decide(NOW, DAWN, DAWN, DAWN, rows({}), [])["kind"], "none")


class FakeSeq:
    def __init__(self, end, proj_end):
        self.state, self.end, self.proj_end, self.edits = "running", end, proj_end, []

    def status(self):
        return {"state": self.state, "plan": {"options": {"end_utc": self.end}, "targets": [
                    {"name": "M 33", "enabled": True, "rows": [{"count": 10, "done": 4}]}]},
                "projection": {"end_utc": self.proj_end, "targets": [
                    {"name": "M 33", "state": "now", "start_utc": "2026-12-02T06:30:00Z", "end_utc": self.proj_end}]}}

    def edit(self, ops, dry_run=False):
        if not dry_run:
            self.edits.append(ops)
        end = next((o["end_utc"] for o in ops if o["op"] == "end"), self.end)
        adds = sum(o["op"] == "add" for o in ops)
        pe = end if adds else min(end, self.proj_end)
        return {"projection": {"end_utc": pe}}


class Service(unittest.TestCase):
    def make(self, seq, cloud=None):
        self.notes, self.journal = [], []
        d = tempfile.mkdtemp()
        return pw.PlanWeather(Path(d), seq, lambda: rows(cloud or {}), lambda: [], lambda now: DAWN,
                              lambda a, b: [{"name": "M 106", "rows": []}, {"name": "M 33", "rows": []}],
                              notify=lambda t, x: self.notes.append(x), journal_add=lambda a, x: self.journal.append(x),
                              clock=lambda: NOW)

    def test_extend_is_proposed_then_applied_only_on_the_word(self):
        seq = FakeSeq("2026-12-02T10:44:00Z", "2026-12-02T09:09:00Z")
        s = self.make(seq)
        st = s.check()
        p = st["proposal"]
        self.assertEqual(p["kind"], "extend")
        self.assertEqual(p["added"], ["M 106"])          # M 33 still has frames in the plan
        self.assertEqual(seq.edits, [])                  # nothing changed yet
        self.assertTrue(self.notes and "PROPOSAL" in self.journal[0])
        s.apply(p["id"], "you")
        self.assertEqual(len(seq.edits), 1)
        self.assertTrue(any("APPLIED" in j for j in self.journal))
        with self.assertRaises(ValueError):
            s.apply(p["id"])

    def test_shorten_lists_what_is_cut(self):
        seq = FakeSeq("2026-12-02T10:44:00Z", "2026-12-02T10:44:00Z")
        p = self.make(seq, {2: 90, 3: 95, 4: 95}).check()["proposal"]
        self.assertEqual(p["kind"], "shorten")
        self.assertEqual(p["ops"], [{"op": "end", "end_utc": "2026-12-02T08:00:00Z"}])
        self.assertIn("M 33 (cut short)", p["cut"])

    def test_the_same_proposal_is_not_sent_twice(self):
        seq = FakeSeq("2026-12-02T10:44:00Z", "2026-12-02T10:44:00Z")
        s = self.make(seq, {2: 90, 3: 95, 4: 95})
        s.check(); s.check()
        self.assertEqual(len(self.notes), 1)

    def test_automatic_when_the_user_turned_it_on(self):
        seq = FakeSeq("2026-12-02T10:44:00Z", "2026-12-02T10:44:00Z")
        s = self.make(seq, {2: 90, 3: 95, 4: 95})
        s.set_auto(True)
        s.check()
        self.assertEqual(len(seq.edits), 1)

    def test_no_plan_no_check(self):
        seq = FakeSeq("2026-12-02T10:44:00Z", "2026-12-02T09:00:00Z")
        seq.state = "idle"
        self.assertIsNone(self.make(seq).check()["proposal"])


if __name__ == "__main__":
    unittest.main()
