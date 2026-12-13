"""Every object and plan row is Image, Transient or Both; the flag routes its frames."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.objectflags import ObjectFlags, pictured, searched
from acave_api.sequence import PURPOSES, plan_from_dict
from acave_api.trsurvey import Survey
from acave_devices.errors import ConfigError

try:
    from fastapi.testclient import TestClient
except ImportError:  # optional off-device
    TestClient = None


class FlagStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_first_start_survey_targets_are_transient_and_m31_both(self):
        f = ObjectFlags(self.tmp, lambda: ["M 31", "M 81", "NGC 891"])
        self.assertEqual(f.get("M 31"), "Both")      # seeded as Both
        self.assertEqual(f.get("M 81"), "Transient")
        self.assertEqual(f.get("NGC 891"), "Transient")
        self.assertEqual(f.get("IC 1805"), "")       # everything else is the owner's to set
        again = ObjectFlags(self.tmp, lambda: ["M 101"])   # seeded once: a second start reads the file
        self.assertEqual(again.get("M 101"), "")
        self.assertEqual(again.get("M 31"), "Both")

    def test_set_promote_and_clear(self):
        f = ObjectFlags(self.tmp, [])
        f.set("M 101", "Transient")
        f.set("M 101", "Both")                       # promoted: its next plan's frames are stacked too
        self.assertEqual(ObjectFlags(self.tmp).get("M 101"), "Both")
        f.set("M 101", "")
        self.assertEqual(f.get("M 101"), "")
        with self.assertRaises(ConfigError):
            f.set("M 101", "Calibration")
        with self.assertRaises(ConfigError):
            f.set("", "Image")

    def test_a_rows_own_choice_wins_over_the_object(self):
        f = ObjectFlags(self.tmp, ["M 81"])
        self.assertEqual(f.flag_for("M 81"), "Transient")
        self.assertEqual(f.flag_for("M 81", "Both"), "Both")
        self.assertEqual(f.flag_for("M 81", "Check"), "Transient")   # not an Image/Transient/Both choice

    def test_routing_rules(self):
        self.assertTrue(searched("Transient") and searched("Both"))
        self.assertFalse(searched("Image") or searched(""))
        self.assertTrue(pictured("Image") and pictured("Both") and pictured(""))
        self.assertFalse(pictured("Transient"))       # only Transient stays out of the picture pool

    def test_an_unreadable_file_is_left_alone(self):
        (self.tmp / "object-flags.json").write_text("{not json")
        f = ObjectFlags(self.tmp, ["M 81"])
        self.assertEqual(f.get("M 81"), "")
        self.assertEqual((self.tmp / "object-flags.json").read_text(), "{not json")


class PlanPurposeTests(unittest.TestCase):
    def test_both_is_a_purpose(self):
        self.assertIn("Both", PURPOSES)
        plan = plan_from_dict({"name": "x", "targets": [{"name": "M 31", "purpose": "Both", "rows": []}], "options": {}})
        from acave_api.sequence import check
        check(plan)

    def test_a_row_without_a_purpose_takes_the_objects_flag(self):
        from acave_api.sequence import SequenceService
        seq = SequenceService.__new__(SequenceService)
        seq.object_purpose = {"M 31": "Both", "M 81": "Transient"}.get
        plan = plan_from_dict({"name": "x", "targets": [{"name": "M 31", "rows": []}, {"name": "M 81", "purpose": "Image", "rows": []},
                                                        {"name": "IC 1805", "rows": []}], "options": {}})
        seq._fill_purposes(plan.targets)   # noqa: SLF001
        self.assertEqual([t.purpose for t in plan.targets], ["Both", "Image", ""])


class SurveyGrowsTests(unittest.TestCase):
    def test_a_flagged_object_joins_the_survey_list_once(self):
        s = Survey(Path(tempfile.mkdtemp()), lambda: (45.0, -70.0))
        n = len(s.targets)
        self.assertTrue(s.ensure("NGC 7331", 22.62, 34.42))
        self.assertFalse(s.ensure("NGC 7331", 22.62, 34.42))
        self.assertFalse(s.ensure("no position", None, None))
        self.assertEqual(len(s.targets), n + 1)
        t = next(t for t in s.targets if t.name == "NGC 7331")
        self.assertTrue(t.enabled)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class RoutingThroughTheAppTests(unittest.TestCase):
    def setUp(self):
        from helpers import MountFixture
        from acave_api.app import create_app
        self.f = MountFixture()
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.client = TestClient(self.app)
        self.client.post("/api/processing/settings", json={"auto": True, "min_frames": 1})

    def tearDown(self):
        self.f.close()

    def test_flags_through_the_api(self):
        r = self.client.post("/api/objects/flags", json={"name": "M 101", "flag": "Both"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.client.get("/api/objects/flags").json()["objects"]["M 101"], "Both")
        self.assertEqual(self.client.post("/api/objects/flags", json={"name": "M 101", "flag": "Nope"}).status_code, 400)

    def test_transient_is_searched_not_stacked_image_stacked_both_both(self):
        for name, flag in (("NGC 7331", "Transient"), ("IC 1805", "Image"), ("M 101", "Both")):
            self.client.post("/api/objects/flags", json={"name": name, "flag": flag})
        seq = self.app.state.services["sequence"]
        imaged = {n: {"frames": 12, "ra_hours": ra, "dec_deg": dec, "since_utc": "2026-12-02T23:00:00Z", "purpose": ""}
                  for n, ra, dec in (("NGC 7331", 22.62, 34.42), ("IC 1805", 2.55, 61.45), ("M 101", 14.05, 54.35))}
        seq.on_finished(imaged)
        procs = {j["target"] for j in self.client.get("/api/processing").json().get("jobs", [])}
        self.assertIn("IC 1805", procs)
        self.assertIn("M 101", procs)
        self.assertNotIn("NGC 7331", procs)      # only Transient: not the picture pool
        survey = {t["name"] for t in self.client.get("/api/transients/survey").json()["targets"]}
        self.assertIn("NGC 7331", survey)        # the transient list grows
        self.assertIn("M 101", survey)
        self.assertNotIn("IC 1805", survey)      # Image only: not searched
        searches = {j["frames_target"] for j in self.client.get("/api/transients/jobs").json().get("jobs", [])
                    if j.get("kind") == "search"}
        self.assertTrue({"NGC 7331", "M 101"} <= searches, searches)

    def test_a_rows_own_both_sends_a_survey_target_to_processing_too(self):
        seq = self.app.state.services["sequence"]
        seq.on_finished({"M 81": {"frames": 12, "ra_hours": 9.93, "dec_deg": 69.07, "since_utc": "x", "purpose": "Both"}})
        procs = {j["target"] for j in self.client.get("/api/processing").json().get("jobs", [])}
        self.assertIn("M 81", procs)


if __name__ == "__main__":
    unittest.main()
