"""The processing hand-off queue: the rig queues, the processing computer claims, reports and finishes."""
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.processing import STALE_S, ProcessingQueue, preset_for
from acave_devices.errors import ConfigError


class Clock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp()); self.c = Clock(); self.q = ProcessingQueue(self.d, self.c)

    def test_presets_from_the_catalogue_type(self):
        self.assertEqual(preset_for("galaxy"), "galaxy")
        self.assertEqual(preset_for("HII region"), "nebula")
        self.assertEqual(preset_for("emission nebula"), "nebula")
        self.assertEqual(preset_for("supernova remnant"), "nebula")
        self.assertEqual(preset_for(None), "galaxy")

    def test_queue_claim_progress_done_and_kept_across_restarts(self):
        j = self.q.create("M 33", obj_type="galaxy", ra_hours=1.56, dec_deg=30.66)
        self.assertEqual((j["preset"], j["state"]), ("galaxy", "queued"))
        c = self.q.claim("mac")
        self.assertEqual(c["id"], j["id"]); self.assertIsNone(self.q.claim("mac"))
        self.q.progress(j["id"], "stacking", 0.4, "57 frames", token=c["token"])
        q2 = ProcessingQueue(self.d, self.c)            # the rig restarted
        self.assertEqual(q2.status()["jobs"][0]["step"], "stacking")
        d = q2.finish(j["id"], result="Events/2026-11-01 M 33/M 33.tif", token=c["token"])
        self.assertEqual((d["state"], d["progress"]), ("done", 1.0))
        with self.assertRaises(ConfigError):
            q2.progress(j["id"], "late")

    def test_a_silent_mac_gives_the_job_back(self):
        j = self.q.create("SH2-229", obj_type="emission nebula")
        self.q.claim("mac")
        self.c.t += STALE_S + 1
        self.assertEqual(self.q.claim("mac2")["worker"], "mac2")
        self.assertIn("back in the queue", " ".join(self.q.status()["jobs"][0]["log"]))

    def test_failures_cancel_one_queued_job_per_target_and_mosaics(self):
        a = self.q.create("M 33"); b = self.q.create("M 33")
        self.assertEqual(a["id"], b["id"])
        cl = self.q.claim("mac"); f = self.q.finish(a["id"], error="PixInsight: no licence", token=cl["token"])
        self.assertEqual(f["state"], "failed")
        c = self.q.create("NGC 7000"); self.assertEqual(self.q.cancel(c["id"])["state"], "cancelled")
        with self.assertRaises(ConfigError):
            self.q.create("IC 1805", preset="mosaic")
        m = self.q.create("IC 1805", panels=["IC 1805 1-1", "IC 1805 1-2"])
        self.assertEqual(m["preset"], "mosaic")
        self.assertEqual(m["panel_dirs"], [])                  # older jobs: the processing computer looks in Autorun/Light/<panel>
        n = self.q.create("M 31", panels=["M 31 R1C1", "M 31 R1C2"],
                          panel_dirs=["Autorun/Light/Mosaic M 31/M 31 R1C1", "Autorun/Light/Mosaic M 31/M 31 R1C2"])
        self.assertEqual(n["panel_dirs"][1], "Autorun/Light/Mosaic M 31/M 31 R1C2")
        with self.assertRaises(ConfigError):                   # one folder per panel
            self.q.create("M 33", panels=["M 33 R1C1", "M 33 R1C2"], panel_dirs=["Autorun/Light/x"])
        with self.assertRaises(ConfigError):
            self.q.create("")

    def test_plan_finished_only_with_auto_and_enough_frames(self):
        seen = {"M 33": {"frames": 57, "type": "galaxy"}, "M 1": {"frames": 3, "type": "supernova remnant"}}
        self.assertEqual(self.q.plan_finished(seen), [])
        self.q.update_settings({"auto": True, "min_frames": 10})
        made = self.q.plan_finished(seen)
        self.assertEqual([m["target"] for m in made], ["M 33"])
        self.assertEqual(made[0]["reason"], "plan finished")

    def test_only_the_current_claim_may_report_and_cancel_stops_it(self):
        """After a requeue the old worker is refused; a cancelled job refuses progress."""
        j = self.q.create("M 33")
        a = self.q.claim("mac")
        self.c.t += STALE_S + 1
        b = self.q.claim("mac")                     # given back and claimed again
        self.assertNotEqual(a["token"], b["token"])
        with self.assertRaises(ConfigError):
            self.q.progress(j["id"], "old worker", token=a["token"])
        self.q.progress(j["id"], "stacking", token=b["token"])
        self.q.cancel(j["id"])
        with self.assertRaises(ConfigError):
            self.q.progress(j["id"], "still going", token=b["token"])
        with self.assertRaises(ConfigError):
            self.q.finish(j["id"], result="x", token=b["token"])

    def test_transient_stacks_need_a_window_and_a_galaxy_computer_takes_them(self):
        # Transient stacks as a processing job
        with self.assertRaises(ConfigError):
            self.q.create("M 81", preset="transients", ra_hours=9.93, dec_deg=69.07)
        p = {"label": "7-10 Dec", "event": "Transient stacks", "exposure_s": 60.0, "min_frames": 10}
        j = self.q.create("M 81", preset="transients", ra_hours=9.93, dec_deg=69.07, since_utc="2026-12-07T17:00:00Z",
                          until_utc="2026-12-11T17:00:00Z", reason="transient stacks", params=p)
        self.assertEqual((j["preset"], j["params"]["label"]), ("transients", "7-10 Dec"))
        # asked again with another window: the waiting job takes the new window, no second job
        j2 = self.q.create("M 81", preset="transients", ra_hours=9.93, dec_deg=69.07,
                           since_utc="2026-12-08T17:00:00Z", until_utc="", params=dict(p, label="8-11 Dec"))
        self.assertEqual(j2["id"], j["id"])
        self.assertEqual((j2["since_utc"], j2["until_utc"], j2["params"]["label"]), ("2026-12-08T17:00:00Z", "", "8-11 Dec"))
        # not to a computer taking only nebulae or the rig's stacks; yes to one paired before the kind existed (galaxy)
        self.assertIsNone(self.q.claim("pc", ["nebula", "mosaic"], []))
        self.assertIsNone(self.q.claim("pc", ["sun", "moon"], ["sun", "moon"]))
        self.assertEqual(self.q.claim("pc", ["galaxy", "nebula"], [])["id"], j["id"])
        self.assertEqual(ProcessingQueue(self.d, self.c).status()["jobs"][0]["params"]["event"], "Transient stacks")

    def test_a_transients_box_alone_takes_them(self):
        self.q.create("M 101", preset="transients", ra_hours=14.05, dec_deg=54.35, since_utc="2026-12-07T17:00:00Z")
        self.assertIsNone(self.q.claim("old", ["galaxy", "transients"], [], transients_ok=False))   # companion < 0.1.25
        self.assertIsNotNone(self.q.claim("pc", ["transients"], []))

    def test_a_queue_that_cannot_be_read_is_kept_aside(self):
        (self.d / "processing.json").write_text("[broken")
        q = ProcessingQueue(self.d, self.c)
        self.assertEqual(q.status()["jobs"], [])
        self.assertTrue(list(self.d.glob("processing.bad-*.json")))

