"""Transients jobs on the rig: the queue the processing computer claims, and the reports it sends back."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.transientjobs import STALE_S, TransientJobs
from acave_devices.errors import ConfigError

RESULT = {"rows": [{"night": "2025-10-11", "reportable": True, "detected": False, "flags": []},
                   {"night": "2025-11-08", "reportable": True, "detected": True, "flags": []},
                   {"night": "2025-12-08", "reportable": False, "detected": True, "flags": ["filter: triband"]}]}


class Queue(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.now = [1000.0]
        self.q = TransientJobs(Path(self.d.name), clock=lambda: self.now[0])

    def tearDown(self):
        self.d.cleanup()

    def test_create_validates(self):
        with self.assertRaises(ConfigError):
            self.q.create("follow", "", "Nova")
        with self.assertRaises(ConfigError):
            self.q.create("search-everything", "M 31", "Nova")
        with self.assertRaises(ConfigError):
            self.q.create("follow", "M 31", "Nova", ra_deg=9.7)          # RA without Dec
        with self.assertRaises(ConfigError):
            self.q.create("follow", "M 31", "Nova", ra_deg=400, dec_deg=40)
        j = self.q.create("follow", "M 31", "Nova M31 2025-10a", "9.70235", "40.768861", "15")
        self.assertEqual((j["ra_deg"], j["dec_deg"], j["expect_mag"]), (9.70235, 40.768861, 15.0))
        self.assertEqual(self.q.create("follow", "M 31", "Nova M31 2025-10a")["id"], j["id"])   # no duplicate

    def test_claim_progress_finish_and_report(self):
        j = self.q.create("follow", "M 31", "Nova M31 2025-10a")
        c = self.q.claim("worker1")
        self.assertEqual(c["id"], j["id"])
        self.assertIsNone(self.q.claim("other"))
        with self.assertRaises(ConfigError):
            self.q.progress(j["id"], "stacking", 0.2, token="wrong")
        self.q.progress(j["id"], "stacking", 0.2, "13 nights", token=c["token"])
        with self.assertRaises(ConfigError):
            self.q.finish(j["id"], token=c["token"])                      # no report
        done = self.q.finish(j["id"], token=c["token"], report_html="<h1>r</h1>", result=RESULT, aavso_text="#TYPE=EXTENDED\n")
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["summary"], {"nights": 3, "reportable": 2, "detections": 1, "warnings": 1, "aavso_file": True})
        self.assertEqual(self.q.report_path(j["id"], "report.html").read_text(), "<h1>r</h1>")
        self.assertEqual(json.loads(self.q.report_path(j["id"], "result.json").read_text())["rows"][2]["night"], "2025-12-08")
        st = self.q.status()["jobs"][0]
        self.assertTrue(st["has_report"])
        self.assertNotIn("token", st)

    def test_the_claim_carries_hidden_nights_and_dismissed_points(self):
        """Thin nights are hidden, not deleted, and dismissed finds do not come up again."""
        (Path(self.d.name) / "hidden-nights.json").write_text(json.dumps({"M 31": ["2025-10-10", "2025-10-09"]}))
        (Path(self.d.name) / "dismissed-finds.json").write_text(json.dumps({"M 31": [{"ra": 9.7, "dec": 40.7, "note": "S3"}]}))
        self.q.create("search", "M 31", "M 31")
        c = self.q.claim("worker1", ["search"])
        self.assertEqual(c["hidden"], ["2025-10-09", "2025-10-10"])
        self.assertEqual(c["dismissed"], [[9.7, 40.7]])
        self.q.create("search", "M 33", "M 33")
        c = self.q.claim("worker1", ["search"])
        self.assertEqual((c["hidden"], c["dismissed"]), ([], []))   # per object
        self.assertEqual(c["reference"], "")                          # none chosen: the search picks

    def test_the_claim_carries_the_chosen_reference(self):
        """A reference night other than the default can be chosen."""
        (Path(self.d.name) / "reference-nights.json").write_text(json.dumps({"M 33": "2026-11-17"}))
        self.q.create("search", "M 33", "M 33")
        self.assertEqual(self.q.claim("worker1", ["search"])["reference"], "2026-11-17")
        self.q.create("search", "M 31", "M 31")
        self.assertEqual(self.q.claim("worker1", ["search"])["reference"], "")

    def test_a_finished_job_is_handed_on(self):
        """A finished search goes to the survey's candidate check."""
        seen = []
        self.q.on_done = lambda job, result: seen.append((job["id"], job["state"], result))
        j = self.q.create("follow", "M 31", "X")
        c = self.q.claim("worker1")
        self.q.finish(j["id"], token=c["token"], report_html="<h1>r</h1>", result=RESULT)
        self.assertEqual(seen, [(j["id"], "done", RESULT)])

    def test_report_paths_are_safe(self):
        j = self.q.create("follow", "M 31", "X")
        self.assertIsNone(self.q.report_path("../../etc", "report.html"))
        self.assertIsNone(self.q.report_path(j["id"], "../transients.json"))
        self.assertIsNone(self.q.report_path(j["id"], "report.html"))   # not there yet

    def test_a_quiet_claim_goes_back(self):
        j = self.q.create("follow", "M 31", "X")
        c = self.q.claim("worker1")
        self.now[0] += STALE_S + 1
        self.assertEqual(self.q.status()["jobs"][0]["state"], "queued")
        c2 = self.q.claim("other")
        with self.assertRaises(ConfigError):
            self.q.progress(j["id"], "x", token=c["token"])
        self.q.progress(j["id"], "x", token=c2["token"])

    def test_failure_and_persistence(self):
        j = self.q.create("follow", "M 31", "X")
        c = self.q.claim("worker1")
        self.q.finish(j["id"], token=c["token"], error="plate solve failed: upside down")
        q2 = TransientJobs(Path(self.d.name))
        self.assertEqual(q2.status()["jobs"][0]["state"], "failed")
        self.assertIn("upside down", q2.status()["jobs"][0]["error"])

    def test_unreadable_record_kept_aside(self):
        (Path(self.d.name) / "transients.json").write_text("{not json")
        q = TransientJobs(Path(self.d.name))
        self.assertEqual(q.status()["jobs"], [])
        self.assertTrue(list(Path(self.d.name).glob("transients.bad-*.json")))


class Service(unittest.TestCase):
    """The processing computer's side: which folders hold a target's frames, and an archive that is not mounted."""

    def setUp(self):
        from acave_transients import service
        self.s = service
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def test_folders_for_finds_lights_and_previews_only_of_that_target(self):
        root = Path(self.d.name)
        for sub, name in (("a", "Light_M 31_300.0s_Bin1_0001.fit"), ("b/c", "Preview_M 31_10.0s.fit"),
                          ("d", "Light_M 33_300.0s_Bin1_0001.fit"), ("e", "Light_M 31_x.png")):
            (root / sub).mkdir(parents=True, exist_ok=True)
            (root / sub / name).write_bytes(b"")
        self.assertEqual(self.s.folders_for("M 31", [root]), [root / "a", root / "b/c"])
        self.assertEqual(self.s.folders_for("M 31", [root / "missing"]), [])

    def test_unmounted_archive_is_reported_not_searched(self):
        calls = []
        old_api, old_roots = self.s.api, self.s.ROOTS
        # The service also asks for the NAS switch and the rig's frames now: only finishes counted
        self.s.api = lambda path, body=None, timeout=120: (calls.append((path, body)) if path.endswith("/finish") else None) or {}
        self.s.ROOTS = [Path(self.d.name) / "not-mounted"]
        try:
            self.s.run_job({"id": "j1", "token": "t", "frames_target": "M 31", "object": "X"})
        finally:
            self.s.api, self.s.ROOTS = old_api, old_roots
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].endswith("/j1/finish"))
        self.assertIn("not mounted", calls[0][1]["error"])

    def test_an_archive_that_does_not_answer_fails_the_job_with_the_reason(self):
        import threading
        calls, gate = [], threading.Event()
        old = (self.s.api, self.s.ROOTS, self.s.roots_readable, self.s.folders_for, self.s.ARCHIVE_WAIT_S,
               self.s.WALK_LIMIT_S)
        # The service also asks for the NAS switch and the rig's frames now: only finishes counted
        self.s.api = lambda path, body=None, timeout=120: (calls.append((path, body)) if path.endswith("/finish") else None) or {}
        self.s.ROOTS = [Path(self.d.name)]
        self.s.ARCHIVE_WAIT_S, self.s.WALK_LIMIT_S = 0.2, 0.2
        try:
            # the permission check hangs (macOS asking): a permission message
            self.s.roots_readable = lambda roots=None: gate.wait(5) and []
            self.s.run_job({"id": "j2", "token": "t", "frames_target": "M 31", "object": "X"})
            # Readable, but the walk of a slow NAS runs past its limit: said as such, not as permission
            self.s.roots_readable = lambda roots=None: []
            self.s.folders_for = lambda target, roots=None: gate.wait(5) or []
            self.s.run_job({"id": "j3", "token": "t", "frames_target": "M 31", "object": "X"})
        finally:
            gate.set()
            (self.s.api, self.s.ROOTS, self.s.roots_readable, self.s.folders_for, self.s.ARCHIVE_WAIT_S,
             self.s.WALK_LIMIT_S) = old
        self.assertEqual(len(calls), 2)
        self.assertIn("network volumes", calls[0][1]["error"])
        self.assertIn("slow NAS", calls[1][1]["error"])
        self.assertNotIn("network volumes", calls[1][1]["error"])

    def test_an_archive_this_process_may_not_read_says_so_not_no_frames(self):
        calls = []
        old = (self.s.api, self.s.ROOTS, self.s.os.listdir)
        # The service also asks for the NAS switch and the rig's frames now: only finishes counted
        self.s.api = lambda path, body=None, timeout=120: (calls.append((path, body)) if path.endswith("/finish") else None) or {}
        self.s.ROOTS = [Path(self.d.name)]
        def refuse(p):
            raise PermissionError(1, "Operation not permitted")
        self.s.os.listdir = refuse
        try:
            with self.assertRaises(self.s.ArchiveUnreadable):
                self.s.folders_for("M 31")
            self.s.run_job({"id": "j3", "token": "t", "frames_target": "M 31", "object": "X"})
        finally:
            self.s.api, self.s.ROOTS, self.s.os.listdir = old
        self.assertEqual(len(calls), 1)
        self.assertIn("Operation not permitted", calls[0][1]["error"])
        self.assertIn("Network Volumes", calls[0][1]["error"])

    def test_ac1_away_is_logged_once_not_every_minute(self):
        import io, contextlib
        n = {"k": 0}
        def api(path, body=None, timeout=120):
            n["k"] += 1
            raise OSError("No route to host")
        old_api, old_sleep = self.s.api, self.s.time.sleep
        sleeps = []
        import threading
        me = threading.current_thread()
        def sleep(s):
            if threading.current_thread() is not me:   # other tests' threads sleep too (the full run): not ours
                return old_sleep(s)
            sleeps.append(s)
            if len(sleeps) >= 3:
                raise KeyboardInterrupt
        self.s.api, self.s.time.sleep = api, sleep
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), self.assertRaises(KeyboardInterrupt):
                self.s.main([])
        finally:
            self.s.api, self.s.time.sleep = old_api, old_sleep
        self.assertEqual(out.getvalue().count("not reachable"), 1)
        self.assertEqual(n["k"], 6)   # each look asks for the NAS switch, then for a job


class SearchKind(unittest.TestCase):
    """A search job: only the frames are named; its summary is the sources, not a light curve."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.q = TransientJobs(Path(self.d.name))

    def test_search_needs_only_the_frames(self):
        j = self.q.create("search", "M 31", "")
        self.assertEqual((j["kind"], j["object"]), ("search", "M 31"))
        self.assertIn("search every night of M 31", j["log"][0])
        with self.assertRaises(ConfigError):
            self.q.create("search", "", "")
        self.assertEqual(self.q.create("search", "M 31", "")["id"], j["id"], "the same search queued twice is one job")

    def test_search_summary(self):
        j = self.q.create("search", "M 31", "")
        c = self.q.claim("mac")
        res = {"summary": {"searched": 6, "sources": 54, "known": 10, "unidentified": 0, "repeated_unidentified": 0,
                           "unknown": 0, "poor_only": 44}}
        done = self.q.finish(j["id"], c["token"], report_html="<html></html>", result=res)
        self.assertEqual(done["summary"]["sources"], 54)
        self.assertEqual(done["summary"]["poor_only"], 44)
        self.assertIn("6 nights searched", done["log"][-1])
        self.assertIsNone(self.q.report_path(j["id"], "aavso.txt"), "a search has no AAVSO file")


class Tess(unittest.TestCase):
    """A TESS field search, run by acave_tess on a processing computer that says it can."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.q = TransientJobs(Path(self.d.name), clock=lambda: 1000.0)

    def test_create(self):
        j = self.q.create("tess", "M 101", "", "210.8023", "54.3489", sectors="3")
        self.assertEqual((j["kind"], j["object"], j["sectors"], j["ra_deg"]), ("tess", "M 101", 3, 210.8023))
        self.assertIn("newest 3 TESS sector", j["log"][-1])
        self.assertEqual(self.q.create("tess", "NGC 2403", "")["sectors"], 2)             # the default
        self.assertIn("every TESS sector", self.q.create("tess", "M 51", "", sectors=0)["log"][-1])
        with self.assertRaises(ConfigError):
            self.q.create("tess", "", "")
        with self.assertRaises(ConfigError):
            self.q.create("tess", "M 81", "", sectors=99)

    def test_only_a_worker_that_can(self):
        t = self.q.create("tess", "M 101", "")
        f = self.q.create("follow", "M 31", "Nova M31 2025-10a")
        self.assertEqual(self.q.claim("old-mac")["id"], f["id"], "a service that says nothing gets no TESS job")
        self.assertIsNone(self.q.claim("old-mac"))
        self.assertIsNone(self.q.claim("mac", ["follow", "search"]))
        self.assertEqual(self.q.claim("mac", ["follow", "search", "tess"])["id"], t["id"])

    def test_summary(self):
        j = self.q.create("tess", "M 101", "")
        c = self.q.claim("mac", ["tess"])
        res = {"kind": "tess", "summary": {"field_sectors": 2, "sectors": [48, 75], "candidates": 41, "shortlisted": 7,
                                           "reviewed": 5, "top_score": 0.97, "model": True, "tns": False},
               "candidates": [{"ra": 210.9, "dec": 54.3, "status": "UNKNOWN near galaxy", "real_score": 0.97}]}
        done = self.q.finish(j["id"], c["token"], report_html="<html></html>", result=res)
        self.assertEqual(done["summary"]["shortlisted"], 7)
        self.assertEqual(done["summary"]["sectors"], [48, 75])
        self.assertEqual(done["summary"]["top_score"], 0.97)
        self.assertFalse(done["summary"]["tns"])
        self.assertIn("2 TESS sectors, 41 candidates, 7 with no catalogue match", done["log"][-1])
        self.assertEqual(json.loads(self.q.report_path(j["id"], "result.json").read_text())["kind"], "tess")


if __name__ == "__main__":
    unittest.main()


class ArchiveKind(unittest.TestCase):
    """The TESS follow-up, step 1: a position looked for in every picture already taken."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.q = TransientJobs(Path(self.d.name))

    def test_needs_a_position_not_frames(self):
        with self.assertRaises(ConfigError):
            self.q.create("archive", "", "TESS 1")
        j = self.q.create("archive", "", "M 31 9.7024+40.7689", ra_deg=9.70235, dec_deg=40.768861)
        self.assertEqual((j["kind"], j["frames_target"]), ("archive", "your pictures"))
        self.assertIn("every picture already taken", j["log"][0])

    def test_claimed_only_by_a_service_that_can_and_summarised(self):
        j = self.q.create("archive", "", "X", ra_deg=10.0, dec_deg=41.0)
        self.assertIsNone(self.q.claim("old-mac"))                              # a service from before: not offered
        c = self.q.claim("mac", kinds=["follow", "search", "archive"])
        self.assertEqual(c["id"], j["id"])
        res = {"verdict": {"kind": "seen", "text": "seen on 2 night(s)", "seen": [{}, {}], "limits": [{}]},
               "covering": [{"target": "M 31"}]}
        done = self.q.finish(j["id"], c["token"], report_html="<html></html>", result=res)
        self.assertEqual(done["summary"], {"verdict": "seen", "text": "seen on 2 night(s)", "covering": 1, "seen": 2,
                                           "limits": 1})

    def test_the_service_offers_archive_and_says_when_the_archive_is_not_mounted(self):
        from acave_transients import service
        self.assertIn("archive", service.kinds())
        calls = []
        old_api, old_roots = service.api, service.ROOTS
        service.api = lambda path, body=None, timeout=120: calls.append((path, body)) or {}
        service.ROOTS = [Path(self.d.name) / "not-mounted"]
        try:
            service.run_job({"id": "j2", "token": "t", "kind": "archive", "frames_target": "your pictures",
                             "object": "X", "ra_deg": 10.0, "dec_deg": 41.0})
        finally:
            service.api, service.ROOTS = old_api, old_roots
        self.assertTrue(calls[-1][0].endswith("/finish"))
        self.assertIn("not mounted", calls[-1][1]["error"])


class VerifyKind(unittest.TestCase):
    """The TESS follow-up, step 4: a candidate in new frames, with look-ups and report drafts."""

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.q = TransientJobs(Path(self.d.name))

    def test_needs_the_event_date_and_position_and_summarises_the_verdict(self):
        with self.assertRaises(ConfigError):
            self.q.create("verify", "M 31", "x", ra_deg=10.7, dec_deg=41.3)               # no date
        with self.assertRaises(ConfigError):
            self.q.create("verify", "M 31", "x", since="2026-11-01")                      # no position
        j = self.q.create("verify", "M 31", "x", ra_deg=10.7, dec_deg=41.3, since="2026-11-01")
        self.assertEqual(j["since"], "2026-11-01")
        self.assertIn("from 2026-11-01 on", j["log"][0])
        c = self.q.claim("mac", kinds=["verify"])
        res = {"verdict": {"kind": "report to TNS", "text": "new: 16.2 now"}, "tns_draft": {"ra": {}}}
        done = self.q.finish(j["id"], c["token"], report_html="<html></html>", result=res)
        self.assertEqual(done["summary"], {"verdict": "report to TNS", "text": "new: 16.2 now", "tns_draft": True,
                                           "aavso_file": False})

    def test_the_service_runs_it_and_finishes_with_the_drafts(self):
        from acave_transients import service, verify
        root = Path(self.d.name) / "archive"
        (root / "a").mkdir(parents=True)
        (root / "a" / "Light_M 31_60s_0001.fit").write_bytes(b"")
        calls = []
        rows = [{"night": "2026-10-20", "mid_utc": "2026-10-20T04:00:00Z", "mid_jd": 2461333.6, "reportable": True,
                 "detected": False, "limit": 18.2, "flags": []},
                {"night": "2026-11-12", "mid_utc": "2026-11-12T04:00:00Z", "mid_jd": 2461356.6, "reportable": True,
                 "detected": True, "mag": 16.1, "err": 0.1, "flags": []}]
        olds = (service.api, service.ROOTS, service.WORK, service.follow_runner, verify.lookups)
        service.api = lambda path, body=None, timeout=120: calls.append((path, body)) or {}
        service.ROOTS, service.WORK = [root], Path(self.d.name) / "work"
        service.follow_runner = lambda j, cache: (lambda t, f, out: {"rows": rows})
        verify.lookups = lambda ra, dec, jd, tns=True: {"vsx": [], "simbad": [], "gaia": [], "tns": [], "skybot": [],
                                                        "errors": []}
        try:
            service.run_job({"id": "v1", "token": "t", "kind": "verify", "frames_target": "M 31", "object": "TESS x",
                             "ra_deg": 10.7, "dec_deg": 41.3, "since": "2026-11-01"})
        finally:
            service.api, service.ROOTS, service.WORK, service.follow_runner, verify.lookups = olds
        path, body = calls[-1]
        self.assertTrue(path.endswith("/finish"), body)
        self.assertEqual(body["result"]["verdict"]["kind"], "report to TNS")
        self.assertIn("TNS discovery report", body["report_html"])
        self.assertTrue(any("TNS not asked" in e for e in body["result"]["lookup_errors"]))   # no bot here
