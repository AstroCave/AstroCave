"""The processing advisor on the rig: the computer's report kept and shown, the user's approval the only
way a proposal runs, and each key opening only its own part."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.assistant import actions, rules
from acave_api.procadvisor import ProcessingAdvisor

REPORT = {
    "kind": "astrocave-advisor-report", "made_utc": "2026-11-29T23:00:00Z",
    "proposals": [{"id": "abc123def0", "object": "M 31", "family": "broadband", "filters": ["none", "raw", "uvir"],
                   "hours_total": 18.4, "hours_now": 1.3, "hours_add": 17.1, "groups": [], "left_out": [],
                   "lights": ["/Volumes/x/a.fit"] * 3, "why": "M 31: 18.4 h ..."}],
    "findings": [{"level": "bad", "kind": "save_stuck", "target": "NGC_6960_Western_Veil-20261129",
                  "text": "NAS save not growing for 25 min", "paths": []}],
    "pictures": [], "counts": {"frames": 3, "objects": 1},
}


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = [1000.0]
        self.a = ProcessingAdvisor(Path(self.tmp.name), clock=lambda: self.t[0])

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_report_is_kept_without_its_file_lists(self):
        self.a.receive("proc1", {**REPORT, "proposals": [dict(REPORT["proposals"][0])]})
        st = self.a.status()
        self.assertEqual(st["computer"], "proc1")
        self.assertNotIn("lights", st["report"]["proposals"][0])   # the computer keeps those
        self.assertEqual(ProcessingAdvisor(Path(self.tmp.name)).status()["computer"], "proc1")   # kept on disk
        with self.assertRaises(ValueError):
            self.a.receive("proc1", {"kind": "something else"})

    def test_only_what_the_report_holds_can_be_approved_once(self):
        self.a.receive("proc1", {**REPORT, "proposals": [dict(REPORT["proposals"][0])]})
        with self.assertRaises(ValueError):
            self.a.approve("run_proposal", "nope")
        with self.assertRaises(ValueError):
            self.a.approve("delete_everything", "abc123def0")
        r = self.a.approve("run_proposal", "abc123def0")
        self.assertIn("M 31", r["what"])
        with self.assertRaises(ValueError):          # not twice while waiting
            self.a.approve("run_proposal", "abc123def0")
        with self.assertRaises(ValueError):          # a save retry only for a stuck/failed save it names
            self.a.approve("retry_save", "M_31-20261129")
        s = self.a.approve("retry_save", "NGC_6960_Western_Veil-20261129")
        self.assertEqual([x["id"] for x in self.a.waiting("proc1")], [r["id"], s["id"]])
        self.a.take("proc1", r["id"])
        with self.assertRaises(ValueError):          # taken once
            self.a.take("proc1", r["id"])
        self.assertEqual(self.a.done(r["id"], True, {"saved": ["x"]})["state"], "done")
        self.assertEqual(self.a.cancel(s["id"])["state"], "cancelled")
        with self.assertRaises(KeyError):
            self.a.cancel("a0")


class Assistant(unittest.TestCase):
    def test_the_assistant_reads_the_report_and_has_two_cards(self):
        self.assertTrue(actions.read_allowed("/api/advisor"))
        self.assertTrue(actions.allowed("POST", "/api/advisor/approve"))
        for path in ("/api/advisor/report", "/api/advisor/requests/a1/take", "/api/advisor/requests/a1/done"):
            self.assertFalse(actions.allowed("POST", path), path)   # the computer's, never the AI's
        a = actions.ACTIONS["processing_run_proposal"]
        self.assertTrue(a.approve)                                   # always the user's card
        self.assertEqual(a.body(actions.check_params(a, {"proposal_id": "abc123def0"})),
                         {"kind": "run_proposal", "ref": "abc123def0", "note": ""})
        with self.assertRaises(ValueError):
            actions.check_params(a, {"proposal_id": "x", "delete": True})
        b = actions.ACTIONS["processing_retry_save"]
        self.assertEqual(b.body(actions.check_params(b, {"work_folder": "NGC_6960-20261129"}))["kind"], "retry_save")
        self.assertIn("processing advisor", rules.RULES)
        self.assertIn("never offer to delete", rules.RULES)


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class Api(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)
        self.rig = {"Authorization": "Bearer s3cret"}
        self.ai = {"Authorization": f"Bearer {self.app.state.assistant_key}"}
        code = self.c.post("/api/processing/computers/pairing", json={}, headers=self.rig).json()["code"]
        p = self.c.post("/api/processing/pair", json={"code": code, "name": "proc1"}).json()
        self.key = {"Authorization": "Bearer " + p["key"]}

    def tearDown(self):
        self.f.close()

    def test_report_approve_take_done(self):
        self.assertEqual(self.c.post("/api/advisor/report", json=REPORT, headers=self.rig).status_code, 401)
        r = self.c.post("/api/advisor/report", json=REPORT, headers=self.key)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["waiting"], [])
        st = self.c.get("/api/advisor", headers=self.ai)            # the assistant reads it
        self.assertEqual(st.status_code, 200)
        self.assertEqual(st.json()["report"]["proposals"][0]["id"], "abc123def0")
        self.assertEqual(self.c.get("/api/advisor", headers=self.key).status_code, 403)   # not the computer's to read
        bad = self.c.post("/api/advisor/approve", json={"kind": "run_proposal", "ref": "zzz"}, headers=self.ai)
        self.assertEqual(bad.status_code, 400)
        ok = self.c.post("/api/advisor/approve", json={"kind": "run_proposal", "ref": "abc123def0"}, headers=self.ai)
        self.assertEqual(ok.status_code, 200, ok.text)
        rid = ok.json()["id"]
        self.assertEqual(self.c.post("/api/advisor/approve", json={"kind": "run_proposal", "ref": "abc123def0"},
                                     headers=self.key).status_code, 403)   # only the user approves
        waiting = self.c.post("/api/advisor/report", json=REPORT, headers=self.key).json()["waiting"]
        self.assertEqual([w["id"] for w in waiting], [rid])
        self.assertEqual(self.c.post(f"/api/advisor/requests/{rid}/take", json={}, headers=self.ai).status_code, 403)
        self.assertEqual(self.c.post(f"/api/advisor/requests/{rid}/take", json={}, headers=self.key).status_code, 200)
        d = self.c.post(f"/api/advisor/requests/{rid}/done", json={"ok": True, "result": {"saved": ["x"]}},
                        headers=self.key)
        self.assertEqual(d.json()["state"], "done")
        for m, path in (("post", "/api/mount/park"), ("get", "/api/status")):   # the computer's key: nothing else
            self.assertEqual(getattr(self.c, m)(path, **({"json": {}} if m == "post" else {}),
                                                headers=self.key).status_code, 403, path)


if __name__ == "__main__":
    unittest.main()
