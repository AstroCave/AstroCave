"""The daily routine: a day on a fake clock, with every service the routine uses faked."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api.routine import Routine
from acave_devices.errors import ConfigError

DARK = datetime(2026, 11, 18, 22, 45, tzinfo=timezone.utc)
DAWN = DARK + timedelta(hours=11)
PLAN = {"name": "Tonight", "targets": [{"name": "M 31", "rows": [{"kind": "light", "count": 10}]}],
        "options": {"start_utc": "2026-11-18T22:40:00Z"}}


class Rig:
    def __init__(self):
        self.now = DARK - timedelta(hours=5)
        self.verdict = "go"
        self.plan_state = "idle"
        self.loaded, self.cooler, self.alerts, self.ai = [], [], [], []
        self.missing = []
        self.preflight = {"items": [{"title": "Guiding", "state": "fail", "detail": "PHD2 not connected"},
                                    {"title": "Cooler", "state": "warn"}]}

    def window(self, now):
        if now < DAWN:
            return DARK, DAWN
        return DARK + timedelta(days=1), DAWN + timedelta(days=1)

    def build(self):
        return {"plan": PLAN, "window": {"start_utc": "2026-11-18T22:45:00Z", "end_utc": "2026-11-19T09:45:00Z",
                                          "plan_starts_utc": "2026-11-18T22:40:00Z"},
                "transients": {"placement": "middle"}, "blocks": []}


class Day(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.r = Rig()
        self.make()

    def make(self):
        r = self.r
        self.rt = Routine(Path(self.d.name), dark_window=r.window,
                          night=lambda: {"verdict": r.verdict, "text": "Clear until 2 am" if r.verdict == "go" else "Cloud 95 %"},
                          build=r.build, calib=lambda: {"missing": r.missing, "setups": [{"temp_c": -20.0}],
                                                        "dark_way": "through the wheel's Dark slot (4): no cap needed"},
                          plan_state=lambda: {"state": r.plan_state}, load=lambda p: r.loaded.append(p) or {"ok": True},
                          cooler_on=r.cooler.append, preflight=lambda: r.preflight,
                          notify=lambda t, x, lvl: r.alerts.append((t, x, lvl)), ai=r.ai.append,
                          clock=lambda: r.now)

    def at(self, t):
        self.r.now = t
        self.rt.tick()

    def test_a_good_night_from_the_afternoon_to_the_start(self):
        self.at(DARK - timedelta(hours=4))
        self.assertEqual(self.r.alerts, [])                              # too early
        self.at(DARK - timedelta(hours=2, minutes=59))
        p = self.rt.status()["proposal"]
        self.assertEqual((p["kind"], p["approved"]), ("night", None))
        self.assertIn("transients middle", p["summary"])
        self.assertEqual(self.r.alerts[-1][0], "Tonight")
        self.assertEqual(len(self.r.ai), 1)                              # the AI review, if there is a brain
        self.at(DARK - timedelta(hours=2))
        self.assertEqual(len([a for a in self.r.alerts if a[0] == "Tonight"]), 1)   # once
        self.assertEqual(self.r.cooler, [])                              # nothing switched before the yes
        self.rt.answer(True)
        self.assertEqual(self.r.loaded, [PLAN])
        self.at(DARK - timedelta(minutes=60))
        self.assertEqual(self.r.cooler, [])                              # not yet: 45 min before the plan
        self.at(DARK - timedelta(minutes=50))                            # plan starts 22:40: prep at 21:55
        self.assertEqual(self.r.cooler, [-20.0])
        ready = self.r.alerts[-1]
        self.assertEqual(ready[0], "Get ready")
        self.assertIn("PHD2 not connected", ready[1])
        self.assertEqual(ready[2], "warn")
        self.at(DARK)
        self.assertEqual(self.r.cooler, [-20.0])                         # once

    def test_nothing_is_switched_on_a_night_not_approved(self):
        self.at(DARK - timedelta(hours=2))
        self.rt.answer(False)
        self.at(DARK - timedelta(minutes=40))
        self.assertEqual((self.r.cooler, self.r.loaded), ([], []))

    def test_a_cloudy_night_offers_the_missing_darks(self):
        self.r.verdict = "no-go"
        self.r.missing = [{"kind": "dark", "on_disk": 0}, {"kind": "bias", "on_disk": 0}, {"kind": "flat", "on_disk": 0}]
        self.at(DARK - timedelta(hours=2))
        p = self.rt.status()["proposal"]
        self.assertEqual(p["kind"], "no-go")
        self.assertIn("2 dark/bias masters are missing", p["summary"])
        self.assertIn("no cap needed", p["summary"])
        self.assertEqual(self.r.ai, [])                                  # no review of a night not happening
        with self.assertRaises(ConfigError):
            self.rt.answer(True)                                         # no imaging plan to load
        self.rt.answer(True, calibration=True)
        self.assertEqual(self.r.loaded, [{"calibration": True}])
        self.at(DARK)                                                    # get-ready: the darks, not "open the roof"
        ready = [a for a in self.r.alerts if a[0] == "Get ready"]
        self.assertEqual(len(ready), 1)
        self.assertIn("roof stays shut", ready[0][1])
        self.assertNotIn("open the roof", ready[0][1])
        self.assertEqual(self.r.cooler[-1:], [-20.0])                    # the cooler still goes on for them

    def test_a_running_plan_is_never_replaced(self):
        self.at(DARK - timedelta(hours=2))
        self.r.plan_state = "running"
        with self.assertRaises(ConfigError):
            self.rt.answer(True)
        self.assertEqual(self.r.loaded, [])

    def test_the_morning_after_an_approved_plan_that_never_started(self):
        self.at(DARK - timedelta(hours=2))
        self.rt.answer(True)
        self.at(DAWN + timedelta(hours=1))
        self.assertEqual(self.r.alerts[-1][0], "Last night")

    def test_no_morning_note_when_it_ran(self):
        self.at(DARK - timedelta(hours=2))
        self.rt.answer(True)
        self.r.plan_state = "running"
        self.at(DARK + timedelta(minutes=5))
        self.r.plan_state = "done"
        self.at(DAWN + timedelta(hours=1))
        self.assertNotIn("Last night", [a[0] for a in self.r.alerts])

    def test_kept_across_a_restart(self):
        self.at(DARK - timedelta(hours=2))
        self.make()
        self.at(DARK - timedelta(hours=1, minutes=59))
        self.assertEqual(len([a for a in self.r.alerts if a[0] == "Tonight"]), 1)   # not proposed twice
        self.assertEqual(self.rt.status()["proposal"]["kind"], "night")

    def test_after_a_run_the_missing_darks_are_offered(self):
        """After the run, the option to take the darks and bias."""
        self.r.missing = [{"kind": "dark", "on_disk": 0}, {"kind": "flat", "on_disk": 0}]
        got = self.rt.after_run({"state": "done", "plan": {"name": "Tonight 2026-11-18"}})
        self.assertEqual((got["kind"], got["darks_missing"]), ("after-run", 1))
        self.assertIn("no cap needed", got["summary"])
        self.assertEqual(self.r.alerts[-1][0], "Darks")
        self.rt.answer(True, calibration=True)
        self.assertEqual(self.r.loaded, [{"calibration": True}])

    def test_no_offer_after_the_calibration_plan_or_with_nothing_missing(self):
        self.r.missing = [{"kind": "dark", "on_disk": 0}]
        self.assertIsNone(self.rt.after_run({"state": "done", "plan": {"name": "Calibration (missing darks and bias)"}}))
        self.r.missing = [{"kind": "dark", "on_disk": 12}]   # enough frames already: make the master instead
        self.assertIsNone(self.rt.after_run({"state": "done", "plan": {"name": "Tonight"}}))
        self.assertEqual(self.r.alerts, [])

    def test_off_does_nothing_and_settings_are_checked(self):
        self.rt.update_settings({"enabled": False})
        self.at(DARK - timedelta(hours=2))
        self.assertEqual(self.r.alerts, [])
        with self.assertRaises(ConfigError):
            self.rt.update_settings({"prep_min": 2})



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
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)

    def tearDown(self):
        self.f.close()

    def test_status_settings_and_no_answer_without_a_proposal(self):
        j = self.c.get("/api/routine").json()
        self.assertTrue(j["settings"]["enabled"])
        self.assertEqual(self.c.post("/api/routine/answer", json={"yes": True}).status_code, 400)
        j = self.c.post("/api/routine/settings", json={"prep_min": 60, "cooler_c": -15}).json()
        self.assertEqual((j["settings"]["prep_min"], j["settings"]["cooler_c"]), (60.0, -15.0))
        self.assertEqual(self.c.post("/api/routine/settings", json={"prep_min": 1}).status_code, 400)

if __name__ == "__main__":
    unittest.main()
