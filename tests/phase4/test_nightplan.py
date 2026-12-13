"""Night Planner: twilight, the Moon and the forecast give the best stretch and a "get ready" time."""

from __future__ import annotations

import unittest
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import _path  # noqa: F401
from acave_api.nightplan import NightPlanner, PlannerSettings, plan_night
from helpers import MountFixture

NY = ZoneInfo("America/New_York")
SITE = (46.0, 292.0)   # the observatory
NIGHT = date(2026, 10, 21)         # Moon 83% lit, sets ~02:42


def local(p_utc: str) -> str:
    return datetime.strptime(p_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(NY).strftime("%H:%M")


class PlanTests(unittest.TestCase):
    def test_twilight_and_moon_events(self):
        p = plan_night(*SITE, NIGHT, NY, PlannerSettings())
        ev = {e["what"].split(" (")[0]: local(e["utc"]) for e in p["events"]}
        self.assertAlmostEqual(_minutes(ev["astronomical dark starts"]), _minutes("19:16"), delta=4)
        self.assertAlmostEqual(_minutes(ev["moonset"]), _minutes("02:42"), delta=6)
        self.assertAlmostEqual(_minutes(ev["astronomical dark ends"]), _minutes("05:18"), delta=4)
        self.assertGreater(p["moon_max_lit"], 0.8)

    def test_avoids_the_bright_moon_without_a_forecast(self):
        p = plan_night(*SITE, NIGHT, NY, PlannerSettings())
        self.assertEqual(p["verdict"], "maybe")                         # no forecast that far: can't promise
        self.assertAlmostEqual(_minutes(local(p["best"]["from_utc"])), _minutes("02:42"), delta=6)
        self.assertAlmostEqual(p["best"]["hours"], 2.6, delta=0.2)
        prep = datetime.strptime(p["prepare_utc"], "%Y-%m-%dT%H:%M:%SZ")
        start = datetime.strptime(p["best"]["from_utc"], "%Y-%m-%dT%H:%M:%SZ")
        self.assertEqual(start - prep, timedelta(minutes=60))

    def test_moon_allowed_starts_at_dark(self):
        p = plan_night(*SITE, NIGHT, NY, PlannerSettings(avoid_moon=False), cloud_at=lambda t: 10.0)
        self.assertEqual(p["verdict"], "go")
        self.assertAlmostEqual(_minutes(local(p["best"]["from_utc"])), _minutes("19:16"), delta=6)

    def test_cloudy_forecast_is_no_go(self):
        p = plan_night(*SITE, NIGHT, NY, PlannerSettings(avoid_moon=False), cloud_at=lambda t: 95.0)
        self.assertEqual(p["verdict"], "no-go")
        self.assertIn("cloudy", p["text"])
        self.assertEqual(p["mean_cloud_pct"], 95)

    def test_clouds_clear_after_midnight(self):
        def cloud(t):
            return 90.0 if t.astimezone(NY).hour in range(18, 24) else 5.0
        p = plan_night(*SITE, NIGHT, NY, PlannerSettings(avoid_moon=False), cloud_at=cloud)
        self.assertEqual(local(p["best"]["from_utc"])[:2], "00")

    def test_summer_at_high_latitude_never_gets_dark(self):
        p = plan_night(64.15, -21.94, date(2026, 6, 21), ZoneInfo("Atlantic/Reykjavik"), PlannerSettings())
        self.assertEqual(p["verdict"], "no-dark")


class AlertTests(unittest.TestCase):
    def test_get_ready_alert_once(self):
        f = MountFixture()
        try:
            clock = [datetime(2026, 10, 22, 5, 0, tzinfo=timezone.utc)]   # 01:00 New York, before 01:42
            np = NightPlanner(f.cfg, lambda: SITE, None, lambda: "America/New_York", clock=lambda: clock[0])
            np.check()
            self.assertIsNone(np.alert)
            clock[0] = datetime(2026, 10, 22, 5, 50, tzinfo=timezone.utc)   # 01:50: past "get ready" (01:42)
            np._cache = None  # noqa: SLF001
            np.check()
            self.assertIn("Get ready", np.alert["text"])
            self.assertEqual(np.alert["date"], "2026-10-21")
            first = np.alert
            np.check()
            self.assertIs(np.alert, first)                                   # once per night
            with self.assertRaises(Exception):
                np.update_settings({"cloud_limit_pct": 150})
        finally:
            f.close()

    def test_api(self):
        from acave_api.app import create_app
        from fastapi.testclient import TestClient
        f = MountFixture()
        try:
            app = create_app(f.cfg, f.hub, f.mount)
            app.state.services["weather"].settings.enabled = False   # no internet forecast in tests
            c = TestClient(app)
            p = c.get("/api/nightplan", params={"date": "2026-10-21"}).json()
            self.assertEqual(p["date"], "2026-10-21")
            self.assertIn("events", p)
            self.assertEqual(c.get("/api/nightplan", params={"date": "21/10"}).status_code, 400)
            self.assertEqual(c.post("/api/nightplan/settings", json={"prepare_min": 90}).json()["prepare_min"], 90)
            self.assertEqual(c.post("/api/nightplan/settings", json={"bogus": 1}).status_code, 400)
            self.assertIn("nightplan", c.get("/api/status").json())
        finally:
            f.close()


def _minutes(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return (h if h >= 12 else h + 24) * 60 + m   # night times sort past midnight


if __name__ == "__main__":
    unittest.main()
