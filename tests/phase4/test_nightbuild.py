"""Plan tonight: the transient survey's block placed by the forecast, the mosaics around it."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

import _path  # noqa: F401
from acave_api.nightbuild import build
from acave_devices.errors import ConfigError

T0 = datetime(2026, 11, 17, 23, 0, tzinfo=timezone.utc)   # dark at 23:00 UTC, four hours of night
T1 = T0 + timedelta(hours=4)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def survey(due=3, block_min=20, up=lambda t: True):
    """A survey planner: ``due`` targets of ``block_min`` minutes each, back to back from the start when up."""
    calls = []

    def tonight(a, b):
        calls.append((a, b))
        sched, t = [], a
        for i in range(due):
            e = t + timedelta(minutes=block_min)
            if e > b or not up(t):
                break
            sched.append({"name": f"G{i}", "start_utc": iso(t), "end_utc": iso(e), "frames": 10, "exposure_s": 60})
            t = e
        targets = [{"name": s["name"], "ra_hours": 1.0, "dec_deg": 30.0, "end_utc": s["end_utc"],
                    "rows": [{"kind": "light", "filter": 3, "exposure_s": 60, "count": 10}]} for s in sched]
        return {"plan": {"targets": targets}, "schedule": sched, "skipped": [],
                "note": "" if sched else "no survey target is due and up tonight"}
    tonight.calls = calls
    return tonight


def mosaics(active=True):
    def tonight_all(a, b):
        if not active:
            return {"plan": {"targets": []}, "note": "no mosaic has a panel up tonight"}
        return {"plan": {"targets": [{"name": f"Panel {a:%H%M}", "group": "Mosaic X", "end_utc": iso(b),
                                      "rows": [{"kind": "light", "filter": 2, "exposure_s": 300,
                                                "count": int((b - a).total_seconds() // 300)}]}]}, "note": ""}
    return tonight_all


def cloud(fn):
    return lambda t: fn((t - T0).total_seconds() / 3600)


def unfiltered_survey():
    inner = survey()

    def tonight(a, b):
        out = inner(a, b)
        for t in out["plan"]["targets"]:
            for r in t["rows"]:
                r["filter"] = None
        return out
    return tonight


class AdvisorRules(unittest.TestCase):
    """The advisor's plan follows the chats' rules: purposes, the transient filter."""

    def test_every_target_says_what_it_is_for(self):
        out = build(T0, T1, survey(), mosaics(), cloud(lambda h: 2))
        got = {t["name"]: t["purpose"] for t in out["plan"]["targets"]}
        self.assertTrue(got)
        for name, purpose in got.items():
            self.assertEqual(purpose, "Transient" if name.startswith("G") else "Image", name)

    def test_unfiltered_transient_rows_get_the_uv_ir_slot(self):
        out = build(T0, T1, unfiltered_survey(), mosaics(), cloud(lambda h: 2), survey_filter=3)
        rows = [r for t in out["plan"]["targets"] if t["purpose"] == "Transient" for r in t["rows"]]
        self.assertTrue(rows)
        self.assertEqual({r["filter"] for r in rows}, {3})

    def test_no_uv_ir_slot_is_said_out_loud(self):
        out = build(T0, T1, unfiltered_survey(), mosaics(), cloud(lambda h: 2))
        self.assertTrue(any("no filter" in n for n in out["notes"]))


class Placement(unittest.TestCase):
    def test_clear_all_night_puts_transients_in_the_middle(self):
        out = build(T0, T1, survey(), mosaics(), cloud(lambda h: 2))
        self.assertEqual(out["transients"]["placement"], "middle")
        kinds = [b["kind"] for b in out["blocks"]]
        self.assertEqual(kinds, ["mosaic", "transients", "transients", "transients", "mosaic"])
        self.assertEqual(out["plan"]["options"]["end_action"], "park")
        self.assertEqual(out["plan"]["options"]["start_utc"], iso(T0 - timedelta(minutes=5)))   # 5 min for prep
        self.assertEqual(out["weather"]["forecast"], "yes")

    def test_cloud_coming_in_puts_them_first(self):
        out = build(T0, T1, survey(), mosaics(), cloud(lambda h: 5 if h < 1.5 else 90))
        self.assertEqual(out["transients"]["placement"], "first")
        self.assertEqual(out["blocks"][0]["kind"], "transients")
        self.assertIn("forecast cloud", out["transients"]["why"])

    def test_clearing_late_puts_them_last(self):
        out = build(T0, T1, survey(), mosaics(), cloud(lambda h: 95 if h < 2.8 else 5))
        self.assertEqual(out["transients"]["placement"], "last")
        self.assertEqual(out["blocks"][-1]["kind"], "transients")

    def test_targets_up_only_early_go_first_even_when_clear(self):
        up = lambda t: t < T0 + timedelta(hours=1)  # noqa: E731 - setting in the west
        out = build(T0, T1, survey(up=up), mosaics(), cloud(lambda h: 0))
        self.assertEqual(out["transients"]["placement"], "first")
        self.assertEqual(len(out["transients"]["targets"]), 3)

    def test_no_forecast_goes_in_the_middle(self):
        out = build(T0, T1, survey(), mosaics(), None)
        self.assertEqual(out["transients"]["placement"], "middle")
        self.assertEqual(out["weather"]["forecast"], "none")


class Filling(unittest.TestCase):
    def test_nothing_due_gives_the_night_to_the_mosaics(self):
        out = build(T0, T1, survey(due=0), mosaics(), cloud(lambda h: 0))
        self.assertEqual(out["transients"]["placement"], "none")
        self.assertEqual([b["kind"] for b in out["blocks"]], ["mosaic"])
        self.assertEqual(out["plan"]["targets"][0]["end_utc"], iso(T1))

    def test_no_mosaics_and_nothing_due_says_so(self):
        out = build(T0, T1, survey(due=0), mosaics(active=False), None)
        self.assertEqual(out["plan"]["targets"], [])
        self.assertIn("nothing to image", out["note"])

    def test_a_short_night_is_refused(self):
        with self.assertRaises(ConfigError):
            build(T0, T0 + timedelta(minutes=10), survey(), mosaics())

    def test_the_survey_block_ends_where_the_mosaics_start_again(self):
        out = build(T0, T1, survey(), mosaics(), cloud(lambda h: 0))
        tr = out["transients"]
        after = out["plan"]["targets"][-1]
        self.assertEqual(after["name"], "Panel " + tr["end_utc"][11:13] + tr["end_utc"][14:16])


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
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)

    def tearDown(self):
        self.f.close()

    def test_plan_tonight_is_worked_out_without_loading(self):
        r = self.c.get("/api/plan/tonight", params={"until": "23:59"})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        for k in ("plan", "window", "weather", "transients", "blocks", "prelims"):
            self.assertIn(k, j)
        # What to do before the plan starts, ending with the roof words
        self.assertTrue(any("start checks" in x for x in j["prelims"]))
        self.assertIn("roof is open", j["prelims"][-1])
        self.assertEqual(self.c.get("/api/plan/tonight", params={"until": "8pm"}).status_code, 400)

    def test_astronomical_dusk_to_dawn_is_inside_the_nautical_night(self):
        """Dusk till dawn as an option, named with the right twilight terms."""
        n = self.c.get("/api/plan/tonight", params={"twilight": "nautical"})
        a = self.c.get("/api/plan/tonight", params={"twilight": "astronomical"})
        self.assertEqual(n.status_code, 200, n.text)
        self.assertEqual(n.json()["window"]["twilight"], "nautical")
        if a.status_code == 200:   # (where the Sun gets 18 deg down tonight)
            wn, wa = n.json()["window"], a.json()["window"]
            self.assertEqual(wa["twilight"], "astronomical")
            self.assertGreaterEqual(wa["start_utc"], wn["start_utc"])
            self.assertLessEqual(wa["end_utc"], wn["end_utc"])
            self.assertLess(wa["hours"], wn["hours"])
        else:
            self.assertIn("no astronomical dark", a.text)
        self.assertEqual(self.c.get("/api/plan/tonight", params={"twilight": "civil"}).status_code, 400)

    def test_no_twilight_named_stays_nautical_as_before(self):
        r = self.c.get("/api/plan/tonight")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["window"]["twilight"], "nautical")

    def test_the_assistant_reaches_cooler_on_but_never_the_cooler_switch(self):
        h = {"Authorization": f"Bearer {self.app.state.assistant_key}"}
        self.assertEqual(self.c.post("/api/camera/cooler", headers=h, json={"on": False}).status_code, 403)
        r = self.c.post("/api/camera/cooler-on", headers=h, json={"target_f": 70})
        self.assertEqual(r.status_code, 400)   # allowed through, and the set point checked: -40 to 50 F
        self.assertEqual(self.c.get("/api/plan/tonight", headers=h).status_code, 200)


if __name__ == "__main__":
    unittest.main()
