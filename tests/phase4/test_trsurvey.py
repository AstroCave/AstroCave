"""Transients survey on the rig: which targets a science night gives time to, and the search job after each look."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api import astro
from acave_api.trsurvey import MIN_LOOK_FRAMES, SUGGESTED, Survey
from acave_devices.errors import ConfigError

SITE = (40.0, -86.0)
DUSK = datetime(2026, 11, 7, 0, 0, tzinfo=timezone.utc)    # 7 pm local in early November
DAWN = datetime(2026, 11, 7, 11, 0, tzinfo=timezone.utc)
NOW = DUSK.timestamp()


class Jobs:
    def __init__(self, fail_for=()):
        self.made, self.fail_for = [], set(fail_for)

    def create(self, kind, frames_target, obj, ra_deg=None, dec_deg=None, since=None):
        if frames_target in self.fail_for:
            raise ConfigError("queue full")
        j = {"id": f"j{len(self.made)}", "kind": kind, "frames_target": frames_target, "object": obj}
        if kind == "verify":
            j.update(ra_deg=ra_deg, dec_deg=dec_deg, since=since)
        self.made.append(j)
        return j


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.now = NOW
        self.jobs = Jobs()
        self.s = self.make()

    def make(self, horizon=None):
        return Survey(Path(self.d.name), lambda: SITE, horizon, self.jobs, clock=lambda: self.now)

    def on(self, *names):
        for n in names:
            self.s.put({"name": n, "enabled": True})


class TheList(Base):
    def test_first_start_suggests_the_galaxies_switched_off(self):
        st = self.s.status()
        self.assertEqual([t["name"] for t in st["targets"]], [n for n, _, _ in SUGGESTED])
        self.assertFalse(any(t["enabled"] for t in st["targets"]))
        self.assertEqual(self.s.tonight(DUSK, DAWN)["schedule"], [], "nothing is planned until the user turns it on")

    def test_put_validates_and_keeps_the_frames_name(self):
        t = self.s.put({"name": "NGC 891 / edge-on!", "ra_hours": 2.376, "dec_deg": 42.35})
        self.assertEqual(t["name"], "NGC 891  edge-on".replace("  ", " "))
        with self.assertRaises(ConfigError):
            self.s.put({"name": "X"})                      # new, no position
        with self.assertRaises(ConfigError):
            self.s.put({"name": "M 31", "frames": 2})        # a look needs 3 frames
        with self.assertRaises(ConfigError):
            self.s.put({"name": "M 31", "every_days": 0})

    def test_saved_and_read_back_and_a_bad_file_kept_aside(self):
        self.on("M 31")
        self.s.update_settings({"min_alt_deg": 35, "filter": 2})
        again = self.make()
        self.assertTrue(again._get("M 31").enabled)
        self.assertEqual((again.settings.min_alt_deg, again.settings.filter), (35, 2))
        (Path(self.d.name) / "survey.json").write_text("{not json")
        fresh = self.make()
        self.assertTrue(list(Path(self.d.name).glob("survey.bad-*.json")))
        self.assertEqual(len(fresh.targets), len(SUGGESTED))

    def test_settings_checked(self):
        for bad in ({"min_alt_deg": 5}, {"filter": 0}, {"filter": 21}):
            with self.assertRaises(ConfigError):
                self.s.update_settings(bad)
        self.assertIsNone(self.s.update_settings({"filter": ""})["filter"])


class Tonight(Base):
    def test_each_due_target_once_up_the_whole_block(self):
        self.on("M 31", "M 33", "M 81")
        out = self.s.tonight(DUSK, DAWN)
        names = [x["name"] for x in out["schedule"]]
        self.assertEqual(sorted(names), ["M 31", "M 33", "M 81"])
        lat, lon = SITE
        for x in out["schedule"]:
            t = self.s._get(x["name"])
            a, b = (datetime.fromisoformat(x[k].replace("Z", "+00:00")) for k in ("start_utc", "end_utc"))
            for w in (a, a + (b - a) / 2, b):
                self.assertGreaterEqual(astro.altaz_j2000(t.ra_hours, t.dec_deg, w, lat, lon)[0], 30.0 - 1e-6)
            self.assertAlmostEqual((b - a).total_seconds(), 12 * 300 + 120, delta=1)
        ends = [x["end_utc"] for x in out["schedule"]]
        starts = [x["start_utc"] for x in out["schedule"]][1:]
        self.assertTrue(all(s >= e for e, s in zip(ends, starts)), "blocks do not overlap")
        p = out["plan"]
        self.assertEqual([t["name"] for t in p["targets"]], names)
        self.assertEqual(p["targets"][0]["rows"][0]["count"], 12)
        self.assertIsNone(p["targets"][0]["rows"][0]["filter"], "no filter chosen: the wheel is left alone")

    def test_not_due_and_not_up_are_explained(self):
        self.on("M 31", "M 101")   # M 101 is low in the evening, up only before dawn in November
        self.s._get("M 31").last_look = self.now - 1 * 86400
        out = self.s.tonight(DUSK, DUSK + timedelta(hours=3))
        why = {x["name"]: x["why"] for x in out["skipped"]}
        self.assertIn("due in 2.0 days", why["M 31"])
        self.assertIn("not up", why["M 101"])
        self.assertIn("switched off", why["M 33"])
        self.assertEqual(out["schedule"], [])

    def test_most_overdue_goes_first(self):
        self.on("M 31", "M 33")
        self.s._get("M 31").last_look = self.now - 4 * 86400    # 1 day overdue of 3
        self.s._get("M 33").last_look = self.now - 9 * 86400    # 6 days overdue
        out = self.s.tonight(DUSK + timedelta(hours=2), DAWN)
        self.assertEqual(out["schedule"][0]["name"], "M 33")

    def test_the_horizon_counts(self):
        self.on("M 31")
        blocked = self.make(horizon=lambda az: 89.0)
        out = blocked.tonight(DUSK, DAWN)
        self.assertEqual(out["schedule"], [])

    def test_a_filter_goes_into_every_row(self):
        self.on("M 31")
        self.s.update_settings({"filter": 1})
        self.assertEqual(self.s.tonight(DUSK, DAWN)["plan"]["targets"][0]["rows"][0]["filter"], 1)

    def test_no_site_or_no_night(self):
        with self.assertRaises(ConfigError):
            Survey(Path(self.d.name), lambda: None, None, self.jobs).tonight(DUSK, DAWN)
        with self.assertRaises(ConfigError):
            self.s.tonight(DAWN, DUSK)


class AfterThePlan(Base):
    def test_a_look_moves_on_and_queues_a_search(self):
        self.on("M 31", "M 33")
        made = self.s.record({"M 31": {"frames": 12}, "M 33": {"frames": MIN_LOOK_FRAMES - 1}, "M 42": {"frames": 30}})
        self.assertEqual([(j["kind"], j["frames_target"]) for j in made], [("search", "M 31")])
        self.assertEqual(self.s._get("M 31").last_look, self.now)
        self.assertEqual(self.s._get("M 31").last_job, "j0")
        self.assertEqual(self.s._get("M 33").last_look, 0.0, "two frames is not a look")
        self.assertEqual(json.loads((Path(self.d.name) / "survey.json").read_text())["targets"][0]["looks"], 1)

    def test_auto_search_off_still_counts_the_look(self):
        self.on("M 31")
        self.s.update_settings({"auto_search": False})
        self.assertEqual(self.s.record({"M 31": {"frames": 12}}), [])
        self.assertEqual(self.s._get("M 31").looks, 1)

    def test_one_failed_job_does_not_lose_the_others(self):
        self.jobs.fail_for = {"M 31"}
        self.on("M 31", "M 33")
        made = self.s.record({"M 31": {"frames": 12}, "M 33": {"frames": 12}})
        self.assertEqual([j["frames_target"] for j in made], ["M 33"])


class LiveNight(Base):
    """Searches while the night goes on, candidates, re-shoots, the morning report."""

    def setUp(self):
        super().setUp()
        self.later = []
        self.s.later = lambda secs, fn: self.later.append((secs, fn))

    def test_a_block_queues_its_search_later_and_the_plan_end_does_not_repeat_it(self):
        self.on("M 31")
        run = {"M 31": {"frames": 12, "since_utc": "2026-11-07T00:10:00Z"}}
        self.assertEqual(self.s.record(run, live=True), [])
        self.assertEqual(len(self.later), 1)
        self.assertGreaterEqual(self.later[0][0], 60)                 # the last frames reach the NAS first
        self.later[0][1]()
        self.assertEqual([j["frames_target"] for j in self.jobs.made], ["M 31"])
        self.assertEqual(self.s.record(run), [])                      # the plan's end: already searched
        self.assertEqual(self.s._get("M 31").looks, 1)
        self.assertEqual(len(self.s.record({"M 31": {"frames": 12, "since_utc": "2026-11-09T00:00:00Z"}})), 1)  # next run

    def result(self, *sources, newest="2026-11-07"):
        return {"nights": {"2026-11-01": {"searched": True}, newest: {"searched": True}, "2026-11-08": {"searched": False}},
                "sources": list(sources)}

    def src(self, **kw):
        base = {"ra": 10.68, "dec": 41.27, "identified": False, "poor_only": False, "nights": ["2026-11-07"],
                "max_sigma": 9.1, "rank": 1, "flags": [], "spots": [{"night": "2026-11-07", "kind": "new"}]}
        base.update(kw)
        return base

    def test_only_unidentified_changes_on_the_newest_night_are_candidates(self):
        alarms = []
        self.s.on_candidate = alarms.append
        job = {"id": "abc", "kind": "search", "frames_target": "M 31"}
        new = self.s.review(job, self.result(
            self.src(),                                                    # yes
            self.src(ra=10.7, identified=True),                            # known (VSX, asteroid): no
            self.src(ra=10.71, poor_only=True),                            # only on poor nights: no
            self.src(ra=10.72, nights=["2026-11-01"])))                    # an older night: no
        self.assertEqual([(c["target"], c["kinds"], c["state"]) for c in new], [("M 31", ["new"], "new")])
        self.assertEqual(len(alarms), 1)
        self.assertEqual(self.s.review(job, self.result(self.src())), [])   # the same job again: no repeat
        self.assertEqual(len(self.s.status()["candidates"]), 1)
        self.assertEqual(self.s.review({"id": "f", "kind": "follow"}, self.result(self.src())), [])

    def test_a_newer_search_settles_stale_candidates(self):
        """The rig used to keep listing M 77 / NGC 891 spots that later searches found false. A newer
        search of the same target that looked at the candidate's night again decides it."""
        a = {"id": "old", "kind": "search", "frames_target": "M 31"}
        self.assertEqual(len(self.s.review(a, self.result(self.src(), self.src(ra=10.9), self.src(ra=11.1)))), 3)
        b = {"id": "new", "kind": "search", "frames_target": "M 31"}
        known = self.src(ra=10.9, identified=True, known=[{"name": "TW Tri"}])
        gone = self.src(ra=11.1, dismissed=True)
        self.s.review(b, self.result(known, gone, newest="2026-11-07"))   # 10.68 not found again
        c = {round(x["ra"], 2): x for x in self.s.candidates}
        self.assertEqual(c[10.68]["state"], "not confirmed")
        self.assertIn("new", c[10.68]["rechecked"]["why"])
        self.assertEqual(c[11.1]["state"], "dismissed")
        self.assertEqual(c[10.9]["state"], "new")                           # real, kept: named
        self.assertIn("known: TW Tri", c[10.9]["flags"])
        self.assertEqual([x["ra"] for x in self.s.status()["candidates"]], [10.9])
        # a search that did not look at that night again decides nothing
        self.s.review(a, self.result(self.src(ra=12.0)))
        d = {"id": "other", "kind": "search", "frames_target": "M 31"}
        self.s.review(d, {"nights": {"2026-11-09": {"searched": True}}, "sources": []})
        self.assertEqual(next(x for x in self.s.candidates if round(x["ra"], 1) == 12.0)["state"], "new")

    def test_one_night_changes_are_flagged_until_a_second_night(self):
        a = {"id": "s1", "kind": "search", "frames_target": "M 31"}
        c = self.s.review(a, self.result(self.src()))[0]
        self.assertIn("one night only: a second night decides it", c["flags"])
        b = {"id": "s2", "kind": "search", "frames_target": "M 31"}
        self.s.review(b, self.result(self.src(nights=["2026-11-06", "2026-11-07"])))
        c = self.s.status()["candidates"][0]
        self.assertEqual(c["nights_seen"], 2)
        self.assertNotIn("one night only: a second night decides it", c["flags"])

    def test_one_alarm_per_search_not_one_per_candidate(self):
        """A search of M 81 gave 22 candidates: 22 alarms (and, with phone alerts, 22 messages)."""
        alarms = []
        self.s.on_candidate = alarms.append
        job = {"id": "m81", "kind": "search", "frames_target": "M 81"}
        new = self.s.review(job, self.result(*[self.src(ra=148 + k / 10) for k in range(5)]))
        self.assertEqual(len(new), 5)
        self.assertEqual(len(alarms), 1)
        self.assertEqual(alarms[0]["also"], 4)

    def test_the_same_find_from_another_search_is_listed_once(self):
        """41 lines were 23 finds, every M 81 and M 101 find listed once per search of the target."""
        a = {"id": "s1", "kind": "search", "frames_target": "M 81"}
        b = {"id": "s2", "kind": "search", "frames_target": "M 81"}
        self.assertEqual(len(self.s.review(a, self.result(self.src(), self.src(ra=10.9)))), 2)
        nudged = self.src(ra=10.68 + 1.0 / 3600, max_sigma=20.0, nights=["2026-11-06", "2026-11-07"])   # 1" off
        self.assertEqual(self.s.review(b, self.result(nudged, self.src(ra=10.9))), [])
        listed = self.s.status()["candidates"]
        self.assertEqual(len(listed), 2)
        first = next(c for c in listed if abs(c["ra"] - 10.68) < 0.01)
        self.assertEqual((first["job"], first["sigma"], first["nights_seen"]), ("s2", 20.0, 2))   # the newest search
        # dismissed stays dismissed when a later search finds it again; another target's star is its own
        self.s.candidate(first["id"], "dismiss")
        self.assertEqual(self.s.review({"id": "s3", "kind": "search", "frames_target": "M 81"}, self.result(self.src())), [])
        self.assertEqual(len(self.s.review({"id": "s4", "kind": "search", "frames_target": "M 82"}, self.result(self.src()))), 1)
        self.assertEqual(sum(c["state"] == "dismissed" for c in self.make().candidates), 1)

    def test_reshoot_gives_a_plan_target_and_dismiss_clears_the_list(self):
        self.on("M 31")
        c = self.s.review({"id": "abc", "kind": "search", "frames_target": "M 31"}, self.result(self.src()))[0]
        out = self.s.candidate(c["id"], "reshoot")
        t = out["plan_target"]
        self.assertEqual(t["name"], "M 31")
        self.assertEqual(t["rows"][0]["count"], 6)
        self.assertEqual([x["state"] for x in self.s.status()["candidates"]], ["reshoot"])   # still listed
        c2 = self.s.review({"id": "def", "kind": "search", "frames_target": "M 31"}, self.result(self.src(ra=10.9)))[0]
        self.s.candidate(c2["id"], "dismiss")
        self.assertEqual(self.make().candidates[-1]["state"], "dismissed")  # kept across restarts
        with self.assertRaises(ConfigError):
            self.s.candidate(c2["id"], "launch")

    def test_the_morning_report(self):
        self.on("M 31", "M 33")
        self.s.record({"M 31": {"frames": 12}})
        self.s.review({"id": "j0", "kind": "search", "frames_target": "M 31"}, self.result(self.src()))
        rep = self.s.night(self.now - 3600, [{"id": "j0", "state": "done", "summary": {"searched": 5}}])
        self.assertEqual([l["name"] for l in rep["looked"]], ["M 31"])
        self.assertEqual(rep["looked"][0]["search"]["state"], "done")
        self.assertEqual(len(rep["candidates"]), 1)


class TessCandidates(Base):
    """The best unmatched TESS candidates join the list, marked TESS, with no alarm."""

    def row(self, ra=210.9, score=0.95, status="UNKNOWN near galaxy (M101)"):
        return {"ra": ra, "dec": 54.3, "sector": 48, "mjd_peak": 59650.5, "peak_tmag_diff": 15.2,
                "peak_sigma_ap": 22.4, "class_guess": "slow rise (SN/TDE/nova-like)", "real_score": score, "status": status}

    def test_review(self):
        alarms = []
        self.s.on_candidate = alarms.append
        job = {"id": "t1", "kind": "tess", "frames_target": "M 101"}
        rows = [self.row(), self.row(ra=211.0, score=0.5), self.row(ra=211.1, status="known: SN 2023ixf"),
                self.row(ra=211.2, score=None)] + [self.row(ra=212 + k / 10) for k in range(8)]
        new = self.s.review(job, {"candidates": rows})
        self.assertEqual(len(new), 5, "at most five per TESS search, only unmatched ones scored 0.8 and up")
        c = new[0]
        self.assertEqual((c["source"], c["target"], c["night"], c["sigma"]), ("tess", "M 101", "2022-03-12", 22.4))
        self.assertEqual(c["kinds"], ["TESS: slow rise (SN/TDE/nova-like)"])
        self.assertIn("TESS sector 48", c["flags"])
        self.assertEqual(alarms, [], "past events: no alarm")
        self.assertEqual(self.s.review(job, {"candidates": rows}), [], "the same job again: no repeat")
        self.assertEqual(len(self.s.status()["candidates"]), 5)
        plan = self.s.candidate(c["id"], "reshoot")["plan_target"]
        self.assertEqual(plan["name"], "M 101")



class PlanHookup(Base):
    """The TESS follow-up, step 3: a re-shoot from "Worth a night?" framed on the candidate, and the
    Verify that queues itself once the frames are in."""

    def setUp(self):
        super().setUp()
        self.later = []
        self.s.later = lambda secs, fn: self.later.append((secs, fn))
        row = {"ra": 210.9, "dec": 54.3, "sector": 48, "mjd_peak": 59650.5, "peak_tmag_diff": 15.2,
               "peak_sigma_ap": 22.4, "class_guess": "slow rise", "real_score": 0.95, "status": "UNKNOWN"}
        self.c = self.s.review({"id": "t1", "kind": "tess", "frames_target": "M 101"}, {"candidates": [row]})[0]

    def test_worth_frames_on_the_candidate_until_dawn(self):
        w = {"verdict": "observe", "frames": 40, "text": "worth a look"}
        t = self.s.candidate(self.c["id"], "reshoot", worth=w, end_utc="2026-11-07T11:00:00Z")["plan_target"]
        self.assertEqual((t["name"], t["end_utc"]), ("M 101", "2026-11-07T11:00:00Z"))
        self.assertAlmostEqual(t["ra_hours"], 210.9 / 15.0)           # the candidate itself, not the field's middle
        self.assertEqual(t["dec_deg"], 54.3)
        self.assertEqual((t["rows"][0]["count"], t["rows"][0]["exposure_s"]), (40, 60.0))

    def test_not_worth_it_is_refused(self):
        with self.assertRaises(ConfigError):
            self.s.candidate(self.c["id"], "reshoot", worth={"verdict": "too faint", "text": "too faint"})
        self.assertEqual(self.s.status()["candidates"][0]["state"], "new")   # nothing changed

    def test_verify_queues_itself_after_the_block_once(self):
        self.s.candidate(self.c["id"], "reshoot")
        self.assertEqual(self.s.reshot({"M 33": {"frames": 6, "since_utc": "r1"}}), [])   # another target
        self.assertEqual(self.s.reshot({"M 101": {"frames": 6, "since_utc": "r1"}}), [self.c["id"]])
        self.assertEqual(self.s.reshot({"M 101": {"frames": 6, "since_utc": "r1"}}), [])   # the plan's end: same run
        self.assertEqual(len(self.later), 1)
        self.assertGreaterEqual(self.later[0][0], 60)                   # the frames reach the archive first
        self.assertEqual(self.jobs.made, [])
        self.later[0][1]()
        j = self.jobs.made[0]
        self.assertEqual((j["kind"], j["frames_target"], j["since"], j["ra_deg"]), ("verify", "M 101", "2022-03-12", 210.9))
        c = self.make().candidates[-1]                                   # kept across restarts
        self.assertEqual((c["state"], c["verify_after"]["job"]), ("verifying", j["id"]))
        self.assertEqual(self.s.reshot({"M 101": {"frames": 6, "since_utc": "r2"}}), [])   # verified already

    def test_dismissed_meanwhile_or_never_shot_queues_nothing(self):
        self.s.candidate(self.c["id"], "reshoot")
        self.assertEqual(self.s.reshot({"M 101": {"frames": 0, "since_utc": "r1"}}), [])   # skipped: no frames
        self.s.reshot({"M 101": {"frames": 6, "since_utc": "r1"}})
        self.s.candidate(self.c["id"], "dismiss")
        self.later[0][1]()
        self.assertEqual(self.jobs.made, [])
        self.assertEqual(self.s.status()["candidates"], [])



class NightFilter(unittest.TestCase):
    """A blank survey filter shot through Raw; now the broadband night filter."""

    def test_broadband_slot(self):
        from acave_api.trsurvey import broadband_slot
        self.assertEqual(broadband_slot(["LPro", "AntT", "UV-IR", "Dark", "Raw"]), 3)
        self.assertEqual(broadband_slot(["L", "R", "G", "B", "Ha"]), 1)
        self.assertEqual(broadband_slot(["Dark", "UV/IR"]), 2)
        self.assertIsNone(broadband_slot(["Raw", "Dark"]))
        self.assertIsNone(broadband_slot([]))


if __name__ == "__main__":
    unittest.main()
