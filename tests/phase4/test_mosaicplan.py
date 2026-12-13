"""Mosaics: the grid on the sky, campaigns of many hours, and each night's plan."""
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import _path  # noqa: F401
from acave_api import astro
from acave_api.mosaicplan import Mosaics, grid_for, panel_centres
from acave_devices.errors import ConfigError

FW, FH = 3.87, 2.59     # a 71 mm refractor + 2600MC field


class GeometryTests(unittest.TestCase):
    def test_a_2x2_steps_by_the_field_less_the_overlap(self):
        p = {x["name"]: x for x in panel_centres(2.55, 61.2, 2, 2, FW, FH, 0.22, 0.0)}
        sep = lambda a, b: astro.separation_deg(p[a]["ra_hours"], p[a]["dec_deg"], p[b]["ra_hours"], p[b]["dec_deg"])
        self.assertAlmostEqual(sep("R1C1", "R1C2"), FW * 0.78, delta=0.02)
        self.assertAlmostEqual(sep("R1C1", "R2C1"), FH * 0.78, delta=0.02)
        self.assertGreater(p["R2C1"]["dec_deg"], p["R1C1"]["dec_deg"])       # row 2 above (north, north up)
        self.assertGreater(p["R1C2"]["ra_hours"], p["R1C1"]["ra_hours"])     # column 2 east
        mid_ra = sum(x["ra_hours"] for x in p.values()) / 4
        self.assertAlmostEqual(mid_ra, 2.55, delta=0.01)

    def test_the_camera_angle_turns_the_grid(self):
        p = {x["name"]: x for x in panel_centres(5.0, 0.0, 2, 1, FW, FH, 0.2, 90.0)}
        # turned 90 deg: the frame's height (the row direction) lies east-west, so the rows differ in RA only,
        # by the field's height less the overlap (as the Framing view draws the frame at that angle)
        self.assertAlmostEqual(p["R2C1"]["dec_deg"], p["R1C1"]["dec_deg"], delta=0.01)
        self.assertAlmostEqual(abs(p["R2C1"]["ra_hours"] - p["R1C1"]["ra_hours"]) * 15, FH * 0.8, delta=0.02)

    def test_sized_to_an_object_and_limits(self):
        self.assertEqual(grid_for(1.0, 1.0, FW, FH), (1, 1))
        self.assertEqual(grid_for(6.0, 4.0, FW, FH), (2, 2))      # 2 x 2 covers 6.9 x 4.6 deg
        self.assertEqual(grid_for(6.5, 4.5, FW, FH), (3, 3))      # + 10 % margin no longer fits
        with self.assertRaises(ConfigError):
            panel_centres(1, 1, 8, 1, FW, FH)
        with self.assertRaises(ConfigError):
            panel_centres(1, 1, 2, 2, 0, 0)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.site = (45.0, -70.0)
        self.horizon = lambda az: 0.0
        self.m = Mosaics(self.d, lambda: self.site, lambda az: self.horizon(az))
        self.c = self.m.create({"name": "IC 1805", "ra_hours": 2.55, "dec_deg": 61.2, "rows": 2, "cols": 2,
                                "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 80, "exposure_s": 300, "filter": 1})

    def night(self):
        return datetime(2026, 11, 15, 23, 0, tzinfo=timezone.utc), datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)

    def test_overlap_check_from_the_centring_solve(self):
        """A panel's overlap with its neighbours, checked when the plan centres it."""
        from acave_api.mosaicplan import _deproject
        p = self.c["panels"][0]
        name = self.c["panel_names"][0]
        ang = self.c["angle_deg"]
        # right where it was planned, at the planned angle: fine, nothing to say
        self.assertEqual(self.m.centred(name, {"ra_hours": p["ra_hours"], "dec_deg": p["dec_deg"], "rotation_deg": ang}), "")
        chk = self.m.status()["campaigns"][0]["panels"][0]["check"]
        self.assertEqual(chk["verdict"], "ok")
        self.assertAlmostEqual(chk["overlap_left"], 0.22, places=2)
        # 20 % of a field off along the frame's width: a gap risk, said in the plan log
        ra, dec = _deproject(0.20 * FW, 0.0, p["ra_hours"], p["dec_deg"])
        warn = self.m.centred(name, {"ra_hours": ra, "dec_deg": dec, "rotation_deg": ang})
        self.assertIn("gap", warn)
        self.assertEqual(self.m.status()["campaigns"][0]["panels"][0]["check"]["verdict"], "gap risk")
        # on target but the camera turned 8 deg: tight
        warn = self.m.centred(name, {"ra_hours": p["ra_hours"], "dec_deg": p["dec_deg"], "rotation_deg": ang + 8})
        self.assertIn("camera angle +8.0 deg off", warn)
        # turned 180 deg covers the same sky: fine
        self.assertEqual(self.m.centred(name, {"ra_hours": p["ra_hours"], "dec_deg": p["dec_deg"], "rotation_deg": ang + 180}), "")
        # not a panel: nothing
        self.assertEqual(self.m.centred("M 31", {"ra_hours": 0.7, "dec_deg": 41.3}), "")

    def test_flats_reminder_once_there_are_frames(self):
        self.assertEqual(self.m.status()["campaigns"][0]["flats_reminder"], "")
        self.m.record({self.c["panel_names"][0]: {"frames": 5}})
        self.assertIn("flats", self.m.status()["campaigns"][0]["flats_reminder"])

    def test_80_hours_is_20_a_panel_and_tonight_spreads_it(self):
        self.assertEqual((self.c["rows"], self.c["cols"], self.c["hours_left"]), (2, 2, 80.0))
        t = self.m.tonight(self.c["id"], *self.night())
        names = {x["name"] for x in t["plan"]["targets"]}
        self.assertEqual(names, {"IC 1805 R1C1", "IC 1805 R1C2", "IC 1805 R2C1", "IC 1805 R2C2"})   # every panel gets time
        counts = {}
        for x in t["plan"]["targets"]:
            counts[x["name"]] = counts.get(x["name"], 0) + x["rows"][0]["count"]
            self.assertEqual((x["rows"][0]["exposure_s"], x["rows"][0]["filter"]), (300, 1))   # one setup for all
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 8)                    # balanced
        self.assertGreater(t["hours_tonight"], 6)
        self.assertTrue(t["nights_left"] and t["nights_left"] >= 8)

    def test_a_panel_behind_the_trees_waits_and_the_rest_continue(self):
        self.horizon = lambda az: 90.0   # everything hidden
        t = self.m.tonight(self.c["id"], *self.night())
        self.assertEqual(t["plan"]["targets"], [])
        self.assertIn("season", t["note"])

    def test_frames_count_and_the_goal_hands_on(self):
        done = []
        self.m.on_complete = done.append
        small = self.m.create({"name": "Small", "ra_hours": 5.0, "dec_deg": 20.0, "rows": 1, "cols": 2,
                               "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 1, "exposure_s": 300})
        self.m.record({"Small R1C1": {"frames": 6}, "Small R1C2": {"frames": 3}, "unrelated": {"frames": 9}})
        self.assertEqual(self.m.status()["campaigns"][0]["hours_done"], 0.75)
        self.assertEqual(done, [])
        self.m.record({"Small R1C2": {"frames": 3}})
        self.assertEqual([d["name"] for d in done], ["Small"])
        again = Mosaics(self.d, lambda: self.site)            # kept across restarts
        self.assertEqual({c["name"]: c["state"] for c in again.status()["campaigns"]}, {"IC 1805": "active", "Small": "done"})
        with self.assertRaises(ConfigError):
            self.m.tonight(small["id"], *self.night())

    def test_names_goals_and_pause(self):
        with self.assertRaises(ConfigError):
            self.m.create({"name": "IC 1805", "ra_hours": 2.5, "dec_deg": 61, "rows": 1, "cols": 1,
                           "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 5, "exposure_s": 300})
        with self.assertRaises(ConfigError):
            self.m.create({"name": "X", "ra_hours": 2.5, "dec_deg": 61, "rows": 1, "cols": 1,
                           "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 5000, "exposure_s": 300})
        self.m.set_state(self.c["id"], "paused")
        with self.assertRaises(ConfigError):
            self.m.tonight(self.c["id"], *self.night())

    def test_qa_fixes(self):
        """Names as the sequence saves them, no plan past the goal, a dark start, no short tail."""
        m = self.m.create({"name": "Heart & Soul", "ra_hours": 2.6, "dec_deg": 61, "rows": 1, "cols": 2,
                           "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 3, "exposure_s": 300})
        self.assertEqual(m["name"], "Heart Soul")
        self.assertEqual(m["panel_names"], ["Heart Soul R1C1", "Heart Soul R1C2"])
        start, end = self.night()
        t = self.m.tonight(m["id"], start, end - timedelta(minutes=2) + timedelta(minutes=0))
        per = {}
        for x in t["plan"]["targets"]:
            per[x["name"]] = per.get(x["name"], 0) + x["rows"][0]["count"]
        self.assertEqual(per, {"Heart Soul R1C1": 18, "Heart Soul R1C2": 18})          # 1.5 h each, never more
        self.assertEqual(t["plan"]["options"]["start_utc"], start.strftime("%Y-%m-%dT%H:%M:%SZ"))
        for x in t["plan"]["targets"]:   # every block holds its frames before its end
            self.assertLessEqual(x["rows"][0]["count"] * 300, 3600 * 11)
        tiny = self.m.tonight(m["id"], start, start + timedelta(minutes=3))           # no room for one frame
        self.assertEqual(tiny["plan"]["targets"], [])

    def test_each_mosaic_has_its_own_folder_and_old_ones_keep_theirs(self):
        """A mosaic's panels together in Autorun/Light/Mosaic <name>/, so several mosaics stay apart and
        the processing computer finds each panel; mosaics made before keep their loose folders and their "1-2" names."""
        self.assertEqual(self.c["folder"], "Mosaic IC 1805")
        self.assertEqual(self.c["panel_dirs"][0], "Autorun/Light/Mosaic IC 1805/IC 1805 R1C1")
        t = self.m.tonight(self.c["id"], *self.night())
        self.assertTrue(all(x["group"] == "Mosaic IC 1805" for x in t["plan"]["targets"]))
        import json
        raw = json.loads((self.d / "mosaics.json").read_text())
        for c in raw["campaigns"]:                                    # a record from before: no folder, no priority
            c.pop("folder"); c.pop("priority")
            for p in c["panels"]:
                p["name"] = p["name"].replace("R", "").replace("C", "-")
        (self.d / "mosaics.json").write_text(json.dumps(raw))
        old = Mosaics(self.d, lambda: self.site).status()["campaigns"][0]
        self.assertEqual(old["panel_dirs"][0], "Autorun/Light/IC 1805 1-1")
        self.assertEqual(old["priority"], 1)

    def test_priority_order_and_grouping(self):
        b = self.m.create({"name": "B", "ra_hours": 5.5, "dec_deg": 20, "rows": 1, "cols": 2,
                           "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 4, "exposure_s": 300})
        c = self.m.create({"name": "C", "ra_hours": 9.0, "dec_deg": 20, "rows": 1, "cols": 1,
                           "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 4, "exposure_s": 300})
        names = lambda: [x["name"] for x in self.m.status()["campaigns"]]
        self.assertEqual(names(), ["IC 1805", "B", "C"])                     # planned, by priority
        self.m.move(c["id"], -1)
        self.assertEqual(names(), ["IC 1805", "C", "B"])
        self.m.record({"B R1C1": {"frames": 2}})                             # B under way: in progress comes first
        self.assertEqual(names(), ["B", "IC 1805", "C"])
        self.m.set_state(self.c["id"], "paused")
        self.assertEqual(names(), ["B", "C", "IC 1805"])                     # paused after the planned ones
        self.m.delete(c["id"])
        self.assertEqual(sorted(x["priority"] for x in self.m.status()["campaigns"]), [1, 2])

    def test_one_night_for_several_mosaics_by_priority(self):
        """The night goes to the first mosaic in priority that is up: a lower one gets the hours the higher ones
        cannot use. Circumpolar IC 1805 first takes the whole night; with the later-rising one first, that one gets
        the hours it is up and IC 1805 the rest."""
        late = self.m.create({"name": "Late", "ra_hours": 9.5, "dec_deg": 30, "rows": 1, "cols": 2,
                              "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 40, "exposure_s": 300})
        t = self.m.tonight_all(*self.night())
        by = {m["name"]: m["hours_tonight"] for m in t["mosaics"]}
        self.assertGreater(by["IC 1805"], 9)
        self.assertEqual(by["Late"], 0.0)
        self.m.move(late["id"], -1)
        t2 = self.m.tonight_all(*self.night())
        by2 = {m["name"]: m["hours_tonight"] for m in t2["mosaics"]}
        self.assertGreater(by2["Late"], 2)
        self.assertGreater(by2["IC 1805"], 2)
        names = [x["name"] for x in t2["plan"]["targets"]]
        self.assertTrue(names[0].startswith("IC 1805"))                     # the evening, before Late is up
        self.assertTrue(names[-1].startswith("Late"))
        self.assertEqual({x["group"] for x in t2["plan"]["targets"]}, {"Mosaic IC 1805", "Mosaic Late"})
        self.assertEqual(t2["plan"]["name"], "Mosaics tonight")
        up = self.m.up_tonight(*self.night())
        self.assertGreater(up[self.c["id"]], up[late["id"]])                # circumpolar: up all night

    def test_a_record_that_cannot_be_read_is_kept_aside(self):
        (self.d / "mosaics.json").write_text("{ not json")
        m = Mosaics(self.d, lambda: self.site)
        self.assertEqual(m.status()["campaigns"], [])
        self.assertTrue(list(self.d.glob("mosaics.bad-*.json")))



class MoonFilterTests(unittest.TestCase):
    """Nebula panels go to AntT with a bright Moon up, each filter its own
    stack ("<mosaic> AntT <panel>" in "Mosaic <mosaic> AntT"), never two filters in one stack."""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.m = Mosaics(self.d, lambda: (45.0, -70.0), lambda az: 0.0)
        self.c = self.m.create({"name": "IC 1805", "ra_hours": 2.55, "dec_deg": 61.2, "rows": 2, "cols": 2,
                                "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 80, "exposure_s": 180, "filter": 1})
        self.a = datetime(2026, 11, 15, 23, 0, tzinfo=timezone.utc)
        self.b = datetime(2026, 11, 16, 10, 0, tzinfo=timezone.utc)
        self.rise = datetime(2026, 11, 16, 4, 0, tzinfo=timezone.utc)
        self.slot = lambda c: (2, 300.0, "AntT")

    def plan(self):
        return self.m.tonight_all(self.a, self.b, moon_bright=lambda t: t >= self.rise, moon_slot=self.slot)

    def test_moon_blocks_go_to_the_antt_stack_and_dark_ones_to_the_mosaics_own(self):
        tg = self.plan()["plan"]["targets"]
        self.assertTrue(tg)
        kinds = set()
        for t in tg:
            r, end = t["rows"][0], datetime.fromisoformat(t["end_utc"].replace("Z", "+00:00"))
            self.assertEqual(t["purpose"], "Image")
            if r["filter"] == 2:
                self.assertEqual(r["exposure_s"], 300.0)
                self.assertTrue(t["name"].startswith("IC 1805 AntT R"), t["name"])
                self.assertEqual(t["group"], "Mosaic IC 1805 AntT")
                self.assertGreater(end, self.rise)
            else:
                self.assertEqual((r["filter"], r["exposure_s"], t["group"]), (1, 180, "Mosaic IC 1805"))
                self.assertNotIn("AntT", t["name"])
                self.assertLessEqual(end, self.rise)
            kinds.add(r["filter"])
        self.assertEqual(kinds, {1, 2})

    def test_one_stack_one_filter(self):
        seen = {}
        for t in self.plan()["plan"]["targets"]:
            f = t["rows"][0]["filter"]
            self.assertEqual(seen.setdefault(t["name"], f), f, t["name"])

    def test_no_moon_filter_keeps_the_mosaics_own(self):
        out = self.m.tonight_all(self.a, self.b, moon_bright=lambda t: True, moon_slot=lambda c: None)
        self.assertEqual({t["rows"][0]["filter"] for t in out["plan"]["targets"]}, {1})

    def test_the_antt_stack_counts_apart_and_the_furthest_behind_goes_first(self):
        n0 = self.c["panel_names"][0]
        p0 = self.m.campaigns[0].panels[0]
        self.m.record({"IC 1805 AntT " + p0.name: {"frames": 10, "seconds": 3000.0, "filters": {"2": 3000.0}},
                       n0: {"frames": 5, "seconds": 900.0, "filters": {"1": 900.0}}})
        self.assertEqual(p0.seconds, 900.0)                       # the mosaic's goal counts its own filter only
        self.assertEqual(p0.filter_s, {"2": 3000.0, "1": 900.0})
        first_antt = next(t for t in self.plan()["plan"]["targets"] if t["rows"][0]["filter"] == 2)
        self.assertNotEqual(first_antt["name"], "IC 1805 AntT " + p0.name)   # it has the most AntT already

    def test_another_mosaics_panel_is_never_credited(self):
        other = self.m.create({"name": "IC 1805 AntT", "ra_hours": 2.55, "dec_deg": 61.2, "rows": 2, "cols": 2,
                               "field_w_deg": FW, "field_h_deg": FH, "goal_hours": 80, "exposure_s": 300, "filter": 2})
        self.m.record({other["panel_names"][0]: {"frames": 4, "seconds": 1200.0, "filters": {"2": 1200.0}}})
        self.assertEqual(self.m.campaigns[0].panels[0].filter_s, {})

    def test_backfill_reads_the_frames_once_and_keeps_it(self):
        calls = []
        def scan(c, p):
            calls.append(p.name)
            return {"1": 720.0, "2": 600.0} if p.name == c.panels[1].name else {}
        self.assertEqual(self.m.backfill_filters(scan), 1)
        self.assertEqual(self.m.backfill_filters(scan), 0)
        self.assertEqual(len(calls), 4)                           # read once per panel
        again = Mosaics(self.d, lambda: (45.0, -70.0), lambda az: 0.0)
        self.assertEqual(again.campaigns[0].panels[1].filter_s, {"1": 720.0, "2": 600.0})
        c = again.campaigns[0]
        self.assertEqual(c.variant_dir(c.panels[0], "AntT"),
                         f"Autorun/Light/Mosaic IC 1805 AntT/IC 1805 AntT {c.panels[0].name}")
