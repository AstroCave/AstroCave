import unittest

import _path  # noqa: F401
from helpers import MountFixture, wait

try:
    from fastapi.testclient import TestClient
except ImportError:  # FastAPI comes from Debian packages on the Pi; off-device it is optional
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class AppTests(unittest.TestCase):
    def setUp(self, **mount):
        from acave_api.app import create_app
        self.f = MountFixture(**mount)
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_the_page_carries_the_apps_version(self):
        """A page that still said the previous version saw "updated" on every load and reloaded, over and over.
        The page is served with the app's own version; and the file itself is kept in step (the build checks it)."""
        import re as _re
        from acave_api.app import VERSION
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(f"const PAGE_VERSION = '{VERSION}';", r.text)
        self.assertIn("no-cache", r.headers.get("cache-control", ""))
        from pathlib import Path
        import acave_api
        page = (Path(acave_api.__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
        self.assertEqual(_re.search(r"const PAGE_VERSION = '([^']*)';", page).group(1), VERSION)

    def test_index(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("<title>AstroCave</title>", r.text)

    def test_a_report_from_the_mac_needs_no_sudo(self):
        """A Sun log copied with "sudo" can fail; AstroCave writes it itself."""
        import hashlib
        from acave_api.app import create_app
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.data_dir.mkdir()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
        page = b"<html><body>Sun log</body></html>"
        r = self.client.post("/api/reports/upload?folder=Sun/SunLogs&name=SunLog-2026-12-02-pier2.html", content=page)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["sha1"], hashlib.sha1(page).hexdigest())
        self.assertEqual((self.f.cfg.data_dir / "Sun" / "SunLogs" / "SunLog-2026-12-02-pier2.html").read_bytes(), page)
        ok = self.client.post("/api/reports/upload?folder=Sun/2026-12-02&name=sun_x_lucky.tif", content=b"II*\x00")
        self.assertEqual(ok.status_code, 200)
        for folder, name in (("Sun/SunLogs", "../x.html"), ("/etc", "x.html"), ("Sun/2026-12-02", "sun_x.ser"),
                             ("Sun/SunLogs/../..", "x.html"), ("Sun/SunLogs", "x.sh")):
            bad = self.client.post(f"/api/reports/upload?folder={folder}&name={name}", content=b"x")
            self.assertEqual(bad.status_code, 400, (folder, name))
        self.assertEqual(self.client.post("/api/reports/upload?folder=Sun/SunLogs&name=a.html", content=b"").status_code,
                         400)

    def test_the_verified_orientation_routes(self):
        """Set, read, clear the SDO-verified orientation."""
        body = {"pier": "PIER_WEST", "north_deg": 199.7, "mirrored": True, "source": "SDO HMI fit",
                "measured": {"north_deg": 67.6, "mirrored": False}}
        r = self.client.post("/api/solar/picture-verified", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        g = self.client.get("/api/solar/picture-verified").json()
        self.assertEqual(g["saved"]["PIER_WEST"]["north_deg"], 199.7)
        self.assertEqual(self.client.post("/api/solar/picture-verified", json={"north_deg": 1}).status_code, 400)
        self.client.post("/api/solar/picture-verified", json={"clear": True})
        self.assertEqual(self.client.get("/api/solar/picture-verified").json()["saved"], {})

    def test_a_large_file_into_an_event_in_pieces(self):
        """16-bit TIFs (145 MB) are over the 60 MB single upload; they go in pieces, written to disk."""
        from acave_api.app import create_app
        self.f.cfg.data_dir = self.f.tmp / "data"
        self.f.cfg.data_dir.mkdir()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
        data = bytes(range(256)) * 40
        r = self.client.post("/api/gallery/event/upload", json={"event": "2026-11-01 M 33", "name": "M 33.tif",
                                                                "size": len(data)})
        self.assertEqual(r.status_code, 200, r.text)
        uid = r.json()["id"]
        self.assertEqual(self.client.post(f"/api/gallery/event/upload/{uid}?offset=0", content=data[:6000]).json()
                         ["received"], 6000)
        self.assertEqual(self.client.post(f"/api/gallery/event/upload/{uid}?offset=0", content=b"x").status_code, 400)
        self.assertEqual(self.client.get(f"/api/gallery/event/upload/{uid}").json()["received"], 6000)
        self.client.post(f"/api/gallery/event/upload/{uid}?offset=6000", content=data[6000:])
        done = self.client.post(f"/api/gallery/event/upload/{uid}/finish").json()
        self.assertEqual(done["saved"], ["Events/2026-11-01 M 33/M 33.tif"])
        self.assertEqual((self.f.cfg.data_dir / done["saved"][0]).read_bytes(), data)
        self.assertEqual(self.client.post("/api/gallery/event/upload/0123456789abcdef/finish").status_code, 404)

    def test_a_sun_log_is_read_in_the_gallery_without_scripts(self):
        """Sun/SunLogs/*.html showed "No preview for this kind of file"; now read in a sandbox."""
        from acave_api.app import create_app
        self.f.cfg.data_dir = self.f.tmp / "data"
        logs = self.f.cfg.data_dir / "Sun" / "SunLogs"
        logs.mkdir(parents=True)
        (logs / "SunLog-2026-11-09.html").write_text("<title>Sun Log</title><script>alert(1)</script><p>3 groups</p>")
        (logs / "notes.txt").write_text("x")
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
        listed = self.client.get("/api/gallery?folder=Sun/SunLogs").json()["files"]
        self.assertEqual({f["name"]: f["kind"] for f in listed}, {"SunLog-2026-11-09.html": "page", "notes.txt": "other"})
        r = self.client.get("/api/gallery/page?path=Sun/SunLogs/SunLog-2026-11-09.html")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("3 groups", r.text)
        self.assertTrue(r.headers["content-type"].startswith("text/html"))
        csp = r.headers["content-security-policy"]
        self.assertTrue(csp.startswith("sandbox;"))
        self.assertNotIn("allow-scripts", csp)
        self.assertNotIn("script-src", csp)                  # default-src 'none' covers scripts
        self.assertEqual(self.client.get("/api/gallery/page?path=Sun/SunLogs/notes.txt").status_code, 400)
        self.assertGreaterEqual(self.client.get("/api/gallery/page?path=../../etc/passwd.html").status_code, 400)

    def test_processing_hand_off(self):
        """A job for the processing computer by hand (preset from the catalogue), claimed, reported, finished."""
        j = self.client.post("/api/processing/jobs", json={"target": "M 33"}).json()
        self.assertEqual((j["preset"], round(j["ra_hours"], 2)), ("galaxy", 1.56))
        n = self.client.post("/api/processing/jobs", json={"target": "NGC 7000"}).json()
        self.assertEqual(n["preset"], "nebula")
        c = self.client.post("/api/processing/claim", json={"worker": "mac"}).json()["job"]
        self.assertEqual(c["id"], j["id"])
        self.assertEqual(self.client.post(f"/api/processing/jobs/{j['id']}/progress", json={"step": "x"}).status_code, 400)
        self.client.post(f"/api/processing/jobs/{j['id']}/progress", json={"step": "stacking", "progress": 0.3, "token": c["token"]})
        d = self.client.post(f"/api/processing/jobs/{j['id']}/finish", json={"result": "Events/x/M 33.tif", "token": c["token"]}).json()
        self.assertEqual(d["state"], "done")
        self.assertEqual(self.client.post("/api/processing/jobs/nope/cancel").status_code, 404)
        self.assertEqual(len(self.client.get("/api/processing").json()["jobs"]), 2)

    def test_transient_stacks_one_job_per_survey_target(self):
        """Transient stacks as an app job: every enabled survey target, or the named ones."""
        for n in ("M 31", "M 81"):
            self.assertEqual(self.client.post("/api/transients/survey/targets", json={"name": n, "enabled": True}).status_code, 200)
        enabled = [x["name"] for x in self.client.get("/api/transients/survey").json()["targets"] if x["enabled"]]
        r = self.client.post("/api/processing/transient_stacks", json={"since_utc": "2026-12-07T17:00:00Z",
                                                                       "until_utc": "2026-12-11T17:00:00Z"})
        self.assertEqual(r.status_code, 200, r.text)
        jobs = r.json()["jobs"]
        self.assertEqual(sorted(j["target"] for j in jobs), sorted(enabled))
        self.assertTrue(all(j["preset"] == "transients" and j["ra_hours"] is not None for j in jobs))
        self.assertEqual(jobs[0]["params"]["event"], "Transient stacks")
        self.assertRegex(r.json()["label"], r"^\d+-\d+ Dec$")
        one = self.client.post("/api/processing/transient_stacks", json={"since_utc": "2026-12-07T17:00:00Z",
                                                                         "targets": ["M 81"], "label": "M 81 week"}).json()
        self.assertEqual([j["target"] for j in one["jobs"]], ["M 81"])
        self.assertEqual(one["jobs"][0]["params"]["label"], "M 81 week")       # the waiting job takes the new window
        for bad in ({}, {"since_utc": "yesterday"}, {"since_utc": "2026-12-07T17:00:00Z", "until_utc": "2026-12-01T00:00:00Z"},
                    {"since_utc": "2026-12-07T17:00:00Z", "targets": ["no such target"]}):
            self.assertEqual(self.client.post("/api/processing/transient_stacks", json=bad).status_code, 400, bad)

    def test_processing_job_named_as_in_the_plan(self):
        """"NGC 281 Pacman" (a plan's name) found nothing in the catalogue: no position, no nebula preset.
        The designation at the start of the name now finds it."""
        j = self.client.post("/api/processing/jobs", json={"target": "NGC 281 Pacman"}).json()
        self.assertEqual(j["target"], "NGC 281 Pacman")          # the frames are still found by the plan's name
        self.assertEqual((j["preset"], round(j["ra_hours"], 2), round(j["dec_deg"], 1)), ("nebula", 0.88, 56.6))

    def test_processing_job_takes_its_position_from_its_frames(self):
        """The lights' own RA/DEC headers come first; no guessing from the name."""
        from acave_api import fits as fio
        self.f.cfg.data_dir = self.f.tmp / "data"
        d = self.f.cfg.data_dir / "Autorun" / "Light" / "Pacman Nebula deep"
        d.mkdir(parents=True, exist_ok=True)
        cards = [fio.card("SIMPLE", True), fio.card("BITPIX", 16), fio.card("NAXIS", 0), fio.card("RA", 13.25),
                 fio.card("DEC", 56.62), fio.card("OBJECT", "Pacman Nebula deep"), "END".ljust(80)]
        (d / "Light_1.fit").write_bytes("".join(cards).encode().ljust(2880, b" "))
        j = self.client.post("/api/processing/jobs", json={"target": "Pacman Nebula deep"}).json()
        self.assertEqual((round(j["ra_hours"], 3), round(j["dec_deg"], 2)), (0.883, 56.62))
        self.assertEqual(j["preset"], "nebula")                  # NGC 281 found near that position

    def test_mosaic_campaign_through_the_api(self):
        """A mosaic from the catalogue, its panels, tonight's plan, and frames counted from a plan."""
        base = {"field_w_deg": 3.87, "field_h_deg": 2.59, "angle_deg": 0}
        pv = self.client.post("/api/mosaics/preview", json={**base, "target": "IC 1805", "rows": 2, "cols": 2}).json()
        self.assertEqual(len(pv["panels"]), 4)
        c = self.client.post("/api/mosaics", json={**base, "target": "IC 1805", "rows": 2, "cols": 2,
                                                   "goal_hours": 80, "exposure_s": 300}).json()
        self.assertEqual((c["name"], c["hours_left"]), ("IC 1805", 80.0))
        t = self.client.post(f"/api/mosaics/{c['id']}/tonight", json={})
        self.assertEqual(t.status_code, 200, t.text)
        self.assertIn("hours_tonight", t.json())
        self.assertEqual(self.client.post("/api/mosaics/nope/state", json={"state": "paused"}).status_code, 404)
        # a second mosaic, the priority order, one plan for the night, the hours up tonight
        d = self.client.post("/api/mosaics", json={**base, "name": "Second", "ra_hours": 9.5, "dec_deg": 30, "rows": 1,
                                                   "cols": 2, "goal_hours": 4, "exposure_s": 300}).json()
        self.assertEqual(d["priority"], 2)
        self.assertEqual(self.client.post(f"/api/mosaics/{d['id']}/move", json={"step": -1}).json()["priority"], 1)
        st = self.client.get("/api/mosaics").json()
        self.assertEqual([x["name"] for x in st["campaigns"]], ["Second", "IC 1805"])
        self.assertIn("up_tonight_h", st["campaigns"][0])
        ta = self.client.post("/api/mosaics/tonight", json={})
        self.assertEqual(ta.status_code, 200, ta.text)
        self.assertEqual({m["name"] for m in ta.json()["mosaics"]}, {"Second", "IC 1805"})
        self.assertEqual(self.client.post("/api/mosaics/nope/move", json={"step": 1}).status_code, 404)
        self.assertEqual(self.client.post("/api/mosaics", json={**base, "target": "no such thing 123", "goal_hours": 5,
                                                                "exposure_s": 300}).status_code, 400)

    def test_transients_survey_and_search_through_the_api(self):
        """The science-night survey (catalogue names, tonight's plan) and a search job (frames only)."""
        st = self.client.get("/api/transients/survey").json()
        self.assertIn("M 31", [x["name"] for x in st["targets"]])
        r = self.client.post("/api/transients/survey/targets", json={"name": "M 31", "enabled": True})
        self.assertEqual(r.status_code, 200, r.text)
        r = self.client.post("/api/transients/survey/targets", json={"name": "IC 1805", "enabled": True})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertGreater(r.json()["ra_hours"], 2)                    # from the catalogue
        self.assertEqual(self.client.post("/api/transients/survey/targets", json={"name": "no such thing 123"}).status_code, 400)
        t = self.client.post("/api/transients/survey/tonight", json={})
        self.assertEqual(t.status_code, 200, t.text)
        self.assertIn("schedule", t.json())
        self.assertEqual(self.client.delete("/api/transients/survey/targets/IC 1805").status_code, 200)
        self.assertEqual(self.client.delete("/api/transients/survey/targets/IC 1805").status_code, 404)
        self.assertEqual(self.client.post("/api/transients/survey/settings", json={"min_alt_deg": 2}).status_code, 400)
        j = self.client.post("/api/transients/jobs", json={"kind": "search", "frames_target": "M 31"})
        self.assertEqual(j.status_code, 200, j.text)
        self.assertEqual(j.json()["kind"], "search")
        self.assertIn("search", self.client.get("/api/transients").json()["kinds"])

    def test_live_video_is_refused_while_the_camera_records_and_says_why(self):
        """Live video pressed during a Sun recording can break on a driver Alert; it must wait, saying why."""
        from acave_api.solar import Recording
        self.assertEqual(self.client.get("/api/status").json()["video"]["camera_busy"], "")
        solar = self.client.app.state.services["solar"]
        old = solar.rec
        solar.rec = Recording("recording", "sun", 1000, 4.37)
        try:
            self.assertIn("recording the sun", self.client.get("/api/status").json()["video"]["camera_busy"])
            r = self.client.post("/api/camera/video", json={"on": True, "exposure_ms": 2})
            self.assertEqual(r.status_code, 409, r.text)
            self.assertIn("recording the sun", r.json()["detail"])
        finally:
            solar.rec = old
        self.assertEqual(self.client.get("/api/status").json()["video"]["camera_busy"], "")

    def test_the_music_list_is_never_kept_stale(self):
        """The list is not cached (a week's cache left new pieces unheard); the pieces themselves may be."""
        from pathlib import Path
        music = Path(self.f.cfg.state_dir) / "music"            # the rig's own pack, not the package
        music.mkdir(parents=True, exist_ok=True)
        (music / "01.m4a").write_bytes(b"piano")
        (music / "music.json").write_text('[{"file": "01.m4a", "seconds": 60}]')
        r = self.client.get("/klu/music/music.json")
        self.assertEqual((r.status_code, r.headers["cache-control"]), (200, "no-cache"))
        first = r.json()[0]["file"]
        self.assertIn("max-age", self.client.get(f"/klu/music/{first}").headers["cache-control"])
        self.assertEqual(self.client.get("/klu/music/../app.py").status_code, 404)
        self.assertEqual(self.client.get("/api/music").json()["pieces"], 1)

    def test_status(self):
        st = self.client.get("/api/status").json()
        self.assertTrue(st["indi"]["connected"])
        self.assertEqual(st["mount"]["device"], "ZWO AM5")
        self.assertIn("mount", st["devices"])
        self.assertEqual(st["mount"]["limits"]["default_nudge_rate"], "20x")
        self.assertTrue(st["tz"])                       # the Pi's time zone, for the page's clocks
        self.assertIn("satellites", st["gps"])

    def test_a_solar_session_interrupted_by_an_update_is_offered_back(self):
        """An update ends solar mode; the page offers the session back for a while, never by itself."""
        import json as _json
        import time as _time
        f = self.f.cfg.state_dir / "solar-resume.json"
        self.assertIsNone(self.client.get("/api/solar").json()["resume"])
        f.write_text(_json.dumps({"utc": "2026-11-01T15:10:00Z", "at": _time.time(), "from": "0.13.192"}))
        self.assertEqual(self.client.get("/api/solar").json()["resume"]["from"], "0.13.192")
        self.assertFalse(self.client.get("/api/solar").json()["active"])          # offered, not switched on
        self.assertTrue(self.client.post("/api/solar/resume", json={"confirm": False}).json()["ok"])
        self.assertIsNone(self.client.get("/api/solar").json()["resume"])         # "Not now": gone
        self.assertEqual(self.client.post("/api/solar/resume", json={"confirm": True}).status_code, 409)
        # the Sun behind the trees: refused before anything changes, and the offer stays
        f.write_text(_json.dumps({"utc": "2026-11-01T19:44:20Z", "at": _time.time(), "from": "0.13.194"}))
        self.f.mount.describe_target = lambda *a, **k: {"problem": "the target is behind the local horizon"}
        unparked = []
        self.f.mount.unpark = lambda: unparked.append(1)
        r = self.client.post("/api/solar/resume", json={"confirm": True})
        self.assertEqual(r.status_code, 409)
        self.assertIn("behind the local horizon", r.json()["detail"])
        self.assertEqual(unparked, [])
        self.assertFalse(self.client.get("/api/solar").json()["active"])
        self.assertIsNotNone(self.client.get("/api/solar").json()["resume"])
        f.write_text(_json.dumps({"at": _time.time() - 4 * 3600}))
        self.assertIsNone(self.client.get("/api/solar").json()["resume"])         # too old

    def test_solar_orientation_says_when_it_is_not_known(self):
        j = self.client.get("/api/solar/orientation").json()
        self.assertIsNone(j["orientation"])                                        # no solve, no centring yet
        self.assertIn("centre the Sun", j["why"])

    def test_a_sun_measure_that_reads_a_mirror_the_solve_lacks_is_not_used(self):
        # trees across the disk can make the Sun's measure read mirrored (171 deg off the solve)
        sv = self.client.app.state.services
        sv["north"].now = lambda: {"north_deg": 280.0, "east_deg": 10.0, "mirrored": False, "pier": "PIER_WEST",
                                   "source": "plate solve", "solved_utc": "2026-11-02T05:09:40Z"}
        sun = {"north_deg": 126.0, "east_deg": 36.0, "mirrored": True, "pier": None, "this_session": True,
               "measured_utc": "2026-11-10T13:00:42Z", "rotator_deg": 97.0}
        sv["suncentre"].picture = lambda: dict(sun)
        o = self.client.get("/api/solar/orientation").json()["orientation"]
        self.assertFalse(o["mirrored"])
        self.assertFalse(o["checked"])
        self.assertIn("mirror", o["warning"])
        sun["north_deg"] = 101.5                                      # north reversed (the nudge): turned back, 1.5 deg off the solve
        o = self.client.get("/api/solar/orientation").json()["orientation"]
        self.assertTrue(o["checked"])
        self.assertFalse(o["mirrored"])
        self.assertTrue(o["north_nudge_reversed"])
        sun["mirrored"], sun["north_deg"] = False, 302.0             # the same mirror, 2 deg apart: the Sun's wins
        o = self.client.get("/api/solar/orientation").json()["orientation"]
        self.assertTrue(o["checked"])

    def test_sun_watch_endpoints(self):
        w = self.client.get("/api/sunwatch").json()
        self.assertEqual(w["state"], "off")
        self.assertEqual(self.client.post("/api/sunwatch/start", json={}).status_code, 409)   # no words: no watch
        w = self.client.post("/api/sunwatch/settings", json={"hold_s": "20"}).json()
        self.assertEqual(w["settings"]["hold_s"], 20.0)
        self.assertEqual(self.client.post("/api/sunwatch/settings", json={"hold_s": 1}).status_code, 400)
        self.assertEqual(self.client.post("/api/sunwatch/stop").json()["state"], "off")

    def test_worth_a_night_for_a_candidate(self):
        r = self.client.get("/api/transients/survey/candidate/nope/worth")
        self.assertEqual(r.status_code, 400)
        surv = self.client.app.state.services.get("trsurvey")
        if surv is None:
            return
        surv.candidates.append({"id": "t-1", "ra": 10.68, "dec": 41.27, "night": "2026-11-01", "source": "tess",
                                "kinds": ["TESS: supernova"], "flags": ["peak ≈ T 15.0"], "target": "M 31"})
        w = self.client.get("/api/transients/survey/candidate/t-1/worth").json()
        self.assertIn(w["verdict"], ("observe", "not up", "too faint", "unknown"))
        self.assertIn("limit", w)
        r = self.client.post("/api/transients/survey/candidate", json={"id": "t-1", "action": "reshoot", "worth": True})
        if w["verdict"] == "observe":
            self.assertEqual(r.json()["plan_target"]["rows"][0]["count"], w["frames"])
        else:
            self.assertEqual(r.status_code, 400)                     # not worth a night: nothing added

    def test_hidden_nights_and_dismissed_finds_per_object(self):
        """Thin nights are hidden, not deleted; dismissed finds do not come up again."""
        c = self.client
        self.assertEqual(c.post("/api/transients/hidden", json={"target": "M 31", "night": "last year"}).status_code, 422)
        c.post("/api/transients/hidden", json={"target": "M 31", "night": "2025-10-10"})
        r = c.post("/api/transients/hidden", json={"target": "M 31", "night": "2025-10-09", "hidden": True}).json()
        self.assertEqual(r["nights"], ["2025-10-09", "2025-10-10"])
        c.post("/api/transients/hidden", json={"target": "M 31", "night": "2025-10-10", "hidden": False})
        self.assertEqual(c.get("/api/transients/hidden?target=M%2031").json()["nights"], ["2025-10-09"])
        self.assertEqual(c.get("/api/transients/hidden?target=M%2033").json()["nights"], [])
        r = c.post("/api/transients/dismissed", json={"target": "M 33", "points": [{"ra": 23.95, "dec": 30.39, "note": "S1"},
                                                                                 {"ra": "x", "dec": 1}, {"ra": 400, "dec": 0}]})
        self.assertEqual([p["note"] for p in r.json()["points"]], ["S1"])        # bad points dropped
        self.assertEqual(len(c.get("/api/transients/dismissed?target=M%2033").json()["points"]), 1)
        c.post("/api/transients/dismissed", json={"target": "M 33", "points": []})  # undo all
        self.assertEqual(c.get("/api/transients/dismissed?target=M%2033").json()["points"], [])

    def test_the_reference_night_per_object(self):
        """Another reference night can be chosen instead of the default."""
        c = self.client
        self.assertEqual(c.post("/api/transients/reference", json={"target": "M 33", "night": "the deep one"}).status_code, 422)
        self.assertEqual(c.post("/api/transients/reference", json={"night": "2026-11-01"}).status_code, 422)
        self.assertEqual(c.get("/api/transients/reference?target=M%2033").json()["night"], "")       # the search picks
        c.post("/api/transients/reference", json={"target": "M 33", "night": "2026-11-17"})
        self.assertEqual(c.get("/api/transients/reference?target=M%2033").json()["night"], "2026-11-17")
        self.assertEqual(c.get("/api/transients/reference?target=M%2031").json()["night"], "")       # per object
        c.post("/api/transients/reference", json={"target": "M 33", "night": ""})                    # undo
        self.assertEqual(c.get("/api/transients/reference").json()["reference"], {})

    def test_plan_edit_route(self):
        """The page's drag, skip and delete go through /api/sequence/edit (a dry run first)."""
        c = self.client
        c.post("/api/sequence/plan", json={"name": "n", "targets": [{"name": "A", "rows": [{"count": 1, "exposure_s": 1}]},
                                                                    {"name": "B", "rows": [{"count": 1, "exposure_s": 1}]}]})
        r = c.post("/api/sequence/edit", json={"ops": [{"op": "move", "index": 1, "to": 0}], "dry_run": True}).json()
        self.assertEqual([t["name"] for t in r["plan"]["targets"]], ["B", "A"])
        self.assertEqual([t["name"] for t in c.get("/api/sequence").json()["plan"]["targets"]], ["A", "B"])
        c.post("/api/sequence/edit", json={"ops": [{"op": "enabled", "index": 0, "enabled": False}]})
        self.assertFalse(c.get("/api/sequence").json()["plan"]["targets"][0]["enabled"])
        self.assertEqual(c.post("/api/sequence/edit", json={"ops": [{"op": "fly", "index": 0}]}).status_code, 400)

    def test_the_autorun_history_lists_the_night_reports(self):
        """The history of autoruns."""
        import json as _json

        from acave_api.app import create_app
        self.f.cfg.data_dir = self.f.tmp / "data"
        d = self.f.cfg.data_dir / "Reports" / "Nights"
        d.mkdir(parents=True)
        (d / "Night-2026-11-21.json").write_text(_json.dumps({"date": "2026-11-21", "plan": "Orion", "state": "stopped",
            "frames_taken": 26, "frames_planned": 70, "hours": 1.3, "targets": [{"name": "R5C1", "taken": 8, "planned": 10}]}))
        (d / "Night-2026-11-21.html").write_text("<p>report</p>")
        (d / "broken.json").write_text("{")
        c = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
        runs = c.get("/api/sequence/history").json()["runs"]
        self.assertEqual([(r["plan"], r["state"], r["frames_taken"]) for r in runs], [("Orion", "stopped", 26)])
        self.assertEqual(runs[0]["page"], "Reports/Nights/Night-2026-11-21.html")
        self.assertEqual(runs[0]["targets"], [{"name": "R5C1", "taken": 8, "planned": 10}])

    def test_histogram_of_the_last_frame(self):
        r = self.client.get("/api/camera/histogram?source=video")
        self.assertEqual(r.status_code, 404)                  # no video running
        self.assertEqual(self.client.get("/api/camera/histogram?source=sky").status_code, 400)
        import json as _json

        from acave_api.preview import hist_file
        hp = hist_file(self.f.cfg.state_dir / "preview" / "main_camera.jpg")
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(_json.dumps({"full": 65535.0, "bins": 4, "l": [1, 2, 3, 4]}))
        h = self.client.get("/api/camera/histogram").json()
        self.assertEqual((h["source"], h["l"]), ("main", [1, 2, 3, 4]))

    def test_pi_timezone(self):
        import os
        from unittest import mock

        from acave_api.app import pi_timezone
        with mock.patch.dict(os.environ, {"TZ": ":America/New_York"}):
            self.assertEqual(pi_timezone(), "America/New_York")
        with mock.patch.dict(os.environ, {"TZ": ""}), \
                mock.patch("os.path.realpath", return_value="/usr/share/zoneinfo/America/New_York"):
            self.assertEqual(pi_timezone(), "America/New_York")

    def test_power_switch_and_errors(self):
        self.f.server.world.devices["SVBONY PowerBox"]["CONNECTION"].values = {"CONNECT": True, "DISCONNECT": False}
        r = self.client.post("/api/power/dc/3", json={"value": "on"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(("SVBONY PowerBox", "POWER_CHANNELS",
                       {"POWER_CHANNEL_1": False, "POWER_CHANNEL_2": False, "POWER_CHANNEL_3": True,
                        "POWER_CHANNEL_4": False, "POWER_CHANNEL_5": False}), self.f.server.world.log)
        self.assertEqual(self.client.post("/api/power/dc/9", json={"value": "on"}).status_code, 400)
        self.assertEqual(self.client.post("/api/power/dew/1", json={"value": "abc"}).status_code, 400)
        self.assertEqual(self.client.post("/api/power/fan/1", json={"value": "on"}).status_code, 400)

    def test_dew_heater_port_is_not_switched_by_hand(self):
        from acave_api.app import create_app
        from acave_api.dew import DewService
        from fastapi.testclient import TestClient
        self.f.server.world.devices["SVBONY PowerBox"]["CONNECTION"].values = {"CONNECT": True, "DISCONNECT": False}
        self.f.cfg.dew.heater = "dc:5"
        c = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount, DewService(self.f.hub, self.f.cfg)))
        r = c.post("/api/power/dc/5", json={"value": "off"})
        self.assertEqual(r.status_code, 409)
        self.assertIn("dew heater", r.text)
        self.assertEqual(c.post("/api/power/dc/4", json={"value": "on"}).status_code, 200)
        r = c.post("/api/dew", json={"mode": "fixed", "percent": 40})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["mode"], "fixed")
        self.assertEqual(c.post("/api/dew", json={"mode": "max"}).status_code, 400)
        self.assertEqual(c.get("/api/status").json()["dew"]["heater"], "dc:5")
        self.assertIsNone(self.client.get("/api/status").json()["dew"]["heater"])  # no dew service

    def test_mount_flow(self):
        c = self.client
        self.assertEqual(c.post("/api/mount/park").status_code, 409)  # nothing saved yet
        r = c.post("/api/mount/park-position")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(c.post("/api/mount/nudge", json={"direction": "north", "seconds": 0.5}).status_code, 409)
        self.assertEqual(c.post("/api/mount/unpark").status_code, 200)
        r = c.post("/api/mount/nudge", json={"direction": "north", "seconds": 0.5, "rate": "60x"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(c.post("/api/mount/nudge", json={"direction": "north", "seconds": 9}).status_code, 400)
        self.assertEqual(c.post("/api/mount/park").status_code, 200)
        wait(lambda: self.f.mount.op.state != "running", what="park")
        st = c.get("/api/mount").json()
        self.assertEqual(st["operation"]["state"], "done", st["operation"])
        self.assertTrue(st["park"]["at_park"])
        self.assertEqual(c.post("/api/mount/stop").status_code, 200)

    def test_choosing_the_data_drive_is_accepted(self):
        """A request checked against two clock reads was always 'too old'."""
        from unittest import mock as _m
        import test_diskprep
        import itertools
        import time as _time
        clock = _m.Mock(wraps=_time)
        clock.time.side_effect = itertools.count(1e9, 0.001).__next__   # every read a little later (as on a Pi)
        with _m.patch("acave_api.diskprep.lsblk", return_value=test_diskprep.TREE), \
                _m.patch("acave_api.app.time", clock):
            r = self.client.post("/api/storage/use", json={"disk": "/dev/sdb", "erase": False})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertTrue((self.f.cfg.state_dir / "storage.proposed").exists())
            r = self.client.post("/api/storage/use", json={"disk": "/dev/mmcblk0", "erase": False})
            self.assertEqual(r.status_code, 400)
            self.assertIn("system", r.text)

    def test_spectra_endpoints(self):
        """The Spectra card's calls answer on an empty rig."""
        st = self.client.get("/api/spectra").json()
        self.assertEqual((st["job"]["state"], st["results"], st["calibrations"]), ("idle", [], []))
        self.assertIn("H alpha", [b["name"] for b in st["balmer"]])
        self.assertEqual(self.client.get("/api/spectra/scan").json(), {"targets": []})
        self.assertEqual(self.client.get("/api/spectra/result/nothing").status_code, 400)
        self.assertEqual(self.client.post("/api/spectra/stack", json={"folder": "../..", "group": "x"}).status_code, 400)

    def test_rig_name(self):
        """The rig's alias, kept and handed to acave-tls."""
        self.assertEqual(self.client.get("/api/rigname").json()["alias"], "")
        r = self.client.post("/api/rigname", json={"alias": "pier1", "domain": "home.arpa"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["names"], ["pier1", "pier1.home.arpa"])
        self.assertEqual((self.f.cfg.state_dir / "tls-names").read_text(), "pier1\npier1.home.arpa\n")
        self.assertEqual(self.client.post("/api/rigname", json={"alias": "west obs"}).status_code, 400)

    def test_events_websocket(self):
        with self.client.websocket_connect("/api/events") as ws:
            msg = ws.receive_json()
        self.assertIn("mount", msg)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class TokenTests(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_token_required(self):
        self.assertEqual(self.client.get("/api/status").status_code, 401)
        self.assertEqual(self.client.get("/api/status", headers={"Authorization": "Bearer nope"}).status_code, 401)
        self.assertEqual(self.client.get("/api/status", headers={"Authorization": "Bearer s3cret"}).status_code, 200)
        self.assertEqual(self.client.get("/api/status?token=s3cret").status_code, 200)
        self.assertEqual(self.client.get("/").status_code, 200)  # the page itself loads; it asks for the token

    def test_the_processing_companion_downloads_from_the_page(self):
        """The page says "install AstroCave Processing", so the rig hands out the
        companion of its own release (token needed, no caches inside)."""
        import io
        import tarfile
        self.assertEqual(self.client.get("/api/processing/companion.tar.gz").status_code, 401)
        r = self.client.get("/api/processing/companion.tar.gz", headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("astrocave-processing-", r.headers["content-disposition"])
        names = tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz").getnames()
        self.assertTrue(any(n.endswith("/acave_processing/__main__.py") for n in names), names[:5])
        self.assertTrue(any(n.endswith("/README.md") for n in names))
        self.assertFalse([n for n in names if "__pycache__" in n or n.endswith(".pyc")])

    def test_a_processing_computer_pairs_and_its_key_opens_only_processing(self):
        """A computer joins with the code from the page; its key takes jobs of the kinds it is set to,
        reports in, and is refused everything else on the rig."""
        rig = {"Authorization": "Bearer s3cret"}
        self.assertEqual(self.client.post("/api/processing/pair", json={"code": "123456"}).status_code, 400)  # none open
        code = self.client.post("/api/processing/computers/pairing", json={}, headers=rig).json()["code"]
        self.assertEqual(self.client.post("/api/processing/computers/pairing", json={}).status_code, 401)  # page only
        p = self.client.post("/api/processing/pair", json={"code": code, "name": "Studio PC", "pixinsight": "1.8.9-2"})
        self.assertEqual(p.status_code, 200, p.text)
        key = {"Authorization": "Bearer " + p.json()["key"]}
        hb = self.client.post("/api/processing/heartbeat", json={"state": "idle", "threads": 24}, headers=key)
        self.assertEqual(hb.json()["settings"]["presets"], ["galaxy", "nebula", "mosaic", "sun", "halpha", "moon", "transients"])
        self.assertEqual(self.client.post("/api/processing/heartbeat", json={}, headers=rig).status_code, 401)
        # only the kinds of job it takes
        self.client.post("/api/processing/jobs", json={"target": "M 33", "preset": "galaxy"}, headers=rig)
        cid = p.json()["id"]
        self.client.post(f"/api/processing/computers/{cid}", json={"presets": ["mosaic"]}, headers=rig)
        self.assertIsNone(self.client.post("/api/processing/claim", json={}, headers=key).json()["job"])
        self.client.post(f"/api/processing/computers/{cid}", json={"presets": ["galaxy"]}, headers=rig)
        job = self.client.post("/api/processing/claim", json={}, headers=key).json()["job"]
        self.assertEqual((job["target"], job["worker"]), ("M 33", "Studio PC"))
        self.assertEqual(self.client.get("/api/gallery", headers=key).status_code, 200)
        # nothing else
        for m, path in (("post", "/api/mount/park"), ("get", "/api/status"), ("post", "/api/processing/settings"),
                        ("get", "/api/processing/computers")):
            self.assertEqual(getattr(self.client, m)(path, **({"json": {}} if m == "post" else {}), headers=key).status_code, 403, path)
        st = self.client.get("/api/processing/computers", headers=rig).json()["computers"][0]
        self.assertEqual((st["name"], st["threads"], st["online"]), ("Studio PC", 24, True))
        self.assertEqual(self.client.delete(f"/api/processing/computers/{cid}", headers=rig).status_code, 200)
        self.assertEqual(self.client.post("/api/processing/heartbeat", json={}, headers=key).status_code, 401)   # key gone

    def test_websocket_token(self):
        from starlette.websockets import WebSocketDisconnect
        with self.assertRaises(WebSocketDisconnect), self.client.websocket_connect("/api/events") as ws:
            ws.receive_json()
        with self.client.websocket_connect("/api/events?token=s3cret") as ws:
            self.assertIn("mount", ws.receive_json())


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class TlsTests(unittest.TestCase):
    """https with the Pi's own certificate authority: its certificate is public, the page shows what it covers."""

    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        tls = self.f.tmp / "tls"
        tls.mkdir()
        (tls / "ca.crt").write_text("-----BEGIN CERTIFICATE-----\nQXN0cm9DYXZl\n-----END CERTIFICATE-----\n")
        (tls / "server.crt").write_text("x")
        (tls / "server.names").write_text("DNS:astrocave\nDNS:astrocave.local\nIP:10.0.0.1\n")
        self.f.cfg.server.tls_dir = str(tls)
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_certificate_is_public_and_described(self):
        r = self.client.get("/tls/astrocave-ca.crt")              # no password: a new device needs it first
        self.assertEqual(r.status_code, 200)
        self.assertIn("BEGIN CERTIFICATE", r.text)
        self.assertEqual(r.headers["content-type"], "application/x-x509-ca-cert")
        self.assertEqual(self.client.get("/api/tls").status_code, 401)
        t = self.client.get("/api/tls?token=s3cret").json()
        self.assertTrue(t["https"] and t["ca"])
        self.assertEqual(t["fingerprint"][:5], "93:64")                # SHA-256 of the DER bytes, colon-separated
        self.assertEqual(t["covers"], ["DNS:astrocave", "DNS:astrocave.local", "IP:10.0.0.1"])


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class ClockTests(unittest.TestCase):
    """A Pi without a clock battery, internet or GPS: the page's device may set its clock (root applies it)."""

    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_request_holds_the_difference(self):
        import json
        import time
        from unittest import mock
        unsynced = mock.Mock(stdout="no\n")  # this test's computer may keep its own time
        with mock.patch("subprocess.run", return_value=unsynced):
            c = self.client.get("/api/clock").json()
            r = self.client.post("/api/clock/set", json={"device_utc_ms": (time.time() + 3600) * 1000})
        self.assertLess(abs(c["utc_ms"] / 1000 - time.time()), 5)
        self.assertEqual(r.status_code, 200, r.text)
        req = json.loads((self.f.cfg.state_dir / "clock.proposed").read_text())
        self.assertAlmostEqual(req["offset_s"], 3600, delta=5)               # the Pi is an hour behind
        self.assertEqual(self.client.post("/api/clock/set", json={"device_utc_ms": "noon"}).status_code, 400)


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class PrefsTests(unittest.TestCase):
    """After an update the page must not come back in Celsius; the unit is kept on the AstroCave."""

    def setUp(self):
        from acave_api.app import create_app
        self.f = MountFixture()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_unit_is_kept_for_every_browser(self):
        self.assertEqual(self.client.get("/api/prefs").json(), {"temp_unit": None})
        self.assertEqual(self.client.post("/api/prefs", json={"temp_unit": "F"}).json()["temp_unit"], "F")
        self.assertEqual(self.client.get("/api/status").json()["prefs"], {"temp_unit": "F"})
        self.assertEqual(self.client.post("/api/prefs", json={"temp_unit": "K"}).status_code, 400)


class AbsoluteFormTests(unittest.TestCase):
    def test_full_url_request_target_is_routed(self):
        import asyncio

        from acave_api.app import AbsoluteFormPath
        seen = []

        async def inner(scope, receive, send):
            seen.append((scope["path"], scope["raw_path"]))

        mw = AbsoluteFormPath(inner)
        for path in ("ws://192.168.1.14:8080/api/events", "http://acave.local/", "/api/status"):
            asyncio.run(mw({"type": "websocket", "path": path, "raw_path": path.encode()}, None, None))
        self.assertEqual(seen, [("/api/events", b"/api/events"), ("/", b"/"), ("/api/status", b"/api/status")])


class ConfigTests(unittest.TestCase):
    def test_example_loads(self):
        from acave_api import config
        cfg = config.load(_path.EXAMPLE, _path.DEVICES_EXAMPLE)
        self.assertFalse(cfg.mount.home_is_safe)
        self.assertEqual(cfg.server.port, 8080)
        self.assertIn("1440x", cfg.mount.nudge_rates)   # fast manual moves (checked against the Sun)

    def test_bad_values(self):
        import tempfile
        from pathlib import Path

        from acave_api import config
        from acave_devices.errors import ConfigError
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "api.toml"
            for body in ('[mount]\nmax_nudge_s = 60\n', '[mount]\nbogus = 1\n', '[mount]\ndefault_nudge_rate = "3000x"\n'):
                p.write_text(body)
                with self.assertRaises(ConfigError, msg=body):
                    config.load(p, _path.DEVICES_EXAMPLE)


if __name__ == "__main__":
    unittest.main()
