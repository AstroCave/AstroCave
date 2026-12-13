"""Remote roof Open / Close with sign-in factors (concept test)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.roofremote import RemoteRoof

PW = "a long enough password"


def iso(t):
    import time as _t
    return _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(t))


class FakeRoofSvc:
    class settings:  # noqa: N801
        url = "http://roof:8090"

    def __init__(self):
        self.posts = []

    def remote_post(self, what, body):
        self.posts.append((what, body))
        return {"ok": True, "would": what} if body.get("dry_run") else {"ok": True, "moving": what}


def controller(**kw):
    c = {"state": "closed", "source": "declared", "end_switches_fitted": False, "moving_s": 0, "rigs_age_s": 5,
         "rigs": [{"name": "pier1", "parked": True, "why": "parked"}, {"name": "pier2", "parked": True, "why": "parked"}],
         "judge": {"ok": True, "why": "both scopes at park, path clear"},
         "remote": {"totp": True, "dry_run": True}}
    c.update(kw)
    return c


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.roof = FakeRoofSvc()
        self.ctl = controller()
        self.now = [1_800_000_000.0]
        self.guardian = [{"state": "clear", "weather": {"rain_rate_in_h": 0.0}, "local": "7 PM", "utc": iso(self.now[0] - 300)}]
        self.station = {"id": "KTEST1", "utc": iso(self.now[0] - 120), "rain_rate_mm": 0.0}
        self.sun = [-30.0]
        self.records, self.alerts = [], []

        def fetch(url):
            if url.endswith("/api/roof"):
                if self.ctl is None:
                    raise OSError("no answer")
                return self.ctl
            return self.guardian
        self.r = RemoteRoof(self.dir, self.roof, fetch_json=fetch,
                            record=lambda *a, **k: self.records.append((a, k)),
                            alert=lambda *a: self.alerts.append(a), clock=lambda: self.now[0],
                            station=lambda: self.station, sun_alt=lambda: self.sun[0])
        self.r.update({"password": PW})
        self.r.update({"enabled": True, "guardian_url": "http://g:8097"})

    def go(self, action="open", pw=PW, code="123456", seen=True, dry=None):
        return self.r.move(action, pw, code, seen, dry)


class Factors(Base):
    def test_off_until_turned_on_and_needs_a_password_first(self):
        r = RemoteRoof(Path(tempfile.mkdtemp()), self.roof, fetch_json=lambda u: self.ctl)
        with self.assertRaises(ValueError):
            r.update({"enabled": True})
        self.assertFalse(r.move("open", PW, "123456", True)["ok"])

    def test_every_factor_is_needed(self):
        self.assertIn("wrong password", self.go(pw="nope")["refused"])
        self.assertIn("6-digit", self.go(code="12a456")["refused"])
        self.assertIn("tick", self.go(seen=False)["refused"])
        self.assertEqual(self.roof.posts, [])

    def test_five_wrong_passwords_lock_it(self):
        for _ in range(5):
            self.go(pw="nope")
        self.assertIn("locked", self.go()["refused"])
        self.now[0] += 15 * 60 + 1
        self.assertTrue(self.go()["ok"])

    def test_password_hash_only_and_change_needs_the_old_one(self):
        self.assertNotIn(PW, (self.dir / "roof" / "remote-password").read_text())
        self.assertEqual(oct((self.dir / "roof" / "remote-password").stat().st_mode & 0o777), "0o600")
        with self.assertRaises(PermissionError):
            self.r.update({"password": "another long password"})
        self.r.update({"password": "another long password", "old_password": PW})

    def test_every_attempt_is_recorded_and_alerted(self):
        self.go(pw="nope")
        self.go()
        self.assertEqual(len(self.records), 2)
        self.assertEqual(len(self.alerts), 2)
        self.assertNotIn(PW, repr(self.records) + repr(self.alerts))
        self.assertNotIn("123456", repr(self.records) + repr(self.alerts))


class Interlock(Base):
    def test_a_dry_run_the_controller_refuses_shows_its_reason(self):
        self.roof.remote_post = lambda what, body: {"ok": False, "would": "refuse: no camera judge installed"}
        out = self.go()
        self.assertFalse(out["ok"])
        self.assertIn("no camera judge", out["refused"])

    def test_dry_run_is_the_default_and_reaches_the_controller_as_one(self):
        out = self.go()
        self.assertTrue(out["ok"] and out["dry_run"])
        what, body = self.roof.posts[-1]
        self.assertTrue(body["dry_run"])
        self.assertEqual(body["totp"], "123456")

    def test_a_real_move_when_dry_runs_are_off(self):
        self.r.update({"dry_run": False})
        out = self.go()
        self.assertTrue(out["ok"])
        self.assertFalse(self.roof.posts[-1][1]["dry_run"])

    def test_dry_run_setting_wins_over_the_page(self):
        out = self.go(dry=False)
        self.assertTrue(out["dry_run"])

    def test_a_rig_not_parked_blocks_a_real_move(self):
        self.r.update({"dry_run": False})
        self.ctl["rigs"][1] = {"name": "pier2", "parked": False, "why": "not parked (alt 46 deg)"}
        out = self.go()
        self.assertFalse(out["ok"])
        self.assertIn("pier2 parked", out["refused"])
        self.assertEqual(self.roof.posts, [])

    def test_cant_tell_blocks(self):
        self.r.update({"dry_run": False})
        self.ctl["rigs"] = self.ctl["rigs"][:1]
        self.assertIn("no word", self.go()["refused"])
        self.ctl = None
        self.assertIn("does not answer", self.go()["refused"])

    def test_switches_optional_for_the_concept_but_judge_required(self):
        self.r.update({"dry_run": False})
        names = {c["name"]: c for c in self.r.checks("open")}
        self.assertFalse(names["end switches"]["blocks"])
        del self.ctl["judge"]
        self.assertIn("camera judge", self.go()["refused"])
        self.r.update({"switches_required": True, "judge_required": False})
        self.assertIn("end switches", self.go()["refused"])

    def test_rain_and_guardian_block_opening_not_closing(self):
        self.r.update({"dry_run": False})
        self.station["rain_rate_mm"] = 1.2
        self.assertIn("no rain", self.go("open")["refused"])
        self.station["rain_rate_mm"] = 0.0
        self.ctl["state"] = "open"
        self.assertTrue(self.go("close")["ok"])
        self.ctl["state"] = "closed"
        self.guardian[0] = {"state": "bad", "weather": {"rain_rate_in_h": 0.0}, "utc": iso(self.now[0] - 300)}
        self.assertIn("sky watcher", self.go("open")["refused"])

    def test_old_controller_never_gets_a_move(self):
        self.ctl["remote"] = {}
        out = self.go()
        self.assertTrue(out["ok"])                      # the dry run still shows every check
        self.assertIn("nothing was sent", out["controller"])
        self.r.update({"dry_run": False})
        self.assertFalse(self.go()["ok"])
        self.assertEqual(self.roof.posts, [])
        self.ctl["remote"] = {"totp": True}             # no dry run on the controller: a dry run is not sent
        self.r.update({"dry_run": True})
        self.go()
        self.assertEqual(self.roof.posts, [])

    def test_controller_in_dry_mode_gets_dry_runs_only(self):
        """acaveroof's flags: mode dry -> dry_run true, totp false (real moves refused there)."""
        self.ctl["remote"] = {"mode": "dry", "dry_run": True, "totp": False}
        self.assertTrue(self.go()["ok"])
        self.assertTrue(self.roof.posts[-1][1]["dry_run"])
        self.r.update({"dry_run": False})
        out = self.go()
        self.assertFalse(out["ok"])
        self.assertIn("not on", out["refused"])
        self.assertEqual(len(self.roof.posts), 1)


if __name__ == "__main__":
    unittest.main()


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class LiveVideo(unittest.TestCase):
    """A live view for a remote phone: HLS through the rig."""

    def setUp(self):
        import http.server
        import threading
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_GET(self):
                if self.path.startswith("/api/stream.m3u8?src=astrocam"):
                    body, ct = b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nhls/playlist.m3u8?id=abc\n", "application/vnd.apple.mpegurl"
                elif self.path.startswith("/api/hls/segment.ts?id=abc"):
                    body, ct = b"TSDATA", "video/mp2t"
                else:
                    self.send_response(404); self.end_headers(); return
                self.send_response(200); self.send_header("Content-Type", ct); self.end_headers(); self.wfile.write(body)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.shutdown)
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.addCleanup(self.f.close)
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)
        port = self.srv.server_address[1]
        self.app.state.roofremote.update({"cameras": [{"name": "Astrocam", "url": f"http://127.0.0.1:{port}/api/frame.jpeg?src=astrocam"}]})

    def test_playlist_and_segment_pass_through_with_the_token(self):
        r = self.c.get("/api/roof/remote/live/0/stream.m3u8?token=TOK")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("hls/playlist.m3u8?id=abc&token=TOK", r.text)
        r = self.c.get("/api/roof/remote/live/0/hls/segment.ts?id=abc&token=TOK")
        self.assertEqual(r.content, b"TSDATA")

    def test_only_stream_files(self):
        for bad in ("config", "streams", "../../etc/passwd", "frame.jpeg"):
            self.assertEqual(self.c.get(f"/api/roof/remote/live/0/{bad}").status_code, 404, bad)
        self.assertEqual(self.c.get("/api/roof/remote/live/5/stream.m3u8").status_code, 404)


class Simpler(Base):
    """Simple sign-in: the password once, then a code only, with no time limit."""

    def test_password_once_then_code_only_no_time_limit(self):
        tok = self.r.unlock(PW)["unlock"]
        self.ctl = controller(state="open")
        self.now[0] += 30 * 24 * 3600                      # a month later: still unlocked
        j = self.r.move("close", "", "123456", True, unlock=tok)
        self.assertTrue(j["ok"], j)
        self.assertEqual(self.roof.posts[-1][1]["totp"], "123456")   # the code still goes to the roof Pi each move

    def test_unlock_needs_the_password_and_counts_wrong_ones(self):
        with self.assertRaises(PermissionError):
            self.r.unlock("nope")
        self.assertEqual(len(self.r.fails), 1)
        j = self.r.move("open", "", "123456", True, unlock="made-up")
        self.assertFalse(j["ok"]); self.assertIn("type the password", j["refused"])
        self.assertEqual(len(self.r.fails), 1)              # an unlock miss is not a wrong password

    def test_unlock_off_when_remote_off_and_lock_forgets(self):
        tok = self.r.unlock(PW)["unlock"]
        self.r.lock_now()
        self.assertFalse(self.r.move("open", "", "123456", True, unlock=tok)["ok"])
        self.r.update({"enabled": False})
        with self.assertRaises(PermissionError):
            self.r.unlock(PW)

    def test_a_new_unlock_replaces_the_old(self):
        old = self.r.unlock(PW)["unlock"]
        new = self.r.unlock(PW)["unlock"]
        self.assertFalse(self.r.move("open", "", "123456", True, unlock=old)["ok"])
        self.assertTrue(self.r.move("open", "", "123456", True, unlock=new)["ok"])

    def test_code_and_seen_still_needed_with_an_unlock(self):
        tok = self.r.unlock(PW)["unlock"]
        self.assertIn("6-digit", self.r.move("open", "", "", True, unlock=tok)["refused"])
        self.assertIn("tick", self.r.move("open", "", "123456", False, unlock=tok)["refused"])

    def test_buttons_give_one_plain_reason(self):
        self.ctl = controller(state="open")
        b = self.r.buttons()
        self.assertFalse(b["open"]["ok"]); self.assertEqual(b["open"]["why"], "The roof is already open")
        self.assertTrue(b["close"]["ok"]); self.assertEqual(b["close"]["why"], "All checks OK")

    def test_one_line_results(self):
        j = self.go("open")
        self.assertTrue(j["say"].startswith("✓ Dry run OK: the roof would have opened"), j["say"])
        self.roof.remote_post = lambda w, b: {"ok": False, "would": "refuse: the roof reads open (declared): a remote "
                                              "open needs it closed; move it at the roof; no camera judge installed"}
        j = self.go("open")
        self.assertEqual(j["say"], "✗ Not moved (dry run): the roof reads open (declared): a remote open needs it "
                                   "closed")
        self.assertIn("wrong password", self.go(pw="nope")["say"])


class StaleSky(Base):
    """By day the Open checks once read the sky watcher's early-morning "bad" sweep as the sky now."""

    def check(self, name):
        return next(c for c in self.r.checks("open") if c["name"] == name)

    def test_by_day_guardian_is_not_used_and_does_not_block(self):
        self.sun[0] = 25.0
        self.guardian[0].update(state="bad", utc=iso(self.now[0] - 7.5 * 3600))
        c = self.check("sky watcher")
        self.assertIsNone(c["ok"]); self.assertFalse(c["blocks"]); self.assertIn("daytime", c["why"])
        self.assertFalse(any(b["name"] == "sky watcher" for b in self.r.blocking(self.r.checks("open"))))

    def test_at_night_a_stale_reading_cannot_tell_and_blocks(self):
        self.guardian[0].update(state="clear", utc=iso(self.now[0] - 3 * 3600))
        c = self.check("sky watcher")
        self.assertIsNone(c["ok"]); self.assertTrue(c["blocks"]); self.assertIn("too old", c["why"])

    def test_at_night_a_fresh_bad_still_blocks(self):
        self.guardian[0].update(state="bad", utc=iso(self.now[0] - 600))
        c = self.check("sky watcher")
        self.assertFalse(c["ok"]); self.assertTrue(c["blocks"])

    def test_rain_comes_from_the_fresh_station_not_an_old_sweep(self):
        self.guardian[0].update(weather={"rain_rate_in_h": 0.3}, utc=iso(self.now[0] - 7 * 3600))
        c = self.check("no rain")
        self.assertTrue(c["ok"]); self.assertIn("station KTEST1", c["why"])
        self.station["rain_rate_mm"] = 0.5
        self.assertFalse(self.check("no rain")["ok"])

    def test_no_fresh_rain_reading_cannot_tell(self):
        self.station["utc"] = iso(self.now[0] - 2 * 3600)
        self.guardian[0]["utc"] = iso(self.now[0] - 2 * 3600)
        c = self.check("no rain")
        self.assertIsNone(c["ok"]); self.assertTrue(c["blocks"])

    def test_closing_never_asks_about_the_sky(self):
        self.ctl["state"] = "open"
        self.sun[0] = -30.0
        self.guardian[0].update(state="bad", utc=iso(self.now[0] - 9 * 3600))
        names = [c["name"] for c in self.r.checks("close")]
        self.assertNotIn("sky watcher", names); self.assertNotIn("no rain", names)
