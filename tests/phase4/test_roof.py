"""Roll-off roof: it moves only with the mount parked and when confirmed; Go To waits for a fully open roof."""

from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.roof import RoofService
from acave_devices.errors import ConfigError, DeviceError
from helpers import MountFixture

URL = "http://roof.test:8090"
CODE = "123456"   # the authenticator code the fake roof Pi takes (each once, as the real one)


class FakeController:
    """The roof controller at the gate opener: answers GET /api/roof, takes open / close / stop."""

    def __init__(self):
        self.state, self.calls, self.down = "closed", [], False
        self.codes, self.used, self.remote_mode = {CODE, "654321"}, set(), "dry"

    def __call__(self, method, url, body, headers, timeout):
        if self.down:
            raise DeviceError("the roof controller does not answer (timed out)")
        if "/api/roof/remote/" in url:   # the code check (a dry run: no relay)
            self.calls.append(("CODE", url.rsplit("/", 1)[-1], body, headers))
            if self.remote_mode == "off":
                raise DeviceError("the roof controller refused: remote moves are switched off on the roof Pi")
            if not body.get("dry_run"):
                raise AssertionError("the panel's code check must be a dry run")
            code = str(body.get("totp"))
            if code not in self.codes or code in self.used:
                raise DeviceError("the roof controller refused: wrong, old or already used authenticator code")
            self.used.add(code)
            return {"ok": True, "would": url.rsplit("/", 1)[-1]}
        self.calls.append((method, url.rsplit("/", 1)[-1], body, headers))
        if method == "POST":
            what = url.rsplit("/", 1)[-1]
            if what == "declare":   # a person's word; nothing moves
                self.state = body["state"]
                return {"ok": True}
            self.state = {"open": "opening", "close": "closing", "stop": "stopped"}[what]
            return {"ok": True}
        return {"state": self.state, "open_switch": self.state == "open", "closed_switch": self.state == "closed",
                "error": ""}

    def posts(self):
        return [(c[1], c[2], c[3]) for c in self.calls if c[0] == "POST"]


class Roof(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now, self.parked = 1000.0, True
        self.ctl = FakeController()
        self.r = RoofService(Path(self.tmp.name), lambda: self.parked, http=self.ctl, clock=lambda: self.now)
        self.r.update_settings({"enabled": True, "url": URL + "/", "travel_s": 40, "password": "s3cret"})

    def tearDown(self):
        self.tmp.cleanup()

    def test_off_until_set_up(self):
        r = RoofService(Path(self.tmp.name) / "other", lambda: True, http=self.ctl)
        self.assertEqual(r.state(), "off")
        self.assertEqual(r.goto_block(), "")                      # no roof controller: Go To as before
        self.assertIsNone(r.brief())
        with self.assertRaises(DeviceError):
            r.open(True)

    def test_settings_and_the_password_kept_private(self):
        st = self.r.status()
        self.assertEqual(st["settings"]["url"], URL)
        self.assertTrue(st["password_set"])
        self.assertNotIn("s3cret", str(st))
        self.assertEqual(stat.S_IMODE(self.r.secret.stat().st_mode), 0o600)
        with self.assertRaises(ConfigError):
            self.r.update_settings({"url": "10.0.0.5"})
        with self.assertRaises(ConfigError):
            self.r.update_settings({"travel_s": 1})
        with self.assertRaises(ConfigError):
            self.r.update_settings({"colour": "red"})

    def test_rigs_the_user_checked_go_to_the_controller(self):
        """A rig under the roof that is off cannot say it is parked; the person's check goes along."""
        self.r._poll()
        self.r.open(True, checked=["pier2"], code=CODE)
        what, body, _ = self.ctl.posts()[-1]
        self.assertEqual((what, body), ("open", {"mount_parked": True, "checked": ["pier2"]}))

    def test_open_then_go_to_is_allowed(self):
        self.r._poll()
        self.assertEqual(self.r.state(), "closed")
        self.assertIn("closed", self.r.goto_block())
        with self.assertRaises(DeviceError):
            self.r.open()                                         # not confirmed
        self.r.open(True, code=CODE)
        what, body, headers = self.ctl.posts()[-1]
        self.assertEqual((what, body, headers), ("open", {"mount_parked": True}, {"Authorization": "Bearer s3cret"}))
        self.assertEqual(self.r.brief()["command"], "open")
        self.r._poll()
        self.assertIn("opening", self.r.goto_block())
        self.ctl.state = "open"
        self.r._poll()
        self.assertEqual(self.r.goto_block(), "")
        self.assertEqual(self.r.command, {})

    def test_the_password_typed_with_the_press(self):
        """The buttons prompt for the password every time (a saved one can be wrong)."""
        self.r._poll()
        good = "n3w-pass"
        real = self.ctl.__call__

        def ctl(method, url, body, headers, timeout):   # the controller takes only the right password
            if method == "POST" and "/remote/" not in url and headers.get("Authorization") != f"Bearer {good}":
                raise DeviceError("the roof controller refused: wrong or missing roof password")
            return real(method, url, body, headers, timeout)
        self.r._http = ctl   # noqa: SLF001
        with self.assertRaises(DeviceError) as cm:
            self.r.open(True, code=CODE)                              # the saved one is wrong: nothing moves (roof closed now)
        self.assertIn("roof password", str(cm.exception))
        self.assertNotIn("s3cret", str(cm.exception))
        with self.assertRaises(DeviceError):
            self.r.open(True, password="typo", code=CODE)             # (the same code again: a retry of the same press)
        self.r.open(True, password=good, code=CODE)                   # the typed one works ...
        self.assertEqual(self.ctl.posts()[-1][2], {"Authorization": f"Bearer {good}"})
        self.assertEqual(self.r.secret.read_text(), good)            # ... and is kept (0600) for the status reads
        self.assertEqual(stat.S_IMODE(self.r.secret.stat().st_mode), 0o600)

    def test_the_users_word_from_the_page_needs_no_park_no_code_and_moves_nothing(self):
        """A person can tell AstroCave the roof state."""
        self.r._poll()
        self.parked = False                                            # a word, not a move: parked or not
        st = self.r.declare("open", password="s3cret")
        self.assertEqual(st["state"], "open")
        self.assertEqual(self.ctl.posts()[-1], ("declare", {"state": "open"}, {"Authorization": "Bearer s3cret"}))
        self.assertFalse([c for c in self.ctl.calls if c[0] == "CODE"])  # no authenticator code for a word
        self.assertFalse([p for p in self.ctl.posts() if p[0] in ("open", "close")])
        with self.assertRaises(DeviceError):
            self.r.declare("opening")                                  # only what the user can see
        real = self.ctl.__call__

        def refusing(method, url, body, headers, timeout):
            if url.endswith("/declare"):
                raise DeviceError("the roof controller refused: wrong or missing roof password")
            return real(method, url, body, headers, timeout)
        self.r._http = refusing   # noqa: SLF001
        with self.assertRaises(DeviceError) as cm:
            self.r.declare("closed", password="typo")
        self.assertIn("not kept", str(cm.exception))

    def test_never_moves_unless_parked(self):
        self.r._poll()
        self.parked = False
        for move in (self.r.open, self.r.close_roof):
            with self.assertRaises(DeviceError) as cm:
                move(True)
            self.assertIn("park", str(cm.exception))
        self.assertEqual(self.ctl.posts(), [])
        self.r.stop()                                             # stop: always
        self.assertEqual(self.ctl.posts()[-1][0], "stop")

    def test_no_answer_is_unknown_and_blocks(self):
        self.r._poll()
        self.ctl.down = True
        self.now += 11                      # a short gap (a slow Pi 1, a quick restart) keeps the state
        self.r._poll()
        self.assertEqual(self.r.state(), "closed")
        self.now += 10                      # past 20 s without an answer: unknown, and it blocks
        self.r._poll()
        self.assertEqual(self.r.state(), "unknown")
        self.assertIn("does not answer", self.r.goto_block())
        with self.assertRaises(DeviceError):
            self.r.open(True)

    def test_a_roof_that_does_not_arrive_is_stopped(self):
        self.r._poll()
        self.r.open(True, code=CODE)
        for _ in range(7):                                        # 7 x 9 s = 63 s > 1.5 x 40 s
            self.now += 9
            self.r._poll()
        self.assertEqual(self.ctl.posts()[-1][0], "stop")
        self.assertIn("did not reach open", self.r.error)
        self.assertEqual(self.r.command, {})

    def test_open_and_close_need_the_authenticator_code_too(self):
        """The password and the authenticator code are both asked for, on the observatory network too: no code, a wrong or used one, or a roof Pi that cannot check codes: nothing moves."""
        self.r._poll()
        for bad in (None, "", "12345", "abcdef", "999999"):
            with self.assertRaises(DeviceError, msg=repr(bad)) as cm:
                self.r.open(True, code=bad)
            self.assertIn("2FA", str(cm.exception))
            self.assertIn("nothing moved", str(cm.exception))
        self.assertEqual(self.ctl.posts(), [])                    # the password move was never sent
        self.r.open(True, code=CODE)
        self.assertEqual(self.ctl.posts()[-1][0], "open")
        self.ctl.state = "open"
        self.r._poll()
        with self.assertRaises(DeviceError) as cm:                # a code works once
            self.r.close_roof(True, code=CODE)
        self.assertIn("already used", str(cm.exception))
        self.ctl.remote_mode = "off"
        with self.assertRaises(DeviceError) as cm:
            self.r.close_roof(True, code="654321")
        self.assertIn("cannot check a code", str(cm.exception))
        self.assertEqual(self.ctl.posts()[-1][0], "open")         # still only the one move
        self.r.stop()                                             # Stop: never a code
        self.assertEqual(self.ctl.posts()[-1][0], "stop")

    def test_already_there_is_not_sent_again(self):
        self.r._poll()
        self.r.close_roof(True)
        self.assertEqual(self.ctl.posts(), [])


class NothingMovesWhileTheRoofDoes(unittest.TestCase):
    """The safety interlock, which must always be right: while the roof moves, is stopped
    part-way or at fault, the mount refuses every motion, not only Go To."""

    def test_every_motion_refused_while_the_roof_moves(self):
        f = MountFixture()
        try:
            f.mount.unpark()
            f.mount.motion_block = lambda: "the roof is closing: nothing moves until it has stopped at an end"
            for what, call in (("unpark", lambda: f.mount.unpark()),
                               ("park", lambda: f.mount.park(roof_open=True)),
                               ("Home", lambda: f.mount.home(confirm=True)),
                               ("nudge", lambda: f.mount.nudge("north", 1.0)),
                               ("Go To", lambda: f.mount.goto(5.0, 20.0, confirm=True)),
                               ("tracking", lambda: f.mount.set_tracking(True))):
                with self.assertRaises(DeviceError, msg=what) as cm:
                    call()
                self.assertIn("roof is closing", str(cm.exception), what)
            f.mount.set_tracking(False)   # stopping is never refused
            f.mount.motion_block = lambda: ""
            f.mount.set_tracking(True)
        finally:
            f.close()

    def test_the_roof_says_when(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctl, now = FakeController(), [1000.0]
        r = RoofService(Path(tmp.name), lambda: True, http=ctl, clock=lambda: now[0])
        r.update_settings({"enabled": True, "url": URL, "travel_s": 40, "password": "s3cret"})
        for st, blocked in (("opening", True), ("closing", True), ("stopped", True), ("fault", True),
                            ("open", False), ("closed", False)):
            ctl.state = st
            r._poll()
            self.assertEqual(bool(r.motion_block()), blocked, st)
        now[0] += 60   # the controller stops answering
        self.assertEqual(r.state(), "unknown")
        self.assertEqual(r.motion_block(), "")   # a controller that does not answer never keeps a mount from parking


class GotoWaitsForTheRoof(unittest.TestCase):
    def test_goto_refused_while_the_roof_is_not_open(self):
        f = MountFixture()
        try:
            f.mount.roof_block = lambda: "the roof is closed, not fully open: open the roof first"
            with self.assertRaises(DeviceError) as cm:
                f.mount.goto(5.0, 20.0, confirm=True)
            self.assertIn("roof", str(cm.exception))
            self.assertEqual(f.sent("EQUATORIAL_EOD_COORD"), [])
        finally:
            f.close()


class StopSwitchTests(unittest.TestCase):
    """Stop also goes straight to the relay on the opener's Stop input."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pressed, self.ctl_down = [], False

        def http(method, url, body, headers, timeout):
            if self.ctl_down:
                raise DeviceError("the roof controller does not answer (timed out)")
            return {"state": "stopped", "open_switch": False, "closed_switch": False, "error": ""}
        self.r = RoofService(Path(self.tmp.name), lambda: True, http=http,
                             press_stop=lambda url, pw: self.pressed.append((url, pw)))
        self.r.update_settings({"enabled": True, "url": "http://roof:8090", "stop_url": "http://10.0.0.9/",
                                "stop_password": "s3"})

    def test_stop_goes_both_ways_and_one_is_enough(self):
        self.r.stop()
        self.assertEqual(self.pressed, [("http://10.0.0.9", "s3")])
        self.ctl_down = True
        self.r.stop()                                             # the controller hung: the relay still stops it
        self.assertEqual(len(self.pressed), 2)
        self.assertNotIn("s3", json.dumps(self.r.status()))       # the relay's password never read back

    def test_neither_is_a_plain_error(self):
        self.ctl_down = True
        self.r.press_stop = lambda url, pw: (_ for _ in ()).throw(DeviceError("the Stop switch does not answer"))
        with self.assertRaises(DeviceError) as cm:
            self.r.stop()
        self.assertIn("Stop the roof with the remote", str(cm.exception))

    def test_bad_address_refused(self):
        with self.assertRaises(ConfigError):
            self.r.update_settings({"stop_url": "10.0.0.9"})

    def test_digest_answer_has_no_password(self):
        from acave_api.roof import _digest
        h = _digest('Digest qop="auth", realm="shelly1g4", nonce="ab", algorithm=SHA-256', "s3", "POST", "/rpc")
        self.assertIn('realm="shelly1g4"', h)
        self.assertNotIn("s3", h)


if __name__ == "__main__":
    unittest.main()


class RoofWatchedOnly(unittest.TestCase):
    """Until the end switches are fitted, the roof script tells the controller what it did (a person's
    word); the rigs watch with no password, show where the state came from and journal every change."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = 1000.0
        self.answer = {"state": "closed", "source": "declared", "declared_utc": "2026-11-20T21:41:00Z", "error": ""}
        self.r = RoofService(Path(self.tmp.name), lambda: True, http=lambda *a: dict(self.answer),
                             clock=lambda: self.now)
        self.r.update_settings({"enabled": True, "url": URL})   # no password: watching only
        self.changes = []
        self.r.on_state = lambda old, new, ans: self.changes.append((old, new, ans.get("source")))

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_users_word_shows_with_its_time_and_the_rig_only_watches(self):
        self.r._poll()
        b = self.r.brief()
        self.assertEqual((b["state"], b["source"], b["declared_utc"], b["read_only"]),
                         ("closed", "declared", "2026-11-20T21:41:00Z", True))

    def test_an_answering_controller_that_does_not_know_says_so(self):
        # the controller answers "unknown" (restarted, no switches, no scripted move yet)
        self.answer.update(state="unknown", source="none")
        self.r._poll()
        self.assertIn("does not know where the roof is", self.r.goto_block())
        self.assertEqual(self.r.motion_block(), "")   # park and home still allowed
        self.now += 60                                # then silent: the old message
        self.assertIn("does not answer", self.r.goto_block())

    def test_a_restarted_controller_says_why_and_the_words_age_reaches_the_page(self):
        # after a reboot the controller must not read a day-old "open" word; it says "unknown" with why
        self.answer.update(state="unknown", source="restart", declared_utc=None, declared_age_s=None,
                           why="the roof controller restarted after its own last timed at 2026-12-09T19:10:00Z")
        self.r._poll()
        b = self.r.brief()
        self.assertEqual((b["state"], b["source"]), ("unknown", "restart"))
        self.assertIn("restarted", b["why"])
        self.assertIn("restarted", self.r.goto_block())
        self.answer.update(state="closed", source="declared", declared_utc="2026-12-09T20:00:00Z",
                           declared_age_s=7200.0, why="")
        self.r._poll()
        self.assertEqual(self.r.brief()["declared_age_s"], 7200.0)

    def test_the_switch_test_reaches_the_page_and_never_moves_the_state(self):
        # the end switches under test: shown, not used
        self.answer.update(state="closed", source="declared", switch_test={
            "state": "open", "why": "x" * 900, "closed_level": 1, "open_level": 7, "open_wire_proven": True})
        self.r._poll()
        b = self.r.brief()
        self.assertEqual(b["state"], "closed")
        self.assertEqual((b["switch_test"]["state"], b["switch_test"]["open_level"], len(b["switch_test"]["why"])),
                         ("open", None, 300))
        self.answer["switch_test"]["state"] = "half"
        self.r._poll()
        self.assertEqual(self.r.brief()["switch_test"]["state"], "unknown")
        self.now += 60                                    # silent controller: nothing shown
        self.assertIsNone(self.r.brief()["switch_test"])

    def test_while_the_roof_script_runs_go_to_waits(self):
        # the script answers for the controller ("standin") while it holds the relays
        self.answer.update(state="open", standin="setup.sh --test is running")
        self.r._poll()
        self.assertIn("roof script is running", self.r.goto_block())
        self.assertEqual(self.r.brief()["standin"], "setup.sh --test is running")
        self.assertEqual(self.r.motion_block(), "")
        self.answer.pop("standin"); self.r._poll()
        self.assertEqual(self.r.goto_block(), "")

    def test_every_change_is_recorded_once_and_a_missed_answer_is_not_a_change(self):
        self.r._poll()
        self.answer.update(state="opening")
        self.r._poll(); self.r._poll()
        self.now += 60                       # no answer for a minute: unknown, not a change
        self.assertEqual(self.r.state(), "unknown")
        self.r._note_state()
        self.answer.update(state="open")
        self.r._poll()
        self.assertEqual([c[:2] for c in self.changes], [("", "closed"), ("closed", "opening"), ("opening", "open")])

    def test_go_to_waits_for_the_users_open(self):
        self.r._poll()
        self.assertIn("not fully open", self.r.goto_block())
        self.answer.update(state="open")
        self.r._poll()
        self.assertEqual(self.r.goto_block(), "")

    def test_a_bad_record_never_stops_the_watch(self):
        self.r.on_state = lambda *a: 1 / 0
        self.r._poll()
        self.assertEqual(self.r.state(), "closed")
