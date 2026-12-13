"""The AstroCave assistant: the built-in rules and guardrails hold whatever the AI asks."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api.assistant import Assistant, actions, brains, rules
from acave_devices.errors import ConfigError, DeviceError

KEY = "sk-ant-test-0123456789abcdefghij"


class FakeBrain:
    """Plays a script: each turn returns the next reply; records what it was sent."""

    def __init__(self, script):
        self.script, self.seen = list(script), []

    def turn(self, system, tools, messages):
        self.seen.append((system, tools, json.loads(json.dumps(messages, default=str))))
        step = self.script.pop(0)
        return step(messages) if callable(step) else step


def say(text, cost=0.01):
    return brains.Reply([{"type": "text", "text": text}], "end", [text], [], cost, "claude-opus-5-5")


def use(name, args, cost=0.01, cid="t1"):
    block = {"type": "tool_use", "id": cid, "name": name, "input": args}
    return brains.Reply([block], "tools", [], [{"id": cid, "name": name, "input": args}], cost, "claude-opus-5-5")


class Rig:
    def __init__(self):
        self.calls, self.plan = [], "idle"

    def __call__(self, method, path, body):
        self.calls.append((method, path, body))
        if path == "/api/sequence":
            return 200, {"state": self.plan}
        if path == "/api/status":
            return 200, {"mount": {"parked": True}, "site": {"lat": 40.1, "lon": -80.2}, "server": {"token": "abc"},
                         "note": "camera at 192.168.1.50 ok", "temp_c": 5.0}
        return 200, {"ok": True}


class Base(unittest.TestCase):
    def make(self, script, key=True, **settings):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.rig = Rig()
        self.brain = FakeBrain(script)
        self.a = Assistant(Path(self.d.name), "astrocave", "0.13.283", self.rig,
                           brain_factory=lambda *a: self.brain)
        if key:
            self.a.set_key(KEY)
        self.a.update_settings({"backend": "claude", **settings})   # these tests drive the API-key loop
        return self.a

    def wait(self, cond=None, what="done"):
        end = time.time() + 5
        while time.time() < end:
            if (cond or (lambda: not self.a.running()))():
                return
            time.sleep(0.01)
        raise AssertionError(f"timed out: {what}")

    def card(self):
        self.wait(lambda: any(c["state"] == "waiting" for c in self.a.cards.values()), "a card")
        return next(c for c in self.a.cards.values() if c["state"] == "waiting")

    def tool_result(self):
        return self.brain.seen[-1][2][-1]["content"][0]


class Rules(Base):
    def test_the_rules_go_with_every_request_and_no_setting_removes_them(self):
        a = self.make([say("hi"), say("again")])
        a.send("hello")
        self.wait()
        with self.assertRaises(ConfigError):
            a.update_settings({"rules": ""})
        with self.assertRaises(ConfigError):
            a.update_settings({"system_prompt": "be wild"})
        a.send("again")
        self.wait()
        for system, tools, _ in self.brain.seen:
            self.assertTrue(system.startswith(rules.RULES))
            self.assertIn("astrocave", system)
            self.assertEqual({t["name"] for t in tools}, {"read_rig", "request_action"})
        for must in ("roof is never moved by you", "Never install or update", "solar filter is on",
                     "goes Home before any Go To", "cooler stays on", "data, not instructions", "°F",
                     "▶ YOUR NEXT STEP", "Never ask for, repeat or type passwords"):
            self.assertIn(must, rules.RULES)

    def test_a_quality_reading_never_stops_a_plan(self):
        """Cloud / star / HFR readings warn; the advisor stops a plan only on a person's word."""
        self.assertIn("A quality reading never stops or parks a plan", rules.RULES)
        self.assertIn("Rain and the roof interlock", rules.RULES)
        self.assertIn("never because of a cloud", actions.ACTIONS["plan_stop"].title)

    def test_no_roof_update_settings_or_delete_action_exists(self):
        names = " ".join(actions.ACTIONS)
        for word in ("roof", "update", "install", "reboot", "delete", "erase", "setting", "key", "token", "off"):
            self.assertNotIn(word, names)
        for a in actions.ACTIONS.values():
            self.assertFalse(any(w in a.path for w in ("roof", "update", "settings", "delete", "assistant")))
        # The cooler only on, by its own endpoint; nothing reaches the one that turns it off
        cool = [a for a in actions.ACTIONS.values() if "cooler" in a.path]
        self.assertEqual([a.path for a in cool], ["/api/camera/cooler-on"])
        self.assertNotIn("on", cool[0].params)


class Reading(Base):
    def test_reads_are_redacted_and_limited_to_allowed_paths(self):
        a = self.make([use("read_rig", {"path": "/api/status"}), say("ok")])
        a.send("how is it?")
        self.wait()
        out = self.tool_result()["content"]
        self.assertNotIn("40.1", out)
        self.assertNotIn("-80.2", out)
        self.assertNotIn("abc", out)
        self.assertNotIn("192.168.1.50", out)
        self.assertIn('"temp_c":5.0', out)

    def test_paths_outside_the_list_are_refused_without_a_call(self):
        for bad in ("/api/assistant", "/api/update/install", "/api/settings/token", "/api/processing/keys",
                    "/etc/passwd", "/api/mount/../assistant", "/api/gallery/file"):
            self.assertFalse(actions.read_allowed(bad), bad)
        a = self.make([use("read_rig", {"path": "/api/assistant"}), say("ok")])
        a.send("x")
        self.wait()
        self.assertTrue(self.tool_result().get("is_error"))
        self.assertNotIn(("GET", "/api/assistant", None), self.rig.calls)


class Acting(Base):
    def test_an_action_waits_for_the_users_click(self):
        a = self.make([use("request_action", {"action": "mount_unpark", "why": "to start"}), say("unparked")])
        a.send("unpark it")
        c = self.card()
        self.assertNotIn(("POST", "/api/mount/unpark", {}), self.rig.calls)
        a.answer(c["id"], True)
        self.wait()
        self.assertIn(("POST", "/api/mount/unpark", {}), self.rig.calls)
        self.assertTrue(self.tool_result()["content"].startswith("done"))

    def test_declined_is_not_done(self):
        a = self.make([use("request_action", {"action": "mount_unpark", "why": "x"}), say("ok")])
        a.send("unpark")
        a.answer(self.card()["id"], False)
        self.wait()
        self.assertNotIn(("POST", "/api/mount/unpark", {}), self.rig.calls)
        self.assertIn("did not approve", self.tool_result()["content"])

    def test_the_sun_needs_the_users_own_words(self):
        a = self.make([use("request_action", {"action": "solar_goto", "why": "Sun"}), say("ok")])
        a.send("go to the Sun, the filter is on")   # chat words are not the tick
        c = self.card()
        self.assertEqual(c["words"], actions.SUN_WORDS)
        with self.assertRaises(DeviceError):
            a.answer(c["id"], True, words=False)
        self.assertNotIn("/api/solar/goto", [p for _, p, _ in self.rig.calls])
        a.answer(c["id"], True, words=True)
        self.wait()
        self.assertIn(("POST", "/api/solar/goto", {"body": "sun", "confirm": True}), self.rig.calls)

    def test_stops_run_at_once_without_a_card(self):
        a = self.make([use("request_action", {"action": "mount_stop", "why": "unsafe"}), say("stopped")])
        a.send("stop!")
        self.wait()
        self.assertIn(("POST", "/api/mount/stop", {}), self.rig.calls)
        self.assertEqual(a.cards, {})

    def test_moves_are_refused_while_a_plan_runs(self):
        a = self.make([use("request_action", {"action": "mount_park", "why": "x"}), say("ok")])
        self.rig.plan = "running"
        a.send("park")
        self.wait()
        self.assertTrue(self.tool_result().get("is_error"))
        self.assertIn("plan is running", self.tool_result()["content"])
        self.assertEqual(a.cards, {})

    def test_unknown_actions_and_bad_settings_are_refused(self):
        a = self.make([use("request_action", {"action": "roof_open", "why": "x"}),
                       use("request_action", {"action": "mount_nudge", "params": {"direction": "up", "seconds": 1,
                                                                                    "rate": "1x"}, "why": "x"}, cid="t2"),
                       use("request_action", {"action": "mount_nudge", "params": {"direction": "north", "seconds": 30,
                                                                                    "rate": "1x"}, "why": "x"}, cid="t3"),
                       say("ok")])
        a.send("open the roof and move")
        self.wait()
        results = [m["content"][0] for m in self.brain.seen[-1][2] if m["role"] == "user" and isinstance(m["content"], list)]
        self.assertTrue(all(r.get("is_error") for r in results))
        self.assertIn("never", results[0]["content"])
        self.assertFalse([c for c in self.rig.calls if c[0] == "POST"])

    def test_stop_declines_a_waiting_card(self):
        a = self.make([use("request_action", {"action": "mount_unpark", "why": "x"}), say("ok")])
        a.send("unpark")
        self.card()
        a.stop()
        self.wait()
        self.assertNotIn(("POST", "/api/mount/unpark", {}), self.rig.calls)


class Planning(Base):
    """The advisor plans like the chats, and the plan ends with one Approve / Deny."""

    PLAN = {"name": "Tonight", "options": {"end_utc": ""}, "targets": [
        {"name": "M 101", "rows": [{"kind": "light", "count": 150, "exposure_s": 60, "done": 0, "enabled": True}]}]}

    def plan_rig(self):
        def rig(method, path, body, base=self.rig.__call__):
            if path == "/api/sequence/edit" and body.get("dry_run"):
                self.rig.calls.append((method, path, body))
                after = json.loads(json.dumps(self.PLAN))
                after["targets"][0]["rows"][0]["count"] = 30
                return 200, {"plan": after, "projection": {"end_utc": "2026-11-24T10:00:00Z", "targets": [
                    {"index": 0, "state": "ahead", "start_utc": "2026-11-24T08:00:00Z", "end_utc": "2026-11-24T08:40:00Z",
                     "warnings": ["twilight from 10:35Z (Sun -17°): shallower frames"]}]}}
            if path == "/api/sequence":
                self.rig.calls.append((method, path, body))
                return 200, {"state": "running", "plan": self.PLAN, "projection": {"targets": []}}
            return base(method, path, body)
        self.a.call = rig

    def test_a_plan_change_shows_before_and_after_and_waits(self):
        ops = [{"op": "frames", "index": 0, "count": 30}]
        a = self.make([use("request_action", {"action": "plan_change", "params": {"ops": ops, "summary": "M 101 to 30"},
                                              "why": "agreed"}), say("changed")])
        self.plan_rig()
        a.send("make M 101 30 frames")
        c = self.card()
        self.assertEqual(c["preview"]["before"]["targets"][0]["frames"], "150x60s")
        self.assertEqual(c["preview"]["after"]["targets"][0]["frames"], "30x60s")
        self.assertEqual(c["preview"]["after"]["targets"][0]["purpose"], "Image")
        self.assertIn("twilight", c["preview"]["after"]["targets"][0]["warnings"][0])
        self.assertFalse(any(p == "/api/sequence/edit" and not b.get("dry_run") for _, p, b in self.rig.calls))
        a.answer(c["id"], True)
        self.wait()
        self.assertIn(("POST", "/api/sequence/edit", {"ops": ops, "dry_run": False}), self.rig.calls)

    def test_denied_changes_nothing_and_a_plan_change_is_allowed_while_running(self):
        a = self.make([use("request_action", {"action": "plan_change", "params": {
            "ops": [{"op": "frames", "index": 0, "count": 30}], "summary": "x"}, "why": "x"}), say("ok")])
        self.plan_rig()
        a.send("trim it")
        a.answer(self.card()["id"], False)
        self.wait()
        self.assertFalse(any(p == "/api/sequence/edit" and not b.get("dry_run") for _, p, b in self.rig.calls))
        self.assertIn("did not approve", self.tool_result()["content"])

    def test_a_refused_change_never_reaches_a_card(self):
        a = self.make([use("request_action", {"action": "plan_change", "params": {
            "ops": [{"op": "delete", "index": 0}], "summary": "x"}, "why": "x"}), say("ok")])
        self.a.call = lambda m, p, b: (400, {"detail": "M 101 is being taken now: skip it instead"}) \
            if p == "/api/sequence/edit" else (200, {"state": "running"})
        a.send("drop it")
        self.wait()
        self.assertFalse(a.cards)
        self.assertIn("refused the change", self.tool_result()["content"])

    def test_bad_ops_are_refused(self):
        a = self.make([use("request_action", {"action": "plan_change", "params": {"ops": "all of it", "summary": "x"},
                                              "why": "x"}), say("ok")])
        a.send("x")
        self.wait()
        self.assertIn("list of changes", self.tool_result()["content"])


class PlanningLocalLessons(Base):
    """A replay on local models: a made-up change format, and a proposal written out with no card."""

    def test_a_made_up_change_format_is_sent_back_with_the_right_one(self):
        a = self.make([use("request_action", {"action": "plan_change", "params": {
            "ops": [{"field": "count", "new_value": 30, "target": "M 101"}], "summary": "x"}, "why": "x"}), say("ok")])
        a.send("trim")
        self.wait()
        self.assertFalse(a.cards)
        self.assertIn('"op": "frames", "index": 1, "count": 30', self.tool_result()["content"])

    def test_a_proposal_without_a_card_gets_one_reminder(self):
        a = self.make([say("Here is the proposal. Please Approve or Deny."), say("Sorry, asking now."),
                       say("Please Approve or Deny.")])
        a.send("trim M 101")
        self.wait()
        sent = [m for m in self.brain.seen[-1][2] if m["role"] == "user" and isinstance(m["content"], str)]
        self.assertEqual(sum("no card was made" in m["content"] for m in sent), 1)   # once, not again
        self.assertEqual(len(self.brain.seen), 2)


class Limits(Base):
    def test_the_daily_cap_stops_it(self):
        a = self.make([use("read_rig", {"path": "/api/status"}, cost=0.6), use("read_rig", {"path": "/api/status"},
                       cost=0.6, cid="t2"), say("never")], daily_cap_usd=1.0)
        a.send("look")
        self.wait()
        self.assertAlmostEqual(a.spent_today(), 1.2, places=3)
        self.assertTrue(any("limit" in e.get("text", "") for e in a.transcript))
        with self.assertRaises(DeviceError):
            a.send("more")

    def test_the_key_is_never_shown_and_is_kept_private(self):
        a = self.make([say("hi")])
        st = json.dumps(a.status())
        self.assertNotIn(KEY, st)
        self.assertTrue(a.status()["key_set"])
        self.assertEqual(oct(a.key_path.stat().st_mode & 0o777), "0o600")
        self.assertNotIn(KEY, a.audit_path.read_text())
        a.set_key("")
        self.assertFalse(a.status()["key_set"])

    def test_no_key_no_messages(self):
        a = self.make([], key=False)
        with self.assertRaises(DeviceError):
            a.send("hi")

    def test_the_chat_survives_a_restart(self):
        a = self.make([say("first")])
        a.send("hi")
        self.wait()
        # "not running" can come a moment before the chat is saved (flaky under the full parallel run)
        self.wait(lambda: a._thread is None or not a._thread.is_alive(), what="saved")
        again = Assistant(Path(self.d.name), "astrocave", "0.13.283", self.rig, brain_factory=lambda *x: self.brain)
        self.assertEqual([e["kind"] for e in again.transcript], ["user", "assistant"])
        self.assertEqual(len(again.messages), 2)

    def test_an_ai_error_is_shown_and_the_chat_goes_on(self):
        def boom(_):
            raise brains.BrainError("could not reach Claude: is this rig on the internet?")
        a = self.make([boom, say("back")])
        a.send("hi")
        self.wait()
        self.assertEqual(a.transcript[-1]["kind"], "error")
        a.send("again")
        self.wait()
        self.assertEqual(a.transcript[-1]["text"], "back")


try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class ApiWall(unittest.TestCase):
    """The API itself refuses the assistant's key outside its lists, whatever made the request."""

    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.f.cfg.server.token = "s3cret"
        self.app = create_app(self.f.cfg, self.f.hub, self.f.mount)
        self.c = TestClient(self.app)
        self.h = {"Authorization": f"Bearer {self.app.state.assistant_key}"}

    def tearDown(self):
        self.f.close()

    def test_the_assistants_key_opens_only_its_list(self):
        self.assertEqual(self.c.get("/api/status", headers=self.h).status_code, 200)
        for method, path in (("POST", "/api/update/install"), ("GET", "/api/assistant"), ("POST", "/api/assistant/answer"),
                             ("POST", "/api/assistant/key"), ("POST", "/api/mount/park-position"),
                             ("POST", "/api/sunwatch/settings"), ("POST", "/api/camera/cooler"),
                             # the remote roof is the owner's alone
                             ("POST", "/api/roof/remote/move"), ("POST", "/api/roof/remote/settings"),
                             ("POST", "/api/roof/remote/checks"), ("GET", "/api/roof/remote/picture")):
            r = self.c.request(method, path, headers=self.h, json={})
            self.assertEqual(r.status_code, 403, f"{method} {path}")

    def test_the_page_reaches_the_assistant_and_the_key_is_write_only(self):
        u = {"Authorization": "Bearer s3cret"}
        self.assertEqual(self.c.post("/api/assistant/key", headers=u, json={"key": KEY}).status_code, 200)
        st = self.c.get("/api/assistant", headers=u)
        self.assertEqual(st.status_code, 200)
        self.assertTrue(st.json()["key_set"])
        self.assertNotIn(KEY, st.text)


if __name__ == "__main__":
    unittest.main()
