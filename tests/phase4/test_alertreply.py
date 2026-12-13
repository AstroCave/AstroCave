"""A rig can track the Sun for hours with the roof open after a manual Sun session, with nothing to park it and
nothing for a remote person to answer. Answerable alerts (buttons -> the rig's reply topic -> checked -> acted on) and
the idle-tracking guard. Acceptance case: idle 30 min -> alert [Park] -> reply Park -> parked -> "done" push."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import _path  # noqa: F401
from acave_api import notify
from acave_api.alertreply import IdleGuard, ReplyHub


class Phone:
    """What reached the phone, plus the reply topic as ntfy would serve it."""

    def __init__(self):
        self.alerts = []
        self.replies = []

    def send(self, title, text, level, actions=None):
        self.alerts.append({"title": title, "text": text, "level": level, "actions": actions})

    def press(self, alert, label):
        """Tap a button: publish its body to the reply topic."""
        for part in alert["actions"].split(";"):
            bits = [b.strip() for b in part.split(",")]
            if bits[1] == label:
                body = next(b for b in bits if b.startswith("body=")).split("=", 1)[1]
                self.replies.append({"event": "message", "id": f"m{len(self.replies)}", "message": body})
                return body
        raise AssertionError(f"no button {label}: {alert['actions']}")

    def fetch(self, url):
        return "\n".join(json.dumps(r) for r in self.replies)


class Base(unittest.TestCase):
    def setUp(self):
        self.now = [1_800_000_000.0]
        self.dir = Path(tempfile.mkdtemp())
        self.phone = Phone()
        self.n = notify.Notifier(self.dir, send=self.phone.send, clock=lambda: self.now[0], rig_name=lambda: "pier1")
        self.n.settings.enabled = True
        self.calls = []

        def park(ctx):
            self.calls.append(("park", ctx))
            return True, "parked 0.5 deg from the park position"
        self.hub = ReplyHub(self.dir, self.n, {"park": park, "snooze": lambda c: (True, "snoozed"),
                                               "onit": lambda c: (True, "ok")},
                            clock=lambda: self.now[0], fetch=self.phone.fetch)
        self.hub.start = lambda: self.hub   # no thread in tests

    def deliver(self):
        """Notifier sends on threads named "notify": wait for them (a fixed 50 ms was too short under load)."""
        import threading
        for t in [t for t in threading.enumerate() if t.name == "notify"]:
            t.join(timeout=5)


class Replies(Base):
    def test_button_reply_runs_once_and_answers(self):
        pid = self.hub.ask("Idle", "tracking with nothing running", "warn", ["park", "snooze"])
        self.deliver()
        alert = self.phone.alerts[-1]
        self.assertIn("Park", alert["actions"])
        self.assertNotIn(self.n.settings.topic, alert["actions"])       # buttons go to the reply topic only
        self.assertIn(self.hub.reply_topic, alert["actions"])
        self.phone.press(alert, "Park")
        out = self.hub.poll_once()
        self.assertTrue(out[-1]["ok"])
        self.assertEqual(len(self.calls), 1)
        self.deliver()
        self.assertIn("Park: done", self.phone.alerts[-1]["title"])
        # the same reply read again (a second poll, a duplicate tap) does nothing more
        self.hub.since = ""
        again = self.hub.poll_once()
        self.assertFalse(again[-1]["ok"])
        self.assertIn("already answered", again[-1]["text"])
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(pid)

    def test_wrong_code_unknown_alert_late_and_unoffered_are_refused(self):
        pid = self.hub.ask("Idle", "x", "warn", ["snooze"])
        code = self.hub.pending[pid].code
        self.assertFalse(self.hub.handle(f"{pid} {'x' * 16} snooze")["ok"])          # wrong code
        self.assertFalse(self.hub.handle(f"deadbeef {code} snooze")["ok"])            # unknown alert
        self.assertFalse(self.hub.handle(f"{pid} {code} park")["ok"])                 # not offered on this alert
        self.assertFalse(self.hub.handle("park now please")["ok"])                    # not a reply at all
        self.now[0] += 1801
        r = self.hub.handle(f"{pid} {code} snooze")
        self.assertFalse(r["ok"])
        self.assertIn("too late", r["text"])
        self.assertEqual(self.calls, [])

    def test_a_refusal_from_the_checks_is_reported_not_acted_on(self):
        def park(ctx):
            raise RuntimeError("Park goes by Home first: confirm the roof is open")
        self.hub.handlers["park"] = park
        pid = self.hub.ask("Idle", "x", "warn", ["park"])
        self.deliver()                      # the question's send finishes before the answer's
        r = self.hub.handle(f"{pid} {self.hub.pending[pid].code} park")
        self.assertFalse(r["ok"])
        self.assertIn("roof is open", r["text"])
        self.deliver()
        self.assertIn("Park: refused", self.phone.alerts[-1]["title"])

    def test_alerts_off_means_no_buttons_and_nothing_pending(self):
        self.n.settings.enabled = False
        self.assertEqual(self.hub.ask("Idle", "x", "warn", ["park"], force=True), "")
        self.assertEqual(self.hub.status()["pending"], [])

    def test_reply_topic_is_kept_and_private(self):
        topic = self.hub.reply_topic
        again = ReplyHub(self.dir, self.n, {}, clock=lambda: self.now[0])
        self.assertEqual(again.reply_topic, topic)
        self.assertEqual(oct((self.dir / "alert-replies.json").stat().st_mode & 0o777), "0o600")
        self.assertNotIn(topic, json.dumps(self.hub.status()))


class Telegram(Base):
    """Telegram alerts: the same answerable alert through a private bot."""

    def setUp(self):
        super().setUp()
        self.tg_sent, self.updates, self.acks = [], [], []
        self.n._send_tg = lambda title, text, level, buttons=None: self.tg_sent.append((title, text, buttons))
        (self.dir / "telegram-token").write_text("123456:" + "A" * 35)
        self.n.settings.telegram, self.n.settings.telegram_chat = True, "4242"

        def api(method, payload):
            if method == "getUpdates":
                return {"ok": True, "result": [u for u in self.updates if u["update_id"] >= payload["offset"]]}
            self.acks.append(payload)
            return {"ok": True}
        self.n.tg_api = api

    def press(self, data, chat="4242", uid=None):
        self.updates.append({"update_id": uid or 100 + len(self.updates),
                             "callback_query": {"id": "cb", "data": data, "message": {"chat": {"id": int(chat)}}}})

    def test_button_from_the_users_chat_parks_and_is_acknowledged(self):
        pid = self.hub.ask("Idle", "tracking with nothing running", "warn", ["park", "snooze"])
        self.deliver()
        title, text, buttons = self.tg_sent[-1]
        self.assertEqual([b[0] for b in buttons], ["Park", "Snooze 30 min"])
        self.assertTrue(all(len(b[1]) <= 64 for b in buttons))
        self.press(buttons[0][1])
        out = self.hub.poll_once()
        self.assertTrue(out[0]["ok"])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.acks[-1]["text"], "Done")
        self.assertEqual(self.hub.poll_telegram(), [])          # the offset moved on: read once
        self.assertTrue(pid)

    def test_a_press_from_another_chat_is_ignored(self):
        self.hub.ask("Idle", "x", "warn", ["park"])
        self.deliver()
        self.press(self.tg_sent[-1][2][0][1], chat="999")
        self.assertEqual(self.hub.poll_telegram(), [])
        self.assertEqual(self.calls, [])

    def test_token_is_never_shown(self):
        st = self.n.status(show_topic=True)
        self.assertTrue(st["settings"]["telegram_token_set"])
        self.assertNotIn("AAAAAAAA", json.dumps(st))

    def test_token_and_chat_filled_in_turn_telegram_on(self):
        """Token and chat saved but the switch off: nothing reached Telegram."""
        self.n.settings.telegram, self.n.settings.telegram_chat = False, ""
        self.n.update({"telegram_chat": "4242"})
        self.assertTrue(self.n.settings.telegram)
        self.n.update({"telegram": False})                      # the switch still turns it off
        self.assertFalse(self.n.settings.telegram)
        self.n.update({"telegram_chat": "4242", "telegram": False})
        self.assertFalse(self.n.settings.telegram)

    def test_a_telegram_failure_shows_even_when_ntfy_works(self):
        def boom(*a, **k):
            raise RuntimeError("Telegram refused: chat not found")
        self.n._send_tg = boom
        self.n._send = lambda *a, **k: None
        self.n._deliver("t", "x", "warn")
        self.assertTrue(self.n.last["ok"])
        lt = self.n.status()["last_telegram"]
        self.assertFalse(lt["ok"])
        self.assertIn("chat not found", lt["error"])


class Guard(Base):
    def make(self, **kw):
        self.act = {"tracking": True, "parked": False, "slewing": False, "busy": [], "target": "the Sun",
                    "roof": "open"}
        self.parks = []

        def park():
            self.parks.append(self.now[0])
            self.act.update(tracking=False, parked=True)
            return True, "parked 0.5 deg from the park position"
        g = IdleGuard(self.dir, self.hub, lambda: dict(self.act), park, clock=lambda: self.now[0])
        for k, v in kw.items():
            setattr(g.settings, k, v)
        self.hub.handlers.update(snooze=lambda c: g.quiet(30, "snoozed 30 min"),
                                 onit=lambda c: g.quiet(120, "the user is on it"))
        return g

    def minutes(self, g, n):
        out = []
        for _ in range(n):
            self.now[0] += 60
            out.append(g.tick())
        return [o for o in out if o]

    def test_todays_case_idle_alert_park_reply_parks(self):
        g = self.make()
        self.assertEqual(self.minutes(g, 29), [])
        self.assertEqual(self.minutes(g, 2), ["alerted"])
        self.deliver()
        alert = self.phone.alerts[-1]
        self.assertIn("the Sun", alert["text"])
        self.assertIn("parks itself at", alert["text"])
        self.hub.handlers["park"] = lambda c: g.park()
        self.phone.press(alert, "Park")
        self.assertTrue(self.hub.poll_once()[-1]["ok"])
        self.assertEqual(len(self.parks), 1)
        self.assertEqual(self.minutes(g, 60), [])             # parked: nothing more, no second park
        self.assertEqual(len(self.parks), 1)

    def test_no_answer_parks_by_itself_after_the_wait(self):
        g = self.make()
        self.minutes(g, 31)
        self.deliver()                      # the first alert's send finishes before the second one starts
        self.assertEqual(self.minutes(g, 31), ["parked"])
        self.deliver()
        self.assertTrue(any("parked by itself" in a["title"] for a in self.phone.alerts), self.phone.alerts)

    def test_snooze_and_on_it_hold_it_off(self):
        g = self.make()
        self.minutes(g, 31)
        self.deliver()
        self.phone.press(self.phone.alerts[-1], "I'm on it")
        self.hub.poll_once()
        self.assertEqual(self.minutes(g, 119), [])
        self.assertEqual(self.parks, [])
        self.assertEqual(self.minutes(g, 2), ["alerted"])      # two hours on, still idle: asks again

    def test_activity_resets_and_auto_park_can_be_off(self):
        g = self.make(auto_park=False)
        self.minutes(g, 20)
        self.act["busy"] = ["video"]
        self.minutes(g, 5)
        self.act["busy"] = []
        self.assertEqual(self.minutes(g, 29), [])              # the 30 min start again after the video
        self.assertEqual(self.minutes(g, 2), ["alerted"])
        self.assertEqual(self.minutes(g, 120), [])
        self.assertEqual(self.parks, [])

    def test_parked_or_not_tracking_is_never_idle(self):
        g = self.make()
        self.act.update(tracking=False)
        self.assertEqual(self.minutes(g, 90), [])
        self.act.update(tracking=True, parked=True)
        self.assertEqual(self.minutes(g, 90), [])


if __name__ == "__main__":
    unittest.main()


try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class OnTheRig(unittest.TestCase):
    def setUp(self):
        from acave_api.app import create_app
        from helpers import MountFixture
        self.f = MountFixture()
        self.client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))

    def tearDown(self):
        self.f.close()

    def test_a_sun_run_between_recordings_is_use(self):
        """The guard must not park a rig mid Sun run (sun_window.py between its recordings)."""
        import time
        from unittest import mock
        from acave_api import solar as solar_mod
        from acave_api.app import create_app
        real = solar_mod.Recording
        with mock.patch.object(solar_mod.SolarService, "active", return_value=True), \
                mock.patch.object(solar_mod, "Recording", lambda *a, **k: real(*a, **{"finished": time.time() - 300, **k})):
            client = TestClient(create_app(self.f.cfg, self.f.hub, self.f.mount))
            self.assertIn("Sun run", client.get("/api/idleguard").json()["now"]["busy"])
        self.assertNotIn("Sun run", self.client.get("/api/idleguard").json()["now"]["busy"])

    def test_status_endpoints_and_no_secret(self):
        r = self.client.get("/api/idleguard").json()
        self.assertTrue(r["settings"]["enabled"])
        self.assertIn("busy", r["now"])
        self.assertIn("roof", r["now"])
        rep = self.client.get("/api/alerts/replies")
        self.assertEqual(rep.status_code, 200)
        self.assertNotIn("acave-r-", rep.text)                      # the reply topic is never shown
        self.assertEqual(self.client.post("/api/alerts/test-buttons").status_code, 409)   # alerts are off
        bad = self.client.post("/api/idleguard/settings", json={"idle_min": 1})
        self.assertEqual(bad.status_code, 400)
        # the Park reply on the fake mount: acted on through the page's own park, and answered either way
        hub = self.client.app.state.replies
        hub.notifier.settings.enabled = True
        hub.notifier._send = lambda *a, **k: None
        pid = hub.ask("Idle", "test", "warn", ["park", "stop_plan"], force=True)
        r = hub.handle(f"{pid} {hub.pending[pid].code} stop_plan")
        self.assertTrue(r["ok"])
        self.assertIn("no plan was running", r["text"])
        pid = hub.ask("Idle", "test", "warn", ["park"], force=True)
        r = hub.handle(f"{pid} {hub.pending[pid].code} park")
        self.assertIn(r["ok"], (True, False))
        self.assertTrue(r["text"])
        ok = self.client.post("/api/idleguard/settings", json={"idle_min": 45, "auto_park": False}).json()
        self.assertEqual(ok["settings"]["idle_min"], 45.0)
        self.assertFalse(ok["settings"]["auto_park"])
