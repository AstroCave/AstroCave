"""Telegram as a chat with the AI advisor."""
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401

from acave_api.alertreply import ReplyHub  # noqa: E402
from acave_api.notify import Notifier  # noqa: E402
from acave_api.telegramchat import TelegramChat  # noqa: E402


class FakeAssistant:
    def __init__(self):
        self.transcript, self.running, self.sent, self.answers = [], False, [], []
        self.n = 0

    def _add(self, kind, **kw):
        self.n += 1
        e = {"id": f"{self.n:08x}", "kind": kind, **kw}
        self.transcript.append(e)
        return e

    def status(self):
        return {"transcript": list(self.transcript), "running": self.running}

    def send(self, text):
        self.sent.append(text)
        self._add("user", text=text)

    def answer(self, cid, approve, words=False):
        card = next(e for e in self.transcript if e["id"] == cid)
        if approve and card.get("words") and not words:
            raise RuntimeError("tick the words first")
        card["state"] = "approved" if approve else "declined"
        self.answers.append((cid, approve, words))

    def new_chat(self):
        self.transcript = []

    def stop(self):
        self.running = False


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.n = Notifier(self.dir, send=lambda *a, **k: None, rig_name=lambda: "pier1")
        (self.dir / "telegram-token").write_text("123456:" + "A" * 35)
        self.n.settings.telegram, self.n.settings.telegram_chat = True, "4242"
        self.out, self.updates, self.acks = [], [], []

        def api(method, payload):
            if method == "getUpdates":
                return {"ok": True, "result": [u for u in self.updates if u["update_id"] >= payload["offset"]]}
            if method == "answerCallbackQuery":
                self.acks.append(payload)
            else:
                self.out.append(payload)
            return {"ok": True}
        self.n.tg_api = api
        self.a = FakeAssistant()
        self.chat = TelegramChat(self.n, self.a)
        self.chat.follow = lambda: None   # the tests step by hand
        self.hub = ReplyHub(self.dir, self.n, {})
        self.hub.on_text, self.hub.on_button = self.chat.handle_text, self.chat.handle_button

    def text(self, t, chat="4242"):
        import time as _t
        self.updates.append({"update_id": 100 + len(self.updates),
                             "message": {"chat": {"id": int(chat)}, "text": t, "date": _t.time()}})

    def press(self, data, chat="4242"):
        self.updates.append({"update_id": 100 + len(self.updates),
                             "callback_query": {"id": "cb", "data": data, "message": {"chat": {"id": int(chat)}}}})


class Chat(Base):
    def test_message_goes_to_the_advisor_and_the_answer_comes_back(self):
        self.text("how is the mount?")
        self.hub.poll_telegram()
        self.assertEqual(len(self.a.sent), 1)
        self.assertIn("how is the mount?", self.a.sent[0])
        self.a._add("assistant", text="Parked, tracking off.")
        self.chat.step()
        self.assertEqual(self.out[-1]["text"], "Parked, tracking off.")
        self.chat.step()                                    # sent once
        self.assertEqual(sum(o["text"] == "Parked, tracking off." for o in self.out), 1)

    def test_another_chat_is_ignored(self):
        self.text("park it", chat="999")
        self.hub.poll_telegram()
        self.assertEqual(self.a.sent, [])
        self.assertEqual(self.out, [])

    def test_card_buttons_approve_and_decline(self):
        self.text("home the mount")
        self.hub.poll_telegram()
        c = self.a._add("card", title="Home the mount", state="waiting", words="")
        self.chat.step()
        btn = self.out[-1]["reply_markup"]["inline_keyboard"][0]
        self.assertEqual([b["text"] for b in btn], ["Approve", "Decline"])
        self.press(btn[0]["callback_data"])
        self.hub.poll_telegram()
        self.assertEqual(self.a.answers, [(c["id"], True, False)])
        self.assertEqual(c["state"], "approved")

    def test_words_card_needs_the_typed_words(self):
        self.text("open for the sun")
        self.hub.poll_telegram()
        c = self.a._add("card", title="Start the Sun watch", state="waiting", words="filter on, cap on, roof open")
        self.chat.step()
        self.press(f"ai:{c['id']}:y")
        self.hub.poll_telegram()
        self.assertEqual(self.a.answers, [])                       # a press alone never says the words
        self.text("go")
        self.hub.poll_telegram()
        self.assertEqual(self.a.answers, [])
        self.assertIn("not the words", self.out[-1]["text"])
        self.text("Filter on cap on, roof open")
        self.hub.poll_telegram()
        self.assertEqual(self.a.answers, [(c["id"], True, True)])
        self.assertEqual(len(self.a.sent), 1)                      # the words never went to the AI

    def test_new_and_stop(self):
        self.a._add("assistant", text="old")
        self.text("/new")
        self.hub.poll_telegram()
        self.assertEqual(self.a.transcript, [])
        self.assertEqual(self.a.sent, [])

    def test_off_switch(self):
        self.n.settings.telegram_ai = False
        self.text("hello")
        self.hub.poll_telegram()
        self.assertEqual(self.a.sent, [])

    def test_the_chat_is_read_without_an_alert_waiting(self):
        """A message sent with no alert out was never read: the loop polled only with an alert out."""
        self.assertTrue(self.hub.chat_on())
        self.assertFalse(self.hub._live())

    def test_an_old_message_is_said_missed_not_answered(self):
        import time as _t
        self.updates.append({"update_id": 500, "message": {"chat": {"id": 4242}, "text": "how is the mount?",
                                                           "date": _t.time() - 3600}})
        self.hub.poll_telegram()
        self.assertEqual(self.a.sent, [])
        self.assertIn("Missed", self.out[-1]["text"])

    def test_alert_buttons_still_work_beside_the_chat(self):
        self.press("not-a-card-or-reply")
        out = self.hub.poll_telegram()
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0]["ok"])


if __name__ == "__main__":
    unittest.main()
