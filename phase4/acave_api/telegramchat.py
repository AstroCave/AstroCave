"""Chatting with the AI advisor from Telegram, exactly as if chatting with it on the page.

Text messages from the user's own chat (the chat number in Settings > Phone alerts, the only one that counts) go to the
rig's assistant exactly as if typed on the page; its answers come back to Telegram. Its action cards come as a message
with [Approve] [Decline] buttons and go through the same checks as on the page. A card that needs the user's words
(the roof, the Sun) is approved only when the user types those words in the chat: the AI can never say them.
  /new   start a new conversation      /stop   stop the assistant      /cancel   forget a card waiting for words
One bot per rig: two rigs reading one bot take each other's messages (Telegram hands each message to one reader).
No host imports: the app hands in the notifier (sending) and the assistant.
"""

from __future__ import annotations

import logging
import re
import threading
import time

log = logging.getLogger(__name__)

SHOWN = ("assistant", "note", "error")
FOLLOW_MAX_S = 20 * 60
TG_MAX = 3900


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(s or "").lower())).strip()


class TelegramChat:
    def __init__(self, notifier, assistant, clock=time.time, poll_s: float = 1.5) -> None:
        self.n, self.a, self.clock, self.poll_s = notifier, assistant, clock, poll_s
        self.seen: set[str] = set()
        self.await_words: tuple[str, str] | None = None   # (card id, the words) waiting to be typed
        self._follow: threading.Thread | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ sending
    def say(self, text: str, buttons: list | None = None) -> None:
        text = str(text or "").strip() or "(empty)"
        parts = [text[i:i + TG_MAX] for i in range(0, len(text), TG_MAX)]
        for i, part in enumerate(parts):
            payload = {"chat_id": self.n.settings.telegram_chat, "text": part, "disable_web_page_preview": True}
            if buttons and i == len(parts) - 1:
                payload["reply_markup"] = {"inline_keyboard": [[{"text": t, "callback_data": d[:64]}
                                                                for t, d in buttons]]}
            try:
                self.n.tg_api("sendMessage", payload)
            except Exception as exc:  # noqa: BLE001 - the page still has the whole conversation
                log.warning("telegram chat: not sent: %s", exc)

    def enabled(self) -> bool:
        return bool(getattr(self.n.settings, "telegram_ai", True)) and self.n.telegram_ready()

    # ------------------------------------------------------------------ incoming
    def handle_text(self, text: str) -> None:
        """One message typed in the user's chat."""
        text = str(text or "").strip()
        if not text or not self.enabled():
            return
        low = text.lower().split()[0] if text.split() else ""
        if low in ("/start", "/help"):
            self.say("This chat is the rig's AI advisor: write as on the page. /new starts a new conversation, "
                     "/stop stops it, /cancel forgets a card waiting for your words.")
            return
        if low == "/new":
            try:
                self.a.new_chat()
                self.seen = {e["id"] for e in self.a.status()["transcript"]}
                self.say("New conversation started.")
            except Exception as exc:  # noqa: BLE001
                self.say(f"Not started: {exc}")
            return
        if low == "/stop":
            self.a.stop()
            self.await_words = None
            self.say("Stopped.")
            return
        if low == "/cancel":
            self.await_words = None
            self.say("Forgotten: the card is still on the page (Decline it there or here).")
            return
        if self.await_words:
            cid, words = self.await_words
            if _norm(text) == _norm(words):
                self.await_words = None
                self._answer(cid, True, words=True)
            else:
                self.say(f"Those are not the words, so nothing was done. Type exactly: {words}\n"
                         "(or press Decline, or /cancel)")
            return
        self._seed()
        try:
            self.a.send("[sent from Telegram: keep the answer short]\n" + text)
        except Exception as exc:  # noqa: BLE001 - busy, turned off, limit reached ...
            self.say(f"The advisor did not take it: {exc}")
            return
        self.follow()

    def handle_button(self, data: str) -> tuple[bool, str]:
        """A press on a card's button: "ai:<card id>:y" or ":n". Returns (ok, short answer for the press)."""
        m = re.fullmatch(r"ai:([0-9a-f]{6,16}):([yn])", str(data or ""))
        if not m:
            return False, "not a card"
        cid, yn = m.groups()
        card = self._card(cid)
        if card is None or card.get("state") != "waiting":
            return False, "that card is no longer waiting"
        if yn == "n":
            return self._answer(cid, False)
        if card.get("words"):
            self.await_words = (cid, card["words"])
            self.say(f"Only you can say these words. Type them to approve \"{card.get('title')}\":\n{card['words']}")
            return True, "type the words"
        return self._answer(cid, True)

    # ------------------------------------------------------------------ inside
    def _card(self, cid: str) -> dict | None:
        for e in self.a.status()["transcript"]:
            if e.get("kind") == "card" and e.get("id") == cid:
                return e
        return None

    def _answer(self, cid: str, approve: bool, words: bool = False) -> tuple[bool, str]:
        try:
            self.a.answer(cid, approve, words=words)
        except Exception as exc:  # noqa: BLE001
            self.say(f"Not done: {exc}")
            return False, str(exc)[:60]
        self.say("Approved: the advisor goes on." if approve else "Declined.")
        self.follow()
        return True, "approved" if approve else "declined"

    def _seed(self) -> None:
        with self._lock:
            if not (self._follow and self._follow.is_alive()):
                self.seen = {e["id"] for e in self.a.status()["transcript"]}

    def follow(self) -> None:
        """Send the advisor's new answers and cards until it is done (in the background)."""
        with self._lock:
            if self._follow and self._follow.is_alive():
                return
            self._follow = threading.Thread(target=self._run, name="telegram-chat", daemon=True)
            self._follow.start()

    def step(self) -> bool:
        """Send what is new once. True while there is more to wait for (running, or a card waiting)."""
        st = self.a.status()
        waiting = False
        for e in st["transcript"]:
            if e.get("kind") == "card" and e.get("state") == "waiting":
                waiting = True
            if e["id"] in self.seen:
                continue
            if e.get("kind") in SHOWN:
                self.seen.add(e["id"])
                self.say(e.get("text", ""))
            elif e.get("kind") == "card" and e.get("state") == "waiting":
                self.seen.add(e["id"])
                why = f"\n{e['why']}" if e.get("why") else ""
                note = "\n(needs your words)" if e.get("words") else ""
                self.say(f"The advisor asks: {e.get('title')}{why}{note}",
                         buttons=[("Approve", f"ai:{e['id']}:y"), ("Decline", f"ai:{e['id']}:n")])
            elif e.get("kind") == "user":
                self.seen.add(e["id"])
        return bool(st.get("running")) or waiting

    def _run(self) -> None:
        t0 = self.clock()
        quiet = 0
        while self.clock() - t0 < FOLLOW_MAX_S:
            try:
                more = self.step()
            except Exception as exc:  # noqa: BLE001
                log.warning("telegram chat: %s", exc)
                more = False
            quiet = 0 if more else quiet + 1
            if quiet >= 3:
                return
            time.sleep(self.poll_s)
