"""Phone alerts you can answer, and the idle-tracking guard. An alert is no use to someone away from the site if
nothing on the rig listens for the answer, and a rig left tracking after a manual session (Sun, roof open) can run for
hours with nothing parking it and nothing asking. Two parts:

ReplyHub
    An alert can carry up to three buttons (ntfy "http" actions). A button publishes a short reply
    ``<alert id> <one-time code> <action>`` to the rig's own REPLY topic: a second long random topic, never shown to
    the assistant or written to logs. The rig reads that topic itself (outbound polling: it works through NAT, no
    ports are opened, no other computer is needed). A reply is acted on only when it names a live alert, carries that
    alert's code, is within its time (30 min), has not been used, and the action is one the alert offered. Only
    safe-direction actions exist here: Park (Home first when needed, roof state from the roof controller), Home,
    Stop plan, Stop Sun watch, Snooze, "I'm on it". Each runs through the same checks as the page buttons, and the
    rig answers with a second alert: done, or refused and why.

IdleGuard
    The mount tracking, not parked, and nothing using it (no plan, no exposure, no video, no Sun watch or Sun job,
    no guiding) for ``idle_min`` minutes -> an answerable alert [Park] [Snooze 30 min] [I'm on it]. With no answer
    after ``auto_park_min`` more minutes it parks by itself (the safe direction; the alert says when), unless that
    is turned off. Activity of any kind resets it.
"""

from __future__ import annotations

import hmac
import json
import logging
import re
import secrets
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .files import write_atomic

log = logging.getLogger(__name__)

TTL_S = 1800.0
POLL_S = 15.0
CHAT_POLL_S = 3.0      # the advisor chat in Telegram: a message is read within a few seconds
CHAT_MAX_AGE_S = 900   # older messages (sent while the rig was not reading) are not answered as if new
LABELS = {"park": "Park", "home": "Home", "stop_plan": "Stop plan", "stop_sun": "Stop Sun watch",
          "snooze": "Snooze 30 min", "onit": "I'm on it"}
_REPLY = re.compile(r"^\s*([A-Za-z0-9]{6,16})\s+([A-Za-z0-9_\-]{8,40})\s+([a-z_]{2,16})\s*$")


def _utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


@dataclass
class Pending:
    id: str
    code: str
    title: str
    actions: list
    created: float
    expires: float
    context: dict = field(default_factory=dict)
    used: str = ""


class ReplyHub:
    """``handlers``: action -> fn(context) -> (ok, text). ``fetch(url) -> str`` and ``clock`` for tests."""

    def __init__(self, state_dir: Path, notifier, handlers: dict[str, Callable[[dict], tuple[bool, str]]],
                 clock=time.time, fetch=None) -> None:
        self.path = state_dir / "alert-replies.json"
        self.notifier, self.handlers, self.clock = notifier, dict(handlers), clock
        self._fetch = fetch or self._get
        self._lock = threading.Lock()
        self.pending: dict[str, Pending] = {}
        self.history: list[dict] = []
        self.reply_topic, self.since, self.tg_offset = "", "", 0
        self.on_text = None     # Telegram chat -> the AI advisor (telegramchat.TelegramChat)
        self.on_button = None
        try:
            d = json.loads(self.path.read_text())
            self.reply_topic, self.since = str(d.get("reply_topic") or ""), str(d.get("since") or "")
            self.tg_offset = int(d.get("tg_offset") or 0)
        except (OSError, ValueError):
            pass
        if not re.fullmatch(r"[A-Za-z0-9_\-]{16,64}", self.reply_topic):
            self.reply_topic = "acave-r-" + secrets.token_urlsafe(18).replace("-", "x").replace("_", "y")
            self._save()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- state ------------------------------------------------------------------------------------------------------
    def _save(self) -> None:
        try:
            write_atomic(self.path, json.dumps({"reply_topic": self.reply_topic, "since": self.since,
                                                "tg_offset": self.tg_offset}))
            self.path.chmod(0o600)
        except OSError as exc:
            log.warning("alert replies: %s", exc)

    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            live = [{"id": p.id, "title": p.title, "actions": p.actions, "expires_utc": _utc(p.expires)}
                    for p in self.pending.values() if not p.used and p.expires > now]
        return {"listening": bool(self._thread and self._thread.is_alive()), "pending": live,
                "history": self.history[-20:]}

    # -- asking -------------------------------------------------------------------------------------------------------
    def ask(self, title: str, text: str, level: str, actions: list[str], context: dict | None = None,
            ttl: float = TTL_S, force: bool = False) -> str:
        """Send an alert with buttons. Returns its id, or "" when it was not sent (alerts off, a repeat, the cap)."""
        acts = [a for a in actions if a in self.handlers][:3]
        now = self.clock()
        pid, code = secrets.token_hex(4), secrets.token_urlsafe(12)
        server = self.notifier.settings.server.rstrip("/")
        buttons = "; ".join(f"http, {LABELS.get(a, a)}, {server}/{self.reply_topic}, method=POST, "
                            f"body={pid} {code} {a}, clear=true" for a in acts)
        p = Pending(pid, code, title, acts, now, now + ttl, dict(context or {}))
        with self._lock:
            self.pending[pid] = p
            for k in [k for k, v in self.pending.items() if v.expires < now - 3600]:
                del self.pending[k]
        tg = [(LABELS.get(a, a), f"{pid} {code} {a}") for a in acts]
        ok = self.notifier.send(title, text, level, force=force, actions=buttons or None, buttons=tg or None)
        if not ok:
            with self._lock:
                self.pending.pop(pid, None)
            return ""
        self.start()
        return pid

    # -- answering ----------------------------------------------------------------------------------------------------
    def handle(self, message: str) -> dict:
        """One reply from the phone. Never raises; every outcome is recorded and (unless malformed) answered."""
        now = self.clock()
        m = _REPLY.match(str(message or ""))
        if not m:
            return self._record(now, "", "", False, "not a reply (ignored)", answer=False)
        pid, code, action = m.groups()
        with self._lock:
            p = self.pending.get(pid)
            why = ""
            if p is None:
                why = "unknown alert"
            elif not hmac.compare_digest(p.code, code):
                why = "wrong code"
            elif p.used:
                why = f"already answered ({p.used})"
            elif now > p.expires:
                why = "too late: the alert's buttons last 30 min"
            elif action not in p.actions:
                why = f"that alert did not offer {action}"
            if why:
                # a wrong code or an unknown alert is not answered on the phone (nothing to tell a stranger)
                return self._record(now, pid, action, False, why, answer=p is not None and why != "wrong code",
                                    title=p.title if p else "")
            p.used = action
        fn = self.handlers[action]
        try:
            ok, text = fn(dict(p.context, alert_id=pid, action=action))
        except Exception as exc:  # noqa: BLE001 - the page's checks refuse with an exception: report it, act on nothing
            ok, text = False, str(exc)
        return self._record(now, pid, action, bool(ok), text, answer=True, title=p.title)

    def _record(self, now: float, pid: str, action: str, ok: bool, text: str, answer: bool, title: str = "") -> dict:
        rec = {"utc": _utc(now), "alert": pid, "action": action, "ok": ok, "text": str(text)[:300]}
        self.history.append(rec)
        del self.history[:-100]
        log.info("alert reply %s %s: %s %s", pid, action, "done" if ok else "refused", text)
        if answer and action:
            label = LABELS.get(action, action)
            self.notifier.send(f"{label}: {'done' if ok else 'refused'}", (text or ("done" if ok else "refused"))
                               + (f" (answer to: {title})" if title else ""), "ok" if ok else "warn", force=True)
        return rec

    # -- listening ----------------------------------------------------------------------------------------------------
    def start(self) -> "ReplyHub":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="alert-replies", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _live(self) -> bool:
        now = self.clock()
        with self._lock:
            return any(not p.used and p.expires > now for p in self.pending.values())

    def chat_on(self) -> bool:
        """Telegram is read whenever the chat with the advisor is on, not only while an answerable alert waits
        (otherwise a message sent to the bot at another time is never read)."""
        try:
            return bool(self.on_text) and self.notifier.telegram_ready() and \
                bool(getattr(self.notifier.settings, "telegram_ai", True))
        except Exception:  # noqa: BLE001
            return False

    def _loop(self) -> None:
        while not self._stop.is_set():
            live, chat = self._live(), self.chat_on()
            try:
                if live:
                    self.poll_once()
                elif chat:
                    self.poll_telegram()
            except Exception as exc:  # noqa: BLE001 - offline for a while: keep trying
                log.info("alert replies: poll: %s", exc)
            self._stop.wait(POLL_S if live else (CHAT_POLL_S if chat else POLL_S))

    def poll_telegram(self) -> list[dict]:
        """Button presses in Telegram: only from the configured chat; each press is acknowledged."""
        if not self.notifier.telegram_ready():
            return []
        # text messages too, for the AI advisor (telegramchat.py, set as on_text / on_button)
        r = self.notifier.tg_api("getUpdates", {"offset": self.tg_offset, "timeout": 0,
                                                "allowed_updates": ["callback_query", "message"]})
        out = []
        mine = str(self.notifier.settings.telegram_chat)
        for u in r.get("result") or []:
            self.tg_offset = max(self.tg_offset, int(u.get("update_id", 0)) + 1)
            msg = u.get("message") or {}
            if msg:
                if str((msg.get("chat") or {}).get("id", "")) == mine and msg.get("text") and self.on_text:
                    age = self.clock() - float(msg.get("date") or self.clock())
                    if age > CHAT_MAX_AGE_S:
                        try:
                            self.notifier.tg_api("sendMessage", {"chat_id": mine, "text": (
                                f"Missed: your message from {int(age // 60)} min ago was not read in time "
                                f"(\"{str(msg['text'])[:80]}\"). Send it again if it still matters.")})
                        except Exception:  # noqa: BLE001
                            pass
                        continue
                    try:
                        self.on_text(str(msg["text"]))
                    except Exception as exc:  # noqa: BLE001 - one bad message never stops the replies
                        log.warning("alert replies: Telegram message: %s", exc)
                continue   # anyone else's message: ignored, never answered
            cq = u.get("callback_query") or {}
            chat = str(((cq.get("message") or {}).get("chat") or {}).get("id", ""))
            if not cq or chat != mine:
                continue   # someone else's press (or not a press): ignored, never answered
            data = str(cq.get("data") or "")
            if data.startswith("ai:") and self.on_button:
                try:
                    ok, said = self.on_button(data)
                except Exception as exc:  # noqa: BLE001
                    ok, said = False, str(exc)
                try:
                    self.notifier.tg_api("answerCallbackQuery", {"callback_query_id": cq.get("id"),
                                                                 "text": str(said)[:60]})
                except Exception as exc:  # noqa: BLE001
                    log.info("alert replies: Telegram ack: %s", exc)
                continue
            rec = self.handle(data)
            out.append(rec)
            try:
                self.notifier.tg_api("answerCallbackQuery", {"callback_query_id": cq.get("id"),
                                                             "text": ("Done" if rec["ok"] else "Refused")[:60]})
            except Exception as exc:  # noqa: BLE001
                log.info("alert replies: Telegram ack: %s", exc)
        self._save()
        return out

    def poll_once(self) -> list[dict]:
        out = []
        try:
            out += self.poll_telegram()
        except Exception as exc:  # noqa: BLE001 - ntfy is still read
            log.info("alert replies: Telegram poll: %s", exc)
        if not self.notifier.settings.ntfy:
            return out
        return out + self.poll_ntfy()

    def poll_ntfy(self) -> list[dict]:
        server = self.notifier.settings.server.rstrip("/")
        since = self.since or "45m"
        body = self._fetch(f"{server}/{self.reply_topic}/json?poll=1&since={urllib.parse.quote(since)}")
        out = []
        for line in (body or "").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("event") != "message":
                continue
            if ev.get("id"):
                self.since = str(ev["id"])
            out.append(self.handle(str(ev.get("message") or "")))
        if out:
            self._save()
        return out

    @staticmethod
    def _get(url: str) -> str:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.read().decode("utf-8", "replace")


@dataclass
class IdleSettings:
    enabled: bool = True
    idle_min: float = 30.0
    auto_park: bool = True
    auto_park_min: float = 30.0      # after the alert, with no answer


class IdleGuard:
    """``activity()`` -> dict: tracking, parked, slewing, plus a "busy" list naming whatever uses the mount/camera
    ("plan", "exposure", "video", "Sun watch", "Sun centring", "guiding" ...). ``park()`` -> (ok, text)."""

    def __init__(self, state_dir: Path, hub: ReplyHub, activity: Callable[[], dict], park: Callable[[], tuple],
                 rig_name=lambda: "AstroCave", clock=time.time) -> None:
        self.path = state_dir / "idle-guard.json"
        self.hub, self.activity, self.park, self.rig_name, self.clock = hub, activity, park, rig_name, clock
        self.settings = IdleSettings()
        try:
            d = json.loads(self.path.read_text())
            self.settings = IdleSettings(**{k: v for k, v in d.items() if k in asdict(IdleSettings())})
        except (OSError, ValueError, TypeError):
            pass
        self.idle_since: float | None = None
        self.alert_id = ""
        self.alerted_at: float | None = None
        self.quiet_until = 0.0
        self.last = ""
        self._stop = threading.Event()

    def update(self, changes: dict) -> dict:
        s = asdict(self.settings)
        for k, v in changes.items():
            if k not in s:
                raise ValueError(f"unknown setting: {k}")
            s[k] = type(s[k])(v)
        if not (5 <= s["idle_min"] <= 240 and 5 <= s["auto_park_min"] <= 240):
            raise ValueError("idle_min and auto_park_min: 5 to 240 minutes")
        self.settings = IdleSettings(**s)
        write_atomic(self.path, json.dumps(asdict(self.settings)))
        return self.status()

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "idle_since_utc": _utc(self.idle_since) if self.idle_since else "",
                "alert": self.alert_id, "quiet_until_utc": _utc(self.quiet_until) if self.quiet_until > self.clock()
                else "", "last": self.last}

    def quiet(self, minutes: float, why: str) -> tuple[bool, str]:
        self.quiet_until = self.clock() + minutes * 60
        self.alert_id, self.alerted_at = "", None
        self.last = why
        return True, why

    def tick(self) -> str:
        """One look (every minute). Returns what it did: "", "alerted", "parked", "park failed: ..."."""
        now = self.clock()
        if not self.settings.enabled:
            return ""
        a = self.activity() or {}
        idle = bool(a.get("tracking")) and not a.get("parked") and not a.get("slewing") and not a.get("busy")
        if not idle:
            self.idle_since, self.alert_id, self.alerted_at = None, "", None
            return ""
        if self.idle_since is None:
            self.idle_since = now
        if now < self.quiet_until:
            return ""
        idle_min = (now - self.idle_since) / 60
        if self.alerted_at is None:
            if idle_min < self.settings.idle_min:
                return ""
            parks_at = now + self.settings.auto_park_min * 60
            when = time.strftime("%H:%M", time.localtime(parks_at))
            text = (f"The mount has been tracking for {idle_min:.0f} min with nothing using it"
                    f" (pointing at: {a.get('target') or 'unknown'}; roof {a.get('roof') or 'unknown'}). "
                    + (f"It parks itself at {when} unless you answer." if self.settings.auto_park
                       else "Answer Park to park it."))
            self.alert_id = self.hub.ask("Idle: tracking with nothing running", text, "warn",
                                         ["park", "snooze", "onit"], {"from": "idle guard"}, force=True)
            self.alerted_at = now
            self.last = f"alerted at {_utc(now)}"
            return "alerted"
        if self.settings.auto_park and now - self.alerted_at >= self.settings.auto_park_min * 60:
            p = self.hub.pending.get(self.alert_id)
            if p is not None and p.used:
                return ""
            if p is not None:
                p.used = "auto park"
            try:
                ok, text = self.park()
            except Exception as exc:  # noqa: BLE001
                ok, text = False, str(exc)
            self.hub.notifier.send("Idle: parked by itself" if ok else "Idle: could not park",
                                   text, "ok" if ok else "bad", force=True)
            self.alerted_at, self.alert_id = None, ""
            self.idle_since = None if ok else now
            self.last = ("parked" if ok else f"park failed: {text}") + f" at {_utc(now)}"
            return "parked" if ok else f"park failed: {text}"
        return ""

    def start(self, every_s: float = 60.0) -> "IdleGuard":
        def loop() -> None:
            while not self._stop.wait(every_s):
                try:
                    self.tick()
                except Exception as exc:  # noqa: BLE001
                    log.warning("idle guard: %s", exc)
        threading.Thread(target=loop, name="idle-guard", daemon=True).start()
        return self
