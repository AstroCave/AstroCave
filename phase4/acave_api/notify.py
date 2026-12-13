"""Phone alerts: a watcher that sends whatever needs the user to their phone.

Free and keyless: ntfy (https://ntfy.sh, or your own ntfy server). The rig posts to a topic; the ntfy app on the phone
subscribes to it. The topic name is the only secret: AstroCave makes a long random one, and anyone who knows it can
read the alerts, so it is never shown to the assistant or put in logs.

Off until the user turns it on. Alert texts never carry the site's place or network addresses (they are taken out
here too), and the same text is sent at most once in ``REPEAT_S``; at most ``DAY_MAX`` a day.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from acave_devices.errors import ConfigError

from .files import write_atomic

log = logging.getLogger(__name__)

REPEAT_S = 1800.0
REPEAT_MAX_S = 6 * 3600.0   # a problem that goes on is repeated with growing gaps (30 min, 1 h, 2 h ... 6 h)
FORGET_S = 12 * 3600.0      # ... and counts as new again after this long without it
DAY_MAX = 40
BAD_EXTRA = 20              # failures still get through after the day's cap has been used up by lesser notes
# "reconnecting the power box (attempt 76)" every 5 minutes would use up the day's 40 alerts in a few hours, each a
# "new" text: counters inside a text do not make it a new alert
_COUNTERS = re.compile(r"\(attempt \d+\)|next try in \d+ s|attempt \d+")
LEVELS = {"info": 0, "ok": 0, "report": 1, "warn": 2, "bad": 3}
PRIORITY = {"bad": "high", "warn": "default", "report": "default", "ok": "low", "info": "low"}
TAGS = {"bad": "rotating_light", "warn": "warning", "report": "telescope", "ok": "white_check_mark", "info": "telescope"}
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_COORD = re.compile(r"\b(?:lat|lon|latitude|longitude)\s*[=:]?\s*-?\d+(?:\.\d+)?", re.I)


def clean(text: str) -> str:
    """No network addresses or site coordinates in anything that leaves the rig."""
    return _COORD.sub("(location hidden)", _IPV4.sub("(address hidden)", str(text)))


@dataclass
class NotifySettings:
    enabled: bool = False
    server: str = "https://ntfy.sh"
    topic: str = ""
    min_level: str = "warn"        # warn: warnings, failures and the night's report; bad: failures and the report
    ntfy: bool = True              # channels: ntfy (topic above) and/or Telegram (a bot of the user's)
    telegram: bool = False
    telegram_chat: str = ""        # the chat id the bot writes to and the only one whose buttons count
    telegram_ai: bool = True       # messages typed in that chat go to the AI advisor (telegramchat.py)
    # the rig page's address in alert links (a report's "open" link), e.g. its VPN name
    # for off-site (http://pier1:8080); empty: the rig's own address on its network
    link_base: str = ""

    def check(self) -> None:
        if not re.fullmatch(r"https?://[A-Za-z0-9.\-:]+(/[A-Za-z0-9._\-/]*)?", self.server or ""):
            raise ConfigError("server: an http(s) address, e.g. https://ntfy.sh")
        if self.topic and not re.fullmatch(r"[A-Za-z0-9_\-]{16,64}", self.topic):
            raise ConfigError("topic: 16-64 letters, digits, - or _ (long and random: anyone who knows it reads it)")
        if self.min_level not in ("warn", "bad"):
            raise ConfigError("min_level: warn or bad")
        if self.link_base and not re.fullmatch(r"https?://[A-Za-z0-9.\-:\[\]]+/?", self.link_base):
            raise ConfigError("link_base: the page's address, e.g. http://pier1:8080 (a VPN name works off-site)")
        if self.telegram_chat and not re.fullmatch(r"-?\d{3,20}", self.telegram_chat):
            raise ConfigError("telegram_chat: the chat's number (from the bot's getUpdates, e.g. 123456789)")


class Notifier:
    def __init__(self, state_dir: Path, rig_name=lambda: "AstroCave", send=None, clock=time.time,
                 send_tg=None) -> None:
        self.path = state_dir / "notify.json"
        self.tg_token_path = state_dir / "telegram-token"   # the bot's token: 0600, never shown or logged
        self.rig_name, self.clock = rig_name, clock
        self._send = send or self._post
        self._send_tg = send_tg or self._post_tg
        self.settings = NotifySettings()
        try:
            d = json.loads(self.path.read_text())
            known = {f.name for f in fields(NotifySettings)}
            self.settings = NotifySettings(**{k: v for k, v in d.items() if k in known})
            self.settings.check()
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, ConfigError) as exc:
            log.warning("notify: ignoring unreadable %s: %s", self.path.name, exc)
            self.settings = NotifySettings()
        if not self.settings.topic:
            self.settings.topic = "acave-" + secrets.token_urlsafe(18).replace("-", "x").replace("_", "y")
            self._save()
        self._lock = threading.Lock()
        self._sent: dict[str, tuple[float, int]] = {}   # text (without its counters) -> (last sent, times sent)
        self._day: tuple[str, int] = ("", 0)
        self.last: dict = {}

    def _save(self) -> None:
        try:
            write_atomic(self.path, json.dumps(asdict(self.settings), indent=1))
            self.path.chmod(0o600)
        except OSError as exc:
            log.warning("notify: %s", exc)

    def status(self, show_topic: bool = False) -> dict:
        s = asdict(self.settings)
        if not show_topic:
            s["topic"] = "(hidden)"
        s["telegram_token_set"] = self.telegram_ready(token_only=True)
        return {"settings": s, "last": dict(self.last), "last_telegram": dict(getattr(self, "last_telegram", {}) or {}),
                "subscribe": f"{self.settings.server.rstrip('/')}/{self.settings.topic}" if show_topic else ""}

    def update(self, changes: dict) -> dict:
        allowed = {"enabled", "server", "min_level", "new_topic", "ntfy", "telegram", "telegram_chat",
                   "telegram_token", "telegram_ai", "link_base"}
        bad = sorted(set(changes) - allowed)
        if bad:
            raise ConfigError(f"unknown setting(s): {', '.join(bad)}")
        new = NotifySettings(**asdict(self.settings))
        if "enabled" in changes:
            new.enabled = bool(changes["enabled"])
        if "server" in changes:
            new.server = str(changes["server"]).strip().rstrip("/")
        if "min_level" in changes:
            new.min_level = str(changes["min_level"])
        for k in ("ntfy", "telegram", "telegram_ai"):
            if k in changes:
                setattr(new, k, bool(changes[k]))
        if "telegram_chat" in changes:
            new.telegram_chat = str(changes["telegram_chat"]).strip()
        if "link_base" in changes:
            new.link_base = str(changes["link_base"] or "").strip().rstrip("/")
        if "telegram_token" in changes:   # typed by the user on the page; stored apart, never sent back
            tok = str(changes["telegram_token"] or "").strip()
            if tok and not re.fullmatch(r"\d{5,15}:[A-Za-z0-9_\-]{30,60}", tok):
                raise ConfigError("telegram_token: the token @BotFather gave (digits:letters)")
            if tok:
                write_atomic(self.tg_token_path, tok)
                self.tg_token_path.chmod(0o600)
            else:
                self.tg_token_path.unlink(missing_ok=True)
        # with the token and the chat saved but the Telegram switch off, nothing would go
        # there; filling in both turns Telegram on (the switch still turns it off)
        if ("telegram_token" in changes or "telegram_chat" in changes) and "telegram" not in changes \
                and new.telegram_chat and self.telegram_ready(token_only=True):
            new.telegram = True
        if changes.get("new_topic"):
            new.topic = "acave-" + secrets.token_urlsafe(18).replace("-", "x").replace("_", "y")
        new.check()
        self.settings = new
        self._save()
        return self.status(show_topic=True)

    def wanted(self, level: str) -> bool:
        if not self.settings.enabled:
            return False
        return level == "report" or LEVELS.get(level, 0) >= LEVELS[self.settings.min_level]

    def telegram_ready(self, token_only: bool = False) -> bool:
        try:
            has = self.tg_token_path.stat().st_size > 0
        except OSError:
            has = False
        return has if token_only else bool(has and self.settings.telegram and self.settings.telegram_chat)

    def tg_api(self, method: str, payload: dict) -> dict:
        """One Telegram Bot API call (outbound HTTPS). The token never leaves this function or reaches a log."""
        tok = self.tg_token_path.read_text().strip()
        req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/{method}",
                                     data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Telegram {method}: HTTP {exc.code}") from None
        except OSError as exc:
            raise RuntimeError(f"Telegram {method}: {type(exc).__name__}") from None

    def send(self, title: str, text: str, level: str = "warn", force: bool = False, actions: str | None = None,
             buttons: list | None = None, link: str = "") -> bool:
        """Queue one alert (in the background). False when it is off, below the level, a repeat or over the day's cap.
        ``actions``: an ntfy "Actions" header (answerable alerts, alertreply.py); forced alerts still
        need alerts turned on. ``link``: a page the alert opens (ntfy's Click, a Telegram
        button), e.g. a finished report; it is never put in the text."""
        if force and not self.settings.enabled and actions:
            return False
        if not force and not self.wanted(level):
            return False
        now = self.clock()
        key = f"{level}:{title}:{_COUNTERS.sub('', text)}"
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        with self._lock:
            last, times = self._sent.get(key, (-1e18, 0))
            if now - last > FORGET_S:
                times = 0
            gap = min(REPEAT_MAX_S, REPEAT_S * 2 ** max(0, times - 1))
            if not force and times and now - last < gap:
                return False
            n = self._day[1] if self._day[0] == day else 0
            if not force and n >= DAY_MAX + (BAD_EXTRA if level == "bad" else 0):
                return False
            self._sent[key] = (now, times + 1)
            self._day = (day, n + 1)
            for k in [k for k, (t, _) in self._sent.items() if now - t > FORGET_S]:
                del self._sent[k]
        msg = (clean(f"{self.rig_name()}: {title}"), clean(text), level, actions, buttons)
        threading.Thread(target=self._deliver, args=msg, kwargs={"link": link} if link else {}, name="notify",
                         daemon=True).start()
        return True

    def _deliver(self, title: str, text: str, level: str, actions: str | None = None,
                 buttons: list | None = None, link: str = "") -> None:
        errors = []
        if self.telegram_ready():
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
            try:
                if link:
                    self._send_tg(title, text, level, buttons, link=link)
                else:
                    self._send_tg(title, text, level, buttons)
                self.last_telegram = {"utc": stamp, "title": title, "ok": True}
            except Exception as exc:  # noqa: BLE001 - ntfy may still get through
                errors.append(f"Telegram: {exc}")
                self.last_telegram = {"utc": stamp, "title": title, "ok": False, "error": str(exc)[:200]}
                log.warning("notify: Telegram not sent (%s): %s", title, exc)
        if not self.settings.ntfy:
            self.last = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())), "title": title,
                         "ok": not errors, **({"error": errors[0][:200]} if errors else {})}
            return
        try:
            if actions or link:
                self._send(title, text, level, **({"actions": actions} if actions else {}),
                           **({"link": link} if link else {}))
            else:
                self._send(title, text, level)
            self.last = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())), "title": title,
                         "ok": True}
        except Exception as exc:  # noqa: BLE001 - an alert that cannot go out is logged, nothing else stops
            log.warning("notify: not sent (%s): %s", title, exc)
            self.last = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock())), "title": title,
                         "ok": False, "error": str(exc)[:200]}

    def _post_tg(self, title: str, text: str, level: str, buttons: list | None = None, link: str = "") -> None:
        mark = {"bad": "\U0001F6A8 ", "warn": "\u26A0\uFE0F ", "ok": "\u2705 "}.get(level, "")
        payload = {"chat_id": self.settings.telegram_chat, "text": f"{mark}{title}\n{text}"[:4000],
                   "disable_web_page_preview": True}
        rows = []
        if buttons:
            rows.append([{"text": label, "callback_data": data[:64]} for label, data in buttons])
        if link:
            rows.append([{"text": "Open the report", "url": link}])
        if rows:
            payload["reply_markup"] = {"inline_keyboard": rows}
        r = self.tg_api("sendMessage", payload)
        if not r.get("ok") and link:
            # Telegram refuses some addresses in a button (a bare network address): the alert still goes, without it
            payload.pop("reply_markup", None)
            if buttons:
                payload["reply_markup"] = {"inline_keyboard": rows[:1]}
            r = self.tg_api("sendMessage", payload)
        if not r.get("ok"):
            raise RuntimeError(f"Telegram refused: {str(r.get('description'))[:120]}")

    def _post(self, title: str, text: str, level: str, actions: str | None = None, link: str = "") -> None:
        url = f"{self.settings.server.rstrip('/')}/{self.settings.topic}"
        from . import netguard  # noqa: PLC0415 - the user's own ntfy server is theirs to choose (allowed sites)
        netguard.allow(urllib.parse.urlsplit(url).hostname or "", "your ntfy server (alerts)")
        extra = {"Actions": actions.encode("latin-1", "replace").decode("latin-1")} if actions else {}
        if link:
            extra["Click"] = link.encode("latin-1", "replace").decode("latin-1")
        req = urllib.request.Request(url, data=text.encode("utf-8")[:4000], method="POST", headers={**extra,
            # HTTP headers are Latin-1: a ° or a dash that is not would fail the whole alert
            "Title": title[:200].replace("—", "-").replace("–", "-").replace("→", "->")
            .encode("latin-1", "replace").decode("latin-1"),
            "Priority": PRIORITY.get(level, "default"), "Tags": TAGS.get(level, "telescope")})
        with urllib.request.urlopen(req, timeout=20) as r:
            r.read()
