"""Remote roof Open / Close from the page: a move needs two-factor sign-in plus a visual check; Stop needs nothing.

Who: the user only, on this rig's page. Never the AI advisor, never an alert button, never Telegram (none of them can
reach these calls with the factors). STOP needs nothing, ever: it is the roof's ordinary Stop (roof.py).
Per move, all of:
  1. the page password (set by the user here; kept as a salted scrypt hash, 0600; 5 wrong tries lock it 15 min);
  2. a fresh 6-digit code from the user's authenticator app, passed to the ROOF CONTROLLER unchanged: the controller
     checks it (its secret lives only on the roof Pi), so no rig can move the roof without the user's code;
  3. the visual check: the page shows the observatory cameras and the user ticks "I see both scopes parked and nothing
     in the roof's path";
  4. the interlock, gathered here and shown before the buttons: the roof's state known and still; every rig under the
     roof parked at AstroCave's park (the controller's own verdicts); the camera judge; for opening, no rain and the
     sky watcher (Guardian) not "bad". "Can't tell" counts as no. End switches: optional for the concept test —
     shown as "not fitted" and not blocking while ``switches_required`` is off.
Dry run (on by default, the concept test): every factor and check runs, and the controller is asked to say what it
would do without clicking a relay. A dry run is sent to the controller only when the controller says it can do one
(``remote.dry_run`` in its GET /api/roof); an older controller is never sent a move it might carry out.
Every attempt is recorded (the day record, the journal, a phone alert), passed or refused, with its reasons.
No host imports: the app hands in the roof service, the record and the alert.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

TRIES = 5
LOCK_S = 15 * 60
# Kept simple: the password once per page tab, with NO time limit; a rig restart or Lock forgets it. Each move still needs a fresh code.
RAIN_IN_H = 0.0   # any rain rate above this blocks opening
# By day the Open checks could read an early-morning Guardian sweep ("bad") as the sky now. Guardian counts
# stars, so it can only judge cloud in the dark and sweeps only then. Rain now comes from the rig's own station (fresh); Guardian's sky verdict
# counts only in the dark and only while fresh; by day it is shown as not used (the pictures are the check).
STATION_FRESH_S = 30 * 60
GUARDIAN_FRESH_S = 60 * 60
DAYLIGHT_SUN_DEG = -6.0   # Sun above this (civil twilight): Guardian's star count cannot judge the sky


@dataclass
class RemoteSettings:
    enabled: bool = False             # off until the user turns it on (Settings > Roof > Remote)
    dry_run: bool = True              # the concept test: everything but the relay
    switches_required: bool = False   # the reed switches are optional for now
    judge_required: bool = True       # the camera judge must say yes for a real move
    rigs: list = field(default_factory=lambda: ["pier1", "pier2"])   # the scopes under the roof
    cameras: list = field(default_factory=list)   # [{"name", "url"}]: picture URLs shown to the user (JPEG)
    guardian_url: str = ""            # e.g. http://192.168.1.231:8097: rain and the sky state


def _hash(pw: str, salt: bytes) -> bytes:
    return hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


class RemoteRoof:
    def __init__(self, state_dir: Path, roof, fetch_json: Callable[[str], dict] | None = None,
                 record: Callable[..., None] | None = None, alert: Callable[[str, str, str], None] | None = None,
                 clock=time.time, station: Callable[[], dict] | None = None,
                 sun_alt: Callable[[], float | None] | None = None) -> None:
        self.dir = Path(state_dir) / "roof"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file, self.pw_file = self.dir / "remote.json", self.dir / "remote-password"
        self.roof, self.clock = roof, clock
        self.fetch_json = fetch_json or self._fetch
        self.record = record or (lambda *a, **k: None)
        self.station = station or (lambda: {})    # the rig's own weather station: {"utc", "rain_rate_mm", ...}
        self.sun_alt = sun_alt or (lambda: None)
        self.alert = alert or (lambda *a, **k: None)
        self.settings = RemoteSettings()
        self.fails: list[float] = []
        self.last: dict = {}
        self._lock = threading.Lock()
        self._unlock: str | None = None   # sha256 of the unlock token: memory only, one at a time, no expiry
        try:
            d = json.loads(self.file.read_text())
            self.settings = RemoteSettings(**{k: v for k, v in d.items() if k in RemoteSettings.__dataclass_fields__})
        except (OSError, ValueError, TypeError):
            pass

    # ------------------------------------------------------------------ settings
    @staticmethod
    def _fetch(url: str) -> dict:
        import urllib.request  # noqa: PLC0415
        with urllib.request.urlopen(url, timeout=6) as r:
            return json.loads(r.read())

    def password_set(self) -> bool:
        return self.pw_file.exists()

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "password_set": self.password_set(), "locked_s": self.locked_s(),
                "last": dict(self.last)}

    # ------------------------------------------------------------------ the unlock (password once, no time limit)
    def unlock(self, password: str) -> dict:
        """The page password once,
        then a token for that page tab with no time limit; each move still needs a fresh authenticator code and the
        "I see both scopes" press. The token lives in this process only (a restart forgets it), one at a time."""
        with self._lock:
            if not self.settings.enabled:
                raise PermissionError("remote roof is turned off (Settings > Roof > Remote)")
            if self.locked_s():
                raise PermissionError(f"locked after {TRIES} wrong passwords: {self.locked_s() // 60 + 1} min")
            if not self._pw_ok(str(password or "")):
                self.fails.append(self.clock())
                raise PermissionError("wrong password")
            tok = secrets.token_urlsafe(24)
            self._unlock = hashlib.sha256(tok.encode()).hexdigest()
            return {"unlock": tok}

    def lock_now(self) -> None:
        self._unlock = None

    def _unlock_ok(self, tok: str) -> bool:
        u = self._unlock
        if not tok or not u:
            return False
        return hmac.compare_digest(hashlib.sha256(tok.encode()).hexdigest(), u)

    def update(self, changes: dict) -> dict:
        allowed = set(RemoteSettings.__dataclass_fields__) | {"password", "old_password"}
        bad = sorted(set(changes) - allowed)
        if bad:
            raise ValueError(f"unknown setting(s): {', '.join(bad)}")
        if "password" in changes:
            new_pw = str(changes["password"] or "")
            if self.password_set() and not self._pw_ok(str(changes.get("old_password") or "")):
                raise PermissionError("the current remote-roof password is needed to change it")
            if len(new_pw) < 10:
                raise ValueError("the remote-roof password: 10 characters at least")
            salt = secrets.token_bytes(16)
            tmp = self.pw_file.with_suffix(".tmp")
            with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                f.write(salt.hex() + ":" + _hash(new_pw, salt).hex())
            tmp.replace(self.pw_file)
        s = asdict(self.settings)
        for k, v in changes.items():
            if k in RemoteSettings.__dataclass_fields__:
                s[k] = v
        for k in ("enabled", "dry_run", "switches_required", "judge_required"):
            s[k] = bool(s[k])
        if not isinstance(s["rigs"], list) or not all(isinstance(x, str) for x in s["rigs"]):
            raise ValueError("rigs: a list of rig names")
        cams = s["cameras"]
        if not isinstance(cams, list) or not all(isinstance(c, dict) and str(c.get("url", "")).startswith("http")
                                                 for c in cams):
            raise ValueError('cameras: [{"name": "...", "url": "http://..."}]')
        if s["guardian_url"] and not str(s["guardian_url"]).startswith("http"):
            raise ValueError("guardian_url: http://host:port")
        if s["enabled"] and not self.password_set():
            raise ValueError("set the remote-roof password first")
        self.settings = RemoteSettings(**s)
        self.file.write_text(json.dumps(asdict(self.settings), indent=1))
        return self.status()

    def locked_s(self) -> int:
        now = self.clock()
        self.fails = [t for t in self.fails if now - t < LOCK_S]
        return int(LOCK_S - (now - self.fails[-TRIES])) if len(self.fails) >= TRIES else 0

    def _pw_ok(self, pw: str) -> bool:
        try:
            salt_hex, want = self.pw_file.read_text().strip().split(":", 1)
        except (OSError, ValueError):
            return False
        return hmac.compare_digest(_hash(pw, bytes.fromhex(salt_hex)).hex(), want)

    # ------------------------------------------------------------------ the interlock
    def controller(self) -> dict | None:
        url = getattr(self.roof.settings, "url", "")
        if not url:
            return None
        try:
            return self.fetch_json(url.rstrip("/") + "/api/roof")
        except Exception:  # noqa: BLE001 - not answering: every check reads "can't tell"
            return None

    def checks(self, action: str) -> list[dict]:
        """Every check, each {name, ok: True | False | None (can't tell), blocks: bool, why}."""
        out = []

        def add(name, ok, why, blocks=True):
            out.append({"name": name, "ok": ok, "blocks": bool(blocks), "why": why})
        c = self.controller()
        if c is None:
            add("roof controller", None, "does not answer: nothing can be checked")
            return out
        st = c.get("state")
        add("roof state", st in ("open", "closed", "stopped") if st else None,
            f"{st or 'unknown'} ({c.get('source', '?')})" + (" — moving" if c.get("moving_s") else ""))
        if action == "open" and st == "open" or action == "close" and st == "closed":
            add("needed", False, f"the roof is already {st}")
        votes = {v.get("name"): v for v in c.get("rigs") or []}
        for name in self.settings.rigs:
            v = votes.get(name)
            if v is None:
                add(f"{name} parked", None, "the controller has no word from it")
            else:
                add(f"{name} parked", True if v.get("parked") else (False if v.get("parked") is False else None),
                    str(v.get("why") or ""))
        age = c.get("rigs_age_s")
        if isinstance(age, (int, float)) and age > 60:
            add("rig readings fresh", False, f"the controller's rig readings are {age:.0f} s old")
        fitted = bool(c.get("end_switches_fitted"))
        if fitted:
            sw_ok = (st == "open" and c.get("open_switch") and not c.get("closed_switch")) or \
                    (st == "closed" and c.get("closed_switch") and not c.get("open_switch"))
            add("end switches", bool(sw_ok), f"open {c.get('open_switch')}, closed {c.get('closed_switch')}")
        else:
            add("end switches", None, "not fitted (optional for the concept test)" if not self.settings.switches_required
                else "not fitted, and required", blocks=self.settings.switches_required)
        judge = c.get("judge") or c.get("camera")
        if isinstance(judge, dict):
            add("camera judge", True if judge.get("ok") else (False if judge.get("ok") is False else None),
                str(judge.get("why") or ""), blocks=self.settings.judge_required)
        else:
            add("camera judge", None, "not reported by the controller yet", blocks=self.settings.judge_required)
        if action == "open":
            g = None
            if self.settings.guardian_url:
                try:
                    hist = self.fetch_json(self.settings.guardian_url.rstrip("/") + "/history.json?n=1")
                    g = hist[0] if isinstance(hist, list) and hist else None
                except Exception:  # noqa: BLE001
                    g = None
            g_age = self._age_s((g or {}).get("utc"))
            g_fresh = g is not None and g_age is not None and g_age <= GUARDIAN_FRESH_S
            # rain: the rig's own station first (fresh), else a fresh Guardian reading; none: can't tell (blocks)
            try:
                st = self.station() or {}
            except Exception:  # noqa: BLE001
                st = {}
            s_age = self._age_s(st.get("utc"))
            if st.get("rain_rate_mm") is not None and s_age is not None and s_age <= STATION_FRESH_S:
                mm = float(st["rain_rate_mm"])
                add("no rain", mm <= RAIN_IN_H * 25.4, f"rain rate {mm / 25.4:.2f} in/h (station {st.get('id', '')}, "
                    f"{s_age / 60:.0f} min ago)")
            elif g_fresh and (g.get("weather") or {}).get("rain_rate_in_h") is not None:
                rate = g["weather"]["rain_rate_in_h"]
                add("no rain", rate <= RAIN_IN_H, f"rain rate {rate} in/h (Guardian, {g.get('local', '')})")
            else:
                add("no rain", None, "no fresh rain reading (station " + (f"{s_age / 60:.0f} min old" if s_age is not None
                                                                          else "not answering") + ")")
            # the sky: Guardian judges cloud from stars, so only in the dark, and only from a fresh sweep
            try:
                sun = self.sun_alt()
            except Exception:  # noqa: BLE001
                sun = None
            when = f"{g.get('local', '')}, " if g else ""
            if sun is not None and sun > DAYLIGHT_SUN_DEG:
                add("sky watcher", None, "daytime: Guardian judges cloud by counting stars, so it is not used by day "
                    "(look at the pictures)", blocks=False)
            elif g is None:
                add("sky watcher", None, "no Guardian reading", blocks=bool(self.settings.guardian_url))
            elif not g_fresh:
                add("sky watcher", None, f"Guardian's last reading is too old to use ({when}"
                    f"{(g_age or 0) / 3600:.1f} h ago)", blocks=True)
            else:
                gs = str(g.get("state") or "unknown")
                add("sky watcher", gs != "bad", f"Guardian: {gs} ({when}{g_age / 60:.0f} min ago)", blocks=gs == "bad")
        return out

    def _age_s(self, utc) -> float | None:
        try:
            t = time.strptime(str(utc)[:19], "%Y-%m-%dT%H:%M:%S")
        except (TypeError, ValueError):
            return None
        import calendar  # noqa: PLC0415
        return max(0.0, self.clock() - calendar.timegm(t))

    @staticmethod
    def say(result: dict) -> str:
        """One plain line for the page."""
        a = result.get("action", "")
        if result.get("ok"):
            return (f"✓ Dry run OK: the roof would have {'opened' if a == 'open' else 'closed'} (nothing moved)"
                    if result.get("dry_run") else f"✓ The roof is {'opening' if a == 'open' else 'closing'}")
        why = str(result.get("refused") or "").removeprefix("refuse: ")
        why = why.split(";")[0].strip() if why.startswith("the roof reads") else why
        return ("✗ Not moved" + (" (dry run)" if result.get("dry_run") else "") + ": " + why)[:300]

    def buttons(self) -> dict:
        """For the two buttons: per action, can it go, and the single first reason when not."""
        out = {}
        for a in ("open", "close"):
            cs = self.checks(a)
            b = self.blocking(cs)
            first = b[0] if b else None
            why = ("all checks OK" if not first else (first["why"] if first["name"] == "needed"
                                                      else f"{first['name']}: {first['why'] or 'cannot tell'}"))
            out[a] = {"ok": not b, "why": why[:1].upper() + why[1:],
                      "checks": cs}
        return out

    @staticmethod
    def blocking(checks: list[dict]) -> list[dict]:
        return [c for c in checks if c["blocks"] and c["ok"] is not True]

    def capabilities(self, c: dict | None) -> dict:
        r = (c or {}).get("remote") or {}
        return {"totp": bool(r.get("totp")), "dry_run": bool(r.get("dry_run"))}

    # ------------------------------------------------------------------ a move
    def move(self, action: str, password: str, code: str, seen: bool, dry_run: bool | None = None,
             who: str = "you (page)", unlock: str = "") -> dict:
        if action not in ("open", "close"):
            raise ValueError("open or close (Stop is the roof's own Stop: no factors needed)")
        dry = self.settings.dry_run if dry_run is None else (bool(dry_run) or self.settings.dry_run)
        aid = uuid.uuid4().hex[:10]
        with self._lock:
            refused = ""
            checks: list[dict] = []
            if not self.settings.enabled:
                refused = "remote roof is turned off (Settings > Roof > Remote)"
            elif self.locked_s():
                refused = f"locked after {TRIES} wrong passwords: {self.locked_s() // 60 + 1} min"
            elif not (self._unlock_ok(str(unlock or "")) or self._pw_ok(str(password or ""))):
                if password:
                    self.fails.append(self.clock())
                refused = "wrong password" if password else "unlock forgotten (the rig restarted): type the password again"
            elif not re.fullmatch(r"\d{6}", str(code or "").strip()):
                refused = "the 6-digit code from your authenticator app"
            elif not seen:
                refused = "tick that you see both scopes parked and nothing in the roof's path"
            else:
                checks = self.checks(action)
                block = self.blocking(checks)
                if block and not dry:
                    refused = "; ".join(f"{b['name']}: {b['why'] or 'cannot tell'}" for b in block)
        result = {"id": aid, "action": action, "dry_run": dry, "checks": checks, "utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))}
        if refused:
            result.update(ok=False, refused=refused)
            return self._done(result, who)
        c = self.controller()
        cap = self.capabilities(c)
        # the controller's flags (acaveroof): dry_run = it checks the code and answers without a relay (mode
        # dry or on, authenticator enrolled); totp = real moves allowed (mode on)
        if not dry and not cap["totp"]:
            result.update(ok=False, controller="the roof controller does not allow real remote moves "
                          "(its remote mode is not on): nothing was sent to it",
                          would=f"{action} the roof" if not self.blocking(checks) else "refuse: " + "; ".join(
                              b["name"] for b in self.blocking(checks)))
            result["refused"] = result["controller"]
            return self._done(result, who)
        if dry and not cap["dry_run"]:
            result.update(ok=True, controller="the roof controller cannot do a dry run yet (remote off or no "
                          "authenticator enrolled): nothing was sent to it",
                          would=f"{action} the roof" if not self.blocking(checks) else "refuse")
            return self._done(result, who)
        body = {"totp": str(code).strip(), "audit_id": aid, "dry_run": dry, "mount_parked": True,
                "by": who, "checks": [{k: c2[k] for k in ("name", "ok", "why")} for c2 in checks]}
        try:
            resp = self.roof.remote_post(action, body)
            result.update(ok=bool(resp.get("ok", True)) and not resp.get("refused"), controller=resp)
            if resp.get("refused"):
                result["refused"] = str(resp["refused"])[:300]
            elif not result["ok"] and str(resp.get("would", "")).startswith("refuse"):   # a dry run said no
                result["refused"] = str(resp["would"])[:300]
            if resp.get("would"):
                result["would"] = str(resp["would"])[:300]
        except Exception as exc:  # noqa: BLE001 - the controller said no, or did not answer
            result.update(ok=False, refused=f"the roof controller: {exc}"[:300])
        return self._done(result, who)

    def _done(self, result: dict, who: str) -> dict:
        result["say"] = self.say(result)
        self.last = result
        word = "dry run" if result.get("dry_run") else "MOVE"
        verdict = "passed" if result.get("ok") else f"refused: {result.get('refused', '')}"
        text = f"Remote roof {result['action']} ({word}) {verdict}"
        try:
            self.record("roof", text[:300], who, audit_id=result["id"], dry_run=result.get("dry_run"),
                        checks=result.get("checks"), refused=result.get("refused", ""))
        except Exception:  # noqa: BLE001
            pass
        try:
            self.alert("Remote roof", text[:300], "ok" if result.get("ok") else "warn")
        except Exception:  # noqa: BLE001
            pass
        return result
