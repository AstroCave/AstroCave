"""Roll-off roof: AstroCave asks a small roof controller (a second Pi at the gate opener) to open, close or stop.

The controller sits at the roof motor, drives its Open and Close inputs through relays and reads two end
switches (roof fully closed, roof fully open). It answers over the network:

    GET  <url>/api/roof              {"state": "open|closed|opening|closing|stopped|fault",
                                      "open_switch": bool, "closed_switch": bool, "error": ""}
    POST <url>/api/roof/open|close|stop   (header "Authorization: Bearer <password>",
                                           body {"mount_parked": bool})

The roof only moves with the mount parked (both ways: a roof moving past a pointed scope can hit it), and
only when asked with confirm. While the roof is not fully open, Go To is refused, so nothing slews into a
closed roof. If the roof has not reached its end switch well after its usual travel time, AstroCave sends
Stop and reports a fault. The controller's password is kept in a file only the service can read.

Stop also goes straight to a network relay switch (Shelly Gen2+ RPC) wired across the opener's Stop input
(``stop_url``), so a hung roof controller can never keep the roof from stopping. The switch pulses itself off after 0.5 s.
"""

from __future__ import annotations

import hashlib
import json
import re
import logging
import secrets
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings

log = logging.getLogger("acave.roof")

STATES = ("open", "closed", "opening", "closing", "stopped", "fault")
STALE_S = 20.0  # no answer for this long: the roof's state is unknown. Was 10 s;
#   a slow controller (a Pi 1) sometimes answers in seconds, and two slow polls made
#   "unknown" and blocked every Go To. Still under one roof travel (22 s).
OVERRUN = 1.5  # a move not finished after this many times the usual travel time is a fault


@dataclass
class RoofSettings:
    enabled: bool = False
    url: str = ""  # the roof controller, e.g. http://192.168.1.50:8090
    travel_s: float = 60.0  # how long the roof usually takes to open or close
    block_goto: bool = True  # refuse Go To while the roof is not fully open
    stop_url: str = ""  # the Shelly wired to the opener's Stop (e.g. http://192.168.1.29): Stop goes there too

    def check(self) -> None:
        if self.enabled and not self.url.startswith(("http://", "https://")):
            raise ConfigError("the roof controller address must start with http:// (e.g. http://192.168.1.50:8090)")
        if self.stop_url and not self.stop_url.startswith(("http://", "https://")):
            raise ConfigError("the Stop switch address must start with http:// (e.g. http://192.168.1.29)")
        if not 5 <= float(self.travel_s) <= 600:
            raise ConfigError("the roof travel time must be 5-600 s")


def _http(method: str, url: str, body: dict | None, headers: dict, timeout: float) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={**headers, **({"Content-Type": "application/json"} if data else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the user's own controller
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            j = json.loads(exc.read() or b"{}")   # the remote endpoints say why in "refused"/"error"
            why = j.get("detail") or j.get("refused") or j.get("error") or exc.reason
        except ValueError:
            why = exc.reason
        raise DeviceError(f"the roof controller refused: {why}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise DeviceError(f"the roof controller does not answer ({exc})") from exc


def _digest(challenge: str, password: str, method: str, uri: str, user: str = "admin") -> str:
    """A Shelly Gen2+ digest answer (SHA-256), for a Shelly with its password on."""
    ch = {}
    for part in challenge.replace("Digest ", "", 1).split(","):
        if "=" in part:
            k, v = part.strip().split("=", 1)
            ch[k] = v.strip('"')
    h = lambda x: hashlib.sha256(x.encode()).hexdigest()   # noqa: E731
    cnonce, nc = secrets.token_hex(8), "00000001"
    realm, nonce = ch.get("realm", ""), ch.get("nonce", "")
    ha1, ha2 = h(user + ":" + realm + ":" + password), h(method + ":" + uri)
    resp = h(":".join((ha1, nonce, nc, cnonce, "auth", ha2)))
    return (f'Digest username="{user}", realm="{realm}", nonce="{nonce}", uri="{uri}", '
            f'algorithm=SHA-256, response="{resp}", qop=auth, nc={nc}, cnonce="{cnonce}"')


def shelly_stop(url: str, password: str = "", timeout: float = 4.0) -> None:
    """Press the opener's Stop through the Shelly (Switch 0 on; its auto-off ends the press)."""
    body = json.dumps({"id": 1, "method": "Switch.Set", "params": {"id": 0, "on": True}}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/rpc", data=body, headers={"Content-Type": "application/json"})
    try:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the user's own switch
                reply = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            if exc.code != 401 or not password:
                raise DeviceError(f"the Stop switch refused (HTTP {exc.code})") from exc
            req.add_header("Authorization", _digest(exc.headers.get("WWW-Authenticate", ""), password, "POST", "/rpc"))
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                reply = json.loads(r.read() or b"{}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise DeviceError(f"the Stop switch does not answer ({exc})") from exc
    if "error" in reply:
        raise DeviceError(f"the Stop switch: {reply['error']}")


def _utc(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RoofService:
    def __init__(self, state_dir: Path, mount_parked: Callable[[], bool],
                 http: Callable[..., dict] | None = None, clock: Callable[[], float] = time.time,
                 poll_s: float = 2.0, press_stop: Callable[[str, str], None] | None = None) -> None:
        self.dir = Path(state_dir) / "roof"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file, self.secret = self.dir / "settings.json", self.dir / "password"
        self.stop_secret = self.dir / "stop-password"   # the Shelly's, only if its password is on
        self.press_stop = press_stop or shelly_stop
        self.mount_parked, self._http, self.clock, self.poll_s = mount_parked, http or _http, clock, poll_s
        self.on_move: Callable[[str, list, list], None] | None = None   # what, every rig's verdict, the user's checks
        # Every change of the roof's known state (old, new, the controller's answer), for the journal.
        # "unknown" (a missed answer) is not a change: a Wi-Fi blip must not fill the journal.
        self.on_state: Callable[[str, str, dict], None] | None = None
        self._last_known = ""
        self.settings = RoofSettings()
        try:
            d = json.loads(self.file.read_text())
            self.settings = RoofSettings(**{k: v for k, v in d.items() if k in {f.name for f in fields(RoofSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self.roof: dict = {}  # the controller's last answer
        self.seen = 0.0  # when it last answered
        self.error = ""
        self.command: dict = {}  # the move asked for: what, when, by when
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()

    def start(self) -> RoofService:
        threading.Thread(target=self._loop, name="roof", daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._wake.set()

    # ------------------------------------------------------------- settings
    def update_settings(self, changes: dict) -> dict:
        changes = dict(changes)
        password = changes.pop("password", None)
        stop_password = changes.pop("stop_password", None)
        unknown = set(changes) - {f.name for f in fields(RoofSettings)}
        if unknown:
            raise ConfigError(f"unknown roof setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(RoofSettings, self.settings, changes)
        new.url = new.url.strip().rstrip("/")
        new.stop_url = new.stop_url.strip().rstrip("/")
        new.check()
        if password is not None:   # written once, never read back out
            fd = os.open(self.secret, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(str(password))
            os.chmod(self.secret, 0o600)
        if stop_password is not None:
            fd = os.open(self.stop_secret, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(str(stop_password))
        with self._lock:
            self.settings = new
            self.roof, self.seen, self.error, self.command = {}, 0.0, "", {}
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        self._wake.set()
        return self.status()

    # --------------------------------------------------------------- state
    def state(self) -> str:
        """open / closed / opening / closing / stopped / fault, "unknown" without a recent answer, "off"."""
        if not self.settings.enabled:
            return "off"
        if not self.seen or self.clock() - self.seen > STALE_S:
            return "unknown"
        st = str(self.roof.get("state", ""))
        return st if st in STATES else "unknown"

    def motion_block(self) -> str:
        """Why no mount may move now ("" when it may): the roof is moving, stopped part-way or at fault. Go To
        is refused separately unless the roof is fully open; this also covers park, home, unpark and nudges. A roof
        controller that does not answer does not block these: a dead controller must never keep a mount from
        parking."""
        if not self.settings.enabled:
            return ""
        st = self.state()
        if st in ("opening", "closing"):
            return f"the roof is {st}: nothing moves until it has stopped at an end"
        if st in ("stopped", "fault"):
            return (f"the roof is {'stopped part-way' if st == 'stopped' else 'at fault'}: check it and bring it to "
                    "an end (open or closed) first")
        return ""

    def goto_block(self) -> str:
        """Why a Go To must not go ahead now ("" when it may)."""
        if not self.settings.enabled or not self.settings.block_goto:
            return ""
        st = self.state()
        if st == "open" and self.standin():
            # The roof script holds the relays and answers for the controller: a move may start any moment
            return "the roof script is running (the roof may move at any moment): wait until it has finished"
        if st == "open":
            return ""
        if st == "unknown":
            if self.seen and self.clock() - self.seen <= STALE_S:   # it answers, but has no end switches and no word from the roof script yet
                why = str(self.roof.get("why") or "")
                return (f"the roof controller does not know where the roof is ({why})" if why else
                        "the roof controller does not know where the roof is yet (no end switches, no move from the roof script since it started): open the roof with the script first")
            return "the roof controller does not answer, so the roof may be closed"
        return f"the roof is {st}, not fully open: open the roof first"

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "password_set": self.secret.exists(), "state": self.state(),
                "roof": dict(self.roof), "seen_utc": _utc(self.seen) if self.seen else "", "error": self.error,
                "command": dict(self.command), "goto_block": self.goto_block()}

    def source(self) -> dict:
        """Where the state comes from: "switches" (the reed switches) or "declared" (the user's word,
        written by the roof script after each move it makes, until the switches are fitted), and when."""
        src = str(self.roof.get("source") or "")
        age = self.roof.get("declared_age_s")
        # "restart" (the controller restarted after its own last move: unknown until the user's word), why,
        # and the word's age, shown on the page (a day-old word read "open" after the roof Pi rebooted)
        return {"source": src if src in ("switches", "declared", "timed", "restart") else "",
                "declared_utc": str(self.roof.get("declared_utc") or ""),
                "declared_age_s": float(age) if isinstance(age, (int, float)) else None,
                "why": str(self.roof.get("why") or "")[:300]}

    def standin(self) -> str:
        """The roof script's note while it answers for the controller: "" otherwise, or when stale."""
        if not self.seen or self.clock() - self.seen > STALE_S:
            return ""
        return str(self.roof.get("standin") or "")[:200]

    def brief(self) -> dict | None:
        if not self.settings.enabled:
            return None
        # read_only: no password here, so this rig only watches the roof (the roof is moved from one place only)
        return {"state": self.state(), "error": self.error, "command": self.command.get("what", ""),
                "rigs": list(self.roof.get("rigs") or []),   # every mount under the roof
                "switch_warning": str(self.roof.get("switch_warning") or "")[:300],
                "end_switches_fitted": bool(self.roof.get("end_switches_fitted")),   # no switches = say what it last knew
                **self.source(), "read_only": not self.secret.exists(), "standin": self.standin(),
                "switch_test": self.switch_test()}

    def switch_test(self) -> dict | None:
        """What the end switches under test say (display only: never used for a decision here)."""
        t = self.roof.get("switch_test")
        if not isinstance(t, dict) or not self.seen or self.clock() - self.seen > STALE_S:
            return None
        st = str(t.get("state") or "")
        lv = lambda v: v if v in (0, 1) else None   # noqa: E731
        pat = str(t.get("pattern") or "")
        return {"state": st if st in ("closed", "open", "moving", "fault", "unknown") else "unknown",
                # What the two switches read right now, shown even when the logic does not vouch for it yet
                "pattern": pat if pat in ("closed", "open", "moving", "fault") else "",
                "why": str(t.get("why") or "")[:300], "closed_level": lv(t.get("closed_level")),
                "open_level": lv(t.get("open_level")), "open_wire_proven": bool(t.get("open_wire_proven")),
                # The roof Pi says whether a clean switch answer is now the roof state
                "testing_only": t.get("testing_only") is not False}

    # ------------------------------------------------------------- actions
    def open(self, confirm: bool = False, checked: list | None = None, password: str | None = None,
             code: str | None = None) -> dict:
        return self._move("open", confirm, checked, password, code)

    def close_roof(self, confirm: bool = False, checked: list | None = None, password: str | None = None,
                   code: str | None = None) -> dict:
        return self._move("close", confirm, checked, password, code)

    def stop(self) -> dict:
        """Stop the roof now: never refused. Through the controller AND straight through the Stop switch, so either
        one is enough; an error only when neither got through."""
        self._require_enabled()
        errors = self._stop_all()
        with self._lock:
            self.command = {}
        self._poll()
        if errors and len(errors) == (1 + bool(self.settings.stop_url)):
            raise DeviceError("STOP did not get through: " + "; ".join(errors) + ". Stop the roof with the remote")
        return self.status()

    def _stop_all(self) -> list[str]:
        errors = []
        try:
            self._post("stop")
        except DeviceError as exc:
            errors.append(f"controller: {exc}")
        if self.settings.stop_url:
            try:
                pw = self.stop_secret.read_text().strip() if self.stop_secret.exists() else ""
                self.press_stop(self.settings.stop_url, pw)
            except DeviceError as exc:
                errors.append(f"Stop switch: {exc}")
        for e in errors:
            log.error("roof stop: %s", e)
        return errors

    def _move(self, what: str, confirm: bool, checked: list | None = None, password: str | None = None,
              code: str | None = None) -> dict:
        self._require_enabled()
        if not confirm:
            raise DeviceError(f"{what} the roof needs confirming: it moves the roof")
        if not self._parked():
            raise DeviceError(f"the mount is not parked: park it before you {what} the roof")
        self._poll()
        st = self.state()
        if st == "unknown":
            raise DeviceError("the roof controller does not answer: the roof's position is not known")
        if (what, st) in (("open", "open"), ("close", "closed")):
            return self.status()
        # Open / Close carry the roof
        # controller's password typed with the press; once the controller takes it, it is kept for this rig's
        # status reads. A refusal says so plainly, so the page can ask again.
        pw = (password or "").strip() or None
        # Every Open / Close also needs the 6-digit code from the user's authenticator, on any
        # network. The code is checked by the roof controller itself (its secret never leaves the roof Pi) before
        # the password move is sent; a wrong code moves nothing.
        self._check_code(what, code)
        try:
            resp = self._post(what, checked, pw)
        except DeviceError as exc:
            if "password" in str(exc).lower():
                raise DeviceError(f"roof password: the roof controller refused the password{' typed' if pw else ' saved here'}"
                                  f"; nothing moved. Type the roof controller's password and press {what.title()} again") from exc
            raise
        if pw:
            self._keep_password(pw)
        self._code_took = None   # moved: the next move needs a new code
        now = self.clock()
        if self.on_move is not None:   # the record: who asked, and what every mount said
            try:
                votes = resp.get("rigs") if isinstance(resp, dict) else None
                self.on_move(what, list(votes or []), list(checked or []))
            except Exception as exc:  # noqa: BLE001 - the record never stops the roof
                log.warning("roof: record: %s", exc)
        with self._lock:
            self.error = ""
            self.command = {"what": what, "sent_utc": _utc(now), "deadline": now + self.settings.travel_s * OVERRUN}
        log.info("roof: %s asked (it was %s)", what, st)
        self._wake.set()
        return self.status()

    def _check_code(self, what: str, code: str | None) -> None:
        """The authenticator code, checked on the roof Pi through its remote endpoint as a dry run (no relay): it takes
        each code once. No code, a wrong one, or a controller that cannot check codes: nothing moves."""
        c = str(code or "").strip()
        if not re.fullmatch(r"\d{6}", c):
            raise DeviceError("2FA code: type the 6-digit code from your authenticator app with the password; "
                              "nothing moved")
        # the roof Pi takes each code once: a press asked again (a rig that is off: "have you looked?") reuses the
        # code it already took, for the same move, within two minutes
        key = hashlib.sha256(f"{what}:{c}".encode()).hexdigest()
        took = getattr(self, "_code_took", None)
        if took and took[0] == key and self.clock() < took[1]:
            return
        body = {"totp": c, "dry_run": True, "mount_parked": True, "by": f"Roof panel ({what}: code check)",
                "audit_id": f"panel-{secrets.token_hex(5)}"}
        try:
            self._http("POST", f"{self.settings.url}/api/roof/remote/{what}", body, {}, 30.0)
        except DeviceError as exc:
            msg = str(exc)
            if "authenticator code" in msg or "wrong codes" in msg:
                raise DeviceError(f"2FA code: {msg.removeprefix('the roof controller refused: ')}; nothing moved. "
                                  f"Wait for a new code and press {what.title()} again") from exc
            if "does not answer" in msg:
                raise
            raise DeviceError(f"2FA: the roof controller cannot check a code ({msg.removeprefix('the roof controller refused: ')})"
                              "; nothing moved") from exc
        self._code_took = (key, self.clock() + 120.0)

    def _parked(self) -> bool:
        try:
            return bool(self.mount_parked())
        except Exception:  # noqa: BLE001 - not knowing is not parked
            return False

    def _require_enabled(self) -> None:
        if not self.settings.enabled or not self.settings.url:
            raise DeviceError("no roof controller is set up (Settings → Roof)")

    def _headers(self) -> dict:
        try:
            pw = self.secret.read_text().strip()
        except OSError:
            pw = ""
        return {"Authorization": f"Bearer {pw}"} if pw else {}

    def _keep_password(self, pw: str) -> None:
        fd = os.open(self.secret, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(pw)
        os.chmod(self.secret, 0o600)

    def _post(self, what: str, checked: list | None = None, password: str | None = None) -> dict:
        body = {"mount_parked": self._parked()}
        if checked:   # rigs the user has looked at (switched off, not answering): the controller decides
            body["checked"] = [str(x)[:40] for x in checked][:10]
        # The controller looks at every rig twice (3 s apart) before it moves: allow for it
        headers = {"Authorization": f"Bearer {password}"} if password else self._headers()
        return self._http("POST", f"{self.settings.url}/api/roof/{what}", body, headers, 30.0)

    def declare(self, state: str, password: str | None = None) -> dict:
        """The page's "I see it open / closed" buttons: the user tells AstroCave the roof state.
        The controller keeps the word (as setup.sh --say does); nothing moves. The roof password is
        typed with the press (or the one kept here); the code is not asked, as nothing moves."""
        self._require_enabled()
        if state not in ("open", "closed"):
            raise DeviceError("say open or closed")
        pw = (password or "").strip() or None
        headers = {"Authorization": f"Bearer {pw}"} if pw else self._headers()
        try:
            self._http("POST", f"{self.settings.url}/api/roof/declare", {"state": state}, headers, 10.0)
        except DeviceError as exc:
            if "password" in str(exc).lower():
                raise DeviceError("roof password: the roof controller refused the password"
                                  f"{' typed' if pw else ' saved here'}; your word was not kept. Type the roof "
                                  "controller's password and press again") from exc
            if "404" in str(exc) or "not found" in str(exc).lower():
                raise DeviceError("the roof controller is older than these buttons: use setup.sh --say "
                                  f"{state} on the roof Pi (or install the roof update)") from exc
            raise
        if pw:
            self._keep_password(pw)
        log.info("roof: the user says it is %s (page)", state)
        self._poll()
        return self.status()

    def remote_post(self, what: str, body: dict) -> dict:
        """A remote move carrying the user's authenticator code for the controller to check.
        Its own address (POST /api/roof/remote/open|close): a controller without remote moves answers 404 and never
        moves. No password from this rig: the code is the user's, checked on the roof Pi."""
        self._require_enabled()
        if what not in ("open", "close"):
            raise DeviceError("open or close")
        return self._http("POST", f"{self.settings.url}/api/roof/remote/{what}", body, {}, 30.0)

    # ---------------------------------------------------------------- poll
    def _poll(self) -> None:
        if not self.settings.enabled or not self.settings.url:
            return
        try:
            try:
                r = self._http("GET", f"{self.settings.url}/api/roof", None, self._headers(), 5.0)
            except DeviceError:
                # one quick second try: a slow or briefly restarting controller is not "not answering"
                self._stop.wait(1.0)
                r = self._http("GET", f"{self.settings.url}/api/roof", None, self._headers(), 5.0)
        except DeviceError as exc:
            if self.error != str(exc):
                log.warning("roof: %s", exc)
            self.error = str(exc)
            return
        with self._lock:
            self.roof, self.seen = r if isinstance(r, dict) else {}, self.clock()
            if self.error.startswith("the roof controller does not answer"):
                self.error = ""
            if self.roof.get("error"):
                self.error = str(self.roof["error"])
        self._note_state()
        self._check_move()

    def _note_state(self) -> None:
        st = self.state()
        if st in ("unknown", "off") or st == self._last_known:
            return
        old, self._last_known = self._last_known, st
        if self.on_state:
            try:
                self.on_state(old, st, dict(self.roof))
            except Exception:  # noqa: BLE001 - the record must never stop the roof watch
                log.exception("roof: on_state")

    def _check_move(self) -> None:
        c, st = self.command, self.state()
        if not c:
            return
        goal = "open" if c["what"] == "open" else "closed"
        if st == goal:
            log.info("roof: %s", goal)
            self.command = {}
        elif st == "fault":
            self.command = {}
        elif self.clock() > c["deadline"]:
            self.command = {}
            self.error = (f"the roof did not reach {goal} within {self.settings.travel_s * OVERRUN:.0f} s: "
                          "stopped it. Check the roof")
            log.error("roof: %s", self.error)
            self._stop_all()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._poll()
            except Exception:  # noqa: BLE001 - keep polling
                log.exception("roof poll")
            self._wake.wait(self.poll_s)
            self._wake.clear()
