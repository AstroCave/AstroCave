"""AstroCave's own user accounts and personal API tokens.

The API sits behind AstroCave's own usernames and passwords, not a system username and password like the roof's.
End users run scripts and read stats against the rig.

These are AstroCave's users, not the computer's: kept in ``<state_dir>/accounts.json`` (mode 0600, replaced whole on
every save). Nothing changes until the first admin is made: with no account (and no shared web password) the rig is
open on the private network exactly as before. Once one exists every /api/ request needs a credential: the page's
sign-in (a session cookie) or a personal API token sent as ``Authorization: Bearer acv_...``. The old shared password
and api.toml's token keep working as an admin-equivalent ("legacy") credential, so nothing that uses them breaks.

Passwords are scrypt hashes with a salt of their own; tokens and session ids are kept only as SHA-256 digests (the
token is shown once, when it is made). Roles, smallest first:

  viewer    reads (GET) only, and not the reads that show secrets (alert topics, settings exports, the roof cameras)
  operator  a viewer plus every change that is not admin's (plans, follow-ups, dismissals, ...). Motion still needs
            what it needs today: the user's own words, the roof checks; an account changes none of that
  admin     everything: accounts, installs, settings that hold keys or passwords, the setup password, the remote roof
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Callable

from acave_devices.errors import ConfigError

log = logging.getLogger(__name__)

ROLES = ("viewer", "operator", "admin")
RANK = {r: i for i, r in enumerate(ROLES)}
COOKIE = "acave_session"
TOKEN_PREFIX = "acv_"
SESSION_S = 14 * 86400          # a page sign-in lasts two weeks
MIN_PASSWORD, MAX_PASSWORD = 10, 256
SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1}
SAVE_SEEN_S = 600               # "last used" is written at most every ten minutes (a rig may keep its state on an SD card)
MAX_TOKENS = 50
USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{1,31}")
RESERVED = {"me", "first", "legacy", "admin-legacy", "astrocave", "advisor"}

# --------------------------------------------------------------------------------------------- what a role opens
# a path every signed-in user may use, whatever the role: their own sign-in, password and tokens
SELF = re.compile(r"/api/auth/(login|logout|me)|/api/accounts/me(/.*)?")
# reads a viewer may not make (they show secrets: alert topics, exports with keys, the roof's cameras and controls)
VIEWER_DENY = re.compile(r"/api/(notify|settings/export|accounts|ai/signin|alerts/replies|remote/key|roof/remote|"
                         r"assistant/key|auth/sessions)(/.*)?")
# admin only (any method unless one is named): accounts, installs, setup, settings that hold keys or passwords,
# the remote roof and its settings, pairing computers (each gets a key), the drive the frames go to
ADMIN = (
    ("*", r"/api/accounts(/.*)?"),
    ("POST", r"/api/update/(install|settings)"),
    ("POST", r"/api/setup(/.*)?"),
    ("*", r"/api/settings/(export|import)"),
    ("*", r"/api/notify(/.*)?"),
    ("POST", r"/api/roof/settings"),
    ("*", r"/api/roof/remote/(settings|buttons|checks|lock|unlock|move)"),
    ("POST", r"/api/remote/settings"),
    ("POST", r"/api/(assistant/(key|settings)|ai(/.*)?)"),
    ("POST", r"/api/weather/settings"),          # holds the Weather Underground key
    ("*", r"/api/processing/computers(/.*)?"),
    ("POST", r"/api/storage/use"),
)


def allowed(role: str, method: str, path: str) -> bool:
    """Whether ``role`` may make this request (method, path without the query)."""
    p = path.split("?", 1)[0].rstrip("/") or "/"
    m = method.upper()
    if SELF.fullmatch(p):
        return True
    if role == "admin":
        return True
    if any((am == "*" or am == m) and re.fullmatch(ap, p) for am, ap in ADMIN):
        return False
    if role == "operator":
        return True
    return role == "viewer" and m in ("GET", "HEAD") and not VIEWER_DENY.fullmatch(p)


def lan_address(host: str) -> bool:
    """A private, loopback or link-local address: the first admin is made from the observatory's own network only
    (not through a VPN's 100.64/10 range or anything public, and not a name)."""
    try:
        ip = ipaddress.ip_address((host or "").strip("[]"))
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (ip.is_private or ip.is_loopback or ip.is_link_local) and ip not in ipaddress.ip_network("100.64.0.0/10")


# --------------------------------------------------------------------------------------------- hashing
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def hash_password(password: str, salt: bytes | None = None, n: int = SCRYPT["n"], r: int = SCRYPT["r"],
                  p: int = SCRYPT["p"]) -> dict:
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, dklen=32, maxmem=64 * 1024 * 1024)
    return {"salt": salt.hex(), "n": n, "r": r, "p": p, "hash": h.hex()}


def check_password(password: str, rec: dict) -> bool:
    try:
        h = hash_password(password, bytes.fromhex(rec["salt"]), rec["n"], rec["r"], rec["p"])
    except (KeyError, ValueError, TypeError):
        return False
    return hmac.compare_digest(h["hash"], str(rec.get("hash", "")))


def check_new_password(password: str) -> None:
    if not isinstance(password, str) or not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise ConfigError(f"the password must be {MIN_PASSWORD}-{MAX_PASSWORD} characters")


_DUMMY = None


def _dummy() -> dict:
    global _DUMMY   # a hash to check against when the name is unknown, so a wrong name takes as long as a wrong password
    if _DUMMY is None:
        _DUMMY = hash_password(secrets.token_hex(8))
    return _DUMMY


# --------------------------------------------------------------------------------------------- failed sign-ins
class LoginLimiter:
    """Failed sign-ins per name+address: 5 in a minute locks that pair for a minute, then twice as long each time
    again (at most 15 min). 20 failures a minute from one address (any names) locks the address too."""

    def __init__(self, clock: Callable[[], float] = time.time, per_min: int = 5, per_ip_min: int = 20,
                 max_lock_s: float = 900.0) -> None:
        self.clock, self.per_min, self.per_ip_min, self.max_lock_s = clock, per_min, per_ip_min, max_lock_s
        self._fails: dict[tuple, list[float]] = {}
        self._locked: dict[tuple, float] = {}
        self._strikes: dict[tuple, int] = {}
        self._lock = threading.Lock()

    def wait_s(self, username: str, ip: str) -> float:
        """Seconds until this name may try again from this address (0: now)."""
        now = self.clock()
        with self._lock:
            return max(0.0, max(self._locked.get((username, ip), 0.0), self._locked.get(("*", ip), 0.0)) - now)

    def fail(self, username: str, ip: str) -> None:
        now = self.clock()
        with self._lock:
            for key, limit in (((username, ip), self.per_min), (("*", ip), self.per_ip_min)):
                recent = [t for t in self._fails.get(key, []) if now - t < 60] + [now]
                if len(recent) >= limit:
                    n = self._strikes.get(key, 0) + 1
                    self._strikes[key] = n
                    self._locked[key] = now + min(60.0 * 2 ** (n - 1), self.max_lock_s)
                    recent = []
                self._fails[key] = recent
            if len(self._fails) > 5000:   # many addresses: forget the oldest quiet ones
                for k in [k for k, v in self._fails.items() if not v or now - v[-1] > 3600][:2500]:
                    self._fails.pop(k, None)

    def success(self, username: str, ip: str) -> None:
        with self._lock:
            for d in (self._fails, self._locked, self._strikes):
                d.pop((username, ip), None)


# --------------------------------------------------------------------------------------------- the store
class Accounts:
    def __init__(self, state_dir: Path, clock: Callable[[], float] = time.time) -> None:
        self.file = Path(state_dir) / "accounts.json"
        self.clock = clock
        self._lock = threading.RLock()
        self.users: dict[str, dict] = {}
        self.sessions: dict[str, dict] = {}      # sha256(session id) -> {user, created, expires, seen, ip}
        self._saved_at = 0.0
        self._dirty = False
        try:
            data = json.loads(self.file.read_text())
            self.users = {str(k): v for k, v in (data.get("users") or {}).items() if isinstance(v, dict)}
            self.sessions = {str(k): v for k, v in (data.get("sessions") or {}).items() if isinstance(v, dict)}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:
            # never start open because the file could not be read (and never overwrite it): only the shared
            # password gets in until it is mended or removed by hand
            log.error("accounts: %s unreadable (%s): accounts stay on, only the shared password opens the rig",
                      self.file, exc)
            self._unreadable = True
        self.limiter = LoginLimiter(clock)

    # ------------------------------------------------------------------ state
    @property
    def enabled(self) -> bool:
        """Accounts are on once there is one (or the file was there but could not be read: then nobody but the
        legacy password gets in, rather than everybody)."""
        return bool(self.users) or getattr(self, "_unreadable", False)

    def _save(self) -> None:
        if getattr(self, "_unreadable", False):
            raise ConfigError(f"{self.file} could not be read: mend or remove it by hand first")
        now = self.clock()
        self.sessions = {k: s for k, s in self.sessions.items() if s.get("expires", 0) > now}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_name(f".{self.file.name}.{secrets.token_hex(4)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump({"version": 1, "users": self.users, "sessions": self.sessions}, fh, indent=1)
            os.replace(tmp, self.file)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        self._saved_at, self._dirty = now, False

    def _touch(self) -> None:
        """A "last used" changed: saved now and then, not on every poll."""
        self._dirty = True
        if self.clock() - self._saved_at > SAVE_SEEN_S:
            try:
                self._save()
            except OSError as exc:
                log.warning("accounts: could not save last-used times: %s", exc)

    @staticmethod
    def _name(username: str) -> str:
        return str(username or "").strip().lower()

    def _user(self, username: str) -> dict:
        u = self.users.get(self._name(username))
        if u is None:
            raise KeyError(username)
        return u

    @staticmethod
    def _view(name: str, u: dict) -> dict:
        return {"username": name, "role": u.get("role", "viewer"), "created": u.get("created", 0.0),
                "last_login": u.get("last_login", 0.0), "tokens": len(u.get("tokens") or [])}

    def list(self) -> list[dict]:
        with self._lock:
            return [self._view(n, u) for n, u in sorted(self.users.items())]

    def admins(self) -> int:
        return sum(1 for u in self.users.values() if u.get("role") == "admin")

    # ------------------------------------------------------------------ changes
    def create(self, username: str, password: str, role: str = "viewer", first: bool = False) -> dict:
        name = self._name(username)
        if not USERNAME.fullmatch(name) or name in RESERVED:
            raise ConfigError("a username is 2-32 letters, digits, dots, dashes or underscores, starting with a letter "
                              "or digit (not 'me', 'first', 'legacy')")
        if role not in ROLES:
            raise ConfigError(f"role is one of {', '.join(ROLES)}")
        check_new_password(password)
        with self._lock:
            if first and self.enabled:
                raise ConfigError("there is already an account: an admin adds the others")
            if not first and not self.users:
                raise ConfigError("make the first admin first (Settings → Accounts)")
            if name in self.users:
                raise ConfigError(f"there is already a user {name}")
            now = self.clock()
            self.users[name] = {"role": "admin" if first else role, "scrypt": hash_password(password),
                                "created": now, "password_changed": now, "last_login": 0.0, "tokens": []}
            self._save()
            return self._view(name, self.users[name])

    def delete(self, username: str) -> None:
        with self._lock:
            name, u = self._name(username), self._user(username)
            if u.get("role") == "admin" and self.admins() <= 1:
                raise ConfigError("the last admin cannot be removed")
            del self.users[name]
            self.sessions = {k: s for k, s in self.sessions.items() if s.get("user") != name}
            self._save()

    def set_role(self, username: str, role: str) -> dict:
        if role not in ROLES:
            raise ConfigError(f"role is one of {', '.join(ROLES)}")
        with self._lock:
            u = self._user(username)
            if u.get("role") == "admin" and role != "admin" and self.admins() <= 1:
                raise ConfigError("the last admin must stay an admin")
            u["role"] = role
            self._save()
            return self._view(self._name(username), u)

    def set_password(self, username: str, password: str, keep_session: str = "") -> None:
        """A new password; every page sign-in of that user ends (but ``keep_session``: the one changing it)."""
        check_new_password(password)
        with self._lock:
            name, u = self._name(username), self._user(username)
            u["scrypt"] = hash_password(password)
            u["password_changed"] = self.clock()
            keep = _sha(keep_session) if keep_session else ""
            self.sessions = {k: s for k, s in self.sessions.items() if s.get("user") != name or k == keep}
            self._save()

    # ------------------------------------------------------------------ signing in
    def verify(self, username: str, password: str) -> str | None:
        """The user's name when the password is right (always takes one hash's time)."""
        name = self._name(username)
        with self._lock:
            u = self.users.get(name)
            rec = (u or {}).get("scrypt") or _dummy()
        ok = check_password(str(password or ""), rec)
        return name if ok and u is not None else None

    def new_session(self, username: str, ip: str = "") -> str:
        sid = secrets.token_urlsafe(32)
        now = self.clock()
        with self._lock:
            u = self._user(username)
            u["last_login"] = now
            self.sessions[_sha(sid)] = {"user": self._name(username), "created": now, "expires": now + SESSION_S,
                                        "seen": now, "ip": str(ip)[:64]}
            self._save()
        return sid

    def end_session(self, sid: str) -> None:
        with self._lock:
            if self.sessions.pop(_sha(sid or ""), None) is not None:
                self._save()

    def by_session(self, sid: str) -> tuple[str, str] | None:
        """(username, role) for a live page sign-in."""
        if not sid:
            return None
        now = self.clock()
        with self._lock:
            s = self.sessions.get(_sha(sid))
            if not s or s.get("expires", 0) <= now:
                return None
            u = self.users.get(s.get("user", ""))
            if u is None:
                return None
            if now - s.get("seen", 0) > 60:
                s["seen"] = now
                self._touch()
            return s["user"], u.get("role", "viewer")

    # ------------------------------------------------------------------ API tokens
    def new_token(self, username: str, name: str, expires_days: float | None = None, role: str = "") -> dict:
        """A personal API token: returned once (``token``), kept only as its SHA-256. ``role`` may narrow it (a
        viewer token for a stats script made by an admin); it never widens the user's own."""
        label = str(name or "").strip()[:60]
        if not label:
            raise ConfigError("give the token a name (what script uses it)")
        if role and role not in ROLES:
            raise ConfigError(f"role is one of {', '.join(ROLES)}")
        if expires_days is not None and not 0 < float(expires_days) <= 3650:
            raise ConfigError("expires_days is 1-3650 (or leave it out: no expiry)")
        with self._lock:
            u = self._user(username)
            if role and RANK[role] > RANK[u.get("role", "viewer")]:
                raise ConfigError(f"a token cannot have more than your own role ({u.get('role')})")
            toks = u.setdefault("tokens", [])
            if len(toks) >= MAX_TOKENS:
                raise ConfigError(f"at most {MAX_TOKENS} tokens: revoke an old one first")
            token = TOKEN_PREFIX + secrets.token_urlsafe(32)
            now = self.clock()
            rec = {"id": secrets.token_hex(6), "name": label, "sha256": _sha(token), "created": now, "last_used": 0.0,
                   "expires": now + float(expires_days) * 86400 if expires_days else 0.0, "role": role}
            toks.append(rec)
            self._save()
        return {**self._token_view(rec), "token": token}

    @staticmethod
    def _token_view(t: dict) -> dict:
        return {k: t.get(k) for k in ("id", "name", "created", "last_used", "expires", "role")}

    def tokens(self, username: str) -> list[dict]:
        with self._lock:
            return [self._token_view(t) for t in self._user(username).get("tokens") or []]

    def revoke_token(self, username: str, tid: str) -> None:
        with self._lock:
            u = self._user(username)
            before = len(u.get("tokens") or [])
            u["tokens"] = [t for t in u.get("tokens") or [] if t.get("id") != tid]
            if len(u["tokens"]) == before:
                raise KeyError(tid)
            self._save()

    def by_token(self, token: str) -> tuple[str, str, str] | None:
        """(username, role, token name) for a live token; the role is the narrower of the token's and the user's."""
        if not token or not token.startswith(TOKEN_PREFIX):
            return None
        digest = _sha(token)
        now = self.clock()
        with self._lock:
            for name, u in self.users.items():
                for t in u.get("tokens") or []:
                    if hmac.compare_digest(t.get("sha256", ""), digest):
                        if t.get("expires") and t["expires"] <= now:
                            return None
                        role = u.get("role", "viewer")
                        if t.get("role") and RANK.get(t["role"], 0) < RANK.get(role, 0):
                            role = t["role"]
                        if now - t.get("last_used", 0) > 60:
                            t["last_used"] = now
                            self._touch()
                        return name, role, t.get("name", "")
        return None
