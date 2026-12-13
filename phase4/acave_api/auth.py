"""The optional web password, set from the setup page.

Access is limited to private networks by the phase 1 firewall (home LAN and the hotspot); a password is
optional on top. It is kept as a salted PBKDF2 hash in ``<state_dir>/auth.json`` (mode 0600). The page sends
it with every request (like api.toml's ``[server] token``, which still works), so an accepted value is
remembered as a SHA-256 digest to avoid re-hashing on every poll.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
from pathlib import Path

from acave_devices.errors import ConfigError

log = logging.getLogger(__name__)
ITERATIONS = 200_000


class Auth:
    def __init__(self, state_dir: Path, token: str = "") -> None:
        self.file = Path(state_dir) / "auth.json"
        self.token = token
        self._hash: dict | None = None
        self._ok: set[str] = set()
        try:
            data = json.loads(self.file.read_text())
            if data.get("pbkdf2_sha256"):
                self._hash = data["pbkdf2_sha256"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.file, exc)

    @property
    def required(self) -> bool:
        return bool(self.token or self._hash)

    @property
    def password_set(self) -> bool:
        return self._hash is not None

    def check(self, given: str) -> bool:
        if not self.required:
            return True
        if not given:
            return False
        if self.token and hmac.compare_digest(given.encode(), self.token.encode()):
            return True
        if self._hash is None:
            return False
        key = hashlib.sha256(given.encode()).hexdigest()
        if key in self._ok:
            return True
        h = hashlib.pbkdf2_hmac("sha256", given.encode(), bytes.fromhex(self._hash["salt"]), self._hash["n"])
        if hmac.compare_digest(h.hex(), self._hash["hash"]):
            self._ok = {key}
            return True
        return False

    def set_password(self, password: str) -> None:
        """A new password ("" removes it: the page is then open on the private network)."""
        if password and not 6 <= len(password) <= 128:
            raise ConfigError("the password must be 6-128 characters")
        self._ok = set()
        if not password:
            self._hash = None
            self.file.unlink(missing_ok=True)
            log.warning("web password removed: the page is open to the local network")
            return
        salt = secrets.token_bytes(16)
        h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
        self._hash = {"salt": salt.hex(), "n": ITERATIONS, "hash": h.hex()}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump({"pbkdf2_sha256": self._hash}, fh)
        os.replace(tmp, self.file)
        log.info("web password set")
