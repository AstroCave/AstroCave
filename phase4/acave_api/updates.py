"""Updates: is a newer AstroCave out, what is new or fixed in it, and installing it from the page.

A release is published as ``latest.json`` (version, package file, SHA-256, size, the version's notes from
CHANGELOG.md), its Ed25519 signature ``latest.json.sig``, and the package ``astrocave-VERSION.tar.gz`` beside
them (image/build-package.sh). The page checks the address it is given every ``check_hours`` and shows only a
manifest signed with the release key installed with AstroCave (``data/release-pubkey.pem``); an address that
serves anything else shows an error, never an update.

Installing downloads the package next to the manifest in ``<state_dir>/updates``, checks its size and SHA-256,
and leaves ``update.proposed`` for the root unit acave-update, which checks the signature, checksum and version
again itself (this service runs unprivileged and is not trusted for that), then runs the package's install.sh.
It is refused while anything is moving or exposing: the install restarts the drivers.

After an update the page shows "What's new" once: the notes of the installed version, from the manifest kept here.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import logging
import re
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic

log = logging.getLogger(__name__)
PUBKEY = Path(__file__).parent / "data" / "release-pubkey.pem"
MAX_MANIFEST = 256 * 1024
MAX_PACKAGE = 1024 * 1024 * 1024   # a 200 MB cap once refused a 241 MB release (with the music)


def version_key(v: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", str(v).split("-")[0])]


def verify(manifest: bytes, sig: bytes, pubkey: Path = PUBKEY, workdir: Path | None = None) -> bool:
    """Is ``manifest`` signed with the release key? (openssl, as the root side checks it too.)"""
    import tempfile
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        m, s = Path(d) / "m", Path(d) / "s"
        m.write_bytes(manifest)
        s.write_bytes(sig)
        r = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(pubkey), "-rawin", "-in", str(m),
                            "-sigfile", str(s)], capture_output=True, timeout=20, check=False)
        return r.returncode == 0


def _fetch(url: str, limit: int, timeout: float = 30.0) -> bytes:
    if not url.startswith(("https://", "http://")):
        raise ConfigError("the update address must start with https:// or http://")
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - the scheme is checked above
        data = r.read(limit + 1)
    if len(data) > limit:
        raise DeviceError(f"{url}: larger than expected")
    return data


def _save(url: str, limit: int, dest: Path, timeout: float = 60.0) -> None:
    """Download ``url`` straight to ``dest`` in pieces (a 2 GB Pi must not hold a 250 MB package in memory)."""
    if not url.startswith(("https://", "http://")):
        raise ConfigError("the update address must start with https:// or http://")
    got = 0
    with urllib.request.urlopen(url, timeout=timeout) as r, open(dest, "wb") as f:  # noqa: S310 - scheme checked
        while chunk := r.read(1024 * 1024):
            got += len(chunk)
            if got > limit:
                raise DeviceError(f"{url}: larger than expected")
            f.write(chunk)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


STALE_INSTALL_S = 10 * 60   # an install with no installer running this long after it started: it stopped


def _installer_running() -> bool | None:
    """True while an install.sh runs on this computer, None where that cannot be seen (no /proc)."""
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    for d in proc.iterdir():
        if d.name.isdigit():
            try:
                if b"install.sh" in (d / "cmdline").read_bytes():
                    return True
            except OSError:
                continue
    return False


class UpdateService:
    def __init__(self, state_dir: Path, current: str, ready: Callable[[], str] = lambda: "",
                 fetch: Callable[[str, int], bytes] = _fetch, verifier: Callable[[bytes, bytes], bool] = verify,
                 clock: Callable[[], float] = time.time,
                 save: Callable[[str, int, Path], None] | None = None) -> None:
        self.state_dir, self.current, self.ready, self.fetch, self.verifier, self.clock = \
            Path(state_dir), current, ready, fetch, verifier, clock
        # the package goes straight to disk; a stand-in fetch (tests) is written out whole
        self.save = save or (_save if fetch is _fetch else lambda url, limit, dest: dest.write_bytes(fetch(url, limit)))
        self.dir = self.state_dir / "updates"
        self.settings_file = self.state_dir / "update-settings.json"
        self.proposed = self.state_dir / "update.proposed"
        self.result_file = self.state_dir / "update.json"
        # whatever the app does partly, it does fully: the rig installs a
        # new signed release by itself when everything is still (ready() and auto_ready() both say ""). Off unless
        # the user turns it on.
        self.settings = {"url": "", "check_hours": 12.0, "auto_install": False}
        self.auto_ready: Callable[[], str] = lambda: ""
        self.auto_note = ""
        self.before_install: Callable[[], None] | None = None   # told just before the root side takes over
        self.installer_running: Callable[[], bool | None] = _installer_running
        try:
            self.settings.update({k: v for k, v in json.loads(self.settings_file.read_text()).items()
                                  if k in self.settings})
        except (OSError, ValueError, AttributeError):
            pass
        self.latest: dict | None = None
        self.checked_utc, self.error, self.state = "", "", "idle"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()   # a settings change ends the loop's wait at once

    # -- settings / checking -------------------------------------------------------------------
    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - set(self.settings)
        if unknown:
            raise ConfigError(f"unknown update setting(s): {', '.join(sorted(unknown))}")
        url = str(changes.get("url", self.settings["url"]) or "").strip()
        if url and not re.fullmatch(r"https?://[^\s\"']+", url):
            raise ConfigError("the update address must be an http(s) address of a latest.json")
        hours = float(changes.get("check_hours", self.settings["check_hours"]))
        if not 1 <= hours <= 168:
            raise ConfigError("check every 1-168 hours")
        auto = changes.get("auto_install", self.settings.get("auto_install", False))
        if not isinstance(auto, bool):
            raise ConfigError("auto_install: true or false")
        self.settings = {"url": url, "check_hours": hours, "auto_install": auto}
        self._wake.set()   # else auto install turned on mid-wait would wait out the old 12 h
        write_atomic(self.settings_file, json.dumps(self.settings, indent=1) + "\n")
        self.latest, self.error = None, ""
        return self.status()

    def check(self) -> dict:
        url = self.settings["url"]
        if not url:
            raise ConfigError("no update address set (Settings → Updates)")
        try:
            manifest = self.fetch(url, MAX_MANIFEST)
            sig = self.fetch(url + ".sig", 4096)
            if not self.verifier(manifest, sig):
                raise DeviceError("the release is not signed with AstroCave's release key: ignored")
            m = json.loads(manifest)
            if not re.fullmatch(r"[0-9]+(\.[0-9]+){1,3}(-[a-z0-9.]+)?", str(m.get("version", ""))):
                raise DeviceError("the release manifest has no valid version")
            notes = [str(n) for n in (m.get("notes") or [])]
            # every version newer than this one (a skipped version's changes too), newest first
            newer = [c for c in (m.get("changes") or []) if isinstance(c, dict)
                     and version_key(str(c.get("version", ""))) > version_key(self.current)]
            if newer:
                notes = []
                for c in newer:
                    notes += [f"### {c['version']}"] + [str(n) for n in c.get("notes") or []]
            self.latest = {"version": str(m["version"]), "released": str(m.get("released", "")),
                           "notes": notes[:300], "size": int(m.get("size") or 0),
                           "url": url, "_manifest": manifest.decode(), "_sig": sig.hex()}
            self.error = ""
        except (OSError, ValueError, KeyError, DeviceError) as exc:
            self.error = str(exc)
            log.warning("update check (%s): %s", url, exc)
        self.checked_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
        return self.status()

    def available(self) -> bool:
        return bool(self.latest and version_key(self.latest["version"]) > version_key(self.current))

    # -- installing ------------------------------------------------------------------------------
    def install(self, version: str) -> dict:
        if not self.available() or self.latest["version"] != version:
            raise ConfigError("no such update: check again")
        # a second install request while one is running (the page, a desktop tool, the advisor) used to download
        # again over the package the installer was using (a double install). The rig itself refuses it, whoever asks.
        try:
            result = json.loads(self.result_file.read_text())
        except (OSError, ValueError):
            result = None
        if self._state(result) == "installing" or self.installer_running() is True:
            raise DeviceError(f"not now: an install is already running (still on {self.current}); "
                              "it finishes and restarts AstroCave by itself")
        why = self.ready()
        if why:
            raise DeviceError(f"not now: {why}")
        if not self._lock.acquire(blocking=False):
            raise DeviceError("already downloading")
        try:
            self.state = "downloading"
            m = json.loads(self.latest["_manifest"])
            name = str(m["file"])
            if name != f"astrocave-{version}.tar.gz":
                raise DeviceError("the manifest names an unexpected file")
            self.dir.mkdir(parents=True, exist_ok=True)
            for old in [*self.dir.glob("astrocave-*.tar.gz"), *self.dir.glob("astrocave-*.part")]:
                old.unlink(missing_ok=True)
            part = self.dir / (name[:-len(".tar.gz")] + ".part")
            try:
                self.save(urljoin(self.latest["url"], name), min(MAX_PACKAGE, int(m["size"])), part)
                if part.stat().st_size != int(m["size"]) or _sha256(part) != str(m["sha256"]).lower():
                    raise DeviceError("the download does not match the signed manifest (size or checksum)")
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            part.replace(self.dir / name)
            write_atomic(self.dir / "latest.json", self.latest["_manifest"])
            (self.dir / "latest.json.sig").write_bytes(bytes.fromhex(self.latest["_sig"]))
            self.result_file.unlink(missing_ok=True)
            if self.before_install is not None:
                try:   # e.g. remember a solar session to offer it back afterwards
                    self.before_install()
                except Exception as exc:  # noqa: BLE001 - the update goes ahead either way
                    log.info("before the update: %s", exc)
            write_atomic(self.proposed, json.dumps({"version": version}) + "\n")  # the root unit takes it from here
            self.state = "installing"
            log.info("update %s downloaded and handed to acave-update", version)
        except Exception:
            self.state = "idle"
            raise
        finally:
            self._lock.release()
        return self.status()

    # -- loop / status ---------------------------------------------------------------------------
    def start(self) -> UpdateService:
        threading.Thread(target=self._loop, name="updates", daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._wake.set()

    AUTO_EVERY_S = 1800.0   # with auto install on: look every 30 minutes for a new release and a still rig

    def _loop(self) -> None:
        wait = 60.0
        while True:
            self._wake.wait(wait)
            self._wake.clear()
            if self._stop.is_set():
                return
            auto = bool(self.settings.get("auto_install"))
            wait = min(float(self.settings["check_hours"]) * 3600, self.AUTO_EVERY_S if auto else 1e12)
            if self.settings["url"]:
                try:
                    self.check()
                    if auto:
                        self.auto_step()
                except Exception:  # noqa: BLE001 - try again next time
                    log.exception("update check")

    def auto_step(self) -> str:
        """Install the newer release now if the rig is still; otherwise say why it waits (shown on the page)."""
        if not self.available():
            self.auto_note = ""
            return ""
        v = self.latest["version"]
        why = self.ready() or self.auto_ready()
        if why:
            self.auto_note = f"{v} waits: {why}"
            return self.auto_note
        try:
            self.install(v)
            self.auto_note = f"{v}: installing by itself (the rig was still)"
            log.info("auto install: %s", v)
        except (ConfigError, DeviceError) as exc:
            self.auto_note = f"{v} waits: {exc}"
        return self.auto_note

    def installed_notes(self) -> list[str]:
        """What is new in the running version (the manifest it was installed from), for "What's new"."""
        for name in ("latest.json", "installed.json"):   # a page update's manifest, or install.sh's notes
            try:
                m = json.loads((self.dir / name).read_text())
            except (OSError, ValueError):
                continue
            if str(m.get("version")) == self.current and m.get("notes"):
                return [str(n) for n in m["notes"]]
        return []

    def _state(self, result: dict | None) -> str:
        """installing while the root side has the request, or has started an install of another version;
        idle again when it refused (its reason is in result)."""
        if self.proposed.exists():
            return "installing"
        if self.state == "installing" and result is not None:
            if not result.get("ok"):
                self.state = "idle"
            elif str(result.get("version")) == self.current:
                self.state = "idle"
            elif self._stopped(result):
                # without this a rig could show "installing" all day after install.sh stopped: the root side said
                # it started, no installer runs any more and the version did not change -> it stopped part-way.
                self.state = "idle"
                self.error = (f"the install of {result.get('version')} did not finish (see "
                              "/var/log/astrocave-install.log); still on " + self.current)
        return self.state

    def _stopped(self, result: dict) -> bool:
        try:
            started = calendar.timegm(time.strptime(str(result.get("utc")), "%Y-%m-%dT%H:%M:%SZ"))
        except (TypeError, ValueError):
            return False
        if self.clock() - started < STALE_INSTALL_S:
            return False
        return self.installer_running() is False

    def status(self) -> dict:
        try:
            result = json.loads(self.result_file.read_text())
        except (OSError, ValueError):
            result = None
        latest = {k: v for k, v in (self.latest or {}).items() if not k.startswith("_")} or None
        state = self._state(result)   # first: a stopped install sets the error shown below
        return {"current": self.current, "settings": dict(self.settings), "latest": latest,
                "available": self.available(), "checked_utc": self.checked_utc, "error": self.error,
                "state": state, "result": result, "auto_note": self.auto_note,
                "whats_new": self.installed_notes()}
