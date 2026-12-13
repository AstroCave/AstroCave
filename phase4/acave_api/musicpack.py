"""The music pack: the stargazing music lives beside the releases, not in them.

Once the music is loaded it seldom needs updating. The music (calm piano pieces, ~150 MB
for 41, growing to ~8 hours) used to ride along in every update package. Now each release build publishes it next to
latest.json as music/: one file per piece, the list (music.json, with credits) and music-manifest.json naming every
file with its size and SHA-256, signed with the release key like latest.json. Each rig keeps its own copy in
<state_dir>/music and, from time to time, fetches only what is new or changed: every file is checked against the
signed manifest before it is used, and pieces no longer listed are removed. The list is written last, so the page
never names a piece that is not there yet.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic
from .updates import _fetch, _save, _sha256, verify

log = logging.getLogger(__name__)
PIECE = re.compile(r"\d{2,3}\.m4a")       # 01.m4a ... 999.m4a
LIST = "music.json"
MAX_MANIFEST = 512 * 1024
MAX_FILE = 64 * 1024 * 1024
MAX_TOTAL = 3 * 1024 * 1024 * 1024
SYNC_HOURS = 6.0


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t if t is not None else time.time()))


class MusicPack:
    def __init__(self, state_dir: Path, update_url: Callable[[], str],
                 fetch: Callable[[str, int], bytes] = _fetch, verifier: Callable[[bytes, bytes], bool] = verify,
                 save: Callable[[str, int, Path], None] | None = None) -> None:
        self.dir = Path(state_dir) / "music"
        self.index_file = Path(state_dir) / "music-index.json"   # name -> {sha256, size}: no rehash every sync
        self.update_url, self.fetch, self.verifier = update_url, fetch, verifier
        self.save = save or (_save if fetch is _fetch else lambda url, limit, dest: dest.write_bytes(fetch(url, limit)))
        self.state, self.error, self.synced_utc = "idle", "", ""
        self.done = self.total = 0
        self._lock = threading.Lock()
        self._kick = threading.Event()
        self._stop = threading.Event()

    # ------------------------------------------------------------------ where
    def manifest_url(self) -> str:
        url = self.update_url()
        if not url:
            raise ConfigError("no update address set (Settings → Updates): the music comes from the same place")
        return urljoin(url, "music/music-manifest.json")

    def path(self, name: str) -> Path | None:
        """A file of the pack, if it is here (the page's /klu/music/<name>)."""
        if not (PIECE.fullmatch(name) or name == LIST):
            return None
        p = self.dir / name
        return p if p.is_file() else None

    def status(self) -> dict:
        pieces = seconds = 0
        try:
            lst = json.loads((self.dir / LIST).read_text())
            pieces, seconds = len(lst), sum(int(x.get("seconds") or 0) for x in lst)
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        return {"state": self.state, "error": self.error, "synced_utc": self.synced_utc, "pieces": pieces,
                "hours": round(seconds / 3600, 2), "downloading": [self.done, self.total] if self.state == "syncing" else None}

    # ------------------------------------------------------------------ sync
    def _index(self) -> dict:
        try:
            d = json.loads(self.index_file.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def sync(self) -> dict:
        """Bring the local copy in line with the signed manifest; returns the status."""
        if not self._lock.acquire(blocking=False):
            raise DeviceError("the music is being fetched already")
        try:
            self.state, self.error = "syncing", ""
            url = self.manifest_url()
            raw = self.fetch(url, MAX_MANIFEST)
            sig = self.fetch(url + ".sig", 4096)
            if not self.verifier(raw, sig):
                raise DeviceError("the music list is not signed with AstroCave's release key: ignored")
            files = json.loads(raw).get("files")
            if not isinstance(files, dict) or LIST not in files:
                raise DeviceError("the music manifest names no list")
            total = 0
            for name, f in files.items():
                if not (PIECE.fullmatch(name) or name == LIST):
                    raise DeviceError(f"the music manifest names an unexpected file: {name!r}")
                size, sha = int(f.get("size") or 0), str(f.get("sha256") or "").lower()
                if not 0 < size <= MAX_FILE or not re.fullmatch(r"[0-9a-f]{64}", sha):
                    raise DeviceError(f"the music manifest's entry for {name} is not valid")
                total += size
            if total > MAX_TOTAL:
                raise DeviceError("the music pack is larger than expected")
            self.dir.mkdir(parents=True, exist_ok=True)
            index = self._index()
            want = [n for n in files if n != LIST] + [LIST]       # the list last
            todo = [n for n in want if not self._have(n, files[n], index)]
            self.total, self.done = len(todo), 0
            for n in todo:
                f = files[n]
                part = self.dir / (n + ".part")
                try:
                    self.save(urljoin(url, n), int(f["size"]), part)
                    if part.stat().st_size != int(f["size"]) or _sha256(part) != f["sha256"].lower():
                        raise DeviceError(f"{n}: the download does not match the signed music list")
                except BaseException:
                    part.unlink(missing_ok=True)
                    raise
                part.replace(self.dir / n)
                index[n] = {"sha256": f["sha256"].lower(), "size": int(f["size"])}
                write_atomic(self.index_file, json.dumps(index))
                self.done += 1
            for p in self.dir.iterdir():                          # pieces no longer listed, and leftovers
                if p.name not in files and (PIECE.fullmatch(p.name) or p.name.endswith(".part")):
                    p.unlink(missing_ok=True)
                    index.pop(p.name, None)
            write_atomic(self.index_file, json.dumps(index))
            self.synced_utc, self.state = _utc(), "idle"
            if todo:
                log.info("music: %d file(s) fetched, %d in the pack", len(todo), len(files) - 1)
            return self.status()
        except Exception as exc:
            self.state, self.error = "idle", str(exc)
            raise
        finally:
            self._lock.release()

    def _have(self, name: str, f: dict, index: dict) -> bool:
        p = self.dir / name
        if not p.is_file() or p.stat().st_size != int(f["size"]):
            return False
        known = index.get(name) or {}
        if known.get("sha256") == f["sha256"].lower() and known.get("size") == int(f["size"]):
            return True
        if _sha256(p) == f["sha256"].lower():                     # here, but not in the index (first sync)
            index[name] = {"sha256": f["sha256"].lower(), "size": int(f["size"])}
            return True
        return False

    # ------------------------------------------------------------------ background
    def start(self) -> MusicPack:
        threading.Thread(target=self._loop, name="musicpack", daemon=True).start()
        return self

    def kick(self) -> None:
        """Sync soon (after an update check found something new)."""
        self._kick.set()

    def close(self) -> None:
        self._stop.set()
        self._kick.set()

    def _loop(self) -> None:
        wait = 120.0
        while not self._stop.is_set():
            self._kick.wait(wait)
            self._kick.clear()
            if self._stop.is_set():
                return
            wait = SYNC_HOURS * 3600
            if not self.update_url():
                continue
            try:
                self.sync()
            except Exception as exc:  # noqa: BLE001 - try again next time
                log.warning("music: %s", exc)
                wait = 1800.0
