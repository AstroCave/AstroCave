"""Processing computers: the computers that run PixInsight for this rig, paired from the page.

The processing hand-off is configurable in the tool for anyone with PixInsight, not tied to one computer.
A computer joins with a short code: Processing (left column) → "Add a processing computer" shows six digits for ten
minutes; the AstroCave Processing companion on that computer asks for them, and gets its own access key. The key is
kept here only as a hash, and it opens only what processing needs (scope below), never the rest of the rig: a
paired computer can take jobs, report on them, read and fetch frames, upload the finished picture and read where
the NAS copy goes. Each computer reports in (heartbeat) with what it has (PixInsight version, threads, memory) and
gets its settings back: which kinds of job it takes, where the finished picture goes, whether it keeps its working
files. Removing a computer ends its key at once.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from acave_devices.errors import ConfigError

from .files import write_atomic

CODE_S = 600                 # a pairing code lasts ten minutes
CODE_TRIES = 5               # wrong codes before it is void
ONLINE_S = 180               # heard from within this long: online
PRESETS = ("galaxy", "nebula", "mosaic", "sun", "halpha", "moon", "transients")   # also the rig's stacks and transient stacks
DESTINATIONS = ("gallery", "nas", "both")
# what a computer's key opens (method, path pattern); everything else needs the rig's own password
SCOPE = (
    ("POST", r"/api/processing/(claim|heartbeat)"),
    ("POST", r"/api/processing/jobs/[0-9a-f]+/(progress|finish|file)"),
    ("GET", r"/api/processing"),
    ("GET", r"/api/gallery"),
    ("GET", r"/api/gallery/file"),
    ("POST", r"/api/gallery/event/upload(/[0-9a-zA-Z_-]+(/finish)?)?"),
    ("GET", r"/api/remote"),
    # Sign for release: the computer stages a picture the user asked for, and reports the serial
    ("POST", r"/api/sign/claim"),
    ("POST", r"/api/sign/requests/[0-9a-f]+/(finish|file|attach)"),   # also the signed copy
    # the processing advisor: the computer sends its report, takes an approved request, reports back
    ("POST", r"/api/advisor/report"),
    ("POST", r"/api/advisor/requests/a[0-9a-f]+/(take|done)"),
)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass
class Computer:
    id: str
    name: str
    key_sha256: str
    paired: float = 0.0
    platform: str = ""             # macOS 12.7 x64, Linux x64 ...
    pixinsight: str = ""           # 1.8.9-2, 1.9.6 ... ("" = not found there)
    threads: int = 0
    memory_gb: float = 0.0
    companion: str = ""            # the companion's own version
    can: list[str] = field(default_factory=list)   # the rig's stack kinds its companion can run
    has_cv2: bool = False          # ... and whether it has OpenCV (the Moon stack's fine alignment)
    sign_url: str = ""             # its Sign for release page (this computer only: 127.0.0.1)
    heard: float = 0.0
    state: str = ""                # idle | working | problem (what it says)
    note: str = ""                 # its own words: "PixInsight not licensed", "processing M 31 ..."
    job: str = ""
    # set on the page
    enabled: bool = True
    presets: list[str] = field(default_factory=lambda: list(PRESETS))
    destination: str = "gallery"   # where the finished picture goes
    keep_work: bool = False        # keep the working files after a job

    def view(self, now: float) -> dict:
        d = asdict(self)
        d.pop("key_sha256")
        d["online"] = bool(self.heard) and now - self.heard < ONLINE_S
        return d

    def settings(self) -> dict:
        return {"enabled": self.enabled, "presets": list(self.presets), "destination": self.destination,
                "keep_work": self.keep_work}


class Computers:
    def __init__(self, state_dir: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(state_dir) / "processing-computers.json"
        self.clock = clock
        self._lock = threading.Lock()
        self._code: dict | None = None     # {"hash", "until", "tries"}
        self.items: list[Computer] = []
        try:
            raw = json.loads(self.path.read_text())
            self.items = [Computer(**{k: v for k, v in c.items() if k in Computer.__annotations__})
                          for c in raw.get("computers") or []]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, AttributeError):
            self.path.replace(self.path.with_name(f"processing-computers.bad-{int(time.time())}.json"))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, json.dumps({"computers": [asdict(c) for c in self.items]}, indent=1))
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _get(self, cid: str) -> Computer:
        for c in self.items:
            if c.id == cid:
                return c
        raise KeyError(cid)

    # ------------------------------------------------------------------ the page
    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            code = None
            if self._code and now < self._code["until"]:
                code = {"until_s": int(self._code["until"] - now)}
            return {"computers": [c.view(now) for c in self.items], "pairing": code}

    def start_pairing(self) -> dict:
        """A new six-digit code (the old one ends): shown once on the page, typed on the computer."""
        code = f"{secrets.randbelow(10**6):06d}"
        with self._lock:
            self._code = {"hash": _hash(code), "until": self.clock() + CODE_S, "tries": 0}
        return {"code": code, "until_s": CODE_S}

    def stop_pairing(self) -> None:
        with self._lock:
            self._code = None

    def update(self, cid: str, d: dict) -> dict:
        with self._lock:
            c = self._get(cid)
            if "name" in d:
                name = str(d["name"] or "").strip()[:40]
                if not name:
                    raise ConfigError("a processing computer needs a name")
                c.name = name
            if "enabled" in d:
                c.enabled = bool(d["enabled"])
            if "presets" in d:
                p = [x for x in (d["presets"] or []) if x in PRESETS]
                if len(p) != len(d["presets"] or []):
                    raise ConfigError(f"kinds of job: {', '.join(PRESETS)}")
                c.presets = p
            if "destination" in d:
                if d["destination"] not in DESTINATIONS:
                    raise ConfigError(f"the finished picture goes to: {', '.join(DESTINATIONS)}")
                c.destination = d["destination"]
            if "keep_work" in d:
                c.keep_work = bool(d["keep_work"])
            self._save()
            return c.view(self.clock())

    def remove(self, cid: str) -> None:
        with self._lock:
            self.items.remove(self._get(cid))
            self._save()

    # ------------------------------------------------------------------ the computer
    def pair(self, code: str, d: dict) -> dict:
        """The companion's first call: the code from the page for its own key (shown to it once, kept here only as
        a hash)."""
        now = self.clock()
        with self._lock:
            c = self._code
            if not c or now >= c["until"]:
                self._code = None
                raise ConfigError("no pairing code is open: on the rig's page, Processing (in the left column) → Add a processing computer")
            if not hmac.compare_digest(_hash(str(code or "").strip()), c["hash"]):
                c["tries"] += 1
                if c["tries"] >= CODE_TRIES:
                    self._code = None
                    raise ConfigError("wrong code too many times: make a new one on the rig's page")
                raise ConfigError("wrong code")
            self._code = None
            name = re.sub(r"[^\w .()'-]", "", str(d.get("name") or "").strip())[:40] or "processing computer"
            key = secrets.token_urlsafe(32)
            comp = Computer(id=secrets.token_hex(5), name=name, key_sha256=_hash(key), paired=now, heard=now)
            self._facts(comp, d)
            self.items.append(comp)
            self._save()
            return {"id": comp.id, "key": key, "name": comp.name, "settings": comp.settings()}

    def _facts(self, c: Computer, d: dict) -> None:
        c.platform = str(d.get("platform") or c.platform)[:60]
        c.pixinsight = str(d.get("pixinsight") or "")[:30]
        c.companion = str(d.get("companion") or c.companion)[:20]
        url = str(d.get("sign_url") or "")
        if re.fullmatch(r"http://127\.0\.0\.1:\d{2,5}/\?t=[\w-]{8,64}", url):
            c.sign_url = url
        if "can" in d:
            c.can = [k for k in (d.get("can") or []) if k in PRESETS][:6]
            c.has_cv2 = bool(d.get("has_cv2"))
        try:
            c.threads = max(0, int(d.get("threads") or c.threads))
            c.memory_gb = max(0.0, round(float(d.get("memory_gb") or c.memory_gb), 1))
        except (TypeError, ValueError):
            pass

    def who(self, key: str) -> Computer | None:
        """The computer a key belongs to (None: not a computer's key)."""
        if not key:
            return None
        h = _hash(key)
        with self._lock:
            for c in self.items:
                if hmac.compare_digest(h, c.key_sha256):
                    return c
        return None

    @staticmethod
    def allowed(method: str, path: str) -> bool:
        """Whether a computer's key opens this request (its scope; see SCOPE)."""
        return any(method == m and re.fullmatch(p, path) for m, p in SCOPE)

    def heartbeat(self, c: Computer, d: dict) -> dict:
        """The computer reports in; it gets its settings back."""
        with self._lock:
            before = (c.platform, c.pixinsight, c.companion, c.threads, c.memory_gb, c.state, c.note, c.job)
            self._facts(c, d)
            now = self.clock()
            st = str(d.get("state") or "idle")
            c.state = st if st in ("idle", "working", "problem") else "idle"
            c.note = str(d.get("note") or "")[:200]
            c.job = str(d.get("job") or "")[:20]
            # saved when something changed, else at most every ten minutes (a Pi may keep its state on an SD card)
            changed = before != (c.platform, c.pixinsight, c.companion, c.threads, c.memory_gb, c.state, c.note, c.job)
            c.heard = now
            if changed or now - getattr(self, "_saved_at", 0.0) > 600:
                self._save()
                self._saved_at = now
            return {"settings": c.settings(), "name": c.name}
