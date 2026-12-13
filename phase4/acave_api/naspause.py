"""The "NAS paused" switch.

A storage server can fail, and while it is degraded every read could finish it off. Stopping the search service by
hand is easy to forget, so the pause lives in the app, not in a hand step. The switch is kept here
on the rig, with who set it, when and why; the processing computer reads it before every look for jobs and, while it is
on, never reads the NAS frame folders and never tries to mount the NAS. Frames then come from the other sources:

  backups    read-only copies reached over ssh, e.g. ``backup@host:NAS-rescue/Autorun`` (an Autorun folder: Light/,
             Light/Transients/, Dark/); set here (or in the processing computer's rig.json "frame_backups")
  the rig    its own frames, fetched over the rig API (rigframes.py), for nights taken since the NAS stopped

``keep_cache``: the processing computer keeps a target's fetched frames after its job (off: dropped, the processing computer's disk
kept in check). Each change is journaled in the daily audit record by the caller (app.py) and kept in a short history
here.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path

from acave_devices.errors import ConfigError

from .files import write_atomic

log = logging.getLogger(__name__)
HISTORY = 30
# user@host:path (no spaces in the host part; the path may hold them); never a password
BACKUP = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9.:_-]+?:[^\0\n]+$|^[A-Za-z0-9._-]+:[^\0\n]+$")


class NasPause:
    def __init__(self, state_dir: Path, clock=time.time) -> None:
        self.path = Path(state_dir) / "nas-pause.json"
        self.clock = clock
        self._lock = threading.Lock()
        self.state = {"paused": False, "why": "", "who": "", "utc": "", "backups": [], "rig_frames": True,
                      "keep_cache": False, "history": []}
        try:
            d = json.loads(self.path.read_text())
            if isinstance(d, dict):
                self.state.update({k: d[k] for k in self.state if k in d})
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            log.warning("NAS pause: %s unreadable; the switch starts off (the file is left as it is)", self.path)

    def status(self) -> dict:
        with self._lock:
            return json.loads(json.dumps(self.state))

    def set(self, body: dict, who: str) -> dict:
        """{paused?, why?, backups?, rig_frames?, keep_cache?}. Turning it on or off needs a reason."""
        if not isinstance(body, dict):
            raise ConfigError("needs a JSON object")
        with self._lock:
            s = dict(self.state)
            changed = []
            if "paused" in body:
                if not isinstance(body["paused"], bool):
                    raise ConfigError("paused is true or false")
                why = str(body.get("why") or "").strip()[:300]
                if body["paused"] != s["paused"]:
                    if not why:
                        raise ConfigError("say why the NAS is " + ("paused" if body["paused"] else "back in use")
                                          + " (it goes in the daily audit record)")
                    s["paused"], s["why"] = body["paused"], why
                    changed.append("paused" if body["paused"] else "resumed")
                elif why and why != s["why"]:
                    s["why"] = why
                    changed.append("reason")
            if "backups" in body:
                b = body["backups"]
                if isinstance(b, str):
                    b = [x for x in re.split(r"[\n,]", b)]
                if not isinstance(b, list) or len(b) > 5:
                    raise ConfigError("backups: a list of up to 5 ssh sources (user@host:path)")
                clean = []
                for x in b:
                    x = str(x).strip()
                    if not x:
                        continue
                    if not BACKUP.match(x) or x.startswith("-") or "://" in x:
                        raise ConfigError(f"{x[:80]}: a backup is user@host:path (read-only over ssh)")
                    clean.append(x[:300])
                if clean != s["backups"]:
                    s["backups"] = clean
                    changed.append("backups")
            for k in ("rig_frames", "keep_cache"):
                if k in body:
                    if not isinstance(body[k], bool):
                        raise ConfigError(f"{k} is true or false")
                    if body[k] != s[k]:
                        s[k] = body[k]
                        changed.append(k)
            if not changed:
                return json.loads(json.dumps(s))
            s["who"] = str(who or "?")[:80]
            s["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
            s["history"] = (list(s.get("history") or []) + [{"utc": s["utc"], "who": s["who"], "paused": s["paused"],
                                                             "why": s["why"], "changed": changed}])[-HISTORY:]
            write_atomic(self.path, json.dumps(s, indent=1) + "\n")
            self.state = s
            return json.loads(json.dumps(s)) | {"changed": changed}

    @staticmethod
    def journal_text(st: dict) -> str:
        ch = st.get("changed") or []
        if "paused" in ch:
            return f"NAS paused: no frames read from it until it is back ({st.get('why')})"
        if "resumed" in ch:
            return f"NAS back in use ({st.get('why')})"
        return "NAS pause settings: " + ", ".join(ch)
