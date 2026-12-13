"""Pictures of the scopes at every Home and park (a park can
report the wrong pier side, and without a picture nobody can see which pose the mount really reached; so any such
disagreement is caught with pictures).

A watcher looks at the mount's operation every second. When a Home or a park starts, and when it ends, it takes one
picture from each observatory camera (the remote roof's camera list: Astrocam shows both piers) and keeps them in
``Events/Mount/<local date>/<UTC time>_<home|park>_<start|end>_<n>.jpg`` on the data drive, with a line in the day
record giving the reported pier side, the position and the operation's own result (with its timing). Kept for good,
like the day record (about 1 MB a park), and as the camera gave them: nothing drawn on them. No host imports beyond the callables given.
"""

from __future__ import annotations

import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

WATCH = ("home", "park")


class MotionPictures:
    def __init__(self, data_dir: Path, op: Callable[[], dict], cameras: Callable[[], list[dict]],
                 where: Callable[[], dict], record: Callable[..., None], fetch=None, clock=time.time):
        self.root = Path(data_dir) / "Events" / "Mount"
        self.op, self.cameras, self.where, self.record = op, cameras, where, record
        self.fetch = fetch or self._fetch
        self.clock = clock
        self._last: tuple[str, str, str] | None = None
        self._stop = threading.Event()

    @staticmethod
    def _fetch(url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=10) as r:   # noqa: S310 - the user's camera list (local network)
            return r.read(8_000_000)

    def snap(self, what: str, when: str, note: str = "") -> list[str]:
        """One picture per camera now; returns the files written."""
        t = self.clock()
        day = datetime.fromtimestamp(t).strftime("%Y-%m-%d")
        stamp = datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        folder = self.root / day
        files = []
        for n, cam in enumerate(self.cameras() or []):
            try:
                data = self.fetch(cam["url"])
            except Exception:  # noqa: BLE001 - a camera away: the others still count
                continue
            folder.mkdir(parents=True, exist_ok=True)
            f = folder / f"{stamp}_{what}_{when}_{n}.jpg"
            f.write_bytes(data)
            files.append(str(f))
        try:
            w = self.where() or {}
        except Exception:  # noqa: BLE001
            w = {}
        self.record("mount", f"{what} {when}: pictures {len(files)} ({w.get('pier_side') or 'pier side ?'}"
                    + (f", alt {w['alt_deg']:.1f} az {w['az_deg']:.1f}" if w.get("alt_deg") is not None else "")
                    + ")" + (f"; {note}" if note else ""), "AstroCave", files=[Path(x).name for x in files],
                    pier_side=w.get("pier_side"))
        return files

    def step(self) -> None:
        """One look at the mount's operation: a picture set at the start and at the end of a Home or a park."""
        o = self.op() or {}
        key = (str(o.get("name") or ""), str(o.get("started_utc") or ""), str(o.get("state") or ""))
        prev, self._last = self._last, key
        if key[0] not in WATCH or prev == key:
            return
        same = prev is not None and prev[:2] == key[:2]
        if key[2] == "running" and not same:
            self.snap(key[0], "start")
        elif key[2] in ("done", "failed", "cancelled") and (same or prev is None or prev[2] == "running"):
            if prev is None:
                return   # an operation that ended before this watcher started: not ours to picture
            self.snap(key[0], "end", f"{key[2]}: {o.get('step') or o.get('error') or ''}"[:300])

    def start(self) -> MotionPictures:
        def loop() -> None:
            while not self._stop.wait(1.0):
                try:
                    self.step()
                except Exception:  # noqa: BLE001 - pictures are extra; never stop
                    pass
        threading.Thread(target=loop, name="motionpics", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
