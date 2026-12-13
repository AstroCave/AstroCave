"""What the mount itself reports while it tracks, recorded for the guide graph and the guiding analysis.

PHD2's guide log says what PHD2 measured and asked for. The mount knows things PHD2 often does not (its log
says "Pier side = Unknown" for many sessions): where it points (hour angle, Dec, altitude), which side of
the pier it is on, whether it tracks or slews, and its guide rate. AstroCave reads these from INDI's copy (the
driver polls the mount once a second anyway), so recording them adds no traffic to the mount: a second
program talking to the mount's serial port would steal replies from the driver.

Every ``every_s`` seconds while the mount tracks or slews a row is written to
``<state_dir>/mount-track-<mount>.jsonl`` (one file per mount: one Pi may be moved between rigs), plus one
row when it stops. Rows: ``[unix s, HA hours, Dec, Alt, Az, pier "E"/"W"/"", tracking 0/1, slewing 0/1,
guide rate]``. Kept 14 days.

Used for:
* marks on the guide graph: slews, meridian flips (pier side changes), tracking stopped/started;
* the analysis: frames taken while the mount slewed or did not track are left out (they are not guiding
  errors), and each session is tagged with its pier side, altitude and hour angle (guiding is often worse
  low down, and balance changes at the flip);
* the calibration check: the mount's guide rate against PHD2's calibration.

The mount has no log of its own to download, no encoder readout and no periodic error curve; RA periodic
error is still measured from the guide star.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)
DAYS = 14
MEMORY_S = 48 * 3600


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower() or "mount"


def _row(t: float, tm: dict) -> list:
    pier = str(tm.get("pier_side") or "").upper()
    return [round(t, 1), round(float(tm["ha_hours"]), 4), round(float(tm["dec_deg"]), 3),
            round(float(tm["alt_deg"]), 2), round(float(tm["az_deg"]), 2),
            "W" if "WEST" in pier else "E" if "EAST" in pier else "",
            1 if tm.get("tracking") else 0, 1 if tm.get("slewing") else 0, tm.get("guide_rate")]


def _side(p: str) -> str:
    return {"E": "East", "W": "West"}.get(p, "?")


def marks(rows: list[list], gap_s: float = 60.0) -> list[list]:
    """Graph marks from rows: ``[t, "mount", text]`` for slews, pier side changes and tracking on/off."""
    out: list[list] = []
    for a, b in zip(rows, rows[1:]):
        if b[0] - a[0] > gap_s:  # not recorded in between: nothing known
            continue
        if b[7] and not a[7]:
            out.append([b[0], "mount", "slewing"])
        if a[5] and b[5] and a[5] != b[5]:
            out.append([b[0], "mount", f"pier side {_side(a[5])} → {_side(b[5])} (meridian flip)"])
        if a[6] and not b[6]:
            out.append([b[0], "mount", "tracking stopped"])
        elif b[6] and not a[6]:
            out.append([b[0], "mount", "tracking started"])
    return out


def untracked(rows: list[list], every_s: float = 10.0) -> list[tuple[float, float]]:
    """Time spans when the mount slewed or did not track (frames then are not guiding)."""
    out: list[tuple[float, float]] = []
    for i, r in enumerate(rows):
        if r[7] or not r[6]:
            # nothing is recorded while the mount stands still: not tracking lasts until the next row
            last = r[0] + every_s if r[7] else math.inf
            end = rows[i + 1][0] if i + 1 < len(rows) else last
            a = r[0] - every_s / 2  # the state may have changed since the row before
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], end))
            else:
                out.append((a, end))
    return out


def tags(rows: list[list]) -> dict:
    """Where the mount pointed while it tracked: pier sides, altitude, hour angle, Dec, guide rate."""
    on = [r for r in rows if r[6] and not r[7]]
    if not on:
        return {}
    sides = list(dict.fromkeys(_side(r[5]) for r in on if r[5]))
    alt, ha, dec = [r[3] for r in on], [r[1] for r in on], [r[2] for r in on]
    rate = next((r[8] for r in reversed(rows) if r[8]), None)
    return {"pier": sides, "flipped": len(sides) > 1, "alt": [round(min(alt), 1), round(max(alt), 1)],
            "ha": [round(min(ha), 2), round(max(ha), 2)], "dec": round(sorted(dec)[len(dec) // 2], 1),
            "guide_rate": rate, "rows": len(on)}


class MountTrack:
    def __init__(self, state_dir: Path, read: Callable[[], dict | None], every_s: float = 10.0,
                 clock: Callable[[], float] = time.time) -> None:
        self.dir, self.read, self.every_s, self.clock = Path(state_dir), read, every_s, clock
        self.mount = ""
        self.rows: deque[list] = deque(maxlen=int(MEMORY_S / every_s) + 10)
        self.on_mark: Callable[[list], None] | None = None  # live marks for the guide graph
        self._last_active = False
        self._trimmed = 0.0
        self._stop = threading.Event()

    def file(self, mount: str) -> Path:
        return self.dir / f"mount-track-{_slug(mount)}.jsonl"

    def start(self) -> MountTrack:
        threading.Thread(target=self._loop, name="mount-track", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001 - never stop recording over one bad reading
                log.warning("mount track: %s", exc)

    def sample(self) -> list | None:
        """Read the mount once; record a row when it tracks or slews (and the row where it stopped)."""
        tm = self.read()
        if not tm or tm.get("ha_hours") is None:
            self._last_active = False
            return None
        mount = str(tm.get("device") or "")
        if mount != self.mount:
            self.mount, self._last_active = mount, False
            self.rows.clear()
            self.rows.extend(self._read_file(mount, self.clock() - MEMORY_S))
        row = _row(self.clock(), tm)
        active = bool(row[6] or row[7])
        if not active and not self._last_active:
            return None
        if self.on_mark and self.rows and row[0] - self.rows[-1][0] <= 6 * self.every_s:
            for m in marks([self.rows[-1], row], 6 * self.every_s):
                self.on_mark(m)
        self._last_active = active
        self.rows.append(row)
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with self.file(mount).open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError as exc:
            log.warning("mount track: %s", exc)
        if row[0] - self._trimmed > 86400:
            self._trimmed = row[0]
            self._trim(mount)
        return row

    def _read_file(self, mount: str, t0: float, t1: float | None = None) -> list[list]:
        out: list[list] = []
        try:
            with self.file(mount).open() as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, list) and len(r) >= 9 and r[0] >= t0 and (t1 is None or r[0] <= t1):
                        out.append(r)
        except OSError:
            pass
        return out

    def _trim(self, mount: str) -> None:
        keep = self._read_file(mount, self.clock() - DAYS * 86400)
        try:
            tmp = self.file(mount).with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
            tmp.replace(self.file(mount))
        except OSError as exc:
            log.warning("mount track: %s", exc)

    def between(self, mount: str, t0: float, t1: float) -> list[list]:
        """``mount``'s rows from ``t0`` to ``t1``, with the last row before (the state at ``t0``: a mount that
        stopped tracking hours ago has recorded nothing since)."""
        if mount == self.mount and self.rows and self.rows[0][0] <= t0:
            rows = [r for r in list(self.rows) if r[0] <= t1]
        else:
            rows = self._read_file(mount, t0 - 2 * 86400, t1)
        before = [r for r in rows if r[0] < t0]
        return before[-1:] + [r for r in rows if r[0] >= t0]

    def summary(self, mount: str, t0: float, t1: float) -> dict:
        """For a stretch of guiding: tags, marks and the untracked spans."""
        rows = self.between(mount, t0, t1)
        return {"tags": tags([r for r in rows if r[0] >= t0]), "marks": [m for m in marks(rows) if t0 <= m[0] <= t1],
                "untracked": untracked(rows, self.every_s), "recorded": bool(rows)}
