"""The Sun master: sometimes one rig has the Sun centred, sometimes another, so the master can change.

Two rigs can disagree: one dead centre on the Sun, the other not. Once both were synced on the Sun by hand, their
reported pointing went from 94' and 82' off the Sun to 0.1' each. The master is whichever rig is now centred and synced on the
Sun: a sync made here ("Sync on the Sun", or a Centre that synced) makes this rig the master until its next Home, Park
or lost sync, or MAX_AGE_H, whichever comes first. Nothing is fixed: east one day, west the next.

What a master gives the other rig is evidence, not a position: the Sun is visible now, exactly where it is calculated,
with this site and clock. So when the other rig's Centre cannot find it, the cause is that mount's own pointing (each
mount carries its own error, e.g. 82' and 94', not the same), not cloud or trees, and it says so with what to do:
centre it by hand (Move) and Sync on the Sun, which makes it a master too. Each rig asks the peer rigs listed in its
settings (their own pages' addresses); a peer that does not answer is simply not a master.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

MAX_AGE_H = 6.0          # a sync older than this is not trusted as a master's (the Sun moves into trees, the day ends)
PEER_TIMEOUT_S = 3.0


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _t(utc: str) -> float:
    try:
        return time.mktime(time.strptime(utc, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
    except (TypeError, ValueError):
        return 0.0


class SunMaster:
    def __init__(self, state_dir: Path, name: Callable[[], str], mount_status: Callable[[], dict],
                 clock: Callable[[], float] = time.time, fetch: Callable[[str, float], dict] | None = None) -> None:
        self.path = Path(state_dir) / "sun-master.json"
        self.name, self.mount_status, self.clock = name, mount_status, clock
        self.fetch = fetch or (lambda url, t: json.loads(urllib.request.urlopen(url, timeout=t).read()))
        self.lock = threading.Lock()
        self.data = {"synced_utc": "", "before_arcmin": None, "how": "", "peers": []}
        try:
            self.data.update(json.loads(self.path.read_text()))
        except (OSError, ValueError):
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)

    def record_sync(self, before_arcmin: float | None, how: str) -> None:
        """This rig was just synced on the Sun with the Sun centred (by hand or by Centre)."""
        with self.lock:
            self.data.update(synced_utc=_utc(self.clock()), how=how,
                             before_arcmin=None if before_arcmin is None else round(float(before_arcmin), 1))
            self._save()

    def set_peers(self, peers: list) -> dict:
        out = []
        for p in peers or []:
            p = str(p).strip().rstrip("/")
            if not p:
                continue
            if not p.startswith(("http://", "https://")) or " " in p or len(p) > 120:
                raise ValueError(f"a peer rig is its page's address, e.g. http://10.0.0.5:8080: {p!r}")
            out.append(p)
        with self.lock:
            self.data["peers"] = out[:8]
            self._save()
        return self.status()

    def status(self) -> dict:
        """Whether this rig is the Sun master now, and why (not)."""
        with self.lock:
            d = dict(self.data)
        now, synced = self.clock(), _t(d.get("synced_utc") or "")
        why, master = "", False
        try:
            m = self.mount_status() or {}
        except Exception as exc:  # noqa: BLE001 - not a master without a mount
            m, why = {}, f"the mount does not answer ({exc})"
        if not why:
            lost = max(_t(m.get("home_utc") or ""), _t(m.get("sync_lost_utc") or ""))
            if not synced:
                why = "not synced on the Sun yet"
            elif lost >= synced:
                why = "the mount was homed, parked or lost its sync since it was synced on the Sun"
            elif (m.get("park") or {}).get("parked"):
                why = "parked"
            elif m.get("tracking") is False:
                why = "not tracking"
            elif now - synced > MAX_AGE_H * 3600:
                why = f"synced more than {MAX_AGE_H:g} h ago"
            else:
                master = True
        return {"rig": self.name(), "master": master, "why": why, "synced_utc": d.get("synced_utc") or "",
                "age_min": round((now - synced) / 60.0, 1) if synced else None, "how": d.get("how") or "",
                "before_arcmin": d.get("before_arcmin"), "peers": list(d.get("peers") or [])}

    def peer_master(self) -> dict | None:
        """The first peer rig that is the Sun master now ({rig, synced_utc, age_min, url}), else None."""
        with self.lock:
            peers = list(self.data.get("peers") or [])
        for url in peers:
            try:
                s = self.fetch(url + "/api/sun/master", PEER_TIMEOUT_S)
            except Exception:  # noqa: BLE001 - a peer that does not answer is not a master
                continue
            if isinstance(s, dict) and s.get("master") is True:
                return {"rig": str(s.get("rig") or url)[:40], "synced_utc": s.get("synced_utc") or "",
                        "age_min": s.get("age_min"), "url": url}
        return None

    def advice(self) -> str:
        """What to say when this rig cannot find the Sun (Centre's search failed)."""
        pm = self.peer_master()
        if pm is None:
            return ""
        return (f"{pm['rig']} is centred and synced on the Sun now ({pm['age_min']:g} min ago): the Sun is clear and "
                "where it is calculated, so this miss is this mount's own pointing, not cloud or trees. Centre it by "
                "hand (🕹 Move on the Sun view), then Sync on the Sun: this rig is then a master too")
