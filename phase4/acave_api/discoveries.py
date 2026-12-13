"""Discoveries: finds kept apart from the everyday reports, in a folder of their own so they do not get buried in
the normal reports (an example: TW Tri, a known dwarf nova caught in outburst in M 33's frames).

One folder per object on the data drive, ``Reports/Discoveries/<YYYY-MM-DD> <name> (<target>)/``:
  entry.json        what it is, where, the status and its history (who, when, why), the jobs behind it
  search-<id>.html  the search report that found it (and blink-<id>.html, the nights to blink by eye)
  follow-<id>.html  each follow-up's night-by-night brightness, with aavso-<id>.txt when one was made
Copied to the NAS with every other report (remote.ALWAYS_COPY holds "Reports").

How an entry starts, by itself (whatever the app does partly, it does fully):
  - a search source seen on two or more nights at no catalogued object: "new candidate";
  - a search source on two or more nights at a known variable of an outbursting kind (dwarf novae, novae, flare
    stars, symbiotics, FU Ori, supernovae; not the slow long-period ones): "known variable caught";
and for each new entry a Follow job is queued (a measured brightness every night), named from the catalogue when
the object is known. A finished Follow at an entry's position is filed into that entry.

Status: new candidate, known variable caught, ruled out (an artefact: kept with its evidence, never deleted),
submitted to AAVSO (the user's word, after their own upload). Every change keeps who, when and why. Nothing here
sends anything anywhere. No host imports.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
import time
from pathlib import Path

STATUSES = ("new candidate", "known variable caught", "ruled out", "submitted to AAVSO")
SAME_ARCSEC = 10.0
# VSX types that erupt: an outburst caught in our frames is worth an entry (the slow ones, LPV/M/SR, are not)
ERUPTIVE = re.compile(r"^(UG|N[ABCLR]?\b|NL|SN|ZAND|FU|UV|CV|IBWD|ZZ|AM\b|DQ|XB|GCAS|RCB|DYPer|BLLAC|QSO|AGN)", re.I)
MIN_NIGHTS = 2


def _sep(ra1, dec1, ra2, dec2) -> float:
    dra = (ra1 - ra2 + 180) % 360 - 180
    return math.hypot(dra * math.cos(math.radians(dec1)), dec1 - dec2) * 3600


def hms(ra: float, dec: float) -> str:
    h = ra / 15
    hh, mm = int(h), int((h % 1) * 60)
    ss = ((h * 60) % 1) * 60
    s = "-" if dec < 0 else "+"
    d = abs(dec)
    dd, dm = int(d), int((d % 1) * 60)
    ds = ((d * 60) % 1) * 60
    return f"{hh:02d}:{mm:02d}:{ss:04.1f} {s}{dd:02d}:{dm:02d}:{ds:02.0f}"


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9 ._+()-]", "_", s).strip()[:90]


class Discoveries:
    def __init__(self, data_dir: Path, reports_dir: Path, queue=None, clock=time.time, alarm=None):
        """``reports_dir``: where finished transient jobs keep their files (transientjobs.reports); ``queue(kind,
        frames_target, obj, ra, dec, expect_mag)`` makes a job; ``alarm(text)`` tells the user (phone)."""
        self.root = Path(data_dir) / "Reports" / "Discoveries"
        self.jobs = Path(reports_dir)
        self.queue, self.clock, self.alarm = queue, clock, alarm
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ reading
    def _entries(self) -> list[tuple[Path, dict]]:
        out = []
        if self.root.is_dir():
            for d in sorted(self.root.iterdir()):
                f = d / "entry.json"
                if f.is_file():
                    try:
                        out.append((d, json.loads(f.read_text())))
                    except ValueError:
                        continue
        return out

    def list(self) -> list[dict]:
        return [{**e, "folder": d.name, "files": sorted(p.name for p in d.iterdir() if p.name != "entry.json")}
                for d, e in self._entries()]

    def get(self, eid: str) -> tuple[Path, dict]:
        for d, e in self._entries():
            if e.get("id") == eid or d.name == eid:
                return d, e
        raise KeyError(eid)

    def find(self, ra: float, dec: float) -> tuple[Path, dict] | None:
        for d, e in self._entries():
            if _sep(ra, dec, e["ra"], e["dec"]) <= SAME_ARCSEC:
                return d, e
        return None

    # ------------------------------------------------------------------ writing
    def _save(self, d: Path, e: dict) -> None:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "entry.json.tmp"
        tmp.write_text(json.dumps(e, indent=1))
        tmp.replace(d / "entry.json")

    def _now(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))

    def add(self, name: str, ra: float, dec: float, target: str, status: str, why: str, who: str = "AstroCave",
            **more) -> tuple[Path, dict, bool]:
        """The entry at this position (made when there is none). Returns (folder, entry, made_now)."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of: {', '.join(STATUSES)}")
        with self._lock:
            got = self.find(ra, dec)
            if got:
                return got[0], got[1], False
            day = time.strftime("%Y-%m-%d", time.gmtime(self.clock()))
            folder = self.root / _safe(f"{day} {name} ({target})")
            e = {"id": folder.name, "name": name, "ra": round(ra, 6), "dec": round(dec, 6), "position": hms(ra, dec),
                 "target": target, "status": status, "made": self._now(),
                 "history": [{"utc": self._now(), "who": who, "status": status, "why": why}],
                 "jobs": [], **more}
            self._save(folder, e)
            return folder, e, True

    def set_status(self, eid: str, status: str, why: str, who: str) -> dict:
        if status not in STATUSES:
            raise ValueError(f"status must be one of: {', '.join(STATUSES)}")
        if not (why or "").strip():
            raise ValueError("say why (kept with the entry)")
        with self._lock:
            d, e = self.get(eid)
            e["status"] = status
            e.setdefault("history", []).append({"utc": self._now(), "who": who[:60], "status": status, "why": why[:400]})
            self._save(d, e)
            return e

    def _attach(self, d: Path, e: dict, job: dict, kind: str, summary: dict) -> None:
        src = self.jobs / job["id"]
        for name, out in (("report.html", f"{kind}-{job['id']}.html"), ("blink.html", f"blink-{job['id']}.html"),
                          ("aavso.txt", f"aavso-{job['id']}.txt")):
            if (src / name).is_file():
                shutil.copy2(src / name, d / out)
        if not any(j.get("id") == job["id"] for j in e.get("jobs", [])):
            e.setdefault("jobs", []).append({"id": job["id"], "kind": kind, "utc": self._now(), **summary})
        self._save(d, e)

    def file_job(self, eid: str, job: dict, kind: str) -> dict:
        """A finished job filed into an entry by hand (or by the user's page): its report, blink and AAVSO file."""
        with self._lock:
            d, e = self.get(eid)
            self._attach(d, e, job, kind, {"filed_by_hand": True})
            return e

    # ------------------------------------------------------------------ the hook after every finished job
    def on_job(self, job: dict, result: dict) -> list[dict]:
        """Files a finished search's repeated finds and a finished follow-up. Returns the entries made."""
        made = []
        try:
            if job.get("kind") == "search":
                made = self._from_search(job, result)
            elif job.get("kind") == "follow" and job.get("ra_deg") is not None:
                got = self.find(float(job["ra_deg"]), float(job["dec_deg"]))
                if got:
                    rows = result.get("rows") or []
                    det = [r for r in rows if r.get("reportable") and r.get("detected")]
                    summary = {"nights": len(rows), "measured": len(det), "filter": result.get("filter_code") or "CV",
                               "brightest": min((r["mag"] for r in det), default=None),
                               "faintest": max((r["mag"] for r in det), default=None)}
                    with self._lock:
                        self._attach(got[0], got[1], job, "follow", summary)
        except Exception:  # noqa: BLE001 - never stops the job's own finish
            pass
        return made

    def _from_search(self, job: dict, result: dict) -> list[dict]:
        target = job.get("frames_target") or job.get("object") or ""
        made = []
        for s in result.get("sources") or []:
            nights = s.get("nights") or []
            if len(nights) < MIN_NIGHTS or s.get("poor_only") or s.get("dismissed") or s.get("ra") is None:
                continue
            known = [k for k in s.get("known") or [] if k.get("catalogue") == "VSX"]
            if s.get("identified") is False:
                name, status = f"Candidate {target} {hms(s['ra'], s['dec'])}", "new candidate"
                why = f"seen on {len(nights)} nights ({', '.join(nights)}) at no catalogued object"
            elif known and ERUPTIVE.match(str(known[0].get("type") or "")):
                k = known[0]
                name, status = k["name"], "known variable caught"
                why = (f"{k['name']} ({k.get('type')}, {k.get('max')}-{k.get('min')}) changed on {len(nights)} nights "
                       f"({', '.join(nights)})")
            else:
                continue
            change = [sp.get("change_mag") for sp in s.get("spots") or [] if sp.get("change_mag") is not None]
            d, e, new = self.add(name, float(s["ra"]), float(s["dec"]), target, status, why,
                                 catalogue=known[0] if known else None, nights=nights,
                                 brightest_seen=min(change) if change else None)
            with self._lock:
                self._attach(d, e, job, "search", {"nights": nights})
            if new:
                made.append(e)
                if self.queue is not None:
                    try:
                        exp = min(change) if change else 15.0
                        self.queue("follow", target, name, float(s["ra"]), float(s["dec"]), round(exp, 1))
                    except Exception:  # noqa: BLE001
                        pass
                if self.alarm is not None:
                    try:
                        self.alarm(f"Discoveries: {status}: {name} in {target} ({why}). A follow-up is measuring it.")
                    except Exception:  # noqa: BLE001
                        pass
        return made
