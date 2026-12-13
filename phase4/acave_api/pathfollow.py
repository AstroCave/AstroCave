"""Path follow-ups on the rig: the telescope images an identified (or possibly identified) moving object on later
nights along its predicted path, a quick check of its orbit.

  1. request(): a moving object (a known minor planet by its name, or an unknown mover with its measured motion)
     -> a "path" job: the processing computer works out where it will be over the coming nights;
  2. on_job() with the path: the best slot tonight (or the next night if tonight's dark is over): the 40 minutes
     with the object highest, above the horizon (and the target's altitude floor), the Moon not close; the target is
     ADDED TO THE END OF THE PLAN (running or not), as a re-shoot is: nothing starts by itself;
  3. on_target_done(): when its frames are in, a "pathcheck" job: the frames looked at along the predicted path
     (seen or not, how far off, along and across the path); the orbit page with every sighting;
  4. on_job() with the check: kept here, said on the phone.
  5. close(): the user's decision, with the reason, who and when;
     the entry is kept (never deleted), shown apart from the open ones; reopen() undoes it, the close kept in its
     history. Closing does not touch the plan.
State: paths.json (every follow-up and its checks). Nothing here moves the scope: the plan does, when the user runs it.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

FRAMES = 20                  # at least 20 x 60 s: a V 17-18 rock in the track stack with a small refractor
MAX_FRAMES = 60
MIN_MOVE_ARCSEC = 40.0       # the block lasts until the rock has moved this far (several star widths: the check
                             # tells it from the stars by its motion; 6.8" in 7 min was too little)
GAP_S = 12.0
EXPOSURE_S = 60.0
SLOT_MIN = 40.0
MOON_MIN_SEP_DEG = 25.0
MAX_ENTRIES = 200
SUFFIX = " path"


class _Held(Exception):
    """A follow-up kept back from a plan with no light frames."""


def short_name(obj: str) -> str:
    """A plan target's name for the follow-up: "(5222) Ioffe" -> "5222 Ioffe path"."""
    s = re.sub(r"[^A-Za-z0-9 _-]+", " ", str(obj)).strip()
    s = re.sub(r"\s+", " ", s)[:40] or "mover"
    return s + SUFFIX


class PathFollow:
    def __init__(self, state_dir: Path, create_job: Callable, append_target: Callable[[dict], dict],
                 altitude: Callable[[float, float, datetime], float | None],
                 window: Callable[[datetime], tuple[datetime, datetime]],
                 floor: Callable[[float, float, datetime], float] = lambda ra, dec, t: 25.0,
                 moon_sep: Callable[[float, float, datetime], float | None] = lambda ra, dec, t: None,
                 alarm: Callable[[str], None] = lambda text: None, clock: Callable[[], float] = time.time,
                 night_plan: Callable[[], bool] = lambda: True) -> None:
        self.path = Path(state_dir) / "paths.json"
        self.create_job, self.append_target = create_job, append_target
        self.altitude, self.window, self.floor, self.moon_sep = altitude, window, floor, moon_sep
        self.alarm, self.clock, self.night_plan = alarm, clock, night_plan
        self._lock = threading.Lock()
        self.entries: list[dict] = []
        try:
            self.entries = json.loads(self.path.read_text()).get("entries", [])
        except (OSError, ValueError):
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"entries": self.entries[-MAX_ENTRIES:]}, indent=1))
        tmp.replace(self.path)

    def list(self, which: str = "all") -> list[dict]:
        """Newest first. ``which``: "all" (default: the processing computer reads every follow-up's frame names, a
        closed one's too), "open" or "closed"."""
        with self._lock:
            es = [dict(e) for e in reversed(self.entries)]
        if which == "open":
            return [e for e in es if e.get("state") != "closed"]
        if which == "closed":
            return [e for e in es if e.get("state") == "closed"]
        return es

    # ------------------------------------------------------------------ 5. closed by the user
    def _find(self, target: str, closed: bool) -> dict:
        target = str(target or "").strip()
        e = next((x for x in reversed(self.entries) if x["target"] == target and (x.get("state") == "closed") == closed),
                 None)
        if e is None:
            raise KeyError(target)
        return e

    def close(self, target: str, reason: str, who: str = "the user") -> dict:
        """The user's decision to close a follow-up: kept with the reason, who and when; hidden from the open list."""
        reason = str(reason or "").strip()[:300]
        if not reason:
            raise ValueError("give the reason for closing it (kept with the follow-up)")
        with self._lock:
            e = self._find(target, closed=False)
            e["closed"] = {"utc": datetime.fromtimestamp(self.clock(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "reason": reason, "who": str(who or "the user")[:60], "state_before": e["state"]}
            e["state"] = "closed"
            self._save()
            return dict(e)

    def reopen(self, target: str, who: str = "the user") -> dict:
        with self._lock:
            e = self._find(target, closed=True)
            c = e.pop("closed", {}) or {}
            c["reopened_utc"] = datetime.fromtimestamp(self.clock(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            c["reopened_by"] = str(who or "the user")[:60]
            e.setdefault("close_history", []).append(c)
            e["state"] = c.get("state_before") or "checked"
            self._save()
            return dict(e)

    # ------------------------------------------------------------------ 1. asked for
    def request(self, obj: str, field: str = "", ra_deg=None, dec_deg=None, night: str = "", motion: dict | None = None,
                why: str = "", after_utc: str = "") -> dict:
        """``after_utc`` ("YYYY-MM-DDTHH:MM:SSZ"): not before then (e.g. a clearing
        expected from 3 am to dawn)."""
        after = None
        if after_utc:
            try:
                after = datetime.fromisoformat(str(after_utc).replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                raise ValueError("after_utc must be YYYY-MM-DDTHH:MM:SSZ") from None
        obj = str(obj or "").strip()[:80]
        if not obj:
            raise ValueError("name the object (a minor planet's number or name, or a mover's label)")
        target = short_name(obj)
        with self._lock:
            for e in self.entries:
                if e["target"] == target and e["state"] in ("predicting", "in plan"):
                    return e
        job = self.create_job("path", field or obj, obj, ra_deg, dec_deg, since=night or None, motion=motion or None)
        e = {"object": obj, "target": target, "field": field, "ra_deg": ra_deg, "dec_deg": dec_deg, "night": night,
             "motion": motion or {}, "why": why, "state": "predicting", "path_job": job["id"], "checks": [],
             "created": self.clock(), "slot": None, "after_utc": after.strftime("%Y-%m-%dT%H:%M:%SZ") if after else ""}
        with self._lock:
            self.entries.append(e)
            self._save()
        return e

    # ------------------------------------------------------------------ 2. the path is in: tonight's slot
    def slot(self, ephem: list, now: datetime | None = None, after: datetime | None = None) -> dict | None:
        """The best SLOT_MIN of dark tonight (or the next night) for the path: {"start", "end", "alt", "ra_h", "dec"}
        or None. Every 10 min of each dark window is tried; the object's altitude at the slot's middle decides."""
        now = now or datetime.now(timezone.utc)
        from .sequence import ephem_at
        best = None
        for day in (0, 1):
            ws, we = self.window(now + timedelta(days=day))
            ws = max(ws, now + timedelta(minutes=10), after or ws)
            t = ws
            while t + timedelta(minutes=SLOT_MIN) <= we:
                mid = t + timedelta(minutes=SLOT_MIN / 2)
                p = ephem_at(ephem, mid.timestamp())
                if p is not None:
                    alt = self.altitude(p[0], p[1], mid)
                    ok = alt is not None and alt >= self.floor(p[0], p[1], mid)
                    sep = self.moon_sep(p[0], p[1], mid)
                    if ok and (sep is None or sep >= MOON_MIN_SEP_DEG) and (best is None or alt > best["alt"]):
                        best = {"start": t, "end": t + timedelta(minutes=SLOT_MIN), "alt": round(alt, 1),
                                "ra_h": p[0], "dec": p[1]}
                t += timedelta(minutes=10)
            if best:
                return best
        return None

    @staticmethod
    def frames_for(ephem: list, when: datetime) -> tuple[int, float]:
        """(frames, the rock's speed in arcsec/min) for a block starting at ``when``: long enough that it moves
        MIN_MOVE_ARCSEC, FRAMES to MAX_FRAMES."""
        import math
        from .sequence import ephem_at
        a, b = ephem_at(ephem, when.timestamp()), ephem_at(ephem, when.timestamp() + 3600)
        if not a or not b:
            return FRAMES, 0.0
        d = math.hypot((b[0] - a[0] + 12) % 24 - 12, 0) * 15 * math.cos(math.radians(a[1]))
        rate = math.hypot(d, b[1] - a[1]) * 3600 / 60.0
        if rate <= 0:
            return MAX_FRAMES, 0.0
        n = math.ceil(MIN_MOVE_ARCSEC / rate * 60 / (EXPOSURE_S + GAP_S))
        return max(FRAMES, min(MAX_FRAMES, n)), round(rate, 3)

    def _plan_target(self, e: dict, ephem: list, s: dict) -> dict:
        lo, hi = s["start"].timestamp() - 3600, s["end"].timestamp() + 3 * 3600   # late starts still have a path
        pts = [p for p in ephem if lo <= p[0] <= hi]
        n, rate = self.frames_for(ephem, s["start"])
        e["frames"], e["rate_arcsec_min"] = n, rate
        return {"name": e["target"], "ephem": pts, "center": True, "purpose": "Transient",
                "end_utc": (s["end"] + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "rows": [{"kind": "light", "exposure_s": EXPOSURE_S, "count": n, "binning": 1}]}

    def on_job(self, job: dict, result: dict) -> None:
        kind = job.get("kind")
        if kind not in ("path", "pathcheck"):
            return
        with self._lock:
            e = next((x for x in self.entries if x.get("path_job") == job.get("id")
                      or any(c.get("job") == job.get("id") for c in x.get("checks", []))), None)
        if e is None:
            return
        if kind == "path" and e.get("state") == "closed":
            return   # closed while its path was worked out: never added to a plan
        if kind == "path":
            if job.get("state") == "failed" or not (result or {}).get("ephem"):
                e["state"], e["error"] = "no path", str(job.get("error") or "no path came back")[:300]
                self.alarm(f"Path follow-up of {e['object']}: {e['error']}")
            else:
                aft = e.get("after_utc")
                s = self.slot(result["ephem"], after=datetime.fromisoformat(aft.replace("Z", "+00:00")) if aft else None)
                if s is None:
                    e["state"] = "not up"
                    self.alarm(f"Path follow-up of {e['object']}: not up in the dark tonight or tomorrow night "
                               "(or the Moon is close): not added to the plan")
                else:
                    try:
                        tgt = self._plan_target(e, result["ephem"], s)
                        e["slot"] = {"start": s["start"].strftime("%Y-%m-%dT%H:%M:%SZ"), "alt": s["alt"]}
                        e["vmag"] = result.get("vmag")
                        if not self.night_plan():   # a calibration plan (darks, bias: the scope covered) is no place for it
                            e["state"], e["pending_target"] = "waiting for a night plan", tgt
                            self.alarm(f"Path follow-up: {e['target']} is ready (best {s['start'].strftime('%H:%M')} UTC) but "
                                       "the loaded plan takes no light frames: add it from Science > Path follow-ups "
                                       "once tonight's plan is loaded")
                            raise _Held()
                        self.append_target(tgt)
                        e["state"] = "in plan"
                        e["slot"] = {"start": s["start"].strftime("%Y-%m-%dT%H:%M:%SZ"), "alt": s["alt"]}
                        e["vmag"] = result.get("vmag")
                        slow = (f"; it moves only {e['rate_arcsec_min']}\"/min, so even {MAX_FRAMES} frames may be "
                                "too short to tell it from a star: a second night will" if e.get("rate_arcsec_min")
                                and e["rate_arcsec_min"] * MAX_FRAMES * (EXPOSURE_S + GAP_S) / 60 < MIN_MOVE_ARCSEC else "")
                        self.alarm(f"Path follow-up: {e['target']} added to the end of the plan ({e['frames']} x "
                                   f"{EXPOSURE_S:g} s; best {s['start'].strftime('%H:%M')} UTC, altitude {s['alt']:.0f} deg{slow}"
                                   f"{', V ' + str(result.get('vmag')) if result.get('vmag') else ''}). Nothing starts by itself.")
                    except _Held:
                        pass
                    except Exception as exc:  # noqa: BLE001 - said
                        e["state"], e["error"] = "not added", str(exc)[:300]
                        self.alarm(f"Path follow-up of {e['object']}: could not add it to the plan ({exc})")
        else:
            c = next(c for c in e["checks"] if c.get("job") == job.get("id"))
            s = (result or {})
            c.update(state=job.get("state"), seen=bool(s.get("seen")), verdict=str(s.get("verdict") or job.get("error") or "")[:300],
                     o_minus_c=s.get("o_minus_c_arcsec"), along=s.get("along_arcsec"), across=s.get("across_arcsec"))
            if e.get("state") != "closed":   # a late check is kept, the user's close stands
                e["state"] = "confirmed on its path" if c["seen"] else "checked: not seen"
            elif e.get("closed"):
                e["closed"]["state_before"] = "confirmed on its path" if c["seen"] else "checked: not seen"
            self.alarm(f"Path check of {e['object']} ({c.get('night')}): {c['verdict']}")
        with self._lock:
            self._save()

    def add_pending(self, target: str) -> dict:
        """The user's "Add to plan" for a follow-up that waited for a night plan."""
        with self._lock:
            e = next((x for x in self.entries if x["target"] == target and x.get("pending_target")), None)
        if e is None:
            raise KeyError(target)
        if not self.night_plan():
            raise ValueError("the loaded plan takes no light frames (calibration only): load tonight's plan first")
        self.append_target(e["pending_target"])
        e["state"] = "in plan"
        e.pop("pending_target", None)
        with self._lock:
            self._save()
        return e

    def recheck(self, target: str) -> dict:
        """A check run on an older engine can be wrong (one took a star's leftover 270" off for the object): the last night's frames looked at again with the engine as it is now; the new verdict is
        added beside the old one (kept, marked as replaced)."""
        with self._lock:
            e = next((x for x in self.entries if x["target"] == target and x.get("checks")), None)
        if e is None:
            raise KeyError(target)
        last = e["checks"][-1]
        if last.get("state") in ("queued", "running"):
            raise ValueError("a check of that night is still running")
        job = self.create_job("pathcheck", e["target"], e["object"], e.get("ra_deg"), e.get("dec_deg"),
                              since=last["night"], motion=e.get("motion") or None)
        last["replaced_by"] = job["id"]
        e["checks"].append({"job": job["id"], "night": last["night"], "frames": last.get("frames", 0),
                            "state": "queued", "again": True})
        e["state"] = "checking"
        with self._lock:
            self._save()
        return e

    # ------------------------------------------------------------------ 3. its frames are in
    def on_target_done(self, imaged: dict) -> list[str]:
        queued = []
        with self._lock:
            entries = list(self.entries)
        for e in entries:
            info = imaged.get(e["target"])
            if not info or not int(info.get("frames") or 0) or e["state"] not in ("in plan",):
                continue
            night = datetime.fromtimestamp(self.clock() - 12 * 3600, timezone.utc).strftime("%Y-%m-%d")
            if any(c.get("night") == night for c in e["checks"]):
                continue
            job = self.create_job("pathcheck", e["target"], e["object"], e.get("ra_deg"), e.get("dec_deg"),
                                  since=night, motion=e.get("motion") or None)
            e["checks"].append({"job": job["id"], "night": night, "frames": int(info.get("frames") or 0),
                                "state": "queued"})
            e["state"] = "checking"
            queued.append(job["id"])
        if queued:
            with self._lock:
                self._save()
        return queued
