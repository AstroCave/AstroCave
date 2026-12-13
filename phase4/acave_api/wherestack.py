"""Where a Sun, H-alpha or Moon stack is made: on the rig, or on a processing computer.

The rule: if the rig is quicker and the detail is the same, the stack stays on the rig; if a processing computer
gives better detail, it goes there. AstroCave makes that choice itself.

Measured on a 123 MB, 300-frame whole-disk H-alpha recording, the same code (mpstack + solarsharp):
a Pi 4 (1.8 GB) 38.7 s; the processing computer 5.4 s + 15 s to copy it there. Same detail at that length: the Pi
keeps the 10 % the stack wants (30). Not on a longer one: the Pi's memory budget (150 MB) caps the kept frames near 42, where 800
frames want 80. The Moon stack aligns patch by patch with OpenCV where there is one; without (the Pis) it is softer.

So, for one recording:
  1. DETAIL first: a computer gives better detail when the rig would keep fewer frames than the stack wants (its
     memory budget), or, for the Moon, when the rig has no OpenCV and the computer does. Then the computer does it
     (the same for H-alpha, the Sun and the Moon: the rig keeps it only when the detail is the same).
  2. Same detail: the QUICKER place: the rig's own time against copying there and back plus the computer's time,
     from timings measured on every run (kept per rig, per kind, per computer). The computer must be clearly
     quicker (by a quarter) to be worth the hand-off.
  3. No computer that takes this kind, is on, and says it can: the rig.
The decision and its reasons go with the job (shown on the page and in the day record). No host imports.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

KINDS = ("sun", "halpha", "moon")
SUN_KEEP = 0.10                     # mpstack.KEEP: the share of frames the stack wants
# first guesses, until this rig and these computers have been timed (seconds per MB of recording)
DEFAULT_LOCAL_S_PER_MB = {"sun": 0.32, "halpha": 0.32, "moon": 0.6}     # Pi 4: 38.7 s / 123 MB
DEFAULT_REMOTE_S_PER_MB = 0.05      # processing computer: 5.4 s / 123 MB
DEFAULT_LINK_MB_S = 8.0             # Pi 4 -> processing computer: 123 MB in 15 s
OVERHEAD_S = 15.0                   # claim, start-up, the result files back
MARGIN = 0.75                       # the computer must take at most 75 % of the rig's time


class StackStats:
    """Measured timings, kept on the rig: its own seconds per MB per kind, each computer's, the link's MB/s."""

    def __init__(self, state_dir: Path, clock=time.time) -> None:
        self.file = Path(state_dir) / "stack-timings.json"
        self.clock = clock
        self._lock = threading.Lock()
        try:
            self.d = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.d = {}
        self.d.setdefault("local", {})
        self.d.setdefault("remote", {})
        self.d.setdefault("link_mb_s", None)

    def _save(self) -> None:
        try:
            self.file.write_text(json.dumps(self.d, indent=1))
        except OSError:
            pass

    @staticmethod
    def _ema(old, new, a=0.4):
        return new if old is None else round(old * (1 - a) + new * a, 4)

    def local(self, kind: str) -> float:
        return self.d["local"].get(kind) or DEFAULT_LOCAL_S_PER_MB.get(kind, 0.5)

    def remote(self, cid: str) -> float:
        return self.d["remote"].get(cid) or DEFAULT_REMOTE_S_PER_MB

    def link(self) -> float:
        return self.d.get("link_mb_s") or DEFAULT_LINK_MB_S

    def note_local(self, kind: str, mb: float, seconds: float) -> None:
        if mb > 1 and seconds > 0:
            with self._lock:
                self.d["local"][kind] = self._ema(self.d["local"].get(kind), seconds / mb)
                self._save()

    def note_remote(self, cid: str, mb: float, compute_s: float, total_s: float) -> None:
        """``compute_s``: the computer's own stacking time; ``total_s``: from claim to the last result file."""
        if mb > 1 and compute_s > 0:
            with self._lock:
                self.d["remote"][cid] = self._ema(self.d["remote"].get(cid), compute_s / mb)
                transfer = max(1.0, total_s - compute_s - OVERHEAD_S)
                self.d["link_mb_s"] = self._ema(self.d.get("link_mb_s"), mb / transfer)
                self._save()

    def snapshot(self) -> dict:
        return json.loads(json.dumps(self.d))


def frames_kept(n_frames: int, frame_mb: float, budget_mb: float) -> int:
    """mpstack.stack's own rule: the 10 % it wants, capped by the memory budget, at least 10."""
    return int(min(n_frames, max(10, min(n_frames * SUN_KEEP, budget_mb / max(frame_mb, 1e-6)))))


def decide(kind: str, mb: float, local: dict, computers: list[dict], stats: StackStats,
           n_frames: int = 0, frame_mb: float = 0.0) -> dict:
    """{"where": "rig" | computer id, "name", "why", "rig_s", "computer_s", "detail"} for one recording.

    ``local``: {"budget_mb", "has_cv2"} for this rig. ``computers``: each {"id", "name", "online", "enabled",
    "presets", "can", "has_cv2", "memory_gb"}."""
    rig_s = stats.local(kind) * mb
    out = {"where": "rig", "name": "this rig", "rig_s": round(rig_s, 1), "computer_s": None, "detail": "same"}
    able = [c for c in computers if c.get("online") and c.get("enabled", True) and kind in (c.get("presets") or [])
            and kind in (c.get("can") or [])]
    if not able:
        out["why"] = f"no processing computer takes {kind} stacks and is on: the rig does it"
        return out

    def comp_time(c: dict) -> float:
        return mb / stats.link() + stats.remote(c["id"]) * mb + OVERHEAD_S   # the recording goes there once

    best = min(able, key=comp_time)
    comp_s = comp_time(best)
    out["computer_s"] = round(comp_s, 1)
    # 1. detail
    better = ""
    if kind in ("sun", "halpha") and n_frames and frame_mb:
        mine = frames_kept(n_frames, frame_mb, float(local.get("budget_mb") or 150.0))
        theirs = frames_kept(n_frames, frame_mb, max(150.0, float(best.get("memory_gb") or 4) * 1024 * 0.25))
        if theirs > mine:
            better = f"{theirs} frames kept there against {mine} here (the rig's memory budget)"
    if kind == "moon" and not local.get("has_cv2") and best.get("has_cv2"):
        better = "fine alignment with OpenCV there (none on this rig: softer)"
    if better:
        out.update(where=best["id"], name=best.get("name", best["id"]), detail="better there",
                   why=f"better detail on {best.get('name')}: {better}")
        return out
    # 2. same detail: the quicker
    if comp_s <= MARGIN * rig_s:
        out.update(where=best["id"], name=best.get("name", best["id"]),
                   why=f"same detail, quicker on {best.get('name')}: about {comp_s:.0f} s with the copy, "
                       f"{rig_s:.0f} s here")
    else:
        out["why"] = (f"same detail and the rig is as quick (about {rig_s:.0f} s here, {comp_s:.0f} s on "
                      f"{best.get('name')} with the copy): the rig does it")
    return out


class Router:
    """Carries the decision out: the rig's own stack, or a job for the computer, waited for, with the rig's own
    stack as the fallback (the computer failed, went quiet, or took more than 3x its estimate and at least 5 min)."""

    def __init__(self, create_job, get_job, cancel_job, computers, local_caps, stats: StackStats,
                 record=None, sleep=time.sleep, clock=time.time) -> None:
        self.create_job, self.get_job, self.cancel_job = create_job, get_job, cancel_job
        self.computers, self.local_caps, self.stats = computers, local_caps, stats
        self.record = record or (lambda *a, **k: None)
        self.sleep, self.clock = sleep, clock
        self.last: dict = {}

    def run(self, kind: str, files: list[str], mb: float, local_fn, params: dict | None = None,
            n_frames: int = 0, frame_mb: float = 0.0, step=lambda s: None) -> dict:
        """{"files": [...written], "where", "why"}; ``local_fn()`` makes it here and returns the files written."""
        try:
            d = decide(kind, mb, self.local_caps(), self.computers(), self.stats, n_frames, frame_mb)
        except Exception as exc:  # noqa: BLE001 - deciding must never stop the picture
            d = {"where": "rig", "name": "this rig", "why": f"no decision ({exc}): the rig does it"}
        self.last = d
        self.record("action", f"{kind} stack: {d['why']}", "AstroCave", decision=d)
        if d["where"] != "rig":
            got = self._remote(kind, files, mb, params or {}, d, step)
            if got is not None:
                return {"files": got, "where": d["name"], "why": d["why"]}
            d = {**d, "why": d["why"] + "; it did not come back in time or failed: the rig did it"}
        step(f"stacking here ({d['why']})")
        t0 = self.clock()
        out = local_fn()
        self.stats.note_local(kind, mb, self.clock() - t0)
        return {"files": out, "where": "this rig", "why": d["why"]}

    def _remote(self, kind, files, mb, params, d, step) -> list[str] | None:
        job = self.create_job(kind, files, {**params, "decision": d.get("why", "")})
        jid = job["id"]
        limit = max(300.0, 3 * float(d.get("computer_s") or 60))
        t0 = self.clock()
        step(f"sent to {d['name']}: {d['why']}")
        while self.clock() - t0 < limit:
            self.sleep(2.0)
            try:
                j = self.get_job(jid)
            except KeyError:
                return None
            if j["state"] == "done":
                compute_s = float((j.get("params") or {}).get("compute_s") or 0) or None
                try:
                    res = json.loads(j.get("result") or "{}")
                    compute_s = float(res.get("compute_s") or 0) or compute_s
                except (ValueError, AttributeError):
                    pass
                if compute_s:
                    self.stats.note_remote(d["where"], mb, compute_s, self.clock() - t0)
                return list(j.get("written") or [])
            if j["state"] in ("failed", "cancelled"):
                self.record("alarm", f"{kind} stack on {d['name']} failed ({j.get('error', '')}): the rig does it",
                            "AstroCave")
                return None
            if j.get("step"):
                step(f"on {d['name']}: {j['step']}")
        try:
            self.cancel_job(jid)
        except Exception:  # noqa: BLE001
            pass
        self.record("alarm", f"{kind} stack on {d['name']} took over {limit:.0f} s: cancelled, the rig does it",
                    "AstroCave")
        return None
