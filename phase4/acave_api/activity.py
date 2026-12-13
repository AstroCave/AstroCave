"""The day record: months later you can look at, or ask the advisor about, everything done on a given night and
replay how a shot was made.

Everything that happens on the rig, in one permanent record per local day on the data drive
(``Activity/YYYY/MM/YYYY-MM-DD.jsonl``, never rotated, copied to the NAS with the frames): who did what and when.
Who: the page (you), the advisor, a rig chat or tool, the daily routine, the plan, Guardian, AstroCave itself.
What: every command sent to the rig, plan steps, mount moves, focus, guiding, roof states, alarms and phone replies,
the weather each hour, and every file written (with its audit), so each picture links back to its day.

Reading it back: ``day(date, night=True)`` (a night runs from local noon to the next noon: a night crosses midnight),
``file_story(path)``: the file's own entry and everything around it (what was done before, the settings, the weather).
Secrets never go in (passwords, keys, tokens, alert topics are taken out before writing). No host imports.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

_SECRET = re.compile(r"pass(word)?|token|secret|api[_-]?key|^key$|topic|credential|auth", re.I)
KINDS = ("action", "plan", "mount", "focus", "guide", "roof", "alarm", "alert", "weather", "file", "note", "sun",
         "camera", "assistant", "install", "track", "network")
QUIET = ("track",)   # one a minute (pointing, guiding, temperatures): for the replay, left out of the day list unless asked
TEXT_MAX = 600


def clean(obj, depth: int = 0):
    """Secrets out, long things short: what may be written."""
    if depth > 4:
        return "…"
    if isinstance(obj, dict):
        return {str(k): ("(hidden)" if _SECRET.search(str(k)) else clean(v, depth + 1)) for k, v in list(obj.items())[:40]}
    if isinstance(obj, (list, tuple)):
        return [clean(v, depth + 1) for v in list(obj)[:40]]
    if isinstance(obj, str):
        return obj[:TEXT_MAX]
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return str(obj)[:TEXT_MAX]


class ActivityLog:
    def __init__(self, data_dir: Path, clock=time.time) -> None:
        self.root = Path(data_dir) / "Activity"
        self.clock = clock
        self._lock = threading.Lock()

    def _file(self, d: date) -> Path:
        return self.root / f"{d:%Y}" / f"{d:%m}" / f"{d:%Y-%m-%d}.jsonl"

    def record(self, kind: str, text: str, who: str = "AstroCave", **details) -> dict:
        """One entry. Never raises: the day record must not stop anything it records."""
        t = self.clock()
        e = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)), "t": round(t, 3),
             "kind": kind if kind in KINDS else "note", "who": str(who)[:60], "text": str(text)[:TEXT_MAX]}
        if details:
            e["details"] = clean(details)
        try:
            p = self._file(datetime.fromtimestamp(t).date())
            line = json.dumps(e, default=str) + "\n"
            with self._lock:
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "a", encoding="utf-8") as f:
                    f.write(line)
        except OSError:
            pass
        return e

    # ------------------------------------------------------------------ reading
    def _read(self, d: date) -> list[dict]:
        try:
            lines = self._file(d).read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
        return out

    def day(self, when: str, night: bool = False, kinds: list[str] | None = None, q: str = "",
            limit: int = 5000) -> dict:
        """The day's entries (local date ``YYYY-MM-DD``). ``night``: from that day's local noon to the next noon."""
        d = date.fromisoformat(when)
        if night:
            start = datetime(d.year, d.month, d.day, 12).timestamp()
            end = start + 86400
            es = [e for e in self._read(d) + self._read(d + timedelta(days=1)) if start <= e.get("t", 0) < end]
        else:
            es = self._read(d)
        if kinds:
            es = [e for e in es if e.get("kind") in kinds]
        else:
            es = [e for e in es if e.get("kind") not in QUIET]
        if q:
            ql = q.lower()
            es = [e for e in es if ql in json.dumps(e).lower()]
        es.sort(key=lambda e: e.get("t", 0))
        counts: dict[str, int] = {}
        for e in es:
            counts[e["kind"]] = counts.get(e["kind"], 0) + 1
        return {"date": when, "night": night, "count": len(es), "kinds": counts, "entries": es[:limit]}

    def days(self, limit: int = 400) -> list[dict]:
        """The days that have a record, newest first, with how many entries."""
        out = []
        for p in sorted(self.root.glob("*/*/*.jsonl"), reverse=True)[:limit]:
            try:
                n = sum(1 for _ in open(p, encoding="utf-8"))
            except OSError:
                n = 0
            out.append({"date": p.stem, "entries": n})
        return out

    def file_story(self, relpath: str, before_s: float = 3600.0, after_s: float = 600.0) -> dict:
        """How a file was made: its own entry, and every entry from an hour before it to ten minutes after."""
        name = Path(relpath).name
        found = None
        # the file's day: from its entry, searched from today back (a file's name holds its date for frames, but not
        # for every kind of file)
        today = datetime.fromtimestamp(self.clock()).date()
        m = re.search(r"(20\d\d)(\d\d)(\d\d)", name) or re.search(r"(20\d\d)-(\d\d)-(\d\d)", name)
        candidates = []
        if m:
            d0 = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            candidates = [d0 - timedelta(days=1), d0, d0 + timedelta(days=1)]
        candidates += [today - timedelta(days=i) for i in range(0, 3)]
        for d in candidates:
            for e in self._read(d):
                if e.get("kind") == "file" and (e.get("details") or {}).get("file", "").endswith(name):
                    found = e
            if found:
                break
        if not found:
            return {"file": relpath, "found": False, "entries": []}
        t = found["t"]
        lo, hi = t - before_s, t + after_s
        d1, d2 = datetime.fromtimestamp(lo).date(), datetime.fromtimestamp(hi).date()
        days = {d1, d2}
        es = [e for dd in sorted(days) for e in self._read(dd) if lo <= e.get("t", 0) <= hi]
        es.sort(key=lambda e: e.get("t", 0))
        return {"file": relpath, "found": True, "entry": found, "entries": es}
