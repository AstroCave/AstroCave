"""The day record for the days before it existed: back-fill what already exists.

The day record (activity.py) started with 0.13.343. Everything the rig kept before that is put into the
same per-day files, once, so the Day record & replay and the advisor reach back to the first night:

* the journal (``journal/journal-*.jsonl``): notes and problems, who wrote them;
* the advisor's audit (``assistant-audit.jsonl``): your messages, its turns and its actions (its reads left out);
* autofocus runs (``autofocus-history.json``): best position, HFR, filter, why it ran;
* every frame and recording on the data drive (``*.fit``, ``*.fits``, ``*.ser``): the header (time from DATE-OBS, else
  the file's own time), linked by path so "how was this frame made?" finds it;
* reports (``Reports/``, ``Sun/SunLogs``, ``Moon/MoonLogs``) and Sun reports (``sunreports/``): when each was written;
* the mount's own track (``mount-track-*.jsonl``): one pointing a minute, for the replay.

Only entries from before the first live entry are written (no doubles), each marked ``"backfill": <source>`` and
``who`` "back-fill (<source>)". Done once: ``Activity/backfill.json`` records it; ``force`` runs it again (it first
takes out its own earlier entries). Site coordinates never go in. No host imports.
"""

from __future__ import annotations

import calendar
import json
import os
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

from . import fits
from .activity import ActivityLog, clean

MARK = "backfill.json"
SKIP_DIRS = {"Activity", "SkySurvey", "Preview", "Live", "lost+found", "Replays"}
KEEP = ("IMAGETYP", "OBJECT", "EXPTIME", "FILTER", "GAIN", "OFFSET", "CCD-TEMP", "XBINNING", "FOCPOS", "FOCTEMP",
        "RA", "DEC", "PIERSIDE", "DATE-OBS", "INSTRUME", "TELESCOP", "AUDIT")
TRACK_EVERY_S = 60.0
ASSISTANT_SKIP = ("read",)


def _utc(s: object) -> float | None:
    """'2026-10-24T20:39:45(.123)(Z)' as UTC -> unix seconds."""
    if not isinstance(s, str) or len(s) < 19:
        return None
    try:
        return float(calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S"))) + (
            float("0" + s[19:].rstrip("Z")) if s[19:20] == "." else 0.0)
    except ValueError:
        return None


def _entry(t: float, kind: str, text: str, source: str, who: str = "", details: dict | None = None, **more) -> dict:
    d = clean({**(details or {}), **more, "backfill": source})
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)), "t": round(t, 3), "kind": kind,
            "who": (who or f"back-fill ({source})")[:60], "text": str(text)[:600], "details": d}


def _jsonl(path: Path) -> Iterator[dict | list]:
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                try:
                    yield json.loads(ln)
                except ValueError:
                    continue
    except OSError:
        return


# ------------------------------------------------------------------ the sources
def from_journal(state: Path) -> Iterator[dict]:
    for p in sorted((state / "journal").glob("journal-*.jsonl")):
        for j in _jsonl(p):
            t = _utc(j.get("utc")) if isinstance(j, dict) else None
            if t:
                yield _entry(t, "note", f"{j.get('kind') or 'note'}: {j.get('text', '')}", "journal",
                             who=str(j.get("author") or ""), journal_kind=j.get("kind"))


def from_assistant(state: Path) -> Iterator[dict]:
    for a in _jsonl(state / "assistant-audit.jsonl"):
        if not isinstance(a, dict) or a.get("what") in ASSISTANT_SKIP:
            continue
        t = _utc(a.get("utc"))
        if not t:
            continue
        what = str(a.get("what") or "")
        rest = {k: v for k, v in a.items() if k not in ("utc", "what")}
        who = "you (advisor chat)" if what == "user message" else "advisor"
        yield _entry(t, "assistant", what + (f" {rest.get('action') or rest.get('path') or ''}".rstrip()),
                     "advisor audit", who=who, details=rest)


def from_autofocus(state: Path) -> Iterator[dict]:
    try:
        runs = json.loads((state / "autofocus-history.json").read_text())
    except (OSError, ValueError):
        return
    for r in runs if isinstance(runs, list) else []:
        t = _utc(r.get("utc")) if isinstance(r, dict) else None
        if t:
            yield _entry(t, "focus", f"autofocus: best {r.get('position')} HFR {r.get('hfr')} ({r.get('filter') or '?'}"
                         f"{', ' + str(r['reason']) if r.get('reason') else ''})", "autofocus history",
                         who="autofocus", **{k: r.get(k) for k in ("position", "hfr", "fit_hfr", "stars", "filter",
                                                                   "temperature_c", "reason")})


def _files(data: Path) -> Iterator[Path]:
    seen: set[str] = set()   # the rig's folders are often links onto the USB stick: followed, each walked once
    for root, dirs, names in os.walk(data, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:
            dirs[:] = []
            continue
        seen.add(real)
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        from .squeeze import original_name  # noqa: PLC0415 - files may be kept compressed too
        for n in sorted(names):
            if original_name(n).lower().endswith((".fit", ".fits", ".ser")):
                yield Path(root) / n


def from_files(data: Path) -> Iterator[dict]:
    for p in _files(data):
        rel = str(p.relative_to(data))
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        from .squeeze import original_name  # noqa: PLC0415
        o = p.with_name(original_name(p.name))
        if o.suffix.lower() == ".ser":
            side = {}
            try:
                side = json.loads(o.with_name(o.name + ".json").read_text())
            except (OSError, ValueError):
                pass
            side = {k: v for k, v in side.items() if not str(k).upper().startswith("SITE")} if isinstance(side, dict) else {}
            t = _utc(side.get("DATE-OBS")) or mtime
            yield _entry(t, "file", f"recording: {p.name}", "file headers", who="the camera", file=rel,
                         header={k: side[k] for k in KEEP if k in side})
            continue
        try:
            h = fits.header(p)
        except Exception:  # noqa: BLE001 - a broken file is still a file of that day
            h = {}
        t = _utc(h.get("DATE-OBS")) or mtime
        yield _entry(t, "file", f"{h.get('IMAGETYP', 'frame')}: {p.name}", "file headers", who="the camera",
                     file=rel, header={k: h[k] for k in KEEP if k in h}, target=h.get("OBJECT", ""))


def from_reports(data: Path, state: Path) -> Iterator[dict]:
    for base in (data / "Reports", data / "Sun" / "SunLogs", data / "Moon" / "MoonLogs", state / "sunreports"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".html", ".json", ".md", ".txt", ".pdf"):
                try:
                    t = p.stat().st_mtime
                except OSError:
                    continue
                yield _entry(t, "note", f"report written: {p.name}", "reports", who="AstroCave",
                             report=str(p.relative_to(base.parent)))


def from_track(state: Path) -> Iterator[dict]:
    """[unix s, HA, Dec, Alt, Az, pier E/W, tracking, slewing, guide rate] -> one 'track' a minute."""
    for p in sorted(state.glob("mount-track-*.jsonl")):
        last = 0.0
        for r in _jsonl(p):
            if not isinstance(r, list) or len(r) < 8:
                continue
            try:
                t = float(r[0])
            except (TypeError, ValueError):
                continue
            if t - last < TRACK_EVERY_S:
                continue
            last = t
            pier = {"E": "PIER_EAST", "W": "PIER_WEST"}.get(str(r[5]), "")
            yield _entry(t, "track", "pointing", "mount track", who="AstroCave", ha=r[1], dec=r[2], alt=r[3],
                         az=r[4], pier=pier, tracking=bool(r[6]), slewing=bool(r[7]))


SOURCES: dict[str, Callable[[Path, Path], Iterator[dict]]] = {
    "journal": lambda d, s: from_journal(s),
    "advisor audit": lambda d, s: from_assistant(s),
    "autofocus history": lambda d, s: from_autofocus(s),
    "file headers": lambda d, s: from_files(d),
    "reports": from_reports,
    "mount track": lambda d, s: from_track(s),
}


# ------------------------------------------------------------------ writing
def first_live(log: ActivityLog) -> float | None:
    """The time of the first entry the live record wrote itself (not a back-fill)."""
    for p in sorted(log.root.glob("*/*/*.jsonl")):
        for e in _jsonl(p):
            if isinstance(e, dict) and "backfill" not in (e.get("details") or {}):
                return float(e.get("t") or 0) or None
    return None


def _strip_old(log: ActivityLog) -> int:
    n = 0
    for p in log.root.glob("*/*/*.jsonl"):
        keep, gone = [], 0
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(ln)
            except ValueError:
                keep.append(ln)
                continue
            if isinstance(e, dict) and "backfill" in (e.get("details") or {}):
                gone += 1
            else:
                keep.append(ln)
        if gone:
            n += gone
            if keep:
                p.write_text("\n".join(keep) + "\n", encoding="utf-8")
            else:
                p.unlink()
    return n


def status(log: ActivityLog) -> dict:
    try:
        return json.loads((log.root / MARK).read_text())
    except (OSError, ValueError):
        return {"done": False}


def run(log: ActivityLog, data_dir: Path, state_dir: Path, force: bool = False,
        clock: Callable[[], float] = time.time) -> dict:
    """Write the back-fill once. Returns what was written per source and per day."""
    mark = log.root / MARK
    if mark.exists() and not force:
        return {**status(log), "skipped": "already done (force to run again)"}
    removed = _strip_old(log) if force else 0
    cutoff = first_live(log) or clock()
    counts: dict[str, int] = {}
    per_day: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    for name, src in SOURCES.items():
        n = 0
        try:
            for e in src(Path(data_dir), Path(state_dir)):
                if e["t"] >= cutoff:
                    continue
                day = datetime.fromtimestamp(e["t"]).date().isoformat()
                per_day.setdefault(day, []).append(json.dumps(e, default=str))
                n += 1
        except Exception as exc:  # noqa: BLE001 - one bad source never stops the others
            errors[name] = str(exc)[:200]
        counts[name] = n
    for day, lines in per_day.items():
        p = log._file(datetime.fromisoformat(day).date())  # noqa: SLF001
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    out = {"done": True, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(clock())),
           "cutoff_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(cutoff)), "counts": counts,
           "days": len(per_day), "first_day": min(per_day) if per_day else None, "errors": errors,
           "removed_before": removed}
    log.root.mkdir(parents=True, exist_ok=True)
    mark.write_text(json.dumps(out, indent=1) + "\n")
    return out
