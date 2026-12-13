"""Transients survey: science nights for finding novae, supernovae and anything new.

The user's targets (galaxies rich in novae and supernovae, by default M 31, M 33, M 81, M 101, M 51, NGC 2403),
each with how often to look ("every N days"), how many frames, how long each. For a night, ``tonight`` gives out
the dark hours in blocks: at each moment the target that is most overdue AND up for its whole block (above the
minimum altitude and the horizon at the block's start, middle and end), once each; ties go to the one lower in the
sky (it sets first). The result is an ordinary plan the user looks at and loads: nothing moves the mount by itself.

When a plan finishes, ``record`` counts what it imaged: a survey target with MIN_LOOK_FRAMES frames or more has been
looked at (its "last look" moves on), and with ``auto_search`` on a search job is queued for it, so the processing
computer's report (what changed, what the catalogues know) is ready in the morning.

Live: each target is recorded, and its search queued, as soon as its block in the plan is done (not
when the whole plan ends), so the processing computer searches while the night goes on. When a search comes back
with an unidentified change on its newest night (not only on poor nights), it becomes a *candidate*: an alarm on
the page and a line in the Science panel, where the user dismisses it or asks for a re-shoot (the same target added
to the end of the plan: nothing moves the mount by itself). ``night`` gives the morning report.

The plan hook-up (the TESS follow-up): a re-shoot from "Worth a night?" is framed on the
candidate itself (not the field's middle, so it is never near an edge), with the suggested number of 60 s frames,
the survey's lowest altitude and the end of the dark hours. Every re-shoot of a candidate with an event date
arms a Verify: when the plan has taken its frames (its block done, SEARCH_DELAY_S later so the last frames reach the
archive), a verify job is queued by itself; the report drafts still wait for the user (nothing is sent).
Re-shot and verifying candidates stay on the list until kept or dismissed.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from acave_devices.errors import ConfigError

from . import astro
from .camera import safe_name
from .files import write_atomic

log = logging.getLogger(__name__)
ONE_NIGHT = "one night only: a second night decides it"

MIN_LOOK_FRAMES = 3       # fewer frames than this is not a look (the search needs 3 per night)
OVERHEAD_S = 120.0        # a target change: Go To, centring, guiding settling
STEP_MIN = 10             # when nothing is up, try again this much later
HORIZON_MARGIN_DEG = 2.0
MAX_TARGETS = 40
SEARCH_DELAY_S = 300.0    # a live search waits this long after the block: the last frames reach the archive first
MAX_CANDIDATES = 200
RESHOOT_FRAMES = 6
WORTH_EXPOSURE_S = 60.0   # "Worth a night?" counts 60 s frames
LISTED = ("new", "reshoot", "verifying")   # the candidate states the page lists
# no duplicate listings (otherwise a find shows once per search of the target). A find is the same candidate when it is on the same target within this of one already
# on the list, whichever search found it: a listed one is brought up to date, a dismissed or kept one stays as it is.
SAME_ARCSEC = 8.0
# the Moon (e.g. 3.6 deg away and 90 % lit) washes every frame out, and such a night must not become the search's
# reference: a target is not planned while the Moon above the horizon is closer than
# MOON_SEP_MIN_DEG + MOON_SEP_PER_LIT x its lit fraction (new Moon 10 deg, half 25 deg, full 40 deg)
MOON_SEP_MIN_DEG = 10.0
MOON_SEP_PER_LIT = 30.0
MOON_DOWN_DEG = -2.0      # a Moon below this altitude does not light the sky
TESS_MIN_SCORE = 0.8      # a TESS search's candidate joins the list from this vetting score (0-1) up
TESS_MAX = 5              # and at most this many per TESS search
SUGGESTED = [             # name, RA hours, Dec degrees (J2000): galaxies rich in novae and supernovae
    ("M 31", 0.712306, 41.26875), ("M 33", 1.564139, 30.660167), ("M 81", 9.925881, 69.065295),
    ("M 101", 14.053495, 54.348750), ("M 51", 13.497972, 47.195258), ("NGC 2403", 7.614260, 65.602556),
]


@dataclass
class SurveyTarget:
    name: str
    ra_hours: float
    dec_deg: float
    every_days: float = 3.0
    frames: int = 12
    exposure_s: float = 300.0
    enabled: bool = True
    last_look: float = 0.0      # unix time of the last finished look (0: never)
    looks: int = 0
    last_job: str = ""          # the last search job queued for it
    queued_for: str = ""        # the plan run (its start time) it was last searched for: never twice per run


@dataclass
class SurveySettings:
    min_alt_deg: float = 30.0
    filter: int | None = None   # wheel slot for the survey frames; None leaves the wheel (it must be clear or UV/IR)
    auto_search: bool = True    # a search job for every target a finished plan looked at
    # survey frames can drift only 3-5 px between frames, too little for the stack to drop a hot
    # pixel. Dither often and far enough on survey nights; the Moon check keeps targets out of its glare
    dither_every: int = 2       # frames
    dither_px: float = 12.0     # guide camera pixels
    moon_check: bool = True


def broadband_slot(names: list) -> int | None:
    """The wheel's broadband night filter: UV-IR / UVIR / L / Lum, first found; None: none of them."""
    norm = [str(n).lower().replace("-", "").replace("/", "").replace(" ", "") for n in names or []]
    for want in ("uvir", "l", "lum", "luminance"):
        if want in norm:
            return norm.index(want) + 1
    return None


class Survey:
    def __init__(self, state_dir: Path, site: Callable[[], tuple[float, float] | None],
                 horizon_alt: Callable[[float], float] | None = None, jobs=None, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(state_dir) / "survey.json"
        self.site, self.horizon_alt, self.jobs, self.clock = site, horizon_alt, jobs, clock
        # with no survey filter set, the wheel's broadband night filter (UV-IR...), never "leave the
        # wheel" (it may be on Raw: no IR cut, not the reference nights' filter); set by the app
        self.night_filter: Callable[[], int | None] = lambda: None
        self._lock = threading.Lock()
        self.settings = SurveySettings()
        self.targets: list[SurveyTarget] = []
        self.candidates: list[dict] = []
        self.on_candidate: Callable[[dict], None] | None = None   # the page alarm
        self.later: Callable[[float, Callable[[], None]], None] = \
            lambda s, fn: threading.Timer(s, fn).start()           # tests run it at once
        fresh = True
        try:
            raw = json.loads(self.path.read_text())
            fresh = False
            s = raw.get("settings") or {}
            self.settings = SurveySettings(**{k: v for k, v in s.items() if k in SurveySettings.__annotations__})
            self.targets = [SurveyTarget(**{k: v for k, v in t.items() if k in SurveyTarget.__annotations__})
                            for t in raw.get("targets") or []]
            self.candidates = [c for c in raw.get("candidates") or [] if isinstance(c, dict)]
        except (OSError, ValueError, TypeError, AttributeError):
            if self.path.exists():
                bad = self.path.with_name(f"survey.bad-{int(self.clock())}.json")
                try:
                    self.path.replace(bad)
                    log.warning("survey: unreadable %s kept as %s", self.path.name, bad.name)
                except OSError:
                    pass
        if fresh:   # first start: the suggested galaxies, switched off until the user turns them on
            self.targets = [SurveyTarget(n, ra, dec, enabled=False) for n, ra, dec in SUGGESTED]

    def _save(self) -> None:
        write_atomic(self.path, json.dumps({"settings": asdict(self.settings),
                                            "targets": [asdict(t) for t in self.targets],
                                            "candidates": self.candidates[-MAX_CANDIDATES:]}, indent=1))

    # ------------------------------------------------------------------ the list
    def status(self) -> dict:
        now = self.clock()
        with self._lock:
            out = []
            for t in self.targets:
                d = asdict(t)
                d["due_in_days"] = round(self._due_in(t, now), 1) if t.last_look else 0.0
                out.append(d)
            return {"settings": asdict(self.settings), "targets": out, "suggested": [n for n, _, _ in SUGGESTED],
                    "candidates": [c for c in self.candidates if c.get("state") in LISTED]}

    @staticmethod
    def _due_in(t: SurveyTarget, now: float) -> float:
        return t.every_days - (now - t.last_look) / 86400.0

    def _get(self, name: str) -> SurveyTarget:
        for t in self.targets:
            if t.name == name:
                return t
        raise KeyError(name)

    def ensure(self, name: str, ra_hours, dec_deg) -> bool:
        """An object flagged Transient or Both joins the survey list when it is imaged (the list
        grows over time). True when it was added now; False when it is already listed, has no position, or the list
        is full."""
        with self._lock:
            if any(t.name == name for t in self.targets):
                return False
            if ra_hours is None or dec_deg is None or len(self.targets) >= MAX_TARGETS:
                if ra_hours is not None:
                    log.warning("survey: %s not added: the list is full (%d)", name, MAX_TARGETS)
                return False
            self.targets.append(SurveyTarget(name, float(ra_hours) % 24.0, float(dec_deg)))
            self._save()
        log.info("survey: %s added (flagged for the transient search)", name)
        return True

    def put(self, body: dict) -> dict:
        """Add or change a target: {"name", "ra_hours", "dec_deg", "every_days", "frames", "exposure_s", "enabled"}."""
        name = safe_name(str(body.get("name") or ""))
        if not name:
            raise ConfigError("a survey target needs a name (it is the frames' name too)")
        def num(k, lo, hi, cast=float):
            v = body.get(k)
            if v in (None, ""):
                return None
            try:
                x = cast(v)
            except (TypeError, ValueError):
                raise ConfigError(f"{k} must be a number") from None
            if not lo <= x <= hi:
                raise ConfigError(f"{k} {lo}-{hi}")
            return x
        ra, dec = num("ra_hours", 0, 24), num("dec_deg", -90, 90)
        every, nf, exp = num("every_days", 0.5, 365), num("frames", MIN_LOOK_FRAMES, 500, int), num("exposure_s", 1, 3600)
        with self._lock:
            try:
                t = self._get(name)
            except KeyError:
                if ra is None or dec is None:
                    raise ConfigError(f"{name}: give its position (RA hours, Dec degrees)") from None
                if len(self.targets) >= MAX_TARGETS:
                    raise ConfigError(f"at most {MAX_TARGETS} survey targets")
                t = SurveyTarget(name, ra, dec)
                self.targets.append(t)
            if ra is not None and dec is not None:
                t.ra_hours, t.dec_deg = ra, dec
            if every is not None:
                t.every_days = every
            if nf is not None:
                t.frames = nf
            if exp is not None:
                t.exposure_s = exp
            if "enabled" in body:
                t.enabled = bool(body["enabled"])
            self._save()
            return asdict(t)

    def remove(self, name: str) -> None:
        with self._lock:
            self.targets.remove(self._get(name))
            self._save()

    def update_settings(self, body: dict) -> dict:
        with self._lock:
            s = self.settings
            if "min_alt_deg" in body:
                v = float(body["min_alt_deg"])
                if not 10 <= v <= 80:
                    raise ConfigError("minimum altitude 10-80 degrees")
                s.min_alt_deg = v
            if "filter" in body:
                f = body["filter"]
                if f in (None, ""):
                    s.filter = None
                else:
                    f = int(f)
                    if not 1 <= f <= 20:
                        raise ConfigError("filter slot 1-20, or none to leave the wheel")
                    s.filter = f
            if "auto_search" in body:
                s.auto_search = bool(body["auto_search"])
            if "dither_every" in body:
                v = int(body["dither_every"])
                if not 0 <= v <= 50:
                    raise ConfigError("dither every 0-50 frames (0: never)")
                s.dither_every = v
            if "dither_px" in body:
                v = float(body["dither_px"])
                if not 1 <= v <= 50:
                    raise ConfigError("dither 1-50 px")
                s.dither_px = v
            if "moon_check" in body:
                s.moon_check = bool(body["moon_check"])
            self._save()
            return asdict(s)

    # ------------------------------------------------------------------ a night
    def _alt(self, t: SurveyTarget, when: datetime, lat: float, lon: float) -> float | None:
        alt, az = astro.altaz_j2000(t.ra_hours, t.dec_deg, when, lat, lon)
        floor = self.settings.min_alt_deg
        if self.horizon_alt is not None:
            floor = max(floor, self.horizon_alt(az) + HORIZON_MARGIN_DEG)
        return alt if alt >= floor else None

    @staticmethod
    def moon_near(t: SurveyTarget, when: datetime, lat: float, lon: float) -> str:
        """Why the Moon spoils ``t`` at ``when`` ("" when it does not): up, and closer than its lit fraction allows."""
        m = astro.moon(when)
        malt, _ = astro.altaz_j2000(m["ra"], m["dec"], when, lat, lon)
        if malt < MOON_DOWN_DEG:
            return ""
        sep = astro.separation_deg(t.ra_hours, t.dec_deg, m["ra"], m["dec"])
        need = MOON_SEP_MIN_DEG + MOON_SEP_PER_LIT * m["illumination"]
        if sep >= need:
            return ""
        return f"the Moon {sep:.0f}° away and {m['illumination']:.0%} lit (needs {need:.0f}°)"

    def tonight(self, start: datetime, end: datetime) -> dict:
        """The night from ``start`` to ``end`` (UTC) given out to the due targets: a plan, the schedule, and why each
        other target is not in it."""
        site = self.site()
        if site is None:
            raise ConfigError("the site's position is not known")
        lat, lon = site
        if end <= start:
            raise ConfigError("the night has no time left")
        now = self.clock()
        with self._lock:
            targets = [SurveyTarget(**asdict(t)) for t in self.targets]
            filt = self.settings.filter if self.settings.filter is not None else self.night_filter()
            st = SurveySettings(**asdict(self.settings))
        skipped, due = [], []
        for t in targets:
            if not t.enabled:
                skipped.append({"name": t.name, "why": "switched off"}); continue
            din = self._due_in(t, now) if t.last_look else -1e9
            if din > 0.5:
                skipped.append({"name": t.name, "why": f"looked at {(now - t.last_look) / 86400:.1f} days ago; due in {din:.1f} days"})
                continue
            due.append((t, din))
        sched, placed = [], set()
        mooned: dict[str, str] = {}
        tt = start
        while tt < end and len(placed) < len(due):
            best = None
            for t, din in due:
                if t.name in placed:
                    continue
                block = timedelta(seconds=t.frames * t.exposure_s + OVERHEAD_S)
                t2 = tt + block
                if t2 > end:
                    continue
                alts = [self._alt(t, x, lat, lon) for x in (tt, tt + block / 2, t2)]
                if any(a is None for a in alts):
                    continue
                if st.moon_check:
                    near = next((w for w in (self.moon_near(t, x, lat, lon) for x in (tt, tt + block / 2, t2)) if w), "")
                    if near:
                        mooned[t.name] = near
                        continue
                overdue = 1e9 if not t.last_look else -din / max(t.every_days, 0.5)
                key = (round(overdue, 2), -alts[1])   # most overdue first, then the lowest (it sets first)
                if best is None or key > best[0]:
                    best = (key, t, t2, alts[1])
            if best is None:
                tt += timedelta(minutes=STEP_MIN)
                continue
            _, t, t2, alt_mid = best
            placed.add(t.name)
            sched.append({"name": t.name, "start_utc": tt.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_utc": t2.strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "alt_deg": round(alt_mid, 1), "frames": t.frames, "exposure_s": t.exposure_s,
                          "last_look_days": round((now - t.last_look) / 86400, 1) if t.last_look else None})
            tt = t2
        for t, _ in due:
            if t.name not in placed and t.name in mooned:
                skipped.append({"name": t.name, "why": f"too near the Moon whenever it is up: {mooned[t.name]}"})
            elif t.name not in placed:
                skipped.append({"name": t.name, "why": f"not up above {self.settings.min_alt_deg:g}° and the horizon for "
                                                       f"{t.frames} x {t.exposure_s:g} s tonight, or no time left"})
        by = {t.name: t for t, _ in due}
        plan_targets = [{"name": s["name"], "ra_hours": by[s["name"]].ra_hours, "dec_deg": by[s["name"]].dec_deg,
                         "center": True, "min_alt_deg": self.settings.min_alt_deg, "end_utc": s["end_utc"],
                         "rows": [{"kind": "light", "filter": filt, "exposure_s": by[s["name"]].exposure_s,
                                   "count": by[s["name"]].frames, "binning": 1}]} for s in sched]
        return {"plan": {"name": "Transients survey", "targets": plan_targets,
                         "options": {"guide": True, "dither_every": st.dither_every, "dither_px": st.dither_px,
                                     "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ")}},
                "schedule": sched, "skipped": skipped,
                "hours": round(sum(s["frames"] * s["exposure_s"] for s in sched) / 3600, 2),
                "filter": filt,
                "note": "" if sched else "no survey target is due and up tonight"}

    # ------------------------------------------------------------------ after a plan
    def record(self, imaged: dict, live: bool = False) -> list[dict]:
        """Frames of a plan run ({target name: {"frames": n, "since_utc": run start}}): each survey target with
        MIN_LOOK_FRAMES or more was looked at; with auto_search a search job is queued for it, once per run (live:
        as its block ends, SEARCH_DELAY_S later; else at the plan's end). The jobs queued now."""
        looked = []
        now = self.clock()
        with self._lock:
            for t in self.targets:
                info = imaged.get(t.name)
                run = str((info or {}).get("since_utc") or "")
                if info and int(info.get("frames") or 0) >= MIN_LOOK_FRAMES and not (run and t.queued_for == run):
                    t.last_look, t.looks, t.queued_for = now, t.looks + 1, run
                    looked.append(t)
            if looked:
                self._save()
            auto = self.settings.auto_search
        if not (auto and self.jobs is not None and looked):
            return []
        if live:
            for t in looked:
                self.later(SEARCH_DELAY_S, lambda t=t: self._queue([t]))
            return []
        return self._queue(looked)

    def _queue(self, looked: list) -> list[dict]:
        queued = []
        for t in looked:
            try:
                j = self.jobs.create("search", t.name, t.name)
            except Exception as exc:  # noqa: BLE001 - one bad job must not lose the others
                log.warning("survey: no search job for %s: %s", t.name, exc)
                continue
            queued.append(j)
            log.info("survey: search queued for %s", t.name)
            with self._lock:
                t.last_job = j["id"]
                self._save()
        return queued

    # ------------------------------------------------------------------ candidates
    def _same(self, target: str, ra: float, dec: float, among: list[dict] | None = None) -> dict | None:
        """The candidate already on the list (or in ``among``) for this target within SAME_ARCSEC, newest first."""
        for c in reversed(self.candidates if among is None else among):
            if c.get("target") != target:
                continue
            try:
                d = math.hypot((float(c["ra"]) - ra) * math.cos(math.radians(dec)), float(c["dec"]) - dec) * 3600.0
            except (KeyError, TypeError, ValueError):
                continue
            if d <= SAME_ARCSEC:
                return c
        return None

    def review(self, job: dict, result: dict) -> list[dict]:
        """A finished search: its unidentified changes on the newest searched night become candidates.

        A finished TESS search: its best-ranked candidates with no catalogue match (score at least
        TESS_MIN_SCORE, at most TESS_MAX per job) join the same list, marked TESS; they are past events, so no alarm.
        """
        if job.get("kind") == "tess":
            return self._review_tess(job, result)
        if job.get("kind") != "search":
            return []
        nights = [n for n, v in (result.get("nights") or {}).items() if isinstance(v, dict) and v.get("searched", True)]
        newest = max(nights) if nights else ""
        new, updated = [], False
        with self._lock:
            have = {(c["job"], round(c["ra"], 5), round(c["dec"], 5)) for c in self.candidates}
            for src in result.get("sources") or []:
                if src.get("identified") is not False or src.get("poor_only") or src.get("dismissed") \
                        or newest not in (src.get("nights") or []):
                    continue
                key = (job.get("id", ""), round(float(src["ra"]), 5), round(float(src["dec"]), 5))
                if key in have:
                    continue
                target = job.get("frames_target") or job.get("object") or ""
                kinds = sorted({sp.get("kind", "") for sp in src.get("spots") or [] if sp.get("night") == newest})
                n_seen = len(src.get("nights") or [])
                # a change on one night only is listed (a new transient starts on one night) but
                # flagged: the target's next search decides it (seen again: the flag goes; not: "not confirmed")
                seen = {"job": key[0], "night": newest, "kinds": kinds, "sigma": src.get("max_sigma"),
                        "rank": src.get("rank"), "nights_seen": n_seen,
                        "flags": (src.get("flags") or []) + ([ONE_NIGHT] if n_seen < 2 else [])}
                if self._same(target, key[1], key[2], new) is not None:
                    continue   # twice in one search
                old = self._same(target, key[1], key[2])
                if old is not None:
                    if old.get("state") in LISTED:   # seen again: the listed candidate shows the newest search
                        old.update(seen); old["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
                        updated = True
                    continue   # dismissed or kept: the user's decision stands
                c = {"id": f"{key[0]}-{len(self.candidates) + len(new)}", "target": target, "ra": key[1],
                     "dec": key[2], **seen, "state": "new",
                     "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))}
                new.append(c)
            updated = self._recheck(job, result, nights) or updated
            if new or updated:
                self.candidates = (self.candidates + new)[-MAX_CANDIDATES:]
                self._save()
        # one alarm per search (the best candidate, and how many more), not one per candidate
        for c in new[:1]:
            if self.on_candidate is not None:
                try:
                    self.on_candidate({**c, "also": len(new) - 1})
                except Exception:  # noqa: BLE001 - the alarm is a courtesy
                    log.exception("survey: candidate alarm failed")
        return new

    def _recheck(self, job: dict, result: dict, nights: list) -> bool:
        """Spots that later searches (on the processing computer) found false must leave the list: a newer search of the same target that searched a "new" candidate's night again decides it.
        Not found again there, or dismissed on the processing computer: off the list ("not confirmed" / "dismissed"), with a note of
        the search that decided it. Found again as a known object: kept, flagged with its name. Re-shoot and verifying
        candidates, and TESS ones, are left alone (the user's step is in hand). Under the lock; True when changed."""
        target = job.get("frames_target") or job.get("object") or ""
        jid, changed = job.get("id", ""), False
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))
        for c in self.candidates:
            if c.get("target") != target or c.get("state") != "new" or c.get("source") == "tess" \
                    or c.get("job") == jid or c.get("night") not in nights:
                continue
            match = None
            for src in result.get("sources") or []:
                if c["night"] not in (src.get("nights") or []):
                    continue
                try:
                    d = math.hypot((float(src["ra"]) - c["ra"]) * math.cos(math.radians(c["dec"])),
                                   float(src["dec"]) - c["dec"]) * 3600.0
                except (KeyError, TypeError, ValueError):
                    continue
                if d <= SAME_ARCSEC:
                    match = src
                    break
            if match is None:
                c.update(state="not confirmed", rechecked={"job": jid, "utc": now,
                                                           "why": f"search {jid} looked at {c['night']} again: nothing there"})
                changed = True
            elif match.get("dismissed"):
                c.update(state="dismissed", rechecked={"job": jid, "utc": now, "why": "dismissed on the processing computer"})
                changed = True
            elif match.get("identified") is True:
                name = ((match.get("known") or [{}])[0] or {}).get("name", "")
                flag = f"known: {name}" if name else "known object"
                if flag not in (c.get("flags") or []):
                    c["flags"] = [*(c.get("flags") or []), flag]
                    changed = True
        if changed:
            log.info("survey: %s re-checked by search %s", target, jid)
        return changed

    def _review_tess(self, job: dict, result: dict) -> list[dict]:
        new = []
        with self._lock:
            if any(c.get("job") == job.get("id") for c in self.candidates):
                return []   # this search's candidates are in already (a finish heard twice)
            for r in result.get("candidates") or []:
                try:
                    ra, dec, score = float(r["ra"]), float(r["dec"]), float(r.get("real_score") or 0.0)
                except (KeyError, TypeError, ValueError):
                    continue
                if not str(r.get("status") or "").startswith("UNKNOWN") or score < TESS_MIN_SCORE:
                    continue
                key = (job.get("id", ""), round(ra, 5), round(dec, 5))
                tgt = job.get("frames_target") or job.get("object") or ""
                if self._same(tgt, ra, dec, new) is not None or self._same(tgt, ra, dec) is not None:
                    continue   # listed once, whichever TESS search found it; dismissed stays dismissed
                mjd = r.get("mjd_peak")
                peak = "" if mjd in (None, "") else (datetime(1858, 11, 17, tzinfo=timezone.utc)
                                                     + timedelta(days=float(mjd))).strftime("%Y-%m-%d")
                flags = [f"TESS sector {r.get('sector')}", f"score {score:.2f}"]
                if r.get("peak_tmag_diff") not in (None, ""):
                    flags.append(f"peak ≈ T {float(r['peak_tmag_diff']):.1f}")
                flags.append(str(r.get("status")))
                c = {"id": f"{key[0]}-{len(self.candidates) + len(new)}", "job": key[0], "source": "tess",
                     "target": job.get("frames_target") or job.get("object") or "", "ra": key[1], "dec": key[2],
                     "night": peak, "kinds": [f"TESS: {r.get('class_guess') or 'brightening'}"],
                     "sigma": None if r.get("peak_sigma_ap") in (None, "") else round(float(r["peak_sigma_ap"]), 1),
                     "rank": len(new) + 1, "nights_seen": 1, "flags": flags, "state": "new",
                     "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))}
                new.append(c)
                if len(new) >= TESS_MAX:
                    break
            if new:
                self.candidates = (self.candidates + new)[-MAX_CANDIDATES:]
                self._save()
        return new

    def candidate(self, cid: str, action: str, worth: dict | None = None, end_utc: str = "") -> dict:
        """dismiss | keep (looked at, worth following) | reshoot (returns the plan target to add). ``worth``: a
        "Worth a night?" verdict of observe: the re-shoot is framed on the candidate with its suggested frames
        (60 s), ending at ``end_utc`` (the end of the dark hours)."""
        with self._lock:
            c = next((c for c in self.candidates if c["id"] == cid), None)
            if c is None:
                raise ConfigError("no such candidate")
            if action not in ("dismiss", "keep", "reshoot"):
                raise ConfigError("action is dismiss, keep or reshoot")
            if worth is not None and (worth.get("verdict") != "observe" or not worth.get("frames")):
                raise ConfigError(f"not worth a night now: {worth.get('text') or worth.get('verdict')}")
            c["state"] = {"dismiss": "dismissed", "keep": "kept", "reshoot": "reshoot"}[action]
            if action == "reshoot" and c.get("night"):
                c["verify_after"] = {"since": c["night"], "run": "", "job": "",
                                     "armed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.clock()))}
            self._save()
            out = dict(c)
            if action == "reshoot":
                filt = self.settings.filter if self.settings.filter is not None else self.night_filter()
                if worth is not None:   # framed on the candidate, the suggested frames
                    out["plan_target"] = {"name": c["target"], "ra_hours": float(c["ra"]) / 15.0,
                                          "dec_deg": float(c["dec"]), "center": True,
                                          "min_alt_deg": self.settings.min_alt_deg, "end_utc": end_utc,
                                          "rows": [{"kind": "light", "filter": filt, "exposure_s": WORTH_EXPOSURE_S,
                                                    "count": int(worth["frames"]), "binning": 1}]}
                else:
                    t = next((t for t in self.targets if t.name == c["target"]), None)
                    exp = t.exposure_s if t else 300.0
                    ra = t.ra_hours if t else c["ra"] / 15.0
                    dec = t.dec_deg if t else c["dec"]
                    out["plan_target"] = {"name": c["target"], "ra_hours": ra, "dec_deg": dec, "center": True,
                                          "min_alt_deg": self.settings.min_alt_deg,
                                          "rows": [{"kind": "light", "filter": filt, "exposure_s": exp,
                                                    "count": RESHOOT_FRAMES, "binning": 1}]}
        return out

    def reshot(self, imaged: dict) -> list[str]:
        """A plan block done ({target name: {"frames", "since_utc"}}): every re-shot candidate of that target with
        an armed Verify gets its verify job, SEARCH_DELAY_S later (the frames reach the archive first), once per
        run. The candidate ids armed now."""
        armed = []
        with self._lock:
            for c in self.candidates:
                v = c.get("verify_after")
                info = imaged.get(c.get("target", ""))
                if not v or v.get("job") or c.get("state") != "reshoot" or not info or not int(info.get("frames") or 0):
                    continue
                run = str(info.get("since_utc") or "")
                if run and v.get("run") == run:
                    continue
                v["run"] = run
                armed.append(c["id"])
            if armed:
                self._save()
        if self.jobs is not None:
            for cid in armed:
                self.later(SEARCH_DELAY_S, lambda cid=cid: self._verify(cid))
        return armed

    def _verify(self, cid: str) -> dict | None:
        with self._lock:
            c = next((c for c in self.candidates if c["id"] == cid), None)
            if c is None or c.get("state") != "reshoot":
                return None   # dismissed or kept meanwhile
            name = f"{c['target']} {float(c['ra']):.4f}{float(c['dec']):+.4f}"
            target, ra, dec, since = c["target"], c["ra"], c["dec"], c["verify_after"]["since"]
        try:
            j = self.jobs.create("verify", target, name, ra, dec, since=since)
        except Exception as exc:  # noqa: BLE001 - the user can still press Verify
            log.warning("survey: no verify job for %s: %s", name, exc)
            return None
        with self._lock:
            c["verify_after"]["job"] = j["id"]
            c["state"] = "verifying"
            self._save()
        log.info("survey: verify queued for %s after its re-shoot", name)
        return j

    def night(self, since: float, jobs: list[dict]) -> dict:
        """The morning report: targets looked at since ``since`` (unix), their searches, the candidates."""
        with self._lock:
            looked = [{"name": t.name, "looks": t.looks, "last_look_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(t.last_look)),
                       "job": t.last_job} for t in self.targets if t.last_look >= since]
            cands = [c for c in self.candidates if c.get("utc", "") >= time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since))]
        by = {j["id"]: j for j in jobs}
        for l in looked:
            j = by.get(l["job"]) or {}
            l["search"] = {"state": j.get("state"), "summary": j.get("summary"), "error": j.get("error")}
        return {"since_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(since)), "looked": looked,
                "candidates": cands}
