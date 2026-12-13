"""Transients jobs: the rig asks, the processing computer measures, the report comes back here.

The Transients feature's AstroCave side. The heavy work (stacking every night, plate solving, PSF photometry) needs
numpy/OpenCV/SciPy/Siril and runs on the processing computer (acave_transients, its service claims jobs here); the rig keeps the queue,
shows progress, and stores each finished report (report.html + result.json) for the page.

Job kinds:
  follow   a known object (a nova, a variable, a supernova) through every night of a target in the archive:
           its light curve with every check, and an AAVSO file of the nights that pass. Nothing is submitted:
           the user reads the report and uploads the file in WebObs.
  search   every night of a target in the archive against its deepest: anything that changed (the blink search)
  tess     a field in TESS's full-frame images (acave_tess on the processing computer): every brightening
           in the newest sectors, ranked by the vetting model, looked up in the catalogues; the report has a plot of
           each of the best. Only a processing computer that says it can (claim with "kinds") gets these.

Same claim rules as the PixInsight hand-off (processing.py): one holder per claim (token), a claim that goes quiet
for STALE_S goes back to the queue, records that cannot be read are kept aside, never overwritten.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from acave_devices.errors import ConfigError

log = logging.getLogger(__name__)

KINDS = ("follow", "search", "tess", "archive", "verify", "whynot", "path", "pathcheck", "trackstack", "blindmove")   # follow a known object; search a target's nights; search a field in
# TESS; look for a position in every picture already taken (the TESS follow-up, step 1); verify a
# candidate in new frames against the nights before, with the look-ups and the report drafts (step 4)
OLD_WORKER_KINDS = ("follow", "search")   # a transients service from before 0.13.249 does not say what it can run
MAX_TESS_SECTORS = 30
STALE_S = 3 * 3600
KEEP_DONE = 100
MAX_REPORT_BYTES = 40 * 1024 * 1024
SAFE_ID = re.compile(r"^[0-9a-f]{12}$")


@dataclass
class Job:
    id: str
    kind: str
    frames_target: str           # the target's name in the frame files ("M 31")
    object: str                  # what to follow ("Nova M31 2025-10a")
    ra_deg: float | None = None  # None: the processing computer looks the name up (VSX)
    dec_deg: float | None = None
    expect_mag: float = 15.0
    sectors: int = 2             # tess: the newest N sectors (0: every sector)
    since: str = ""              # verify: the event's date (YYYY-MM-DD): nights from it on are compared with those before
    # path / pathcheck: an unknown mover's measured motion {"jd", "ra_deg", "dec_deg", "dra_arcsec_min",
    # "ddec_arcsec_min"}; empty for a known minor planet (its orbit is on the processing computer)
    motion: dict = field(default_factory=dict)
    created: float = 0.0
    state: str = "queued"
    worker: str = ""
    token: str = ""
    claimed: float = 0.0
    heard: float = 0.0
    step: str = ""
    progress: float = 0.0
    log: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)   # from the result: nights, reportable, detections, warnings
    error: str = ""
    finished: float = 0.0


class TransientJobs:
    def __init__(self, state_dir: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = Path(state_dir) / "transients.json"
        self.reports = Path(state_dir) / "transients"
        self.clock = clock
        self._lock = threading.Lock()
        self.jobs: list[Job] = []
        self.on_done: Callable[[dict, dict], None] | None = None   # (job, result) once a job finishes (candidates)
        try:
            raw = self.path.read_text()
        except OSError:
            raw = ""
        if raw:
            try:
                self.jobs = [Job(**{k: v for k, v in j.items() if k in Job.__annotations__}) for j in json.loads(raw)["jobs"]]
            except (ValueError, TypeError, KeyError, AttributeError):
                self.jobs = []
                self.path.replace(self.path.with_name(f"transients.bad-{int(time.time())}.json"))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"jobs": [asdict(j) for j in self.jobs]}, indent=1))
        tmp.replace(self.path)

    def job(self, jid: str) -> dict | None:
        """One job as a dict (None when there is no such job)."""
        with self._lock:
            try:
                return asdict(self._get(jid))
            except Exception:  # noqa: BLE001
                return None

    def _get(self, jid: str) -> Job:
        for j in self.jobs:
            if j.id == jid:
                return j
        raise KeyError(jid)

    def _requeue_stale(self) -> None:
        now = self.clock()
        for j in self.jobs:
            if j.state in ("claimed", "running") and now - (j.heard or j.claimed) > STALE_S:
                j.log.append(f"no word from {j.worker or 'the processing computer'} for {STALE_S // 3600} h: back in the queue")
                j.state, j.worker, j.token, j.step, j.progress = "queued", "", "", "", 0.0

    # ------------------------------------------------------------------ the page
    def status(self) -> dict:
        with self._lock:
            self._requeue_stale()
            out = []
            for j in reversed(self.jobs):
                d = asdict(j)
                d.pop("token", None)
                d["has_report"] = (self.reports / j.id / "report.html").exists()
                d["has_blink"] = (self.reports / j.id / "blink.html").exists()
                out.append(d)
            return {"jobs": out, "kinds": list(KINDS)}

    def create(self, kind: str, frames_target: str, obj: str, ra_deg=None, dec_deg=None, expect_mag=None,
               sectors=None, since=None, motion=None) -> dict:
        kind = str(kind or "follow")
        if kind not in KINDS:
            raise ConfigError(f"kind must be one of {', '.join(KINDS)}")
        frames_target, obj = str(frames_target or "").strip()[:80], str(obj or "").strip()[:80]
        if kind in ("search", "tess"):
            obj = obj or frames_target
        since = str(since or "").strip()[:10]
        if kind == "whynot":   # a saved point checked against what the search did (whynot.py)
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
                raise ConfigError("a why-not-caught check needs the point's night (YYYY-MM-DD)")
            if ra_deg in (None, "") or dec_deg in (None, ""):
                raise ConfigError("a why-not-caught check needs the position (RA and Dec, degrees)")
        mo: dict = {}
        if kind in ("path", "pathcheck") and motion:
            try:
                mo = {k: float(motion[k]) for k in ("jd", "ra_deg", "dec_deg", "dra_arcsec_min", "ddec_arcsec_min")}
            except (KeyError, TypeError, ValueError):
                raise ConfigError("a mover's motion needs jd, ra_deg, dec_deg, dra_arcsec_min, ddec_arcsec_min") from None
            if not (0 <= mo["ra_deg"] < 360 and -90 <= mo["dec_deg"] <= 90 and abs(mo["dra_arcsec_min"]) < 600
                    and abs(mo["ddec_arcsec_min"]) < 600):
                raise ConfigError("a mover's motion is out of range")
            # every measured position, so the path is fitted (rate + acceleration) not drawn
            # straight from two; the time between two positions the motion came from ("baseline_days")
            pos = motion.get("positions") or []
            if pos:
                try:
                    mo["positions"] = [{"jd": float(p["jd"]), "ra_deg": float(p["ra_deg"]) % 360.0,
                                        "dec_deg": float(p["dec_deg"])} for p in pos[:50]]
                except (KeyError, TypeError, ValueError):
                    raise ConfigError("a mover's positions need jd, ra_deg, dec_deg each") from None
                if any(not -90 <= p["dec_deg"] <= 90 for p in mo["positions"]):
                    raise ConfigError("a mover's position is out of range")
            if motion.get("baseline_days") not in (None, ""):
                try:
                    mo["baseline_days"] = min(max(float(motion["baseline_days"]), 1e-3), 60.0)
                except (TypeError, ValueError):
                    raise ConfigError("baseline_days must be a number") from None
        if kind in ("trackstack", "blindmove") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
            raise ConfigError("track stacks and the movers search need the night (YYYY-MM-DD)")
        if kind == "pathcheck" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
            raise ConfigError("a path check needs the follow-up night (YYYY-MM-DD)")
        if kind == "verify":
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", since):
                raise ConfigError("a verify job needs the event's date (YYYY-MM-DD): nights from it on are the new ones")
            if ra_deg in (None, "") or dec_deg in (None, ""):
                raise ConfigError("a verify job needs the position (RA and Dec, degrees)")
        if kind == "archive":   # no frames named: every folder whose field holds the position
            frames_target, obj = "your pictures", obj or frames_target
            if ra_deg in (None, "") or dec_deg in (None, ""):
                raise ConfigError("an archive check needs the position (RA and Dec, degrees)")
        if kind == "tess" and not frames_target:
            raise ConfigError("a TESS search needs the field's name (e.g. M 31; with RA and Dec for any other spot)")
        if not frames_target or not obj:
            raise ConfigError("a job needs the target's frames (e.g. M 31) and the object to follow")
        def num(v, lo, hi, what):
            if v in (None, ""):
                return None
            try:
                x = float(v)
            except (TypeError, ValueError):
                raise ConfigError(f"{what} must be a number") from None
            if not lo <= x <= hi:
                raise ConfigError(f"{what} {lo}-{hi}")
            return x
        ra, dec = num(ra_deg, 0, 360, "RA (degrees)"), num(dec_deg, -90, 90, "Dec (degrees)")
        if (ra is None) != (dec is None):
            raise ConfigError("give both RA and Dec, or neither (the name is then looked up)")
        em = num(expect_mag, -2, 25, "expected magnitude")
        ns = num(sectors, 0, MAX_TESS_SECTORS, "sectors")
        ns = 2 if ns is None else int(ns)
        with self._lock:
            for j in self.jobs:
                if j.state == "queued" and (j.kind, j.frames_target, j.object) == (kind, frames_target, obj):
                    return asdict(j)
            j = Job(id=secrets.token_hex(6), kind=kind, frames_target=frames_target, object=obj, ra_deg=ra,
                    dec_deg=dec, expect_mag=15.0 if em is None else em, sectors=ns, since=since, motion=mo,
                    created=self.clock())
            j.log.append(f"queued: stack {frames_target}'s known asteroids along their orbits ({since})" if kind == "trackstack"
                         else f"queued: search {frames_target} ({since}) for anything moving" if kind == "blindmove"
                         else f"queued: predict {obj}'s path for the coming nights" if kind == "path"
                         else f"queued: look for {obj} along its predicted path in {frames_target} ({since})" if kind == "pathcheck"
                         else f"queued: verify {obj} in the nights of {frames_target} from {since} on" if kind == "verify"
                         else f"queued: look for {obj} in every picture already taken" if kind == "archive"
                         else f"queued: follow {obj} through every night of {frames_target}" if kind == "follow"
                         else f"queued: search every night of {frames_target} for anything that changed" if kind == "search"
                         else f"queued: search {'every TESS sector' if ns == 0 else f'the newest {ns} TESS sector(s)'} "
                              f"of {frames_target} for anything that brightened")
            self.jobs.append(j)
            done = [x for x in self.jobs if x.state in ("done", "failed", "cancelled")]
            for x in done[:max(0, len(done) - KEEP_DONE)]:
                self.jobs.remove(x)
            self._save()
            return asdict(j)

    def cancel(self, jid: str) -> dict:
        with self._lock:
            j = self._get(jid)
            if j.state in ("done", "failed", "cancelled"):
                raise ConfigError(f"the job is {j.state} already")
            j.state, j.finished = "cancelled", self.clock()
            j.log.append("cancelled from the page")
            self._save()
            return asdict(j)

    def report_path(self, jid: str, name: str) -> Path | None:
        if not SAFE_ID.match(jid) or name not in ("report.html", "result.json", "aavso.txt", "blink.html"):
            return None
        p = self.reports / jid / name
        return p if p.exists() else None

    # ------------------------------------------------------------------ the processing computer
    def hidden_nights(self, target: str) -> list[str]:
        """The nights of ``target`` the user hid on the blink page (hidden-nights.json, kept by app.py)."""
        try:
            d = json.loads((self.path.parent / "hidden-nights.json").read_text())
            v = d.get(target) if isinstance(d, dict) else None
            return sorted(str(x) for x in v) if isinstance(v, list) else []
        except (OSError, ValueError):
            return []

    def reference_night(self, target: str) -> str:
        """The reference night the user chose for ``target`` on the blink page ("" = the search picks)."""
        try:
            d = json.loads((self.path.parent / "reference-nights.json").read_text())
            v = d.get(target) if isinstance(d, dict) else None
            return str(v) if isinstance(v, str) else ""
        except (OSError, ValueError):
            return ""

    def dismissed_points(self, target: str) -> list[list[float]]:
        """The points of ``target`` the user dismissed on the blink page ([ra, dec] each)."""
        try:
            d = json.loads((self.path.parent / "dismissed-finds.json").read_text())
            v = d.get(target) if isinstance(d, dict) else None
            return [[float(p["ra"]), float(p["dec"])] for p in v] if isinstance(v, list) else []
        except (OSError, ValueError, TypeError, KeyError):
            return []

    def claim(self, worker: str, kinds=None) -> dict | None:
        """The oldest queued job this worker can run (``kinds``: what it says it can; none said: follow, search)."""
        worker = str(worker or "mac")[:40]
        can = {str(k) for k in kinds} if isinstance(kinds, (list, tuple)) and kinds else set(OLD_WORKER_KINDS)
        with self._lock:
            self._requeue_stale()
            for j in self.jobs:
                if j.state == "queued" and j.kind in can:
                    now = self.clock()
                    j.state, j.worker, j.claimed, j.heard, j.step = "claimed", worker, now, now, "claimed"
                    j.token = secrets.token_hex(8)
                    j.log.append(f"claimed by {worker}")
                    self._save()
                    d = asdict(j)
                    d["hidden"] = self.hidden_nights(j.frames_target)   # read now: a night hidden after queueing counts
                    d["dismissed"] = self.dismissed_points(j.frames_target)
                    d["reference"] = self.reference_night(j.frames_target)
                    return d
            return None

    def _holder(self, j: Job, token: str) -> None:
        if j.state not in ("claimed", "running"):
            raise ConfigError(f"the job is {j.state}: stop working on it")
        if not token or token != j.token:
            raise ConfigError("the job was given back to the queue and claimed again: stop working on it")

    def progress(self, jid: str, step: str = "", progress=None, line: str = "", token: str = "") -> dict:
        with self._lock:
            j = self._get(jid)
            self._holder(j, token)
            j.state, j.heard = "running", self.clock()
            if step:
                j.step = str(step)[:120]
            if progress is not None:
                j.progress = max(0.0, min(1.0, float(progress)))
            if line:
                j.log.append(str(line)[:300])
                del j.log[:-200]
            self._save()
            return asdict(j)

    def finish(self, jid: str, token: str = "", error: str = "", report_html: str = "", result: dict | None = None,
               aavso_text: str = "", blink_html: str = "") -> dict:
        with self._lock:
            j = self._get(jid)
            self._holder(j, token)
            j.finished = self.clock()
            if error:
                j.state, j.error, j.step = "failed", str(error)[:500], "failed"
                j.log.append(f"failed: {j.error}")
                self._save()
                return asdict(j)
            if not report_html or len(report_html) > MAX_REPORT_BYTES:
                raise ConfigError("a finished job needs its report (under 40 MB)")
            d = self.reports / j.id
            d.mkdir(parents=True, exist_ok=True)
            (d / "report.html").write_text(report_html)
            (d / "result.json").write_text(json.dumps(result or {}, indent=1))
            if aavso_text:
                (d / "aavso.txt").write_text(aavso_text)
            if blink_html and len(blink_html) <= MAX_REPORT_BYTES:   # the nights to blink by eye
                (d / "blink.html").write_text(blink_html)
            if j.kind == "tess":
                s = (result or {}).get("summary") or {}
                j.summary = {k: int(s.get(k) or 0) for k in ("field_sectors", "candidates", "shortlisted", "reviewed")}
                j.summary.update(sectors=[int(x) for x in s.get("sectors") or []][:MAX_TESS_SECTORS * 4],
                                 top_score=s.get("top_score"), model=bool(s.get("model")), tns=bool(s.get("tns")))
                j.log.append(f"done: {j.summary['field_sectors']} TESS sectors, {j.summary['candidates']} candidates, "
                             f"{j.summary['shortlisted']} with no catalogue match")
            elif j.kind == "verify":
                v = (result or {}).get("verdict") or {}
                j.summary = {"verdict": str(v.get("kind") or "")[:30], "text": str(v.get("text") or "")[:300],
                             "tns_draft": bool((result or {}).get("tns_draft")), "aavso_file": bool(aavso_text)}
                j.log.append(f"done: {j.summary['verdict']}: {j.summary['text']}")
            elif j.kind == "path":
                r = result or {}
                e = r.get("ephem") or []
                j.summary = {"name": str(r.get("name") or "")[:80], "how": str(r.get("how") or "")[:10],
                             "points": len(e), "vmag": r.get("vmag")}
                j.log.append(f"done: {j.summary['points']} path points ({j.summary['how']})")
            elif j.kind == "trackstack":
                a = (result or {}).get("asteroids") or []
                j.summary = {"asteroids": len(a), "seen": sum(1 for x in a if x.get("seen")),
                             "faintest_seen": max([x["V_predicted"] for x in a if x.get("seen")] or [None], key=lambda v: v or 0)}
                j.log.append(f"done: {j.summary['seen']} of {j.summary['asteroids']} known asteroids seen in their track stacks")
            elif j.kind == "blindmove":
                r = result or {}
                j.summary = {"movers": len(r.get("movers") or []), "unknown": len(r.get("unknown") or []),
                             "recovered": list(r.get("recovered_blind") or [])[:10]}
                j.log.append(f"done: {j.summary['movers']} mover(s), {j.summary['unknown']} unknown")
            elif j.kind == "pathcheck":
                r = result or {}
                j.summary = {"seen": bool(r.get("seen")), "verdict": str(r.get("verdict") or "")[:300],
                             "o_minus_c": r.get("o_minus_c_arcsec"), "across": r.get("across_arcsec"),
                             "along": r.get("along_arcsec"), "sn": r.get("sn")}
                j.log.append(f"done: {j.summary['verdict']}")
            elif j.kind == "whynot":
                r = result or {}
                j.summary = {"verdict": str(r.get("verdict") or "")[:300], "sn": r.get("sn_at_point"),
                             "explained": bool((r.get("explanation") or {}).get("agreed"))}
                j.log.append(f"done: {j.summary['verdict']}")
            elif j.kind == "archive":
                v = (result or {}).get("verdict") or {}
                j.summary = {"verdict": str(v.get("kind") or "none")[:20], "text": str(v.get("text") or "")[:300],
                             "covering": len((result or {}).get("covering") or []),
                             "seen": len(v.get("seen") or []), "limits": len(v.get("limits") or [])}
                j.log.append(f"done: {j.summary['text']}")
            elif j.kind == "search":
                s = (result or {}).get("summary") or {}
                j.summary = {k: int(s.get(k) or 0) for k in ("searched", "sources", "known", "unidentified",
                                                              "repeated_unidentified", "unknown", "poor_only")}
                j.log.append(f"done: {j.summary['searched']} nights searched, {j.summary['sources']} sources "
                             f"({j.summary['repeated_unidentified']} unidentified on more than one night)")
            else:
                rows = (result or {}).get("rows") or []
                rep = [r for r in rows if r.get("reportable")]
                j.summary = {"nights": len(rows), "reportable": len(rep), "detections": sum(bool(r.get("detected")) for r in rep),
                             "warnings": sum(1 for r in rows if r.get("flags")), "aavso_file": bool(aavso_text)}
                j.log.append(f"done: {j.summary['nights']} nights, {j.summary['reportable']} pass every check")
            j.state, j.step, j.progress = "done", "done", 1.0
            self._save()
            out = asdict(j)
        if self.on_done is not None:
            try:
                self.on_done(out, result or {})
            except Exception:  # noqa: BLE001 - the job itself is finished and saved
                log.exception("after a finished job")
        return out
