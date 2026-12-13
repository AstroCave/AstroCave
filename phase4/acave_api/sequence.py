"""Autorun sequence: several targets, each with rows of frames (filter, exposure, count), run unattended.

For each enabled target with frames left, in order:
1. go to it (J2000), centred by plate solving if the target asks for it (skipped when it is too low
   or near the Sun now; skipped if the Go To fails);
2. start guiding and wait for PHD2 to settle (if the plan guides);
3. take its rows: one row after the other, or interleaved (one frame of each row in turn); before each
   row the filter wheel moves (autofocus filter offsets follow through the wheel hook).

Between frames: dither through PHD2 every ``dither_every`` frames; move on to the next target once it
sets below its altitude limit or passes its end time; the meridian flip (flip.py) applies as in any
Autorun. Progress (frames done per row) is kept in <state_dir>/sequence.json, so Start carries on
where the plan stopped; Reset clears it. At the end: optionally stop guiding, stop tracking or park,
and turn the camera cooler off.

ASIAIR-format plan.json files can be imported: targets, coordinates, rows, progress.
"""

from __future__ import annotations

from collections.abc import Callable

import json
import re
import logging
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic
from . import astro
from .accessories import WheelService
from .camera import FRAME_TYPES, CameraService, Capture, _Aborted, _utc, safe_name
from .center import CenterService
from .config import ApiConfig
from .mount import MountService
from .spectra import GRATING

PURPOSES = ("", "Image", "Transient", "Both", "Calibration", "Check", "Other")   # Both: imaged and searched for transients
# the transient survey's Moon rule (trsurvey.py), used for every target's timeline warnings
MOON_SEP_MIN_DEG, MOON_SEP_PER_LIT, MOON_DOWN_DEG = 10.0, 30.0, -2.0

log = logging.getLogger(__name__)
END_ACTIONS = ("none", "tracking_off", "park")


@dataclass
class Row:
    kind: str = "light"
    filter: int | None = None  # wheel slot, 1-based; None = leave the wheel alone
    exposure_s: float = 60.0
    count: int = 10
    done: int = 0
    gain: int | None = None
    offset: int | None = None
    binning: int = 1
    enabled: bool = True

    @property
    def left(self) -> int:
        return max(0, self.count - self.done) if self.enabled else 0


@dataclass
class Target:
    name: str = "target"
    ra_hours: float | None = None  # J2000; None: shoot wherever the scope points
    dec_deg: float | None = None
    center: bool = True
    enabled: bool = True
    interleave: bool = False  # one frame of each row in turn (e.g. L, R, G, B, L, ...)
    min_alt_deg: float | None = None  # move on when lower than this (None: the mount's Go To limit)
    end_utc: str = ""  # move on after this time ("YYYY-MM-DDTHH:MM:SSZ")
    rotation_deg: float | None = None  # camera angle on the sky (needs a rotator); None: leave it
    group: str = ""  # a folder its lights go into under Autorun/Light (a mosaic's panels: "Mosaic M 31")
    # a spectrum through the Star Analyser grating (spectrakit): centred, the star put at the frame's edge
    # opposite its spectrum, the exposure set from a test frame, no dithering, stacked when done
    spectrum: bool = False
    # what the target is for (the plan's Purpose column): Image, Transient, Both, Calibration, Check,
    # Other; "" = not said: the object's own flag (objectflags.py), else the card works it out
    purpose: str = ""
    # a target shot with a 91 % Moon 3 deg away gives frames that cannot be used. True = shoot it even with a
    # bright Moon close (otherwise it is passed over when its turn comes; a narrowband filter never is)
    moon_ok: bool = False
    # follow-up of a moving object on later nights, to check its orbit: the object's predicted path,
    # [[unix time, RA hours J2000, Dec deg], ...] (worked out on the processing computer). When its turn comes the scope points where the object is at the middle of its frames;
    # outside the path's times it is passed over.
    ephem: list = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)

    @property
    def left(self) -> int:
        return sum(r.left for r in self.rows) if self.enabled else 0


@dataclass
class Options:
    guide: bool = True
    dither_every: int = 0  # frames; 0 = never
    dither_px: float = 5.0
    start_utc: str = ""  # wait until then before starting
    end_utc: str = ""  # stop the whole plan after this time
    end_action: str = "none"  # none | tracking_off | park
    cooler_off_at_end: bool = False
    spectrum_reference: bool = True  # a bright A-type star before the night's first spectrum
    reference_frames: int = 20
    # a sky (SQM) reading near the zenith between
    # targets, without stopping the plan: every this many minutes (at the next target change once due; 0 = off) and/or
    # at every target change
    sky_every_min: int = 0
    sky_at_changes: bool = False
    # for resuming a stopped night: False = no autofocus before the first target; the
    # focus found earlier is kept. Later refocus (temperature, filter) is unchanged.
    focus_at_start: bool = True


@dataclass
class Plan:
    name: str = "Plan"
    targets: list[Target] = field(default_factory=list)
    options: Options = field(default_factory=Options)


def _time(text: str) -> datetime | None:
    if not text:
        return None
    try:
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ConfigError(f"bad time {text!r}: use YYYY-MM-DDTHH:MM:SSZ") from exc
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def plan_from_dict(d: dict) -> Plan:
    """Validate a plan coming from the page or the state file."""
    if not isinstance(d, dict):
        raise ConfigError("a plan is a JSON object")
    try:
        opts = Options(**(d.get("options") or {}))
        targets = []
        for t in d.get("targets") or []:
            t = dict(t)
            rows = [Row(**r) for r in t.pop("rows", [])]
            targets.append(Target(**t, rows=rows))
        plan = Plan(str(d.get("name") or "Plan")[:60], targets, opts)
    except TypeError as exc:
        raise ConfigError(f"bad plan: {exc}") from exc
    check(plan)
    return plan


def ephem_at(ephem: list, when: float) -> tuple[float, float] | None:
    """A predicted path's place (RA hours, Dec deg) at unix time ``when``, straight between its two nearest points
    (RA across 0 h handled); None outside the path's times."""
    if not ephem or when < ephem[0][0] or when > ephem[-1][0]:
        return None
    for (t0, r0, d0), (t1, r1, d1) in zip(ephem, ephem[1:]):
        if t0 <= when <= t1:
            f = 0.0 if t1 == t0 else (when - t0) / (t1 - t0)
            dr = (r1 - r0 + 12.0) % 24.0 - 12.0
            return (r0 + f * dr) % 24.0, d0 + f * (d1 - d0)
    return None


def check(plan: Plan) -> None:
    o = plan.options
    if not isinstance(o.reference_frames, int) or not 1 <= o.reference_frames <= 200:
        raise ConfigError("reference star frames must be 1-200")
    if o.end_action not in END_ACTIONS:
        raise ConfigError(f"end action must be one of {', '.join(END_ACTIONS)}")
    if not 0 <= o.dither_every <= 1000 or not 0 < o.dither_px <= 50:
        raise ConfigError("dither every 0-1000 frames, by 0-50 px")
    _time(o.start_utc), _time(o.end_utc)
    if not isinstance(o.sky_every_min, int) or not 0 <= o.sky_every_min <= 720:
        raise ConfigError("sky reading every 0-720 min (0 = off)")
    o.sky_at_changes = bool(o.sky_at_changes)
    if len(plan.targets) > 50:
        raise ConfigError("at most 50 targets")
    for t in plan.targets:
        t.name = safe_name(t.name) or "target"
        if t.purpose not in PURPOSES:
            raise ConfigError(f"{t.name}: purpose is one of {', '.join(p for p in PURPOSES if p)}")
        if t.ephem:
            try:
                t.ephem = sorted([float(a), float(b) % 24.0, float(c)] for a, b, c in t.ephem)
            except (TypeError, ValueError):
                raise ConfigError(f"{t.name}: a predicted path is a list of [unix time, RA hours, Dec deg]") from None
            if len(t.ephem) < 2 or len(t.ephem) > 2000 or not all(-90 <= e[2] <= 90 for e in t.ephem):
                raise ConfigError(f"{t.name}: a predicted path needs 2-2000 points, Dec -90..90")
            if t.ra_hours is None:   # where it is at the path's middle (the plan's own checks use it until its turn)
                mid = t.ephem[len(t.ephem) // 2]
                t.ra_hours, t.dec_deg = mid[1], mid[2]
        if (t.ra_hours is None) != (t.dec_deg is None):
            raise ConfigError(f"{t.name}: give both RA and Dec, or neither")
        if t.ra_hours is not None and not (0 <= t.ra_hours < 24 and -90 <= t.dec_deg <= 90):
            raise ConfigError(f"{t.name}: RA must be 0-24 h and Dec -90..90 deg")
        if t.spectrum and t.ra_hours is None:
            raise ConfigError(f"{t.name}: a spectrum target needs RA and Dec (the star is placed from them)")
        if t.min_alt_deg is not None and not -5 <= t.min_alt_deg <= 85:
            raise ConfigError(f"{t.name}: altitude limit must be -5..85 deg")
        if t.rotation_deg is not None:
            if not isinstance(t.rotation_deg, (int, float)) or not 0 <= t.rotation_deg <= 360:
                raise ConfigError(f"{t.name}: camera angle must be 0-360 deg")
            t.rotation_deg = float(t.rotation_deg) % 360.0
        _time(t.end_utc)
        if len(t.rows) > 40:
            raise ConfigError(f"{t.name}: at most 40 rows")
        for r in t.rows:
            if r.kind not in FRAME_TYPES:
                raise ConfigError(f"{t.name}: frame type must be one of {', '.join(FRAME_TYPES)}")
            if not 0 < r.exposure_s <= 3600 or not 1 <= r.count <= 9999 or not 0 <= r.done:
                raise ConfigError(f"{t.name}: exposure 0-3600 s, 1-9999 frames")
            if r.binning not in (1, 2, 3, 4) or (r.filter is not None and not 1 <= r.filter <= 20):
                raise ConfigError(f"{t.name}: binning 1-4, filter slot 1-20")


def import_asiair(data: object) -> Plan:
    """An ASIAIR plan.json (a list of plans; the first enabled one is taken) as an AstroCave plan.

    In those files target_coord is [RA hours, Dec degrees] (equinox J2000), filter is the 0-based
    wheel position, exp is seconds, gain -10000 means the camera's default, repeat/lapsed are the
    planned and finished frames, group_by_slot false means the rows were interleaved.
    """
    plans = data if isinstance(data, list) else [data]
    plans = [p for p in plans if isinstance(p, dict)]
    if not plans:
        raise ConfigError("no plan found in that file")
    src = next((p for p in plans if p.get("enable", True)), plans[0])
    targets = []
    for t in src.get("targets") or []:
        coord = t.get("target_coord") or []
        ra, dec = (float(coord[0]), float(coord[1])) if len(coord) >= 2 else (None, None)
        if ra is not None and ra >= 24:  # some files hold RA in degrees
            ra /= 15.0
        rows = []
        for s in t.get("seqs") or []:
            kind = str(s.get("type", "light")).lower()
            gain = s.get("gain")
            rows.append(Row(kind=kind if kind in FRAME_TYPES else "light",
                            filter=int(s["filter"]) + 1 if isinstance(s.get("filter"), int) and s["filter"] >= 0 else None,
                            exposure_s=float(s.get("exp", 60.0)), count=max(1, int(s.get("repeat", 1))),
                            done=max(0, int(s.get("lapsed", 0))),
                            gain=int(gain) if isinstance(gain, (int, float)) and gain > -1000 else None,
                            binning=int(s.get("bin", 1)) if int(s.get("bin", 1)) in (1, 2, 3, 4) else 1,
                            enabled=bool(s.get("enable", True))))
        targets.append(Target(name=str(t.get("target_name") or "target"), ra_hours=ra, dec_deg=dec,
                              enabled=bool(t.get("enable", True)), interleave=not t.get("group_by_slot", True),
                              rows=rows))
    plan = Plan(str(src.get("plan_name") or "Imported plan"), targets,
                Options(guide=bool(src.get("start_guide", True)),
                        end_action="park" if src.get("mount_go_home") else "none",
                        cooler_off_at_end=bool(src.get("close_cooler", False))))
    check(plan)
    return plan


PROJECT_GAP_S = 12.0         # the time between frames (download, dither, moves) until this run has measured its own
RECOVER_TRIES = 3            # recoveries per target from a lost camera or guide connection
RECOVER_WAIT_S = 240.0       # how long the cameras get to come back (a driver restart takes about a minute)
RECOVER_TOL_ARCMIN = 0.25    # back to the frames' own position this closely (the first centring allows 1')


# A camera that has lost power fails every exposure, and the plan would skip target after target
# ("Go To failed: ... reported an exposure error"), burning the window. A skip whose reason is the camera itself counts;
# CAMERA_SKIPS_TO_STOP in a row stop the plan with a plain message instead.
CAMERA_SKIPS_TO_STOP = 2
_CAMERA_FAILS = ("reported an exposure error", "no image from", "is not connected", "camera did not come back")


def camera_failure(reason: str) -> bool:
    """A skip caused by the camera itself (not the target: too low, its time passed, cloud, a failed solve)."""
    r = str(reason).lower()
    return any(k in r for k in _CAMERA_FAILS)


class _GuideStart(DeviceError):
    """Guiding would not start for a target: recovered like a lost connection, then the plan goes on unguided."""


class _Skip(Exception):
    """Move on to the next target."""


class TargetMismatch(Exception):
    """Raised by the centred hook: this target must not be imaged now (its message says why); the plan skips it."""


PANEL_NAME = re.compile(r"[ _]\d+-\d+$")  # "M 31 1-2", "IC 1805_1-1": a mosaic panel by its name
ANGLE_TOL_DEG = 10.0  # a target's camera angle may differ from its earlier frames' by this much
FINISH_FRAME_S = 30.0  # Stop lets a frame this close to its end (and 85% done) finish and save first
FINISH_SAVE_S = 60.0   # its download and save get this long
FINISH_SHARE = 0.15    # ... and no more than this share of the frame left


def _angle_key(t) -> str:
    return "/".join(x for x in (t.group, t.name) if x)


def _is_panel(t) -> bool:
    """A mosaic panel (a campaign's, or named like one: "IC 1805_1-1"): its frames must cover the same patch."""
    return t.group.startswith("Mosaic") or bool(PANEL_NAME.search(t.name))


def angle_diff(a: float, b: float) -> float:
    """The smallest turn (deg) between two camera angles; a frame turned 180 deg covers the same sky."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


class SequenceService:
    def __init__(self, cfg: ApiConfig, mount: MountService, camera: CameraService, wheel: WheelService,
                 centerer: CenterService | None = None, guide=None, focuser=None,
                 sleep=time.sleep) -> None:
        self.cooler_held: Callable[[], bool] = lambda: False   # app: park care's cooler hold
        self.cfg, self.mount, self.camera, self.wheel = cfg, mount, camera, wheel
        self.on_finished: Callable[[dict], None] | None = None  # the processing hand-off: {target: {frames, ra, dec}}
        self.on_target_done: Callable[[dict], None] | None = None  # one target's block done (live searches), same shape
        # the object's Image / Transient / Both flag, for a row that does not say its purpose
        self.object_purpose: Callable[[str], str] | None = None
        # a target centred: (name, the solve) -> a warning for the plan log, or "" (mosaic overlap check)
        self.on_centred: Callable[[str, dict], str] | None = None
        # always focus first, then plate solve: a Moon focus can leave the stars at HFR 7.5
        # so that every solve of the night fails. Set by the app: focus_first(target) runs a star autofocus and waits
        # ("" when done, else why not); refocus_due() says why the focus no longer holds (filter, temperature) or "".
        self.focus_first: Callable[[str], str] | None = None
        # (dusk, dawn) of tonight's dark window, from the app's twilight setting; for the
        # "at dusk" / "until dawn" time changes
        self.dawn_dusk: Callable[[str], tuple[datetime, datetime]] | None = None
        self.refocus_due: Callable[[], str] | None = None
        self.focus_holds: Callable[[], str] | None = None   # why the last star focus still holds, or ""
        self._focused_in_run = False
        self.on_spectrum_done: Callable[[str, str], None] | None = None  # (target, group): stack its spectrum
        self.spectrum_last: dict = {}
        self._reference_done = False
        self.centerer, self.guide, self.focuser, self.sleep = centerer, guide, focuser, sleep
        self.rotator = None  # set by the app: frames targets that ask for a camera angle
        self.file = cfg.state_dir / "sequence.json"
        self.angles_file = cfg.state_dir / "target-angles.json"   # each target's camera angle when first centred
        self.plan = Plan()
        try:
            self.plan = plan_from_dict(json.loads(self.file.read_text()))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, ConfigError) as exc:
            log.error("ignoring unreadable %s: %s", self.file, exc)
        self.state, self.step, self.error = "idle", "", ""
        self.current: tuple[int, int] | None = None  # (target, row) being taken
        self.started_utc = self.finished_utc = ""
        self.log: list[dict] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._skip_reason = ""
        self._later: set[int] = set()   # targets (by id) skipped while too low and rising: tried again later
        # start/stop times on each object, drag to reorder, skip or delete while the plan runs.
        # The run follows the plan's order as it is now: it takes the first target it has not taken yet, so a reorder,
        # a skip or a delete counts from the next target on (and a skip of the one in hand after the frame in hand)
        self._visited: set[int] = set()   # targets (by id) this run has taken or passed
        self._cur_t: Target | None = None   # the target in hand
        self._times: dict[int, dict] = {}   # by id: {"start": utc, "end": utc} of this run
        self._shot_n, self._shot_s = 0, 0.0   # frames saved this run and their exposure (for the projected end)
        self._gaps: list[float] = []          # seconds between frames beyond their exposure (projection)
        self._since_dither = 0
        self._guiding = False
        self._framed: dict[int, tuple[float, float]] = {}   # where each target's frames are taken (J2000, solved)
        self._guide_fails, self._no_guide = 0, False   # guiding that keeps failing: the plan goes on unguided
        self._turn_back: dict[int, float] = {}   # a panel's camera to turn back to its earlier angle
        self._turned: set[str] = set()
        self.guide_cal = None  # set by the app: the calibration round trip (Dec 0 and back) when PHD2 needs it
        # set by the app: one sky (SQM) reading where the scope points now, waited for; returns the reading
        # ({"sqm", "error", "bortle", ...}) or raises. The runner does the Go To near the zenith first
        self.sky_measure: Callable[[], dict] | None = None
        self.sky_readings: list[dict] = []   # this run's readings (the night report lists them)
        self._sky_last: datetime | None = None
        self._caps: set[str] = set()
        self._default_noted: set[tuple] = set()   # rows whose default gain/offset the log has told
        self._live: tuple | None = None   # (target, row, capture, row's done at its start, gain, offset)
        self._thread: threading.Thread | None = None
        camera.before_frame.append(self._before_frame)

    # ---------------------------------------------------------------- plan
    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(self.plan), indent=2) + "\n")

    def running(self) -> bool:
        return self.state in ("waiting", "running")

    def set_plan(self, d: dict) -> dict:
        if self.running():
            raise DeviceError("stop the sequence before changing the plan")
        self.plan = plan_from_dict(d)
        self._fill_purposes(self.plan.targets)
        self._save()
        return asdict(self.plan)

    def _fill_purposes(self, targets) -> None:
        """A target that does not say what it is for takes its object's flag."""
        if self.object_purpose is None:
            return
        for t in targets:
            if not t.purpose:
                try:
                    f = self.object_purpose(t.name)
                except Exception:  # noqa: BLE001 - a flag store problem never refuses a plan
                    f = ""
                if f in PURPOSES:
                    t.purpose = f

    def append_target(self, d: dict) -> dict:
        """Add one target at the end of the plan, also while it runs (a transient candidate's re-shoot): the run
        takes it after the others. Checked like a plan."""
        one = plan_from_dict({"name": "added", "targets": [d], "options": {}})
        check(one)
        self._fill_purposes(one.targets)
        with self._lock:
            self.plan.targets.append(one.targets[0])
            self._save()
        log.info("target added to the plan: %s", one.targets[0].name)
        return asdict(self.plan)

    def import_plan(self, data: object) -> dict:
        if self.running():
            raise DeviceError("stop the sequence before importing a plan")
        self.plan = import_asiair(data)
        self._save()
        log.info("imported ASIAIR plan %r: %d targets", self.plan.name, len(self.plan.targets))
        return asdict(self.plan)

    def redate(self, days: int | None = None, reset_counts: bool = False, dry_run: bool = False,
               now: datetime | None = None) -> dict:
        """Move the loaded plan to another night, to run an approved plan again (a plan with last night's times
        ends at once).
        Every time in it (the plan's start and end, each target's own end) moves by whole days: ``days``, or by
        default just enough that the plan's end is in the future again. ``reset_counts``: take the full counts again
        (otherwise the frames still owed carry on). ``dry_run``: the result only."""
        if self.running():
            raise DeviceError("stop the plan before re-dating it")
        now = now or datetime.now(timezone.utc)
        o = self.plan.options
        anchor = _time(o.end_utc) or _time(o.start_utc) or max(
            (t for t in (_time(x.end_utc) for x in self.plan.targets if x.end_utc) if t), default=None)
        if days is None:
            if anchor is None:
                raise DeviceError("the plan has no times to move (no start, end or target end time)")
            days = 0
            while anchor + timedelta(days=days) <= now:
                days += 1
        days = int(days)
        if not -3 <= days <= 30:
            raise DeviceError("days: -3 to 30")

        def mv(text: str) -> str:
            t = _time(text)
            return (t + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ") if t else text
        d = asdict(self.plan)
        before = {"start_utc": o.start_utc, "end_utc": o.end_utc,
                  "frames_left": sum(max(0, r.count - r.done) for t in self.plan.targets for r in t.rows)}
        d["options"]["start_utc"], d["options"]["end_utc"] = mv(o.start_utc), mv(o.end_utc)
        for t in d["targets"]:
            t["end_utc"] = mv(t.get("end_utc") or "")
            if reset_counts:
                for r in t.get("rows") or []:
                    r["done"] = 0
        new = plan_from_dict(d)
        check(new)
        after = {"start_utc": new.options.start_utc, "end_utc": new.options.end_utc,
                 "frames_left": sum(max(0, r.count - r.done) for t in new.targets for r in t.rows)}
        out = {"days": days, "reset_counts": bool(reset_counts), "dry_run": bool(dry_run), "before": before,
               "after": after, "plan": asdict(new)}
        if dry_run:
            return out
        self.plan = new
        self._save()
        log.info("plan %r re-dated by %d day(s)%s", new.name, days, ", counts reset" if reset_counts else "")
        return out

    def reset(self) -> dict:
        if self.running():
            raise DeviceError("stop the sequence first")
        for t in self.plan.targets:
            for r in t.rows:
                r.done = 0
        self._save()
        self.state, self.step, self.error = "idle", "", ""
        return asdict(self.plan)

    # ----------------------------------------------------------------- run
    def start(self, wait: bool = False) -> None:
        with self._lock:
            if self.running():
                raise DeviceError("the sequence is already running")
            if not any(t.left for t in self.plan.targets):
                raise DeviceError("nothing left to take: add frames or press Reset")
            locked = getattr(self.mount, "locked_by", None)   # flats with a panel on the scope
            why = locked() if callable(locked) else ""
            if why:
                raise DeviceError(f"not starting the plan: {why}")
            if any(t.ra_hours is not None for t in self.plan.targets if t.left):
                self.mount.device()
                # started after an INDI restart, a plan would skip every target ("Go To failed: the
                # mount reconnected since it was last homed") down to the darks. It now says so and does not start
                known = getattr(self.mount, "_require_position_known", None)
                if callable(known):
                    try:
                        known()
                    except DeviceError as exc:
                        raise DeviceError(f"not starting the plan: {exc}") from None
            self.camera.device()
            self._stop.clear()
            self.state, self.step, self.error, self.log = "running", "starting", "", []
            self.started_utc, self.finished_utc = _utc(), ""
            self._shot_n, self._shot_s = 0, 0.0
            self._focused_in_run = False
            self._framed = {}
            self._turn_back, self._turned = {}, set()
            self._guide_fails, self._no_guide = 0, False
            self._thread = threading.Thread(target=self._run, name="sequence", daemon=True)
            self._thread.start()
        if wait:
            self._thread.join()

    def stop(self, now: bool = False) -> None:
        """Stop the plan. A frame nearly done (for example 99% of a 180 s frame) is let finish and save first, unless ``now`` (or a second Stop): the mount stops at once either way."""
        if not self.running():
            return
        first = not self._stop.is_set()
        self._stop.set()
        cap = getattr(self.camera, "capture", None)
        left = getattr(cap, "remaining_s", None)
        secs = float(getattr(cap, "seconds", 0) or 0)
        if (first and not now and cap is not None and getattr(cap, "state", "") == "exposing"
                and isinstance(left, (int, float)) and secs > 0 and left <= FINISH_FRAME_S and left <= FINISH_SHARE * secs):
            self.step = f"stopping after this frame ({left:.0f} s left; Stop again to stop now)"
            threading.Thread(target=self._abort_after_frame, args=(cap, left), name="seq-stop", daemon=True).start()
        else:
            self.step = "stopping"
            try:
                self.camera.abort()
            except DeviceError:
                pass
        if self.centerer is not None:
            self.centerer.cancel()
        if self.mount.op.state == "running" and self.mount.op.name == "goto":
            try:
                self.mount.stop()
            except DeviceError:
                pass

    def _abort_after_frame(self, cap, left: float) -> None:
        """Wait for the nearly finished frame to be saved, then stop the camera (no next frame)."""
        saved, index = getattr(cap, "saved", 0), getattr(cap, "index", 0)
        end = time.monotonic() + left + FINISH_SAVE_S
        while time.monotonic() < end and self.running():
            if getattr(cap, "saved", 0) > saved or getattr(cap, "index", 0) != index \
                    or getattr(cap, "state", "") in ("done", "failed", "aborted", "idle"):
                break
            time.sleep(0.5)
        try:
            self.camera.abort()
        except DeviceError:
            pass

    def _check_angle(self, t: Target, rotation_deg: float) -> None:
        """Frames added to a target on a later night must be at its earlier camera angle. A panel shot a quarter
        turn from its earlier frames gives a stack with uneven coverage, and the mosaic a veil and a stripe. The first centring remembers the angle; a later one more than ANGLE_TOL_DEG
        off skips the target."""
        key = _angle_key(t)
        # panels set to 85.8 deg that follow a target at 210 deg: the centring solve, still at the earlier target's
        # angle, would trip this guard and skip them before their own turn could run. A
        # target that asks for its own angle is turned first (then centred and checked again), never judged at the
        # angle the target before it left behind (and that angle is never remembered as its own)
        if t.rotation_deg is not None and key not in self._turned and self.rotator is not None \
                and angle_diff(rotation_deg, float(t.rotation_deg)) > ANGLE_TOL_DEG and self.rotator.find() is not None:
            self._turn_back[id(t)] = float(t.rotation_deg)
            self._note(f"{t.name}: the camera is at {rotation_deg:.0f} deg (left by the target before); turning it "
                       f"to this target's {float(t.rotation_deg):g} deg before the angle check")
            return
        angles = self._angles()
        was = self._angle_wanted(t, angles)

        def keep() -> None:
            angles[key] = {"rotation_deg": round(rotation_deg, 2), "utc": _utc()}
            try:
                write_atomic(self.angles_file, json.dumps(angles, indent=1) + "\n")
            except OSError as exc:
                log.warning("could not keep %s's camera angle: %s", t.name, exc)
        if was is None:
            keep()
            return
        off = angle_diff(rotation_deg, float(was["rotation_deg"]))
        if off <= ANGLE_TOL_DEG:
            if angles.get(key) is None or angle_diff(rotation_deg, float(angles[key]["rotation_deg"])) > ANGLE_TOL_DEG:
                keep()   # a new panel at the mosaic's angle, or one whose own angle was wrong, set right
            return
        src = str(was.get("utc", ""))
        why = (f"the camera is turned {off:.0f} deg from the mosaic's other panels ({float(was['rotation_deg']):.0f} deg, "
               f"now {rotation_deg:.0f} deg)" if src.startswith("the mosaic") else
               f"the camera is turned {off:.0f} deg from this target's earlier frames ({float(was['rotation_deg']):.0f} "
               f"deg on {src[:10]}, now {rotation_deg:.0f} deg)")
        # a mosaic panel (a campaign's, or named like one: "IC 1805_1-1"): its frames must cover the same patch
        if _is_panel(t):
            # the rotator's number can be right while the camera sits 11 deg off, and the panel would be
            # skipped. With a rotator, turn the camera back to the panel's own angle (by the sky,
            # plate solved, whatever the rotator's number says) once per run, then centre again
            if t.rotation_deg is None and key not in self._turned and self.rotator is not None \
                    and self.rotator.find() is not None:
                self._turn_back[id(t)] = float(was["rotation_deg"])
                self._note(f"{t.name}: {why}: turning the camera back to {float(was['rotation_deg']):.1f} deg", "warn")
                return
            raise _Skip(f"{why}: this panel's frames would not stack evenly and the mosaic would show it. Turn the "
                        f"camera back, or give the target a new name to start it afresh")
        self._note(f"{t.name}: {why}: the frames still stack, but only the area all of them cover is full depth",
                   "warn")

    def _angle_wanted(self, t: Target, angles: dict) -> dict | None:
        """The camera angle ``t``'s frames must be at: its own earlier frames', but for a mosaic panel the angle its
        other panels agree on when they do (a panel never shot before could be taken 20 deg off the others; a panel's own
        angle that disagrees with the rest is wrong)."""
        own = angles.get(_angle_key(t))
        if not _is_panel(t):
            return own
        group = self._mosaic_of(t)
        mates = [float(v["rotation_deg"]) for k, v in angles.items()
                 if k != _angle_key(t) and self._mosaic_key(k) == group and isinstance(v, dict) and "rotation_deg" in v]
        if len(mates) < 2:
            return own
        # the angle most of the other panels share (a wrong one among them is outvoted)
        ref = max(mates, key=lambda r: sum(angle_diff(a, r) <= ANGLE_TOL_DEG for a in mates))
        agree = [a for a in mates if angle_diff(a, ref) <= ANGLE_TOL_DEG]
        if len(agree) * 2 <= len(mates):   # the other panels do not agree among themselves: their own angles rule
            return own
        mosaic = {"rotation_deg": round(ref + statistics.median([((a - ref + 90) % 180) - 90 for a in agree]), 2),
                  "utc": "the mosaic's other panels"}
        if own is None or angle_diff(float(own["rotation_deg"]), mosaic["rotation_deg"]) > ANGLE_TOL_DEG:
            return mosaic
        return own

    def _mosaic_of(self, t: Target) -> str:
        return self._mosaic_key(_angle_key(t))

    @staticmethod
    def _mosaic_key(key: str) -> str:
        """Which mosaic a remembered angle's key belongs to: its campaign group ("Mosaic X/..."), else its panel
        name without the row-column ("IC 1805_1-1" -> "IC 1805"); "" for a plain target."""
        if key.startswith("Mosaic") and "/" in key:
            return key.split("/", 1)[0]
        name = key.rsplit("/", 1)[-1]
        return PANEL_NAME.sub("", name) if PANEL_NAME.search(name) else ""

    def _angles(self) -> dict:
        try:
            return json.loads(self.angles_file.read_text()) if self.angles_file.exists() else {}
        except (OSError, ValueError):
            return {}

    def angle_warnings(self) -> list[dict]:
        """The angle check at planning time. A target with a remembered camera angle is compared with
        the camera's angle at its last plate solve; a mosaic panel that would be skipped at the scope is named now,
        while the camera can still be turned, not when the night's slot comes up."""
        c = self.centerer
        now = getattr(c, "last_rotation", None) if c is not None else None
        if now is None:
            return []
        when = str(getattr(c, "last_rotation_utc", ""))[:16].replace("T", " ")
        angles, out = self._angles(), []
        for t in self.plan.targets:
            if not t.enabled or not t.left or (t.rotation_deg is not None and self.rotator is not None):
                continue
            was = self._angle_wanted(t, angles)
            if not was:
                continue
            off = angle_diff(float(now), float(was["rotation_deg"]))
            if off <= ANGLE_TOL_DEG:
                continue
            panel = _is_panel(t)
            out.append({"target": t.name, "panel": panel, "off_deg": round(off, 1),
                        "was_deg": float(was["rotation_deg"]), "now_deg": round(float(now), 1),
                        "text": (f"{t.name}: the camera was at {float(was['rotation_deg']):.0f} deg for this target's "
                                 f"earlier frames and at {float(now):.0f} deg at the last plate solve ({when} UTC), "
                                 f"{off:.0f} deg apart. "
                                 + ("As a mosaic panel it will be skipped unless the camera is turned back."
                                    if panel else "Its frames will stack, but only the shared area is full depth."))})
        return out

    def _unpark_if_parked(self) -> None:
        """A plan started with the mount parked waits for the dark, then would fail at its first Go To
        ("the mount is parked; unpark it first"). The user's Start says the roof will be open: once the wait is
        over, release the park (no motion; the Go To that follows is the plan's first move)."""
        if not any(t.ra_hours is not None and t.left for t in self.plan.targets):
            return
        try:
            parked = bool(self.mount.status()["park"].get("parked"))
        except Exception:  # noqa: BLE001 - cannot tell: the first Go To says so if it is
            return
        if parked:
            self.step = "unparking the mount (no motion)"
            self._note("the mount was parked: unparked it (no motion) before the first target")
            self.mount.unpark()

    def _note(self, text: str, level: str = "info") -> None:
        log.log(logging.WARNING if level == "warn" else logging.INFO, "sequence: %s", text)
        self.log.append({"utc": _utc(), "text": text, "level": level})
        del self.log[:-50]
        hook = getattr(self, "on_note", None)   # the day record
        if hook:
            try:
                hook(text, level)
            except Exception:  # noqa: BLE001
                pass

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise _Aborted

    def _run(self) -> None:
        o = self.plan.options
        started = _utc()
        # by position: a mosaic's night plan names the same panel in several blocks (keyed by name,
        # only the last block's frames would be counted)
        lights_before = {id(t): sum(r.done for r in t.rows if r.kind == "light") for t in self.plan.targets}
        rows_before = {id(r): r.done for t in self.plan.targets for r in t.rows}   # per row: each one's filter
        try:
            # re-read each pass: the start can be moved live while waiting
            while (start := _time(self.plan.options.start_utc)) and datetime.now(timezone.utc) < start:
                self._check_stop()
                left = (start - datetime.now(timezone.utc)).total_seconds()
                self.state, self.step = "waiting", f"starting at {self.plan.options.start_utc} ({int(left // 60)} min)"
                self.sleep(min(5.0, max(0.2, left)))
            self.state = "running"
            self._run_t0, self._shot_n, self._shot_s = datetime.now(timezone.utc), 0, 0.0   # after any wait to start
            self._gaps = []
            self._unpark_if_parked()
            self._reference_done = False
            self._later, self._visited, self._times = set(), set(), {}
            self.sky_readings, self._sky_last = [], datetime.now(timezone.utc)
            handed: dict[int, int] = {}
            cam_skips: list[str] = []

            def one(ti: int, t: Target) -> None:
                tm = self._times.setdefault(id(t), {"start": "", "end": ""})
                tm["start"] = tm["start"] or _utc()
                try:
                    self._target(ti, t)
                    cam_skips.clear()
                except _Skip as exc:
                    self._note(f"{t.name}: {exc}", "warn")
                    if camera_failure(str(exc)):
                        cam_skips.append(t.name)
                        if len(cam_skips) >= CAMERA_SKIPS_TO_STOP:
                            raise DeviceError(
                                f"the main camera failed on {len(cam_skips)} targets in a row ({', '.join(cam_skips)}): "
                                f"{exc}. The plan stopped instead of skipping the rest. Check the camera's power (the "
                                "pier's power, its 12 V lead), then test a frame before starting again") from None
                    else:
                        cam_skips.clear()
                finally:
                    tm["end"] = _utc()
                    self._cur_t = None
                if self.on_target_done is not None and not t.spectrum:   # searches start while the night goes on
                    n = sum(r.done for r in t.rows if r.kind == "light") - lights_before.get(id(t), 0) - handed.get(id(t), 0)
                    if n > 0:
                        handed[id(t)] = handed.get(id(t), 0) + n
                        try:
                            self.on_target_done({t.name: {"frames": n, "ra_hours": t.ra_hours, "dec_deg": t.dec_deg,
                                                          "since_utc": started, "purpose": t.purpose}})
                        except Exception as exc:  # noqa: BLE001 - the plan goes on
                            log.warning("target hand-off: %s", exc)

            while True:
                with self._lock:   # the plan's order now (it may have been edited since the last target)
                    nxt = next(((k, x) for k, x in enumerate(self.plan.targets) if id(x) not in self._visited and x.left), None)
                    if nxt is not None:
                        self._visited.add(id(nxt[1]))
                if nxt is None:
                    break
                ti, t = nxt
                if t.spectrum and o.spectrum_reference and not self._reference_done:
                    self._reference_done = True
                    self._reference(t)
                if self._plan_over():
                    self._note("the plan's end time has passed")
                    break
                if self._visited - {id(t)}:   # a target change (not the night's first target)
                    why = self._sky_due()
                    if why:
                        self._sky_reading(why)
                one(ti, t)
            self._back_to_risers(one)
            self.state, self.step = "done", "finished" if not any(t.left for t in self.plan.targets) else \
                "finished (some frames were not taken: see the log)"
        except _Aborted:
            self.state, self.step = "stopped", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the status
            self.state, self.error = "failed", str(exc)
            self._note(f"stopped: {exc}", "bad")
        finally:
            self.current = None
            self._save()
            # the processing hand-off: which targets this run imaged, for a job on the processing computer
            if self.on_finished is not None:
                imaged = {}
                for t in self.plan.targets:
                    n = sum(r.done for r in t.rows if r.kind == "light") - lights_before.get(id(t), 0)
                    if n > 0 and not t.spectrum:   # spectra are stacked on the rig (spectra.py), not processed as pictures
                        e = imaged.setdefault(t.name, {"frames": 0, "ra_hours": t.ra_hours, "dec_deg": t.dec_deg,
                                                       "since_utc": started, "purpose": t.purpose})
                        e["frames"] += n
                        # the filter and seconds per row, so a mosaic panel is credited in the
                        # filter it was really shot in (a Moon night's narrowband rows are 300 s, not the campaign's 180 s)
                        for r in t.rows:
                            k = r.done - rows_before.get(id(r), 0)
                            if r.kind == "light" and k > 0:
                                e["seconds"] = e.get("seconds", 0.0) + k * float(r.exposure_s or 0)
                                f = e.setdefault("filters", {})
                                key = "" if r.filter is None else str(r.filter)
                                f[key] = f.get(key, 0.0) + k * float(r.exposure_s or 0)
                try:
                    if imaged:
                        self.on_finished(imaged)
                except Exception as exc:  # noqa: BLE001 - the plan itself is over and saved
                    log.warning("processing hand-off: %s", exc)
            self.finished_utc = _utc()
            if self.state == "done":  # a stopped or failed plan leaves the mount as it is
                self._end()

    def _sky_due(self) -> str:
        """Why a sky reading is due at this target change, or ""."""
        o = self.plan.options
        if self.sky_measure is None:
            return ""
        if o.sky_at_changes:
            return "at the target change"
        if o.sky_every_min > 0 and (self._sky_last is None or datetime.now(timezone.utc) - self._sky_last
                                    >= timedelta(minutes=o.sky_every_min)):
            return f"every {o.sky_every_min} min"
        return ""

    def _sky_reading(self, why: str) -> None:
        """Go To near the zenith, one sky (SQM) reading, then on to the next target. The plan never stops for
        it: a reading that cannot be taken is noted and the plan goes on (stopping and restarting
        the plan for each reading is avoided)."""
        self._sky_last = datetime.now(timezone.utc)
        site = self._site_now()
        if site is None:
            self._note("sky reading skipped: the mount's site is not known", "warn")
            return
        lat, lon = site
        try:
            if self._guiding and self.guide:
                self.step = "stopping guiding for the sky reading"
                self.guide.guide(False)
                self._guiding = False
            self.step = f"sky reading ({why}): Go To near the zenith"
            ra = astro.ra_from_ha(astro.now(), lon, 0.0)
            op = self.mount.goto(ra, lat, confirm=True, label="sky reading (zenith)", wait=True)
            self._check_stop()
            if op.state == "cancelled":
                raise _Aborted
            if op.state != "done":
                self._note(f"sky reading skipped: the Go To near the zenith failed ({op.error or op.step})", "warn")
                return
            self.step = f"sky reading ({why}): measuring"
            res = self.sky_measure() or {}
            self._check_stop()
            row = {"utc": _utc(), "sqm": res.get("sqm"), "error": res.get("error"), "bortle": res.get("bortle"),
                   "stars": res.get("stars"), "transparency": (res.get("transparency") or {}).get("state", ""),
                   "why": why}
            self.sky_readings.append(row)
            if row["sqm"] is not None:
                cloud = " (through cloud or haze: not trustworthy)" if row["transparency"] == "low" else ""
                self._note(f"sky reading: SQM {float(row['sqm']):.2f} ± {float(row['error'] or 0):.2f}"
                           f" (Bortle {row['bortle']}), {row['stars']} stars{cloud}")
            else:
                self._note("sky reading: no result", "warn")
        except _Aborted:
            raise
        except Exception as exc:  # noqa: BLE001 - a sky reading never stops the plan
            self.sky_readings.append({"utc": _utc(), "sqm": None, "why": why, "problem": str(exc)[:200]})
            self._note(f"sky reading failed ({exc}); the plan goes on", "warn")

    def _moon_in_the_way(self, t: Target, when: datetime | None = None) -> str:
        """Why a bright Moon close to the target passes it over now ("" when it does not). The same rule as the
        projection's warning (MOON_SEP_MIN_DEG + MOON_SEP_PER_LIT x the lit share); never for a target the user
        marked moon_ok, a spectrum, or one shot only through narrowband filters (they work well when the Moon is out)."""
        if t.moon_ok or t.spectrum or t.ra_hours is None:
            return ""
        site = self._site_now()
        if not site:
            return ""
        lat, lon = site
        when = when or datetime.now(timezone.utc)
        m = astro.moon(when)
        malt, _ = astro.altaz_j2000(m["ra"], m["dec"], when, lat, lon)
        sep = astro.separation_deg(t.ra_hours, t.dec_deg, m["ra"], m["dec"])
        need = MOON_SEP_MIN_DEG + MOON_SEP_PER_LIT * m["illumination"]
        if malt <= MOON_DOWN_DEG or sep >= need:
            return ""
        try:
            from .preflight import BROADBAND, NARROWBAND  # noqa: PLC0415
            names = ((self.wheel.status() if self.wheel is not None else {}) or {}).get("names") or []
            used = [names[r.filter - 1] for r in t.rows if r.left and r.filter and 0 < r.filter <= len(names)]
            if used and all(NARROWBAND.search(n) and not BROADBAND.match(n) for n in used):
                return ""
        except Exception:  # noqa: BLE001 - without the names: the broadband rule
            pass
        return (f"the Moon is {sep:.0f} deg away and {m['illumination']:.0%} lit (needs {need:.0f} deg): passed over; "
                "tick \"shoot even with the Moon\" on the target to take it anyway")

    def _height(self, t: Target) -> tuple[float, float, float] | None:
        """(altitude, its limit, hour angle) now, or None without coordinates."""
        if t.ra_hours is None:
            return None
        limit = t.min_alt_deg if t.min_alt_deg is not None else self.mount.mcfg.min_goto_alt_deg
        ra, dec = astro.precess_from_j2000(t.ra_hours, t.dec_deg, astro.now())
        d = self.mount.describe_target(ra, dec, check_horizon=False)
        return float(d["alt_deg"]), float(limit), float(d.get("ha_hours") or 0.0)

    def _too_low(self, ti: int, t: Target, alt: float, limit: float, ha: float) -> str:
        """Why a target under its altitude limit is passed over now. A rising one (east of the meridian) is
        remembered: the plan comes back to it after the others (rising panels just under their limit would otherwise be skipped,
        and the plan would park with hours of sky left)."""
        if ha < 0:
            if ti >= 0:
                self._later.add(id(t))
            return f"it is only at {alt:.0f} deg and still rising (limit {limit:.0f}): back to it once it is higher"
        return f"it is down to {alt:.0f} deg (limit {limit:.0f})"

    def _back_to_risers(self, one) -> None:
        """After every target had its turn: the ones skipped for being too low while rising, each as soon as it
        clears its limit, while its end time (and the plan's) is still ahead. The mount keeps tracking meanwhile."""
        tries: dict[int, int] = {}
        while self._later:
            self._check_stop()
            if self._plan_over():
                self._note("the plan's end time has passed")
                return
            now, ready, waiting = datetime.now(timezone.utc), None, []
            with self._lock:   # by id, in the plan's order now; a deleted one is gone
                self._later &= {id(x) for x in self.plan.targets}
                risers = [(k, x) for k, x in enumerate(self.plan.targets) if id(x) in self._later]
            for ti, t in risers:
                h = self._height(t) if t.left and not (t.end_utc and now >= _time(t.end_utc)) else None
                if h is None:
                    if t.left:
                        self._note(f"{t.name}: its end time passed before it rose high enough", "warn")
                    elif not t.enabled:
                        self._note(f"{t.name}: skipped by you")
                    self._later.discard(id(t))
                    continue
                alt, limit, ha = h
                if alt >= limit:
                    behind = self._behind_horizon(t)   # above its limit but still in the trees
                    if not behind:
                        ready = ti
                        break
                    if ha >= 0:
                        self._note(f"{t.name}: it crossed the meridian behind the local horizon: not imaged", "warn")
                        self._later.discard(id(t))
                        continue
                    waiting.append(f"{t.name} to clear the local horizon (now {alt:.0f} deg)")
                    continue
                if ha >= 0:
                    self._note(f"{t.name}: it crossed the meridian below {limit:.0f} deg: not imaged", "warn")
                    self._later.discard(id(t))
                    continue
                waiting.append(f"{t.name} to rise above {limit:.0f} deg (now {alt:.0f})")
            if ready is not None:
                rt = self.plan.targets[ready]
                self._later.discard(id(rt))
                tries[id(rt)] = tries.get(id(rt), 0) + 1
                if tries[id(rt)] > 3:   # never round and round on one target
                    continue
                self._note(f"{rt.name}: high enough now: back to it")
                one(ready, rt)
                continue
            if not waiting:
                return
            self.step = "waiting for " + "; ".join(waiting)
            self.sleep(30.0)

    def _behind_horizon(self, t: Target) -> bool:
        """Is the target behind the local horizon (trees, buildings) now? False when it cannot be told."""
        try:
            ra, dec = astro.precess_from_j2000(t.ra_hours, t.dec_deg, astro.now())
            d = self.mount.describe_target(ra, dec, t.name)
            return bool(d.get("horizon_only"))
        except Exception:  # noqa: BLE001 - not known: treat as clear (the Go To checks again)
            return False

    def _plan_over(self) -> bool:
        end = _time(self.plan.options.end_utc)
        return bool(end and datetime.now(timezone.utc) >= end)

    def _index_of(self, t: Target) -> int:
        return next((k for k, x in enumerate(self.plan.targets) if x is t), -1)

    def _target(self, ti: int, t: Target) -> None:
        self.current = (ti, 0) if ti >= 0 else None   # -1: the night's reference star, not a plan row
        self._cur_t = t if ti >= 0 else None
        self._check_stop()
        if t.spectrum and t.ra_hours is None:
            raise _Skip("a spectrum target needs its coordinates (the star is placed from them)")
        if t.end_utc and datetime.now(timezone.utc) >= _time(t.end_utc):
            raise _Skip("its end time has passed")
        if t.ephem:   # a moving object: where it is at the middle of the frames still to take
            span = sum(r.left * (r.exposure_s + PROJECT_GAP_S) for r in t.rows if r.enabled)
            pos = ephem_at(t.ephem, time.time() + span / 2)
            if pos is None:
                raise _Skip("outside its predicted path's times")
            t.ra_hours, t.dec_deg = pos
            self._note(f"{t.name}: following its predicted path: RA {pos[0]:.4f} h, Dec {pos[1]:+.3f} deg")
        if t.ra_hours is not None:
            now = astro.precess_from_j2000(t.ra_hours, t.dec_deg, astro.now())
            where = self.mount.describe_target(*now, t.name)
            h = self._height(t) if not t.spectrum else None
            if where["problem"]:
                # targets behind the trees in the east would end the plan and park it. Rising and only the local horizon in the way: back to it later
                if where.get("horizon_only") and h is not None and h[2] < 0 and ti >= 0:
                    self._later.add(id(t))
                    raise _Skip(f"not now: {where['problem']}; it is rising: back to it once it clears")
                raise _Skip(f"not now: {where['problem']}")
            if h is not None and h[0] < h[1]:   # under the target's own limit: not worth the Go To
                raise _Skip(self._too_low(ti, t, *h))
            why_moon = self._moon_in_the_way(t)
            if why_moon:
                raise _Skip(why_moon)
            if self._guiding and self.guide:
                self.step = "stopping guiding for the Go To"
                self.guide.guide(False)
                self._guiding = False
            if t.spectrum:
                self._spectrum_prepare(t)
            else:
                self._goto(t)
        back = self._turn_back.pop(id(t), None)
        if back is not None and not t.spectrum:
            self._turned.add(_angle_key(t))
            self._frame(t, back)
            self._goto(t)   # centred again at the panel's angle (and checked again: a second miss skips it)
        elif t.rotation_deg is not None and not t.spectrum:
            self._frame(t)
        tries = 0
        while True:
            try:
                self._image(ti, t)
                break
            except DeviceError as exc:
                if tries >= RECOVER_TRIES or not self._recoverable(t, exc):
                    if isinstance(exc, _GuideStart) and not self._no_guide:
                        # guiding would not start after every recovery: the frames go on unguided
                        self._guide_failed(t, str(exc), give_up=True)
                        continue
                    raise
                tries += 1
                self._recover(t, exc, tries)
        self._note(f"{t.name}: done")
        if t.spectrum and self.on_spectrum_done is not None:
            try:
                self.on_spectrum_done(t.name, t.group)
            except Exception as exc:  # noqa: BLE001 - the plan goes on
                self._note(f"{t.name}: the stack was not started ({exc})", "warn")

    @staticmethod
    def _recoverable(t: Target, exc: Exception) -> bool:
        """A camera or guiding connection lost mid-target (USB resets, a camera driver restart). Not the mount's own faults: those stop the plan as before."""
        text = str(exc).lower()
        return t.ra_hours is not None and not t.spectrum and not any(
            w in text for w in ("mount", "limit", "park", "horizon", "filter wheel"))

    def _recover(self, t: Target, exc: Exception, n: int) -> None:
        """Wait for the cameras, go back to the exact position of this target's frames (plate solved, within
        RECOVER_TOL_ARCMIN), then guiding starts again and the frames left are taken."""
        self._note(f"{t.name}: {exc}: recovering ({n} of {RECOVER_TRIES}): back to the same position", "warn")
        self._guiding = False
        if self.guide:
            try:
                self.guide.guide(False)
            except Exception:  # noqa: BLE001 - PHD2 may be the thing that went away
                pass
        end = time.monotonic() + RECOVER_WAIT_S
        while True:
            self._check_stop()
            if self._plan_over() or (t.end_utc and datetime.now(timezone.utc) >= _time(t.end_utc)):
                raise _Skip("its time ended while the connection was being recovered")
            try:
                self.camera.device()
                break
            except DeviceError:
                if time.monotonic() >= end:
                    raise DeviceError(f"the camera did not come back within {RECOVER_WAIT_S:.0f} s") from None
                self.step = f"{t.name}: waiting for the camera to come back"
                self.sleep(5.0)
        back = self._framed.get(id(t))
        self._goto(t, back_to=back)
        self._note(f"{t.name}: back at the position of its frames; carrying on" if back else
                   f"{t.name}: centred again (no earlier solve to return to); carrying on")

    def _image(self, ti: int, t: Target) -> None:
        # a spectrum's frames are short: guiding only when they are long enough to need it
        if self.plan.options.guide and self.guide and (not t.spectrum or
                                                       max((r.exposure_s for r in t.rows if r.left), default=0) > 5):
            if not self._no_guide:
                try:
                    self._start_guiding(t)
                except _GuideStart:
                    raise
                except DeviceError as exc:   # recovered first, then unguided
                    raise _GuideStart(str(exc)) from exc
        elif self.guide and not t.spectrum:
            self._keep_guide_camera_watching()
        self._since_dither = 0
        first = True
        if t.interleave:
            while t.left:
                for ri, r in enumerate(t.rows):
                    if r.left:
                        self._shoot(ti, ri, t, r, 1, first)
                        first = False
        else:
            # a count raised on the row in hand (or a gain change, which ends a batch after the frame in hand)
            # is taken in another batch; a count raised on a row already done is taken after the rest. A pass that
            # saved nothing does not repeat.
            while t.enabled and t.left:
                taken = 0
                for ri, r in enumerate(t.rows):
                    while r.left and t.enabled:
                        before = r.done
                        self._shoot(ti, ri, t, r, r.left, first)
                        first = False
                        taken += r.done - before
                        if r.done == before:
                            break
                if not taken:
                    break

    # ---------------------------------------------------------------- spectra (spectrakit)
    def _grating_slot(self, t: Target) -> int | None:
        slot = next((r.filter for r in t.rows if r.enabled and r.kind == "light" and r.filter), None)
        if slot is not None:
            return int(slot)
        names = ((self.wheel.status() if self.wheel is not None else {}) or {}).get("names") or []
        return next((i + 1 for i, n in enumerate(names) if GRATING.search(str(n or ""))), None)

    def _spectrum_prepare(self, t: Target) -> None:
        """spectrakit's procedure through AstroCave: centre, test frames, star to the edge, exposure set."""
        from spectrakit import capture, host as skhost  # noqa: PLC0415
        from .spectrum_host import AstroCaveHost, CentringFailed  # noqa: PLC0415
        if self.centerer is None or not self.centerer.status().get("available"):
            raise _Skip("a spectrum needs plate solving (to centre and place the star)")
        slot = self._grating_slot(t)
        if slot is None:
            raise _Skip("no grating in the filter wheel (name a slot SA200, or give the row its slot)")
        rows = [r for r in t.rows if r.enabled and r.kind == "light" and r.left]
        r0 = rows[0] if rows else Row()
        h = AstroCaveHost(self, slot, t.name, r0.gain, r0.offset, r0.binning)
        try:
            p = skhost.prepare(h, t.name, t.ra_hours, t.dec_deg, r0.exposure_s)
        except skhost.Stopped:
            raise _Aborted from None
        except CentringFailed as exc:
            raise _Skip(f"Go To or centring failed: {exc}") from None
        except capture.NoSpectrum as exc:
            raise _Skip(str(exc)) from None
        for r in rows:   # the test frame sets the exposure
            if r.filter in (None, slot) and r.exposure_s != p.exposure_s:
                self._note(f"{t.name}: exposure {r.exposure_s:g} s -> {p.exposure_s:g} s (from the test frame)")
                r.exposure_s = p.exposure_s
                r.filter = slot
        self._save()
        self.spectrum_last = {"target": t.name, **{k: v for k, v in vars(p).items() if k != "notes"}}

    def _reference(self, first: Target) -> None:
        """The night's reference star (spectrakit.reference), before the first spectrum target, near its altitude."""
        from spectrakit import reference  # noqa: PLC0415
        try:
            dev = self.mount.device()
            lat, lon = self.mount._site(dev)
            alt = None
            if first.ra_hours is not None:
                alt = self.mount.describe_target(*astro.precess_from_j2000(first.ra_hours, first.dec_deg, astro.now()),
                                                 check_horizon=False)["alt_deg"]
            star = reference.choose(lat, lon, alt, min_alt=max(30.0, self.mount.mcfg.min_goto_alt_deg),
                                    horizon=self.mount.horizon_alt)
        except Exception as exc:  # noqa: BLE001 - the reference never stops the plan
            self._note(f"reference star: not chosen ({exc})", "warn")
            return
        if star is None:
            self._note("reference star: none of the reference stars is high enough now", "warn")
            return
        r0 = next((r for r in first.rows if r.enabled and r.kind == "light"), Row())
        ref = Target(name=f"{star['name']} reference", ra_hours=star["ra_hours"], dec_deg=star["dec_deg"],
                     spectrum=True, group="Spectra reference",
                     rows=[Row(filter=r0.filter, exposure_s=0.1, count=self.plan.options.reference_frames,
                               gain=r0.gain, offset=r0.offset, binning=r0.binning)])
        self._note(f"reference star: {star['name']} ({star['type']}, mag {star['mag']}, altitude {star['alt_deg']:.0f} deg)")
        try:
            self._target(-1, ref)
        except _Skip as exc:
            self._note(f"reference star {star['name']}: {exc}", "warn")

    def _goto(self, t: Target, back_to: tuple[float, float] | None = None) -> None:
        """Go To and centre the target; ``back_to`` (J2000) returns to where its frames were taken, held closer."""
        if t.center and self.centerer is not None and self.centerer.status().get("available"):
            # the target's own first filter before the centring frame (after a restart the wheel can be on
            # its start-up filter, the focus for UV/IR, and the centring frame gets "not enough stars")
            first = next((r.filter for r in t.rows if r.enabled and r.kind == "light" and r.filter), None)
            if first is not None and self.wheel is not None:
                try:
                    self._set_filter(int(first))
                except DeviceError as exc:
                    self._note(f"{t.name}: filter {first} before centring: {exc}", "warn")
            self._focus_before_solving(t)
            self._geo_belt_note(t)
            self.step = f"{t.name}: Go To and centring" if back_to is None else \
                f"{t.name}: back to the position of its frames"
            ra, dec = back_to or (t.ra_hours, t.dec_deg)
            run = self.centerer.center(ra, dec, t.name, confirm=True, wait=True,
                                       tolerance_arcmin=None if back_to is None else RECOVER_TOL_ARCMIN)
            self._check_stop()
            if run.state == "cancelled":
                raise _Aborted
            if run.state != "done":
                if not run.tries and "plate solve" not in str(run.error or "").lower():
                    raise _Skip(f"Go To failed: {run.error}")   # the Go To itself failed (the mount is not there)
                self._note(f"{t.name}: centring failed ({run.error}); imaging where the Go To put it", "warn")
            solved = run.result if run.state == "done" else (run.tries[-1] if run.tries else None)
            if solved and back_to is None:
                self._framed[id(t)] = (float(solved["ra_hours"]), float(solved["dec_deg"]))
            if self.on_centred is not None and solved:
                try:
                    warn = self.on_centred(t.name, solved)
                    if warn:
                        self._note(warn, "warn")
                except TargetMismatch as exc:
                    raise _Skip(str(exc)) from None
                except Exception as exc:  # noqa: BLE001 - a check never stops the plan
                    log.warning("centred hook: %s", exc)
            if solved and solved.get("rotation_deg") is not None:
                self._check_angle(t, float(solved["rotation_deg"]))
                try:
                    self.camera.last_angle = {"target": t.name, "rotation_deg": float(solved["rotation_deg"])}
                except AttributeError:
                    pass
            return
        self.step = f"{t.name}: Go To"
        op = self.mount.goto(t.ra_hours, t.dec_deg, confirm=True, label=t.name, j2000=True, wait=True)
        self._check_stop()
        if op.state == "cancelled":
            raise _Aborted
        if op.state != "done":
            raise _Skip(f"Go To failed: {op.error or op.step}")

    def _geo_belt_note(self, t: Target) -> None:
        """A target in the geostationary belt gets its trails in nearly every long frame: say so."""
        try:
            d = self.mount.describe_target(t.ra_hours, t.dec_deg, t.name, check_horizon=False)
        except Exception:  # noqa: BLE001 - only a note
            return
        if d.get("geo_belt"):
            self._note(f"{t.name}: {d['note']}", "warn")

    def _focus_before_solving(self, t: Target) -> None:
        """Focus on the target's stars before its plate solve: always at the plan's first target, and later when the
        filter or the temperature has moved enough. The Go To comes first (stars to focus on), the solve after."""
        if self.focus_first is None:
            return
        if not self._focused_in_run and not self.plan.options.focus_at_start:
            self._note(f"{t.name}: no autofocus at the start (the plan says keep the focus as it is)")
            self._focused_in_run = True
            return
        why = "the plan's first target: focus before plate solving" if not self._focused_in_run else \
            (self.refocus_due() if self.refocus_due is not None else "")
        if not why:
            return
        if not self._focused_in_run and self.focus_holds is not None:
            held = self.focus_holds()
            if held:   # focus first only if it needs it
                self._note(f"{t.name}: no autofocus needed ({held}); plate solving")
                self._focused_in_run = True
                return
        self.step = f"{t.name}: Go To (to focus first)"
        op = self.mount.goto(t.ra_hours, t.dec_deg, confirm=True, label=t.name, j2000=True, wait=True)
        self._check_stop()
        if op.state == "cancelled":
            raise _Aborted
        if op.state != "done":
            raise _Skip(f"Go To failed: {op.error or op.step}")
        self.step = f"{t.name}: autofocus before plate solving ({why})"
        self._note(f"{t.name}: autofocus first ({why})")
        problem = self.focus_first(t.name)
        self._check_stop()
        if problem:
            self._note(f"{t.name}: autofocus did not finish ({problem}); plate solving anyway", "warn")
        else:
            self._focused_in_run = True

    def _frame(self, t: Target, angle: float | None = None) -> None:
        """Turn the camera to the target's sky angle (or ``angle``), before guiding (an off-axis guider turns with
        it)."""
        angle = t.rotation_deg if angle is None else angle
        if self.rotator is None or self.rotator.find() is None:
            self._note(f"{t.name}: camera angle {angle:g} deg asked for, but there is no rotator", "warn")
            return
        if self._guiding and self.guide:
            self.step = "stopping guiding to turn the camera"
            self.guide.guide(False)
            self._guiding = False
        self.step = f"{t.name}: turning the camera to {angle:g} deg on the sky"
        try:
            run = self.rotator.frame(angle, confirm=True, wait=True)
        except DeviceError as exc:
            self._note(f"{t.name}: framing not done ({exc}); imaging at the current angle", "warn")
            return
        self._check_stop()
        if run.state == "cancelled":
            raise _Aborted
        if run.state != "done":
            self._note(f"{t.name}: framing failed ({run.error}); imaging at the current angle", "warn")
            return
        # the centring solve's CAMANGLE (before the turn) can differ from where the camera
        # sits: the angle the frames carry is the one the framing solve found, after the turn
        tries = getattr(run, "tries", None) or []
        last = tries[-1] if tries else None
        got = last.get("sky_deg") if isinstance(last, dict) else None
        try:
            self.camera.last_angle = {"target": t.name, "rotation_deg": float(got if got is not None else angle)}
        except AttributeError:
            pass

    def _keep_guide_camera_watching(self) -> None:
        """A plan without guiding: keep the guide camera looping anyway, so its recorder watches the field for
        crossings all the way through (otherwise something crossing the field while PHD2 is stopped is
        never recorded). Never stops the plan: a guide camera that will not loop is only logged."""
        try:
            if self.guide.phase() in ("off", "looping", "calibrating", "settling", "guiding"):
                return
            self.guide.loop(True)
            self._note("guide camera looping (no guiding in this plan): it watches for anything crossing")
        except Exception as exc:  # noqa: BLE001 - the imaging goes on without it
            log.info("guide camera not looping for the plan: %s", exc)

    def _start_guiding(self, t: Target) -> None:
        if self.guide.phase() in ("guiding", "settling"):
            self._guiding = True
            return
        if self.guide_cal is not None and self.guide_cal.needed():  # PHD2 uncalibrated near the pole
            def show(text: str) -> None:
                self.step = f"{t.name}: {text}"
            self.guide_cal.run_here(resume_guiding=True, progress=show, cancelled=self._stop.is_set)
            self._check_stop()
            self._guiding = True
            return
        self.step = f"{t.name}: starting guiding"
        why = self.guide.guide_and_settle(300.0, self._stop.is_set)   # retries a stalled calibration once
        self._check_stop()
        if why:
            raise DeviceError(f"guiding did not start on {t.name}: {why}")
        self._guiding = True

    def _set_filter(self, slot: int) -> None:
        cur = self.wheel.status()
        if cur.get("slot") == slot and not cur.get("moving"):
            return
        self.wheel.set_slot(slot)
        end = time.monotonic() + 90
        while time.monotonic() < end:
            self._check_stop()
            st = self.wheel.status()
            if st.get("slot") == slot and not st.get("moving"):
                break
            self.sleep(0.3)
        else:
            raise DeviceError(f"the filter wheel did not reach slot {slot}")
        self.sleep(0.5)  # let a filter focus offset start
        end = time.monotonic() + 60
        while self.focuser is not None and time.monotonic() < end:
            try:
                if not self.focuser.status().get("moving"):
                    break
            except DeviceError:
                break
            self.sleep(0.3)

    def _sync_live(self) -> str:
        """After an edit (a raised count would otherwise never be taken by the batch in hand), the batch in hand takes the row's count as it is now. A changed gain / offset ends the batch
        after the frame in hand; the row goes on at the new one. Returns what happened, for the edit's answer."""
        live = self._live
        if live is None:
            return ""
        t, r, cap, base, gain, offset = live
        if cap.state in ("done", "failed", "aborted") or not t.enabled:
            return ""   # over (the runner takes any frames left), or skipped (the frame hook ends it, "skipped by you")
        g, o, _ = self.controls(r)
        if (g, o) != (gain, offset):
            cap.count = max(cap.saved, cap.index)
            return (f"{t.name}: the frame in hand finishes at gain {gain} / offset {offset}; the rest of the row is "
                    f"taken at gain {g} / offset {o}")
        want = (r.count - base) if r.enabled else 0
        new = max(want, cap.saved)
        if new != cap.count:
            cap.count = new
            return f"{t.name}: the run in hand now takes {max(0, r.count - r.done)} more frame(s) of this row"
        return ""

    def controls(self, r: Row) -> tuple[int | None, int | None, bool]:
        """The gain and offset a row is taken at. A light row that gives none gets the rig's
        default ([camera] light_gain / light_offset, 100 / 50), never whatever the camera had last. Third: True when
        a default filled a gap."""
        if r.kind != "light":
            return r.gain, r.offset, False
        cc = self.cfg.camera
        g = r.gain if r.gain is not None else getattr(cc, "light_gain", None)
        o = r.offset if r.offset is not None else getattr(cc, "light_offset", None)
        return g, o, (r.gain is None and g is not None) or (r.offset is None and o is not None)

    def _shoot(self, ti: int, ri: int, t: Target, r: Row, n: int, first: bool) -> None:
        self._check_stop()
        if ti >= 0:
            ti = self._index_of(t)   # where it is in the plan now (it may have been moved)
        self.current = (ti, ri) if ti >= 0 else None
        if r.filter is not None:
            self.step = f"{t.name}: filter slot {r.filter}"
            self._set_filter(r.filter)
        gain, offset, by_default = self.controls(r)
        self.step = f"{t.name}: {r.kind} {r.exposure_s:g} s × {n}" + (f", gain {gain}" if gain is not None else "")
        self._skip_reason = ""
        if by_default and (id(r), gain, offset) not in self._default_noted:
            self._default_noted.add((id(r), gain, offset))
            self._note(f"{t.name}: no gain/offset in the row: taken at the rig's default, gain {gain} / offset {offset}")
        cap: Capture = self.camera.expose(r.exposure_s, r.kind, gain, offset, r.binning, save="autorun",
                                          target=t.name, count=n, run_before=first, group=t.group)
        self._caps.add(cap.id)
        # the batch in hand, so an edit of this row's count or gain reaches it (not for interleave: one frame)
        self._live = None if t.interleave else (t, r, cap, r.done, gain, offset)
        before = 0
        last_t = None   # frame-to-frame gaps inside one exposure run (the projection's overhead)
        while cap.state not in ("done", "failed", "aborted"):  # count frames as they are saved
            if cap.saved != before:
                r.done += cap.saved - before
                self._shot_n += cap.saved - before
                self._shot_s += (cap.saved - before) * r.exposure_s
                now_m = time.monotonic()
                if last_t is not None:
                    gap = (now_m - last_t) / max(1, cap.saved - before) - r.exposure_s
                    self._gaps.append(max(0.0, gap))
                    del self._gaps[:-40]
                last_t = now_m
                before = cap.saved
                self._save()
            self.sleep(0.2)
        self._live = None
        self._shot_n += cap.saved - before
        self._shot_s += (cap.saved - before) * r.exposure_s
        r.done += cap.saved - before
        self._caps.discard(cap.id)
        self._save()
        if cap.state == "aborted":
            if self._skip_reason:
                raise _Skip(self._skip_reason)
            raise _Aborted
        if cap.state == "failed":
            raise DeviceError(f"{t.name}: {cap.error}")

    def _before_frame(self, dev: str, cap: Capture) -> bool:
        """Camera hook before each Autorun frame: end conditions and dithering for this sequence's frames."""
        if cap.id not in self._caps or self.current is None:
            return False
        t = self._cur_t if self._cur_t is not None else self.plan.targets[self.current[0]]
        why = ""
        if not t.enabled:   # skipped by the user while it was being taken: the frame in hand was kept
            why = "skipped by you"
        elif self._plan_over():
            # setting the stop flag here would finish a plan that reached its end time mid-target as
            # "stopped by request" and never run its end action (left tracking, unparked). A skip ends
            # the target; the loop then sees the end time and finishes the plan as done.
            why = "the plan's end time has passed"
        elif t.end_utc and datetime.now(timezone.utc) >= _time(t.end_utc):
            why = "its end time has passed"
        elif t.ra_hours is not None:
            limit = t.min_alt_deg if t.min_alt_deg is not None else self.mount.mcfg.min_goto_alt_deg
            ra, dec = astro.precess_from_j2000(t.ra_hours, t.dec_deg, astro.now())
            d = self.mount.describe_target(ra, dec, check_horizon=False)
            alt, hz = d["alt_deg"], self.mount.horizon_alt(d["az_deg"]) if self.mount.horizon_alt else 0.0
            if alt < limit:
                why = self._too_low(self.current[0], t, alt, limit, float(d.get("ha_hours") or 0.0))
            elif alt < hz:
                why = f"it went behind the local horizon (altitude {alt:.0f} deg, horizon {hz:.0f} deg)"
        if why:
            self._skip_reason = why
            raise _Aborted
        o = self.plan.options
        if o.dither_every and self._guiding and self.guide and self._since_dither >= o.dither_every and not t.spectrum:
            was_step = self.step
            self.step = f"{t.name}: dithering"
            cap.state, cap.note = "dithering", f"moving the guide star {o.dither_px:g} px, then waiting for guiding to settle"
            try:
                self.guide.dither(o.dither_px)
                problem = self.guide.wait_settled(120.0, self._stop.is_set)
                if problem and problem != "cancelled":
                    self._note(f"dither did not settle ({problem}); carrying on", "warn")
            except DeviceError as exc:
                self._note(f"dither refused ({exc}); carrying on", "warn")
            finally:
                cap.state, cap.note = "ready", ""
                # otherwise the step says "dithering" for the next minutes of frames (long after PHD2 has settled),
                # and the plan looks stuck
                if self.step == f"{t.name}: dithering":
                    self.step = was_step
            self._since_dither = 0
        if self._guiding and self.guide and not t.spectrum:
            self._guiding_back(t)
        self._since_dither += 1
        return False

    GUIDE_GIVE_UP = 2   # failed guiding starts in a run before the rest of the plan goes unguided

    def _guide_failed(self, t: Target, why: str, give_up: bool = False) -> None:
        """A guide camera reset by USB every few seconds gives "PHD2 found no guide star", while the main camera's
        frames can still be sharp. Guiding that will not start is a warning, never the end of the plan: a start that fails after every recovery
        (back to the frames' position, guiding again) leaves the rest of the plan unguided (no dithering); a restart
        before a frame that fails is tried again later, and after GUIDE_GIVE_UP of them the rest runs unguided."""
        self._guide_fails += 1
        self._guiding = False
        if self.guide:
            try:
                self.guide.guide(False)
            except Exception:  # noqa: BLE001 - PHD2 or its camera may be the thing that went away
                pass
        if give_up or self._guide_fails >= self.GUIDE_GIVE_UP:
            self._no_guide = True
            self._note(f"{t.name}: {why}: guiding failed {self._guide_fails} times: the rest of the plan runs "
                       "unguided (frames kept; check the guide camera and its USB)", "warn")
        else:
            self._note(f"{t.name}: {why}: imaging unguided; guiding is tried again at the next target", "warn")

    LOST_GRACE_S = 10.0   # PHD2 often finds its star again by itself

    def _guiding_back(self, t: Target) -> None:
        """A dither that never settles leaves PHD2 in "lost", and the next frame would be taken unguided, while a
        fresh start of guiding locks in about 30 s. Before each frame of a guided plan, guiding
        that is lost or stopped is started again (a fresh star) and settled. Warns only: never stops the plan."""
        try:
            ph = self.guide.phase()
            end = time.monotonic() + self.LOST_GRACE_S
            while ph == "lost" and time.monotonic() < end and not self._stop.is_set():
                time.sleep(1.0)
                ph = self.guide.phase()
        except Exception as exc:  # noqa: BLE001 - only a check
            log.info("guide phase before a frame: %s", exc)
            return
        if ph not in ("lost", "stopped", "looping"):
            return
        was_step = self.step
        self.step = f"{t.name}: guiding {ph}: starting it again"
        self._note(f"{t.name}: guiding was {ph} before a frame: starting it again on a fresh star", "warn")
        try:
            why = self.guide.guide_and_settle(300.0, self._stop.is_set)
            if why and why != "cancelled":
                self._guide_failed(t, f"guiding did not settle again ({why})")
            elif not why:
                self._note(f"{t.name}: guiding back")
        except DeviceError as exc:
            self._guide_failed(t, f"guiding would not start again ({exc})")
        finally:
            if self.step == f"{t.name}: guiding {ph}: starting it again":
                self.step = was_step

    def _end(self) -> None:
        o = self.plan.options
        try:
            if self._guiding and self.guide and o.end_action != "none":
                self.guide.guide(False)
                self._guiding = False
            if o.end_action == "tracking_off":
                self.mount.set_tracking(False)
                self._note("tracking off")
            elif o.end_action == "park":
                # the plan was imaging, so the roof is open: Park may go by Home (the short, known way)
                op = self.mount.park(wait=True, roof_open=True)
                self._note(f"park: {op.state} {op.error}", "info" if op.state == "done" else "bad")
            if o.cooler_off_at_end:
                if self.cooler_held():   # only a person turns a held cooler off
                    self._note("cooler left on: it is held on (only you turn it off)")
                else:
                    self.camera.set_cooler(False)
                    self._note("camera cooler off")
        except Exception as exc:  # noqa: BLE001
            self._note(f"end of plan: {exc}", "bad")

    def projection(self, targets: list | None = None, visited: set | None = None, later: set | None = None) -> dict:
        """When the plan will be done (start and projected end): the frames left, target by target from the one in hand, each frame its exposure plus the time between
        frames as measured this run (download, dither, Go To, centring: about 12 s a frame until 5 frames are in),
        each target stopped at its own end time and the whole at the plan's. Rough: weather and retries are not in it.

        Start/stop times on each object, and the consequences of moving one: ``targets`` is
        each target's times (taken ones as they were, the rest projected in the plan's order) and what is wrong with
        them: below its altitude limit or behind the trees during its turn, cut off by its own or the plan's end time.
        ``targets``/``visited``/``later`` given: an edited copy of the plan (the dry run of an edit)."""
        o, now = self.plan.options, datetime.now(timezone.utc)
        tl = self.plan.targets if targets is None else targets
        live = self.state in ("running", "waiting")
        visited = (self._visited if live else set()) if visited is None else visited   # idle: last night's run is over
        later = (self._later if live else set()) if later is None else later
        start = _time(o.start_utc) if (self.state == "waiting" or not live) and o.start_utc else None
        t = max(now, start) if start else now
        began = _time(self.started_utc) if self.started_utc and live else None
        per = PROJECT_GAP_S
        # an overhead of (time since the run began - exposure) / frames would let the first autofocus, Go To and
        # plate solve (~9 min over 5 frames) make every frame look 2 min dearer, so later targets would wrongly
        # "not fit". The overhead comes from the gaps between frames of one exposure run (median of the last 40).
        gaps = sorted(getattr(self, "_gaps", []) or [])
        if self.state == "running" and len(gaps) >= 3:
            per = min(600.0, max(2.0, gaps[len(gaps) // 2]))
        cur = self._cur_t if live else None
        site = self._site_now()
        pend = _time(o.end_utc) if o.end_utc else None
        rows, capped = [], ""
        def frames_s(tg) -> float:
            return sum(r.left * (r.exposure_s + per) for r in tg.rows if r.enabled)
        def info(k, tg, state, a, b, warn) -> dict:
            tm = self._times.get(id(tg), {}) if live else {}
            return {"index": k, "name": tg.name, "state": state, "start_utc": a.strftime("%Y-%m-%dT%H:%M:%SZ") if a else "",
                    "end_utc": b.strftime("%Y-%m-%dT%H:%M:%SZ") if b else "", "taken_start_utc": tm.get("start", ""),
                    "taken_end_utc": tm.get("end", ""), "left": tg.left, "warnings": warn}
        # 1. the one in hand: from now for the rest of its frames
        order = []
        if cur is not None and any(x is cur for x in tl):
            order.append(cur)
        # 2. the ones not taken yet, in the plan's order; 3. the risers it comes back to
        order += [x for x in tl if x is not cur and id(x) not in visited]
        order += [x for x in tl if x is not cur and id(x) in visited and id(x) in later]
        for k, tg in enumerate(tl):
            if any(x is tg for x in order):
                continue
            tm = self._times.get(id(tg), {}) if live else {}
            rows.append(info(k, tg, "skipped" if not tg.enabled else "taken" if id(tg) in visited else "nothing left",
                             _time(tm.get("start", "")), _time(tm.get("end", "")), []))
        for tg in order:
            k = next(n for n, x in enumerate(tl) if x is tg)   # by identity: two panels may be equal field by field
            if not tg.enabled:
                rows.append(info(k, tg, "skipped", None, None, [])); continue
            if not tg.left:
                rows.append(info(k, tg, "done", None, None, [])); continue
            a = t
            dur = frames_s(tg)
            end = _time(tg.end_utc) if tg.end_utc else None
            warn = []
            b = a + timedelta(seconds=dur)
            if end and b > end:
                warn.append(f"its own end time ({tg.end_utc[11:16]}Z) stops it before all its frames")
                b = max(a, end)
                capped = capped or f"{tg.name} stops at its end time"
            if pend and b > pend:
                warn.append("the plan's end time comes first: not all its frames fit" if a < pend else "does not fit before the plan's end")
                b = max(a, min(b, pend))
            warn += self._sky_warnings(tg, a, b, site)
            rows.append(info(k, tg, "now" if tg is cur else "later" if id(tg) in later else "ahead", a, b, warn))
            t = b
        if pend and t > pend:
            t, capped = pend, "the plan's end time"
        rows.sort(key=lambda r: r["index"])
        return {"start_utc": self.started_utc if began else (o.start_utc or ""),
                "end_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "seconds_left": max(0, round((t - now).total_seconds())),
                "seconds_per_gap": round(per, 1), "capped_by": capped, "targets": rows}

    def _site_now(self) -> tuple[float, float] | None:
        try:
            return self.mount._site(self.mount.device())
        except Exception:  # noqa: BLE001 - no mount: times without the sky check
            return None

    def _sky_warnings(self, tg, a: datetime, b: datetime, site) -> list[str]:
        """Below its altitude limit, or behind the local horizon (trees), at any point of its turn (each 10 min)."""
        if site is None or tg.ra_hours is None:
            return []
        lat, lon = site
        limit = tg.min_alt_deg if tg.min_alt_deg is not None else self.mount.mcfg.min_goto_alt_deg
        low = hidden = None
        n = max(1, int((b - a).total_seconds() // 600))
        for i in range(n + 1):
            when = a + (b - a) * (i / n)
            alt, az = astro.altaz_j2000(tg.ra_hours, tg.dec_deg, when, lat, lon)
            hz = self.mount.horizon_alt(az) if self.mount.horizon_alt else 0.0
            if alt < limit and low is None:
                low = (when, alt)
            elif alt >= limit and alt < hz and hidden is None:
                hidden = (when, alt, hz)
        out = []
        # twilight makes frames shallower (about 0.3-0.5 mag from
        # Sun -18° to -12°, much more after), and a bright Moon near the target washes it out
        dawn = moon = None
        for i in range(n + 1):
            when = a + (b - a) * (i / n)
            sra, sdec = astro.sun_radec(when)
            salt, _ = astro.altaz_j2000(sra, sdec, when, lat, lon)
            if salt > -18 and dawn is None:
                dawn = (when, salt)
            if moon is None:
                m = astro.moon(when)
                malt, _ = astro.altaz_j2000(m["ra"], m["dec"], when, lat, lon)
                sep = astro.separation_deg(tg.ra_hours, tg.dec_deg, m["ra"], m["dec"])
                need = MOON_SEP_MIN_DEG + MOON_SEP_PER_LIT * m["illumination"]
                if malt > MOON_DOWN_DEG and sep < need:
                    moon = (when, sep, m["illumination"], need)
        if dawn:
            out.append(f"twilight from {dawn[0].strftime('%H:%MZ')} (Sun {dawn[1]:.0f}°): shallower frames"
                       if dawn[0] > a else f"in twilight when its turn comes (Sun {dawn[1]:.0f}°): shallower frames")
        if moon and not tg.moon_ok:
            out.append(f"the Moon {moon[1]:.0f}° away and {moon[2]:.0%} lit from {moon[0].strftime('%H:%MZ')} "
                       f"(needs {moon[3]:.0f}°): passed over if so when its turn comes, unless narrowband or "
                       "\"shoot even with the Moon\"")
        if low:
            out.append(f"below its {limit:.0f}° limit from {low[0].strftime('%H:%MZ')} ({low[1]:.0f}°)" if low[0] > a
                       else f"below its {limit:.0f}° limit when its turn comes ({low[1]:.0f}°)")
        if hidden:
            out.append(f"behind the trees/horizon from {hidden[0].strftime('%H:%MZ')} ({hidden[1]:.0f}°, horizon {hidden[2]:.0f}°)")
        return out

    def edit(self, ops: list, dry_run: bool = False) -> dict:
        """Reorder, skip or delete targets, and see the consequences; the plan resyncs with the edit. ``ops``, applied in turn:
        {"op": "move", "index": i, "to": j} | {"op": "enabled", "index": i, "enabled": bool} | {"op": "delete", "index": i}.
        Allowed while the plan runs or waits: the run takes the new order from its next target; a skip of the target in
        hand ends it after the frame in hand; that target cannot be deleted (skip it), nor one with frames from this run.
        ``dry_run``: nothing changes; the answer is the projection with the edit (the consequences)."""
        import copy
        with self._lock:
            live = self.running()
            old = list(self.plan.targets)
            tl = copy.deepcopy(old) if dry_run else list(old)
            twin = {id(o): c for o, c in zip(old, tl)}   # an original's stand-in in the working list
            cur = self._cur_t if live else None
            end_utc = None   # the plan's new end time, when an "end" op gives one
            notes: list[str] = []   # when each change applies, said plainly
            start_utc = None   # the plan's new start time, when a "start" op gives one
            for op in ops if isinstance(ops, list) else []:
                kind = str(op.get("op", ""))
                if kind == "add":   # the advisor's plan changes add targets too, also while it runs
                    one = plan_from_dict({"name": "added", "targets": [op.get("target") or {}], "options": {}})
                    check(one)
                    self._fill_purposes(one.targets)
                    at = op.get("at")
                    j = len(tl) if at in (None, "") else max(0, min(len(tl), int(at)))
                    here = twin.get(id(cur), cur) if live and cur is not None else None
                    k = next((n for n, x in enumerate(tl) if x is here), -1) if here is not None else -1
                    if j <= k:
                        j = k + 1   # never before the target in hand
                    tl.insert(j, one.targets[0])
                    continue
                if kind == "end":   # also "+N minutes" or "until dawn", applied live
                    end_utc = self._resolve_end(op, end_utc)
                    continue
                if kind == "start":   # earlier by N minutes, or at dusk (before the run starts)
                    if self.state == "running":
                        raise ConfigError("the plan has already started: its start time cannot change now")
                    start_utc = self._resolve_start(op, start_utc)
                    continue
                try:
                    i = int(op.get("index"))
                except (TypeError, ValueError):
                    raise ConfigError("each edit needs the target's index") from None
                if not 0 <= i < len(tl):
                    raise ConfigError(f"no target {i + 1} in the plan")
                tg = tl[i]
                orig = next((o for o in old if twin[id(o)] is tg), tg)   # the plan's own target behind a copy
                if kind in ("frames", "controls") and live:   # say plainly when it applies
                    if orig is cur:
                        notes.append(f"{tg.name} is being taken now: the change reaches the run in hand")
                    elif id(orig) in self._later:
                        notes.append(f"{tg.name}: the change applies when it is tried again later tonight")
                    elif id(orig) in self._visited:
                        notes.append(f"{tg.name} was already taken in this run: the change applies the next time the "
                                     "plan runs, not tonight")
                    else:
                        notes.append(f"{tg.name}: the change applies when its turn comes")
                if kind == "frames":   # a light row's frame count; never below the frames already taken
                    try:
                        n = int(op.get("count"))
                    except (TypeError, ValueError):
                        raise ConfigError("frames needs a count") from None
                    rows = [r for r in tg.rows if r.kind == "light"]
                    if op.get("row") not in (None, ""):
                        rows = [tg.rows[int(op["row"])]] if 0 <= int(op["row"]) < len(tg.rows) else []
                    if not rows:
                        raise ConfigError(f"{tg.name} has no such row")
                    for r in rows:
                        if not 1 <= n <= 2000:
                            raise ConfigError("a row's frames must be 1-2000")
                        r.count = max(n, r.done)
                    continue
                if kind == "controls":   # a row's gain / offset (null = the rig's default for lights)
                    rows = [r for r in tg.rows if r.kind == "light"]
                    if op.get("row") not in (None, ""):
                        rows = [tg.rows[int(op["row"])]] if 0 <= int(op["row"]) < len(tg.rows) else []
                    if not rows:
                        raise ConfigError(f"{tg.name} has no such row")
                    if "gain" not in op and "offset" not in op:
                        raise ConfigError("controls needs gain and/or offset")
                    vals = {}
                    for k in ("gain", "offset"):
                        if k in op:
                            v = op[k]
                            if v is not None:
                                try:
                                    v = int(v)
                                except (TypeError, ValueError):
                                    raise ConfigError(f"{k} must be a whole number") from None
                                if not 0 <= v <= 1000:
                                    raise ConfigError(f"{k} must be 0-1000")
                            vals[k] = v
                    for r in rows:
                        for k, v in vals.items():
                            setattr(r, k, v)
                    continue
                if kind == "move":
                    j = max(0, min(len(tl) - 1, int(op.get("to", i))))
                    tl.insert(j, tl.pop(i))
                elif kind == "enabled":
                    tg.enabled = bool(op.get("enabled"))
                elif kind == "delete":
                    if live and orig is cur:
                        raise ConfigError(f"{tg.name} is being taken now: skip it instead (it ends after the frame in hand)")
                    if live and self._times.get(id(orig), {}).get("start"):
                        raise ConfigError(f"{tg.name} has frames from tonight: skip it instead (kept for the night's report)")
                    tl.pop(i)
                else:
                    raise ConfigError("an edit is add, move, enabled, delete, frames, controls, end or start")
            if not tl:
                raise ConfigError("that would leave the plan empty")
            import copy as _copy
            opts = _copy.deepcopy(self.plan.options) if dry_run else self.plan.options
            if end_utc is not None:
                if opts.end_utc and end_utc:   # targets that stopped at the plan's old end move with it
                    for tg in tl:
                        if tg.end_utc == opts.end_utc:
                            tg.end_utc = end_utc
                opts.end_utc = end_utc
            if start_utc is not None:
                opts.start_utc = start_utc
            # what the run has taken, in the working list's terms (the copies stand for the originals in a dry run)
            visited = {id(twin[id(o)]) for o in old if id(o) in self._visited}
            later = {id(twin[id(o)]) for o in old if id(o) in self._later}
            if dry_run:
                saved_cur, times, saved_opts = self._cur_t, self._times, self.plan.options
                self._cur_t = twin.get(id(cur)) if cur is not None else None
                self._times = {id(twin[id(o)]): times[id(o)] for o in old if id(o) in times}
                self.plan.options = opts   # the projection reads the plan's end time
                try:
                    p = self.projection(tl, visited, later)
                finally:
                    self._cur_t, self._times, self.plan.options = saved_cur, times, saved_opts
                return {"dry_run": True, "plan": asdict(Plan(name=self.plan.name, targets=tl, options=opts)),
                        "projection": p, "notes": notes}
            self.plan.targets[:] = tl
            if cur is not None and self.current:
                self.current = (self._index_of(cur), self.current[1])
            self._save()
            synced = self._sync_live() if live else ""
            if synced:
                notes.append(synced)
        names = ", ".join(f"{o.get('op')} {o.get('index')}" if o.get("index") is not None else
                          f"{o.get('op')} {(end_utc if o.get('op') == 'end' else start_utc) or 'none'}" for o in ops)
        if live:
            self._note(f"plan edited while running ({names}): the run follows the new order from its next target")
        log.info("plan edited (%s)", names)
        if live and notes:
            self._note("; ".join(notes))
        return {"dry_run": False, "plan": asdict(self.plan), "projection": self.projection(), "notes": notes}

    def _resolve_end(self, op: dict, prev: str | None) -> str:
        """An "end" op's new plan end: {end_utc} (exact, "" = no end), {add_min: N} (N minutes later than the end
        now, or than the projected end when there is none; N < 0 ends sooner) or {at: "dawn"} (the twilight setting's
        dawn, from the app; "twilight": nautical (default) or astronomical). Called under the lock."""
        given = [k for k in ("end_utc", "add_min", "at") if op.get(k) not in (None, "")]
        if len(given) > 1:
            raise ConfigError("an end change takes one of end_utc, add_min or at")
        if "add_min" in given:
            try:
                n = float(op["add_min"])
            except (TypeError, ValueError):
                raise ConfigError("add_min must be a number of minutes") from None
            if not -720 <= n <= 720 or n == 0:
                raise ConfigError("add_min must be between -720 and 720 minutes, not 0")
            base = _time(prev) if prev else _time(self.plan.options.end_utc)
            if base is None:
                base = _time(self.projection().get("end_utc") or "") or datetime.now(timezone.utc)
            new = base + timedelta(minutes=n)
        elif "at" in given:
            if str(op["at"]).lower() != "dawn":
                raise ConfigError('an end change\'s "at" is "dawn"')
            if self.dawn_dusk is None:
                raise ConfigError("dawn is not known here")
            new = self.dawn_dusk(str(op.get("twilight") or "nautical"))[1]
        else:
            text = str(op.get("end_utc") or "")
            if text:
                _time(text)   # a bad time is refused here
            return text
        if new <= datetime.now(timezone.utc) + timedelta(minutes=1):
            raise ConfigError(f"that end ({new.strftime('%H:%MZ')}) is already past")
        return new.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _resolve_start(self, op: dict, prev: str | None) -> str:
        """A "start" op's new plan start: {start_utc} (exact, "" = at once), {earlier_min: N} (N minutes before the
        start now; negative = later) or {at: "dusk"} (the twilight setting's dusk, or now when it is already dark).
        A start in the past means at once. Called under the lock."""
        given = [k for k in ("start_utc", "earlier_min", "at") if op.get(k) not in (None, "")]
        if len(given) > 1:
            raise ConfigError("a start change takes one of start_utc, earlier_min or at")
        if "earlier_min" in given:
            try:
                n = float(op["earlier_min"])
            except (TypeError, ValueError):
                raise ConfigError("earlier_min must be a number of minutes") from None
            if not -720 <= n <= 720 or n == 0:
                raise ConfigError("earlier_min must be between -720 and 720 minutes, not 0")
            base = _time(prev) if prev else _time(self.plan.options.start_utc)
            if base is None:
                raise ConfigError("the plan has no start time to move: give start_utc or at dusk")
            new = base - timedelta(minutes=n)
        elif "at" in given:
            if str(op["at"]).lower() != "dusk":
                raise ConfigError('a start change\'s "at" is "dusk"')
            if self.dawn_dusk is None:
                raise ConfigError("dusk is not known here")
            new = self.dawn_dusk(str(op.get("twilight") or "nautical"))[0]
        else:
            text = str(op.get("start_utc") or "")
            if text:
                _time(text)
            return text
        return new.strftime("%Y-%m-%dT%H:%M:%SZ")

    def status(self) -> dict:
        total = sum(r.count for t in self.plan.targets if t.enabled for r in t.rows if r.enabled)
        left = sum(t.left for t in self.plan.targets)
        secs = sum(r.left * r.exposure_s for t in self.plan.targets if t.enabled for r in t.rows)
        return {"plan": asdict(self.plan), "state": self.state, "step": self.step, "error": self.error,
                "current": list(self.current) if self.current else None, "frames_total": total,
                "frames_left": left, "seconds_left": round(secs), "log": self.log[-15:],
                "started_utc": self.started_utc, "finished_utc": self.finished_utc,
                "projection": self.projection(),
                "angle_warnings": self.angle_warnings(), "sky_readings": list(self.sky_readings),
                # each row's gain / offset as taken (a light row's gap filled by the rig's default)
                "controls": [[dict(zip(("gain", "offset", "default"), self.controls(r))) for r in t.rows]
                             for t in self.plan.targets]}
