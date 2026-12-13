"""Sun watch: wait on the Sun for a clear spell and take it. The camera is on all the time; when the Sun comes out
and stays bright for some seconds, that starts the rest of the Sun session.

Started once a day with the user's words (filter on, guide scope capped, roof open: solar mode's confirmation). The
scope goes to the Sun and the camera watches it with cheap, slow live video (the sky watch in suncentre: how bright
the disk is against the clear Sun lately, and how much of it is covered). Under an even overcast the disk can look
whole and, against the last few minutes, "bright": so the watch also keeps the clear Sun's own brightness (per ms
of exposure, from whole-disk readings, across days) and a spell must be bright against that too. When the disk stays bright AND whole for
``hold_s`` seconds a session runs: centre (which measures north on the Sun), a whole-disk recording, then a spot box
round the darkest spot. Then back to watching, no sooner than ``every_min`` later.

It stops at the end time, when the Sun gets low (``min_alt_deg``) or goes behind the trees, when solar mode ends, after
``max_recordings`` (0: no limit, the default), or on any failure; then (``park_at_end``) it parks the way Park always goes from the Sun: Home
first, then the park position. A stop by the user leaves the mount as it is (tracking the Sun).

The day's window is the end, not a count (a fixed count could stop a watch while the Sun was still clear of the
horizon line). The watch ends when the
Sun's lower limb is below the local horizon line (Sky > Horizon) and stays below it until the Sun is lower than
``min_alt_deg`` (a dip behind one tree with a gap after it is waited out). ``max_recordings`` is only a cap now.

Nothing here moves the mount but the Go To the Sun at the start, centring's small moves and the park at the end.

Focus drifts as the focuser warms over a watch (47 -> 58 F has been seen): when the focuser's
temperature has moved ``refocus_change_f`` (F) since the last focus, the next clear spell
first runs Focus the Sun (limb, then the sunspot zoom), then its session. Never during a recording: only between
sessions, on a clear Sun. Each refocus (time, position, temperature) is kept in ``focus_log`` for the Sun log.
"""

from __future__ import annotations

from typing import Callable

import json
import math
import re
import logging
import threading
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic

log = logging.getLogger(__name__)

GLANCE_S = 2.0          # how often the watch looks at the latest reading
TREES_STOP_S = 300.0    # behind the trees this long: the day is over for this spot
CENTRE_FAILS = 3        # centring failed this many times in a row (not cloud): stop
LOG_KEEP = 60
VIDEO_STALL_S = 20.0    # the watching video's frame count still this long: frozen, restart it
VIDEO_GAP_S = 3 * GLANCE_S + 4.0   # checks further apart than this: the watch was busy elsewhere
TRACK_RETRY_S = 60.0    # a mount found not tracking: turned back on at most this often
NO_DISK_S = 60.0         # bright but no whole disk measured this long: the disk is off the frame, centre (search)
FIND_RETRY_S = 600.0     # a find that did not centre: not tried again for this long
FOCUS_BACK_STEPS = 100   # after a failed refocus the focuser must be this close to where it started
REFOCUS_RETRY_S = 600.0  # a refocus that failed (cloud, no spot): not tried again for this long
RECENTRE_ARCMIN = 3.0     # a session's centring further off than this: centre again
RECENTRE_TRIES = 2
BUSY_WAIT_S = 180.0    # the camera busy with something else this long: the watch stops
REF_KEEP = 60           # whole-disk readings kept (per kind of reading) for the clear Sun's own brightness
REF_RANK = 0.9          # the clear Sun: this quantile of them (an odd frame read 3x too bright is ignored)
REF_EVERY_S = 60.0      # a session once ran through cirrus at 63 % of the level 17 min earlier, read "bright and
#                         whole". So one whole reading a minute joins the clear Sun's level (after the first REF_MIN),
#                         so it spans about an hour, not the last 2 minutes that a slow cirrus fade dragged down
EXTINCTION_MAG = 0.2    # ... and each reading is put to the zenith (this many magnitudes per airmass, generous for
#                         hazy H-alpha), so a low morning Sun is not judged against noon's
REF_MIN = 10            # fewer whole readings than this: only the sky watch's "clear lately" counts
SUN_RADIUS_DEG = 0.27   # the lower limb: this far below the Sun's centre
LINE_CHECK_S = 30.0     # how often the watch checks the Sun against the horizon line
LINE_STEP_S = 300.0     # the rest of the day, looked at in steps this long
LINE_AHEAD_S = 12 * 3600.0
EARLY_S = 420.0          # scopes should be in place 5-7 min beforehand: a watch may
                         # start this long before the Sun reaches min_alt_deg; it goes to the Sun, centres once, and
                         # records nothing until the Sun is up there
START_AHEAD_S = 2 * 3600.0  # without this, a start was refused while the Sun was still low or under the tree
                         # line, and had to be retried by hand: a watch may be started up to this long before the Sun
                         # is clear (above min_alt_deg and the horizon line). It waits on the rig, goes to the Sun
                         # EARLY_S before it clears, and retries a Go To the horizon check refuses until it clears
GOTO_RETRY_S = 30.0       # a Go To refused by the horizon check: tried again this often
GOTO_GRACE_S = 900.0      # ... until this long after the Sun should have cleared
MERIDIAN_WORDS = "meridian limit"   # the flip guard's words when it stops a centring frame (flip.py)
MERIDIAN_WAIT_S = 900.0   # a centring refused at the meridian limit waits this long at most for the flip
MERIDIAN_RETRY_S = 30.0   # ... asking for it again this often (the flip needs the Sun a little past the meridian)
NO_READING_ALERT_S = 600.0   # no reading of the Sun this long with the live video on: tell the user
USER_CLEAR_S = 1800.0     # a clear disk the user can see may still read "partly behind trees" and
#                           make the watch wait for min_alt_deg: the user's "go now" says the Sun is clear. For this long it
#                           counts over min_alt_deg, the horizon line and the disk's covered test (brightness still
#                           tells cloud)
LINE_SLACK_DEG = 1.0      # a learned tree line can be ~1 deg high, with the Sun in full view on it. A Go To the line refuses while the Sun's
                          # centre is within this of the line goes anyway; the watch's own look at the Sun (bright disk,
                          # trees) then decides, as it does all day


MISSED = "deg from the target"   # mount.py's words for a Go To that ended off target
RECOVERABLE = (MISSED, "Sun not in the field")   # a miss or a search miss: never a park


def _centred_arcmin(text: str) -> float | None:
    """'centred: 8.9 arcmin from the middle; ...' -> 8.9 (None when the centring's words carry no offset)."""
    m = re.search(r"centred: ([0-9.]+) arcmin", text or "")
    return float(m.group(1)) if m else None


@dataclass
class WatchSettings:
    hold_s: float = 15.0          # bright and whole this long: a clear spell, not a gap of a second or two
    bright: float = 0.8           # "bright": this share of the clear Sun lately (the sky watch's brightness)
    max_covered: float = 0.03     # "whole": at most this share of the disk covered (cloud edge, branches)
    frames: int = 300             # the whole-disk recording
    spot_box_frames: int = 3000   # then a spot box (0: none); at 125 fps about 24 s
    prom_frames: int = 0          # then a prominence recording, the disk overexposed (0: none)
    prom_picture: bool = True     # a prominence picture (promview.py) from each prominence recording
    prom_factor: float = 4.0      # ... at this many times the watch's exposure (e.g. 1.6 ms -> 6.4 ms)
    every_min: float = 10.0       # sessions at least this far apart
    max_recordings: int = 0       # a cap (0: none); the day's window ends the watch
    min_alt_deg: float = 12.0     # lower than this: stop (seeing, and the trees)
    park_at_end: bool = True
    video_exposure_ms: float = 4.37   # the watching video AND the recordings: a clear Sun's exposure at gain 0 (a small
    # refractor, white light; set per rig: an H-alpha scope ~1.6)
    video_fps: int = 2
    refocus_change_f: float = 5.0   # the focuser's temperature moved this much (F) since the last focus: refocus
    start_focus_steps: int = 100    # the focuser this far from the last Sun focus at the start: focus first
    # between sessions (0: never)

    def check(self) -> None:
        if not 5 <= self.hold_s <= 120 or not 0.3 <= self.bright <= 1.0 or not 0 <= self.max_covered <= 0.3:
            raise ConfigError("hold 5-120 s; bright 0.3-1 of the clear Sun; covered 0-0.3")
        if not 50 <= self.frames <= 5000 or not 0 <= self.spot_box_frames <= 10000:
            raise ConfigError("recording 50-5000 frames; spot box 0-10000 frames")
        if not (self.prom_frames == 0 or 50 <= self.prom_frames <= 5000) or not 1.5 <= self.prom_factor <= 20:
            raise ConfigError("prominence recording 0 (none) or 50-5000 frames, at 1.5-20 times the exposure")
        if not 0 <= self.every_min <= 240 or not 0 <= self.max_recordings <= 500 or not 0 <= self.min_alt_deg <= 60:
            raise ConfigError("every 0-240 min; 0-500 recordings (0: no limit); lowest Sun 0-60 deg")
        if not 0.03 <= self.video_exposure_ms <= 100 or not 1 <= self.video_fps <= 10:
            raise ConfigError("watching video 0.03-100 ms at 1-10 frames a second")
        if not 0 <= self.start_focus_steps <= 100000:
            raise ConfigError("start focus steps: 0-100000 (0: never focus at the start)")
        if not 0 <= self.refocus_change_f <= 30:
            raise ConfigError("refocus after 0-30 F of temperature change (0: never)")


class Rig(Protocol):
    """What the watch drives (the app wires the real services; the tests a fake)."""

    def confirm_solar(self) -> None: ...                 # the user's words: solar mode on (raises if refused)
    def solar_active(self) -> bool: ...
    def sun_alt(self) -> float: ...
    # optional: def sun_alt_at(self, t: float) -> float | None   (the Sun's altitude at a time; for an early start)
    def goto_sun(self, ignore_horizon: bool = False) -> None: ...   # unpark if parked, Go To, wait; raises on failure
    def watch_video(self, exposure_ms: float, fps: int) -> None: ...   # cheap live video on (if it is not)
    def video_frames(self) -> int | None: ...   # frames the live video has delivered (None: video off)
    def restart_video(self, exposure_ms: float, fps: int) -> None: ...   # stop it and start it again
    def reading(self) -> dict: ...   # {"fresh", "brightness", "covered", "state", "why", "level", "kind"}
    def centre(self) -> tuple[bool, str]: ...             # (centred, what happened); waits
    def record(self, frames: int, box: dict | None = None, factor: float = 1.0,
               kind: str | None = None) -> dict: ...   # waits: {"state", "file", "written", "fps", "error"}
    def spot_box(self) -> dict: ...
    def park(self) -> tuple[bool, str]: ...               # Home first, then park; waits
    # optional: the focuser's temperature (C, None if it has none) and its position; Focus the Sun
    def focuser(self) -> dict: ...                        # {"position", "temperature_c"}
    def focus(self, near: bool = False) -> tuple[bool, str]: ...   # Focus the Sun (limb, then the spot zoom); waits
    def focus_back(self, position: int) -> None: ...      # optional: the focuser back to a position (in steps); waits
    def busy(self) -> str: ...   # optional: what the user started that holds the camera ("" when nothing): wait for it
    # optional: for each time (unix s) the Sun's (alt, az) and the horizon line's alt there; None: no
    # site or no line known
    def sun_and_line(self, times: list[float]) -> list[tuple[float, float, float]] | None: ...
    # optional: the meridian flip now (the app's flip, the same as the page's Flip now);
    # waits for it. (flipped, what happened); refused while the Sun is not far enough past the meridian
    def meridian_flip(self) -> tuple[bool, str]: ...


def _f(c: float) -> float:
    return c * 9 / 5 + 32


def _utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t if t is not None else time.time()))


class SunWatch:
    def __init__(self, state_dir: Path, rig: Rig, clock=time.time, sleep=time.sleep) -> None:
        self.rig, self.clock, self.sleep = rig, clock, sleep
        self._early_until, self._early_centred = 0.0, False   # an early start
        self._go_now = False   # the next Go To goes past the learned horizon line
        self._user_clear_until = 0.0   # the user sees the Sun clear (go now) until then
        self._busy_since: float | None = None
        self.on_over: Callable[[int], None] | None = None   # the run is over (recordings made): the Sun log
        self._space_told = False
        self.on_alert: Callable[[str], None] | None = None   # the page + the phone (set by the app)
        self._noread_since: float | None = None
        self._noread_told = False
        self.path = state_dir / "sunwatch.json"
        self.settings = WatchSettings()
        try:
            d = json.loads(self.path.read_text())
            known = {f.name for f in fields(WatchSettings)}
            self.settings = WatchSettings(**{k: v for k, v in (d.get("settings") or {}).items() if k in known})
            self.settings.check()
            self.refs = {str(k): [float(x) for x in v][-REF_KEEP:] for k, v in (d.get("refs") or {}).items()}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, ConfigError) as exc:
            log.warning("sun watch: ignoring unreadable %s: %s", self.path.name, exc)
            self.settings = WatchSettings()
        if not hasattr(self, "refs"):
            self.refs: dict[str, list[float]] = {}
        self._refs_saved = 0.0
        self._ref_at: dict[str, float] = {}   # when a reading last joined each kind's clear level
        self.state, self.step, self.error = "off", "", ""
        self.end_utc, self.started_utc, self.finished_utc, self.stopped_why = "", "", "", ""
        self.recordings: list[dict] = []
        self.focus_log: list[dict] = []   # {"utc", "kind": "start"|"refocus"|"failed", "position", "temperature_f", ...}
        # the last good Sun focus (any run, or Focus the Sun by hand), kept over restarts
        self.focus_file = state_dir / "sun_focus.json"
        try:
            self.last_focus: dict = json.loads(self.focus_file.read_text())
        except (OSError, ValueError):
            self.last_focus = {}
        self._focus_first = ""
        self._focus_c: float | None = None   # the focuser's temperature at the last focus (or the watch's start)
        self._refocus_after = 0.0
        self.log: list[dict] = []
        self._bright_since: float | None = None
        self._next_ok = 0.0
        self._trees_since: float | None = None
        self._line_checked, self._line_why = -1e18, ""
        self._vid: tuple[int | None, float] = (None, 0.0)   # the live video's frame count, and since when
        self._vid_checked = 0.0   # when the video was last checked
        self._track_tried = 0.0   # when tracking was last found off and turned back on
        self._track_off_since: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ the page
    def _save(self) -> None:
        write_atomic(self.path, json.dumps({"settings": asdict(self.settings), "refs": self.refs}, indent=1))

    def update_settings(self, changes: dict) -> dict:
        known = {f.name: f.type for f in fields(WatchSettings)}
        bad = sorted(set(changes) - set(known))
        if bad:
            raise ConfigError(f"unknown setting(s): {', '.join(bad)}")
        try:
            new = WatchSettings(**{**asdict(self.settings), **changes})
            for f in fields(WatchSettings):   # the page sends text: back to each setting's type
                v = getattr(new, f.name)
                setattr(new, f.name, (v if isinstance(v, bool) else str(v).lower() in ("1", "true", "on", "yes"))
                        if f.type in ("bool", bool) else int(float(v)) if f.type in ("int", int) else float(v))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"bad setting: {exc}") from exc
        new.check()
        self.settings = new
        self._save()
        self.recheck_early()
        return self.status()

    def recheck_early(self) -> None:
        """Lowering min_alt_deg or the horizon line must not leave a stale "in place early: recordings start in N min"
        that only a stop and restart clears: a watch waiting in place works
        out again when the Sun clears, from the settings and horizon line as they are now. Also called by the app
        after a horizon line change."""
        if not self.running() or self._early_until <= self.clock():
            return
        try:
            at = self._clear_at()
        except Exception as exc:  # noqa: BLE001 - keep the wait as it was
            log.debug("sun watch: recheck: %s", exc)
            return
        if at is not None and at < self._early_until:
            self._early_until = at if at > self.clock() else 0.0
            self._note("settings or horizon line changed: recordings start " + (
                "now" if not self._early_until else f"at {_utc(self._early_until)[11:16]} UTC"))

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def go_now(self) -> dict:
        """The user's "go now" with the Sun in view (when the learned tree line would refuse it): the watch's Go To
        goes at once, past the local horizon line (never past the mount's altitude limit)."""
        if not self.running():
            raise DeviceError("the Sun watch is not on")
        self._go_now = True
        self._user_clear_until = self.clock() + USER_CLEAR_S
        if self._early_until > self.clock():   # waiting in place for min_alt_deg: the user sees it, record now
            self._early_until = 0.0
        self._note(f"go now (the user sees the Sun clear): the Go To goes past the local horizon line, and for "
                   f"{USER_CLEAR_S / 60:.0f} min the watch takes the user's word over {self.settings.min_alt_deg:.0f} "
                   "deg, the horizon line and the disk's covered test")
        return self.status()

    def _user_says_clear(self) -> bool:
        """The user's "go now" (the Sun seen clear) still counts."""
        return self.clock() < self._user_clear_until

    def start(self, confirm: bool, end_utc: str = "", go_now: bool = False) -> dict:
        """``confirm``: the user said "filter on, guide scope capped, roof open" (today). ``end_utc``: stop then.
        ``go_now``: the user sees the Sun clear: the Go To goes now, past the learned horizon line."""
        if not confirm:
            raise DeviceError('the Sun watch needs the words: "filter on, guide scope capped, roof open"')
        if self.running():
            raise DeviceError("the Sun watch is already on")
        end = None
        if end_utc:
            try:
                end = datetime.fromisoformat(end_utc.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ConfigError("end time as YYYY-MM-DDTHH:MM:SSZ") from exc
            if end.tzinfo is None:
                end = end.replace(tzinfo=timezone.utc)
            if end.timestamp() <= self.clock():
                raise ConfigError("the end time has passed")
        self._early_until = 0.0
        self._go_now = bool(go_now)
        self._user_clear_until = self.clock() + USER_CLEAR_S if go_now else 0.0
        clear_at = self._clear_at()
        if clear_at is None and not self._go_now:
            raise DeviceError(f"the Sun is lower than {self.settings.min_alt_deg:.0f} deg or behind the horizon line, "
                              f"and not clear of them within {START_AHEAD_S / 3600:.0f} hours (a watch may start up "
                              f"to {START_AHEAD_S / 3600:.0f} hours before; it waits and goes to the Sun "
                              f"{EARLY_S / 60:.0f} minutes before it clears)")
        if clear_at is not None and clear_at > self.clock():
            self._early_until = clear_at
        if self._go_now:
            self._early_until = 0.0
        why = "" if self._go_now else self._behind_line_for_the_day()
        if why:
            raise DeviceError(why)
        self.rig.confirm_solar()
        self._stop.clear()
        self.state, self.step, self.error, self.stopped_why = "starting", "Go To the Sun", "", ""
        self.end_utc = _utc(end.timestamp()) if end else ""
        self.started_utc, self.finished_utc = _utc(self.clock()), ""
        self.recordings, self._bright_since, self._next_ok, self._trees_since = [], None, 0.0, None
        self._early_centred = False
        self._space_told = False   # the full-drive alert: once per watch
        self._busy_since = None
        self._line_checked, self._line_why = -1e18, ""
        self._vid = (None, 0.0)
        self.focus_log, self._focus_c, self._refocus_after = [], None, 0.0
        self._no_disk_since, self._find_after = None, 0.0
        self._noread_since, self._noread_told = None, False
        self._thread = threading.Thread(target=self._run, name="sun-watch", daemon=True)
        self._thread.start()
        return self.status()

    def _clear_at(self) -> float | None:
        """When the Sun is clear: above min_alt_deg and (when a horizon line is known) its lower limb above the line.
        Now (or the clock) when it already is; None when not within START_AHEAD_S or unknown and low now."""
        now = self.clock()
        line_ok = lambda a, h: h is None or a - SUN_RADIUS_DEG >= h   # noqa: E731
        times = [now + k for k in range(0, int(START_AHEAD_S) + 1, 30)]
        get = getattr(self.rig, "sun_and_line", None)
        path = None
        if get is not None:
            try:
                path = get(times)
            except Exception as exc:  # noqa: BLE001 - no line: altitude only
                log.debug("sun watch: horizon line: %s", exc)
        if path:
            for t, (a, _z, h) in zip(times, path):
                if a >= self.settings.min_alt_deg and line_ok(a, h):
                    return t
            return None
        if self.rig.sun_alt() >= self.settings.min_alt_deg:
            return now
        at = getattr(self.rig, "sun_alt_at", None)
        if at is None:
            return None
        for t in times:
            try:
                a = at(t)
            except Exception:  # noqa: BLE001
                return None
            if a is not None and a >= self.settings.min_alt_deg:
                return t
        return None

    def _wait_then_goto(self) -> str:
        """Wait on the rig until EARLY_S before the Sun clears, then Go To the Sun; a Go To refused by the
        horizon check is tried again until the Sun clears. Returns why the watch stopped while waiting ("" = on the
        Sun)."""
        go_at = self._early_until - EARLY_S
        while self.clock() < go_at and not self._go_now:
            why = self._why_stop()
            if why:
                return why
            left = go_at - self.clock()
            self.state = "waiting"
            self.step = (f"waiting for the Sun: goes to it at {time.strftime('%H:%M', time.localtime(go_at))}, "
                         f"{EARLY_S / 60:.0f} min before it clears the trees and {self.settings.min_alt_deg:.0f} deg")
            self.sleep(min(GLANCE_S * 5, max(1.0, left)))
        noted = False
        while True:
            why = self._why_stop()
            if why:
                return why
            # The watch must not slew while the user's Centre is still moving the mount. One owner of
            # the mount: wait for a Centre or Focus started by hand, and when it has centred the Sun, adopt it
            held_by = self._users_job()
            if held_by:
                self.step = f"waiting: {held_by} (started by hand) is moving the mount; the Go To waits for it"
                self.sleep(GLANCE_S)
                continue
            adopt = getattr(self.rig, "centred_recently", None)
            try:
                if adopt is not None and adopt():
                    self._note("the Sun is already centred (a Centre just finished): no Go To needed")
                    return ""
            except Exception:  # noqa: BLE001 - go to it as usual
                pass
            self.step = "Go To the Sun"
            past = self._go_now
            try:
                self.rig.goto_sun(ignore_horizon=True) if past else self.rig.goto_sun()
                if past:
                    self._go_now = False
                    if self.rig.sun_alt() >= self.settings.min_alt_deg or self._user_says_clear():
                        self._early_until = 0.0   # in view (the user, or within the line's slack): record when bright
                return ""
            except DeviceError as exc:
                if MISSED in str(exc):
                    # A slew can end a few deg short (the mount's pointing, not the Sun); it must not park.
                    # The search finds it; the watch never ends on it
                    self._note(f"the Go To ended off the Sun ({exc}): searching for it (Centre)", "warn")
                    self.step = "searching for the Sun (the Go To ended off it)"
                    try:
                        ok, text = self.rig.centre()
                        self._note(f"search after the Go To: {'centred' if ok else text}",
                                   "info" if ok else "warn")
                    except Exception as exc2:  # noqa: BLE001 - the watch looks again as it goes
                        self._note(f"search after the Go To: {exc2}", "warn")
                    return ""
                if "refusing the goto" not in str(exc) or self.clock() > self._early_until + GOTO_GRACE_S:
                    raise
                self._go_now = False   # a Go To past the line refused all the same (altitude): wait like any other
                short = self._short_of_line() if "horizon" in str(exc) and not past else None
                if short is not None and short <= LINE_SLACK_DEG:
                    self._note(f"the Sun is {max(short, 0):.1f} deg under the learned horizon line, within its "
                               f"{LINE_SLACK_DEG:.0f} deg: going to it anyway; the watch looks at the disk itself",
                               "warn")
                    self._go_now = True
                    continue
                if not noted:
                    noted = True
                    self._note(f"Go To waits for the Sun to clear the horizon line ({exc})")
                self.step = f"waiting for the Sun to clear the trees: Go To again in {GOTO_RETRY_S:.0f} s"
                self.sleep(GOTO_RETRY_S)

    def _short_of_line(self) -> float | None:
        """How far the Sun's centre is under the horizon line now (deg; <= 0: on or above it). None: no line known."""
        get = getattr(self.rig, "sun_and_line", None)
        try:
            p = get([self.clock()]) if get is not None else None
        except Exception:  # noqa: BLE001 - no line: no slack
            return None
        if not p or p[0][2] is None:
            return None
        return float(p[0][2]) - float(p[0][0])

    def _reaches_min_alt(self) -> float | None:
        """When the Sun (rising) reaches min_alt_deg, if within EARLY_S; None otherwise or when not known."""
        at = getattr(self.rig, "sun_alt_at", None)
        if at is None:
            return None
        now = self.clock()
        for k in range(0, int(EARLY_S) + 1, 15):
            try:
                a = at(now + k)
            except Exception:  # noqa: BLE001
                return None
            if a is not None and a >= self.settings.min_alt_deg:
                return now + k
        return None

    def stop(self) -> dict:
        """The user's stop: the mount stays as it is (tracking the Sun); a recording under way finishes."""
        self._stop.set()
        return self.status()

    def status(self) -> dict:
        return {"state": self.state, "step": self.step, "error": self.error, "settings": asdict(self.settings),
                "end_utc": self.end_utc, "started_utc": self.started_utc, "finished_utc": self.finished_utc,
                "stopped_why": self.stopped_why, "recordings": list(self.recordings), "log": self.log[-15:],
                "focus_log": list(self.focus_log), "last_focus": dict(self.last_focus),
                "bright_for_s": round(self.clock() - self._bright_since, 1) if self._bright_since else 0.0,
                "next_session_utc": _utc(self._next_ok) if self._next_ok > self.clock() else ""}

    # ------------------------------------------------------------------ the watch
    def brightness(self, r: dict) -> float:
        """How bright the disk is now: the sky watch's (against the clear Sun lately) and, with enough whole-disk
        readings of the same kind, against the clear Sun's own level; the lower of the two."""
        b = float(r.get("brightness") or 0.0)
        kind, level = r.get("kind"), r.get("level")
        if not kind or level is None:
            return b
        whole = r.get("covered") is not None and r["covered"] <= self.settings.max_covered
        refs = self.refs.setdefault(str(kind), [])
        level = float(level) * self._to_zenith()
        due = len(refs) < REF_MIN or self.clock() - self._ref_at.get(str(kind), -1e18) >= REF_EVERY_S
        if whole and r.get("fresh") and level > 0 and due:
            self._ref_at[str(kind)] = self.clock()
            refs.append(level)
            del refs[:-REF_KEEP]
            if self.clock() - self._refs_saved > 300:
                self._refs_saved = self.clock()
                try:
                    self._save()
                except OSError:
                    pass
        if len(refs) < REF_MIN:
            return b
        ref = sorted(refs)[int(REF_RANK * (len(refs) - 1))]
        return min(b, level / ref) if ref > 0 else b

    def _to_zenith(self) -> float:
        """How much brighter the Sun would read overhead (EXTINCTION_MAG per airmass, Kasten-Young); 1 if unknown."""
        try:
            alt = float(self.rig.sun_alt())
        except Exception:  # noqa: BLE001 - no position: as read
            return 1.0
        if alt <= 1.0:
            return 1.0
        x = 1.0 / (math.sin(math.radians(alt)) + 0.50572 * (alt + 6.07995) ** -1.6364)
        return 10 ** (0.4 * EXTINCTION_MAG * (x - 1.0))

    def _prom_picture(self, path: str, rec: dict) -> None:
        """The prominence picture, made automatically from the recording (promview.py), made in the
        background so the next session is never late; noted, and kept with the session's record."""
        if not self.settings.prom_picture:
            return

        def run() -> None:
            try:
                from . import promview  # noqa: PLC0415
                out = promview.make(Path(path))
                rec["prom_picture"] = out["tif"]
                self._note(f"prominence picture: {Path(out['png']).name} ({out['used']} of {out['frames']} frames)")
            except Exception as exc:  # noqa: BLE001 - a picture that cannot be made never stops the watch
                self._note(f"prominence picture not made: {exc}", "warn")

        threading.Thread(target=run, name="prom-picture", daemon=True).start()

    def _note(self, text: str, level: str = "info") -> None:
        with self._lock:
            self.log = (self.log + [{"utc": _utc(self.clock()), "text": text, "level": level}])[-LOG_KEEP:]
        (log.warning if level == "bad" else log.info)("sun watch: %s", text)

    def _why_stop(self) -> str:
        s = self.settings
        if self._stop.is_set():
            return "stopped by the user"
        if self.end_utc and self.clock() >= datetime.fromisoformat(self.end_utc.replace("Z", "+00:00")).timestamp():
            return "the end time"
        if not self.rig.solar_active():
            return "solar mode ended"
        alt = self.rig.sun_alt()
        if alt < s.min_alt_deg and self.clock() >= self._early_until and not self._user_says_clear():
            return f"the Sun is low ({alt:.1f} deg)"
        if s.max_recordings and len(self.recordings) >= s.max_recordings:
            return f"{len(self.recordings)} recordings taken"
        if self.clock() - self._line_checked >= LINE_CHECK_S:
            self._line_checked = self.clock()
            self._line_why = self._behind_line_for_the_day()
        if self._line_why and not self._user_says_clear():
            return self._line_why
        if self._trees_since is not None and not self._user_says_clear() \
                and self.clock() - self._trees_since >= TREES_STOP_S:
            return "the Sun has gone behind the trees"
        return ""

    def _behind_line_for_the_day(self) -> str:
        """Why the day is over at the horizon line ("" when it is not, or no line is known): the Sun's lower limb is
        below the line now and stays below it until the Sun is lower than min_alt_deg."""
        get = getattr(self.rig, "sun_and_line", None)
        if get is None:
            return ""
        now = self.clock()
        times = [now + i * LINE_STEP_S for i in range(int(LINE_AHEAD_S / LINE_STEP_S) + 1)]
        try:
            path = get(times)
        except Exception as exc:  # noqa: BLE001 - no line known: the other stops still hold
            log.debug("sun watch: horizon line: %s", exc)
            return ""
        if not path:
            return ""
        alt, az, line = path[0]
        if alt - SUN_RADIUS_DEG >= line:
            return ""
        prev = alt
        for a, _z, h in path[1:]:
            # Before sunrise every point is low, and stopping at the first low one would call
            # the day over at dawn (refusing the 2 h early start); only a low point with the Sun going DOWN ends it
            if a < self.settings.min_alt_deg and a < prev:
                break
            prev = a
            if a - SUN_RADIUS_DEG >= h:
                return ""   # behind a tree for now: clear of the line again later today
        return f"the Sun has gone behind the horizon line for the day (az {az:.0f}, line {line:.1f} deg, Sun {alt:.1f} deg)"

    def _run(self) -> None:
        s = self.settings
        park = False
        try:
            why = self._wait_then_goto()
            if why:
                self.stopped_why = why
                self.state = "ended"
                return
            self._focus_mark("start")
            self._focus_first = self._first_focus_why()
            if self._focus_first:
                self._note(f"{self._focus_first}: Focus the Sun at the first clear spell")
            self._note("on the Sun: watching")
            fails = 0
            while True:
                s = self.settings   # changes made during the watch count from here on
                why = self._why_stop()
                if why:
                    self.stopped_why = why
                    # The setting as it is now (a change during the watch counts), not as it was at start
                    park = why != "stopped by the user" and self.settings.park_at_end
                    break
                self.state = "watching"
                if self.clock() < self._early_until:
                    # in place early: one centring try, then wait; recordings start at min_alt_deg
                    if not self._early_centred:
                        self._early_centred = True
                        try:
                            ok_c, text = self.rig.centre()
                            self._note(f"in place early: {'centred' if ok_c else 'not centred yet (' + text + ')'}")
                        except Exception as exc:  # noqa: BLE001 - the watch centres again once it starts
                            self._note(f"in place early: centring not done ({exc})")
                    left = self._early_until - self.clock()
                    self.step = (f"in place early: recordings start in {max(0, left) / 60:.0f} min, when the Sun "
                                 f"reaches {s.min_alt_deg:.0f} deg")
                    self.sleep(min(GLANCE_S * 5, max(GLANCE_S, left)))
                    continue
                held_by = self._users_job()
                if held_by:   # otherwise Centre by hand fails "camera busy" when the watch restarts its video
                    self.step = f"paused: {held_by} (started by hand) has the camera"
                    self._bright_since = self._no_disk_since = None
                    self.sleep(GLANCE_S)
                    continue
                try:
                    self.rig.watch_video(s.video_exposure_ms, s.video_fps)
                except DeviceError as exc:
                    # A still taken by another tool can make the video start fail ("the camera is busy"),
                    # which would stop and park the whole watch. A busy camera is waited out
                    if "busy" not in str(exc) or self.clock() - (self._busy_since or self.clock()) > BUSY_WAIT_S:
                        raise
                    if self._busy_since is None:
                        self._busy_since = self.clock()
                        self._note(f"the camera is busy ({exc}): waiting for it")
                    self.step = "waiting: the camera is busy with something else"
                    self.sleep(GLANCE_S * 2)
                    continue
                self._busy_since = None
                self._check_video(s)
                self._check_tracking()
                r = self.rig.reading()
                now = self.clock()
                self._trees_since = (self._trees_since or now) if r.get("state") == "trees" else None
                ok = bool(r.get("fresh")) and r.get("covered") is not None \
                    and (r["covered"] <= s.max_covered or self._user_says_clear()) and self.brightness(r) >= s.bright
                if self._off_frame(r, now):
                    continue
                if not ok:
                    if self._bright_since is not None:
                        self._note(f"the clear spell ended after {now - self._bright_since:.0f} s"
                                   + (f" ({r['why']})" if r.get("why") else ""))
                    self._bright_since = None
                    self.step = "waiting for the Sun: " + (r.get("why") or "no reading yet")
                    self._no_reading(r, now)
                    self.sleep(GLANCE_S)
                    continue
                self._noread_since, self._noread_told = None, False
                if self._bright_since is None:
                    self._bright_since = now
                held = now - self._bright_since
                if held < s.hold_s or now < self._next_ok:
                    self.step = (f"bright and whole for {held:.0f} s" if held < s.hold_s else
                                 f"clear; the next session at {_utc(self._next_ok)[11:16]} UTC")
                    self.sleep(GLANCE_S)
                    continue
                self._refocus_if_warmed()
                self._note(f"bright and whole for {held:.0f} s: a session")
                done, fail = self._session()
                self._bright_since = None
                if fail:
                    fails += 1
                    if fails >= CENTRE_FAILS:
                        raise DeviceError(f"centring failed {fails} times in a row: {fail}")
                else:
                    fails = 0
                if done:
                    self._next_ok = self.clock() + s.every_min * 60
            self.state = "ended"
        except Exception as exc:  # noqa: BLE001 - reported on the page; the mount is parked below
            self.state, self.error = "failed", str(exc)
            self.stopped_why = f"failed: {exc}"
            # The setting as it is now: park_at_end may have been turned off during the watch (reading it once,
            # at the start, parked after a camera drop all the same)
            park = self.settings.park_at_end
            if any(w in str(exc) for w in RECOVERABLE):
                # Never park on a miss or a search that did not find the Sun; the mount
                # stays where it is (tracking) for the user to nudge or Centre
                park = False
                self._note("not parking: the Sun was only missed (pointing), the mount stays tracking here", "warn")
            self._note(f"stopped: {exc}", "bad")
        finally:
            self.step = self.stopped_why
            self._note(f"Sun watch over ({self.stopped_why}); {len(self.recordings)} recording(s)")
            if park:
                self.step = "parking (Home first)"
                try:
                    okp, text = self.rig.park()
                    self._note(f"park: {text}", "info" if okp else "bad")
                except Exception as exc:  # noqa: BLE001
                    self._note(f"park: {exc}", "bad")
                self.step = self.stopped_why
            self.finished_utc = _utc(self.clock())
            if self.on_over is not None:
                try:
                    self.on_over(len(self.recordings))
                except Exception as exc:  # noqa: BLE001 - the log is extra
                    self._note(f"the Sun log was not started: {exc}", "bad")

    def _no_reading(self, r: dict, now: float) -> None:
        """The watch can wait a long time on "waiting for the Sun: no reading yet" with the live video on (the Sun
        behind bare treetops, for example). No reading of the disk for NO_READING_ALERT_S while the video runs is
        told once (page + phone), with what the user can do. The watch goes on as it was."""
        if r.get("why") or r.get("fresh") or self.rig.video_frames() is None:
            self._noread_since, self._noread_told = None, False
            return
        self._noread_since = self._noread_since or now
        if self._noread_told or now - self._noread_since < NO_READING_ALERT_S:
            return
        self._noread_told = True
        text = (f"Sun watch: no reading of the Sun for {(now - self._noread_since) / 60:.0f} min with the live video "
                "on. It may be behind trees, dimmed by cloud, or off the frame. Look at the live video; Stop the Sun "
                "watch or Park if it will not come back. The watch goes on.")
        self._note(text, "warn")
        if self.on_alert is not None:
            try:
                self.on_alert(text)
            except Exception as exc:  # noqa: BLE001 - told in the log either way
                log.info("sun watch: alert not sent: %s", exc)

    def _space_alert(self, why: str) -> None:
        """A full drive must not be told only in the watch's log. Once per watch, the page and the
        phone are told when a recording is refused for space or goes to the Pi's card because the drive is full."""
        low = why.lower()
        if self._space_told or not ("gb free" in low or "nearly full" in low):
            return
        self._space_told = True
        text = f"Sun watch: the data drive is (nearly) full: {why}. Move old days off the drive. The watch goes on."
        self._note(text, "warn")
        if self.on_alert is not None:
            try:
                self.on_alert(text)
            except Exception as exc:  # noqa: BLE001 - told in the log either way
                log.info("sun watch: alert not sent: %s", exc)

    def _centre(self) -> tuple[bool, str]:
        """Centre the Sun. Sessions near the meridian can fail with "the mount stops tracking at the meridian limit
        in 0 s" before the idle flip comes: so a centring refused at the meridian limit asks
        for the meridian flip at once (the app's own flip, as the page's Flip now) and centres again after it; it is
        never counted as a failed centring. Only inside a watch the user started."""
        ok, text = self.rig.centre()
        if ok or MERIDIAN_WORDS not in (text or "") or getattr(self.rig, "meridian_flip", None) is None:
            return ok, text
        self._note(f"centring stopped at the meridian limit ({text}): flipping now", "warn")
        end = self.clock() + MERIDIAN_WAIT_S
        while True:
            why = self._why_stop()
            if why:
                return False, f"cloud or stop: {why}"   # not a centring failure: the loop sees the stop
            self.state, self.step = "session", "meridian flip (the Sun crossed the meridian)"
            try:
                flipped, ftext = self.rig.meridian_flip()
            except Exception as exc:  # noqa: BLE001
                flipped, ftext = False, str(exc)
            if flipped:
                self._note(f"meridian flip done ({ftext}): centring again")
                return self.rig.centre()
            if self.clock() >= end:
                return False, f"the meridian flip did not happen within {MERIDIAN_WAIT_S / 60:.0f} min: {ftext}"
            self._note(f"meridian flip not yet: {ftext}; asking again in {MERIDIAN_RETRY_S:.0f} s")
            self.step = f"waiting for the meridian flip: {ftext}"
            self.sleep(MERIDIAN_RETRY_S)

    def _users_job(self) -> str:
        get = getattr(self.rig, "busy", None)
        try:
            return str(get() or "") if get else ""
        except Exception:  # noqa: BLE001
            return ""

    def _off_frame(self, r: dict, now: float) -> bool:
        """A Go To can land off the disk, and the watch would then wait for hours ("the Sun is bright": the glow
        is bright, but no whole disk is ever measured). Bright with no disk for NO_DISK_S: centre, which searches
        for the Sun and centres it. True when it ran (the loop looks again)."""
        bright_no_disk = r.get("state") == "clear" and not r.get("fresh")
        if not bright_no_disk:
            self._no_disk_since = None
            return False
        self._no_disk_since = self._no_disk_since or now
        if now - self._no_disk_since < NO_DISK_S or now < self._find_after:
            self._bright_since = None
            self.step = (f"bright, but no whole disk in view for {now - self._no_disk_since:.0f} s"
                         + (f"; finding the Sun again at {_utc(self._find_after)[11:16]} UTC"
                            if now < self._find_after else ""))
            self.sleep(GLANCE_S)
            return True
        self.state, self.step = "session", "the disk is not in view: finding and centring the Sun"
        self._note(f"bright but no whole disk for {now - self._no_disk_since:.0f} s: centring (it searches)")
        self._no_disk_since = None
        try:
            ok, text = self.rig.centre()
        except Exception as exc:  # noqa: BLE001
            ok, text = False, str(exc)
        if ok:
            self._note("the Sun found and centred: watching")
        else:
            self._find_after = self.clock() + FIND_RETRY_S
            self._note(f"finding the Sun: {text}; tried again in {FIND_RETRY_S / 60:.0f} min", "warn")
        return True

    # ------------------------------------------------------------------ focus and temperature
    def _focuser(self) -> dict:
        get = getattr(self.rig, "focuser", None)
        try:
            return dict(get() or {}) if get else {}
        except Exception as exc:  # noqa: BLE001 - no focuser reading: no temperature refocus, the watch goes on
            log.info("sun watch: focuser not read: %s", exc)
            return {}

    def _focus_mark(self, kind: str, why: str = "") -> None:
        """Note the focuser now (position, temperature) in the focus log; a start or a refocus sets the baseline."""
        f = self._focuser()
        c = f.get("temperature_c")
        if kind != "failed" and c is not None:
            self._focus_c = float(c)
        entry = {"utc": _utc(self.clock()), "kind": kind, "position": f.get("position"),
                 "temperature_f": round(_f(float(c)), 1) if c is not None else None}
        if why:
            entry["why"] = why
        with self._lock:
            self.focus_log.append(entry)

    def remember_focus(self, position: float | None) -> None:
        """A good Sun focus (the watch's, or Focus the Sun by hand): kept as the reference for the next start."""
        if position is None:
            return
        c = self._focuser().get("temperature_c")
        self.last_focus = {"position": int(round(float(position))), "temperature_c": c, "utc": _utc(self.clock())}
        try:
            write_atomic(self.focus_file, json.dumps(self.last_focus) + "\n")
        except OSError as exc:
            log.info("sun watch: last focus not kept: %s", exc)

    def _first_focus_why(self) -> str:
        """A watch can start hundreds of steps from the last Sun focus and, without this, never focus (only a
        temperature change would make it). Why to Focus the Sun at the first clear spell, or "" when focus looks right."""
        s = self.settings
        if not s.start_focus_steps:
            return ""
        f = self._focuser()
        pos, last = f.get("position"), self.last_focus
        if pos is None:
            return ""
        if not last or last.get("position") is None:
            # With nothing to compare, an automatic focus is a guess (and long focuser moves can drop
            # a USB link): only a real reference starts one. Focus the Sun by hand once to give it one
            return ""
        off = abs(float(pos) - float(last["position"]))
        if off > s.start_focus_steps:
            return f"the focuser is {off:.0f} steps from the last Sun focus ({last['position']})"
        c, c0 = f.get("temperature_c"), last.get("temperature_c")
        if s.refocus_change_f and c is not None and c0 is not None and abs(_f(float(c)) - _f(float(c0))) >= s.refocus_change_f:
            return f"the focuser's temperature moved {abs(_f(float(c)) - _f(float(c0))):.1f} F since the last Sun focus"
        return ""

    def _refocus_if_warmed(self) -> None:
        """Between sessions, on a clear Sun: the focuser's temperature moved refocus_change_f since the last focus?
        Focus the Sun first. A failed refocus is noted and the session goes on at the old focus."""
        s = self.settings
        if not hasattr(self.rig, "focus") or self.clock() < self._refocus_after:
            return
        near = False
        if self._focus_first:
            what, self._focus_first = self._focus_first, ""
        else:
            near = True   # a refocus starts from a good focus: scan near it
            if not s.refocus_change_f or self._focus_c is None:
                return
            c = self._focuser().get("temperature_c")
            if c is None:
                return
            moved = (_f(float(c)) - _f(self._focus_c))
            if abs(moved) < s.refocus_change_f:
                return
            what = f"the focuser {'warmed' if moved > 0 else 'cooled'} {abs(moved):.1f} F since the last focus"
        self.state, self.step = "session", f"refocusing ({what})"
        self._note(f"{what}: Focus the Sun before the session")
        start = self._focuser().get("position")
        try:
            ok, text = self.rig.focus(near=near) if near else self.rig.focus()
        except Exception as exc:  # noqa: BLE001
            ok, text = False, str(exc)
        if ok:
            self._focus_mark("refocus", what)
            e = self.focus_log[-1]
            self.remember_focus(e.get("position"))
            self._note(f"refocused: {e['position']} at {e['temperature_f']} F")
        else:
            self._refocus_after = self.clock() + REFOCUS_RETRY_S
            self._focus_mark("failed", f"{what}; {text}")
            # "The session goes on at the old focus" is only true if the focuser is back: it can stay thousands of
            # steps away at the failed scan's first point, and sessions are then recorded out of focus. Where is it really?
            now = self._focuser().get("position")
            if isinstance(start, (int, float)) and isinstance(now, (int, float)) and abs(now - start) > FOCUS_BACK_STEPS:
                try:
                    if not hasattr(self.rig, "focus_back"):
                        raise DeviceError("no way to move it back")
                    self.rig.focus_back(int(start))
                    now = self._focuser().get("position")
                    if not isinstance(now, (int, float)) or abs(now - start) > FOCUS_BACK_STEPS:
                        raise DeviceError(f"it is at {now}")
                except Exception as exc:  # noqa: BLE001
                    raise DeviceError(f"refocus failed ({text}) and the focuser could not be put back to {int(start)} "
                                     f"({exc}): stopped rather than record out of focus") from None
                self._note(f"refocus failed ({text}): the focuser is back at {int(now)}; the session goes on there",
                           "warn")
            else:
                self._note(f"refocus failed ({text}): the session goes on at the old focus", "warn")

    def _check_video(self, s: WatchSettings) -> None:
        """Using the page's Live/View buttons during a watch can freeze the watching video (still "on", no new
        frames). With no fresh readings the watch would wait through clear Sun, saying "the Sun is bright". A frame count that stops moving: restart the video."""
        frames = self.rig.video_frames()
        now = self.clock()
        gap, self._vid_checked = now - self._vid_checked, now
        if frames is None or frames != self._vid[0] or gap > VIDEO_GAP_S:
            # A "no new frame" gap can be another job holding the camera (e.g. the flip's Sun search taking
            # stills) while the watch was not looking. A count is only "still" between
            # checks that follow each other while watching
            self._vid = (frames, now)
            return
        if now - self._vid[1] >= VIDEO_STALL_S:
            self._note(f"the live video sent no new frame for {now - self._vid[1]:.0f} s: restarting it", "bad")
            self.rig.restart_video(s.video_exposure_ms, s.video_fps)
            self._vid = (None, now)

    def _check_tracking(self) -> None:
        """A mount can stop tracking before the Sun crosses the meridian (its own meridian stop,
        POST_MERIDIAN_TRACK = Stop, coming early); keep-centred hides it by nudging west every few seconds, and a
        recording then drifts to the frame's edge. While watching, a
        mount that is not tracking (and not parked, moving or flipping) is said so and turned back on; if the mount
        refuses (its meridian limit), the watch says so and the meridian flip takes over once the Sun is past."""
        get = getattr(self.rig, "tracking", None)
        if get is None:
            return
        try:
            on = get()
        except Exception:  # noqa: BLE001 - not known: nothing to do
            return
        now = self.clock()
        if on is None or on:
            if on and self._track_off_since is not None:
                self._note("the mount is tracking again")
            self._track_off_since = None if on else self._track_off_since
            return
        if self._track_off_since is None:
            self._track_off_since = now
        if now - self._track_tried < TRACK_RETRY_S:
            return
        self._track_tried = now
        where = ""
        ha = getattr(self.rig, "sun_ha", None)
        try:
            h = ha() if ha else None
            if h is not None:
                where = f" ({abs(h) * 60:.0f} min {'before' if h < 0 else 'after'} the Sun crosses the meridian)"
        except Exception:  # noqa: BLE001
            pass
        self._note(f"the mount stopped tracking{where}: turning tracking back on", "bad")
        on_fn = getattr(self.rig, "track_on", None)
        if on_fn is None:
            return
        try:
            on_fn()
            self._note("tracking back on")
        except Exception as exc:  # noqa: BLE001 - its meridian limit: the flip takes over past the meridian
            self._note(f"the mount would not track ({exc}): the meridian flip takes over once the Sun is past the "
                       "meridian", "bad")

    def _session(self) -> tuple[bool, str]:
        """Centre, record the disk, a spot box. (a recording was made, why centring failed if it did, not for cloud)"""
        s = self.settings
        self._check_tracking()   # never record from a mount that has stopped tracking
        self.state, self.step = "session", "centring (and north measured on the Sun)"
        ok, text = self._centre()
        for _ in range(RECENTRE_TRIES):
            # After a meridian flip a centring can end "centred: 8.9 arcmin from the middle" (its rounds ran
            # out), and the spot boxes then find no spot; centring again gave 1.4'
            off = _centred_arcmin(text) if ok else None
            if off is None or off <= RECENTRE_ARCMIN:
                break
            self._note(f"centred only {off:.1f}' from the middle: centring again", "warn")
            ok, text = self._centre()
        if not ok:
            cloud = any(w in text.lower() for w in ("cloud", "covered", "dimmer", "trees", "clear spell"))
            self._note(f"centring: {text}" + (": back to watching" if cloud else ""), "warn" if cloud else "bad")
            return False, "" if cloud else text
        self.step = f"recording the disk ({s.frames} frames)"
        r = self.rig.record(s.frames)
        if r.get("state") != "done" or not r.get("file"):
            self._note(f"recording: {r.get('state')} {r.get('error') or ''}".strip(), "warn")
            self._space_alert(r.get("error") or "")
            return False, ""
        rec = {"utc": _utc(self.clock()), "file": r["file"], "frames": r.get("written"), "fps": r.get("fps")}
        self._space_alert(r.get("note") or "")
        self._note(f"recorded {r.get('written')} frames at {r.get('fps')} fps: {r['file']}")
        if s.spot_box_frames:
            self.step = f"spot box ({s.spot_box_frames} frames)"
            try:
                b = self.rig.spot_box()
                rb = self.rig.record(s.spot_box_frames, box={"x": b["x"], "y": b["y"], "size": b["size"]})
                if rb.get("state") == "done" and rb.get("file"):
                    rec["spot_box"] = rb["file"]
                    self._note(f"spot box: {rb.get('written')} frames at {rb.get('fps')} fps: {rb['file']}")
                else:
                    self._note(f"spot box: {rb.get('state')} {rb.get('error') or ''}".strip(), "warn")
            except Exception as exc:  # noqa: BLE001 - the disk recording is the session's point
                self._note(f"spot box skipped: {exc}", "warn")
                self._space_alert(str(exc))
        if s.prom_frames:
            self.step = f"prominences ({s.prom_frames} frames at {s.prom_factor:g}x)"
            try:
                rp = self.rig.record(s.prom_frames, factor=s.prom_factor, kind="prom")
                if rp.get("state") == "done" and rp.get("file"):
                    rec["prom"] = rp["file"]
                    self._note(f"prominences: {rp.get('written')} frames at {rp.get('fps')} fps: {rp['file']}")
                    self._prom_picture(rp["file"], rec)
                else:
                    self._note(f"prominences: {rp.get('state')} {rp.get('error') or ''}".strip(), "warn")
            except Exception as exc:  # noqa: BLE001
                self._note(f"prominences skipped: {exc}", "warn")
                self._space_alert(str(exc))
        with self._lock:
            self.recordings.append(rec)
        return True, ""
