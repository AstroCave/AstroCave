"""Meridian flip during Autorun.

A German equatorial mount pointing east of the meridian (scope on the west side of the pier) can
only track up to its meridian limit; the ZWO AM3/AM5 stop tracking there (MERIDIAN_LIMIT, default
0 deg, with POST_MERIDIAN_TRACK = Stop). Right before each Autorun light exposure starts (after
dithering, holds and autofocus, which can take minutes) AstroCave checks whether that frame would still
be exposing ``margin_s`` before the limit. If so:

* flip off (the default): the Autorun stops with a clear message, instead of taking trailed frames;
* flip on: guiding stops, AstroCave waits until the target is ``flip_after_min`` past the meridian (so
  the mount puts the scope on the other side), slews to the same target again, checks the pier side
  changed, re-centres by plate solving (if enabled and ASTAP is installed), restarts guiding and
  waits for it to settle, then the Autorun carries on.

A frame that is exposing anyway when the limit comes (a hold ran long, a manual frame, a clock
error) is stopped ``guard_s`` before tracking stops and thrown away, so it never trails; an Autorun
then flips (or stops, with flip off) and takes that frame again.

Without imaging (``flip_when_idle``, on by default): when you are only watching a target and it
crosses the meridian, AstroCave flips the same way (no camera steps unless re-centring). It acts only if
the mount was tracking, or stopped by itself at its meridian limit (an AM5 can stop ~4 min
past); a scope you stopped elsewhere or parked is left alone. ``flip_now`` does the same at once, on
request, once the target is ``flip_after_min`` past the meridian.

STOP mount or the camera's Stop cancels a flip (and the Autorun). Settings live in
<state_dir>/flip.json.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings
from . import astro
from .camera import CameraService, Capture, _Aborted, _utc
from .center import CenterService
from .config import ApiConfig
from .mount import MountService

log = logging.getLogger(__name__)
SIDEREAL = 1.00273791  # hour angle advances this many hours per hour


@dataclass
class FlipSettings:
    enabled: bool = True   # meridian flips are always on by default
    flip_after_min: float = 3.0  # flip when the target is this far past the meridian
    track_past_min: float | None = None  # how far past the meridian the mount tracks; None = ask the mount (ZWO)
    margin_s: float = 30.0  # stop imaging this long before the limit: a frame must end by then
    guard_s: float = 10.0  # a frame still exposing this close to the limit is stopped and taken again
    recenter: bool = True  # plate solve and centre after the flip
    resume_guiding: bool = True  # restart guiding after the flip if it was guiding before
    recalibrate: bool = False  # PHD2 knows the pier side from INDI, so its calibration usually carries over
    settle_timeout_s: float = 240.0
    flip_when_idle: bool = True  # on by default. Also flip when tracking without imaging (moves the mount with nobody pressing)

    def check(self) -> None:
        if not 0.5 <= self.flip_after_min <= 30:
            raise ConfigError("flip after must be 0.5-30 minutes past the meridian")
        if self.track_past_min is not None and not -60 <= self.track_past_min <= 60:
            raise ConfigError("tracking past the meridian must be -60..60 minutes")
        if not 0 <= self.margin_s <= 1800 or not 30 <= self.settle_timeout_s <= 900:
            raise ConfigError("stop imaging 0-30 minutes before the limit; settle timeout 30-900 s")
        if not 0 <= self.guard_s <= 120:
            raise ConfigError("the exposure guard must be 0-120 s before the limit")


@dataclass
class FlipRun:
    state: str = "idle"  # idle | waiting | flipping | done | failed | cancelled
    step: str = ""
    error: str = ""
    target: dict = field(default_factory=dict)
    started_utc: str = ""
    finished_utc: str = ""


class FlipService:
    def __init__(self, cfg: ApiConfig, mount: MountService, camera: CameraService,
                 centerer: CenterService | None = None, guide=None, sleep: Callable[[float], None] = time.sleep) -> None:
        self.cfg, self.mount, self.camera, self.centerer, self.guide = cfg, mount, camera, centerer, guide
        self.sleep = sleep
        self.rotator = None  # set by the app: may turn the camera 180 deg back after the flip
        # set by the app: following the Sun in solar mode, the flip's goto is a solar one (the Sun limit
        # refuses a normal one, and the mount stops at the meridian) and the disk is centred again by suncentre, not by a
        # plate solve. sun_radec: the Sun now; sun_after: solar tracking and centring after the flip
        self.sun_radec: Callable[[], tuple[float, float]] | None = None
        self.sun_after: Callable[[], None] | None = None
        # (ra, dec) -> (ra, dec, note): the Sun's kept pointing offset for the new pier side
        self.sun_aim: Callable[[float, float], tuple[float, float, str]] | None = None
        # a flip while following the Moon must not plate-solve the Moon and leave sidereal tracking (the Moon
        # picture then says "the scope is not on the Moon"). moon_radec: the Moon
        # now; moon_after: lunar tracking again after the flip (no plate solve: a solve cannot centre the Moon)
        self.moon_radec: Callable[[], tuple[float, float]] | None = None
        self.moon_after: Callable[[], None] | None = None
        self.file = cfg.state_dir / "flip.json"
        self.settings = FlipSettings()
        try:
            data = json.loads(self.file.read_text())
            self.settings = FlipSettings(**{k: v for k, v in data.items() if k in {f.name for f in fields(FlipSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self.run = FlipRun()
        self.flips = 0
        self._cancel = threading.Event()
        camera.last_check.append(self.before_frame)
        camera.exposure_guard = self.exposure_guard
        self._guard_at, self._guard_why = 0.0, ""
        self._tracked: tuple[float, dict] | None = None  # (when, pointing) the last time the mount was tracking
        self._stopped_ha: float | None = None  # hour angle where tracking last stopped
        self._was_tracking = False
        self._stop_watch = threading.Event()
        # automatic (idle) flips held for one target until the scope goes elsewhere: you said no, you stopped
        # one, one failed, or it already flipped this target within the hour (no loops, ever)
        self.held: dict | None = None  # {"ra_hours", "dec_deg", "label", "why"}
        self._idle_flips: list[tuple[float, float, float]] = []  # (monotonic time, ra, dec) of automatic flips

    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(FlipSettings)}
        if unknown:
            raise ConfigError(f"unknown meridian flip setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(FlipSettings, self.settings, changes)
        new.check()
        self.settings = new
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        log.info("meridian flip settings: %s", asdict(new))
        return asdict(new)

    def cancel(self) -> None:
        self._cancel.set()

    # ------------------------------------------------------------ the mount
    def mount_settings(self, dev: str) -> dict:
        """The ZWO driver's own meridian settings (other drivers: {})."""
        h = self.mount.hub
        limit = h.values(dev, "MERIDIAN_LIMIT").get("LIMIT")
        if limit is None:
            return {}
        return {"limit_deg": float(limit), "track_after": bool(h.values(dev, "POST_MERIDIAN_TRACK").get("TRACK")),
                "mount_flips": bool(h.values(dev, "MERIDIAN_FLIP").get("INDI_ENABLED"))}

    def limit_min(self, dev: str) -> float:
        """Minutes past the meridian (hour angle) at which the mount stops tracking."""
        if self.settings.track_past_min is not None:
            return self.settings.track_past_min
        ms = self.mount_settings(dev)
        return ms["limit_deg"] * 4.0 if ms else 0.0  # 1 deg of hour angle = 4 minutes

    @staticmethod
    def pointing_east(pos: dict) -> bool | None:
        """True: scope on the west side of the pier, looking east of the meridian (a flip is ahead)."""
        side = pos.get("pier_side")
        if side == "PIER_WEST":
            return True
        if side == "PIER_EAST":
            return False
        return None

    def outlook(self) -> dict:
        """For the page: where the scope is relative to the meridian, and when a flip would happen."""
        try:
            dev = self.mount.device()
            m = self.mount.status()
        except DeviceError as exc:
            return {"problem": str(exc)}
        pos = m.get("position")
        if not m.get("connected") or not pos:
            return {"problem": m.get("problem", "the mount is not connected")}
        east = self.pointing_east(pos)
        if east is None:
            east = pos["ha_hours"] < 0
        limit = self.limit_min(dev)
        to_limit = (limit / 60.0 - pos["ha_hours"]) * 60.0 / SIDEREAL
        return {"pier_side": pos["pier_side"], "ha_hours": round(pos["ha_hours"], 3), "flip_ahead": east,
                "limit_min": round(limit, 1), "minutes_to_limit": round(to_limit, 1) if east else None,
                "tracking": bool(m.get("tracking")), "mount": self.mount_settings(dev)}

    # ----------------------------------------------------------------- hook
    def before_frame(self, dev: str, cap: Capture) -> bool:
        """Called (camera held) before each Autorun light frame. Returns True if the camera was used."""
        try:
            mdev = self.mount.device()
            m = self.mount.status()
        except DeviceError:
            return False  # no mount: nothing to flip
        pos = m.get("position")
        if not m.get("connected") or not pos or m.get("park", {}).get("parked"):
            return False
        if self.mount_settings(mdev).get("mount_flips"):
            return False  # the mount's own automatic flip is on: it handles the meridian itself
        east = self.pointing_east(pos)
        if east is None:  # the driver does not report the pier side
            east = pos["ha_hours"] < 0 and not self._flipped_here(pos)
        if not east:
            return False
        limit_h = self.limit_min(mdev) / 60.0
        frame_h = (cap.seconds + self.settings.margin_s + self.settings.guard_s) / 3600.0 * SIDEREAL
        if pos["ha_hours"] + frame_h < limit_h:
            return False
        if not self.settings.enabled:
            raise DeviceError(
                f"Autorun stopped at the meridian: frame {cap.index} would run past the point where the mount stops "
                f"tracking (hour angle {limit_h * 60:+.0f} min). Turn on Meridian flip (Mount panel) to carry on "
                "automatically")
        return self._flip(dev, cap, mdev, pos)

    def exposure_guard(self, dev: str, cap: Capture) -> str:
        """Called while a light frame exposes (often): a reason to stop it now, or "".

        Checked once a second: stops the frame ``guard_s`` before the mount stops tracking at its limit.
        """
        now = time.monotonic()
        if now - self._guard_at < 1.0:
            return self._guard_why
        self._guard_at, self._guard_why = now, ""
        try:
            mdev = self.mount.device()
            m = self.mount.status()
        except DeviceError:
            return ""
        pos = m.get("position")
        if not m.get("connected") or not pos or not m.get("tracking") or self.mount_settings(mdev).get("mount_flips"):
            return ""
        east = self.pointing_east(pos)
        if east is None:
            east = pos["ha_hours"] < 0 and not self._flipped_here(pos)
        if not east:
            return ""
        to_limit_s = (self.limit_min(mdev) / 60.0 - pos["ha_hours"]) * 3600.0 / SIDEREAL
        if to_limit_s <= self.settings.guard_s:
            self._guard_why = (f"the mount stops tracking at the meridian limit in {max(0.0, to_limit_s):.0f} s: "
                               f"frame {cap.index} stopped so it does not trail")
            log.warning(self._guard_why)
        return self._guard_why

    def _flipped_here(self, pos: dict) -> bool:
        t = self.run.target if self.run.state == "done" else {}
        return bool(t) and astro.separation_deg(pos["ra_hours"], pos["dec_deg"], t["ra_hours"], t["dec_deg"]) < 2.0

    def _cancelled(self) -> bool:
        return self._cancel.is_set() or self.camera._abort.is_set()  # noqa: SLF001 - the Autorun's Stop

    # ------------------------------------------------- watching (no imaging)
    def _imaging(self) -> bool:
        cap = self.camera.capture
        return cap.save == "autorun" and cap.state not in ("idle", "done", "failed", "aborted")

    def _watch_state(self) -> dict | None:
        """Where a watched (not imaged) target stands: None when AstroCave should leave the mount alone."""
        try:
            mdev = self.mount.device()
            m = self.mount.status()
        except DeviceError:
            return None
        pos = m.get("position")
        if not m.get("connected") or not pos or m.get("park", {}).get("parked") or self.mount_settings(mdev).get("mount_flips"):
            return None
        op = self.mount.op
        if op.name in ("home", "park") or op.state == "cancelled":
            # you sent it home or to park, or pressed Stop: leave the mount alone until the next Go To
            # (otherwise after Home the old target can be flipped back to again and again, and Park refused)
            self._tracked, self._stopped_ha, self._was_tracking = None, None, False
            return None
        now, limit_h = time.monotonic(), self.limit_min(mdev) / 60.0
        tracking = bool(m.get("tracking"))
        if tracking:
            self._tracked, self._stopped_ha = (now, pos), None
        elif self._was_tracking:
            self._stopped_ha = pos["ha_hours"]
        self._was_tracking = tracking
        east = self.pointing_east(pos)
        if east is None:
            east = pos["ha_hours"] < 0 and not self._flipped_here(pos)
        if not east or not self._tracked or now - self._tracked[0] > 1800:
            return None
        # tracking, or stopped by the mount at its meridian limit (not by you, somewhere else)
        at_limit = self._stopped_ha is not None and self._stopped_ha >= limit_h - 1.5 / 60
        if not tracking and not at_limit:
            return None
        ra, dec, label = self._target(self._tracked[1])
        # only the target the scope is on now: tracking, it points at it; stopped at the limit, the sky moved
        # on but the declination is the same
        off = (astro.separation_deg(pos["ra_hours"], pos["dec_deg"], ra, dec) if tracking
               else abs(pos["dec_deg"] - dec))
        if off > 2.0:
            return None
        _, lon = self.mount._site(mdev)  # noqa: SLF001
        ha = astro.hour_angle(self.mount.clock(), lon, ra)
        ready_min = (self.settings.flip_after_min / 60.0 - ha) * 60.0 / SIDEREAL
        return {"mdev": mdev, "pos": pos, "ra": ra, "dec": dec, "label": label, "ha": ha, "ready_in_min": ready_min,
                "tracking": tracking}

    IDLE_REPEAT_S = 3600.0  # at most one automatic flip per target in this time

    def _same(self, t: dict, ra: float, dec: float) -> bool:
        return astro.separation_deg(t["ra_hours"], t["dec_deg"], ra, dec) < 2.0

    def hold(self, on: bool, why: str = "you asked not to flip it") -> dict:
        """Hold (or release) automatic flips for the target the scope is on now: a person always wins."""
        if not on:
            if self.held:
                log.info("meridian flip: automatic flips allowed again for %s", self.held.get("label"))
            self.held = None
            return self.status()
        w = self._watch_state()
        t = self._tracked[1] if self._tracked else None
        if w:
            self.held = {"ra_hours": w["ra"], "dec_deg": w["dec"], "label": w["label"], "why": why}
        elif t:
            ra, dec, label = self._target(t)
            self.held = {"ra_hours": ra, "dec_deg": dec, "label": label, "why": why}
        else:
            raise DeviceError("the scope is not on a target that could be flipped")
        log.info("meridian flip: automatic flips held for %s (%s)", self.held["label"], why)
        return self.status()

    def check_idle(self) -> None:
        """One pass of the watcher: flip a watched target that has crossed the meridian (if switched on)."""
        if self.run.state in ("waiting", "flipping") or self._imaging() or self.mount.op.state == "running":
            return
        w = self._watch_state()
        if self.held and w and not self._same(self.held, w["ra"], w["dec"]):
            self.held = None  # the scope went to another target: the hold was for the old one
        if not w or not self.settings.flip_when_idle or w["ready_in_min"] > 0:
            return
        if self.held:
            return
        now = time.monotonic()
        self._idle_flips = [f for f in self._idle_flips if now - f[0] < self.IDLE_REPEAT_S]
        if any(self._same({"ra_hours": f[1], "dec_deg": f[2]}, w["ra"], w["dec"]) for f in self._idle_flips):
            # it flipped this target already within the hour and is asked again: something is wrong, hold
            # (otherwise one target can be flipped back to again and again)
            self.held = {"ra_hours": w["ra"], "dec_deg": w["dec"], "label": w["label"],
                         "why": "already flipped once within the hour (no repeats)"}
            log.warning("meridian flip: %s asked for again within the hour; automatic flips held", w["label"])
            return
        self._idle_flips.append((now, w["ra"], w["dec"]))
        self._start(w, "tracking without imaging", automatic=True)

    def flip_now(self, confirm: bool = False) -> FlipRun:
        """Flip at once (asked for on the page) once the watched target is far enough past the meridian."""
        if not confirm:
            raise DeviceError("a meridian flip needs confirming: it slews the mount to the other side")
        if self.run.state in ("waiting", "flipping"):
            raise DeviceError("a meridian flip is already running")
        if self._imaging():
            raise DeviceError("an Autorun is imaging: it flips by itself before its next frame")
        w = self._watch_state()
        if not w:
            raise DeviceError("nothing to flip: the scope is not tracking a target east of the meridian")
        if w["ready_in_min"] > 0:
            raise DeviceError(f"{w['label']} is not far enough past the meridian yet: the mount would stay on this "
                              f"side. Possible in {w['ready_in_min']:.0f} min")
        return self._start(w, "asked for")

    def _start(self, w: dict, why: str, automatic: bool = False) -> FlipRun:
        log.info("meridian flip (%s) for %s", why, w["label"])
        self.run = FlipRun("waiting", f"starting ({why})", target={"ra_hours": w["ra"], "dec_deg": w["dec"],
                                                                    "label": w["label"]}, started_utc=_utc())

        def go() -> None:
            try:
                self._run_flip(w["mdev"], w["pos"], w["ra"], w["dec"], w["label"])
            except Exception:  # noqa: BLE001 - reported through the run and an alarm
                pass
            if automatic and self.run.state != "done":   # stopped or failed: never try it again by itself
                self.held = {"ra_hours": w["ra"], "dec_deg": w["dec"], "label": w["label"],
                             "why": "the automatic flip was stopped" if self.run.state == "cancelled"
                             else f"the automatic flip failed: {self.run.error}"}
        threading.Thread(target=go, name="flip-idle", daemon=True).start()
        return self.run

    def start_watch(self, period_s: float = 5.0) -> FlipService:
        def loop() -> None:
            while not self._stop_watch.wait(period_s):
                try:
                    self.check_idle()
                except Exception:  # noqa: BLE001 - one bad pass must not stop the watcher
                    log.exception("meridian watch failed")
        threading.Thread(target=loop, name="meridian-watch", daemon=True).start()
        return self

    def stop_watch(self) -> None:
        self._stop_watch.set()

    def _target(self, pos: dict) -> tuple[float, float, str]:
        """Flip to where the scope was sent (if it is still near there), else to where it points."""
        last = self.mount.last_goto
        if last and astro.separation_deg(pos["ra_hours"], pos["dec_deg"], last["ra_hours"], last["dec_deg"]) < 2.0:
            return last["ra_hours"], last["dec_deg"], last.get("label") or "target"
        return pos["ra_hours"], pos["dec_deg"], "target"

    def _flip(self, dev: str, cap: Capture, mdev: str, pos: dict) -> bool:
        ra, dec, label = self._target(pos)
        cap.state = "flipping"
        try:
            return self._run_flip(mdev, pos, ra, dec, cap.target or label, dev=dev, cap=cap)
        finally:
            cap.state = "exposing" if self.run.state == "done" else cap.state
            self.camera.capture = cap

    def _run_flip(self, mdev: str, pos: dict, ra: float, dec: float, label: str, dev: str | None = None,
                  cap: Capture | None = None) -> bool:
        """The flip itself: wait until past the meridian, slew again, check the side, re-centre, guide.

        ``dev``/``cap``: the Autorun's camera (held) and frame; without them (watching only) centring takes
        the camera itself. Returns True if the camera was used.
        """
        s = self.settings
        self._cancel.clear()
        self.run = run = FlipRun("waiting", "", target={"ra_hours": ra, "dec_deg": dec, "label": label},
                                 started_utc=_utc())
        guiding = bool(self.guide) and self.guide.phase() in ("guiding", "settling", "lost", "paused")
        used_camera = False
        log.info("meridian flip ahead for %s (HA %+.3f h, pier %s)%s", label, pos["ha_hours"], pos["pier_side"] or "?",
                 "" if cap else " while not imaging")
        try:
            if guiding:
                run.step = "stopping guiding before the meridian"
                self.guide.guide(False)
            _, lon = self.mount._site(mdev)  # noqa: SLF001
            flip_h = s.flip_after_min / 60.0
            while True:  # wait until the target is past the meridian by flip_after_min
                if self._cancelled():
                    raise _Aborted
                ha = astro.hour_angle(self.mount.clock(), lon, ra)
                if ha >= flip_h:
                    break
                left = (flip_h - ha) * 3600.0 / SIDEREAL
                run.step = f"waiting for {label} to cross the meridian: flip in {int(left // 60)}:{int(left % 60):02d}"
                self.sleep(min(5.0, max(0.2, left)))
            run.state, run.step = "flipping", f"meridian flip: slewing to {label} on the other side of the pier"
            sun = self._following_sun(label)
            moon = self._following_moon(label)
            if moon:
                ra, dec = self.moon_radec()   # the Moon moves ~0.5 deg an hour against the stars
            if sun:
                ra, dec = self.sun_radec()   # the Sun has moved since the last goto
                if self.sun_aim is not None:
                    try:
                        ra, dec, note = self.sun_aim(ra, dec)
                        if note:
                            log.warning("meridian flip to the Sun: %s", note)
                    except Exception as exc:  # noqa: BLE001 - the plain flip Go To then
                        log.warning("meridian flip: the Sun's offset not applied: %s", exc)
            op = self.mount.goto(ra, dec, confirm=True, label=f"{label} (meridian flip)", wait=True, sun_ok=sun,
                                 sidereal=False)   # the rate it had (the Sun's, the Moon's or the stars')
            if op.state == "cancelled" or self._cancelled():
                raise _Aborted
            if op.state != "done":
                raise DeviceError(f"the flip goto {op.state}: {op.error or op.step}")
            after = self.mount.status().get("position") or {}
            if after.get("pier_side") and pos.get("pier_side") and after["pier_side"] == pos["pier_side"]:
                raise DeviceError(f"the mount did not flip: it is still on {after['pier_side']}")
            if self.rotator is not None:
                def turning(text: str) -> None:
                    run.step = f"meridian flip: {text}"
                note = self.rotator.after_flip(turning)
                if note:
                    log.info("meridian flip: %s", note)
            if sun:
                if self.sun_after is not None:
                    run.step = "meridian flip: solar tracking, centring the Sun"
                    try:
                        self.sun_after()
                    except Exception as exc:  # noqa: BLE001 - the flip itself is done
                        log.warning("after the flip: the Sun not centred: %s", exc)
            elif moon:
                run.step = "meridian flip: Moon tracking again"
                if self.moon_after is not None:
                    try:
                        self.moon_after()
                    except Exception as exc:  # noqa: BLE001 - the flip itself is done
                        log.warning("after the flip: Moon tracking not set: %s", exc)
            elif s.recenter and self.centerer is not None and self.centerer.status().get("available"):
                run.step = f"meridian flip: centring {label} (plate solve)"
                used_camera = True
                r2000, d2000 = astro.precess_to_j2000(ra, dec, self.mount.clock())
                if dev is not None:
                    c = self.centerer.center_locked(dev, r2000, d2000, label)
                    self.camera.capture = cap  # the Autorun's own progress again
                else:
                    c = self.centerer.center(r2000, d2000, label, confirm=True, wait=True, check_horizon=False)
                if c.state == "cancelled" or self._cancelled():
                    raise _Aborted
                if c.state != "done":
                    log.warning("centring after the flip failed, imaging continues: %s", c.error)
            if guiding and s.resume_guiding:
                recal = s.recalibrate and abs(dec) <= 60.0  # near the pole a fresh calibration comes out wrong
                run.step = "meridian flip: restarting guiding" + (" (recalibrating)" if recal else "")
                base = run.step

                def show(text: str, base: str = base) -> None:
                    run.step = f"{base}: {text}"
                # a recalibration (PHD2 moves the mount in both axes) adds a few minutes before settling
                timeout = s.settle_timeout_s + (300.0 if recal else 0.0)
                why = self.guide.guide_and_settle(timeout, self._cancelled, progress=show, recalibrate=recal)
                if why == "cancelled":
                    raise _Aborted
                if why:
                    raise DeviceError(f"guiding did not resume after the flip: {why}")
            self.flips += 1
            run.state, run.step = "done", f"flipped for {label}" + (", guiding again" if guiding and s.resume_guiding else "")
            log.info("meridian flip done: %s", run.step)
            return used_camera
        except _Aborted:
            run.state, run.error = "cancelled", "stopped by request"
            raise
        except Exception as exc:
            run.state, run.error = "failed", str(exc)
            log.error("meridian flip failed: %s", exc)
            self.mount._alarm(f"meridian flip failed: {exc}")  # noqa: SLF001
            raise DeviceError(f"meridian flip failed: {exc}") from exc
        finally:
            run.finished_utc = _utc()

    def _following_moon(self, label: str) -> bool:
        """Is the flip following the Moon (sent there as "the Moon")?"""
        return bool(self.moon_radec) and str(label).startswith("the Moon")

    def _following_sun(self, label: str) -> bool:
        """Is the flip following the Sun, in solar mode (the Sun limit lifted)?"""
        return bool(self.sun_radec) and str(label).startswith("the Sun") and bool(self.mount.sun_ok())

    def status(self) -> dict:
        out = {"settings": asdict(self.settings), "run": asdict(self.run), "flips": self.flips,
               "outlook": self.outlook(), "held": self.held}
        if not self._imaging():
            w = self._watch_state()
            if w:  # watching a target that will need a flip: the page warns and offers Flip now
                out["watch"] = {"label": w["label"], "tracking": w["tracking"], "ready_in_min": round(w["ready_in_min"], 1),
                                "minutes_to_limit": out["outlook"].get("minutes_to_limit")}
        return out
