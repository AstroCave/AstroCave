"""Camera rotator (ZWO CAA and any INDI rotator): safe moves and framing to a sky angle.

Built on INDI's standard rotator properties (ABS_ROTATOR_ANGLE, ROTATOR_ABORT_MOTION, SYNC_ROTATOR_ANGLE,
ROTATOR_REVERSE), so every INDI rotator works the same way.

Cables. A rotator turned round and round winds its cables up. AstroCave keeps a **cable cut**: an angle the
rotator never turns through, and an allowed range measured from it (default: the whole turn). Angles are
placed on a line that starts at the cut; a move always goes along that line, never across the cut, in
steps of at most ``step_deg`` (90 deg) so a driver that takes "the short way" round can only take the way
AstroCave chose. The settings are kept across restarts (INDI's own limit forgets its reference when the driver
restarts). For the ZWO CAA the cut defaults to 0 deg, where the CAA's own 0..max-degree range starts.

Done means done. A move counts as finished when the driver says Ok *and* the angle is at the target. A
rotator whose angle stops changing while it still says Busy, or that does not arrive in time, is reported
as "status unknown" and the move fails: nothing waiting on it (an Autorun, a plan) carries on as if it
had arrived. STOP aborts it. It never turns while the main camera is exposing, and an Autorun frame waits
for a move to finish before it starts.

Sky angle. The camera's angle on the sky comes from plate solving (the solver's rotation). One
calibration (two solves, 30 deg apart) gives how the rotator's angle maps onto the sky, including
direction (a mirror or diagonal reverses it) and which side of the pier the scope was on; after a meridian
flip the same mapping holds plus 180 deg. "Frame at X deg" then turns there, plate-solves, and corrects
(up to ``max_tries``) until within ``tolerance_deg``. After a meridian flip the rotator is left alone by
default (the image turns 180 deg; live stacking copes); ``after_flip = "restore"`` turns it 180 deg back.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from acave_devices.errors import ConfigError, DeviceError

from .files import merged_settings
from .config import ApiConfig
from .hub import DeviceHub

log = logging.getLogger(__name__)

PROP, ELEM = "ABS_ROTATOR_ANGLE", "ANGLE"
ARRIVED_DEG = 0.3  # within this of the target counts as there
STALL_S = 20.0  # Busy but the angle has not changed for this long: status unknown


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _angle(v: object, what: str = "angle") -> float:
    try:
        v = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ConfigError(f"{what} must be a number of degrees") from None
    if not math.isfinite(v):
        raise ConfigError(f"{what} must be a number of degrees")
    return v % 360.0


@dataclass
class RotatorSettings:
    cut_deg: float = 0.0  # the rotator never turns through this angle (cables)
    min_deg: float = 0.0  # allowed range, measured from the cut along the line (0-360)
    max_deg: float = 360.0
    step_deg: float = 90.0  # longest single move sent to the driver
    tolerance_deg: float = 0.5  # framing: close enough on the sky
    max_tries: int = 3
    move_timeout_s: float = 240.0
    after_flip: str = "leave"  # leave | restore
    allow_180: bool = False  # framing may use target + 180 (same framing, picture upside down) if nearer

    def check(self) -> None:
        if not 0 <= self.cut_deg < 360 or not 0 <= self.min_deg < self.max_deg <= 360:
            raise ConfigError("cut 0-360; allowed range 0 <= min < max <= 360 (from the cut)")
        if not 10 <= self.step_deg <= 170:
            raise ConfigError("step 10-170 deg")
        if not 0.05 <= self.tolerance_deg <= 10 or not 1 <= self.max_tries <= 6:
            raise ConfigError("tolerance 0.05-10 deg, tries 1-6")
        if not 10 <= self.move_timeout_s <= 900:
            raise ConfigError("move timeout 10-900 s")
        if self.after_flip not in ("leave", "restore"):
            raise ConfigError("after a flip: leave or restore")


@dataclass
class SkyCal:
    """sky angle = sign * rotator angle + offset (scope on ``pier``; the other side adds 180)."""

    offset_deg: float = 0.0
    sign: int = 1
    pier: str = ""
    utc: str = ""
    reversed: bool | None = None  # the driver's direction setting when calibrated: changing it voids the calibration


@dataclass
class RotRun:
    state: str = "idle"  # idle | running | done | failed | cancelled
    kind: str = ""  # move | frame | calibrate | flip
    step: str = ""
    error: str = ""
    target_deg: float | None = None  # rotator angle (move) or sky angle (frame)
    tries: list = field(default_factory=list)  # {"rotator_deg", "sky_deg", "error_deg"}
    started_utc: str = ""
    finished_utc: str = ""


class _Cancelled(Exception):
    pass


class RotatorService:
    role = "rotator"

    def __init__(self, hub: DeviceHub, cfg: ApiConfig, camera=None, mount=None,
                 solve: Callable[[], dict] | None = None, sleep=time.sleep) -> None:
        self.hub, self.cfg, self.camera, self.mount, self.solve, self.sleep = hub, cfg, camera, mount, solve, sleep
        self.file = cfg.state_dir / "rotator.json"
        self.settings, self.cal, self.last_sky = RotatorSettings(), None, None
        try:
            d = json.loads(self.file.read_text())
            self.settings = RotatorSettings(**d.get("settings", {}))
            self.cal = SkyCal(**d["cal"]) if d.get("cal") else None
            self.last_sky = d.get("last_sky")
        except (OSError, ValueError, TypeError):
            pass
        self.run = RotRun()
        self.link_frozen: Callable[[str], bool] = lambda name: False  # set by the app from health
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._moving = threading.Event()
        if camera is not None:
            camera.last_check.append(self._before_frame)

    # ------------------------------------------------------------ device
    def find(self) -> str | None:
        try:
            name = self.hub.find(tuple(self.cfg.devices.device(self.role).prefixes))
            if name:
                return name
        except ConfigError:
            pass
        # no rotator configured by name: any INDI device that is a rotator
        return next((d for d in sorted(self.hub.devices()) if self.hub.prop(d, PROP) is not None), None)

    def device(self) -> str:
        dev = self.find()
        if dev is None:
            raise DeviceError("no rotator in INDI")
        if not self.hub.values(dev, "CONNECTION").get("CONNECT"):
            raise DeviceError(f"{dev} is not connected")
        return dev

    def angle(self, dev: str) -> float | None:
        v = self.hub.values(dev, PROP).get(ELEM)
        return float(v) % 360.0 if isinstance(v, (int, float)) else None

    # --------------------------------------------------------- the line
    def line(self, a: float) -> float:
        """Where angle ``a`` sits on the cable line (0 at the cut, 360 just before it again)."""
        return (a - self.settings.cut_deg) % 360.0

    def allowed(self, a: float) -> bool:
        x = self.line(a)
        return self.settings.min_deg - 1e-6 <= x <= self.settings.max_deg + 1e-6

    def route(self, current: float, target: float) -> list[float]:
        """Angles to send, in order: along the line (never across the cut), each step <= step_deg."""
        if not self.allowed(target):
            s = self.settings
            raise DeviceError(f"{target:.1f} deg is outside the rotator's allowed range "
                              f"({(s.cut_deg + s.min_deg) % 360:.0f}-{(s.cut_deg + s.max_deg) % 360:.0f} deg "
                              f"going round from the cable cut at {s.cut_deg:.0f} deg)")
        a, b = self.line(current), self.line(target)
        if abs(b - a) < 1e-6:
            return []
        n = max(1, int(abs(b - a) / self.settings.step_deg - 1e-9) + 1)
        return [(self.settings.cut_deg + a + (b - a) * k / n) % 360.0 for k in range(1, n + 1)]

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        dev = self.find()
        out: dict = {"device": dev, "settings": asdict(self.settings), "cal": asdict(self.cal) if self.cal else None,
                     "run": asdict(self.run), "last_sky": self.last_sky}
        if dev is None:
            return out
        p = self.hub.prop(dev, PROP)
        ang = self.angle(dev)
        rev = self.hub.values(dev, "ROTATOR_REVERSE")
        self._check_cal(dev)
        out["cal"] = asdict(self.cal) if self.cal else None
        if self.cal:  # which sky angles the cable range can reach (every 2 deg), for the framing dial
            out["sky_allowed"] = [self.allowed(self.rot_for(a)) for a in range(0, 360, 2)]
        out.update({"connected": bool(self.hub.values(dev, "CONNECTION").get("CONNECT")), "angle": ang,
                    "moving": bool(p and p.state == "Busy"), "alert": bool(p and p.state == "Alert"),
                    "reversed": bool(rev.get("INDI_ENABLED")) if rev else None,
                    "temperature_c": self.hub.values(dev, "ROTATOR_TEMPERATURE").get("TEMPERATURE"),
                    "line_deg": round(self.line(ang), 2) if ang is not None else None,
                    "sky_deg": round(self.sky_for(ang), 2) if ang is not None and self.cal else None})
        return out

    def _reversed(self, dev: str) -> bool | None:
        rev = self.hub.values(dev, "ROTATOR_REVERSE")
        return bool(rev.get("INDI_ENABLED")) if rev else None

    def _check_cal(self, dev: str) -> None:
        """A sky calibration made with the other direction setting no longer holds (ZWO's CAA notes too)."""
        now = self._reversed(dev)
        if self.cal and self.cal.reversed is not None and now is not None and now != self.cal.reversed:
            log.warning("rotator direction reversed since the sky calibration (%s): calibrate again", self.cal.utc)
            self.cal = None
            self._save()

    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"settings": asdict(self.settings), "cal": asdict(self.cal) if self.cal else None,
                                   "last_sky": self.last_sky}, indent=2) + "\n")
        os.replace(tmp, self.file)

    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - set(asdict(self.settings))
        if unknown:
            raise ConfigError(f"unknown rotator setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(RotatorSettings, self.settings, changes)
        new.check()
        self.settings = new
        self._save()
        return asdict(new)

    # ------------------------------------------------------- interlocks
    def _camera_busy(self) -> bool:
        cap = getattr(self.camera, "capture", None)
        return bool(cap is not None and cap.state in ("exposing", "saving"))

    def _before_frame(self, dev: str, cap) -> bool:
        """Autorun hook: never start a frame while the rotator turns (waits for it, up to the timeout)."""
        end = time.monotonic() + self.settings.move_timeout_s
        while self._moving.is_set() and time.monotonic() < end:
            self.sleep(0.2)
        return False

    # ------------------------------------------------------------- moves
    def _begin(self, kind: str, target: float | None) -> RotRun:
        with self._lock:
            if self.run.state == "running":
                raise DeviceError(f"the rotator is busy ({self.run.kind}: {self.run.step})")
            self._cancel.clear()
            self.run = RotRun(state="running", kind=kind, target_deg=target, started_utc=_utc())
            return self.run

    def _start(self, run: RotRun, fn: Callable[[RotRun], None], wait: bool) -> RotRun:
        def body() -> None:
            try:
                fn(run)
                if run.state == "running":
                    run.state = "done"
            except _Cancelled:
                run.state, run.error = "cancelled", "stopped by request"
            except Exception as exc:  # noqa: BLE001 - reported through the run
                if self._cancel.is_set():  # the driver's stop raced our own check: it was STOP
                    run.state, run.error = "cancelled", "stopped by request"
                else:
                    run.state, run.error = "failed", str(exc)
                    log.error("rotator %s failed: %s", run.kind, exc)
            finally:
                run.finished_utc = _utc()
                self._moving.clear()

        th = threading.Thread(target=body, name=f"rotator-{run.kind}", daemon=True)
        th.start()
        if wait:
            th.join()
        return run

    def move_to(self, angle: object, confirm: bool = False, wait: bool = False) -> RotRun:
        angle = _angle(angle)
        if not confirm:
            raise DeviceError("a rotator move needs confirming: check the cables can follow")
        dev = self.device()
        cur = self.angle(dev)
        if cur is None:
            raise DeviceError(f"{dev} has not reported its angle")
        self.route(cur, angle)  # refuse now (outside the range), before anything starts
        if self._camera_busy():
            raise DeviceError("the main camera is exposing: the rotator turns between frames")
        run = self._begin("move", angle)
        return self._start(run, lambda r: self._go(r, dev, angle), wait)

    def stop(self) -> None:
        self._cancel.set()
        dev = self.find()
        if dev and self.hub.prop(dev, "ROTATOR_ABORT_MOTION") is not None:
            try:
                self.hub.call(lambda c: c.send(dev, "ROTATOR_ABORT_MOTION", {"ABORT": True}))
            except Exception as exc:  # noqa: BLE001 - STOP must not fail on the rotator
                log.warning("rotator abort failed: %s", exc)

    def sync(self, angle: object) -> dict:
        """Tell the rotator its current angle is ``angle`` (no motion). The sky calibration is cleared."""
        angle = _angle(angle)
        dev = self.device()
        if self.run.state == "running":
            raise DeviceError("the rotator is busy")
        self.hub.call(lambda c: c.send(dev, "SYNC_ROTATOR_ANGLE", {ELEM: angle}))
        self.cal = None
        self._save()
        log.info("%s synced to %.2f deg (sky calibration cleared)", dev, angle)
        return {"device": dev, "angle": angle}

    def _check(self) -> None:
        if self._cancel.is_set():
            raise _Cancelled

    def _go(self, run: RotRun, dev: str, target: float) -> None:
        cur = self.angle(dev)
        if cur is None:
            raise DeviceError(f"{dev} has not reported its angle")
        steps = self.route(cur, target)
        self._moving.set()
        try:
            for i, a in enumerate(steps, 1):
                self._check()
                if self._camera_busy():
                    raise DeviceError("the main camera started exposing: rotation stopped between steps")
                run.step = f"turning to {target:.1f} deg" + (f" (step {i}/{len(steps)}: {a:.1f} deg)"
                                                              if len(steps) > 1 else "")
                self._step(dev, a)
            log.info("%s at %.2f deg", dev, self.angle(dev) or target)
        finally:
            self._moving.clear()

    def _step(self, dev: str, target: float) -> None:
        start = self.angle(dev)
        self.hub.call(lambda c: c.send(dev, PROP, {ELEM: target}))
        t0 = time.monotonic()
        last, last_change = start, t0
        seen_busy = False
        while True:
            self._check()
            self.sleep(0.2)
            p = self.hub.prop(dev, PROP)
            ang = self.angle(dev)
            now = time.monotonic()
            if p is not None and p.state == "Alert":
                raise DeviceError(f"{dev} refused or failed the move to {target:.1f} deg (driver Alert: "
                                  "outside its own limit?)")
            seen_busy |= bool(p is not None and p.state == "Busy")
            if ang is not None and last is not None and abs(wrap180(ang - last)) > 0.01:
                last, last_change = ang, now
            there = ang is not None and abs(wrap180(ang - target)) <= ARRIVED_DEG
            if p is not None and p.state in ("Ok", "Idle") and there and (seen_busy or now - t0 > 1.0):
                return
            if p is not None and p.state in ("Ok", "Idle") and not there and (seen_busy or now - t0 > 3.0):
                raise DeviceError(f"{dev} stopped at {ang:.1f} deg, not {target:.1f}")
            if seen_busy and now - last_change > STALL_S:
                why = (": its USB link froze; unplug its USB (and power) for 10 s and plug it back in, then "
                       "check its angle" if self.link_frozen(dev) else ": check it before imaging")
                raise DeviceError(f"{dev}: status unknown (says moving, angle stuck at {ang} deg for "
                                  f"{STALL_S:.0f} s){why}")
            if now - t0 > self.settings.move_timeout_s:
                raise DeviceError(f"{dev}: status unknown (no arrival at {target:.1f} deg within "
                                  f"{self.settings.move_timeout_s:.0f} s)")

    # -------------------------------------------------------------- sky
    def _pier(self) -> str:
        try:
            return str((self.mount.status().get("position") or {}).get("pier_side") or "") if self.mount else ""
        except DeviceError:
            return ""

    def _flip_adj(self) -> float:
        p = self._pier()
        return 180.0 if self.cal and self.cal.pier and p and p != self.cal.pier else 0.0

    def sky_for(self, rot: float) -> float:
        assert self.cal is not None
        return (self.cal.sign * rot + self.cal.offset_deg + self._flip_adj()) % 360.0

    def rot_for(self, sky: float) -> float:
        assert self.cal is not None
        return (self.cal.sign * (sky - self.cal.offset_deg - self._flip_adj())) % 360.0

    def _solve(self, run: RotRun) -> float:
        if self.solve is None:
            raise DeviceError("plate solving is not available")
        self._check()
        sol = self.solve()
        self._check()
        rot = sol.get("rotation_deg")
        if not isinstance(rot, (int, float)):
            raise DeviceError("the plate solve gave no rotation")
        return float(rot) % 360.0

    def calibrate(self, confirm: bool = False, wait: bool = False) -> RotRun:
        if not confirm:
            raise DeviceError("calibrating turns the rotator 30 deg: needs confirming")
        dev = self.device()
        run = self._begin("calibrate", None)
        return self._start(run, lambda r: self._calibrate(r, dev), wait)

    def _calibrate(self, run: RotRun, dev: str) -> None:
        run.step = "plate solve 1 of 2"
        r1, s1 = self.angle(dev), self._solve(run)
        assert r1 is not None
        target = next((t for t in ((r1 + 30) % 360, (r1 - 30) % 360) if self.allowed(t)), None)
        if target is None:
            raise DeviceError("no room to turn 30 deg inside the allowed range")
        self._go(run, dev, target)
        run.step = "plate solve 2 of 2"
        r2, s2 = self.angle(dev), self._solve(run)
        assert r2 is not None
        dr, ds = wrap180(r2 - r1), wrap180(s2 - s1)
        if abs(abs(ds) - abs(dr)) > 8:
            raise DeviceError(f"the sky turned {ds:+.1f} deg for {dr:+.1f} deg of rotator: is the camera "
                              "on the rotator, and did both solves work?")
        sign = 1 if ds * dr > 0 else -1
        self.cal = SkyCal(offset_deg=(s2 - sign * r2) % 360.0, sign=sign, pier=self._pier(), utc=_utc(),
                          reversed=self._reversed(dev))
        self._save()
        run.tries.append({"rotator_deg": round(r2, 2), "sky_deg": round(s2, 2), "error_deg": 0.0})
        run.step = (f"calibrated: sky = {'' if sign > 0 else '-'}rotator + {self.cal.offset_deg:.1f} deg"
                    + (" (reversed: mirror or diagonal)" if sign < 0 else ""))
        log.info("rotator calibrated: sign %d, offset %.2f, pier %s", sign, self.cal.offset_deg, self.cal.pier)

    def frame(self, sky_deg: object, confirm: bool = False, wait: bool = False) -> RotRun:
        """Turn until the camera sits at ``sky_deg`` on the sky (plate solve, correct, repeat)."""
        sky_deg = _angle(sky_deg, "sky angle")
        if not confirm:
            raise DeviceError("framing turns the rotator: needs confirming")
        dev = self.device()
        self._check_cal(dev)  # framing calibrates first if the calibration was voided
        if self._camera_busy():
            raise DeviceError("the main camera is exposing: the rotator turns between frames")
        run = self._begin("frame", sky_deg)
        return self._start(run, lambda r: self._frame(r, dev, sky_deg), wait)

    def _choose(self, dev: str, sky: float) -> float:
        cur = self.angle(dev) or 0.0
        opts = [self.rot_for(sky)]
        if self.settings.allow_180:
            opts.append((opts[0] + 180.0) % 360.0)
        ok = [o for o in opts if self.allowed(o)]
        if not ok:
            raise DeviceError(f"sky angle {sky:.1f} deg needs the rotator at {opts[0]:.1f} deg: outside the "
                              "allowed range" + ("" if self.settings.allow_180 else " (allow 180 deg turns?)"))
        return min(ok, key=lambda o: abs(self.line(o) - self.line(cur)))

    def _frame(self, run: RotRun, dev: str, sky: float) -> None:
        if self.cal is None:
            self._calibrate(run, dev)
        s = self.settings
        for k in range(1, s.max_tries + 1):
            target = self._choose(dev, sky)
            self._go(run, dev, target)
            run.step = f"try {k}: plate solving"
            got = self._solve(run)
            err = wrap180(got - sky)
            if self.settings.allow_180 and abs(err) > 90:
                err = wrap180(err + 180)
            rot = self.angle(dev) or target
            run.tries.append({"rotator_deg": round(rot, 2), "sky_deg": round(got, 2), "error_deg": round(err, 2)})
            assert self.cal is not None  # learn the offset from what the sky says
            self.cal.offset_deg = (got - self.cal.sign * rot - self._flip_adj()) % 360.0
            self._save()
            if abs(err) <= s.tolerance_deg:
                self.last_sky = sky
                self._save()
                run.step = f"framed at {got:.1f} deg on the sky ({err:+.2f} deg, try {k})"
                return
        raise DeviceError(f"still {run.tries[-1]['error_deg']:+.2f} deg off after {s.max_tries} tries")

    def after_flip(self, progress: Callable[[str], None] | None = None) -> str:
        """Called by the meridian flip once the mount is on the other side: restore the framing if asked."""
        if self.settings.after_flip != "restore" or self.find() is None:
            return ""
        dev = self.device()
        cur = self.angle(dev)
        if cur is None:
            return "rotator angle unknown: framing not restored"
        opts = [a for a in ((cur + 180) % 360, (cur - 180) % 360) if self.allowed(a)]
        if not opts:
            return "no room to turn 180 deg inside the allowed range: framing left upside down"
        run = self._begin("flip", opts[0])
        if progress:
            progress("turning the camera 180 deg to keep the framing")
        self._start(run, lambda r: self._go(r, dev, opts[0]), wait=True)
        if run.state != "done":
            raise DeviceError(f"rotator after the flip: {run.error}")
        return "camera turned 180 deg: same framing as before the flip"
