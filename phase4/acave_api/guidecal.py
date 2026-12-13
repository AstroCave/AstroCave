"""Guide calibration round trip: calibrate PHD2 where it works, then come back.

PHD2 calibrates by nudging the mount and watching the guide star move. Near the pole an RA nudge barely
moves the star, so a calibration made there is wrong (AstroCave refuses to guide uncalibrated above Dec 60).
PHD2 forgets its calibration when it restarts. Instead of leaving that to the user, AstroCave can:

1. remember where the scope was sent (or where it points);
2. slew to the calibration spot (Dec 0, half an hour west of the meridian: it tracks away from the limit);
3. calibrate (PHD2 ``guide`` with recalibrate) and wait until it has settled;
4. stop guiding (the calibration stays), slew back to the target and re-centre it by plate solving;
5. optionally start guiding again there.

Every step is a mount motion, so callers ask first (``confirm``); STOP cancels it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from acave_devices.errors import DeviceError

from . import astro

log = logging.getLogger(__name__)
NEAR_POLE_DEG = 60.0


@dataclass
class CalRun:
    state: str = "idle"  # idle | running | done | failed | cancelled
    step: str = ""
    error: str = ""
    target: str = ""
    started_utc: str = ""
    finished_utc: str = ""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class GuideCalibration:
    def __init__(self, mount, guide, centerer=None) -> None:
        self.mount, self.guide, self.centerer = mount, guide, centerer
        self.run = CalRun()
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def needed(self) -> bool:
        """PHD2 is not calibrated (or its state is unknown) and the scope points too near the pole for it."""
        if self.guide is None or self.guide.calibrated:
            return False
        dec = (self.mount.status().get("position") or {}).get("dec_deg")
        return isinstance(dec, (int, float)) and abs(dec) > NEAR_POLE_DEG

    def cancel(self) -> None:
        self._cancel.set()

    def start(self, confirm: bool, resume_guiding: bool = False, wait: bool = False) -> CalRun:
        if not confirm:
            raise DeviceError("calibrating guiding needs confirming: the mount slews to Dec 0 and back")
        if self.run.state == "running":
            raise DeviceError("a guide calibration is already running")
        self._cancel.clear()
        self.run = CalRun("running", "starting", started_utc=_utc())
        th = threading.Thread(target=self._go, args=(resume_guiding,), name="guide-calibration", daemon=True)
        th.start()
        if wait:
            th.join()
        return self.run

    def run_here(self, resume_guiding: bool, progress: Callable[[str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> None:
        """The round trip in the caller's thread (an Autorun or a plan); raises if it fails."""
        if self.run.state == "running":
            raise DeviceError("a guide calibration is already running")
        self._cancel.clear()
        self.run = CalRun("running", "starting", started_utc=_utc())
        self._go(resume_guiding, progress, cancelled, raise_errors=True)

    # ------------------------------------------------------------- the trip
    def _stopped(self, cancelled) -> bool:
        return self._cancel.is_set() or bool(cancelled and cancelled())

    def _go(self, resume_guiding: bool, progress=None, cancelled=None, raise_errors: bool = False) -> None:
        run = self.run

        def step(text: str) -> None:
            run.step = text
            if progress:
                progress(text)
            if self._stopped(cancelled):
                raise _Cancelled

        try:
            with self._lock:
                m = self.mount
                pos = m.status().get("position") or {}
                last = m.last_goto
                if last and pos and astro.separation_deg(pos["ra_hours"], pos["dec_deg"], last["ra_hours"],
                                                         last["dec_deg"]) < 2.0:
                    ra, dec, label = last["ra_hours"], last["dec_deg"], last.get("label") or "the target"
                elif pos:
                    ra, dec, label = pos["ra_hours"], pos["dec_deg"], "where the scope pointed"
                else:
                    raise DeviceError("the mount has not reported its position")
                label = label.replace(" (meridian flip)", "")
                run.target = label
                step("stopping guiding")
                try:
                    self.guide.guide(False)
                except DeviceError:
                    pass
                spot = m.calibration_target(ra, dec)   # near Dec 0, on the target's side of the meridian
                if spot.get("problem"):
                    raise DeviceError(f"the calibration spot cannot be reached now: {spot['problem']}")
                step(f"slewing to the {spot.get('label') or 'calibration spot'}")
                self._goto(spot["ra_hours"], spot.get("dec_deg", 0.0), "the calibration spot")
                step("PHD2 calibrating (about 2 minutes)")
                self.guide.guide(True, recalibrate=True)

                def show(text: str) -> None:
                    run.step = f"PHD2 calibrating: {text}"
                    if progress:
                        progress(run.step)
                why = self.guide.wait_settled(600.0, lambda: self._stopped(cancelled), progress=show)
                if why == "cancelled":
                    raise _Cancelled
                if why or not self.guide.calibrated:
                    raise DeviceError(f"PHD2 did not calibrate: {why or 'no calibration reported'}")
                step("calibrated: stopping guiding to slew back")
                self.guide.guide(False)
                step(f"slewing back to {label}")
                self._goto(ra, dec, label)
                if self.centerer is not None and self.centerer.status().get("available"):
                    step(f"re-centring {label} (plate solve)")
                    r2000, d2000 = astro.precess_to_j2000(ra, dec, m.clock())
                    c = self.centerer.center(r2000, d2000, label, confirm=True, wait=True, check_horizon=False)
                    if c.state == "cancelled" or self._stopped(cancelled):
                        raise _Cancelled
                    if c.state != "done":
                        log.warning("guide calibration: re-centring failed, carrying on: %s", c.error)
                if resume_guiding:
                    step(f"guiding on {label}")
                    self.guide.guide(True)
                    why = self.guide.wait_settled(360.0, lambda: self._stopped(cancelled), progress=show)
                    if why == "cancelled":
                        raise _Cancelled
                    if why:
                        raise DeviceError(f"guiding did not settle after calibrating: {why}")
                run.state, run.step = "done", f"PHD2 calibrated; back on {label}" + (", guiding" if resume_guiding else "")
                log.info("guide calibration: %s", run.step)
        except _Cancelled:
            run.state, run.error = "cancelled", "stopped by request"
            if raise_errors:
                raise DeviceError("guide calibration stopped") from None
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run.state, run.error = "failed", str(exc)
            log.error("guide calibration failed: %s", exc)
            if raise_errors:
                raise DeviceError(f"guide calibration failed: {exc}") from exc
        finally:
            run.finished_utc = _utc()

    def _goto(self, ra: float, dec: float, label: str) -> None:
        op = self.mount.goto(ra, dec, confirm=True, label=label, wait=True)
        if op.state == "cancelled":
            raise _Cancelled
        if op.state != "done":
            raise DeviceError(f"the Go To to {label} {op.state}: {op.error or op.step}")

    def status(self) -> dict:
        return {**asdict(self.run), "needed": self.needed()}


class _Cancelled(Exception):
    pass
