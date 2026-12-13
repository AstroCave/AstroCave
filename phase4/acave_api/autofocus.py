"""Autofocus: V-curve through focus, fitted with a parabola.

A run steps the focuser through ``2 * points + 1`` positions centred on where it is (``step`` apart),
always approaching each position from below (an overshoot of ``backlash`` steps first), takes a frame
at each (``exposure_s``, ``binning``; per-filter exposures can override), measures the stars' HFR and
fits HFR(position) with a parabola weighted by star count. With ``frames_per_point`` above 1 each point
is the median of that many frames (seeing and faint stars make single frames jumpy). If the best point
is at the edge of the scan, the scan is extended once in that direction. With ``fine_pass`` a second,
finer scan (half the step, five points) is made around the first result and fitted on its own, with the
nearby first-pass points. The focuser then goes to the fitted minimum and a check frame is taken. A
failed or stopped run puts the focuser back where it started.

Triggers (all optional) run it inside Autorun: before an Autorun of light frames, every N hours,
every N frames, or when the focuser temperature has changed by N degrees since the last run.
Filter offsets move the focuser by the difference between filters' offsets whenever the filter
changes. Settings live in ``<state_dir>/autofocus.json``, results in ``autofocus-history.json``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings
from .accessories import FocuserService, WheelService
from .camera import Capture, CameraService, _Aborted, _utc
from .config import ApiConfig

log = logging.getLogger(__name__)
MOVE_TRIES = 3     # a focuser that stops short of the target is asked again, this many times in all
SHORT_POLLS = 15   # still at the old place, not moving, this many polls (3 s) after the command: stopped short
NOT_STARTED_POLLS = 100   # not moved off the start at all: wait this long (20 s) before asking again
                          # (in the cold, about 28 F, an EAF can take ~9 s to start a 3000-step move; asked again
                          # meanwhile it says error 5)
RESTORE_TOL_STEPS = 20  # read-back tolerance after going back to the start position
MAX_MOVE_STEPS = 1000   # no single focuser move longer than this (an EAF can fail with error 5 beyond ~1000)
SETTLE_POLLS = 5   # the same position this many polls in a row: the focuser has stopped


RECENT_TEMP_C = 1.1   # about 2 F: a recent focus holds only within this temperature change


@dataclass
class AfSettings:
    exposure_s: float = 2.0
    gain: int | None = None  # None: the camera's current gain
    binning: int = 2  # faster frames, and HFR is still plenty precise
    step: int = 100  # focuser steps between points
    points: int = 4  # points on each side of the start (2 * points + 1 frames)
    backlash: int = 0  # overshoot when approaching from below (0: none; the EAF may also compensate)
    min_stars: int = 3  # a point needs at least this many stars
    frames_per_point: int = 1  # median of this many frames at each point (2-3 steadies a noisy curve)
    fine_pass: bool = True  # a second scan at half the step around the first result
    exposures_by_filter: dict[str, float] = field(default_factory=dict)  # filter slot -> exposure (s)
    use_filter_offsets: bool = False
    offsets: dict[str, int] = field(default_factory=dict)  # filter slot -> focus offset (steps)
    before_autorun: bool = False
    on_filter_change: bool = False  # refocus before the next light frame when the filter differs from the last focus
    every_hours: float = 0.0  # 0: off
    every_frames: int = 0  # 0: off
    temp_change_c: float = 0.0  # refocus after this much temperature change; 0: the default for the optics (temp_auto)
    # refocus only on temperature change: 1-2 °C for fast or sensitive optics, 2-3 °C for slower or more thermally
    # stable setups. With temp_change_c 0, the threshold comes from the focal ratio
    temp_auto: bool = True
    # a plan's start-up autofocus is skipped when the last one is this recent (minutes) and nothing has
    # moved since (focuser position, filter, temperature within RECENT_TEMP_C); 0: always focus at the start
    recent_min: float = 30.0

    def check(self) -> None:
        if not 0 < self.exposure_s <= 120:
            raise ConfigError("autofocus exposure must be 0-120 s")
        if self.binning not in (1, 2, 3, 4):
            raise ConfigError("autofocus binning must be 1-4")
        if not 1 <= self.step <= 100000 or not 2 <= self.points <= 15:
            raise ConfigError("autofocus step must be 1-100000 and points per side 2-15")
        if self.backlash < 0 or self.min_stars < 1:
            raise ConfigError("backlash must be >= 0 and min_stars >= 1")
        if not 1 <= self.frames_per_point <= 5:
            raise ConfigError("frames per point must be 1-5")
        if not 0 <= self.recent_min <= 720:
            raise ConfigError("skip-if-recent must be 0-720 minutes (0: always focus at the start)")
        if self.every_hours < 0 or self.every_frames < 0 or self.temp_change_c < 0:
            raise ConfigError("trigger values must be >= 0 (0 turns a trigger off)")
        for v in self.exposures_by_filter.values():
            if not 0 < float(v) <= 120:
                raise ConfigError("per-filter autofocus exposures must be 0-120 s")


@dataclass
class AfRun:
    id: str = ""
    state: str = "idle"  # idle | running | done | failed | cancelled
    step: str = ""
    error: str = ""
    reason: str = ""  # manual | before autorun | every N h | ...
    started_utc: str = ""
    finished_utc: str = ""
    start_position: int | None = None
    points: list[dict] = field(default_factory=list)  # {"position", "hfr", "stars"}
    fit: dict = field(default_factory=dict)  # {"a", "b", "c", "best", "r2"} in steps
    result: dict = field(default_factory=dict)  # {"position", "hfr", "temperature_c", "filter"}


class AutofocusService:
    def __init__(self, cfg: ApiConfig, camera: CameraService, focuser: FocuserService, wheel: WheelService,
                 sleep=time.sleep) -> None:
        self.cfg, self.camera, self.focuser, self.wheel, self.sleep = cfg, camera, focuser, wheel, sleep
        self.file = cfg.state_dir / "autofocus.json"
        self.history_file = cfg.state_dir / "autofocus-history.json"
        self.plan_started: Callable[[], str] | None = None  # when the running plan started (UTC), "" when none
        self.f_ratio: Callable[[], float] | None = None   # the main telescope's focal ratio (set by the app; 0: unknown)
        self.blocked: Callable[[], str] | None = None  # why a manual run must not start now ("" when it may)
        self.inprogress_file = cfg.state_dir / "autofocus-inprogress.json"  # where a run started, until it ends
        self.settings = AfSettings()
        self.history: list[dict] = []
        self.skipped: dict = {}   # the last start-up focus left out because a recent one still held
        self.run_state = AfRun()
        self._cancel = threading.Event()
        self._load()
        camera.before_run = self._before_autorun
        camera.between_frames = self._between_frames
        wheel.after_change = self._filter_changed

    # ---------------------------------------------------------------- state
    def _load(self) -> None:
        try:
            data = json.loads(self.file.read_text())
            known = {f.name for f in fields(AfSettings)}
            self.settings = AfSettings(**{k: v for k, v in data.items() if k in known})
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError) as exc:
            log.error("ignoring unreadable %s: %s", self.file, exc)
        try:
            self.history = json.loads(self.history_file.read_text())[-50:]
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            log.error("ignoring unreadable %s: %s", self.history_file, exc)

    def _write(self, path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(data, indent=2) + "\n")

    def update_settings(self, changes: dict) -> dict:
        known = {f.name for f in fields(AfSettings)}
        unknown = set(changes) - known
        if unknown:
            raise ConfigError(f"unknown autofocus setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(AfSettings, self.settings, changes)
        new.exposures_by_filter = {str(k): float(v) for k, v in new.exposures_by_filter.items() if v}
        new.offsets = {str(k): int(v) for k, v in new.offsets.items()}
        new.check()
        self.settings = new
        self._write(self.file, asdict(new))
        return asdict(new)

    # ------------------------------------------------------------- running
    def start(self, wait: bool = False) -> AfRun:
        """Manual run (the camera must be free)."""
        if self.run_state.state == "running":
            raise DeviceError("autofocus is already running")
        why = self.blocked() if self.blocked else ""
        if why:   # e.g. a Skyline Scan is slewing the mount around
            raise DeviceError(f"not now: {why}")
        self.focuser.device()
        self.camera.stop_live(wait=True)
        ready = threading.Event()
        problem: list[Exception] = []
        run = AfRun(uuid.uuid4().hex[:8], "running", "waiting for the camera", reason="manual", started_utc=_utc())
        self.run_state = run

        def go() -> None:
            try:
                with self.camera.exclusive() as dev:
                    ready.set()
                    self.run_locked(dev, "manual", run)
            except DeviceError as exc:  # camera busy or missing: nothing started
                run.state, run.error, run.finished_utc = "failed", str(exc), _utc()
                problem.append(exc)
                ready.set()

        th = threading.Thread(target=go, name="autofocus", daemon=True)
        th.start()
        ready.wait(10)
        if problem:
            raise problem[0]
        if wait:
            th.join()
        return run

    def cancel(self) -> None:
        if self.run_state.state == "running":
            self._cancel.set()
            try:
                self.camera.abort()
                self.focuser.abort()
            except DeviceError:
                pass

    def run_locked(self, dev: str, reason: str, run: AfRun | None = None) -> AfRun:
        """Run with the camera lock already held (Autorun hooks and start())."""
        s = self.settings
        self._cancel.clear()
        run = run or AfRun(uuid.uuid4().hex[:8], "running", "starting", reason=reason, started_utc=_utc())
        run.step = "starting"
        self.run_state = run
        foc = self.focuser.device()
        pos0 = self.focuser.status().get("position")
        if pos0 is None:
            run.state, run.error = "failed", f"{foc} has not reported its position"
            return run
        run.start_position = int(pos0)
        try:   # a restart in the middle must not leave the focuser at a scan point (it could be hundreds of steps out)
            write_atomic(self.inprogress_file, json.dumps({"start_position": run.start_position, "utc": _utc()}))
        except OSError:
            pass
        top = self.focuser.status().get("max")
        slot = self.wheel.status().get("slot") if self.wheel.find() else None
        exposure = float(s.exposures_by_filter.get(str(slot), s.exposure_s)) if slot else s.exposure_s
        log.info("autofocus (%s) from %d: %d x %d steps, %gs bin%d", reason, pos0, 2 * s.points + 1, s.step,
                 exposure, s.binning)
        try:
            self.camera.configure(dev, "light", s.gain, None, s.binning)
            lo, hi = 0, int(top) if top is not None else 10 ** 9
            positions = sorted({min(hi, max(lo, run.start_position + s.step * i)) for i in range(-s.points,
                                                                                                  s.points + 1)})
            self._scan(dev, run, positions, exposure, approach=True)
            fit = self._fit(run)
            edge = fit.get("edge")
            if edge:  # the minimum is outside what was scanned: look further that way once
                run.step = f"best focus is beyond the {edge} end: extending the scan"
                if edge == "low":
                    first = min(p["position"] for p in run.points)
                    more = sorted({max(lo, first - s.step * i) for i in range(1, s.points + 1)} - {first})
                else:
                    last = max(p["position"] for p in run.points)
                    more = sorted({min(hi, last + s.step * i) for i in range(1, s.points + 1)} - {last})
                if more:
                    self._scan(dev, run, more, exposure, approach=edge == "low")
                    fit = self._fit(run)
            if fit.get("edge") or fit.get("error"):
                raise DeviceError(fit.get("error") or f"best focus is still at the {fit['edge']} end of the scan; "
                                  "focus closer by hand or use a bigger step")
            if s.fine_pass and s.step >= 2:
                fit = self._fine_pass(dev, run, fit, exposure, lo, hi)
            best = int(round(min(hi, max(lo, fit["best"]))))
            run.step = f"moving to best focus {best}"
            self._move(best, approach=True)
            run.step = "check frame"
            stats = self._shoot(dev, run, exposure, len(run.points) + 1)
            fstat = self.focuser.status()
            run.result = {"position": best, "hfr": stats.get("hfr"), "stars": stats.get("stars"),
                          "fit_hfr": round(float(fit["min_hfr"]), 3), "temperature_c": fstat.get("temperature_c"),
                          "filter": self.wheel.status().get("filter") if self.wheel.find() else None,
                          "utc": _utc(), "reason": reason}
            if stats.get("hfr") and stats["hfr"] > 1.5 * fit["min_hfr"]:
                run.result["warning"] = (f"check frame HFR {stats['hfr']:.2f} is well above the curve's "
                                         f"{fit['min_hfr']:.2f} (seeing or clouds?)")
            run.state, run.step = "done", f"focused at {best}, HFR {stats.get('hfr')}"
            self.history.append({**run.result, "points": run.points, "fit": run.fit})
            self.history = self.history[-50:]
            self._write(self.history_file, self.history)
            if hasattr(self.focuser, "focus_found"):
                self.focuser.focus_found()
            log.info("autofocus done: %s", run.step)
        except (_Aborted, _Cancelled):
            run.state, run.error = "cancelled", "stopped by request"
            self._restore(run)
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run.state, run.error = "failed", str(exc)
            log.error("autofocus failed: %s", exc)
            self._restore(run)
        finally:
            run.finished_utc = _utc()
            self.inprogress_file.unlink(missing_ok=True)
        return run

    def restore_interrupted(self, wait_s: float = 180.0) -> None:
        """At startup: an autofocus cut off by a restart left the focuser at one of its scan points; move it
        back to where that run started (a focuser move only). Runs in the background."""
        try:
            pos = int(json.loads(self.inprogress_file.read_text())["start_position"])
        except (OSError, ValueError, KeyError, TypeError):
            return

        def go() -> None:
            end = time.monotonic() + wait_s
            while time.monotonic() < end:
                try:
                    if self.focuser.status().get("position") is not None:
                        break
                except Exception:  # noqa: BLE001 - not connected yet
                    pass
                self.sleep(2.0)
            try:
                log.warning("autofocus was interrupted by a restart: focuser back to %d, where it started", pos)
                self.focuser.move_to(pos)
                self.inprogress_file.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                log.error("could not put the focuser back to %d after an interrupted autofocus: %s", pos, exc)
        threading.Thread(target=go, name="af-restore", daemon=True).start()

    def _restore(self, run: AfRun) -> None:
        if run.start_position is None:
            return
        self._cancel.clear()
        self.camera._abort.clear()  # noqa: SLF001 - our own stop must not block going back
        # The log can say "back to the start position" while the focuser stopped elsewhere, and a plan then takes
        # lights hundreds of steps out. The position is read back; a second try when it is off, and the run says
        # plainly where the focuser really is.
        for attempt in (1, 2):
            try:
                run.step = f"back to the start position {run.start_position}"
                self._move(run.start_position, approach=True)
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    run.error += f"; could not return to {run.start_position}: {exc}"
                    return
                continue
            try:
                got = self.focuser.status().get("position")
            except Exception:  # noqa: BLE001 - cannot be read: the move itself said it was done
                return
            if got is None or abs(int(got) - int(run.start_position)) <= RESTORE_TOL_STEPS:
                return
            if attempt == 2:
                run.error += (f"; the focuser is at {got}, not back at the start position {run.start_position}: "
                              "focus before taking lights")

    def _scan(self, dev: str, run: AfRun, positions: list[int], exposure: float, approach: bool,
              tag: int = 1) -> None:
        n_frames = max(1, int(self.settings.frames_per_point))
        for n, p in enumerate(positions):
            label = "fine pass, " if tag == 2 else ""
            self._move(p, approach=approach and n == 0)
            hfrs, stars = [], []
            for k in range(n_frames):
                run.step = f"{label}point {len(run.points) + 1}: focuser {p}" + (f", frame {k + 1}/{n_frames}"
                                                                               if n_frames > 1 else "")
                st = self._shoot(dev, run, exposure, len(run.points) * n_frames + k + 1)
                stars.append(int(st.get("stars") or 0))
                if st.get("hfr"):
                    hfrs.append(float(st["hfr"]))
            point = {"position": p, "hfr": round(float(np.median(hfrs)), 3) if hfrs else None,
                     "stars": int(np.median(stars)) if stars else 0}
            if len(hfrs) > 1:
                point["spread"] = round(max(hfrs) - min(hfrs), 3)  # how much the frames at this point disagreed
            if tag == 2:
                point["pass"] = 2
            run.points.append(point)
            run.points.sort(key=lambda q: q["position"])

    def _fine_pass(self, dev: str, run: AfRun, coarse: dict, exposure: float, lo: int, hi: int) -> dict:
        """Scan five points at half the step around the first result and fit them (with the first-pass
        points close by). Keeps the first result if the fine fit is not clearly usable."""
        s = self.settings
        fine_step = max(1, s.step // 2)
        centre = int(round(coarse["best"]))
        positions = sorted({min(hi, max(lo, centre + fine_step * i)) for i in range(-2, 3)})
        run.step = f"fine pass around {centre}, {fine_step} steps apart"
        self._scan(dev, run, positions, exposure, approach=True, tag=2)
        near = [p for p in run.points if p.get("pass") == 2 or abs(p["position"] - centre) <= 2 * s.step]
        fine = self._fit(run, near, fine_step, half=3 * fine_step + 0.5, store=False)
        if fine.get("error") or fine.get("edge") or fine.get("r2", 0) < 0.3:
            coarse["fine_pass"] = {"used": False, "why": fine.get("error") or (f"best is at the {fine['edge']} end"
                                   if fine.get("edge") else f"fit too loose (r2 {fine.get('r2')})")}
            run.fit = coarse
            return coarse
        fine["fine_pass"] = {"used": True, "coarse_best": round(coarse["best"], 1), "step": fine_step}
        run.fit = fine
        return fine

    def _shoot(self, dev: str, run: AfRun, exposure: float, index: int) -> dict:
        if self._cancel.is_set():
            raise _Cancelled
        cap = Capture(f"af{run.id}{index}", "exposing", "light", exposure, "none", "", _utc())
        self.camera.capture = cap
        stats = self.camera.frame(dev, cap, index)
        cap.state, cap.finished_utc = "done", _utc()
        return stats

    def _move(self, position: int, approach: bool) -> None:
        b = self.settings.backlash
        cur = self.focuser.status().get("position")
        if approach and b and cur is not None and position <= cur:
            self._move_to(max(0, position - b))  # come back up to the target, always from the same side
        self._move_to(position)

    def _settled(self, start: float | None = None) -> float | None:
        """Wait until the focuser's position stops changing (at most ~30 s); the position then. Still at ``start``
        (a move not begun yet) does not count as stopped for the first NOT_STARTED_POLLS polls."""
        last, same = None, 0
        for i in range(150 + NOT_STARTED_POLLS):
            if self._cancel.is_set():
                raise _Cancelled
            pos = self.focuser.status().get("position")
            same = same + 1 if pos is not None and pos == last else 0
            waiting = start is not None and pos is not None and abs(pos - start) <= 1 and i < NOT_STARTED_POLLS
            if same >= SETTLE_POLLS and not waiting:
                return pos
            last = pos
            self.sleep(0.2)
        return last

    def _move_to(self, position: int) -> None:
        # A focuser can fail moves over ~1000 steps ("Failed to set position. Error: 5"); a refocus's long jump to
        # the scan's first point then leaves it there and sessions are recorded out of focus. Long moves go in steps
        # of MAX_MOVE_STEPS or less, every rig
        cur = self.focuser.status().get("position")
        while cur is not None and abs(position - cur) > MAX_MOVE_STEPS:
            cur = int(cur) + (MAX_MOVE_STEPS if position > cur else -MAX_MOVE_STEPS)
            self._move_one(cur)
            cur = self.focuser.status().get("position")
        self._move_one(position)

    def _move_one(self, position: int) -> None:
        before = self.focuser.status().get("position")
        self.focuser.move_to(position)
        deadline = time.monotonic() + 180
        tries, moved, polls, alert_waited = 1, False, 0, False
        self.sleep(0.3)  # give the move time to start before reading "moving"
        while True:
            if self._cancel.is_set():
                raise _Cancelled
            st = self.focuser.status()
            if st.get("alert"):
                if tries > 1 and not alert_waited:
                    # a second ask can land while the first move (slow to start in the cold) was under
                    # way; the focuser refuses it (EAF error 5, "moving") but the first move still finishes
                    alert_waited = True
                    pos = self._settled(start=before)
                    if pos is not None and abs(pos - position) <= 1:
                        self.sleep(1.0)
                        return
                    log.info("focuser error after asking again; settled at %s: asking once more", pos)
                    self.focuser.move_to(position)
                    tries, moved, polls = tries + 1, False, 0
                    before = pos
                    self.sleep(0.3)
                    continue
                raise DeviceError("the focuser reported an error")
            pos = st.get("position")
            not_started = (not moved and pos is not None and before is not None and abs(pos - before) <= 1
                           and abs(position - before) > 1)
            if st.get("moving"):
                moved = True
            elif pos is not None and abs(pos - position) <= 1:
                self.sleep(1.0)  # arrived: let the focuser and the image train settle before the frame
                return
            elif not_started and polls < NOT_STARTED_POLLS:
                pass   # not started yet: a slow start is not a short stop
            elif pos is not None and (moved or polls >= SHORT_POLLS):
                # stopped, but short: an EAF now and then stops ~90 steps short moving in and says it has arrived,
                # and solar focus would wait out the 3 minutes. Asked again, it gets there.
                if tries >= MOVE_TRIES:
                    raise DeviceError(f"the focuser stopped at {pos:.0f}, not {position} ({tries} tries)")
                log.info("focuser stopped at %.0f, not %d: asking again", pos, position)
                self.focuser.move_to(position)
                tries, moved, polls, before = tries + 1, False, 0, pos
                self.sleep(0.3)
                continue
            if time.monotonic() > deadline:
                raise DeviceError(f"the focuser did not reach {position}")
            polls += 1
            self.sleep(0.2)

    def _fit(self, run: AfRun, points: list[dict] | None = None, step: int | None = None,
             half: float | None = None, store: bool = True) -> dict:
        s = self.settings
        step = step or s.step
        good = [p for p in (run.points if points is None else points) if p["hfr"] and p["stars"] >= s.min_stars]
        if len(good) < 5:
            err = {"error": f"only {len(good)} points with at least {s.min_stars} stars (need 5): "
                            "check the exposure, focus closer by hand, or point at more stars"}
            if store:
                run.fit = err
            return err
        lowest = min(good, key=lambda p: p["hfr"])["position"]
        xs_all = [p["position"] for p in good]
        fit: dict = {"lowest_point": lowest}
        if lowest == min(xs_all) and lowest > 0:
            fit["edge"] = "low"
        elif lowest == max(xs_all):
            fit["edge"] = "high"
        # fit a window centred on the lowest point, so a lopsided scan does not pull the result sideways,
        # and fit HFR^2: for the hyperbola-shaped curves real stars give, HFR^2 is exactly a parabola
        half = half or s.points * step + 0.5
        win = [p for p in good if abs(p["position"] - lowest) <= half]
        if len(win) < 5:
            win = sorted(good, key=lambda p: abs(p["position"] - lowest))[:5]
        x = np.array([p["position"] for p in win], dtype=float)
        y = np.array([p["hfr"] for p in win], dtype=float)
        w = np.sqrt(np.array([p["stars"] for p in win], dtype=float))
        x0, sc = x.mean(), max(1.0, float(step))
        a, b, c = np.polyfit((x - x0) / sc, y ** 2, 2, w=w)
        if a <= 0:
            fit.setdefault("error", "no V-curve (HFR does not rise on both sides): use a bigger step")
        else:
            best = x0 + sc * (-b / (2 * a))
            pred = np.sqrt(np.clip(np.polyval([a, b, c], (x - x0) / sc), 0, None))
            ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum()) or 1e-9
            min_sq = float(np.polyval([a, b, c], (best - x0) / sc))
            fit.update({"a": float(a), "b": float(b), "c": float(c), "x0": float(x0), "scale": sc, "squared": True,
                        "best": float(best), "min_hfr": float(np.sqrt(max(min_sq, 0.0))) or float(y.min()),
                        "r2": round(1 - ss_res / ss_tot, 3), "used": [int(v) for v in x]})
            if not min(xs_all) <= best <= max(xs_all):
                fit.setdefault("edge", "low" if best < min(xs_all) else "high")
        if store:
            run.fit = fit
        return fit

    # ------------------------------------------------------------- triggers
    def _last(self) -> dict:
        return self.history[-1] if self.history else {}

    def temp_threshold_c(self) -> float:
        """The temperature change that calls for a refocus: the one set, or by the focal ratio (fast optics, f/5.5
        or faster: 1.5 C; slower: 2.5 C; unknown: 2 C); 0: never."""
        s = self.settings
        if s.temp_change_c:
            return float(s.temp_change_c)
        if not s.temp_auto:
            return 0.0
        try:
            f = float(self.f_ratio()) if self.f_ratio else 0.0
        except Exception:  # noqa: BLE001
            f = 0.0
        return 2.0 if not f else 1.5 if f <= 5.5 else 2.5

    def _filter_moved(self) -> str:
        """Why to refocus for the filter: it is not the one the last autofocus ran on ("" when it is). With filter
        offsets on, a filter change moves the focuser by its offset instead (no refocus on each object)."""
        if not self.settings.on_filter_change or self.settings.use_filter_offsets:
            return ""
        now, last = self.wheel.status().get("filter"), self._last().get("filter")
        if now and now != last:
            return f"filter changed to {now}" + (f" (last focus: {last})" if last else "")
        return ""

    def _count_jumped(self) -> str:
        """Why to refocus because the focuser's count jumped on a reconnect, or ""."""
        j = getattr(self.focuser, "position_jump", None)
        if not j or j.get("tries", 0) >= 2:   # two failed tries: the plan's usual triggers take over (no AF loop)
            return ""
        j["tries"] = j.get("tries", 0) + 1
        return f"the focuser's count jumped {j['steps']:+d} steps on a reconnect"

    def _temp_moved(self) -> str:
        """Why to refocus for the temperature: it moved the set amount since the last focus ("" when not)."""
        last, limit = self._last(), self.temp_threshold_c()
        if not limit or last.get("temperature_c") is None:
            return ""
        t = self.focuser.status().get("temperature_c")
        if t is not None and abs(t - last["temperature_c"]) >= limit:
            d = t - last["temperature_c"]
            return f"temperature {abs(d):.1f} C {'warmer' if d > 0 else 'colder'}"   # the page converts it to °F
        return ""

    def _recent_focus(self) -> str:
        """Why the last autofocus still holds (so a plan's start-up focus is not needed), or "" when it does not."""
        s, last = self.settings, self._last()
        if not s.recent_min or not last.get("utc"):
            return ""
        try:
            then = datetime.strptime(last["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            return ""
        age_min = (datetime.now(timezone.utc) - then).total_seconds() / 60
        if not 0 <= age_min <= s.recent_min:
            return ""
        f = self.focuser.status()
        if f.get("position") is None or last.get("position") is None or abs(f["position"] - last["position"]) > 2:
            return ""                                  # moved by hand (or unknown): focus again
        if self.wheel.find() and self.wheel.status().get("filter") != last.get("filter"):
            return ""
        t, t0 = f.get("temperature_c"), last.get("temperature_c")
        if t is not None and t0 is not None and abs(t - t0) >= RECENT_TEMP_C:
            return ""
        return f"focused {age_min:.0f} min ago at {last['position']}, nothing moved since"

    def _before_autorun(self, dev: str, cap: Capture) -> None:
        """Once at the start of a plan (each next target refocuses only for a new filter or a temperature
        change, not on every target), or before each Autorun outside a plan."""
        started = self.plan_started() if self.plan_started else ""
        focused_in_plan = bool(started) and self._last().get("utc", "") >= started
        if jumped := self._count_jumped():
            self._triggered(dev, cap, jumped)
        elif self.settings.before_autorun and not focused_in_plan:
            if held := self._recent_focus():
                log.info("autofocus before Autorun skipped: %s", held)
                self.skipped = {"utc": _utc(), "why": held}
            else:
                self._triggered(dev, cap, "before Autorun")
        elif why := self._filter_moved() or self._temp_moved():
            self._triggered(dev, cap, why)

    def _between_frames(self, dev: str, cap: Capture) -> None:
        s, last = self.settings, self._last()
        why = self._count_jumped() or self._filter_moved()
        if why:
            pass
        elif s.every_frames and (cap.index - 1) % s.every_frames == 0:
            why = f"every {s.every_frames} frames"
        elif s.every_hours and last.get("utc"):
            then = datetime.strptime(last["utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if (datetime.now(timezone.utc) - then).total_seconds() / 3600 >= s.every_hours:
                why = f"every {s.every_hours:g} h"
        if not why:
            why = self._temp_moved()
        if why:
            self._triggered(dev, cap, why)

    def _triggered(self, dev: str, cap: Capture, why: str) -> None:
        log.info("autofocus triggered: %s", why)
        run = self.run_locked(dev, why)
        self.camera.capture = cap  # the Autorun's own progress again
        if run.state == "cancelled":
            raise _Aborted
        if run.state != "done":
            log.warning("autofocus (%s) failed, imaging continues: %s", why, run.error)

    def _filter_changed(self, old: int | None, new: int) -> None:
        s = self.settings
        if not s.use_filter_offsets or old is None or old == new:
            return
        delta = int(s.offsets.get(str(new), 0)) - int(s.offsets.get(str(old), 0))
        if delta:
            log.info("filter %s -> %s: focus offset %+d steps", old, new, delta)
            self.focuser.move_by(delta)

    # --------------------------------------------------------------- status
    def status(self) -> dict:
        return {"settings": asdict(self.settings), "run": asdict(self.run_state), "history": self.history[-10:],
                "skipped": self.skipped, "temp_threshold_c": self.temp_threshold_c()}


class _Cancelled(Exception):
    pass
