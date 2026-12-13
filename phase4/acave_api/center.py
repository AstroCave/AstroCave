"""Plate solve and centre: go to a target, solve a frame with ASTAP, sync, go again until it is centred.

Each try takes one frame with the main camera (``exposure_s``, ``binning``), solves it near the target
(phase 3's ASTAP wrapper, settings from /etc/acave/guiding.toml [solver]), and measures how far the
image centre is from the target. Within ``tolerance_arcmin`` it is done; otherwise the mount is synced
to the solved position (J2000 -> equinox of date) and sent to the target again. If the mount refuses
to sync, the next Go To is aimed off by the measured error instead. At most ``max_tries`` frames.
Settings live in <state_dir>/center.json.
"""

from __future__ import annotations

import json
import logging
import shutil
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings
from . import astro, fits
from .camera import Capture, CameraService, _Aborted, _utc
from .config import ApiConfig
from .mount import MountService

log = logging.getLogger(__name__)
SETTLE_AFTER_GOTO_S = 2.0  # after a correcting Go To: the mount steadies before the check frame
SETTLE_AFTER_SLEW_S = 5.0  # after the first, long Go To (a frame 4 s after one did not solve)

try:  # phase 3
    from acave_guide import config as guide_config
    from acave_guide import solve as astap
    from acave_guide.errors import AcaveGuideError
except ImportError:  # pragma: no cover
    guide_config = astap = None  # type: ignore[assignment]
    AcaveGuideError = Exception  # type: ignore[assignment,misc]


@dataclass
class CenterSettings:
    exposure_s: float = 3.0
    binning: int = 2
    gain: int | None = None
    tolerance_arcmin: float = 1.0
    max_tries: int = 3
    search_radius_deg: float = 10.0
    # the filter for solve frames: "auto" = a broadband slot (Raw, L, Clear, ...: narrowband filters show too few
    # stars in a short frame), "" = whatever is in, or a filter name. The imaging filter is put back afterwards.
    solve_filter: str = "auto"

    def check(self) -> None:
        if not 0 < self.exposure_s <= 60 or self.binning not in (1, 2, 3, 4):
            raise ConfigError("exposure must be 0-60 s and binning 1-4")
        if not 0.1 <= self.tolerance_arcmin <= 30 or not 1 <= self.max_tries <= 6:
            raise ConfigError("tolerance must be 0.1-30 arcmin and tries 1-6")
        if not 0.5 <= self.search_radius_deg <= 180:
            raise ConfigError("search radius must be 0.5-180 deg")


@dataclass
class CenterRun:
    id: str = ""
    kind: str = ""  # center | solve
    state: str = "idle"  # idle | running | done | failed | cancelled
    step: str = ""
    error: str = ""
    label: str = ""
    target: dict = field(default_factory=dict)  # J2000 {ra_hours, dec_deg}
    tries: list[dict] = field(default_factory=list)  # {"ra_hours", "dec_deg", "error_arcmin", "rotation_deg"}
    result: dict = field(default_factory=dict)
    started_utc: str = ""
    finished_utc: str = ""


Solver = Callable[[Path, float | None, float | None, float], dict]


def astap_solver(path: Path, ra_deg: float | None, dec_deg: float | None, radius_deg: float,
                 focal_length_mm: float | None = None) -> dict:
    """phase 3's ASTAP: J2000 {ra_deg, dec_deg, scale_arcsec_px, rotation_deg}. ``focal_length_mm`` (the
    Telescope settings) sets the field size it searches for; without it phase 3's configuration does."""
    if astap is None or guide_config is None:
        raise DeviceError("plate solving needs phase 3 (ASTAP) installed")
    cfg = guide_config.load().solver
    try:
        return astap.solve(cfg, path, ra_deg, dec_deg, radius_deg, focal_length_mm=focal_length_mm or None).as_dict()
    except AcaveGuideError as exc:
        raise DeviceError(f"plate solve failed: {exc}") from exc


def guide_picture_solver(path: Path, ra_deg: float | None, dec_deg: float | None, radius_deg: float,
                         fov_deg: float) -> dict:
    """A guide camera picture (its streaks are put on the sky by its own solve): ``fov_deg`` its height, from
    the guide camera's pixel scale (0: ASTAP searches). Returns astap_solver's dict, with the CD matrix."""
    if astap is None or guide_config is None:
        raise DeviceError("plate solving needs phase 3 (ASTAP) installed")
    cfg = guide_config.load().solver
    try:
        return astap.solve(cfg, path, ra_deg, dec_deg, radius_deg, fov=fov_deg if fov_deg > 0 else None).as_dict()
    except AcaveGuideError as exc:
        raise DeviceError(f"plate solve failed: {exc}") from exc


def frame_mid_time(path: Path, seconds: float, fallback: float) -> float:
    """Mid-exposure (unix s) from the frame's DATE-OBS (the driver's exposure start, UTC), else ``fallback``."""
    try:
        v = fits.header(path).get("DATE-OBS")
        if isinstance(v, str) and v:
            t = datetime.fromisoformat(v.rstrip("Z")).replace(tzinfo=timezone.utc)
            if abs(t.timestamp() - fallback) < 600:   # a camera clock far off is not trusted
                return t.timestamp() + seconds / 2.0
    except (OSError, ValueError):
        pass
    return fallback


BROADBAND = re.compile(r"^(raw|none|empty|clear|open|l|lum|luminance|uv[/ -]?ir([ -]?cut)?|ir[ -]?cut)$", re.I)


def solve_slot(names: list[str], want: str, current: int | None = None) -> int | None:
    """The filter slot (1-based) for solve frames: ``want`` "auto" = the filter already in if it is broadband (no
    swap: another filter's glass focuses elsewhere: solve frames through UV/IR come out blurred while
    imaging through Raw), else the first broadband one; "" = none."""
    if not want:
        return None
    if want == "auto":
        if current and 1 <= current <= len(names) and BROADBAND.match(names[current - 1].strip()):
            return current
        return next((i + 1 for i, n in enumerate(names) if BROADBAND.match(n.strip())), None)
    return next((i + 1 for i, n in enumerate(names) if n.strip().lower() == want.strip().lower()), None)


class CenterService:
    def __init__(self, cfg: ApiConfig, mount: MountService, camera: CameraService, solver: Solver = astap_solver,
                 wheel=None) -> None:
        self.cfg, self.mount, self.camera, self.solver, self.wheel = cfg, mount, camera, solver, wheel
        self._restore_slot: int | None = None  # the imaging filter, while solve frames use another
        self.file = cfg.state_dir / "center.json"
        self.settings = CenterSettings()
        try:
            data = json.loads(self.file.read_text())
            self.settings = CenterSettings(**{k: v for k, v in data.items() if k in {f.name for f in fields(CenterSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        self.run = CenterRun()
        self._cancel = threading.Event()
        self._held: str | None = None  # camera device already held by the caller (center_locked)
        self.last_scale: float | None = None  # arcsec per unbinned pixel from the last solve (field size)
        self.last_scale_utc = ""
        self.last_rotation: float | None = None  # camera angle on the sky from the last solve (deg), for plan checks
        self.last_rotation_utc = ""
        self.on_solved = None  # (solution) -> None, after each solve; the camera preview is that frame
        self.on_scale = None  # (arcsec per unbinned pixel) -> None, after each solve (the Telescope settings)
        self._scale_file = cfg.state_dir / "last-solve.json"
        try:  # kept across restarts: the measured focal length should not vanish with an update
            d = json.loads(self._scale_file.read_text())
            if d.get("scale_arcsec_px") is not None:
                self.last_scale, self.last_scale_utc = float(d["scale_arcsec_px"]), str(d.get("utc", ""))
            if d.get("rotation_deg") is not None:
                self.last_rotation = float(d["rotation_deg"])
                self.last_rotation_utc = str(d.get("rotation_utc", ""))
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(CenterSettings)}
        if unknown:
            raise ConfigError(f"unknown centring setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(CenterSettings, self.settings, changes)
        new.check()
        self.settings = new
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        return asdict(new)

    # ----------------------------------------------------------------- runs
    def _begin(self, kind: str, label: str, target: dict) -> CenterRun:
        if self.run.state == "running":
            raise DeviceError(f"already {'centring' if self.run.kind == 'center' else 'solving'}")
        self.camera.device()
        self.camera.stop_live(wait=True)
        self._cancel.clear()
        self.run = CenterRun(uuid.uuid4().hex[:8], kind, "running", "starting", label=label, target=target,
                             started_utc=_utc())
        return self.run

    def center(self, ra_hours: float, dec_deg: float, label: str = "", confirm: bool = False,
               wait: bool = False, check_horizon: bool = True, tolerance_arcmin: float | None = None) -> CenterRun:
        """Go to a J2000 target and centre it by plate solving (within ``tolerance_arcmin``, else the setting)."""
        if not confirm:
            raise DeviceError("a goto needs confirming: it can move the mount a long way")
        self._check_horizon = check_horizon
        target = {"ra_hours": ra_hours, "dec_deg": dec_deg}
        if tolerance_arcmin is not None:
            target["tolerance_arcmin"] = float(tolerance_arcmin)
        run = self._begin("center", label, target)
        th = threading.Thread(target=self._center, args=(run,), name="center", daemon=True)
        th.start()
        if wait:
            th.join()
        return run

    def solve_here(self, wait: bool = False) -> CenterRun:
        """Plate solve where the scope points now (no motion)."""
        run = self._begin("solve", "here", {})
        th = threading.Thread(target=self._solve_here, args=(run,), name="solve", daemon=True)
        th.start()
        if wait:
            th.join()
        return run

    def center_locked(self, dev: str, ra_hours: float, dec_deg: float, label: str = "") -> CenterRun:
        """Centre now, in the caller's thread, with the camera the caller already holds (Autorun)."""
        if self.run.state == "running":
            raise DeviceError("already centring")
        self._check_horizon = True  # an override is for one Go To from the page, never for Autorun
        self._cancel.clear()
        self.run = run = CenterRun(uuid.uuid4().hex[:8], "center", "running", "starting", label=label,
                                   target={"ra_hours": ra_hours, "dec_deg": dec_deg}, started_utc=_utc())
        self._held = dev
        try:
            self._center(run, goto_first=False)
        finally:
            self._held = None
        return run

    def cancel(self) -> None:
        if self.run.state == "running":
            self._cancel.set()
            self.mount.stop()

    def solve_for_alignment(self) -> tuple[dict, float]:
        """Take and solve one frame now, in the caller's thread (polar alignment): (the J2000 solution,
        mid-exposure in unix seconds)."""
        run = CenterRun(id=uuid.uuid4().hex[:8], kind="solve", state="running", label="polar alignment")
        hint = None
        try:
            pos = self.mount.status().get("position") or {}
            if "ra_hours" in pos:
                hint = (pos["ra_hours"], pos["dec_deg"])
        except DeviceError:
            pass
        when: list[float] = []
        return self._shoot_and_solve(run, hint, when), when[0]

    def _shoot_and_solve(self, run: CenterRun, hint: tuple[float, float] | None, when: list | None = None) -> dict:
        s = self.settings
        t0 = time.time()
        if self._held:
            cap = self._shoot(run, self._held)
        else:
            with self.camera.exclusive(timeout=10.0) as dev:
                t0 = time.time()
                cap = self._shoot(run, dev)
        path = Path(cap.path)
        if when is not None:   # when the frame was taken: the driver's DATE-OBS, else our clock
            when.append(frame_mid_time(path, cap.seconds, t0 + cap.seconds / 2.0))
        try:
            run.step = f"try {len(run.tries) + 1}: plate solving"
            if self._cancel.is_set():
                raise _Aborted
            radius = s.search_radius_deg if hint else 180.0
            sol = self.solver(path, hint[0] * 15.0 if hint else None, hint[1] if hint else None, radius)
            if sol.get("rotation_deg") is not None:
                try:
                    self.last_rotation, self.last_rotation_utc = float(sol["rotation_deg"]), _utc()
                except (TypeError, ValueError):
                    pass
            if sol.get("scale_arcsec_px"):
                self._record_scale(float(sol["scale_arcsec_px"]) / max(1, s.binning))
            elif sol.get("rotation_deg") is not None:
                self._keep_solve()
            if self.on_solved:
                try:
                    self.on_solved(sol)  # e.g. keep this frame for the Framing view
                except Exception:  # noqa: BLE001 - never spoils the solve
                    log.exception("on_solved failed")
            return sol
        except Exception:
            self._keep_failed(path)
            raise
        finally:
            path.unlink(missing_ok=True)

    def _keep_failed(self, path: Path) -> None:
        try:
            d = self.file.parent / "solve-failed"
            d.mkdir(exist_ok=True)
            shutil.copy2(path, d / f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}{path.suffix}")
            for old in sorted(d.iterdir())[:-5]:
                old.unlink(missing_ok=True)
        except OSError as exc:
            log.info("failed solve frame not kept: %s", exc)

    def _keep_solve(self) -> None:
        """The last solve's scale and camera angle, kept across restarts (last-solve.json)."""
        keep: dict = {}
        if self.last_scale is not None:
            keep.update(scale_arcsec_px=self.last_scale, utc=self.last_scale_utc)
        if self.last_rotation is not None:
            keep.update(rotation_deg=round(self.last_rotation, 2), rotation_utc=self.last_rotation_utc)
        try:
            self._scale_file.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(self._scale_file, json.dumps(keep) + "\n")
        except OSError as exc:
            log.warning("could not keep the last solve: %s", exc)

    def _record_scale(self, scale: float) -> None:
        self.last_scale, self.last_scale_utc = scale, _utc()
        self._keep_solve()
        if self.on_scale:
            try:
                self.on_scale(scale)
            except Exception:  # noqa: BLE001 - a settings problem must not fail the solve
                log.exception("updating the telescope settings from the solve failed")

    def use_solve_filter(self) -> str:
        """Put the solve filter in (remembering the imaging filter): its name, or "" if none is used."""
        if self.wheel is None or not self.settings.solve_filter:
            return ""
        try:
            st = self.wheel.status()
            if not st.get("device") or not st.get("connected"):
                return ""
            slot = solve_slot(st.get("names") or [], self.settings.solve_filter, st.get("slot"))
            if slot is None:
                return ""
            if st.get("slot") != slot:
                if self._restore_slot is None:
                    self._restore_slot = st.get("slot")
                log.info("solve frames: filter %s instead of %s", st["names"][slot - 1], st.get("filter"))
                self.wheel.set_slot(slot)
                self.wheel.wait_for(slot)
            return st["names"][slot - 1]
        except (DeviceError, ConfigError) as exc:
            log.warning("could not use the solve filter: %s", exc)
            return ""

    def restore_filter(self) -> None:
        """Put back the filter that was in before the solve frames."""
        slot, self._restore_slot = self._restore_slot, None
        if slot is None or self.wheel is None:
            return
        try:
            self.wheel.set_slot(slot)
            self.wheel.wait_for(slot)
            log.info("solve frames done: filter slot %d back", slot)
        except (DeviceError, ConfigError) as exc:
            log.warning("could not put the filter back (slot %s): %s", slot, exc)

    def _shoot(self, run: CenterRun, dev: str) -> Capture:
        s = self.settings
        self.use_solve_filter()
        self.camera.configure(dev, "light", s.gain, None, s.binning)
        cap = Capture(f"solve{run.id}{len(run.tries)}", "exposing", "light", s.exposure_s, "none", "", _utc())
        self.camera.capture = cap
        run.step = f"try {len(run.tries) + 1}: taking a {s.exposure_s:g} s frame"
        self.camera.frame(dev, cap, len(run.tries) + 1, keep=True)
        cap.state, cap.finished_utc = "done", _utc()
        return cap

    def _solve_here(self, run: CenterRun) -> None:
        try:
            hint = None
            try:
                pos = self.mount.status().get("position") or {}
                if "ra_hours" in pos:  # mount coordinates are of date; close enough for a hint
                    hint = (pos["ra_hours"], pos["dec_deg"])
            except DeviceError:
                pass
            sol = self._shoot_and_solve(run, hint)
            run.result = {"ra_hours": sol["ra_deg"] / 15.0, "dec_deg": sol["dec_deg"],
                          "scale_arcsec_px": sol.get("scale_arcsec_px"), "rotation_deg": sol.get("rotation_deg"),
                          "field_height_deg": sol.get("field_height_deg")}
            if hint:
                ra_now, dec_now = astro.precess_from_j2000(run.result["ra_hours"], run.result["dec_deg"], astro.now())
                run.result["mount_error_arcmin"] = round(astro.separation_deg(ra_now, dec_now, *hint) * 60, 2)
            run.state, run.step = "done", (f"solved: RA {sol.get('ra_hms')}, Dec {sol.get('dec_dms')}, "
                                           f"{sol.get('scale_arcsec_px')}\"/px, rotation {sol.get('rotation_deg')} deg")
        except _Aborted:
            run.state, run.error = "cancelled", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run.state, run.error = "failed", str(exc)
            log.error("plate solve failed: %s", exc)
        finally:
            self.restore_filter()
            run.finished_utc = _utc()

    def _goto(self, ra: float, dec: float, label: str) -> None:
        op = self.mount.goto(ra, dec, confirm=True, label=label, j2000=True, wait=True,
                             check_horizon=getattr(self, "_check_horizon", True))
        if op.state != "done":
            raise DeviceError(f"goto {op.state}: {op.error or op.step}")

    def _center(self, run: CenterRun, goto_first: bool = True) -> None:
        s, t = self.settings, run.target
        ra_t, dec_t = t["ra_hours"], t["dec_deg"]
        tol = float(t.get("tolerance_arcmin") or s.tolerance_arcmin)
        aim = (ra_t, dec_t)
        sync_ok = True
        try:
            if goto_first:
                run.step = f"going to {run.label or 'the target'}"
                self._goto(*aim, run.label)
                run.step = "settling"
                time.sleep(SETTLE_AFTER_SLEW_S)   # a frame 4 s after a long slew may not solve
            for i in range(1, s.max_tries + 1):
                if self._cancel.is_set():
                    raise _Aborted
                try:
                    sol = self._shoot_and_solve(run, (ra_t, dec_t))
                except DeviceError:
                    log.info("centre %s: try %d did not solve: one more frame", run.label, i)
                    sol = self._shoot_and_solve(run, (ra_t, dec_t))   # a blurred check frame: once more
                ra_s, dec_s = sol["ra_deg"] / 15.0, sol["dec_deg"]
                err = astro.separation_deg(ra_s, dec_s, ra_t, dec_t) * 60.0
                run.tries.append({"ra_hours": round(ra_s, 6), "dec_deg": round(dec_s, 5),
                                  "error_arcmin": round(err, 2), "rotation_deg": sol.get("rotation_deg"),
                                  "scale_arcsec_px": sol.get("scale_arcsec_px")})
                log.info("centre %s: try %d is %.2f arcmin off", run.label, i, err)
                if err <= tol:
                    run.state, run.step = "done", f"centred: {err:.2f}' from {run.label or 'the target'} after {i} " \
                                                  f"{'try' if i == 1 else 'tries'}"
                    run.result = run.tries[-1]
                    return
                if i == s.max_tries:
                    break
                if sync_ok:
                    try:
                        run.step = f"try {i}: {err:.1f}' off, syncing the mount"
                        self.mount.sync(*astro.precess_from_j2000(ra_s, dec_s, astro.now()))
                    except DeviceError as exc:
                        log.warning("sync refused (%s); aiming off by the measured error instead", exc)
                        sync_ok = False
                if not sync_ok:  # point past the target by the error just measured
                    dra = (ra_t - ra_s + 12.0) % 24.0 - 12.0
                    aim = ((aim[0] + dra) % 24.0, max(-90.0, min(90.0, aim[1] + (dec_t - dec_s))))
                run.step = f"try {i}: {err:.1f}' off, going again"
                self._goto(*aim, run.label)
                run.step = f"try {i}: settling"
                time.sleep(SETTLE_AFTER_GOTO_S)   # a check frame right after the move may not solve
            last = run.tries[-1]["error_arcmin"] if run.tries else None
            raise DeviceError(f"still {last}' off after {s.max_tries} tries (tolerance {tol:g}')")
        except _Aborted:
            run.state, run.error = "cancelled", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the run
            run.state, run.error = "failed", str(exc)
            log.error("centring failed: %s", exc)
        finally:
            self.restore_filter()
            run.finished_utc = _utc()

    def status(self) -> dict:
        return {"settings": asdict(self.settings), "run": asdict(self.run),
                "available": astap is not None}
