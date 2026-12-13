"""Guide camera live view and guiding controls, through PHD2 (PHD2 owns the guide camera).

A background thread keeps a connection to PHD2's event server, follows its events (state, guide
steps for RMS, star lost, alerts) and, while someone is looking at the guide view, keeps PHD2
looping exposures and fetches the current frame (``save_image``: PHD2 writes a FITS file in its
data folder, AstroCave turns it into a JPEG and deletes the file). If AstroCave started the looping only
for the view, it stops it again once nobody has looked for ``view_timeout_s``; guiding is never
stopped that way.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

from acave_devices.errors import DeviceError

from .config import ApiConfig
from .preview import make_preview

log = logging.getLogger(__name__)
HISTORY_STEPS = 7200  # guide steps kept for the graph (4 h at 2 s)
# PHD2 guide algorithm settings AstroCave may change, with PHD2's own limits (minMove in guide-camera pixels;
# aggression and hysteresis as fractions, 0.7 = 70 %; Lowpass2's aggressiveness in %)
PARAM_LIMITS = {"minMove": (0.0, 5.0), "aggression": (0.0, 2.0), "hysteresis": (0.0, 0.99),
                "aggressiveness": (0.0, 200.0), "fastSwitch": (0.0, 1.0)}
DEC_MODES = ("Auto", "North", "South", "Off")

try:  # phase 3 (installed in /opt/acave/phase3)
    from acave_guide.errors import AcaveGuideError
    from acave_guide.phd2 import Phd2Client
except ImportError:  # pragma: no cover - phase 3 not installed
    Phd2Client = None  # type: ignore[assignment,misc]
    AcaveGuideError = Exception  # type: ignore[assignment,misc]


START_WAIT_S = 45.0  # PHD2 must be calibrating or guiding this soon after being asked
# A passing cloud can take the guide star from SNR ~140 to 14; the star then jumps under failed guiding, and the
# guide-camera event watch once logged 27 false "events" (2 "meteors", an "aircraft"), two of which cut a frame short.
TROUBLE_AFTER_LOST_S = 60.0   # after a star lost, the guide pictures are not trusted for events this long
SNR_DROP = 0.35               # a guide star SNR under this share of its recent median: cloud (or worse)
# PHD2 can calibrate on a star near the edge (once 19 px from the left edge), walk it off the frame on a West step
# and "blunder on" for minutes while the plan waits.
EDGE_FRAC = 0.2       # find_star looks only in the middle of the frame: this share of each side is left out
CAL_STALL_S = 120.0   # a calibration with no new step for this long has stalled
CAL_LOST_S = 60.0     # a calibration still losing its star this long after it first lost it has failed
CAL_STALLED = "calibration stalled"


class GuideService:
    def __init__(self, cfg: ApiConfig, host: str = "127.0.0.1", port: int = 4400) -> None:
        self.cfg, self.gcfg = cfg, cfg.guide
        self.host, self.port = host, port
        self.preview_file = cfg.state_dir / "preview" / "guide_camera.jpg"
        self.client: Phd2Client | None = None
        self.lock = threading.RLock()  # one PHD2 conversation at a time
        self.connected = False
        self.error = "" if Phd2Client else "phase 3 (PHD2 client) is not installed"
        self.app_state = ""
        self.equipment = False
        self.exposure_ms: int | None = None
        self.durations: list[int] = []
        self.pixel_scale: float | None = None
        self.steps: deque[tuple[float, float]] = deque(maxlen=50)  # recent (RA, Dec) errors, px
        # the graph's history: every guide step for about the last 2-4 hours, with its corrections and the
        # events that explain jumps (dither, settling, star lost, calibration), as in PHD2's own graph
        self.history: deque[list] = deque(maxlen=HISTORY_STEPS)
        self.marks: deque[list] = deque(maxlen=400)
        self.star: dict = {}
        self._snrs: deque[float] = deque(maxlen=60)   # recent guide-star SNRs (about 2 min)
        self._star_lost_t = 0.0
        self.alerts: deque[dict] = deque(maxlen=10)
        self.frame_id = 0
        self.frame_utc = ""
        # A guide camera hung in its driver leaves the guide picture the same file for hours, which looks like a
        # capped scope. Kept: when the last new frame came, when frames were first wanted
        # without one, and the last frame's fingerprint (PHD2 can hand back the same picture again)
        self._frame_mono = 0.0
        self._want_since = 0.0
        self._frame_md5 = ""
        self.frame_stats: dict = {}
        self.calibrated: bool | None = None
        self.lock_xy: list[float] | None = None  # PHD2 lock position (camera pixels)
        self.star_xy: list[float] | None = None  # where the guide star is now (camera pixels)
        self.search_region: int | None = None
        self.calibration: dict = {}  # progress of the current calibration
        self.settle: dict = {}  # progress of settling after start/dither
        self.last_step = 0.0  # time.monotonic() of the last guide step
        self.last_error = ""  # last calibration/settle failure
        # An evening cloud settle failure could still show the next morning and look current. It now
        # carries its time, and clears once guiding calibrates or settles cleanly again
        self.last_error_utc = ""
        self.last_alert = ""  # PHD2's last Alert message
        self.cal_data: dict = {}  # PHD2's current calibration: declination, axis angles and rates, parity
        self._guide_asked = 0.0  # when guide() last asked PHD2 to guide (it reports failures only as events)
        self._cal_step_t = 0.0   # the last new calibration step (or its start)
        self._cal_lost_t0 = 0.0  # the first star lost in this calibration (0 = none)
        self.can_guide: Callable[[], str] | None = None  # returns why guiding cannot start ("" = fine)
        self.down_since = time.monotonic()  # when PHD2 was last found unreachable (or the service started)
        self._view_until = 0.0
        self.after_frame: list[Callable[[Path, dict], None]] = []  # each new guide frame (JPEG) and its state
        self.record_wanted: Callable[[], bool] | None = None  # frames wanted with nobody viewing (the recorder)
        self.parked: Callable[[], bool] | None = None  # the mount is parked
        self._we_looped = False
        self._next_frame = 0.0
        self._next_poll = 0.0
        self._seen = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.before_capture: Callable[[], None] | None = None  # e.g. stop AstroCave's own guide-camera live view
        self.logs = None  # GuideLogs: PHD2's guide logs, to fill the graph again after a restart
        self.multistar = MultiStarLog(Path(os.environ.get("ACAVE_PHD2_LOGS", str(Path.home() / "PHD2"))))

    # ------------------------------------------------------------ lifecycle
    def start(self) -> GuideService:
        if Phd2Client and self.gcfg.enabled:
            self._thread = threading.Thread(target=self._run, name="guide", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)
        with self.lock:
            if self.client:
                self.client.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if not self.connected:
                    self._connect()
                self._pump()
            except (AcaveGuideError, OSError, ValueError) as exc:
                if self.connected or self.error != str(exc):
                    log.warning("PHD2: %s", exc)
                self._drop(str(exc))
                self._stop.wait(self.gcfg.reconnect_s)
            except Exception:  # the guide thread must keep running
                log.exception("guide thread")
                self._stop.wait(self.gcfg.reconnect_s)

    def _connect(self) -> None:
        assert Phd2Client is not None
        with self.lock:
            c = Phd2Client(self.host, self.port, timeout=10.0).connect()
            self.client, self._seen = c, 0
            self.app_state = c.state()
            self.equipment = bool(c.call("get_connected"))
            self._refresh_settings()
            self._refresh_calibrated()
            self.connected, self.error = True, ""
            self._free_camera()  # PHD2 owns the guide camera from now on: AstroCave's own live view stops
        log.info("connected to PHD2 (%s, %s)", self.app_state, "equipment connected" if self.equipment
                 else "equipment not connected")

    def _drop(self, why: str) -> None:
        with self.lock:
            if self.client:
                self.client.close()
            if self.connected:
                self.down_since = time.monotonic()
            self.client, self.connected, self.error = None, False, why

    def _refresh_settings(self) -> None:
        c = self.client
        assert c is not None
        try:
            self.exposure_ms = int(c.call("get_exposure"))  # type: ignore[arg-type]
            self.durations = [int(x) for x in c.call("get_exposure_durations") or []]  # type: ignore[union-attr]
        except AcaveGuideError:
            pass
        try:
            sr = c.call("get_search_region")
            self.search_region = int(sr) if isinstance(sr, (int, float)) else None
        except AcaveGuideError:
            self.search_region = None
        try:
            ps = c.call("get_pixel_scale")
            self.pixel_scale = float(ps) if isinstance(ps, (int, float)) and ps > 0 else None
        except AcaveGuideError:
            self.pixel_scale = None

    def _refresh_calibrated(self) -> None:
        try:
            self.calibrated = bool(self.client.call("get_calibrated")) if self.client else None
        except AcaveGuideError:
            self.calibrated = None
        try:  # the details: where and how it was made (a missing answer must not unset "calibrated")
            cal = self.client.call("get_calibration_data", ["Mount"]) if self.client and self.calibrated else None
            self.cal_data = cal if isinstance(cal, dict) else {}
        except AcaveGuideError:
            self.cal_data = {}

    # ---------------------------------------------------------------- events

    def _pump(self) -> None:
        with self.lock:
            c = self.client
            assert c is not None
            c._read(0.2)  # noqa: SLF001 - PHD2 pushes events; read what has arrived
            for ev in c.events[self._seen:]:
                self._event(ev)
            self._seen = len(c.events)
            if len(c.events) > 2000:  # keep memory bounded on long nights
                del c.events[:1000]
                self._seen -= 1000
            now = time.monotonic()
            if now >= self._next_poll:  # events can be missed; PHD2's own answer is the truth
                self._next_poll = now + 3.0
                st = c.state()
                if st in ("Guiding", "Looping", "Stopped"):
                    self._refresh_calibrated()  # PHD2 can restore or redo a calibration without telling us
                try:
                    lp = c.call("get_lock_position")
                    self.lock_xy = [float(lp[0]), float(lp[1])] if isinstance(lp, list) and len(lp) == 2 else None
                except AcaveGuideError:
                    self.lock_xy = None
                if st != self.app_state and not (st == "Guiding" and self.app_state == "LostLock"):
                    self.app_state = st
                    if st in ("Stopped", "Looping"):
                        self.settle = {}
            viewing = now < self._view_until
            if viewing and self.app_state == "Stopped" and self.gcfg.loop_for_view and not self._direct_live():
                self._start_loop()
            elif not viewing and self._we_looped and self.app_state == "Looping":
                c.call("stop_capture")
                self._we_looped = False
                log.info("PHD2: stopped looping (nobody is watching the guide view)")
            elif (not viewing and self.gcfg.stop_when_parked and self.app_state in self.CAPTURING
                  and self._is_parked()):
                was = self.app_state
                c.call("stop_capture")
                self.app_state, self._we_looped = "Stopped", False
                log.info("PHD2: stopped (%s) - the mount is parked", was.lower())
            # the recorder takes frames whenever PHD2 is taking them anyway; it never starts the looping
            recording = bool(self.record_wanted and self.record_wanted())
            if (viewing or recording) and now >= self._next_frame and self.app_state in (
                    "Looping", "Guiding", "Calibrating", "Selected", "LostLock"):
                self._next_frame = now + max(self.gcfg.refresh_s, (self.exposure_ms or 1000) / 1000.0)
                if not self._want_since:
                    self._want_since = now
                self._grab_frame()
            elif not (viewing or recording) or self.app_state not in self.CAPTURING:
                self._want_since = 0.0   # nobody waits for frames: not stale
        self._stop.wait(0.05)

    def _event(self, ev: dict) -> None:
        name = ev.get("Event")
        if name == "AppState":
            self.app_state = str(ev.get("State", self.app_state))
        elif name in ("LoopingExposures",):
            if self.app_state not in ("Guiding", "Calibrating"):
                self.app_state = "Looping"
        elif name == "Alert":  # PHD2 telling the user something went wrong (no star, camera error, ...)
            self.last_alert = str(ev.get("Msg", "")).strip()
            if self.last_alert:
                self.alerts.append({"utc": _utc(), "text": "PHD2: " + self.last_alert, "level": "warn"})
                if "camera" in self.last_alert.lower():  # e.g. the camera timed out and was reconnected
                    self._mark("camera problem")
                log.warning("PHD2 alert: %s", self.last_alert)
        elif name == "StartCalibration":
            self.app_state, self.calibration, self.last_error = "Calibrating", {"direction": "", "step": 0}, ""
            self.last_error_utc = ""
            self._cal_step_t, self._cal_lost_t0 = time.monotonic(), 0.0
        elif name == "Calibrating":
            self.app_state = "Calibrating"
            if (ev.get("dir", ""), ev.get("step", 0)) != (self.calibration.get("direction"),
                                                          self.calibration.get("step")):
                self._cal_step_t = time.monotonic()
            self.calibration = {"direction": ev.get("dir", ""), "step": ev.get("step", 0),
                                "distance_px": ev.get("dist"), "state": ev.get("State", "")}
        elif name == "CalibrationComplete":
            self.calibration = {"done": True}
            self.calibrated = True
            self.last_error, self.last_error_utc = "", ""
            self._mark("calibrated")
        elif name == "CalibrationFailed":
            self.last_error, self.last_error_utc = f"calibration failed: {ev.get('Reason', '')}", _utc()
            self.calibration = {}
            self.alerts.append({"utc": _utc(), "text": self.last_error, "level": "bad"})
        elif name == "StartGuiding":
            self.app_state = "Guiding"
            self.steps.clear()
            self.calibration = {}
            self._mark("start")
        elif name == "GuidingDithered":
            self._mark("dither", f"{_num(ev.get('dx')):+.1f}, {_num(ev.get('dy')):+.1f} px")
        elif name == "SettleBegin":
            self.settle = {"settling": True, "distance_px": None}
        elif name == "Settling":
            self.settle = {"settling": True, "distance_px": ev.get("Distance"), "time_s": ev.get("Time"),
                           "need_s": ev.get("SettleTime"), "locked": ev.get("StarLocked")}
        elif name == "SettleDone":
            ok = int(ev.get("Status", 1)) == 0
            self.settle = {"settling": False, "ok": ok}
            self._mark("settled" if ok else "not settled")
            self.steps.clear()  # RMS describes guiding, not the approach after calibration or a dither
            if ok:
                self.last_error, self.last_error_utc = "", ""
            else:
                self.last_error, self.last_error_utc = f"did not settle: {ev.get('Error', '')}", _utc()
                self.alerts.append({"utc": _utc(), "text": self.last_error, "level": "warn"})
        elif name == "GuideStep":
            self.app_state = "Guiding"
            self.last_step = time.monotonic()
            self.steps.append((float(ev.get("RADistanceRaw", 0.0)), float(ev.get("DECDistanceRaw", 0.0))))
            self._history_step(ev)
            self.star = {k: ev.get(k) for k in ("SNR", "HFD", "StarMass") if k in ev}
            if isinstance(ev.get("SNR"), (int, float)):
                self._snrs.append(float(ev["SNR"]))
            if self.lock_xy and "dx" in ev and "dy" in ev:  # GuideStep offsets are from the lock position
                self.star_xy = [self.lock_xy[0] + float(ev["dx"]), self.lock_xy[1] + float(ev["dy"])]
        elif name == "StarSelected":
            if ev.get("X") is not None and ev.get("Y") is not None:
                self.star_xy = [float(ev["X"]), float(ev["Y"])]
        elif name == "StarLost":
            if self.calibration and not self.calibration.get("done") and not self._cal_lost_t0:
                self._cal_lost_t0 = time.monotonic()   # lost while calibrating: PHD2 may "blunder on"
            self.app_state = "LostLock"
            self._star_lost_t = time.monotonic()
            self._mark("star lost")
            self.alerts.append({"utc": _utc(), "text": f"star lost (SNR {ev.get('SNR', '?')})", "level": "warn"})
        elif name == "LockPositionSet":
            if ev.get("X") is not None and ev.get("Y") is not None:
                self.lock_xy = [float(ev["X"]), float(ev["Y"])]
        elif name == "LockPositionLost":
            self.lock_xy = None
        elif name in ("GuidingStopped", "LoopingExposuresStopped"):
            if self.app_state in ("Guiding", "LostLock", "Paused"):
                self._mark("stopped")
            self.app_state = "Stopped"
            self.settle = {}
        elif name == "Paused":
            self.app_state = "Paused"
        elif name == "Alert":
            self.alerts.append({"utc": _utc(), "text": str(ev.get("Msg", "")),
                                "level": "bad" if ev.get("Type") == "error" else "warn"})
        elif name == "ConfigurationChange":
            self._refresh_settings()

    def backfill(self, mount: str, hours: float = 16) -> None:
        """Fill the graph's history from ``mount``'s guiding in PHD2's logs (after a restart, e.g. an update)."""
        if self.logs is None or self.history or not mount:
            return
        try:
            steps, marks = self.logs.recent(mount, hours)
        except Exception as exc:  # noqa: BLE001 - a log that cannot be read leaves the graph empty
            log.warning("guide history from PHD2's logs: %s", exc)
            return
        self.history.extend(steps[-HISTORY_STEPS:])
        self.marks.extend(marks[-400:])
        if steps:
            log.info("guide graph: %d steps of %s from PHD2's guide logs", len(steps), mount)

    def _mark(self, kind: str, text: str = "") -> None:
        m = [round(time.time(), 1), kind, text]
        self.marks.append(m)
        if kind == "setting" and self.logs is not None:  # PHD2's log does not record these
            self.logs.save_mark(m)

    def _history_step(self, ev: dict) -> None:
        """[unix s, RA px, Dec px, RA pulse ms (+W -E), Dec pulse ms (+N -S), SNR, settling 0/1, limited 0/1]"""
        ra_ms = _num(ev.get("RADuration")) * (-1 if str(ev.get("RADirection", "")).lower().startswith("e") else 1)
        dec_ms = _num(ev.get("DECDuration")) * (-1 if str(ev.get("DECDirection", "")).lower().startswith("s") else 1)
        self.history.append([round(time.time(), 1), round(_num(ev.get("RADistanceRaw")), 3),
                             round(_num(ev.get("DECDistanceRaw")), 3), round(ra_ms), round(dec_ms),
                             round(_num(ev.get("SNR")), 1), 1 if self.settle.get("settling") else 0,
                             1 if ev.get("RALimited") or ev.get("DecLimited") else 0])

    def history_since(self, since: float = 0.0) -> dict:
        """The graph's data newer than ``since`` (unix seconds): steps, event marks and the pixel scale."""
        return {"steps": [s for s in list(self.history) if s[0] > since],
                "marks": [m for m in list(self.marks) if m[0] > since],
                "pixel_scale": self.pixel_scale, "now": round(time.time(), 1),
                "columns": ["t", "ra_px", "dec_px", "ra_ms", "dec_ms", "snr", "settling", "limited"]}

    # ---------------------------------------------------------------- frames
    CAPTURING = ("Looping", "Guiding", "Calibrating", "Selected", "LostLock")

    def capturing(self) -> bool:
        """PHD2 is taking exposures with the guide camera."""
        return self.connected and self.app_state in self.CAPTURING

    def _is_parked(self) -> bool:
        try:
            return bool(self.parked and self.parked())
        except Exception:  # noqa: BLE001 - not knowing is not parked
            return False

    def _free_camera(self) -> None:
        if self.before_capture:
            self.before_capture()

    def _ensure_equipment(self, c) -> None:
        """Ask PHD2, not our own memory, whether its camera and mount are connected, and connect them if not: a camera
        driver that crashed and was restarted by indiserver leaves PHD2 disconnected while we still thought it was
        connected (the plan then stops with "PHD2 is stopped")."""
        try:
            on = bool(c.call("get_connected"))
        except AcaveGuideError:
            on = self.equipment
        if not on:
            if self.equipment:
                log.warning("PHD2: its equipment had disconnected (a driver restart?): connecting it again")
            c.set_connected(True)
            self._refresh_settings()
        self.equipment = True

    def _start_loop(self) -> None:
        c = self.client
        assert c is not None
        self._free_camera()
        self._ensure_equipment(c)
        c.call("loop")
        self.app_state, self._we_looped = "Looping", True
        log.info("PHD2: looping guide exposures for the live view")

    def _grab_frame(self) -> None:
        c = self.client
        assert c is not None
        try:
            res = c.call("save_image", timeout=15.0)
        except AcaveGuideError as exc:
            if "no image" not in str(exc):
                log.debug("save_image: %s", exc)
            return
        path = Path(str((res or {}).get("filename", "")))  # type: ignore[union-attr]
        try:
            import hashlib  # noqa: PLC0415
            md5 = hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - a fingerprint, not security
            if md5 == self._frame_md5:
                log.debug("PHD2 gave the same guide frame again: not a new frame")
                return
            self.frame_stats = make_preview(path, self.preview_file, self.gcfg.preview_width)
            self._frame_md5 = md5
            self.frame_id += 1
            self.frame_utc = _utc()
            self._frame_mono = self._want_since = time.monotonic()
        except (OSError, ValueError) as exc:
            log.warning("guide frame %s: %s", path, exc)
            return
        finally:
            path.unlink(missing_ok=True)
        info = {"state": self.app_state, "settling": bool(self.settle.get("settling")),
                "trouble": self.guide_trouble(), "star_xy": list(self.star_xy) if self.star_xy else None,
                "stars": (self.frame_stats or {}).get("stars"), "exposure_ms": self.exposure_ms,
                "pixel_scale": self.pixel_scale, "src_width": (self.frame_stats or {}).get("width"),
                "cal": {k: self.cal_data.get(k) for k in ("xAngle", "yAngle")} if self.cal_data else {}}
        for f in self.after_frame:
            try:
                f(self.preview_file, info)
            except Exception:  # noqa: BLE001 - a listener must not stop the guide view
                log.exception("guide frame listener")

    def guide_trouble(self) -> str:
        """Why the guide pictures cannot be trusted for passing-object events now ("" when they can): the star was
        lost lately, or its SNR has dropped sharply (cloud). The star then jumps about and looks like a streak."""
        if self.app_state == "LostLock" or (self._star_lost_t and time.monotonic() - self._star_lost_t < TROUBLE_AFTER_LOST_S):
            return "the guide star was lost"
        if len(self._snrs) >= 10:
            ref = sorted(self._snrs)[len(self._snrs) // 2]
            if ref > 0 and self._snrs[-1] < SNR_DROP * ref:
                return f"the guide star faded (SNR {self._snrs[-1]:.0f}, was {ref:.0f}): cloud?"
        return ""

    # --------------------------------------------------------------- actions
    def _direct_live(self) -> bool:
        return bool(self.direct_live and self.direct_live())

    direct_live: Callable[[], bool] | None = None  # AstroCave is running the guide camera itself

    def keep_viewing(self) -> None:
        """The page is showing the guide view: keep frames coming for a while."""
        self._view_until = time.monotonic() + self.gcfg.view_timeout_s
        self._next_frame = min(self._next_frame, time.monotonic())

    def _client(self) -> Phd2Client:
        if not self.connected or self.client is None:
            raise DeviceError(f"PHD2 is not reachable{': ' + self.error if self.error else ''}")
        return self.client

    @staticmethod
    def _refused(exc: Exception) -> DeviceError:
        return DeviceError(str(exc).replace("PHD2 guide: ", "PHD2: "))

    def set_exposure(self, ms: int) -> None:
        with self.lock:
            c = self._client()
            if self.durations and ms not in self.durations:
                raise DeviceError(f"PHD2 exposure must be one of {self.durations} ms")
            c.call("set_exposure", [int(ms)])
            self.exposure_ms = int(ms)

    # ------------------------------------------------------- PHD2 settings
    def guide_params(self) -> dict:
        """PHD2's guide algorithm settings for each axis, and the Dec guide mode."""
        with self.lock:
            c = self._client()
            out: dict = {}
            for axis in ("ra", "dec"):
                vals: dict = {}
                for name in c.call("get_algo_param_names", [axis]) or []:
                    try:
                        vals[name] = c.call("get_algo_param", [axis, name])
                    except AcaveGuideError:
                        pass
                out[axis] = vals
            out["dec_mode"] = c.call("get_dec_guide_mode")
            return out

    def set_guide_param(self, axis: str, name: str, value: float) -> dict:
        """Change one guide algorithm setting (checked against PARAM_LIMITS); marked on the graph."""
        if axis not in ("ra", "dec"):
            raise DeviceError("axis must be ra or dec")
        if name not in PARAM_LIMITS:
            raise DeviceError(f"{name} cannot be changed from AstroCave (allowed: {', '.join(PARAM_LIMITS)})")
        lo, hi = PARAM_LIMITS[name]
        value = float(value)
        if not lo <= value <= hi:
            raise DeviceError(f"{name} must be {lo:g}-{hi:g}")
        with self.lock:
            c = self._client()
            if name not in (c.call("get_algo_param_names", [axis]) or []):
                raise DeviceError(f"PHD2's {axis.upper()} algorithm has no {name} setting")
            old = c.call("get_algo_param", [axis, name])
            c.call("set_algo_param", [axis, name, value])
            self._mark("setting", f"{axis.upper()} {name} {_short(old)} → {_short(value)}")
            log.info("PHD2 %s %s: %s -> %s", axis, name, old, value)
            return {"axis": axis, "name": name, "was": old, "now": value}

    def set_dec_mode(self, mode: str) -> dict:
        mode = mode.capitalize()
        if mode not in DEC_MODES:
            raise DeviceError(f"Dec guide mode must be one of {', '.join(DEC_MODES)}")
        with self.lock:
            c = self._client()
            old = c.call("get_dec_guide_mode")
            c.call("set_dec_guide_mode", [mode])
            self._mark("setting", f"Dec mode {old} → {mode}")
            log.info("PHD2 Dec guide mode: %s -> %s", old, mode)
            return {"was": old, "now": mode}

    def equipment_now(self) -> bool:
        """Ask PHD2 whether its camera and mount are connected (they drop when the mount driver reconnects)."""
        with self.lock:
            c = self._client()
            self.equipment = bool(c.call("get_connected"))
            return self.equipment

    def connect_equipment(self) -> None:
        """Connect PHD2's camera and mount; PHD2 refuses while it captures, so looping pauses for it."""
        with self.lock:
            c = self._client()
            was_looping = c.state() == "Looping"
            try:
                if was_looping:
                    c.call("stop_capture")
                    deadline = time.monotonic() + 10
                    while c.state() not in ("Stopped",) and time.monotonic() < deadline:
                        time.sleep(0.2)
                c.set_connected(True)
                self.equipment = True
                self._refresh_settings()
                self._refresh_calibrated()
                if was_looping:
                    c.call("loop")
                    self.app_state = "Looping"
            except AcaveGuideError as exc:
                raise self._refused(exc) from exc
        log.info("PHD2 equipment connected")

    def loop(self, on: bool) -> None:
        with self.lock:
            c = self._client()
            try:
                if on:
                    self._start_loop()
                    self._we_looped = False  # asked for explicitly: keep looping
                else:
                    c.call("stop_capture")
                    self._we_looped = False
            except AcaveGuideError as exc:
                raise self._refused(exc) from exc

    def guide(self, on: bool, recalibrate: bool = False) -> None:
        with self.lock:
            c = self._client()
            if not on:
                try:
                    c.call("stop_capture")
                except AcaveGuideError as exc:
                    raise self._refused(exc) from exc
                return
            why = self.can_guide() if self.can_guide else ""
            if why:
                raise DeviceError(why)
            self._free_camera()
            self._ensure_equipment(c)
            self._restart_if_running(c)
            self._ensure_star(c)
            g = self.gcfg
            try:
                self.settle = {"settling": True, "distance_px": None}  # until PHD2 reports SettleDone
                self.last_alert, self._guide_asked = "", time.monotonic()
                c.call("guide", {"settle": {"pixels": g.settle_px, "time": g.settle_s,
                                            "timeout": g.settle_timeout_s}, "recalibrate": recalibrate})
            except AcaveGuideError as exc:  # e.g. "Cannot initiate guide while guide is in progress"
                raise self._refused(exc) from exc
            self._we_looped = False
            log.info("PHD2: guiding started")

    RUNNING = ("Guiding", "LostLock", "Paused")

    def _restart_if_running(self, c: Phd2Client) -> None:
        """Guiding again while PHD2 still guides (or has lost its star): stop it first. PHD2 only reads the pier
        side when guiding starts, so after a slew to the other side of the meridian it would otherwise keep the
        old side's calibration and push RA the wrong way (the star runs away)."""
        try:
            st = c.state()
        except AcaveGuideError:
            return
        if st not in self.RUNNING:
            return
        log.info("PHD2: was %s; stopping it to start guiding afresh", st.lower())
        c.call("stop_capture")
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            time.sleep(0.2)
            try:
                if c.state() == "Stopped":
                    break
            except AcaveGuideError:
                break
        self.app_state = "Stopped"

    def stop_for_slew(self, label: str = "") -> None:
        """The mount is about to slew: stop guiding (whoever wants it guides again once there)."""
        if not self.connected or self.app_state not in self.RUNNING:
            return
        with self.lock:
            c = self._client()
            c.call("stop_capture")
            self.app_state, self._we_looped = "Stopped", False
        log.info("PHD2: guiding stopped for the slew to %s", label or "the target")

    def _ensure_star(self, c: Phd2Client) -> None:
        """PHD2's guide request answers "OK" at once and fails later, silently if it finds no star: so pick
        the star first (PHD2's find_star), and say so at once if there is none."""
        try:
            st = c.state()
        except AcaveGuideError:
            return
        if st in ("Guiding", "Calibrating", "Selected", "LostLock"):
            return
        if st != "Looping":
            c.call("loop")
            time.sleep(max(1.0, 2.2 * (self.exposure_ms or 2000) / 1000.0))  # two exposures to look at
        roi = None
        try:   # a star well inside the frame: calibration moves it tens of pixels each way
            w, h = (int(v) for v in c.call("get_camera_frame_size"))
            if w > 50 and h > 50:
                mx, my = int(w * EDGE_FRAC), int(h * EDGE_FRAC)
                roi = [mx, my, w - 2 * mx, h - 2 * my]
        except Exception:  # noqa: BLE001 - an older PHD2, or no frame yet: the whole frame
            roi = None
        try:
            if roi:
                try:
                    c.call("find_star", {"roi": roi}, timeout=30.0)
                    return
                except AcaveGuideError as exc:
                    log.info("PHD2: no star in the middle of the frame (%s): looking in the whole frame", exc)
            c.call("find_star", timeout=30.0)
        except AcaveGuideError as exc:
            raise DeviceError(f"PHD2 found no guide star ({exc}): clouds, guide focus, or a guide exposure too short "
                              f"({(self.exposure_ms or 0) / 1000:g} s)") from exc

    def dither(self, pixels: float, ra_only: bool = False) -> None:
        """Move the lock position a little (between Autorun frames); wait_settled() afterwards."""
        with self.lock:
            c = self._client()
            g = self.gcfg
            try:
                self.settle = {"settling": True, "distance_px": None}
                c.call("dither", {"amount": float(pixels), "raOnly": bool(ra_only),
                                  "settle": {"pixels": g.settle_px, "time": g.settle_s, "timeout": g.settle_timeout_s}})
            except AcaveGuideError as exc:
                self.settle = {}
                raise self._refused(exc) from exc
        log.info("PHD2: dither %.1f px", pixels)

    def progress_text(self) -> str:
        """What PHD2 is doing right now, for status lines (calibration step, settling distance)."""
        if self.app_state == "Calibrating":
            c = self.calibration
            return f"PHD2 calibrating: {c.get('direction') or 'starting'}" + (f", step {c['step']}" if c.get("step") else "")
        st = self.settle
        if st.get("settling"):
            d = st.get("distance_px")
            return "PHD2 settling" + (f": {d:.2f} px from the lock position" if isinstance(d, (int, float)) else "")
        return f"PHD2 {self.app_state.lower()}" if self.app_state else ""

    def wait_settled(self, timeout_s: float, cancelled: Callable[[], bool],
                     progress: Callable[[str], None] | None = None) -> str:
        """After guide(True): wait for PHD2's SettleDone. Returns "" when settled, else why not.

        ``progress(text)`` is called about once a second with what PHD2 is doing and the time left."""
        start = time.monotonic()
        end = start + timeout_s
        while time.monotonic() < end:
            if cancelled():
                return "cancelled"
            if progress:
                progress(f"{self.progress_text()} ({int(time.monotonic() - start)} s of up to {timeout_s:.0f} s)")
            if "ok" in self.settle:
                return "" if self.settle["ok"] else (self.last_error or "PHD2 did not settle")
            now = time.monotonic()
            if self.calibration and not self.calibration.get("done"):
                if self._cal_lost_t0 and now - self._cal_lost_t0 > CAL_LOST_S and \
                        now - self._star_lost_t < 15.0:
                    return f"{CAL_STALLED}: the star was lost during calibration and not found again " \
                           f"(near the frame edge?)"
                if self._cal_step_t and now - self._cal_step_t > CAL_STALL_S:
                    return f"{CAL_STALLED}: no calibration step for {CAL_STALL_S:.0f} s"
            started = self.app_state in ("Calibrating", "Guiding", "LostLock") or bool(self.calibration)
            if not started and self._guide_asked and time.monotonic() - self._guide_asked > START_WAIT_S:
                return (f"PHD2 did not start calibrating or guiding within {START_WAIT_S:.0f} s (it is "
                        f"{(self.app_state or 'idle').lower()})" + (f": {self.last_alert}" if self.last_alert else ""))
            if self.app_state in ("Stopped", "LostLock") and not self.settle.get("settling"):
                return f"PHD2 is {self.app_state.lower()}"
            time.sleep(0.5)
        return f"PHD2 did not settle within {timeout_s:.0f} s"

    def guide_and_settle(self, timeout_s: float, cancelled: Callable[[], bool],
                         progress: Callable[[str], None] | None = None, recalibrate: bool = False) -> str:
        """guide(True) then wait_settled(); a calibration that stalls (star lost at an edge, no progress) is
        stopped and tried once more on a star in the middle of the frame."""
        self.guide(True, recalibrate=recalibrate)
        why = self.wait_settled(timeout_s, cancelled, progress)
        if not why.startswith(CAL_STALLED):
            return why
        log.warning("PHD2: %s: stopping it and calibrating again on a star in the middle of the frame", why)
        self.alerts.append({"utc": _utc(), "text": f"{why}: calibrating again on a centred star", "level": "warn"})
        try:
            self.guide(False)
        except DeviceError as exc:
            return f"{why}; and PHD2 would not stop ({exc})"
        end = time.monotonic() + 10.0
        while self.app_state not in ("Stopped", "") and time.monotonic() < end:
            time.sleep(0.3)
        self.app_state, self.calibration, self._cal_lost_t0 = "Stopped", {}, 0.0
        self.guide(True, recalibrate=True)
        again = self.wait_settled(timeout_s, cancelled, progress)
        return f"{again} (after a retry: {why})" if again else ""

    # ---------------------------------------------------------------- status
    def rms(self) -> dict:
        if not self.steps:
            return {}
        ra = math.sqrt(sum(r * r for r, _ in self.steps) / len(self.steps))
        dec = math.sqrt(sum(d * d for _, d in self.steps) / len(self.steps))
        out = {"ra_px": round(ra, 2), "dec_px": round(dec, 2), "total_px": round(math.hypot(ra, dec), 2),
               "steps": len(self.steps)}
        if self.pixel_scale:
            out.update({k.replace("_px", "_arcsec"): round(v * self.pixel_scale, 2)
                        for k, v in list(out.items()) if k.endswith("_px")})
        return out

    def health_problem(self) -> str:
        """For the health banner: PHD2 unreachable for more than a minute, or wedged."""
        if not self.gcfg.enabled or Phd2Client is None:
            return ""
        if self.connected:
            # PHD2 can sit "Looping" with its gear disconnected (it loses the camera when two camera drivers fight);
            # stop and reconnect are then refused, every star search fails and the plan fails. Only a restart of
            # PHD2 brings it back.
            if self.app_state in ("Looping", "Selected", "Guiding", "Calibrating") and self.equipment is False:
                return ("PHD2 is stuck: it is capturing with its camera disconnected. Restart it with "
                        "'sudo systemctl restart acave-phd2'")
            return ""
        if time.monotonic() - self.down_since < 60:
            return ""
        return ("PHD2 is not answering (guiding is unavailable): restart it with "
                "'sudo systemctl restart acave-phd2'")

    def phase(self) -> str:
        """One word for the page: off, stopped, looping, calibrating, settling, guiding, lost, paused."""
        if not self.connected:
            return "off"
        st = self.app_state
        if st == "Calibrating":
            return "calibrating"
        if st == "Guiding":
            return "settling" if self.settle.get("settling") else "guiding"
        return {"LostLock": "lost", "Looping": "looping", "Selected": "looping", "Paused": "paused"}.get(st, "stopped")

    def status(self) -> dict:
        return {"enabled": self.gcfg.enabled, "connected": self.connected, "error": self.error,
                "phase": self.phase(), "calibrated": self.calibrated, "calibration": self.calibration,
                "settle": self.settle, "last_error": self.last_error, "last_error_utc": self.last_error_utc, "last_alert": self.last_alert,
                "cal_data": self.cal_data,
                "last_step_s": round(time.monotonic() - self.last_step, 1) if self.last_step else None,
                "overlay": {"lock": self.lock_xy, "star": self.star_xy, "search_region": self.search_region,
                            "lost": self.app_state == "LostLock",
                            "multistar": self.multistar.get() if self.star_xy else None},
                "state": self.app_state, "equipment_connected": self.equipment, "exposure_ms": self.exposure_ms,
                "exposures_ms": self.durations, "pixel_scale": self.pixel_scale, "rms": self.rms(),
                "recent": [[round(r, 2), round(d, 2)] for r, d in self.steps], "star": self.star,
                "alerts": list(self.alerts)[-5:], "frame": {"id": self.frame_id, "utc": self.frame_utc,
                                                           "stats": self.frame_stats, **self.frame_age()},
                "viewing": time.monotonic() < self._view_until}


    STALE_MIN_S = 60.0   # a guide frame older than this (or 5 exposures) while frames are wanted is stale

    def frame_age(self) -> dict:
        """How old the guide picture is, and whether it is stale: frames are wanted (PHD2 capturing for a viewer or
        the recorder) but none new has come for 60 s or 5 exposures. A stale picture is not the sky now."""
        now = time.monotonic()
        age = round(now - self._frame_mono, 1) if self._frame_mono else None
        limit = max(self.STALE_MIN_S, 5 * (self.exposure_ms or 1000) / 1000.0)
        waiting = now - max(self._frame_mono, self._want_since) if self._want_since else 0.0
        return {"age_s": age, "stale": bool(self._want_since) and waiting > limit}


_LIST = re.compile(r"MultiStar: List \((\d+)\): (.*)")
_PT = re.compile(r"\{(-?[\d.]+), (-?[\d.]+)\}\((-?[\d.]+)\)")
_USED = re.compile(r"\b(refined|single-star), (\d+) included, MultiStar")


class MultiStarLog:
    """PHD2's multi-star list, read from its debug log, so the page can circle the
    other stars. The event server reports only the main star; the debug log has the list PHD2 made when it chose
    the star (``MultiStar: List (12): {x, y}(SNR), ...``) and, each frame, how many it used and whether the
    multi-star result was taken ("refined") or the main star alone ("single-star", when the others did not help).
    Read-only, at most every few seconds, from the end of the newest debug log."""

    TAIL = 2_000_000

    def __init__(self, folder: Path, every_s: float = 4.0) -> None:
        self.folder, self.every_s = folder, every_s
        self._at, self._val = 0.0, None

    def get(self) -> dict | None:
        now = time.monotonic()
        if now - self._at >= self.every_s:
            self._at = now
            try:
                self._val = self.read()
            except OSError:
                self._val = None
        return self._val

    def read(self) -> dict | None:
        logs = sorted(self.folder.glob("PHD2_DebugLog_*.txt"))
        if not logs:
            return None
        with logs[-1].open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - self.TAIL))
            text = f.read().decode("utf-8", "replace")
        return parse_multistar(text)


def parse_multistar(text: str) -> dict | None:
    """The newest star list and the newest per-frame use, from debug-log text."""
    lst, used = None, None
    for line in reversed(text.splitlines()):
        if used is None:
            m = _USED.search(line)
            if m:
                used = ("multi" if m.group(1) == "refined" else "single", int(m.group(2)))
        m = _LIST.search(line)
        if m:
            lst = [[float(a), float(b), float(c)] for a, b, c in _PT.findall(m.group(2))]
            break
    if not lst:
        return None
    return {"stars": lst, "used": used[0] if used else "", "included": used[1] if used else None}


def _short(v) -> str:
    return f"{v:.3g}" if isinstance(v, (int, float)) else str(v)


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
