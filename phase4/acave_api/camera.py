"""Main camera: exposures, cooler, ASIAIR-format file storage and previews.

The INDI camera driver writes each frame straight to disk (UPLOAD_MODE local, into
``<data_dir>/.incoming``), so a 17 MB frame never travels through the INDI socket or Python's
XML parser. AstroCave then gives the file its ASIAIR-format name, adds OBJECT/FOCALLEN/APTDIA to the
header, and makes a stretched JPEG preview.

ASIAIR-format layout: ``<root>/<type>/<target>/`` where root
is ``Autorun`` (captures) or ``Preview`` (saved previews; no type folder), and files are named
``<Type>_<target>_<exp>s_Bin<b>_<filter>_<camera>_gain<g>_<YYYYMMDD-HHMMSS>_<temp>C_<seq>.fit``,
leaving out the parts that do not apply.

On every (re)connection AstroCave also points the driver's ACTIVE_DEVICES at the real mount, focuser
and filter wheel (INDI defaults to its simulators), so the FITS headers carry the real RA/Dec,
filter and focuser position.

The guide camera belongs to PHD2 and is not driven from here.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from acave_devices.errors import ConfigError, DeviceError
from acave_devices.indi import IndiClient

from . import fits
from .config import ApiConfig
from .hub import DeviceHub
from .files import write_atomic
from .gallery import keep_thumb
from .preview import make_preview, release_memory, stats_file
from .roles import CameraRoles

log = logging.getLogger(__name__)
COOLER_RESEND_S = (20.0, 90.0)  # after a reconnect the target is sent again this long after (the driver settling)
FRAME_TYPES = {"light": "FRAME_LIGHT", "dark": "FRAME_DARK", "flat": "FRAME_FLAT", "bias": "FRAME_BIAS"}
INCOMING = ".incoming"
SOLAR_VIEW_WIDTH = 800   # the Sun / Moon view's picture: small, for a 2 GB Pi 4

FAST_READOUT = "HighSpeedMode"


def fast_readout(c: IndiClient, dev: str, on: bool, timeout: float) -> None:
    """ZWO cameras' quicker, lower-precision sensor readout: on for video, whose frames are 8-bit so nothing is lost
    (ASI2600MC, 1600 x 1200 crop: 3.5 -> 6 fps; a higher USB bandwidth made it slower), off for still
    frames, where the full precision counts. Cameras without it: nothing to do."""
    p = c.get(dev, "CCD_CONTROLS")
    if p is not None and FAST_READOUT in p.values and bool(p.values[FAST_READOUT]) != on:
        c.set(dev, "CCD_CONTROLS", {FAST_READOUT: 1 if on else 0}, timeout=timeout)


def usb_bandwidth(c: IndiClient, dev: str, value: int | None, timeout: float) -> int | None:
    """ZWO's USB bandwidth share (percent): set it, returning what it was (None: no such control, or nothing to do).
    Measured on Moon recordings 1216x1216 at 14 ms: 40 % gave 6.0-6.1 fps, 80 % 10.7-10.9 (200 and 600 frames)."""
    p = c.get(dev, "CCD_CONTROLS")
    if value is None or p is None or "BandWidth" not in p.values:
        return None
    was = int(p.values["BandWidth"])
    if was != value:
        c.set(dev, "CCD_CONTROLS", {"BandWidth": value}, timeout=timeout)
    return was


FORMAT_SETTLE_S = 15.0   # how long a format change waits for the camera's stream / recording to close


def set_video_format(c: IndiClient, dev: str, want: str, timeout: float, settle_s: float = FORMAT_SETTLE_S) -> None:
    """Set CCD_VIDEO_FORMAT once the camera is no longer streaming or recording.

    A recording that asks for RAW16 right after another recording ends can arrive while the record is still
    closing (seen after a 3000-frame recording): ZWO's driver answered "Cannot change format while streaming/recording" (Alert) and only
    then logged "Recording stream has been disabled ... 3000 frames": the record was still closing. The step failed
    and the camera was left in 8 bits. So the change waits for the stream and the record to end, and is tried again
    (pumping the client) while the driver still refuses, for up to ``settle_s``."""
    end, last = time.monotonic() + settle_s, None
    while True:
        vs, rs = c.get(dev, "CCD_VIDEO_STREAM"), c.get(dev, "RECORD_STREAM")
        busy = bool(vs and vs.values.get("STREAM_ON")) or bool(rs and rs.state == "Busy")
        if not busy:
            try:
                c.set(dev, "CCD_VIDEO_FORMAT", {want: True}, timeout=timeout)
                return
            except Exception as exc:  # noqa: BLE001 - "Cannot change format while streaming/recording": tried again
                last = exc
        if time.monotonic() >= end:
            if last is not None:
                raise DeviceError(f"{dev}: the video format did not change to {want} within {settle_s:.0f} s "
                                  f"(the camera was still streaming or recording): {last}") from last
            raise DeviceError(f"{dev}: still streaming or recording after {settle_s:.0f} s: the video format "
                              f"stays as it was (wanted {want})")
        c.pump(0.5)


def full_frame(c, dev: str, to: float) -> None:
    """The camera's still-frame area back to the whole sensor (after the Sun centring's 2x2 stills
    the ZWO driver kept an 800x552 area and refused the live video's 1600x1104 stream frame until a full-size still
    was taken). CCD_FRAME counts sensor pixels; drivers without it are left alone.

    Every still (lights, darks, flats) starts from the whole sensor too. The ZWO
    driver came back from restarts at 6248 or 6240 wide, so lights and darks of the same setup could come out different
    sizes and the darks could not calibrate them."""
    info, fr = c.get(dev, "CCD_INFO"), c.get(dev, "CCD_FRAME")
    if info is None or fr is None:
        return
    mx, my = int(info.values.get("CCD_MAX_X") or 0), int(info.values.get("CCD_MAX_Y") or 0)
    if not mx or not my:
        return
    v = fr.values
    if (int(v.get("X", 0)), int(v.get("Y", 0)), int(v.get("WIDTH", 0)), int(v.get("HEIGHT", 0))) == (0, 0, mx, my):
        return
    try:
        c.set(dev, "CCD_FRAME", {"X": 0, "Y": 0, "WIDTH": mx, "HEIGHT": my}, timeout=to, expect=lambda p: True)
    except Exception as exc:  # noqa: BLE001 - the stream may still start
        log.info("%s: still-frame area not reset to the whole sensor (%s)", dev, exc)


def full_depth(c: IndiClient, dev: str, timeout: float) -> None:
    """Still frames at the camera's full bit depth: ZWO's driver takes them in the video format, which video and
    recordings set to 8 bits (a solar recording can leave it there, and the next frames would come out 8-bit)."""
    p = c.get(dev, "CCD_VIDEO_FORMAT")
    if p is not None and "ASI_IMG_RAW16" in p.values and p.values.get("ASI_IMG_RAW16") is not True:
        set_video_format(c, dev, "ASI_IMG_RAW16", timeout)


def body_folder(target: str) -> str:
    """"Sun" or "Moon" when a target names one of them alone (the Sun, Moon, Luna...), else ""."""
    t = (target or "").strip().lower()
    t = t[4:] if t.startswith("the ") else t
    return {"sun": "Sun", "sol": "Sun", "moon": "Moon", "luna": "Moon"}.get(t, "")


def safe_name(text: str) -> str:
    """Target names become folder and file names: keep letters, digits, space, - + . ( )."""
    s = re.sub(r"[^A-Za-z0-9 _\-+.()]", "", text).strip().strip(".")
    return re.sub(r"\s+", " ", s)[:64]


def camera_label(device: str) -> str:
    m = re.search(r"ASI\s?(\d+[A-Z]{1,2})", device)
    return m.group(1) if m else safe_name(device.replace("ZWO CCD ", "")).replace(" ", "")


def asiair_name(kind: str, target: str, seconds: float, binning: int, filt: str, camera: str, gain: int | None,
                when: datetime, temp_c: float | None, seq: int) -> str:
    parts = [kind.capitalize()]
    if target:
        parts.append(target)
    parts += [f"{seconds:g}s", f"Bin{binning}"]
    if filt:
        parts.append(safe_name(filt).replace(" ", ""))
    if camera:
        parts.append(camera)
    if gain is not None:
        parts.append(f"gain{gain}")
    parts.append(when.strftime("%Y%m%d-%H%M%S"))
    if temp_c is not None:
        parts.append(f"{temp_c:.1f}C".replace(".0C", "C"))
    return "_".join(parts) + f"_{seq:04d}.fit"


SEQ_FILE = "frame-numbers.json"
SEQ_KEEP = 2000                      # folders remembered; the oldest are forgotten first
_SEQ_RE = re.compile(r"_(\d{4,})\.fit$")
_seq_lock = threading.Lock()


def next_seq(folder: Path, lead: str, state_dir: Path) -> int:
    """The next frame number in a folder (counting the frames there is not enough: once archived copies are deleted
    locally the numbers would start again at 0001 and repeat). The last number given is kept per
    folder in the state folder; the frames still there count too, so a lost record never repeats a number."""
    key = f"{folder}|{lead}"
    path = Path(state_dir) / SEQ_FILE
    with _seq_lock:
        try:
            known = json.loads(path.read_text())
            if not isinstance(known, dict):
                known = {}
        except (OSError, ValueError):
            known = {}
        top = int(known.get(key, 0) or 0)
        for p in folder.glob(f"{glob.escape(lead)}*.fit"):
            m = _SEQ_RE.search(p.name)
            if m:
                top = max(top, int(m.group(1)))
        known.pop(key, None)
        known[key] = top + 1                 # newest last: the oldest are dropped first
        while len(known) > SEQ_KEEP:
            known.pop(next(iter(known)))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(known))
            os.replace(tmp, path)
        except OSError:
            log.warning("frame numbers not saved in %s", path)
        return top + 1


@dataclass
class Capture:
    id: str = ""
    state: str = "idle"  # idle | exposing | saving | done | failed | aborted (waiting, dithering, ... in between)
    kind: str = "light"
    seconds: float = 0.0
    save: str = "none"  # none (preview only) | preview (Preview/) | autorun (Autorun/)
    target: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    remaining_s: float | None = None
    path: str = ""
    error: str = ""
    stats: dict = field(default_factory=dict)
    count: int = 1  # frames in this run (Autorun)
    index: int = 0  # frame being taken now (1-based)
    saved: int = 0  # frames kept so far
    live: bool = False  # a live-view frame
    run_before: bool = True  # run the before-Autorun hook (autofocus); a sequence does it once per target
    guide: bool = False  # start guiding (and wait for it to settle) before the first light frame
    calibrate: bool = False  # the user agreed: if PHD2 needs calibrating, go to Dec 0, calibrate, come back
    note: str = ""  # what a waiting state waits for ("Starlink-1234 crosses the field in 12 s")
    group: str = ""  # lights go to Autorun/Light/<group>/<target> (a mosaic's panels together)
    # a working still for the Sun or the Moon (centring, a Moon exposure or focus point...): what it is
    # for, in plain words. Such a frame is kept in the Sun / Moon view's own lane, not in Preview's
    purpose: str = ""


class CameraService:
    """One camera role. The main camera keeps its driver writing frames to disk (``own_uploads``);
    other roles (the guide camera, which PHD2 reads over INDI) switch to disk only while AstroCave is
    taking a frame and switch back afterwards."""

    def __init__(self, hub: DeviceHub, cfg: ApiConfig, role: str = "main_camera", roles: CameraRoles | None = None,
                 own_uploads: bool | None = None) -> None:
        self.hub, self.cfg, self.ccfg, self.role = hub, cfg, cfg.camera, role
        self.roles = roles or CameraRoles(hub, cfg)
        self.own_uploads = role == "main_camera" if own_uploads is None else own_uploads
        self.data_dir = cfg.data_dir
        self.preview_file = cfg.state_dir / "preview" / f"{role}.jpg"
        self.capture = Capture()
        self._busy = threading.Lock()
        self._abort = threading.Event()
        self._configured_for = ""
        self._configured_dev = ""
        self._shots = 0
        self._snoop_sent = 0.0
        self._scope_for = ""  # the connection SCOPE_INFO was last sent on
        self.scope_info: Callable[[], tuple[float, float]] | None = None  # (focal, aperture mm) for a guide camera
        self.cooler_target: float | None = None  # last target set from AstroCave (INDI does not report it)
        self.cooler_wanted = False  # the last command was "on": restored when the camera reconnects
        self._cooler_for = ""       # the connection the cooler was last restored on
        self._cooler_file = cfg.state_dir / f"cooler-{role}.json"  # kept across restarts (the pre-flight fix uses it)
        self._lanes_file = cfg.state_dir / "preview" / f"{role}-lanes.json"
        try:
            self.last: dict[str, dict] = json.loads(self._lanes_file.read_text())
        except (OSError, ValueError):
            self.last = {}
        try:   # the picture still shown after a restart keeps its caption
            st = json.loads(stats_file(self.preview_file).read_text()) if self.preview_file.exists() else {}
            if isinstance(st, dict) and st:
                self.capture.stats = st
                self.capture.seconds = float((st.get("used") or {}).get("exposure_s") or 0.0)
        except (OSError, ValueError):
            pass
        try:
            saved = json.loads(self._cooler_file.read_text())
            self.cooler_target = float(saved["target_c"])
            self.cooler_wanted = bool(saved.get("on", False))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self.config_error = ""
        # a Preview or Autorun still that is also Sun / Moon work (solar mode on, the solar camera):
        # (device, capture) -> what it is for ("" when not), kept in the Sun / Moon view's lane as well (app.py)
        self.solar_also: Callable[[str, Capture], str] | None = None
        # hooks for autofocus: before an Autorun starts and between its frames (camera lock held)
        self.before_run: Callable[[str, Capture], None] | None = None
        self.guide_start: Callable[[str, Capture], None] | None = None  # start guiding + settle (Autorun "Guide")
        self.between_frames: Callable[[str, Capture], None] | None = None
        # before every Autorun light frame (meridian flip, sequence dither); each returns True when it used the camera
        self.before_frame: list[Callable[[str, Capture], bool]] = []
        # right before each Autorun light exposure starts, after every other hook and autofocus (the meridian check,
        # which must see the real start time: holds and refocusing can take minutes)
        self.last_check: list[Callable[[str, Capture], bool]] = []
        # darks and bias: (dev, cap) -> an undo to call afterwards, or None (e.g. turn the wheel to its dark slot)
        self.before_dark: Callable[[str, Capture], Callable[[], None] | None] | None = None
        # after each Autorun light frame was stored (its stats are in cap.stats): e.g. learning the local horizon
        self.after_frame: list[Callable[[str, Capture], None]] = []
        # while any light frame exposes: returns a reason to abort it now (e.g. the mount is about to stop tracking)
        self.exposure_guard: Callable[[str, Capture], str] | None = None
        self.quality = None  # SubQuality: how well each saved light frame was guided (FITS cards + list)
        # the camera angle the plan's last centring solve measured, for that target's light frames
        # (CAMANGLE lets processing keep frames shot at different angles out of one mosaic panel)
        self.last_angle: dict | None = None   # {"target", "rotation_deg"}
        # (t0, t1 unix) -> what the guide camera saw fly through meanwhile (guidevideo): noted in the FITS header
        self.sky_events: Callable[[float, float], list[str]] | None = None
        self.trails = None   # MainTrails: is the guide camera's streak in this frame too (main camera only)
        self.on_trail = None   # set by the app: on_trail(target, frame, trail, seen_by_guide) when a frame has a trail
        # every file AstroCave creates is auditable: what it knows for a frame's standard
        # fields (focuser, observer ...) and why it cannot know others: {key: value, "_why": {key: reason}}
        self.audit_known = None
        self.on_file = None   # set by the app: on_file(path, capture) for the day record
        self.live = {"on": False, "seconds": 1.0, "gain": None, "binning": None, "frames": 0, "error": "",
                     "stats": {}, "frame_utc": ""}
        self._live_until = 0.0
        self._live_thread: threading.Thread | None = None
        self.blocked_by: Callable[[], str] | None = None  # returns why the camera is in use elsewhere (PHD2)
        self.release_for_shot: Callable[[], None] | None = None  # stops live video so a shot can have the camera
        self.parked: Callable[[], bool] = lambda: False  # the mount is parked: light frames wait (app.py)
        self.lights_when_parked = False  # the user's override, until the mount next unparks
        hub.watch(self._watch)

    # -------------------------------------------------------------- lookups
    def find(self) -> str | None:
        return self.roles.device_for(self.role)

    def device(self) -> str:
        name = self.find()
        if name is None:
            raise DeviceError(f"no {self.role.replace('_', ' ')} in INDI")
        if not self.hub.values(name, "CONNECTION").get("CONNECT"):
            raise DeviceError(f"{name} is not connected")
        return name

    def _role_device(self, role: str, names: set[str] | None = None) -> str:
        try:
            prefixes = tuple(self.cfg.devices.device(role).prefixes)
        except ConfigError:
            return ""
        if names is None:
            return self.hub.find(prefixes) or ""
        return next((d for d in sorted(names) if d.startswith(prefixes)), "")

    # ------------------------------------------------------------- watcher
    def _watch(self, c: IndiClient) -> None:
        """Hub thread: configure the driver once per connection (upload to disk, real snooped devices)."""
        names = c.devices()
        dev = self.roles.device_for(self.role, names)
        if self.own_uploads and self._configured_dev and dev != self._configured_dev \
                and self._configured_dev in names and c.get(self._configured_dev, "UPLOAD_MODE"):
            # this camera is no longer ours (roles changed): let its driver send frames to clients again
            try:
                c.send(self._configured_dev, "UPLOAD_MODE", {"UPLOAD_CLIENT": True, "UPLOAD_LOCAL": False,
                                                              "UPLOAD_BOTH": False})
                log.info("%s is no longer the %s; its frames go to INDI clients again", self._configured_dev,
                         self.role.replace("_", " "))
            except DeviceError as exc:
                log.error("%s: %s", self._configured_dev, exc)
            self._configured_dev, self._configured_for = "", ""
        conn = c.get(dev, "CONNECTION") if dev else None
        if not dev or not conn or not conn.values.get("CONNECT"):
            # gone or disconnected: when it comes back it is set up again, cooler included (a camera
            # driver that restarts on its own keeps the hub's connection, so the cooler would not be put back)
            self._configured_for = self._cooler_for = self._scope_for = ""
            return
        self._snoop(c, dev)
        episode = f"{id(c)}:{dev}"
        if self._cooler_for != episode and c.get(dev, "CCD_COOLER") and c.get(dev, "CCD_TEMPERATURE"):
            # the camera (re)connected: a driver restart (an update) switches its cooler off. Put back what was
            # last asked for; a deliberate "off" (a person, or the cooler-off-when-parked rule) stays off.
            self._cooler_for = episode
            # after an update the camera can warm up although "cooler back on" was logged: the driver, still
            # starting, may not keep the target (or comes back with its cooler on at its own target, when nothing
            # was sent). The target is always sent, then again once the driver has settled
            if self.cooler_wanted and self.cooler_target is not None:
                self._cooler_restore(c, dev, "reconnected")
                now = time.monotonic()
                self._cooler_resend = [now + s for s in COOLER_RESEND_S]
        if getattr(self, "_cooler_resend", None) and time.monotonic() >= self._cooler_resend[0]:
            self._cooler_resend.pop(0)
            if self.cooler_wanted and self.cooler_target is not None:
                self._cooler_restore(c, dev, "settled after reconnecting")
        # a driver restart that keeps the hub's connection can lose the set point: the camera warms up at low
        # power while the app says the cooler is on. Warm and barely cooling while a cooler is wanted = the
        # target was lost: sent again, at most every COOLER_DRIFT_EVERY_S.
        if self.cooler_wanted and self.cooler_target is not None and cooler_target_lost(
                c.get(dev, "CCD_TEMPERATURE"), c.get(dev, "CCD_COOLER"), c.get(dev, "CCD_COOLER_POWER"),
                self.cooler_target) and time.monotonic() - getattr(self, "_drift_sent", -1e9) > COOLER_DRIFT_EVERY_S:
            self._drift_sent = time.monotonic()
            self._cooler_restore(c, dev, "warm with the cooler barely working (set point lost?)")
        if self._scope_for != episode and c.get(dev, "SCOPE_INFO"):
            self._send_scope_info(c, dev, episode)
        if not self.own_uploads or self._configured_for == episode or not c.get(dev, "UPLOAD_MODE"):
            return
        self._configured_for, self._configured_dev = episode, dev
        try:
            incoming = self.data_dir / INCOMING
            incoming.mkdir(parents=True, exist_ok=True)
            c.send(dev, "UPLOAD_MODE", {"UPLOAD_LOCAL": True, "UPLOAD_CLIENT": False, "UPLOAD_BOTH": False})
            c.send(dev, "UPLOAD_SETTINGS", {"UPLOAD_DIR": str(incoming), "UPLOAD_PREFIX": "acave_XXX"})
            self.config_error = ""
            log.info("%s: frames go to %s", dev, incoming)
        except (OSError, DeviceError) as exc:
            self.config_error = f"could not set up {dev} for saving to {self.data_dir}: {exc}"
            log.error("%s", self.config_error)

    def _cooler_restore(self, c: IndiClient, dev: str, when: str) -> None:
        try:
            if not (c.get(dev, "CCD_COOLER").values.get("COOLER_ON")):
                c.send(dev, "CCD_COOLER", {"COOLER_ON": True, "COOLER_OFF": False})
            c.send(dev, "CCD_TEMPERATURE", {"CCD_TEMPERATURE_VALUE": self.cooler_target})
            log.info("%s %s: cooler on, target %g C", dev, when, self.cooler_target)
        except DeviceError as exc:
            log.warning("%s: could not put the cooler back (%s): %s", dev, when, exc)

    def _send_scope_info(self, c: IndiClient, dev: str, episode: str) -> None:
        """The telescope this camera is on (FITS FOCALLEN/APTDIA). Without it the driver warns about the missing
        focal length with every frame: once a second while PHD2 loops the guide camera."""
        focal, aperture = ((self.ccfg.focal_length_mm, self.ccfg.aperture_mm) if self.role == "main_camera"
                           else self.scope_info() if self.scope_info else (0.0, 0.0))
        if not focal or focal <= 0:
            return
        try:
            c.send(dev, "SCOPE_INFO", {"FOCAL_LENGTH": float(focal), "APERTURE": float(aperture or 0)})
            self._scope_for = episode
            log.info("%s: telescope %g mm%s", dev, focal, f", aperture {aperture:g} mm" if aperture else "")
        except DeviceError as exc:
            log.error("%s: could not set SCOPE_INFO: %s", dev, exc)

    def _snoop(self, c: IndiClient, dev: str) -> None:
        """Keep the driver's ACTIVE_DEVICES on the real devices (FITS RA/Dec, FILTER, FOCUSPOS, rotator angle).

        The main camera snoops the mount, focuser, filter wheel and rotator; a guide camera only the mount (its
        frames get RA/Dec too) and nothing else (the drivers' defaults name simulators that do not exist).
        Checked on every pass and corrected (at most every 5 s) whenever it differs, so a device that appears
        later, or another program changing it, is picked up.
        """
        act = c.get(dev, "ACTIVE_DEVICES")
        if act is None or time.monotonic() - self._snoop_sent < 5.0:
            return
        names = c.devices()
        main = self.role == "main_camera"
        want = {k: (self._role_device(role, names) if main or k == "ACTIVE_TELESCOPE" else "") for k, role in
                (("ACTIVE_TELESCOPE", "mount"), ("ACTIVE_FOCUSER", "focuser"), ("ACTIVE_FILTER", "filter_wheel"),
                 ("ACTIVE_ROTATOR", "rotator"))}
        if not want["ACTIVE_TELESCOPE"]:
            want.pop("ACTIVE_TELESCOPE")  # no mount yet: leave it until one appears
        want = {k: v for k, v in want.items() if k in act.values and act.values[k] != v}
        if not want:
            return
        self._snoop_sent = time.monotonic()
        try:
            c.send(dev, "ACTIVE_DEVICES", want)
            log.info("%s: FITS header devices set to %s", dev, ", ".join(f"{k}={v}" for k, v in want.items()))
        except DeviceError as exc:
            log.error("%s: could not set ACTIVE_DEVICES: %s", dev, exc)

    # ------------------------------------------------------------- actions
    def _check(self, seconds: float, kind: str, binning: int | None) -> None:
        if not 0 < seconds <= self.ccfg.max_exposure_s:
            raise ConfigError(f"exposure must be more than 0 and at most {self.ccfg.max_exposure_s:g} s")
        if kind not in FRAME_TYPES:
            raise ConfigError(f"frame type must be one of {', '.join(FRAME_TYPES)}")
        if binning is not None and binning not in (1, 2, 3, 4):
            raise ConfigError("binning must be 1-4")

    def expose(self, seconds: float, kind: str = "light", gain: int | None = None, offset: int | None = None,
               binning: int | None = None, save: str = "none", target: str = "", count: int = 1,
               wait: bool = False, run_before: bool = True, guide: bool = False, calibrate: bool = False,
               group: str = "") -> Capture:
        self._check(seconds, kind, binning)
        if save not in ("none", "preview", "autorun"):
            raise ConfigError('save must be "none", "preview" or "autorun"')
        if not 1 <= count <= 9999:
            raise ConfigError("frame count must be 1-9999")
        if count > 1 and save == "none":
            raise ConfigError("several frames are only taken when they are saved")
        target, group = safe_name(target), safe_name(group)
        if save == "autorun" and kind == "light" and not target:
            raise ConfigError("a target name is needed to save light frames")
        dev = self.device()
        if self.config_error:
            raise DeviceError(self.config_error)
        if kind == "light" and self.lights_paused():
            raise DeviceError(self.lights_paused())
        self._check_space()
        self.stop_live(wait=True)  # a shot replaces the live view
        if self.release_for_shot is not None:   # and pauses live video (else Shoot is refused, "camera busy")
            self.release_for_shot()
        if not self._busy.acquire(blocking=False):
            raise DeviceError("the camera is busy (another exposure or autofocus)")
        self._abort.clear()
        self.capture = Capture(uuid.uuid4().hex[:8], "exposing", kind, seconds, save, target,
                               _utc(), count=count, run_before=run_before,
                               guide=guide and save == "autorun" and kind == "light", calibrate=calibrate,
                               group=group)
        th = threading.Thread(target=self._run, args=(dev, self.capture, gain, offset, binning), name="exposure",
                              daemon=True)
        th.start()
        if wait:
            th.join()
        return self.capture

    @contextmanager
    def exclusive(self, timeout: float = 0.0) -> Iterator[str]:
        """Hold the camera (no other exposure meanwhile); yields the device name."""
        dev = self.device()
        got = self._busy.acquire(timeout=timeout) if timeout else self._busy.acquire(blocking=False)
        if not got:
            raise DeviceError("the camera is busy (another exposure or autofocus)")
        self._abort.clear()
        try:
            yield dev
        finally:
            self._busy.release()

    def abort(self) -> None:
        self._abort.set()
        self._live_until = 0.0
        # a stopped Moon frame could leave capture "exposing" with nothing exposing, and every
        # start after it was refused "the camera is taking a frame". Nobody holds the camera: Abort clears it.
        cap = getattr(self, "capture", None)
        if cap is not None and getattr(cap, "state", "") in ("exposing", "saving") and not self._busy.locked():
            cap.state, cap.error = "aborted", (getattr(cap, "error", "") or "aborted")
        dev = self.device()
        self.hub.call(lambda c: c.send(dev, "CCD_ABORT_EXPOSURE", {"ABORT": True}))

    def set_cooler(self, on: bool, target_c: float | None = None) -> None:
        dev = self.device()
        if self.hub.prop(dev, "CCD_COOLER") is None:
            raise DeviceError(f"{dev} has no cooler")
        if on:
            if target_c is None or not -40 <= target_c <= 30:
                raise ConfigError("cooler target must be -40..30 C")
            # the driver keeps CCD_COOLER Busy while cooling, so these are sent without waiting for Ok
            self.hub.call(lambda c: (c.send(dev, "CCD_COOLER", {"COOLER_ON": True, "COOLER_OFF": False}),
                                     c.send(dev, "CCD_TEMPERATURE", {"CCD_TEMPERATURE_VALUE": target_c})))
            self.cooler_target = float(target_c)
        else:
            self.hub.call(lambda c: c.send(dev, "CCD_COOLER", {"COOLER_ON": False, "COOLER_OFF": True}))
        self.cooler_wanted = bool(on)
        if self.cooler_target is not None:
            try:
                self._cooler_file.parent.mkdir(parents=True, exist_ok=True)
                self._cooler_file.write_text(json.dumps({"target_c": self.cooler_target, "on": self.cooler_wanted})
                                             + "\n")
            except OSError as exc:
                log.warning("could not keep the cooler setting: %s", exc)
        log.info("%s cooler %s", dev, f"on, target {target_c:g} C" if on else "off")

    # ---------------------------------------------------------------- live
    def lights_paused(self) -> str:
        """Why light frames wait ("" = they can go): parked, darks, bias and flats only, unless overridden."""
        try:
            parked = bool(self.parked())
        except Exception:  # noqa: BLE001 - not knowing is not parked
            parked = False
        if parked and not self.lights_when_parked:
            return ("the mount is parked: light frames are paused (darks, bias and flats still work). "
                    "Allow light frames while parked to take them anyway")
        return ""

    def on_parked(self) -> None:
        """The mount has just parked: stop light frames (the live view, a light exposure), not calibration."""
        if self.lights_when_parked:
            return
        self.stop_live()
        cap = self.capture
        if cap.id and cap.kind == "light" and cap.state not in ("idle", "done", "failed", "aborted"):
            log.info("%s: the mount parked: stopping the light exposure", self.role)
            try:
                self.abort()
            except DeviceError as exc:
                log.warning("%s: could not stop the exposure: %s", self.role, exc)

    def start_live(self, seconds: float, gain: int | None = None, binning: int | None = None) -> dict:
        """Loop preview frames (nothing kept) until stopped or nobody has looked for ``live_timeout_s``."""
        self._check(seconds, "light", binning)
        self.device()
        if self.lights_paused():
            raise DeviceError(self.lights_paused())
        why = self.blocked_by() if self.blocked_by else ""
        if why:
            raise DeviceError(why)
        self.live.update({"on": True, "seconds": float(seconds), "gain": gain, "binning": binning, "error": ""})
        self.keep_live()
        if not (self._live_thread and self._live_thread.is_alive()):
            self._live_thread = threading.Thread(target=self._live_loop, name=f"live-{self.role}", daemon=True)
            self._live_thread.start()
        return self.live

    def keep_live(self) -> None:
        if self.live["on"]:
            self._live_until = time.monotonic() + self.ccfg.live_timeout_s

    def stop_live(self, wait: bool = False) -> None:
        if not self.live["on"]:
            return
        self.live["on"] = False
        self._live_until = 0.0
        th = self._live_thread
        if th and th.is_alive():
            self._abort.set()
            try:
                dev = self.device()
                self.hub.call(lambda c: c.send(dev, "CCD_ABORT_EXPOSURE", {"ABORT": True}))
            except Exception:  # noqa: BLE001 - best effort; the loop stops anyway
                pass
            if wait:
                th.join(10)

    def _live_loop(self) -> None:
        try:
            while self.live["on"] and time.monotonic() < self._live_until:
                why = self.blocked_by() if self.blocked_by else ""
                if why:  # someone else (PHD2) started using this camera: step aside
                    self.live["error"] = why
                    log.info("%s live view stopped: %s", self.role, why)
                    break
                cap = None
                try:
                    with self.exclusive(timeout=1.0) as dev:
                        cap = Capture(uuid.uuid4().hex[:8], "exposing", "light", self.live["seconds"], "none", "",
                                      _utc(), live=True)
                        self.capture = cap
                        self.configure(dev, "light", self.live["gain"], None, self.live["binning"])
                        self.live["stats"] = self.frame(dev, cap, 1)
                        cap.state, cap.finished_utc = "done", _utc()
                        self.live["frame_utc"] = cap.finished_utc
                        self.live["frames"] += 1
                except _Aborted:
                    break
                except DeviceError as exc:
                    if "busy" in str(exc):
                        continue
                    self.live["error"] = str(exc)
                    log.warning("%s live view: %s", self.role, exc)
                    time.sleep(2.0)
                finally:   # a frame stopped part way is over: it must not look like one still exposing
                    if cap is not None and cap.state != "done":
                        cap.state, cap.finished_utc = "aborted", _utc()
        finally:
            self.live["on"] = False

    # ------------------------------------------------------------ the work
    def _check_space(self) -> None:
        try:
            free_mb = shutil.disk_usage(self.data_dir).free / 1e6
        except OSError as exc:
            raise DeviceError(f"data folder {self.data_dir} is not available: {exc}") from exc
        if free_mb < self.ccfg.min_free_mb:
            raise DeviceError(f"only {free_mb:.0f} MB free on {self.data_dir} (minimum {self.ccfg.min_free_mb} MB)")

    def configure(self, dev: str, kind: str, gain: int | None, offset: int | None, binning: int | None) -> None:
        """Frame type, binning, gain and offset for the next frames (camera lock held)."""
        to = self.cfg.devices.indi.timeout

        def setup(c: IndiClient) -> None:
            c.set(dev, "CCD_FRAME_TYPE", {FRAME_TYPES[kind]: True}, timeout=to)
            fast_readout(c, dev, False, to)   # still frames: full precision (video may have left it on)
            full_depth(c, dev, to)
            full_frame(c, dev, to)            # always the whole sensor (one frame size for all stills)
            if binning is not None:
                c.set(dev, "CCD_BINNING", {"HOR_BIN": binning, "VER_BIN": binning}, timeout=to)
            ctl = {k: v for k, v in (("Gain", gain), ("Offset", offset)) if v is not None}
            if ctl:
                c.set(dev, "CCD_CONTROLS", ctl, timeout=to)

        self.hub.call(setup, timeout=5 * to + 5)   # up to five settings, each with its own wait

    def set_controls(self, dev: str, gain: int | None, offset: int | None) -> None:
        """Gain and offset only, without the camera lock or touching frame type, binning or readout: for a camera
        another program is using (PHD2's guide camera)."""
        ctl = {k: v for k, v in (("Gain", gain), ("Offset", offset)) if v is not None}
        if ctl:
            to = self.cfg.devices.indi.timeout
            self.hub.call(lambda c: c.set(dev, "CCD_CONTROLS", ctl, timeout=to))

    def frame(self, dev: str, cap: Capture, index: int, keep: bool = False) -> dict:
        """Take one frame with the current settings (camera lock held): store it, preview it, return stats.

        With ``keep`` an unsaved frame stays on disk (cap.path is then its absolute path) for the caller
        (plate solving) to use and delete.
        """
        to = self.cfg.devices.indi.timeout
        if self._abort.is_set():
            raise _Aborted
        cap.index, cap.state, cap.note = index, "exposing", ""
        self._shots += 1  # unique per exposure: a stopped frame's late file can never pass for its retake
        prefix = f"acave_{cap.id}_{index}_{self._shots}_XXX"

        def start(c: IndiClient) -> None:
            if not self.own_uploads:
                c.set(dev, "UPLOAD_MODE", {"UPLOAD_LOCAL": True, "UPLOAD_CLIENT": False, "UPLOAD_BOTH": False},
                      timeout=to)
            c.set(dev, "UPLOAD_SETTINGS", {"UPLOAD_DIR": str(self.data_dir / INCOMING), "UPLOAD_PREFIX": prefix},
                  timeout=to)
            c.send(dev, "CCD_EXPOSURE", {"CCD_EXPOSURE_VALUE": cap.seconds})

        t_start = time.time()  # the exposure starts now (within the INDI round trip)
        try:
            (self.data_dir / INCOMING).mkdir(parents=True, exist_ok=True)
            self.hub.call(start, timeout=3 * to + 5)
            path = self._wait_for_file(dev, cap, prefix, time.monotonic())
            t_file = time.time()
        finally:
            if not self.own_uploads:  # PHD2 reads this camera over INDI: give it its frames back
                self.hub.call(lambda c: c.set(dev, "UPLOAD_MODE", {"UPLOAD_CLIENT": True, "UPLOAD_LOCAL": False,
                                                                   "UPLOAD_BOTH": False}, timeout=to))
        cap.state, cap.remaining_s = "saving", 0.0
        final = self._store(dev, cap, Path(path), t_start, t_file - t_start - cap.seconds)
        cap.stats = make_preview(final, self.preview_file, self.ccfg.preview_width, self._bayer(dev))
        release_memory()
        lane = "solar" if cap.purpose else "autorun" if cap.save == "autorun" else "preview"
        if lane == "preview" and cap.kind in ("flat", "dark", "bias"):
            # the flats' unsaved test shots (exposure finding) would otherwise show as Preview's last frame
            # (Preview "stuck on the flats"); a calibration test frame has its own lane, Preview keeps its own frame
            lane = "calibration"
        if cap.save == "none" and keep:
            cap.path = str(final)
        elif cap.save == "none":
            final.unlink(missing_ok=True)
            cap.path = ""
        else:
            cap.path = str(final.relative_to(self.data_dir))
            cap.saved += 1
            # the gallery's thumbnail, from this preview: it stays when the frame goes to the network drive
            keep_thumb(self.preview_file, cap.path, self.cfg.state_dir, cap.stats)
        if lane == "solar":
            self._keep_solar(cap, cap.purpose)
        else:
            self._keep_lane(lane, cap)
            also = ""
            if self.solar_also is not None and not cap.live:
                try:
                    also = self.solar_also(dev, cap)
                except Exception as exc:  # noqa: BLE001 - only the Sun / Moon view's copy is missed
                    log.info("solar view: %s", exc)
            if also:
                self._keep_solar(cap, also)
        log.info("%s: %s %gs %s", dev, cap.kind, cap.seconds, cap.path or "(not kept)")
        return cap.stats

    def lane_file(self, lane: str) -> Path:
        return self.preview_file.with_name(f"{self.preview_file.stem}-{lane}.jpg")

    def _keep_lane(self, lane: str, cap: "Capture") -> None:
        """The last frame of Autorun and of Preview, each kept apart (they are two separate functions,
        so the picture taken in Preview may differ from Autorun's): the page shows each tab its own picture and caption."""
        try:
            shutil.copyfile(self.preview_file, self.lane_file(lane))
            self.last[lane] = {k: getattr(cap, k) for k in ("id", "state", "kind", "seconds", "save", "target",
                                                             "started_utc", "path", "stats", "count", "index", "saved")}
            self.last[lane]["finished_utc"] = _utc()
            write_atomic(self._lanes_file, json.dumps(self.last, indent=1) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            log.info("%s frame not kept apart: %s", lane, exc)

    def _keep_solar(self, cap: "Capture", purpose: str) -> None:
        """While the Sun or Moon work runs (video or stills), the page shows what is going on, as it does for
        Autorun and Preview: every still taken for Sun or
        Moon work is the Sun / Moon view's own last frame, kept apart from Preview and Autorun like they are from each
        other. A smaller copy of the display picture (SOLAR_VIEW_WIDTH: a 2 GB Pi 4), never the data itself."""
        try:
            from PIL import Image  # noqa: PLC0415
            dest = self.lane_file("solar")
            tmp = dest.with_suffix(".tmp.jpg")
            with Image.open(self.preview_file) as im:
                if im.width > SOLAR_VIEW_WIDTH:
                    im = im.resize((SOLAR_VIEW_WIDTH, max(1, round(im.height * SOLAR_VIEW_WIDTH / im.width))),
                                   Image.BILINEAR)
                im.save(tmp, "JPEG", quality=85)
            tmp.replace(dest)
            st = cap.stats or {}
            self.last["solar"] = {
                "id": cap.id, "kind": cap.kind, "seconds": cap.seconds, "purpose": purpose, "save": cap.save,
                "path": cap.path if cap.save != "none" else "", "started_utc": cap.started_utc,
                "finished_utc": _utc(), "index": cap.index,
                "stats": {k: st[k] for k in ("width", "height", "median", "max", "saturated_pct", "display", "used",
                                              "bayer") if k in st}}
            write_atomic(self._lanes_file, json.dumps(self.last, indent=1) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            log.info("Sun / Moon frame not kept: %s", exc)

    def _run(self, dev: str, cap: Capture, gain: int | None, offset: int | None, binning: int | None) -> None:
        undo, final = None, "failed"
        try:
            if cap.kind in ("dark", "bias") and self.before_dark is not None:
                undo = self.before_dark(dev, cap)
            self.configure(dev, cap.kind, gain, offset, binning)
            if cap.save == "autorun" and cap.kind == "light" and self.before_run and cap.run_before:
                self.before_run(dev, cap)
                self.configure(dev, cap.kind, gain, offset, binning)  # autofocus may have changed them
            if cap.guide and self.guide_start:  # after autofocus: focusing moves the guide star too
                self.guide_start(dev, cap)
            # the count is read before every frame, so a plan edit on the row in hand (more or
            # fewer frames) reaches this run; the frame in hand always finishes
            i = 0
            while i < cap.count:
                i += 1
                if cap.save == "autorun" and cap.kind == "light" and self.before_frame:
                    cap.index = i
                    used = [hook(dev, cap) for hook in list(self.before_frame)]
                    if any(used):
                        self.configure(dev, cap.kind, gain, offset, binning)
                if i > 1:
                    self._check_space()
                    if cap.save == "autorun" and cap.kind == "light" and self.between_frames:
                        self.between_frames(dev, cap)
                        self.configure(dev, cap.kind, gain, offset, binning)
                for attempt in range(3):
                    if cap.save == "autorun" and cap.kind == "light" and self.last_check:
                        cap.index = i
                        if any([hook(dev, cap) for hook in list(self.last_check)]):
                            self.configure(dev, cap.kind, gain, offset, binning)
                    try:
                        self.frame(dev, cap, i)
                        if cap.save == "autorun" and cap.kind == "light":
                            for hook in list(self.after_frame):
                                try:
                                    hook(dev, cap)
                                except Exception:  # noqa: BLE001 - a helper must never stop the Autorun
                                    log.exception("after-frame hook failed")
                        break
                    except _GuardAbort as exc:
                        if cap.save != "autorun" or attempt == 2:
                            raise DeviceError(str(exc)) from exc
                        log.warning("frame %d discarded: %s; taking it again", i, exc)
            final = "done"
        except _Aborted:
            final, cap.error = "aborted", "stopped by request"
        except Exception as exc:  # noqa: BLE001 - reported through the capture
            final, cap.error = "failed", str(exc)
            log.error("%s exposure failed: %s", dev, exc)
        finally:
            if undo is not None:
                cap.note = "putting the filter back"
                try:
                    undo()
                except Exception:  # noqa: BLE001 - the frames are taken; say so and carry on
                    log.exception("putting the filter back after darks")
                cap.note = ""
            cap.finished_utc = _utc()
            self._busy.release()
            # "done" is set only after the filter goes back and the camera is let go, else a plan's next row
            # (darks after bias) starts while the wheel and focuser still move and is refused with "the camera
            # is busy". The capture ends only once the camera is free.
            cap.state = final

    def _wait_for_file(self, dev: str, cap: Capture, prefix: str, started: float) -> str:
        stem = prefix.replace("XXX", "")
        deadline = started + cap.seconds + self.ccfg.download_timeout_s
        while time.monotonic() < deadline:
            if self._abort.is_set():
                raise _Aborted
            why = self.exposure_guard(dev, cap) if self.exposure_guard and cap.kind == "light" else ""
            if why and time.monotonic() < started + cap.seconds:  # still exposing: stop before it trails
                try:
                    self.hub.call(lambda c: c.send(dev, "CCD_ABORT_EXPOSURE", {"ABORT": True}))
                except Exception:  # noqa: BLE001 - the frame is discarded either way
                    pass
                raise _GuardAbort(why)
            fp = self.hub.prop(dev, "CCD_FILE_PATH")
            path = str(fp.values.get("FILE_PATH", "")) if fp else ""
            if stem in Path(path).name and Path(path).exists():
                return path
            exp = self.hub.prop(dev, "CCD_EXPOSURE")
            if exp and exp.state == "Alert":
                raise DeviceError(f"{dev} reported an exposure error")
            left = exp.values.get("CCD_EXPOSURE_VALUE") if exp else None
            cap.remaining_s = round(float(left), 1) if isinstance(left, (int, float)) else None
            time.sleep(0.2)
        raise DeviceError(f"no image from {dev} within {cap.seconds + self.ccfg.download_timeout_s:.0f} s")

    def _bayer(self, dev: str) -> str | None:
        p = self.hub.values(dev, "CCD_CFA").get("CFA_TYPE")
        return str(p) if p else None

    def _store(self, dev: str, cap: Capture, src: Path, t_start: float | None = None,
               download_s: float | None = None) -> Path:
        h = fits.header(src)
        temp = h.get("CCD-TEMP")
        temp_c = round(float(temp), 1) if isinstance(temp, (int, float)) else None
        gain = h.get("GAIN")
        gain_i = int(round(float(gain))) if isinstance(gain, (int, float)) else None
        binning = int(h.get("XBINNING", 1) or 1)  # type: ignore[arg-type]
        filt = str(h.get("FILTER", "") or "")
        body = body_folder(cap.target)
        if cap.save == "preview" and body:   # pictures of the Sun and the Moon in their own folders, by date
            folder = self.data_dir / body / datetime.now().strftime("%Y-%m-%d")
        elif cap.save == "preview":
            folder = self.data_dir / "Preview" / cap.target if cap.target else self.data_dir / "Preview"
        elif cap.save == "autorun":
            folder = self.data_dir / "Autorun" / cap.kind.capitalize()
            if cap.target and cap.kind == "light":
                folder = (folder / cap.group if cap.group else folder) / cap.target
        else:
            folder = self.data_dir / INCOMING
        folder.mkdir(parents=True, exist_ok=True)
        lead = f"{cap.kind.capitalize()}_{cap.target}_" if cap.target else f"{cap.kind.capitalize()}_"
        seq = next_seq(folder, lead, self.cfg.state_dir)
        name = asiair_name(cap.kind, cap.target, cap.seconds, binning, filt if cap.kind in ("light", "flat") else "",
                           camera_label(dev), gain_i, datetime.now(), temp_c, seq)
        updates: dict[str, tuple[object, str]] = {}
        if cap.target and cap.kind == "light":
            updates["OBJECT"] = (cap.target, "target")
            la = self.last_angle
            if la and la.get("target") == cap.target and la.get("rotation_deg") is not None:
                updates["CAMANGLE"] = (round(float(la["rotation_deg"]), 2),
                                       "camera angle (deg) from the centring solve")
        if self.role == "main_camera" and self.ccfg.focal_length_mm > 0:   # the main scope's optics
            updates["FOCALLEN"] = (float(self.ccfg.focal_length_mm), "focal length (mm)")
        if self.role == "main_camera" and self.ccfg.aperture_mm > 0:
            updates["APTDIA"] = (float(self.ccfg.aperture_mm), "aperture (mm)")
        if self.cooler_target is not None and self.hub.values(dev, "CCD_COOLER").get("COOLER_ON") \
                and "SET-TEMP" not in h:  # matching darks to lights needs the setpoint, not only the reading
            updates["SET-TEMP"] = (float(self.cooler_target), "cooler setpoint (C)")
        measured = None
        if self.quality is not None and cap.kind == "light" and cap.save != "none" and t_start:
            try:
                cards, measured = self.quality.cards(t_start, t_start + cap.seconds)
                updates.update(cards)
                # the camera's side: a slow download points at USB trouble, a full cooler at a warm night
                power = self.hub.values(dev, "CCD_COOLER_POWER").get("CCD_COOLER_VALUE")
                measured.update(download_s=round(download_s, 1) if download_s is not None else None,
                                temp_c=temp_c, cooler_pct=power if isinstance(power, (int, float)) else None)
            except Exception:  # noqa: BLE001 - a frame is never lost over its guiding note
                log.exception("sub quality")
        if self.sky_events is not None and cap.kind == "light" and cap.save != "none" and t_start:
            try:   # a meteor or satellite during this sub, seen by the guide camera: worth a look
                seen = self.sky_events(t_start, t_start + cap.seconds)
                if seen:
                    updates["GVEVENTS"] = (len(seen), "streaks the guide camera saw during this exposure")
                    for i, line in enumerate(seen[:9], 1):
                        updates[f"GVEVENT{i}"] = (line[:68], "guide camera (wider field: maybe not in this one)")
            except Exception:  # noqa: BLE001 - a frame is never lost over a note
                log.exception("guide camera events")
                seen = []
            if self.trails is not None:
                # a satellite too faint for the guide camera's 2 s frames can still trail a 300 s frame: every
                # light frame is compared with the one before (it is read anyway)
                try:
                    trail = self.trails.check(src, (cap.target, filt, binning, round(cap.seconds, 3)), True)
                    if trail:
                        updates["MNTRAIL"] = (True, "the guide camera's streak is in this frame too" if seen
                                              else "a trail in this frame (too faint for the guide camera)")
                        updates["MNTRAILP"] = (f"{trail['x0']:.0f},{trail['y0']:.0f} to {trail['x1']:.0f},"
                                               f"{trail['y1']:.0f} px ({trail['length']:.0f} px)"
                                               + (" faint" if trail["faint"] else ""), "the trail's ends")
                        if self.on_trail is not None:
                            try:
                                self.on_trail(cap.target, getattr(cap, "index", 0), trail, bool(seen))
                            except Exception:  # noqa: BLE001
                                log.exception("trail note")
                except Exception:  # noqa: BLE001 - a frame is never lost over a note
                    log.exception("main frame trail check")
        try:   # every saved frame: its standard fields filled or explained, and the record in its own header
            from . import fileaudit  # noqa: PLC0415
            known = self.audit_known() if self.audit_known else {"_why": {}}
            res = fileaudit.finish_fits(src, known, extra=updates)
            if res["faults"]:
                log.warning("file audit: %s: %s", name, "; ".join(f"{k}: {v}" for k, v in res["faults"].items()))
        except Exception:  # noqa: BLE001 - a frame is never lost over its audit; the audit of the folder shows it
            log.exception("file audit")
            if updates:
                fits.set_cards(src, updates)
        dst = folder / name
        src.replace(dst)
        if self.on_file is not None:   # the day record (each file links back to its day)
            try:
                self.on_file(dst, cap)
            except Exception:  # noqa: BLE001
                log.exception("day record: file")
        if measured is not None:
            self.quality.saved(str(dst.relative_to(self.data_dir)), cap.target, filt, cap.seconds, measured)
        return dst

    # -------------------------------------------------------------- status
    def status(self) -> dict:
        dev = self.find()
        st: dict = {"role": self.role, "device": dev,
                    "connected": bool(dev and self.hub.values(dev, "CONNECTION").get("CONNECT")),
                    "capture": asdict(self.capture), "problem": self.config_error, "live": dict(self.live),
                    "lights_paused": bool(self.lights_paused()), "lights_when_parked": self.lights_when_parked,
                    "limits": {"max_exposure_s": self.ccfg.max_exposure_s, "frame_types": list(FRAME_TYPES)}}
        if not dev:
            return st
        v = self.hub.values
        ctl = v(dev, "CCD_CONTROLS")
        st.update({
            "temperature_c": v(dev, "CCD_TEMPERATURE").get("CCD_TEMPERATURE_VALUE"),
            "cooler_on": v(dev, "CCD_COOLER").get("COOLER_ON") if self.hub.prop(dev, "CCD_COOLER") else None,
            "cooler_power_pct": v(dev, "CCD_COOLER_POWER").get("CCD_COOLER_VALUE"),
            "cooler_target_c": self.cooler_target,
            "cooling_state": _cooling_state(self.hub.prop(dev, "CCD_TEMPERATURE"), self.hub.prop(dev, "CCD_COOLER"),
                                            v(dev, "CCD_COOLER_POWER").get("CCD_COOLER_VALUE"), self.cooler_target),
            "gain": ctl.get("Gain"), "offset": ctl.get("Offset"),
            "binning": v(dev, "CCD_BINNING").get("HOR_BIN"),
            "frame_type": next((k for k, f in FRAME_TYPES.items() if v(dev, "CCD_FRAME_TYPE").get(f)), None),
            "sensor": {"width": v(dev, "CCD_INFO").get("CCD_MAX_X"), "height": v(dev, "CCD_INFO").get("CCD_MAX_Y"),
                       "pixel_um": v(dev, "CCD_INFO").get("CCD_PIXEL_SIZE"), "bayer": self._bayer(dev)},
            "has_preview": self.preview_file.exists(),
            "last": {lane: info for lane, info in self.last.items() if self.lane_file(lane).exists()},
        })
        try:
            st["free_mb"] = round(shutil.disk_usage(self.data_dir).free / 1e6)
        except OSError:
            st["free_mb"] = None
        return st


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


COOLER_DRIFT_C = 3.0           # this far above the target ...
COOLER_DRIFT_POWER_PCT = 30.0  # ... with the cooler at no more than this: the set point was lost
COOLER_DRIFT_EVERY_S = 300.0


def cooler_target_lost(temp, cooler, power, target: float | None) -> bool:
    """The camera is warm and its cooler barely works although a target is wanted: off, or on without the set point
    (a driver restart). False while it is cooling hard toward the target, or when it cannot be told."""
    try:
        t = float(temp.values.get("CCD_TEMPERATURE_VALUE"))
    except (AttributeError, TypeError, ValueError):
        return False
    if target is None or t - float(target) <= COOLER_DRIFT_C:
        return False
    if cooler is not None and cooler.values.get("COOLER_ON") is False:
        return True
    try:
        pw = float(power.values.get("CCD_COOLER_VALUE"))
    except (AttributeError, TypeError, ValueError):
        return False
    return pw <= COOLER_DRIFT_POWER_PCT


def _cooling_state(temp, cooler, power, target: float | None) -> str:
    """off | cooling (still on its way to the target) | at target | on | warming up."""
    on = bool(cooler and cooler.values.get("COOLER_ON")) or (isinstance(power, (int, float)) and power > 0)
    if not on:
        return "off"
    t = temp.values.get("CCD_TEMPERATURE_VALUE") if temp else None
    if target is not None and isinstance(t, (int, float)):
        if abs(t - target) <= 0.5:
            return "at target"
        return "cooling" if t > target else "warming up"
    return "cooling" if temp and temp.state == "Busy" else "on"


class _Aborted(Exception):
    pass


class _GuardAbort(Exception):
    """A frame stopped by the exposure guard (it would have trailed): discarded, and taken again."""
