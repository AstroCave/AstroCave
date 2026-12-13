"""Solar and lunar observing: Sun safety, slews to the Sun or Moon, solar/lunar tracking, video recording.

**The Sun.** Pointing an unfiltered telescope at the Sun destroys cameras within seconds and can start a fire,
so every goto keeps ``[mount] sun_avoid_deg`` from it. Solar mode lifts that limit only when all of these hold:

* ``[solar] enabled = true`` on this AstroCave, with ``cameras`` naming the camera(s) that only ever see the Sun
  through a solar filter (a dedicated H-alpha telescope, or a full-aperture filter);
* one of those cameras is connected (another rig's camera on the same Pi keeps the limit);
* the mount is one of ``mount_models``, when that list is given;
* the user has confirmed, for this session, that every telescope on the mount is solar-filtered or capped.

The confirmation lasts ``confirm_hours`` and ends at once when the solar camera or the mount changes. Nothing
here is tied to one rig: another Pi lists its own cameras and mounts.

**The Moon** needs no solar mode: a goto to it keeps the Sun limit like any other target.

**Video.** The camera's INDI driver records a SER file itself (``RECORD_STREAM``), so no frame passes through
Python: AstroCave sets the exposure, frame count and gain, starts the recording and waits for it to finish.
Files go to ``<data_dir>/solar``.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from acave_devices.errors import ConfigError, DeviceError

from . import astro
from .camera import FORMAT_SETTLE_S, _utc, fast_readout, full_depth, set_video_format, usb_bandwidth
from .config import ApiConfig
from .hub import DeviceHub

log = logging.getLogger(__name__)
TRACK_MODES = {"sidereal": "TRACK_SIDEREAL", "solar": "TRACK_SOLAR", "lunar": "TRACK_LUNAR"}
SUN_DIAMETER_ARCMIN = 32.0
CONFIRM_TEXT = ("Every telescope on this mount is solar-filtered (or capped), and the solar filter is fitted "
                "and undamaged.")


@dataclass
class Recording:
    state: str = "idle"  # idle | recording | done | failed
    target: str = ""
    frames: int = 0
    exposure_ms: float = 0.0
    started: float = 0.0
    finished: float = 0.0
    file: str = ""
    fps: float | None = None
    error: str = ""
    frame: str = ""  # the area recorded, e.g. "1024x1024"
    roi: list = field(default_factory=list)  # where on the sensor: x, y, w, h
    box: bool = False  # a spot box
    bits: int = 8  # 8 or 16 (the Moon records 16)
    written: int = 0  # frames actually in the file
    size_mb: float = 0.0
    note: str = ""
    kind: str = ""  # "prom": a prominence recording (named in the Sun / Moon view)


REC_MIN_FPS = 2.0  # the slowest a recording is expected to run (the time limit allows for it)
SPARE_BYTES = 2 * 1024 ** 3  # a recording never leaves less than this free on the card
UPDATE_BYTES = 8 * 1024 ** 3  # an update installs only with this much free (install.sh): a warning below it
SER_HEADER = 178
REC_BANDWIDTH = 80  # ZWO USB bandwidth (%) while recording; put back after (the guide camera shares the hub)


def moon_diameter_arcmin(t) -> float:
    """The Moon's apparent diameter (geocentric): 0.5450 x its horizontal parallax (Meeus: k = 0.2725 radii)."""
    return 0.5450 * astro.moon(t)["parallax_deg"] * 60.0


def sun_frame(sun_px: float | None, mx: int, my: int, spare: float = 1.2) -> tuple[int, int, int, int]:
    """A square around the disk (centred: the Sun is kept centred), a multiple of 64 with a fifth to spare; the whole
    sensor when the disk's size is unknown. The whole 26-megapixel sensor runs at only 3.5 fps for a disk of
    860 px in its middle."""
    if not sun_px or not mx or not my:
        return 0, 0, mx, my
    side = min(int(np.ceil(sun_px * spare / 64.0)) * 64, mx, my)
    return (mx - side) // 2 // 2 * 2, (my - side) // 2 // 2 * 2, side, side   # even: the Bayer pattern's phase


BOX_SIZES = (128, 1024)   # a spot box: this small to this large (sensor pixels), a multiple of 64


def box_frame(x: float, y: float, size: int, mx: int, my: int) -> tuple[int, int, int, int]:
    """A square of ``size`` sensor pixels round (x, y), kept on the sensor; even corner (the Bayer pattern's phase)
    and a multiple of 64 (the spot box, for many more frames a second than the whole disk)."""
    size = int(round(size / 64.0)) * 64
    if not BOX_SIZES[0] <= size <= BOX_SIZES[1] or size > min(mx, my):
        raise ConfigError(f"a spot box is {BOX_SIZES[0]}-{min(BOX_SIZES[1], mx, my)} pixels")
    x0 = int(min(max(0, round(x - size / 2)), mx - size)) // 2 * 2
    y0 = int(min(max(0, round(y - size / 2)), my - size)) // 2 * 2
    return x0, y0, size, size


SPOT_TRIES = 5   # the spot box searches this many of a recording's sharpest frames


def darkest_spot(img: np.ndarray) -> tuple[float, float, float] | None:
    """The biggest dark spot on a whole-disk frame: (x, y, darkness 0-1 against the quiet Sun nearby), or None.
    Inside 90 % of the radius only (the limb is dark too)."""
    from scipy import ndimage as nd  # noqa: PLC0415
    a = np.asarray(img, dtype=np.float32)
    # a half-brightness cut can drop an H-alpha telescope's dim side, so the disk reads small and off centre and a
    # spot near the limb (0.81 R) falls outside the search. The whole disk instead: a low cut, holes filled, the biggest piece; its radius from its area
    bright = nd.binary_fill_holes(a > 0.15 * np.percentile(a, 99.5))
    lab, k = nd.label(bright)
    if k == 0:
        return None
    bright = lab == (np.argmax(nd.sum(bright, lab, range(1, k + 1))) + 1)
    ys, xs = np.nonzero(bright)
    if xs.size < 1000:
        return None
    cy, cx = ys.mean(), xs.mean()
    r = float(np.sqrt(xs.size / np.pi))
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    inner = (yy - cy) ** 2 + (xx - cx) ** 2 < (0.9 * r) ** 2
    rel = np.where(inner, a / np.maximum(nd.gaussian_filter(a, 25), 1e-6), 2.0)
    # small spots (5-12 px across on a 640 px disk) smoothed at sigma 3 can read 0.04-0.06, under the cut, so a
    # clear disk with spots in plain view would skip the spot box. A big spot still comes from sigma 3; a small one
    # from sigma 1.5 with a stricter cut (measured: spots 0.142 / 0.096 there, the quiet Sun's darkest blotch 0.011)
    for sigma, cut in ((3.0, 0.04), (1.5, 0.06)):
        sm = nd.gaussian_filter(rel, sigma)
        y, x = np.unravel_index(int(np.argmin(sm)), sm.shape)
        dark = float(1.0 - sm[y, x])
        # a spot is darker than the quiet Sun but never black: near 1 is the sky (a frame dimmed by cloud, a limb misread)
        if dark >= 0.9:
            return None
        if dark > cut:
            return float(x), float(y), dark
    return None


def fix_ser_count(path: Path, frames: int) -> None:
    """A SER file's header holds its frame count (bytes 38-41); a recording stopped early can leave it 0, and
    stacking programs then refuse the file (e.g. 943 good frames, count 0). Written when it is 0."""
    try:
        with open(path, "r+b") as f:
            f.seek(38)
            if int.from_bytes(f.read(4), "little") == 0 and frames > 0:
                f.seek(38)
                f.write(int(frames).to_bytes(4, "little"))
                log.info("solar recording: frame count %d written into %s", frames, path.name)
    except OSError as exc:
        log.warning("solar recording: frame count not written: %s", exc)


# Sun and Moon folders in the gallery: a body's recordings go to its own folder, by date
BODY_FOLDERS = {"sun": "Sun", "moon": "Moon"}
OTHER_FOLDER = "Other recordings"                  # formerly "solar"
REC_ROOTS = ("Sun", "Moon", OTHER_FOLDER, "solar", "solar-card")


class SolarService:
    def __init__(self, hub: DeviceHub, cfg: ApiConfig, mount, clock: Callable[[], float] = time.time,
                 camera_busy: Callable[[str], bool] | None = None,
                 guide_device: Callable[[], str | None] = lambda: None,
                 other_cameras: Callable[[], list[str]] | None = None) -> None:
        self.hub, self.cfg, self.scfg, self.mount, self.clock = hub, cfg, cfg.solar, mount, clock
        self.guide_device = guide_device
        self.other_cameras = other_cameras or self._other_cameras
        self.camera_busy = camera_busy  # is the camera service exposing on this device?
        self.orientation: Callable[[], dict | None] | None = None   # set by the app: how to turn it solar north up
        self.dir = Path(cfg.data_dir) / OTHER_FOLDER
        self.confirmed_until = 0.0
        self.confirmed_at = 0.0   # wall clock: when this solar session began (north is measured again in each)
        self._confirmed_for: tuple[str, str] = ("", "")  # (camera, mount) the confirmation was given for
        self.rec = Recording()
        self.audit_known = None   # set by the app: (camera, recording) -> the SER's standard fields
        self.on_file = None       # ... and on_file(path, recording, audit) for the day record
        self._rec_lock = threading.Lock()
        self._bw_saved: int | None = None   # the camera's USB bandwidth before a recording raised it
        # where the running recording writes (its folder, and the .ser files there before it), so the
        # Sun / Moon view can find the growing file and show its newest frame (read only)
        self._rec_where: tuple[Path, set] | None = None
        # set by the app. sun_correction() -> {"d_ra_hours", "d_dec_deg", "note"} or None: the
        # last Sun sync's offset when a Home has dropped it; line_measured() -> is the horizon line measured here
        self.sun_correction: Callable[[], dict | None] | None = None
        self.line_measured: Callable[[], bool] | None = None
        self.last_goto_notes: list[str] = []

    # ---------------------------------------------------------------- devices
    def camera(self) -> str:
        """The connected solar camera's INDI name, or ""."""
        prefixes = tuple(self.scfg.cameras)
        if not prefixes:
            return ""
        names = sorted(d for d in self.hub.devices() if d.startswith(prefixes))
        return next((d for d in names if self.hub.values(d, "CONNECTION").get("CONNECT")), names[0] if names else "")

    def _other_cameras(self) -> list[str]:
        """Connected cameras that are neither a solar camera nor the guide camera (e.g. an unfiltered night
        telescope and camera on the solar rig's mount while the solar camera is still plugged in: the Sun must stay
        out of reach)."""
        prefixes = tuple(self.scfg.cameras)
        guide = self.guide_device()
        out = []
        for d in sorted(self.hub.devices()):
            if prefixes and d.startswith(prefixes) or d == guide:
                continue
            if self.hub.prop(d, "CCD_EXPOSURE") is not None and self.hub.values(d, "CONNECTION").get("CONNECT"):
                out.append(d)
        return out

    def connect_camera(self) -> None:
        """Connect the solar camera (it is often not one of devices.toml's roles, e.g. on a test rig)."""
        cam = self.camera()
        if not cam:
            raise DeviceError(f"no solar camera found ({' / '.join(self.scfg.cameras) or 'none set'})")
        if not self.hub.values(cam, "CONNECTION").get("CONNECT"):
            self.hub.call(lambda c: c.set(cam, "CONNECTION", {"CONNECT": True}, timeout=self.cfg.devices.indi.timeout),
                          timeout=self.cfg.devices.indi.timeout + 5)
            log.info("connected the solar camera %s", cam)

    def _mount(self) -> tuple[str, str]:
        """(INDI name, model) of the mount, or ("", "")."""
        try:
            dev = self.mount.device()
        except DeviceError:
            return "", ""
        return dev, str(self.hub.values(dev, "MOUNT_FIRMWARE").get("MODEL", "")).strip()

    def problems(self) -> list[str]:
        """Why solar mode cannot be switched on now (empty: it can)."""
        sc = self.scfg
        if not sc.enabled:
            return ["solar mode is not enabled on this AstroCave ([solar] enabled in api.toml): the Sun limit "
                    f"of {self.cfg.mount.sun_avoid_deg:.0f} deg applies"]
        out = []
        cam = self.camera()
        if not cam:
            out.append(f"no solar camera found ({' / '.join(sc.cameras)}): another rig's camera keeps the Sun limit")
        elif not self.hub.values(cam, "CONNECTION").get("CONNECT"):
            out.append(f"the solar camera {cam} is not connected")
        others = self.other_cameras()
        if others:
            out.append(f"another camera is connected ({', '.join(others)}): an unfiltered telescope may be on the mount; "
                       "disconnect or unplug it for solar mode")
        dev, model = self._mount()
        if not dev:
            out.append("no mount connected")
        elif sc.mount_models and model not in sc.mount_models:
            out.append(f"this mount ({model or dev}) is not one of the solar rig's mounts ({', '.join(sc.mount_models)})")
        return out

    def active(self) -> bool:
        if self.confirmed_until <= self.clock():
            return False
        now_for = (self.camera(), self._mount()[0])
        if self.problems() or now_for != self._confirmed_for:
            self._end("the solar camera or the mount changed")
            return False
        return True

    # ---------------------------------------------------------------- confirm
    def confirm(self, confirmed: bool) -> dict:
        if not confirmed:
            raise DeviceError("solar mode needs the confirmation: " + CONFIRM_TEXT)
        probs = self.problems()
        if probs:
            raise DeviceError("solar mode is not available: " + "; ".join(probs))
        if not self.active():
            self.confirmed_at = time.time()   # a new session (a confirm while on only extends it)
        self.confirmed_until = self.clock() + self.scfg.confirm_hours * 3600
        self._confirmed_for = (self.camera(), self._mount()[0])
        log.warning("SOLAR MODE ON for %.1f h (camera %s, mount %s): the user confirmed every telescope is "
                    "solar-filtered; the Sun limit is lifted", self.scfg.confirm_hours, *self._confirmed_for)
        return self.status()

    def end(self) -> dict:
        self._end("ended by the user")
        return self.status()

    def _end(self, why: str) -> None:
        if self.confirmed_until:
            log.warning("solar mode off (%s): the Sun limit applies again", why)
        self.confirmed_until, self._confirmed_for = 0.0, ("", "")

    # ------------------------------------------------------------- the sky
    def bodies(self) -> dict:
        """Where the Sun and the Moon are now (equinox of date)."""
        t = astro.now()
        sra, sdec = astro.sun_radec(t)
        m = astro.moon(t)
        p_deg, b0_deg = astro.sun_orientation(t)
        out = {"sun": {"ra_hours": sra, "dec_deg": sdec, "p_deg": round(p_deg, 2), "b0_deg": round(b0_deg, 2)},
               "moon": {"ra_hours": m["ra"], "dec_deg": m["dec"], "illumination": round(m["illumination"], 3),
                        "waxing": m["waxing"], "sun_deg": round(m["elongation_deg"], 1)}}
        dev, _ = self._mount()
        try:
            lat, lon = self.mount._site(dev) if dev else (None, None)
        except DeviceError:
            lat = lon = None
        if lat is not None:
            # the Moon as seen from here, not from the Earth's centre (up to 1 deg apart)
            mra, mdec = astro.topocentric(m["ra"], m["dec"], m["parallax_deg"], lat, lon, t)
            out["moon"].update(ra_hours=mra, dec_deg=mdec)
            for b in out.values():
                ha = astro.hour_angle(t, lon, b["ra_hours"])
                b["alt_deg"], b["az_deg"] = (round(v, 1) for v in astro.altaz(ha, b["dec_deg"], lat))
        return out

    def sun_altaz_at(self, when) -> tuple[float, float] | None:
        """The Sun's (alt, az) here at ``when`` (an aware datetime); None until the mount has reported its site."""
        dev, _ = self._mount()
        try:
            lat, lon = self.mount._site(dev) if dev else (None, None)
        except DeviceError:
            return None
        if lat is None:
            return None
        sra, sdec = astro.sun_radec(when)
        return astro.altaz(astro.hour_angle(when, lon, sra), sdec, lat)

    def goto(self, body: str, confirm: bool, ignore_horizon: bool = False) -> dict:
        """Slew to the Sun (solar mode only) or the Moon, with the matching tracking rate."""
        if body not in ("sun", "moon"):
            raise ConfigError('body must be "sun" or "moon"')
        if body == "sun" and not self.active():
            raise DeviceError("refusing: a goto to the Sun needs solar mode (confirm the solar filter first)")
        if not confirm:
            raise DeviceError("a goto needs confirming: it can move the mount a long way")
        b = self.bodies()[body]
        label, sun_ok = ("the Sun" if body == "sun" else "the Moon"), body == "sun" or self.active()
        notes: list[str] = []
        check = not ignore_horizon
        if check and body == "sun" and not self._line_measured():
            # a horizon line borrowed from another rig can sit 2-3 deg too high here and hide a Sun that is in full
            # view. A line not measured for this rig warns, it never refuses the Sun
            line_problem = self.mount.describe_target(b["ra_hours"], b["dec_deg"], label, True, sun_ok)["problem"]
            if line_problem:
                notes.append(f"{line_problem}: the horizon line here is not measured for this rig, so going anyway")
            check = False
        where = self.mount.describe_target(b["ra_hours"], b["dec_deg"], label, check, sun_ok)
        if where["problem"]:
            raise DeviceError(f"refusing the goto: {where['problem']}")
        ra, dec = b["ra_hours"], b["dec_deg"]
        if body == "sun":
            ra, dec, note = self.sun_aim(ra, dec)
            if note:
                notes.append(note)
        self.track("solar" if body == "sun" else "lunar")
        for n in notes:
            log.warning("Go To %s: %s", label, n)
        self.last_goto_notes = notes
        # a horizon line drawn a little high can hide a Sun that is in view; the user can go anyway
        out = asdict(self.mount.goto(ra, dec, confirm, label, sun_ok=sun_ok, check_horizon=check, sidereal=False))
        if notes:
            out["notes"] = notes
        return out

    def expected_pier(self, ra: float) -> str:
        """The pier side a Go To to ``ra`` ends on: east of the meridian PIER_WEST, west of it PIER_EAST (e.g. the
        Sun at az 175 before noon on PIER_WEST; after the flip PIER_EAST). "" when the site is not known."""
        dev, _ = self._mount()
        try:
            _, lon = self.mount._site(dev) if dev else (None, None)   # noqa: SLF001
        except DeviceError:
            return ""
        if lon is None:
            return ""
        ha = astro.hour_angle(getattr(self.mount, "clock", astro.now)(), lon, ra)
        return "PIER_WEST" if ((ha + 12.0) % 24.0) - 12.0 < 0 else "PIER_EAST"

    def sun_aim(self, ra: float, dec: float) -> tuple[float, float, str]:
        """Where to send the mount for the Sun at (ra, dec): with the kept pointing offset of
        the pier side it will end on, when the sync that held it is lost (Home, Park) or was made on the other side.
        (ra, dec, note); the note is "" when nothing was added."""
        if self.sun_correction is None:
            return ra, dec, ""
        try:
            pier = self.expected_pier(ra)
        except Exception:  # noqa: BLE001
            pier = ""
        try:
            c = self.sun_correction(pier or None)
        except TypeError:
            c = self.sun_correction()   # an older correction without the pier side
        except Exception:  # noqa: BLE001 - the plain Go To then
            c = None
        if not c:
            return ra, dec, ""
        return (ra + c["d_ra_hours"]) % 24.0, max(-90.0, min(90.0, dec + c["d_dec_deg"])), c["note"]

    def _line_measured(self) -> bool:
        try:
            return True if self.line_measured is None else bool(self.line_measured())
        except Exception:  # noqa: BLE001 - not known: not measured (never refused on a guess)
            return False

    def track(self, mode: str) -> None:
        if mode not in TRACK_MODES:
            raise ConfigError(f"tracking rate must be one of {', '.join(TRACK_MODES)}")
        dev, _ = self._mount()
        if not dev:
            raise DeviceError("no mount connected")
        if self.hub.prop(dev, "TELESCOPE_TRACK_MODE") is None:
            raise DeviceError(f"{dev} has no tracking rates (TELESCOPE_TRACK_MODE)")
        if self.hub.values(dev, "TELESCOPE_PARK").get("PARK"):
            raise DeviceError("the mount is parked: unpark it first (the driver ignores a tracking rate while parked)")
        self.hub.call(lambda c: c.set(dev, "TELESCOPE_TRACK_MODE", {TRACK_MODES[mode]: True},
                                      timeout=self.cfg.devices.indi.timeout))
        log.info("%s: %s tracking", dev, mode)

    def track_mode(self) -> str:
        dev, _ = self._mount()
        on = self.hub.values(dev, "TELESCOPE_TRACK_MODE") if dev else {}
        return next((k for k, v in TRACK_MODES.items() if on.get(v)), "")

    # --------------------------------------------------------------- video
    def record(self, target: str = "sun", frames: int | None = None, exposure_ms: float | None = None,
               gain: int | None = None, box: dict | None = None, bits: int | None = None,
               kind: str | None = None) -> dict:
        """Record a SER video with the solar camera (in the background). ``box``: {x, y, size} in sensor pixels, a
        spot box (the Sun only): a small square round a spot, many more frames a second, for sharper pictures.
        ``bits``: 8 (the fastest) or 16 (full depth, full-precision readout); the Moon records 16 by default (its
        bright limb and dim terminator in one frame need the depth; 8 bit clipped one or the
        other), the Sun and anything else 8."""
        cam = self.camera()
        if not cam:
            raise DeviceError(f"no solar camera found ({' / '.join(self.scfg.cameras) or 'none set in [solar] cameras'})")
        if not self.hub.values(cam, "CONNECTION").get("CONNECT"):
            self.connect_camera()
        if self.camera_busy and self.camera_busy(cam):
            raise DeviceError(f"{cam} is taking a picture")
        if self.hub.prop(cam, "RECORD_STREAM") is None:
            raise DeviceError(f"{cam} cannot record video (no RECORD_STREAM)")
        frames = int(self.scfg.frames if frames is None else frames)
        exposure_ms = float(self.scfg.exposure_ms if exposure_ms is None else exposure_ms)
        gain = self.scfg.gain if gain is None else gain
        if not 1 <= frames <= 100000 or not 0.01 <= exposure_ms <= 10000:
            raise ConfigError("frames 1-100000, exposure 0.01-10000 ms")
        if target not in ("sun", "moon", "other"):
            raise ConfigError('target must be "sun", "moon" or "other"')
        # "prom": the Sun's limb overexposed on purpose for prominences (prom_<time>.ser)
        if kind not in (None, "", "prom") or (kind == "prom" and (target != "sun" or box)):
            raise ConfigError('kind: "prom" (a whole-Sun recording for prominences), or none')
        # an 8-bit prominence recording (the default for the Sun) at 4x the exposure puts the disk at 255 and the
        # whole limb zone at 5-45 ADU, so the picture shows banding and no prominences. Full
        # depth for prominences (and the Moon) unless asked otherwise
        bits = int(bits) if bits is not None else (16 if target == "moon" or kind == "prom" else 8)
        if bits not in (8, 16):
            raise ConfigError("bits must be 8 or 16")
        info = self.hub.values(cam, "CCD_INFO")
        mx, my = int(info.get("CCD_MAX_X") or 0), int(info.get("CCD_MAX_Y") or 0)
        st = self.status()
        # the whole 26-megapixel sensor for the Moon is 26 GB per 1000 frames at 3.5 fps; a square round
        # it, like the Sun's, with more to spare (centring puts its lit part in the middle, not its centre)
        if box:
            if target != "sun":
                raise ConfigError("a spot box is for the Sun")
            try:
                roi = box_frame(float(box["x"]), float(box["y"]), int(box.get("size", 384)), mx, my)
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigError(f"a spot box needs x, y (sensor pixels) and a size: {exc}") from None
        else:
            roi = sun_frame(st.get("sun_px"), mx, my) if target == "sun" else \
                sun_frame(st.get("moon_px"), mx, my, spare=1.35) if target == "moon" else (0, 0, mx, my)
        need = frames * roi[2] * roi[3] * (bits // 8) + SER_HEADER
        free = shutil.disk_usage(self._card()).free
        # a nearly full data drive must not skip recordings while the Pi's card has room. A recording the drive has no room for goes to the card
        # (keeping the room an update needs there); only when neither has room is it refused
        to_card = False
        if need + SPARE_BYTES > free:
            card = self._card_free()
            if card is not None and need + UPDATE_BYTES <= card:
                to_card, free = True, card
            else:
                raise ConfigError(f"{frames} frames of {roi[2]}x{roi[3]} need {need / 1e9:.1f} GB; the drive has "
                                  f"{free / 1e9:.1f} GB free (2 GB must stay free)"
                                  + (f" and the Pi's card {card / 1e9:.1f} GB" if card is not None else "")
                                  + ": record fewer frames, or move old days off the drive")
        if not self._rec_lock.acquire(blocking=False):
            raise DeviceError("a recording is already running")
        self.rec = Recording("recording", target, frames, exposure_ms, started=self.clock(), frame=f"{roi[2]}x{roi[3]}")
        self._to_card = to_card
        if to_card:
            self.rec.note = (f"the drive is nearly full: recorded on the Pi's card ({free / 1e9:.1f} GB free there); "
                             "move old days off the drive")
        if free - need < UPDATE_BYTES:   # below this the next update is refused
            self.rec.note = (f"leaves {max(0, free - need) / 1e9:.1f} GB free: updates need 8 GB, so delete recordings "
                             "you no longer need")
        self.rec.box = bool(box)
        self.rec.bits = bits
        self.rec.kind = kind or ""
        threading.Thread(target=self._record, args=(cam, target, frames, exposure_ms, gain, roi, bits, kind or ""),
                         name="solar-record",
                         daemon=True).start()
        return self.status()

    def _record(self, cam: str, target: str, frames: int, exposure_ms: float, gain: int | None,
                roi: tuple[int, int, int, int] = (0, 0, 0, 0), bits: int = 8, kind: str = "") -> None:
        to = self.cfg.devices.indi.timeout
        saved_frame: dict = {}
        ok = False
        try:
            day = time.strftime("%Y-%m-%d", time.localtime(self.clock()))
            folder = self._rec_dir(target) / day
            folder.mkdir(parents=True, exist_ok=True)
            before = set(folder.glob("*.ser"))
            self._rec_where = (folder, before)

            def setup(c) -> None:
                if c.get(cam, "CCD_STREAM_RECORDER"):
                    c.set(cam, "CCD_STREAM_RECORDER", {"SER": True}, timeout=to)
                fmt = c.get(cam, "CCD_VIDEO_FORMAT")
                want = "ASI_IMG_RAW16" if bits == 16 else "ASI_IMG_RAW8"
                if fmt and want in fmt.values:
                    # 8 bit: the fastest; 16: full depth. Waits for an earlier recording to close
                    set_video_format(c, cam, want, to)
                    # read back; a 16-bit recording that would come out 8-bit fails here, loudly
                    now = c.get(cam, "CCD_VIDEO_FORMAT")
                    if now is not None and now.values.get(want) is not True:
                        on = next((k for k, v in now.values.items() if v is True), "?")
                        raise DeviceError(f"the camera stayed on {on}, not {want}: the recording would not be "
                                          f"{bits}-bit")
                elif bits == 16:
                    self.rec.note = (self.rec.note + "; " if self.rec.note else "") + "the camera has no 16-bit video: 8 bit"
                    self.rec.bits = 8
                if gain is not None and c.get(cam, "CCD_CONTROLS") and "Gain" in c.get(cam, "CCD_CONTROLS").values:
                    c.set(cam, "CCD_CONTROLS", {"Gain": gain}, timeout=to)
                # 3.5 -> 6 fps on the ASI2600MC; 16 bit keeps the full-precision readout (its point)
                fast_readout(c, cam, bits != 16, to)
                was = usb_bandwidth(c, cam, REC_BANDWIDTH, to)   # 6 -> 10.9 fps (measured on the Moon)
                if was is not None and self._bw_saved is None:
                    self._bw_saved = was
                c.set(cam, "STREAMING_EXPOSURE", {"STREAMING_EXPOSURE_VALUE": exposure_ms / 1000.0}, timeout=to)
                fr = c.get(cam, "CCD_STREAM_FRAME")
                if fr is not None and roi[2] and roi[3]:   # only the Sun: fast enough to keep up (see sun_frame)
                    saved_frame.update(fr.values)
                    b = c.get(cam, "CCD_BINNING")
                    if b is not None:
                        # full resolution, and a crop counted in sensor pixels (live video can leave 2x2 binning,
                        # where the driver counts binned pixels, and the crop would run off the frame)
                        saved_frame["_bin"] = dict(b.values)
                        c.set(cam, "CCD_BINNING", {"HOR_BIN": 1, "VER_BIN": 1}, timeout=to)
                    from .camera import full_frame  # noqa: PLC0415
                    full_frame(c, cam, to)   # after the centring's 2x2 stills (see full_frame)
                    # the stream frame is a crop the driver makes in software, after the camera has read
                    # the whole sensor: every recording, a 384 px spot box too, would run at the full sensor's 12 fps. The
                    # camera's own readout area (CCD_FRAME) reads only the box: 34 fps, 125 with fast readout.
                    hw, why = False, ""
                    try:
                        ccd = c.wait_property(cam, "CCD_FRAME", 3.0)
                    except Exception as exc:  # noqa: BLE001 - a camera without one: the crop below
                        ccd, why = None, f"no CCD_FRAME ({exc})"
                    if ccd is not None:
                        saved_frame["_ccd"] = dict(ccd.values)
                        want = {"X": roi[0], "Y": roi[1], "WIDTH": roi[2], "HEIGHT": roi[3]}
                        try:   # waits until the camera reports the box itself (not just "Ok")
                            got = c.set(cam, "CCD_FRAME", want, timeout=to)
                            hw = [int(round(got.values.get(k, -1))) for k in want] == list(roi)
                            why = "" if hw else f"the camera kept {dict(got.values)}"
                        except Exception as exc:  # noqa: BLE001
                            now = c.get(cam, "CCD_FRAME")
                            why = f"{exc} (it reports {dict(now.values) if now else '?'})"
                    log.info("solar recording: %s", f"the camera reads only {roi[2]}x{roi[3]} at {roi[0]},{roi[1]}"
                             if hw else f"a crop of the whole sensor ({why})")
                    if hw:   # the camera reads only the box: the stream takes all of it
                        c.set(cam, "CCD_STREAM_FRAME", {"X": 0, "Y": 0, "WIDTH": roi[2], "HEIGHT": roi[3]},
                              timeout=to, expect=lambda q: True)
                        self.rec.frame, self.rec.roi = f"{roi[2]}x{roi[3]}", list(roi)
                    else:    # the old way: a crop of the whole sensor
                        if "_ccd" in saved_frame:
                            c.set(cam, "CCD_FRAME", saved_frame.pop("_ccd"), timeout=to, expect=lambda q: True)
                        c.set(cam, "CCD_STREAM_FRAME", {"X": roi[0], "Y": roi[1], "WIDTH": roi[2], "HEIGHT": roi[3]},
                              timeout=to, expect=lambda q: True)   # a driver may round the crop: what it took counts
                        got = c.get(cam, "CCD_STREAM_FRAME")
                        if got is not None:
                            self.rec.frame = f"{int(got.values.get('WIDTH', roi[2]))}x{int(got.values.get('HEIGHT', roi[3]))}"
                            self.rec.roi = [int(got.values.get(k, d)) for k, d in zip(("X", "Y", "WIDTH", "HEIGHT"), roi)]
                prefix = "spot" if self.rec.box else kind or target
                c.set(cam, "RECORD_FILE", {"RECORD_FILE_DIR": str(folder), "RECORD_FILE_NAME": f"{prefix}__T_"},
                      timeout=to)
                c.set(cam, "RECORD_OPTIONS", {"RECORD_FRAME_TOTAL": frames}, timeout=to)
                c.send(cam, "RECORD_STREAM", {"RECORD_FRAME_ON": True})

            self.hub.call(setup, timeout=9 * to + 5)   # the camera's readout area: more calls
            # 1000 frames at a real 6 fps take longer than a limit made for 20 fps, and cutting a recording short
            # can hang the driver: allow for REC_MIN_FPS
            limit = self.clock() + 60.0 + frames * max(exposure_ms / 1000.0 + 0.05, 1.0 / REC_MIN_FPS) * 1.5
            # c.send marked RECORD_STREAM Busy: it is done once the driver says off (and not Busy) again, but only
            # once it was seen recording (Busy, or the file growing). The driver's old "off" can come back
            # just after the start; the recording would be taken as over at 0 frames, and the camera put back to 16
            # bits while it was still recording ("Cannot change format while streaming/recording")
            started, t_sent, sizes = False, self.clock(), []

            def size() -> int:
                return sum(p.stat().st_size for p in set(folder.glob("*.ser")) - before)
            while self.clock() < limit:
                time.sleep(0.5)
                st = self.hub.prop(cam, "RECORD_STREAM")
                fps = self.hub.values(cam, "FPS").get("AVG_FPS")
                if isinstance(fps, (int, float)) and fps > 0:
                    self.rec.fps = round(float(fps), 1)
                if st is None:
                    raise DeviceError(f"{cam} went away during the recording")
                if st.state == "Alert":
                    raise DeviceError(f"{cam} reported a recording error")
                if st is not None and st.state == "Busy":
                    started = True
                sizes = (sizes + [size()])[-5:]   # the file, every 0.5 s
                if sizes[-1] > SER_HEADER:
                    started = True
                if st.values.get("RECORD_OFF") and st.state != "Busy":
                    # over only once the file has stopped growing too (2 s): the driver's old "off" can come
                    # while the file is already growing, and the recording would be taken as over at 3 frames (a growing file alone proves it started, not that it ended)
                    if started and len(sizes) == 5 and sizes[0] == sizes[-1]:
                        break
                    if not started and self.clock() - t_sent > 15.0:
                        raise DeviceError(f"{cam} did not start recording")
                    continue
                if shutil.disk_usage(folder).free < SPARE_BYTES:   # never fill the card: AstroCave runs from it
                    self.hub.call(lambda c: c.send(cam, "RECORD_STREAM", {"RECORD_OFF": True}), timeout=10)
                    self.rec.note = "stopped early: the card was nearly full"
                    log.warning("solar recording stopped: less than 2 GB left on the card")
            else:   # stop it, and keep what was recorded
                self.hub.call(lambda c: c.send(cam, "RECORD_STREAM", {"RECORD_OFF": True}), timeout=10)
                self.rec.note = "stopped at the time limit: the frames recorded until then are kept"
                log.warning("solar recording: stopped at the time limit")
                for _ in range(20):   # the driver closes the file before it is counted
                    st = self.hub.prop(cam, "RECORD_STREAM")
                    if st is None or st.state != "Busy":
                        break
                    time.sleep(0.5)
            if self.hub.values(cam, "CCD_VIDEO_STREAM").get("STREAM_ON"):
                self.hub.call(lambda c: c.send(cam, "CCD_VIDEO_STREAM", {"STREAM_OFF": True}), timeout=10)
            new = sorted(set(folder.glob("*.ser")) - before, key=lambda p: p.stat().st_mtime)
            self.rec.file = str(new[-1]) if new else ""
            orient = self.orientation() if self.orientation and new else None
            if new and (orient or self.rec.roi):
                # the frames stay as the camera saw them; this says how to turn them solar north up.
                # and where on the sensor they are ("roi": x, y, w, h), so a spot box can be placed
                try:
                    new[-1].with_name(new[-1].name + ".orientation.json").write_text(
                        json.dumps({**(orient or {}), "roi": self.rec.roi or list(roi), "box": self.rec.box,
                                    "utc": _utc()}, indent=1) + "\n")
                except OSError as exc:
                    log.info("solar recording: orientation not kept: %s", exc)
            if new:   # what is really in the file (a recording stopped early holds fewer than asked)
                size = new[-1].stat().st_size
                w, h = (int(v) for v in self.rec.frame.split("x")) if "x" in self.rec.frame else (0, 0)
                self.rec.size_mb = round(size / 1e6, 1)
                self.rec.written = max(0, int((size - SER_HEADER) // (w * h))) if w and h else 0
                fix_ser_count(new[-1], self.rec.written)
                try:   # (file audit) the SER's names, and a sidecar with what SER cannot hold
                    from . import fileaudit  # noqa: PLC0415
                    known = self.audit_known(cam, self.rec) if self.audit_known else {"_why": {}}
                    res = fileaudit.finish_ser(new[-1], known)
                    if self.on_file is not None:   # the day record
                        self.on_file(new[-1], self.rec, res)
                    if res["faults"]:
                        log.warning("file audit: %s: %s", new[-1].name,
                                    "; ".join(f"{k}: {v}" for k, v in res["faults"].items()))
                except Exception:  # noqa: BLE001 - a recording is never lost over its audit
                    log.exception("file audit (SER)")
            ok = True   # "done" only once the camera is put back (finally): a video started then sees it as it was
            log.info("recorded %d of %d frames (%s) of the %s at %.2f ms, %.1f fps: %s (%.0f MB)", self.rec.written,
                     frames, self.rec.frame, target, exposure_ms, self.rec.fps or 0, self.rec.file or "?",
                     self.rec.size_mb)
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.rec.state, self.rec.error = "failed", str(exc)
            log.error("solar recording failed: %s", exc)
            try:
                self.hub.call(lambda c: c.send(cam, "RECORD_STREAM", {"RECORD_OFF": True}), timeout=10)
            except Exception:  # noqa: BLE001
                pass
        finally:
            self._settings_back(cam, to)
            if saved_frame:
                def restore(c) -> None:
                    if "_ccd" in saved_frame:   # the camera's readout area back first (still frames use it)
                        c.set(cam, "CCD_FRAME", saved_frame["_ccd"], timeout=to, expect=lambda q: True)
                    if "_bin" in saved_frame:
                        c.set(cam, "CCD_BINNING", saved_frame["_bin"], timeout=to, expect=lambda q: True)
                    c.set(cam, "CCD_STREAM_FRAME", {k: saved_frame[k] for k in ("X", "Y", "WIDTH", "HEIGHT")
                                                    if k in saved_frame}, timeout=to, expect=lambda q: True)
                try:
                    self.hub.call(restore, timeout=2 * to + 5)
                except Exception:  # noqa: BLE001 - the next stream sets its own frame
                    pass
            if ok:
                self.rec.state = "done"
            self.rec.finished = self.clock()
            self._rec_lock.release()

    def growing_file(self) -> Path | None:
        """The SER file the running recording is writing (the newest new one in its folder), else None. Only looks at
        the folder: nothing is asked of the camera (the Sun / Moon view)."""
        where = self._rec_where
        if self.rec.state != "recording" or where is None:
            return None
        folder, before = where
        try:
            new = [p for p in folder.glob("*.ser") if p not in before]
            return max(new, key=lambda q: q.stat().st_mtime) if new else None
        except OSError:
            return None

    def _settings_back(self, cam: str, to: float) -> None:
        """Still frames want the full-precision readout and 16 bits back, once the driver has let go of the recording
        (asked while it is still closing the file, it refuses, "Cannot change format while streaming/
        recording", and the camera stays at 8 bits). Every still frame asks again anyway (Camera.configure)."""
        end = self.clock() + 15.0
        while self.clock() < end:
            st = self.hub.prop(cam, "RECORD_STREAM")
            if not self.hub.values(cam, "CCD_VIDEO_STREAM").get("STREAM_ON") and (st is None or st.state != "Busy"):
                break
            time.sleep(0.5)
        for attempt in range(3):
            try:
                bw = self._bw_saved
                self.hub.call(lambda c: (fast_readout(c, cam, False, to), full_depth(c, cam, to),
                                         usb_bandwidth(c, cam, bw, to)), timeout=3 * to + 5 + FORMAT_SETTLE_S)
                self._bw_saved = None   # back as it was: guiding's camera shares the USB hub
                if self.hub.values(cam, "CCD_VIDEO_FORMAT").get("ASI_IMG_RAW16") is not False:
                    return
            except Exception as exc:  # noqa: BLE001 - tried again, and every still frame asks too
                log.info("solar recording: putting the camera back (try %d): %s", attempt + 1, exc)
            time.sleep(2.0)
        log.warning("solar recording: the camera is still in 8 bits; the next still frame asks for 16 again")

    def spot_box(self, size: int = 384) -> dict:
        """Where a spot box goes: the darkest spot on the newest whole-disk Sun recording (its sharpest of 30 frames),
        in sensor pixels from where that recording sat on the sensor."""
        from .sunreport import clear_frames, luminance, read_ser, sharpness  # noqa: PLC0415
        base = self.dir.parent
        sers = sorted((f for r in ("Sun", "solar") if (base / r).exists() for f in (base / r).glob("*/sun_*.ser")),
                      key=lambda q: q.stat().st_mtime, reverse=True)
        if not sers:
            raise ConfigError("no whole-disk Sun recording yet: record the Sun first, then the spot box")
        ser = sers[0]
        data, color, _d, _t = read_ser(ser)
        n = data.shape[0]
        frames = [luminance(data[i], color) for i in clear_frames(data, range(0, n, max(1, n // 30)))]
        # in the sharpest frame alone seeing can blur the spot, while the next sharpest frames all find it at
        # the same place. The SPOT_TRIES sharpest frames are
        # searched; the spot is the hit nearest the hits' median position (one stray dark blotch never wins)
        ranked = sorted(frames, key=sharpness, reverse=True)[:SPOT_TRIES]
        hits = [h for h in (darkest_spot(f) for f in ranked) if h]
        if not hits:
            raise ConfigError(f"no spot found on {ser.name}: is the Sun clear and the disk in the frame?")
        mx, my = float(np.median([h[0] for h in hits])), float(np.median([h[1] for h in hits]))
        x, y, dark = min(hits, key=lambda h: (h[0] - mx) ** 2 + (h[1] - my) ** 2)
        side = json.loads(ser.with_name(ser.name + ".orientation.json").read_text()).get("roi") \
            if ser.with_name(ser.name + ".orientation.json").is_file() else None
        if not side:   # an older recording without its "roi": the disk square sat in the middle of the sensor
            info = self.hub.values(self.camera(), "CCD_INFO")
            mx, my = int(info.get("CCD_MAX_X") or 0), int(info.get("CCD_MAX_Y") or 0)
            h, w = ranked[0].shape
            side = [(mx - w) // 2 // 2 * 2, (my - h) // 2 // 2 * 2, w, h]
        return {"x": round(side[0] + x), "y": round(side[1] + y), "size": int(size), "darkness": round(dark, 3),
                "from": f"{ser.parent.parent.name}/{ser.parent.name}/{ser.name}"}

    def folder_for(self, target: str) -> Path:
        """The Sun's recordings in Sun/, the Moon's in Moon/, anything else in Other recordings/."""
        return self.dir.parent / BODY_FOLDERS.get(target, OTHER_FOLDER)

    def _rec_dir(self, target: str = "other") -> Path:
        """Where recordings go: the body's folder, or, while the drive it links to is not mounted, a folder on the
        Pi's own card (if the USB stick drops off, the link would land in an empty root-owned folder)."""
        from .storage import missing_drive  # noqa: PLC0415
        where = self.folder_for(target)
        if getattr(self, "_to_card", False):   # the drive is full (record() chose the card and wrote the note)
            log.warning("solar recording: the drive is nearly full: recording to %s", self.card_dir)
            return self.card_dir
        gone = missing_drive(where)
        if gone:
            self.rec.note = f"the drive for the {where.name} folder ({gone}) is not mounted: recorded on the Pi's card"
            log.warning("solar recording: %s is not mounted: recording to %s", gone, self.card_dir)
            return self.card_dir
        return where

    @property
    def card_dir(self) -> Path:
        return self.dir.parent / "solar-card"

    def _card_free(self) -> int | None:
        """Free bytes on the Pi's own card when the recordings' drive is another one (None: the same, or unknown)."""
        try:
            card = self.dir.parent
            if card.stat().st_dev == self._card().resolve().stat().st_dev:
                return None
            return shutil.disk_usage(card).free
        except OSError:
            return None

    def _card(self) -> Path:
        """The nearest existing folder on the card the recordings go to (their folder may not exist yet)."""
        where = self.dir
        while not where.exists() and where != where.parent:
            where = where.parent
        return where

    def recordings(self) -> list[dict]:
        """The solar recordings on the card, newest first."""
        out = []
        base = self.dir.parent
        from . import squeeze  # noqa: PLC0415 - recordings kept compressed are listed by their own names
        found = [f for r in REC_ROOTS if (base / r).exists() for f in squeeze.originals(base / r, "*/*.ser")]
        for f in sorted(found, key=lambda q: squeeze.stat(q).st_mtime, reverse=True):
            st = squeeze.stat(f)
            out.append({"name": f"{f.parent.parent.name}/{f.parent.name}/{f.name}",
                        "size_mb": round(squeeze.original_size(f) / 1e6, 1), "packed": not f.is_file(),
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                        "on_card": f.is_relative_to(self.card_dir),
                        "sharpened": f.with_name(f.stem + "_sharp.png").is_file()})
        return out

    def delete_recording(self, name: str) -> list[dict]:
        """Delete one recording (``Sun/day/file.ser`` as listed; an older page's ``day/file.ser``): only a .ser file
        in a recordings folder."""
        base = self.dir.parent
        roots = [(base / r).resolve() for r in REC_ROOTS]
        tries = [base / name] + [base / r / name for r in REC_ROOTS]
        from . import squeeze  # noqa: PLC0415 - a recording kept compressed (.ser.zst) deletes too
        f = next((q.resolve() for q in tries if q.is_file()), None)
        packed = None if f is not None else next((squeeze.packed_of(q) for q in tries if squeeze.packed_of(q)), None)
        if f is None and packed is not None:
            f = Path(packed).resolve().with_name(squeeze.original_name(Path(packed).name))
        f = f or (base / name).resolve()
        if f.suffix != ".ser" or f.parent.parent not in roots or not (f.is_file() or packed is not None):
            raise ConfigError("no such recording")
        if self.rec.state == "recording" and self.rec.file and Path(self.rec.file).resolve() == f:
            raise DeviceError("that recording is still being written")
        if packed is not None:
            Path(packed).unlink()   # its audit sidecar stays, as for a plain recording
            try:
                squeeze.append(f.parent, {"ev": "delete", "name": f.name, "by": "the page (delete recording)"})
            except OSError:
                pass
        else:
            f.unlink()
        for extra in [f.with_name(f.name + ".orientation.json")] + [f.with_name(f.stem + x) for x in
                                                                    ("_stack.tif", "_sharp.tif", "_sharp.png")]:
            extra.unlink(missing_ok=True)   # its sharpened pictures go with it
        log.info("deleted the solar recording %s", name)
        return self.recordings()

    # -------------------------------------------------------------- status
    def status(self) -> dict:
        sc = self.scfg
        cam = self.camera()
        _, model = self._mount()
        active = self.active()
        scale = None
        if sc.focal_mm and cam:
            px = self.hub.values(cam, "CCD_INFO").get("CCD_PIXEL_SIZE")
            if isinstance(px, (int, float)) and px > 0:
                scale = round(206.265 * px / sc.focal_mm, 2)
        try:
            bodies = self.bodies()
        except Exception as exc:  # noqa: BLE001 - the panel still shows the rest
            log.warning("solar: %s", exc)
            bodies = {}
        return {"enabled": sc.enabled, "telescope": sc.telescope, "focal_mm": sc.focal_mm or None,
                "camera": cam, "mount_model": model, "problems": self.problems(), "active": active,
                "confirm_text": CONFIRM_TEXT, "confirmed_left_s": round(self.confirmed_until - self.clock()) if active else 0,
                "sun_avoid_deg": self.cfg.mount.sun_avoid_deg, "track_mode": self.track_mode(),
                "pixel_scale": scale,
                "sun_px": round(SUN_DIAMETER_ARCMIN * 60 / scale) if scale else None,
                "moon_px": round(moon_diameter_arcmin(astro.now()) * 60 / scale) if scale else None,
                "bodies": bodies, "defaults": {"frames": sc.frames, "exposure_ms": sc.exposure_ms, "gain": sc.gain},
                "recording": asdict(self.rec), "recordings": self.recordings()[:20],
                "free_gb": round(shutil.disk_usage(self._card()).free / 1e9, 1)}
