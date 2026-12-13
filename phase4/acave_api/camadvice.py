"""Best camera settings, measured: gain against the sensor's modes, offset against black clipping, and exposure
against the camera's own read noise, so nobody has to guess.

* **Gain**: CMOS sensors switch to a low-read-noise mode (HCG) at one gain; just below it a camera has the high
  read noise of the low mode and part of its dynamic range gone. :data:`SENSORS` holds the switch points that the
  makers publish (manuals and product pages; ZWO's ASI2600 / 533 / 6200 at 100, 2400 at 140, 294MC at 120, 585 at
  200 on the current page, 252 on an older one). A camera not in the table gets no gain advice, never a guessed
  number.
* **Read noise and offset** are measured, not looked up: two of the shortest frames at the camera's present gain,
  offset and binning, differenced (fixed pattern cancels), give the read noise in the camera's own ADU; pixels at
  0 show a black level clipped by too low an offset. When it clips, frames at two higher offsets measure how far
  one offset step lifts the black level, and the offset that puts it 8 read-noise widths clear of 0 is suggested
  (for example, an ASI2600MC Pro at offset 1 had 0.014 % of a frame's pixels at 0).
* **Exposure**: a light frame's background noise holds sky (and dark current) shot noise plus read noise. When
  the sky's variance is 10× the read noise's (both in ADU², so no electrons-per-ADU figure is needed) read noise
  adds under 5 % to the noise: longer subs gain nothing for noise, shorter ones start to lose. From one frame the
  exposure that reaches it is ``t × 10 σr² / (σ² − σr²)``.

Statistics use one colour plane of a colour sensor (green) and the median of 64-pixel tiles, so stars, gradients
and hot pixels barely move them. Frames are taken only while the camera is free; nothing is kept.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from acave_devices.errors import ConfigError, DeviceError

from . import fits
from .files import write_atomic

log = logging.getLogger(__name__)

BIAS_S = 0.001  # the shortest frame every camera here takes (ZWO: 32 µs)
TILE = 64
SKY_LIMITED = 10.0  # sky variance / read-noise variance: read noise then adds < 5 % to the noise
CLIP_FRACTION = 1e-5  # more pixels than this at 0: the black level clips
CLEAR_SIGMA = 8.0  # suggested black level: this many read-noise widths above 0
HIGH_PEDESTAL = 0.05  # a black level above 5 % of the range only wastes headroom
SATURATED = 0.98  # of the container's full range


@dataclass(frozen=True)
class Sensor:
    pattern: str  # matched against the INDI device name
    hcg: int | None  # gain where the low-read-noise mode starts
    unity: int | None  # about 1 e-/ADU (a reference, not an optimum)
    note: str
    source: str


SENSORS = (
    Sensor(r"ASI2600M[CM]", 100, None, "", "ZWO ASI2600 manual: HCG from gain 100"),
    Sensor(r"ASI533M[CM]", 100, None, "", "ZWO ASI533 manual: HCG from gain 100"),
    Sensor(r"ASI6200M[CM]", 100, None, "", "ZWO ASI6200 manual: HCG from gain 100"),
    Sensor(r"ASI2400MC", 140, None, "", "ZWO ASI2400 manual: HCG from gain 140"),
    Sensor(r"ASI294MC", 120, None, "", "ZWO ASI294 manual: HCG from gain 120"),
    Sensor(r"ASI585M[CM]", 200, None, "an older ZWO page said 252: measure both if in doubt",
           "ZWO ASI585 product page: HCG from gain 200"),
    Sensor(r"ASI183M[CM]", None, 111, "no separate low-noise mode", "ZWO support: unity gain about 111"),
    Sensor(r"ASI1600M[CM]", None, 139, "no separate low-noise mode", "ZWO: unity gain 139"),
)


def sensor_for(device: str) -> Sensor | None:
    for s in SENSORS:
        if re.search(s.pattern, device or "", re.I):
            return s
    return None


def gain_advice(device: str, gain: float | None) -> dict:
    """What the sensor table says about ``gain`` (an empty verdict when the sensor is not in it)."""
    s = sensor_for(device)
    out: dict = {"known": s is not None, "hcg": s.hcg if s else None, "unity": s.unity if s else None,
                 "note": s.note if s else "", "source": s.source if s else "", "verdict": "", "level": "",
                 "suggest": []}
    if s is None:
        out["verdict"] = "no published sensor modes for this camera: the noise measurement below still works"
        return out
    if s.hcg is not None:
        h = s.hcg
        out["suggest"] = [{"gain": h, "why": "low-noise mode (HCG): lowest read noise; faint targets, narrowband"},
                          {"gain": 0, "why": "most dynamic range: bright targets, star colour"}]
        if gain is None:
            return out
        g = float(gain)
        if h <= g <= 2 * h:
            out["verdict"], out["level"] = f"gain {g:g}: in the low-noise mode (from {h})", "ok"
        elif g <= 0.25 * h:
            out["verdict"], out["level"] = f"gain {g:g}: low-gain mode, most dynamic range", "ok"
        elif g < h:
            out["verdict"] = (f"gain {g:g} is just below the switch at {h}: the low mode's read noise with part of "
                              f"its dynamic range gone. Use {h} (low noise) or 0 (dynamic range)")
            out["level"] = "warn"
        else:
            out["verdict"] = (f"gain {g:g}: far above the switch at {h}; brighter previews, little less noise, "
                              f"much less dynamic range. {h} is usually better for deep sky")
            out["level"] = "warn"
    else:
        u = s.unity
        out["suggest"] = [{"gain": u, "why": "unity gain: about 1 electron per step"},
                          {"gain": 0, "why": "most dynamic range: bright targets"}]
        if gain is not None:
            out["verdict"] = f"gain {float(gain):g}; unity is about {u} ({s.note})"
            out["level"] = "ok"
    return out


# ----------------------------------------------------------------- statistics
def green_plane(img: np.ndarray, bayer: str | None) -> np.ndarray:
    """One colour plane (a green one) of a colour frame; a mono frame as it is."""
    b = (bayer or "").upper()
    if b in ("RGGB", "BGGR"):
        return img[0::2, 1::2]
    if b in ("GRBG", "GBRG"):
        return img[0::2, 0::2]
    return img


def _tiles(plane: np.ndarray) -> np.ndarray:
    h, w = (plane.shape[0] // TILE) * TILE, (plane.shape[1] // TILE) * TILE
    if h == 0 or w == 0:
        raise ValueError("frame too small to measure")
    t = plane[:h, :w].astype(np.float32).reshape(h // TILE, TILE, w // TILE, TILE).swapaxes(1, 2)
    return t.reshape(-1, TILE * TILE)


def level_and_noise(plane: np.ndarray) -> tuple[float, float]:
    """Typical level and noise (robust σ) over tiles: median of the tile medians and of the tile MAD·1.4826."""
    t = _tiles(plane)
    med = np.median(t, axis=1)
    mad = np.median(np.abs(t - med[:, None]), axis=1) * 1.4826
    return float(np.median(med)), float(np.median(mad))


def read_noise(a: np.ndarray, b: np.ndarray) -> float:
    """Read noise (ADU) from two frames taken the same way: the difference's noise / √2."""
    d = a.astype(np.float32) - b.astype(np.float32)
    return level_and_noise(d)[1] / np.sqrt(2.0)


def clipped(img: np.ndarray) -> float:
    return float(np.count_nonzero(img == 0)) / img.size


def full_range(img: np.ndarray) -> float:
    return 255.0 if img.dtype == np.uint8 else 65535.0


def suggest_offset(points: list[tuple[float, float]], sigma: float) -> int | None:
    """Offset that lifts the black level CLEAR_SIGMA read-noise widths above 0, from (offset, level) points
    measured above clipping (a straight line through them)."""
    pts = sorted(set(points))
    if len(pts) < 2 or pts[-1][0] == pts[0][0]:
        return None
    (o1, l1), (o2, l2) = pts[0], pts[-1]
    step = (l2 - l1) / (o2 - o1)
    if step <= 0:
        return None
    want = CLEAR_SIGMA * sigma
    return max(0, int(np.ceil(o1 + (want - l1) / step)))


def with_margin(minimum: int | None) -> int | None:
    """A few offset steps above the measured minimum (the black level moves a little with temperature), rounded
    up to a multiple of 5: 4 -> 10. Each step costs a few ADU of a 65535 range."""
    if minimum is None:
        return None
    return int(np.ceil((minimum + 5) / 5.0) * 5)


def exposure_check(img: np.ndarray, bayer: str | None, seconds: float, rn: float | None, pedestal: float | None) -> dict:
    """How a light frame's background compares with the read noise (``rn``, ADU, same gain/offset/binning)."""
    plane = green_plane(img, bayer)
    level, sigma = level_and_noise(plane)
    top = full_range(img)
    out = {"background_adu": round(level, 1), "noise_adu": round(sigma, 2),
           "saturated_pct": round(100.0 * float(np.count_nonzero(img >= SATURATED * top)) / img.size, 4),
           "black_clipped_pct": round(100.0 * clipped(img), 4), "seconds": seconds,
           "sky_ratio": None, "sky_limited_s": None, "verdict": "", "level": ""}
    if out["black_clipped_pct"] > 100 * CLIP_FRACTION:
        out["verdict"], out["level"] = "black level clips (pixels at 0): raise the offset", "bad"
        return out
    if rn is None:
        out["verdict"] = "measure the read noise at this gain, offset and binning to judge the exposure"
        return out
    sky_var = sigma * sigma - rn * rn
    if sky_var <= 0.05 * rn * rn:
        out["verdict"], out["level"] = "no sky signal above the read noise: exposures are far too short", "warn"
        out["sky_ratio"] = round(max(sky_var, 0.0) / (rn * rn), 2)
        return out
    ratio = sky_var / (rn * rn)
    t_sky = seconds * SKY_LIMITED / ratio
    out["sky_ratio"], out["sky_limited_s"] = round(ratio, 1), round(t_sky, 1)
    if pedestal is not None:
        out["sky_adu"] = round(level - pedestal, 1)
    if ratio >= SKY_LIMITED:
        out["verdict"] = (f"sky-limited: the sky's noise is {np.sqrt(ratio):.1f}× the read noise. From about "
                          f"{t_sky:.0f} s up, longer subs add nothing for noise (fewer, longer subs only risk more "
                          f"lost to wind, planes and guiding)")
        out["level"] = "ok"
    else:
        out["verdict"] = (f"read-noise limited: about {t_sky:.0f} s subs would make the read noise negligible "
                          f"(or use the low-noise gain)")
        out["level"] = "warn"
    if out["saturated_pct"] > 0.05:
        out["verdict"] += f"; {out['saturated_pct']:g} % of pixels saturated: mind the brightest stars"
    return out


# ----------------------------------------------------------------- service
class CameraAdvisor:
    """Measures the main camera and keeps the results per camera, gain, offset and binning
    (``camera-noise.json``)."""

    def __init__(self, camera, state_dir: Path, clock: Callable[[], float] = time.time) -> None:
        self.camera, self.clock = camera, clock
        self.file = Path(state_dir) / "camera-noise.json"
        self.noise: dict[str, dict] = {}
        try:
            self.noise = {k: v for k, v in json.loads(self.file.read_text()).items() if isinstance(v, dict)}
        except (OSError, ValueError, AttributeError):
            pass
        self.run: dict = {"state": "idle", "step": "", "error": ""}
        self.last_check: dict | None = None
        self._lock = threading.Lock()

    @staticmethod
    def key(dev: str, gain, offset, binning) -> str:
        def f(v) -> str:
            return "-" if v is None else f"{float(v):g}"
        return f"{dev}|g{f(gain)}|o{f(offset)}|b{f(binning)}"

    def record(self, dev: str, gain, offset, binning) -> dict | None:
        return self.noise.get(self.key(dev, gain, offset, binning))

    # -- measuring ---------------------------------------------------------
    def measure(self, wait: bool = False) -> dict:
        """Read noise, black level and (when it clips) a suggested offset, at the present settings."""
        if self.run["state"] == "running":
            raise DeviceError("already measuring")
        st = self.camera.status()
        if not st.get("device") or not st.get("connected"):
            raise DeviceError("no main camera connected")
        self.run = {"state": "running", "step": "starting", "error": "", "started": self.clock()}
        th = threading.Thread(target=self._measure, name="camadvice", daemon=True)
        th.start()
        if wait:
            th.join()
        return self.status()

    def _shot(self, dev: str, offset: float | None) -> tuple[np.ndarray, dict]:
        from .camera import Capture, _utc  # the camera module imports nothing from here
        cam = self.camera
        cam.configure(dev, "bias", None, None if offset is None else int(offset), None)
        cap = Capture(f"noise{int(self.clock() * 1000) % 100000}", "exposing", "bias", BIAS_S, "none", "", _utc())
        cam.capture = cap
        cam.frame(dev, cap, 1, keep=True)
        cap.state, cap.finished_utc = "done", _utc()
        p = Path(cap.path)
        try:
            h, img = fits.read_image(p)
        finally:
            p.unlink(missing_ok=True)
            cap.path, cap.note = "", "noise measurement (not kept)"
        return img, h

    def _measure(self) -> None:
        run = self.run
        try:
            with self.camera.exclusive(timeout=10.0) as dev:
                st = self.camera.status()
                gain, offset, binning = st.get("gain"), st.get("offset"), st.get("binning")
                bayer = (st.get("sensor") or {}).get("bayer")
                try:
                    run["step"] = "two shortest frames at the present settings"
                    a, _ = self._shot(dev, None)
                    b, _ = self._shot(dev, None)
                    pa, pb = green_plane(a, bayer), green_plane(b, bayer)
                    rn = read_noise(pa, pb)
                    level = level_and_noise(pa)[0]
                    clip = clipped(a)
                    rec = {"camera": dev, "gain": gain, "offset": offset, "binning": binning,
                           "read_noise_adu": round(rn, 2), "black_level_adu": round(level, 1),
                           "black_clipped_pct": round(100 * clip, 4), "range_adu": full_range(a),
                           "temp_c": st.get("temperature_c"), "measured": self.clock(), "suggest_offset": None,
                           "recommend_offset": offset,
                           "verdict": "", "level": "ok"}
                    del a, b
                    if clip > CLIP_FRACTION and isinstance(offset, (int, float)):
                        pts: list[tuple[float, float]] = []
                        sig = rn
                        for step in (15, 30):
                            o = float(offset) + step
                            run["step"] = f"black clips at offset {offset:g}: trying offset {o:g}"
                            c1, _ = self._shot(dev, o)
                            got = self.camera.status().get("offset")  # what the driver really took
                            if clipped(c1) <= CLIP_FRACTION and isinstance(got, (int, float)):
                                pts.append((float(got), level_and_noise(green_plane(c1, bayer))[0]))
                            if step == 30:
                                c2, _ = self._shot(dev, o)
                                sig = read_noise(green_plane(c1, bayer), green_plane(c2, bayer))
                                del c2
                            del c1
                        rec["suggest_offset"] = suggest_offset(pts, sig)
                        rec["recommend_offset"] = with_margin(rec["suggest_offset"])
                        rec["read_noise_adu"] = round(sig, 2)  # a clipped frame understates it
                        rec["verdict"] = (f"black level clips at offset {offset:g} ({100 * clip:.3g} % of pixels "
                                          f"at 0): "
                                          + (f"offset {rec['suggest_offset']} clears it" if rec["suggest_offset"]
                                             is not None else "raise the offset and measure again"))
                        rec["level"] = "bad"
                    elif level > HIGH_PEDESTAL * rec["range_adu"]:
                        rec["verdict"] = (f"black level {level:.0f} ADU: higher than it needs to be "
                                          f"(about {CLEAR_SIGMA:g}× the read noise, {CLEAR_SIGMA * rn:.0f} ADU, is enough)")
                        rec["level"] = "warn"
                    else:
                        rec["verdict"] = f"black level {level:.0f} ADU, nothing at 0: offset {offset:g} is fine"
                finally:
                    run["step"] = "putting the settings back"
                    self.camera.configure(dev, "light", None, None if offset is None else int(offset), None)
            with self._lock:
                self.noise[self.key(dev, gain, offset, binning)] = rec
                write_atomic(self.file, json.dumps(self.noise, indent=1) + "\n")
            run.update(state="done", step="", result=rec)
            log.info("camera noise %s: read noise %.2f ADU, black %.0f ADU, clipped %.4f %%", dev, rec["read_noise_adu"],
                     rec["black_level_adu"], rec["black_clipped_pct"])
        except Exception as exc:  # noqa: BLE001 - reported in the status
            run.update(state="failed", error=str(exc), step="")
            log.warning("camera noise measurement: %s", exc)

    # -- checking a light frame ------------------------------------------
    def check(self, path: Path) -> dict:
        h, img = fits.read_image(path)
        dev = str(h.get("INSTRUME") or "")
        gain, offset, binning = h.get("GAIN"), h.get("OFFSET"), h.get("XBINNING") or 1
        rec = self.record(dev, gain, offset, binning)
        seconds = float(h.get("EXPTIME") or h.get("EXPOSURE") or 0)
        out = exposure_check(img, h.get("BAYERPAT") if isinstance(h.get("BAYERPAT"), str) else None, seconds,
                             rec.get("read_noise_adu") if rec else None, rec.get("black_level_adu") if rec else None)
        out.update(file=path.name, camera=dev, gain=gain, offset=offset, binning=binning,
                   filter=str(h.get("FILTER") or "").strip(), checked=self.clock())
        self.last_check = out
        return out

    def check_last(self) -> dict:
        cap = self.camera.capture
        if not cap.path or cap.kind != "light":
            raise ConfigError("no saved light frame yet: take one (Autorun or Preview with saving) first")
        return self.check(self.camera.data_dir / cap.path)

    def after_frame(self, dev: str, cap) -> None:
        """Camera hook: check the first saved light of every run, in the background."""
        if cap.saved != 1 or not cap.path or not self._lock.acquire(blocking=False):
            return
        path = self.camera.data_dir / cap.path

        def go() -> None:
            try:
                self.check(path)
            except Exception as exc:  # noqa: BLE001 - advice only
                log.warning("exposure check of %s: %s", path.name, exc)
            finally:
                self._lock.release()
        threading.Thread(target=go, name="camcheck", daemon=True).start()

    # -- applying ---------------------------------------------------------
    def apply(self, gain: int | None = None, offset: int | None = None) -> dict:
        if gain is None and offset is None:
            raise ConfigError("nothing to set")
        for name, v in (("gain", gain), ("offset", offset)):
            if v is not None and not 0 <= int(v) <= 1000:
                raise ConfigError(f"{name} must be 0-1000")
        with self.camera.exclusive(timeout=5.0) as dev:
            self.camera.configure(dev, "light", gain, offset, None)
        log.info("camera settings: gain %s offset %s", gain, offset)
        return self.status()

    def status(self) -> dict:
        st = self.camera.status()
        dev = st.get("device") or ""
        rec = self.record(dev, st.get("gain"), st.get("offset"), st.get("binning")) if dev else None
        return {"device": dev, "gain": st.get("gain"), "offset": st.get("offset"), "binning": st.get("binning"),
                "gain_advice": gain_advice(dev, st.get("gain")), "noise": rec, "run": dict(self.run),
                "last_check": self.last_check}


# ----------------------------------------------------------------- a person's gain and offset
class CameraSettings:
    """The gain and offset a person chose for each camera (``camera-settings.json``), the recommended values
    beside them, and warnings before a change: a gain just below the sensor's switch, an offset under the measured
    minimum, or darks and bias taken at other settings. The main camera gets its saved settings back whenever it
    (re)connects. The guide camera's are set even while PHD2 has it (telling the user to "set it in PHD2" is no help:
    PHD2 runs with no window anyone can reach), and put back whenever PHD2, connecting the camera, resets them."""

    ROLES = ("main_camera", "guide_camera")

    def __init__(self, cameras: dict, advisor: CameraAdvisor, state_dir: Path,
                 masters: Callable[[], list[dict]] = list, period_s: float = 5.0) -> None:
        self.cameras, self.advisor, self.masters, self.period_s = cameras, advisor, masters, period_s
        self.file = Path(state_dir) / "camera-settings.json"
        self.saved: dict[str, dict] = {}
        try:
            self.saved = {k: v for k, v in json.loads(self.file.read_text()).items() if isinstance(v, dict)}
        except (OSError, ValueError, AttributeError):
            pass
        self._was_connected: dict[str, str] = {}
        self.last_applied: dict[str, str] = {}
        self._masters_cache: list[dict] = []
        self._masters_at = -1e9
        self._stop = threading.Event()

    def start(self) -> CameraSettings:
        threading.Thread(target=self._loop, name="camsettings", daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()

    def _cam(self, role: str):
        if role not in self.ROLES or role not in self.cameras:
            raise ConfigError(f"camera role must be one of {', '.join(r for r in self.ROLES if r in self.cameras)}")
        return self.cameras[role]

    def _measured(self, dev: str, gain) -> dict | None:
        """The newest noise measurement of this camera at this gain (any offset), else at any gain: the black
        level comes from the offset and barely moves with gain."""
        mine = [r for r in self.advisor.noise.values() if r.get("camera") == dev]
        same = [r for r in mine if gain is not None and r.get("gain") is not None and float(r["gain"]) == float(gain)]
        recs = same or mine
        return max(recs, key=lambda r: r.get("measured") or 0) if recs else None

    def recommended(self, role: str, dev: str, gain) -> dict:
        adv = gain_advice(dev, gain)
        rg = adv["hcg"] if adv["hcg"] is not None else adv["unity"]
        m = self._measured(dev, rg if rg is not None else gain)
        ro = None
        if m:
            ro = m.get("recommend_offset") if m.get("recommend_offset") is not None else m.get("offset")
        return {"gain": rg, "gain_why": (adv["suggest"][0]["why"] if adv["suggest"] else
                                         "no published sensor modes for this camera"),
                "offset": ro, "offset_why": ("measured: clears the black level with a few steps' margin" if ro
                                             is not None else "press Measure noise & offset (main camera) to get one")}

    def warnings(self, role: str, dev: str, gain, offset) -> list[str]:
        out = []
        adv = gain_advice(dev, gain)
        if adv["level"] == "warn":
            out.append(adv["verdict"])
        m = self._measured(dev, gain)
        if m and offset is not None and m.get("suggest_offset") is not None and float(offset) < m["suggest_offset"]:
            out.append(f"offset {offset:g} is below the measured minimum {m['suggest_offset']} (measured at gain "
                       f"{float(m.get('gain') or 0):g}): the black level clips, faint signal is lost")
        if role == "main_camera":
            ms = [x for x in self._masters() if x.get("camera") == dev and x.get("kind") in ("dark", "bias")]
            if ms and not any(x.get("gain") == gain and x.get("offset") == offset for x in ms):
                have = sorted({f"gain {x.get('gain'):g} offset {x.get('offset'):g}" for x in ms
                               if x.get("gain") is not None and x.get("offset") is not None})
                out.append("your darks/bias are at " + ", ".join(have) + ": take new ones at these settings "
                           "(they must match the lights)")
        return out

    def _masters(self) -> list[dict]:
        """The calibration masters, read at most every 30 s (the status is polled every second)."""
        now = time.monotonic()
        if now - self._masters_at > 30.0:
            try:
                self._masters_cache = list(self.masters())
            except Exception:  # noqa: BLE001 - only for a warning
                self._masters_cache = []
            self._masters_at = now
        return self._masters_cache

    def set(self, role: str, gain: int | None, offset: int | None, confirm: bool = False) -> dict:
        cam = self._cam(role)
        st = cam.status()
        dev = st.get("device")
        if not dev or not st.get("connected"):
            raise DeviceError(f"no {role.replace('_', ' ')} connected")
        for name, v in (("gain", gain), ("offset", offset)):
            if v is not None and not 0 <= int(v) <= 1000:
                raise ConfigError(f"{name} must be 0-1000")
        g = float(gain) if gain is not None else st.get("gain")
        o = float(offset) if offset is not None else st.get("offset")
        warn = self.warnings(role, dev, g, o)
        if warn and not confirm:
            return {"applied": False, "warnings": warn}
        if getattr(cam, "blocked_by", None) and cam.blocked_by():
            # PHD2 has the camera: the controls only, its exposures untouched (and put back if PHD2 resets them)
            cam.set_controls(dev, None if gain is None else int(gain), None if offset is None else int(offset))
        else:
            with cam.exclusive(timeout=5.0) as d:
                cam.configure(d, "light", None if gain is None else int(gain),
                              None if offset is None else int(offset), None)
        new = cam.status()
        self.saved[dev] = {"gain": new.get("gain"), "offset": new.get("offset")}
        write_atomic(self.file, json.dumps(self.saved, indent=1) + "\n")
        log.info("%s settings: gain %s offset %s (saved)", dev, new.get("gain"), new.get("offset"))
        return {"applied": True, "warnings": warn, **self.status()}

    def step(self) -> None:
        """The main camera came (back): put the person's saved gain and offset back on it."""
        cam = self.cameras.get("main_camera")
        if cam is None:
            return
        st = cam.status()
        dev, conn = st.get("device") or "", bool(st.get("connected"))
        was = self._was_connected.get("main_camera")
        self._was_connected["main_camera"] = dev if conn else ""
        want = self.saved.get(dev)
        if not conn or was == dev or not want:
            return
        if want.get("gain") == st.get("gain") and want.get("offset") == st.get("offset"):
            return
        try:
            with cam.exclusive(timeout=0.0) as d:
                cam.configure(d, "light", None if want.get("gain") is None else int(want["gain"]),
                              None if want.get("offset") is None else int(want["offset"]), None)
            self.last_applied[dev] = time.strftime("%Y-%m-%dT%H:%M:%S")
            log.info("%s connected: saved gain %s offset %s put back", dev, want.get("gain"), want.get("offset"))
        except DeviceError:
            self._was_connected["main_camera"] = ""  # busy: try again next time

    def guide_step(self) -> None:
        """While PHD2 has the guide camera: the person's saved gain and offset back on it if PHD2 reset them (it sets
        its profile's gain when it connects the camera). Not otherwise: a Skyline Scan sets its own."""
        cam = self.cameras.get("guide_camera")
        if cam is None or not (getattr(cam, "blocked_by", None) and cam.blocked_by()):
            return
        st = cam.status()
        dev = st.get("device") or ""
        want = self.saved.get(dev)
        if not st.get("connected") or not want:
            return
        if want.get("gain") == st.get("gain") and want.get("offset") == st.get("offset"):
            return
        cam.set_controls(dev, None if want.get("gain") is None else int(want["gain"]),
                         None if want.get("offset") is None else int(want["offset"]))
        self.last_applied[dev] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log.info("%s: gain %s offset %s put back (PHD2 had reset them)", dev, want.get("gain"), want.get("offset"))

    def _loop(self) -> None:
        while not self._stop.wait(self.period_s):
            try:
                self.step()
                self.guide_step()
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("camera settings")

    def status(self) -> dict:
        out = {}
        for role in self.ROLES:
            cam = self.cameras.get(role)
            if cam is None:
                continue
            st = cam.status()
            dev = st.get("device") or ""
            out[role] = {"device": dev, "connected": bool(st.get("connected")), "gain": st.get("gain"),
                         "offset": st.get("offset"), "saved": self.saved.get(dev),
                         "recommended": self.recommended(role, dev, st.get("gain")) if dev else None,
                         "warnings": self.warnings(role, dev, st.get("gain"), st.get("offset")) if dev else [],
                         "note": ("kept: PHD2 sets its own gain when it connects the camera, and AstroCave puts "
                                  "these back" if role == "guide_camera" else
                                  "kept and put back whenever the camera reconnects")}
        return out
