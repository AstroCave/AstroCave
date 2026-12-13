"""Live video: a camera's own video stream, straight to the page. Nothing is written to disk.

The ordinary live view (Preview → Loop) takes one full exposure after another, and the driver writes each
frame to the card as a FITS file first: a few seconds a frame on a large sensor. A video stream is different:
INDI drivers run the camera continuously (CCD_VIDEO_STREAM, at STREAMING_EXPOSURE) and send each frame, up to
LIMITS_PREVIEW_FPS a second, as a BLOB to the clients that asked for them. AstroCave opens its own connection
for those frames (its main connection never takes images), makes each 8-bit frame a JPEG in memory (a colour
sensor's 2x2 Bayer cells become one colour pixel, which also halves the size) and the page plays them as an
MJPEG stream. The newest frame wins: a slow viewer skips frames rather than falling behind.

It stops on Stop, when nobody has watched for ``idle_s``, or when another part of AstroCave needs the camera
is refused meanwhile (the camera is held, like an exposure). The camera's settings are put back afterwards.
"""

from __future__ import annotations

import binascii
import io
import logging
import re
import socket
import threading
import time
import zlib
from collections.abc import Callable

import numpy as np
from acave_devices.errors import ConfigError, DeviceError
from PIL import Image

from .camera import fast_readout, full_frame  # noqa: F401 - full_frame moved to camera.py
from .preview import histogram

log = logging.getLogger(__name__)


FIELDS = {"centre": 1, "whole": 2, "zoom": 1}   # field -> binning: the centre at full resolution, or all of it binned
#                                               2x2, or a small patch at full resolution (a sunspot)
CENTRE_PX = 1600                     # the centre field's size (sensor pixels, the longer side)
ZOOM_PX = (320, 240)                 # the zoom's size (sensor pixels): a sunspot and its surroundings
ZOOM_SHOW = 2                        # the zoom is shown this many times larger (each colour cell is one pixel)
MAX_WIDTH = 1600                     # JPEGs wider than this are scaled down
ATTR = re.compile(rb'(\w+)="([^"]*)"')


def frame_dims(n: int, w: int, h: int, binning: int, bytes_px: int = 1,
               also: tuple[tuple[int, int], ...] = ()) -> tuple[int, int, int] | None:
    """(width, height, channels) of a raw frame of ``n`` bytes, from the frame asked for (w x h sensor pixels at
    ``binning``); drivers differ in whether the stream frame is counted before or after binning. ``also``: the frame
    the driver says it took (it may have rounded the one asked for)."""
    sizes = [(w // binning, h // binning), (w, h)] + [s for a, b in also for s in ((a, b), (a // binning, b // binning))]
    for ww, hh in sizes:
        for ch in (1, 3):
            if ww * hh * ch * bytes_px == n and ww and hh:
                return ww, hh, ch
    return None


def zoom_frame(mx: int, my: int, at: tuple[float, float] | None) -> tuple[int, int, int, int]:
    """The zoom's frame on the sensor (x, y, width, height): ZOOM_PX around ``at`` (fractions across and down the
    centre field, as the page shows it), inside the sensor, on even pixels (the Bayer pattern's phase) and a width in
    8s (ZWO)."""
    w, h = min(mx, ZOOM_PX[0]) // 8 * 8, min(my, ZOOM_PX[1]) // 2 * 2
    cw, ch = min(mx, CENTRE_PX), min(my, round(CENTRE_PX * 3 / 4))
    fx, fy = at if at else (0.5, 0.5)
    cx = (mx - cw) / 2 + float(fx) * cw
    cy = (my - ch) / 2 + float(fy) * ch
    x = int(min(max(0, cx - w / 2), mx - w)) // 2 * 2
    y = int(min(max(0, cy - h / 2), my - h)) // 2 * 2
    return x, y, w, h


def full_res(raw: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """A one-colour subject (the Sun through its filter) at every sensor pixel of a Bayer frame: each of the 2x2
    phases scaled to the same level, and the dimmest (blue: noisy) filled from its four neighbours. Twice the detail
    of one pixel per colour cell (for a sunspot zoom). Also each phase's level (for a tint)."""
    a = np.asarray(raw, float)
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    phases = [(0, 0), (0, 1), (1, 0), (1, 1)]
    lv = []
    for py, px in phases:
        q = a[py::2, px::2]
        lv.append(max(1.0, float(np.percentile(q, 90))))
    ref = float(np.mean(sorted(lv)[1:]))   # the three brighter phases' level
    out = a.copy()
    for (py, px), m in zip(phases, lv, strict=True):
        out[py::2, px::2] *= ref / m
    dy, dx = phases[int(np.argmin(lv))]
    p = np.pad(out, 1, mode="edge")
    nb = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4.0   # up, down, left, right
    out[dy::2, dx::2] = nb[dy::2, dx::2]
    return np.clip(out, 0, 255), lv


# prominences live: the Prominences view exposes the disk 4x over
# (the watch's prominence factor) and lifts the faint limb on the screen only: a fixed brightening curve on the JPEG
# the page shows (gamma 0.45). The frames and any recording are untouched; nothing is drawn on the picture.
PROM_GAMMA = 0.45
PROM_LUT = (255.0 * (np.arange(256) / 255.0) ** PROM_GAMMA + 0.5).astype(np.uint8)
DISPLAYS = ("", "prom")


def to_jpeg(data: bytes, w: int, h: int, ch: int, cfa: str = "", quality: int = 80, scale: int = 1,
            lut: np.ndarray | None = None) -> bytes:
    """An 8-bit raw frame as a JPEG: colour from a Bayer pattern (each 2x2 cell one pixel), or grey; ``scale``: shown
    this many times larger (a zoom)."""
    a = np.frombuffer(data, dtype=np.uint8)[: w * h * ch]
    if scale > 1 and ch == 1 and len(cfa) == 4 and set(cfa) <= set("RGB"):
        # a zoom: every sensor pixel (full_res), tinted with the subject's own colour
        grey, lv = full_res(a.reshape(h, w))
        at = dict(zip(((0, 0), (0, 1), (1, 0), (1, 1)), lv, strict=True))
        cells = dict(zip(((0, 0), (0, 1), (1, 0), (1, 1)), cfa, strict=True))
        col = {c: np.mean([at[p] for p, cc in cells.items() if cc == c]) for c in "RGB"}
        top = max(col.values())
        img = np.dstack([grey * col[c] / top for c in "RGB"]).clip(0, 255).astype(np.uint8)
        scale = max(1, scale // 2)   # already twice the cells' size
    elif ch == 3:
        img = a.reshape(h, w, 3)
    elif len(cfa) == 4 and set(cfa) <= set("RGB"):
        a = a.reshape(h, w)[: h // 2 * 2, : w // 2 * 2]
        cells = {(0, 0): a[0::2, 0::2], (0, 1): a[0::2, 1::2], (1, 0): a[1::2, 0::2], (1, 1): a[1::2, 1::2]}
        at = dict(zip(((0, 0), (0, 1), (1, 0), (1, 1)), cfa, strict=True))
        r = next(cells[p] for p, c in at.items() if c == "R")
        b = next(cells[p] for p, c in at.items() if c == "B")
        gs = [cells[p].astype(np.uint16) for p, c in at.items() if c == "G"]
        g = (sum(gs) // len(gs)).astype(np.uint8)
        img = np.dstack([r, g, b])
    else:
        img = a.reshape(h, w)
    if lut is not None:
        img = lut[img]
    im = Image.fromarray(img)
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.BICUBIC)
    if im.width > MAX_WIDTH:
        im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality)
    return out.getvalue()


# adaptive exposure: keep the brightest part of the picture (the solar disk, the Moon, a planet) near AUTO_TARGET of
# full scale. A solar video can start at the preview's 2 s; a white-light-filtered Sun wants ~1 ms
AUTO_TARGET = 0.6
AUTO_BAND = (0.42, 0.8)
AUTO_EVERY_S = 0.6  # at most this often, and only after a fresh frame at the new exposure
AUTO_SETTLED = 3  # frames in a row inside the band: settled (a Preview may take its exposure)
AUTO_DAMP = 0.7  # after the first settle: go 70 % of the way (log) each step (otherwise cloud makes it hunt)
AUTO_CLOUD_X = 8.0  # with a cap: never more than this times the last settled exposure (cloud, not a darker target)


def peak_level(data: bytes) -> float:
    """The brightness of the brightest part of an 8-bit frame (99.5th percentile, as a share of full scale): a few hot
    pixels do not count, a small bright disk does."""
    a = np.frombuffer(data, np.uint8)
    if a.size > 400_000:
        a = a[:: a.size // 200_000]
    return float(np.percentile(a, 99.5)) / 255.0


def next_exposure(ms: float, level: float, damp: float = 1.0) -> float:
    """The exposure (ms) that puts ``level`` at AUTO_TARGET: proportional, at most 8x per step; a saturated frame
    (its true level unknown) quarters it. ``damp`` < 1 goes only part of the way (in log terms), so a changing
    light (cloud) is followed without hunting."""
    f = 0.25 if level >= 0.98 else min(8.0, max(0.125, AUTO_TARGET / max(level, 0.01))) ** damp
    return min(2000.0, max(0.03, ms * f))


class BlobReader:
    """Pulls oneBLOB payloads out of an INDI XML stream (everything else is skipped)."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def feed(self, chunk: bytes) -> list[tuple[dict, bytes]]:
        self.buf += chunk
        out = []
        while True:
            i = self.buf.find(b"<oneBLOB")
            if i < 0:
                cut = self.buf.rfind(b"<")   # keep a tag that may be cut in two
                del self.buf[: cut if cut >= 0 else len(self.buf)]
                return out
            j = self.buf.find(b">", i)
            k = self.buf.find(b"</oneBLOB>", j if j >= 0 else i)
            if j < 0 or k < 0:
                del self.buf[:i]
                return out
            attrs = {m.group(1).decode(): m.group(2).decode() for m in ATTR.finditer(self.buf[i:j])}
            try:
                data = binascii.a2b_base64(bytes(self.buf[j + 1:k]))
            except binascii.Error:
                data = b""
            del self.buf[: k + len(b"</oneBLOB>")]
            if data:
                out.append((attrs, data))


class LiveVideo:
    def __init__(self, hub, cfg, cam, connect: Callable[..., socket.socket] = socket.create_connection,
                 clock: Callable[[], float] = time.monotonic, idle_s: float = 15.0) -> None:
        self.hub, self.cfg, self.cam, self.connect, self.clock, self.idle_s = hub, cfg, cam, connect, clock, idle_s
        self.state: dict = {"on": False, "error": "", "frames": 0, "fps": 0.0, "size": "", "exposure_ms": 0.0,
                            "gain": None, "field": "centre", "camera": "", "auto": False, "level": None,
                            "settled": False, "session": 0}
        self.jpeg = b""
        self.seq = 0
        self._new = threading.Condition()
        self._work = threading.Condition()   # a frame for the analysis thread (_analyse)
        self._latest: tuple | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._watched = 0.0
        # raw 8-bit frame, w, h, binning, field, exposure (ms), gain
        self.on_frame: Callable[..., None] | None = None
        self.cap_auto: Callable[[], bool] = lambda: False   # solar mode: auto exposure kept near the last settled one
        self.good_ms: float | None = None   # the last exposure auto exposure settled at
        self.good: tuple[float, str, int | None] | None = None   # ... with its field and gain (a recording's start)
        self.hist: dict | None = None   # the raw histogram of a recent frame, while the page's histogram is open
        self._hist_wanted = self._hist_at = 0.0

    # ------------------------------------------------------------------ control
    def start(self, exposure_ms: float, gain: int | None = None, field: str = "centre", fps: int = 10,
              auto: bool = False, at: tuple[float, float] | None = None, display: str = "") -> dict:
        """``auto``: the exposure follows the picture (AUTO_TARGET), starting from ``exposure_ms``. ``at``: the zoom's
        middle, as fractions (0-1) across and down the centre field (default its middle)."""
        if not 0.03 <= exposure_ms <= 2000:
            raise ConfigError("video exposure must be 0.03-2000 ms")
        if field not in FIELDS:
            raise ConfigError(f"field must be one of {', '.join(FIELDS)}")
        if not 1 <= fps <= 30:
            raise ConfigError("1-30 frames a second")
        if display not in DISPLAYS:
            raise ConfigError('display: "" (as it is) or "prom" (the limb lifted for prominences)')
        if at is not None and not all(0.0 <= float(v) <= 1.0 for v in at):
            raise ConfigError("the zoom's place is a fraction (0-1) across and down the picture")
        if self.state["on"]:
            self.stop(wait=True)
        dev = self.cam.device()
        paused = self.cam.lights_paused() if hasattr(self.cam, "lights_paused") else ""
        if paused:
            raise DeviceError(paused)
        if self.hub.prop(dev, "CCD_VIDEO_STREAM") is None:
            raise DeviceError(f"{dev} has no video stream (CCD_VIDEO_STREAM)")
        why = self.cam.blocked_by() if self.cam.blocked_by else ""
        if why:
            raise DeviceError(why)
        self.cam.stop_live(wait=True)
        if not self.cam._busy.acquire(timeout=3.0):  # noqa: SLF001 - held like an exposure while streaming
            raise DeviceError("the camera is busy (an exposure, autofocus or a recording)")
        self._stop.clear()
        self.jpeg, self._watched = b"", self.clock()
        self.state["session"] = int(self.state.get("session") or 0) + 1   # a new stream: viewers reconnect
        self.state.update({"on": True, "error": "", "frames": 0, "fps": 0.0, "size": "", "camera": dev,
                           "exposure_ms": float(exposure_ms), "gain": gain, "field": field, "auto": bool(auto),
                           "level": None, "settled": False, "display": display,
                           "at": [round(float(v), 4) for v in at] if field == "zoom" and at else None})
        self._thread = threading.Thread(target=self._run, args=(dev, exposure_ms, gain, field, fps, at),
                                        name="live-video", daemon=True)
        self._thread.start()
        return self.status()

    def stop(self, wait: bool = False) -> dict:
        self._stop.set()
        th = self._thread
        if wait and th and th.is_alive():
            th.join(15)
        return self.status()

    def watching(self) -> None:
        self._watched = self.clock()

    def want_histogram(self) -> dict | None:
        """The page's histogram window is open: keep one of a frame a second for the next few seconds."""
        self._hist_wanted = self.clock() + 5.0
        return self.hist if self.state["on"] else None

    def wait_frame(self, after: int, timeout: float = 5.0) -> tuple[int, bytes]:
        with self._new:
            self._new.wait_for(lambda: self.seq != after or not self.state["on"], timeout)
            return self.seq, self.jpeg

    def status(self) -> dict:
        return dict(self.state)

    # ------------------------------------------------------------------ the stream
    def _run(self, dev: str, exposure_ms: float, gain: int | None, field: str, fps: int,
             at: tuple[float, float] | None = None) -> None:
        to = self.cfg.devices.indi.timeout
        binning = FIELDS[field]
        saved: dict[str, dict] = {}
        sock = None
        try:
            info = self.hub.values(dev, "CCD_INFO")
            mx, my = int(info.get("CCD_MAX_X") or 0), int(info.get("CCD_MAX_Y") or 0)
            if field == "centre" and mx and my:
                w = min(mx, CENTRE_PX)
                h = min(my, round(CENTRE_PX * 3 / 4))
                x, y = (mx - w) // 2 // 2 * 2, (my - h) // 2 // 2 * 2   # even: keep the Bayer pattern's phase
            elif field == "zoom" and mx and my:
                x, y, w, h = zoom_frame(mx, my, at)
            else:   # e.g. the ASI2600MC's 6248 px are refused at 2x2; ZWO wants widths in 8s, heights in 2s
                x, y, w, h = 0, 0, mx // (8 * binning) * 8 * binning, my // (2 * binning) * 2 * binning
            cfa = str(self.hub.values(dev, "CCD_CFA").get("CFA_TYPE") or "").upper()

            def setup(c) -> None:
                for name in ("CCD_VIDEO_FORMAT", "CCD_STREAM_ENCODER", "CCD_STREAM_FRAME", "CCD_BINNING",
                             "LIMITS", "STREAMING_EXPOSURE"):
                    p = c.get(dev, name)
                    if p is not None:
                        saved[name] = dict(p.values)
                fmt = (c.get(dev, "CCD_VIDEO_FORMAT").values if c.get(dev, "CCD_VIDEO_FORMAT") else {})
                eight = next((k for k in ("ASI_IMG_RAW8", "ASI_IMG_Y8") if k in fmt), None)
                if eight:
                    c.set(dev, "CCD_VIDEO_FORMAT", {eight: True}, timeout=to)
                if c.get(dev, "CCD_STREAM_ENCODER") and "RAW" in c.get(dev, "CCD_STREAM_ENCODER").values:
                    c.set(dev, "CCD_STREAM_ENCODER", {"RAW": True}, timeout=to)
                if c.get(dev, "CCD_BINNING"):
                    c.set(dev, "CCD_BINNING", {"HOR_BIN": binning, "VER_BIN": binning}, timeout=to)
                full_frame(c, dev, to)
                if w and h and c.get(dev, "CCD_STREAM_FRAME") is not None:
                    try:
                        c.set(dev, "CCD_STREAM_FRAME", {"X": x, "Y": y, "WIDTH": w, "HEIGHT": h}, timeout=to)
                    except DeviceError:   # a driver counting binned pixels: the same frame in its units
                        try:
                            c.set(dev, "CCD_STREAM_FRAME", {"X": x // binning, "Y": y // binning, "WIDTH": w // binning,
                                                            "HEIGHT": h // binning}, timeout=to)
                        except DeviceError as exc:
                            log.info("%s live video: CCD_STREAM_FRAME not set (%s)", dev, exc)
                for name, vals in (("LIMITS", {"LIMITS_PREVIEW_FPS": fps}),):
                    p = c.get(dev, name)
                    if p is not None and vals and set(vals) <= set(p.values):
                        try:   # drivers differ (binned or sensor pixels): the stream still runs without it
                            c.set(dev, name, vals, timeout=to)
                        except DeviceError as exc:
                            log.info("%s live video: %s not set (%s)", dev, name, exc)
                if gain is not None and c.get(dev, "CCD_CONTROLS") and "Gain" in c.get(dev, "CCD_CONTROLS").values:
                    c.set(dev, "CCD_CONTROLS", {"Gain": gain}, timeout=to)
                fast_readout(c, dev, True, to)
                c.set(dev, "STREAMING_EXPOSURE", {"STREAMING_EXPOSURE_VALUE": exposure_ms / 1000.0}, timeout=to)

            self.hub.call(setup, timeout=8 * to + 5)
            got = self.hub.values(dev, "CCD_STREAM_FRAME") or {}   # what the driver took (it may round)
            took = ((int(got["WIDTH"]), int(got["HEIGHT"])),) if got.get("WIDTH") and got.get("HEIGHT") else ()
            host, port = self.cfg.devices.indi.host, self.cfg.devices.indi.port
            sock = self.connect((host, port), 5)
            sock.settimeout(1.0)
            q = dev.replace('"', "")
            sock.sendall(f'<getProperties version="1.7" device="{q}"/><enableBLOB device="{q}">Only</enableBLOB>'
                         .encode())
            self.hub.call(lambda c: c.send(dev, "CCD_VIDEO_STREAM", {"STREAM_ON": True}))
            log.info("%s live video: %.2f ms, %s field, up to %d fps", dev, exposure_ms, field, fps)
            self._latest = None
            worker = threading.Thread(target=self._analyse, args=(dev, self.state["session"]), name="live-video-analysis",
                                      daemon=True)
            worker.start()
            reader, times, started = BlobReader(), [], self.clock()
            exp_ms, changed_at, fresh, inside = float(exposure_ms), self.clock(), 0, 0
            while not self._stop.is_set():
                if self.clock() - self._watched > self.idle_s:
                    log.info("%s live video stopped: nobody watching", dev)
                    break
                try:
                    chunk = sock.recv(1 << 20)
                except TimeoutError:
                    chunk = None
                if chunk == b"":
                    raise DeviceError("the INDI server closed the video connection")
                for attrs, data in reader.feed(chunk) if chunk else []:
                    fmt = attrs.get("format", "")
                    if fmt.endswith(".z"):
                        data = zlib.decompress(data)
                    if data[:2] == b"\xff\xd8":
                        jpeg = data
                    else:
                        if self.state["auto"]:
                            exp_ms, changed_at, fresh, inside = self._adapt(dev, data, exp_ms, changed_at, fresh,
                                                                             inside)
                        dims = frame_dims(len(data), w, h, binning, also=took)
                        if dims is None:
                            self.state["error"] = f"unexpected frame ({len(data)} bytes, format {fmt or '?'})"
                            continue
                        with self._work:   # the analysis takes the newest frame when it is free (see _analyse)
                            self._latest = (data, dims, binning, field, float(self.state.get("exposure_ms") or 0),
                                            self.state.get("gain"), cfa)
                            self._work.notify()
                        jpeg = to_jpeg(data, *dims, cfa=cfa if dims[2] == 1 else "",
                                       scale=ZOOM_SHOW if field == "zoom" else 1,
                                       lut=PROM_LUT if self.state.get("display") == "prom" else None)
                        self.state["size"] = f"{dims[0]}x{dims[1]}"
                    now = self.clock()
                    times = [t for t in times if now - t < 3.0] + [now]
                    with self._new:
                        self.jpeg, self.seq = jpeg, self.seq + 1
                        self._new.notify_all()
                    self.state["frames"] += 1
                    self.state["fps"] = round((len(times) - 1) / max(1e-3, times[-1] - times[0]), 1) \
                        if len(times) > 1 else 0.0
                if not self.state["frames"] and self.clock() - started > 20:
                    raise DeviceError("no video frames from the camera in 20 s"
                                      + (f" ({self.state['error']})" if self.state.get("error") else ""))
        except Exception as exc:  # noqa: BLE001 - shown on the page
            self.state["error"] = str(exc)
            log.warning("%s live video: %s", dev, exc)
        finally:
            self._finish(dev, saved, sock)

    def _analyse(self, dev: str, session: int) -> None:
        """Keep-centred, the sky watch, focus scoring and the histogram, on the newest frame, beside the stream.
        Run in the stream's own thread they held it up, and of the 6.1 fps the camera sent only 3-4 were
        shown (frames waiting behind them were dropped); here a busy helper only skips frames."""
        while True:
            with self._work:
                self._work.wait_for(lambda: self._latest is not None or self._stop.is_set(), timeout=1.0)
                fr, self._latest = self._latest, None
            if self.state.get("session") != session:   # a new stream has its own: one at a time
                return
            if fr is None:
                if self._stop.is_set() or not self.state["on"]:
                    return
                continue
            data, dims, binning, field, exp_ms, gain, cfa = fr
            now = self.clock()
            if now < self._hist_wanted and now - self._hist_at >= 1.0:
                self._hist_at = now
                a = np.frombuffer(data, np.uint8)[: dims[0] * dims[1] * dims[2]]
                self.hist = histogram(a.reshape(dims[1], dims[0] * dims[2]), 255.0, cfa if dims[2] == 1 else None)
            if self.on_frame is not None and dims[2] == 1:
                try:
                    self.on_frame(data, dims[0], dims[1], binning, field, exp_ms, gain)
                except Exception as exc:  # noqa: BLE001 - a helper never stops the video
                    log.info("%s live video: frame hook: %s", dev, exc)

    def _adapt(self, dev: str, data: bytes, exp_ms: float, changed_at: float, fresh: int,
               inside: int) -> tuple[float, float, int, int]:
        """One frame of adaptive exposure: measure, and change STREAMING_EXPOSURE when the picture is out of band."""
        level = peak_level(data)
        fresh += 1
        self.state["level"] = round(level, 3)
        ok = AUTO_BAND[0] <= level <= AUTO_BAND[1]
        inside = inside + 1 if ok else 0
        self.state["settled"] = inside >= AUTO_SETTLED
        if self.state["settled"]:
            self.good_ms = exp_ms
            self.good = (exp_ms, self.state["field"], self.state.get("gain"))
        if ok or fresh < 2 or self.clock() - changed_at < AUTO_EVERY_S:
            return exp_ms, changed_at, fresh, inside   # the first frame after a change may be the old exposure
        new = next_exposure(exp_ms, level, AUTO_DAMP if self.good_ms else 1.0)
        if self.good_ms and self.cap_auto():
            new = min(new, self.good_ms * AUTO_CLOUD_X)
        if abs(new - exp_ms) / exp_ms < 0.05:
            return exp_ms, changed_at, fresh, inside   # at a limit
        def apply(c) -> None:
            # the ZWO driver keeps streaming at the old exposure when only STREAMING_EXPOSURE changes
            # (the page says 2000 ms, the frames stay black): it takes a new exposure when the stream starts
            c.send(dev, "CCD_VIDEO_STREAM", {"STREAM_OFF": True})
            c.send(dev, "STREAMING_EXPOSURE", {"STREAMING_EXPOSURE_VALUE": new / 1000.0})
            c.send(dev, "CCD_VIDEO_STREAM", {"STREAM_ON": True})
        try:
            self.hub.call(apply, timeout=5)
        except Exception as exc:  # noqa: BLE001 - keeps streaming at the old exposure
            log.info("%s live video: auto exposure not set (%s)", dev, exc)
            return exp_ms, self.clock(), 0, inside
        self.state["exposure_ms"] = round(new, 3)
        return new, self.clock(), 0, 0

    def _finish(self, dev: str, saved: dict[str, dict], sock) -> None:
        to = self.cfg.devices.indi.timeout

        def restore(c) -> None:
            c.set(dev, "CCD_VIDEO_STREAM", {"STREAM_OFF": True}, timeout=to)
            fast_readout(c, dev, False, to)
            for name in ("CCD_VIDEO_FORMAT", "CCD_STREAM_ENCODER"):
                on = [k for k, v in saved.get(name, {}).items() if v is True]
                if on:
                    c.set(dev, name, {on[0]: True}, timeout=to)
            for name in ("CCD_BINNING", "CCD_STREAM_FRAME", "LIMITS", "STREAMING_EXPOSURE"):
                if saved.get(name):
                    c.set(dev, name, {k: v for k, v in saved[name].items() if isinstance(v, (int, float))},
                          timeout=to)
        try:
            self.hub.call(restore, timeout=8 * to + 5)
        except Exception as exc:  # noqa: BLE001 - the stream is over either way
            log.warning("%s live video: putting the camera back: %s", dev, exc)
        if sock is not None:
            try:
                sock.close()
            except Exception:  # noqa: BLE001 - closing a finished connection
                pass
        self.state["on"] = False
        with self._new:
            self._new.notify_all()
        self.cam._busy.release()  # noqa: SLF001
        log.info("%s live video off (%d frames)", dev, self.state["frames"])
