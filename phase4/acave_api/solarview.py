"""The Sun / Moon view: what the solar camera is seeing now, and what is being done with it.

While the Sun or the Moon is being recorded or imaged, the user sees what is going on, as with Autorun or Preview,
and can click the viewing pane without interrupting anything. So this only ever reads: the live video's state, the running recording's growing SER
file on disk, the Sun / Moon lane's last still (camera.py keeps it), and the steps of the Sun watch, centring, Focus
the Sun and the Moon picture. Nothing here starts, stops or changes the camera, the video, a recording or a run.

The best picture now, in this order:

* ``video``: live video is on. The page shows its own stream (video.mjpg); it is not copied here.
* ``recording``: a SER recording is being written. Its newest complete frame is read straight from the file (the
  header gives width, height, depth and colour; the file's size how many frames are complete), at most about once a
  second and only while the page asks for it.
* ``still``: the last still taken for Sun or Moon work (centring, a Moon exposure or focus point, a Preview in solar
  mode), from the camera's Sun / Moon lane.
* ``none``.

Display pictures only: shrunk to VIEW_WIDTH and stretched for the screen; no file is changed and nothing is drawn on
them.
"""

from __future__ import annotations

import io
import logging
import struct
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SER_HEADER = 178
VIEW_WIDTH = 800        # the view's picture: small (a rig may be a 2 GB Pi 4)
FRAME_EVERY_S = 1.0     # a recording's newest frame is read at most this often (the page asks about once a second)
BAYER_IDS = {8: "RGGB", 9: "GRBG", 10: "GBRG", 11: "BGGR"}
RGB_IDS = {100: "RGB", 101: "BGR"}
WATCH_ON = ("starting", "watching", "session")


def ser_header(path: Path) -> dict | None:
    """A SER file's header: width, height, bit depth, colour id, frame count (0 while a recording is being written)
    and the bytes in one frame. None when it is too short or makes no sense."""
    try:
        with open(path, "rb") as f:
            h = f.read(SER_HEADER)
    except OSError:
        return None
    if len(h) < SER_HEADER:
        return None
    _lu, color, _le, w, hgt, depth, n = struct.unpack("<7i", h[14:42])
    if w <= 0 or hgt <= 0 or not 1 <= depth <= 16:
        return None
    planes = 3 if color in RGB_IDS else 1
    bpp = 1 if depth <= 8 else 2
    return {"width": w, "height": hgt, "depth": depth, "color": color, "count": max(0, n), "planes": planes,
            "frame_bytes": w * hgt * planes * bpp}


def ser_complete_frames(path: Path, head: dict | None = None) -> int:
    """How many whole frames the file holds now: a frame still being written is not counted, nor the time stamps a
    finished file has after its frames (the header's count then says how many there are)."""
    head = head or ser_header(path)
    if not head:
        return 0
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    n = max(0, (size - SER_HEADER) // head["frame_bytes"])
    return min(n, head["count"]) if head["count"] else n


def ser_last_frame(path: Path, width: int = VIEW_WIDTH) -> tuple[np.ndarray, dict] | None:
    """The newest complete frame of a SER file (one being recorded included), shrunk to about ``width`` pixels
    across: (float32 picture, info). Only that frame is read, and only every few pixels of it (memory-mapped): a
    whole-sensor 16-bit frame never sits in memory. A Bayer frame is shown as brightness, its 2x2 cells summed (no
    colour fringes); RGB as colour. 16-bit data little-endian, as the INDI recorder writes it (and sunreport reads)."""
    head = ser_header(path)
    if not head:
        return None
    n = ser_complete_frames(path, head)
    if n < 1:
        return None
    w, h, planes = head["width"], head["height"], head["planes"]
    dt = np.dtype("<u2") if head["depth"] > 8 else np.dtype(np.uint8)
    shape = (h, w, planes) if planes == 3 else (h, w)
    try:
        mm = np.memmap(path, dtype=dt, mode="r", offset=SER_HEADER + (n - 1) * head["frame_bytes"], shape=shape)
    except (OSError, ValueError):
        return None
    try:
        if head["color"] in BAYER_IDS:
            k = max(1, -(-w // (2 * width)))   # one cell of 2x2 pixels per shown pixel, every k-th cell
            s = 2 * k
            hh, ww = h // s * s, w // s * s
            img = (mm[0:hh:s, 0:ww:s].astype(np.float32) + mm[0:hh:s, 1:ww:s] + mm[1:hh:s, 0:ww:s]
                   + mm[1:hh:s, 1:ww:s])
        else:
            k = max(1, -(-w // width))
            img = np.array(mm[::k, ::k], dtype=np.float32)
            if head["color"] == 101:
                img = img[..., ::-1]
    finally:
        del mm
    return img, {"frame": n, "count": head["count"], "width": w, "height": h, "depth": head["depth"],
                 "color": head["color"]}


def display(img: np.ndarray) -> np.ndarray:
    """A picture for the screen (8-bit): a straight scale from the darkest to the brightest part (a fraction of a
    percent clipped at each end), the Sun's limb darkening and spots kept. Display only."""
    a = np.asarray(img, dtype=np.float32)
    s = a[:: max(1, a.shape[0] // 256), :: max(1, a.shape[1] // 256)]
    lo, hi = float(np.percentile(s, 0.5)), float(np.percentile(s, 99.95))
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def to_jpeg(a8: np.ndarray, quality: int = 80) -> bytes:
    from PIL import Image  # noqa: PLC0415
    buf = io.BytesIO()
    Image.fromarray(a8).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _utc(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _age(utc: str, now: float) -> float | None:
    try:
        return round(max(0.0, now - datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ")
                         .replace(tzinfo=timezone.utc).timestamp()), 1)
    except (TypeError, ValueError):
        return None


class SolarView:
    """Reads only. ``solar``: SolarService (``rec``, ``growing_file()``); ``cam``: the camera (``last``,
    ``lane_file()``); ``video``: LiveVideo (``state``); ``centre``, ``focus``, ``moon``: SunCentre, SolarFocus,
    MoonPicture (their ``run`` / ``job``: state and step); ``watch``: SunWatch (``state``, ``step``)."""

    def __init__(self, solar, cam, video, centre=None, focus=None, watch=None, moon=None,
                 clock: Callable[[], float] = time.time) -> None:
        self.solar, self.cam, self.video = solar, cam, video
        self.centre, self.focus, self.watch, self.moon, self.clock = centre, focus, watch, moon, clock
        self._lock = threading.Lock()
        self._cache: tuple[float, str, int, bytes, dict] | None = None   # (when, file, frame, jpeg, info)

    # ------------------------------------------------------------------ the picture
    def _recording_frame(self) -> tuple[bytes, dict] | None:
        """The running recording's newest frame as a JPEG, read again at most every FRAME_EVERY_S."""
        f = self.solar.growing_file() if self.solar.rec.state == "recording" else None
        if f is None:
            return None
        now = self.clock()
        with self._lock:
            c = self._cache
            if c and c[1] == str(f) and now - c[0] < FRAME_EVERY_S:
                return c[3], c[4]
            got = ser_last_frame(f)
            if got is None:
                return (c[3], c[4]) if c and c[1] == str(f) else None
            img, info = got
            if c and c[1] == str(f) and c[2] == info["frame"]:   # nothing new written: the same picture
                self._cache = (now, c[1], c[2], c[3], c[4])
                return c[3], c[4]
            jpeg = to_jpeg(display(img))
            info = {**info, "file": f.name, "utc": _utc(now)}
            self._cache = (now, str(f), info["frame"], jpeg, info)
            return jpeg, info

    def _still(self) -> dict | None:
        info = (getattr(self.cam, "last", None) or {}).get("solar")
        return info if info and self.cam.lane_file("solar").exists() else None

    def picture(self) -> tuple[bytes, dict] | None:
        """The best current picture (not live video, which the page streams itself): (JPEG, info), or None."""
        rec = self._recording_frame()
        if rec is not None:
            return rec[0], {"source": "recording", **rec[1]}
        still = self._still()
        if still is None:
            return None
        try:
            return self.cam.lane_file("solar").read_bytes(), {"source": "still", **still}
        except OSError:
            return None

    # ------------------------------------------------------------------ what is going on
    def _recording_line(self) -> str:
        r = self.solar.rec
        if r.state != "recording":
            return ""
        what = "spot box" if r.box else "prominences" if r.kind == "prom" else "disk" if r.target == "sun" \
            else "the Moon" if r.target == "moon" else "video"
        f = self.solar.growing_file()
        done = ser_complete_frames(f) if f is not None else 0
        line = f"Recording {what}: {done} of {r.frames} frames" if f is not None else f"Recording {what}: starting"
        if r.fps:
            line += f", {r.fps:g} fps"
        if r.frame:
            line += f" ({r.frame})"
        return line

    def _lines(self) -> list[str]:
        out = []
        w = self.watch
        if w is not None and getattr(w, "state", "") in WATCH_ON:
            out.append(f"Sun watch ({w.state}): {w.step}" if w.step else f"Sun watch: {w.state}")
        rec = self._recording_line()
        if rec:
            out.append(rec)
        c = getattr(self.centre, "run", None)
        if c is not None and c.state == "running":
            out.append(f"Centring: {c.step}" if c.step else "Centring")
        fo = getattr(self.focus, "run", None)
        if fo is not None and fo.state == "running":
            out.append(f"Focusing: {fo.step}" if fo.step else "Focusing")
        m = getattr(self.moon, "job", None)
        if m is not None and m.state == "running":
            out.append(f"Moon picture: {m.step}" + (f" ({m.taken} of {m.frames} frames)" if m.taken else ""))
        v = self.video.state
        if v.get("on"):
            out.append(f"Live video: {v.get('field', '')} field, {float(v.get('exposure_ms') or 0):g} ms"
                       + (f", {v['fps']:g} fps" if v.get("fps") else ""))
        return out

    def status(self) -> dict:
        now = self.clock()
        v = self.video.state
        rec_file = self.solar.growing_file() if self.solar.rec.state == "recording" else None
        rec_frames = ser_complete_frames(rec_file) if rec_file is not None else 0
        still = self._still()
        frame: dict = {}
        if v.get("on"):
            source = "video"
            frame = {"key": f"video:{v.get('session', 0)}", "purpose": "live video", "utc": _utc(now), "age_s": 0.0,
                     "exposure_ms": v.get("exposure_ms")}
        elif rec_frames:
            source = "recording"
            r = self.solar.rec
            frame = {"key": f"rec:{rec_file.name}:{rec_frames}", "purpose": f"recording {rec_file.name}",
                     "frame": rec_frames, "utc": _utc(now), "age_s": 0.0, "exposure_ms": r.exposure_ms}
        elif still:
            source = "still"
            frame = {"key": f"still:{still.get('id', '')}:{still.get('index', 0)}:{still.get('finished_utc', '')}",
                     "purpose": still.get("purpose", ""), "utc": still.get("finished_utc", ""),
                     "age_s": _age(still.get("finished_utc", ""), now), "exposure_s": still.get("seconds"),
                     "path": still.get("path", "")}
        else:
            source = "none"
        lines = self._lines()
        return {"source": source, "now": " · ".join(lines) or "Nothing running on the Sun or the Moon",
                "lines": lines, "frame": frame, "video_on": bool(v.get("on")),
                "recording": self.solar.rec.state == "recording", "last_still": still}
