"""Guide camera recording: a compact time-lapse of the guide camera, and a record of what flew through it.

Whenever PHD2 is taking guide exposures (looping or guiding), each frame (the same stretched JPEG the guide
view shows) is stamped with the Pi's date and time and fed to ffmpeg, which writes an H.264 video: one file
an hour in <data_dir>/GuideVideo/<date>/guide_<date>_<time>.mp4. At 2 s exposures and 10 frames per second of
video an hour plays in 3 minutes and takes some 10-30 MB. The MP4 is written in fragments, so a recording
cut short (power, a restart) still plays up to its last fragment (5 s of video, under 2 minutes of night).

Every frame is also compared with the one before it. Stars stay put (the mount is guiding), so what changed
is noise, the odd twinkle, and anything that moved through the field: a meteor, a satellite, a plane. A
change that is long and thin (a streak) is an event: the frame is kept as a JPEG with the streak marked, in
<date>/events/, and listed with its time and its place in the video.

The last 15 minutes of stamped frames are also kept in memory: "save the last N minutes" makes a clip of
them at once, in Clips/, without waiting for the hour's file.

Old recordings go first when they pass ``keep_days`` or the folder passes ``max_gb``. Nothing is recorded
while the setting is off. The recording never starts PHD2 exposures by itself.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from .files import write_atomic, merged_settings

log = logging.getLogger(__name__)

FOLDER = "GuideVideo"
GAP_S = 600.0  # no frame for this long: the next one starts a new file
STOP_DRAIN_S = 40.0   # at stop, up to this long to write the frames still queued (stop() waits 70 s)
WCS_REUSE_S = 600.0  # a guide picture's plate solve is used for later streaks this long (same pointing)
QUEUE = 30  # frames waiting for the encoder (older ones are dropped if it falls behind)
CLIP_BEFORE_S, CLIP_AFTER_S = 20.0, 20.0  # a crossing's own video: this long before and after it
CLIP_FPS = 5  # frames a second in it (a guide frame every ~2 s: about 10x real time, slow enough to follow)
RECENT_S = 15 * 60  # the last this many seconds of frames are kept in memory for "save the last minutes"
RECENT_BYTES = 40_000_000  # ... but no more than this


def _utc(t: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")



def _exif(e: dict) -> bytes:
    """EXIF for an event picture: what it was, in words (Description, and the comment field), when, and the
    software. Photo viewers show these (macOS Preview: Tools → Show Inspector)."""
    from PIL import Image  # noqa: PLC0415

    from .transients import describe  # noqa: PLC0415
    text = describe(e)
    x = Image.Exif()
    x[0x010E] = text                      # ImageDescription
    x[0x0131] = "AstroCave guide camera"  # Software
    utc = str(e.get("utc") or "")
    if len(utc) >= 19:
        x[0x0132] = utc[:19].replace("-", ":").replace("T", " ")   # DateTime (UTC)
    ifd = x.get_ifd(0x8769)
    ifd[0x9286] = b"ASCII\0\0\0" + text.encode("ascii", "replace")   # UserComment
    return x.tobytes()


def set_jpeg_exif(path: Path, exif: bytes) -> None:
    """Replace a JPEG's EXIF block, leaving the picture's data as it is (no re-compression)."""
    data = path.read_bytes()
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    pos, keep = 2, []
    while pos + 4 <= len(data) and data[pos] == 0xFF and 0xE0 <= data[pos + 1] <= 0xEF:   # the APPn segments
        n = int.from_bytes(data[pos + 2:pos + 4], "big")
        seg = data[pos:pos + 2 + n]
        if not (data[pos + 1] == 0xE1 and seg[4:10] == b"Exif\0\0"):
            keep.append(seg)
        pos += 2 + n
    app1 = b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(b"\xff\xd8" + b"".join(keep[:1]) + app1 + b"".join(keep[1:]) + data[pos:])
    os.replace(tmp, path)

@dataclass
class RecordSettings:
    enabled: bool = True
    fps: int = 10  # frames per second of video: with 2 s guide exposures, 20x real time
    crf: int = 30  # H.264 quality: higher is smaller (23 good, 30 compact, 35 rough)
    segment_min: int = 60  # a new file this often
    keep_days: int = 14
    max_gb: float = 5.0
    detect: bool = True  # look for things moving through the field
    sensitivity: float = 6.0  # a pixel changed by this many times the frame's noise counts as changed
    min_length_px: int = 25  # a streak at least this long (guide camera pixels)

    def check(self) -> None:
        if not 1 <= self.fps <= 60 or not 15 <= self.crf <= 45 or not 5 <= self.segment_min <= 240:
            raise ConfigError("fps 1-60, quality (crf) 15-45, file length 5-240 min")
        if not 1 <= self.keep_days <= 365 or not 0.1 <= self.max_gb <= 500:
            raise ConfigError("keep 1-365 days and 0.1-500 GB")
        if not 3.0 <= self.sensitivity <= 20.0 or not 8 <= self.min_length_px <= 500:
            raise ConfigError("sensitivity 3-20, streak length 8-500 px")


BG_FRAMES = 5  # the background a new frame is compared with: the median of this many steady frames before it
FAINT_SNR = 9.0  # a faint line: its summed signal this many times what noise along such a line would give
BRIGHT_AREA = 0.002  # share of the (8-bit) frame at 200 or more: a body this large (the Moon) stops the faint search
FAINT_FILL = 0.6  # ... and lit (above the noise) along this share of its length: a line, not stars lining up


def _grow(a: np.ndarray) -> np.ndarray:
    """Each pixel the brightest of itself and its 8 neighbours: stars a pixel bigger."""
    out = a.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
        ys = slice(max(dy, 0), a.shape[0] + min(dy, 0))
        yd = slice(max(-dy, 0), a.shape[0] + min(-dy, 0))
        xs = slice(max(dx, 0), a.shape[1] + min(dx, 0))
        xd = slice(max(-dx, 0), a.shape[1] + min(-dx, 0))
        np.maximum(out[ys, xs], a[yd, xd], out=out[ys, xs])
    return out


def background(frames: list[np.ndarray]) -> np.ndarray:
    """What the field looks like without anything passing through: the median of the last frames (one passing
    object is in only one of them), its stars a pixel bigger, so a star that twinkled or shifted a little by a
    guide correction is not "new" (McGarvey et al. 2011, ASP Conf. Ser. 442, 459: background from the frames
    before, dilated by a pixel)."""
    bg = frames[-1] if len(frames) < 3 else np.median(np.stack(frames[-BG_FRAMES:]), axis=0).astype(np.float32)
    return _grow(np.asarray(bg, np.float32))


def find_faint_streak(bg: np.ndarray, cur: np.ndarray, min_len: float = 25.0, step_deg: float = 2.0) -> dict | None:
    """A trail too faint to stand out pixel by pixel, found by adding up the change along every straight line
    (a Radon transform, as Suk & Šimberová 2026 use for all-sky meteor trails): along its own line a faint trail
    adds up, while noise averages out. Only the pixels a little above the noise take part, which keeps it quick."""
    if bg.shape != cur.shape:
        return None
    c = cur.astype(np.float32)
    # a large bright body in the field (the Moon: its shifting edge can give several false "meteors"):
    # a faint trail cannot be told from its glare, so the faint search stands down (bright streaks still count)
    full = 255.0 if float(c.max()) <= 255.0 else 65535.0   # the guide view is 8-bit; the main camera's frames 16-bit
    if float((c >= 200.0 / 255.0 * full).mean()) > BRIGHT_AREA:
        return None
    d = c - bg
    # the camera's row and column banding off first (the ASI120MM-S's rows brighten and darken a little frame to
    # frame; a whole row a touch brighter adds up along itself like a faint trail, and gave most false "meteors":
    # exactly horizontal or vertical lines with nothing in the sky there). A real
    # trail crosses a row or column over a small part of it and hardly moves its median.
    d -= np.median(d, axis=1, keepdims=True)
    d -= np.median(d, axis=0, keepdims=True)
    med = float(np.median(d))
    noise = 1.4826 * float(np.median(np.abs(d - med))) + 0.5
    z = (d - med) / noise
    h, w = z.shape
    ys, xs = np.nonzero(z > 1.0)
    if len(xs) < min_len or len(xs) > 0.2 * z.size:
        return None
    wts = np.minimum(z[ys, xs], 6.0)   # a bright star left over must not make a line by itself
    # what a line of noise pixels adds up to, per pixel of its length: positive noise above 1 sigma
    per_px = float(np.minimum(np.where(z > 1.0, z, 0.0), 6.0).mean())
    sd_px = float(np.minimum(np.where(z > 1.0, z, 0.0), 6.0).std())
    best = None
    diag = int(math.hypot(h, w)) + 2
    for a in np.arange(0.0, 180.0, step_deg):
        t = math.radians(a)
        rho = np.round(xs * math.cos(t) + ys * math.sin(t)).astype(int) + diag
        acc = np.bincount(rho, weights=wts, minlength=2 * diag + 1)
        k = int(np.argmax(acc))
        if best is None or acc[k] > best[0]:
            best = (float(acc[k]), a, k - diag)
    if best is None:
        return None
    _, a, r = best
    t = math.radians(a)
    nx, ny = math.cos(t), math.sin(t)           # the line's normal; along it: (-ny, nx)
    on = np.abs(xs * nx + ys * ny - r) <= 1.0
    if on.sum() < min_len / 2:
        return None
    along = -xs[on] * ny + ys[on] * nx
    # where along the line the trail is: the longest stretch lit above what noise gives (noise pixels lie all
    # along the line too, so its two ends are not simply the outermost lit pixels)
    a0 = float(along.min())
    bins = np.floor(along - a0).astype(int)
    sig = np.bincount(bins, weights=wts[on])
    win = 9
    smooth = np.convolve(sig, np.ones(win) / win, mode="same")
    lit_run = smooth > 3.0 * per_px + 2.0 * math.sqrt(3.0 / win) * sd_px
    gap = 0   # a faint trail dips under the noise here and there: short gaps do not break it
    for i, v in enumerate(lit_run):
        if v:
            if 0 < gap <= 2 * win and i - gap - 1 >= 0 and lit_run[i - gap - 1]:
                lit_run[i - gap:i] = True
            gap = 0
        else:
            gap += 1
    best_run, start = (0, 0), None
    for i, v in enumerate([*lit_run, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best_run[1] - best_run[0]:
                best_run = (start, i)
            start = None
    # its ends where the trail falls to half its own level above the noise (the smoothing blurs a sharp end into a
    # ramp whose middle is the end; bridged gaps and leftovers beyond it stay under half)
    i0, i1 = best_run
    if i1 - i0 < min_len:
        return None
    floor = 3.0 * per_px
    level = float(np.median(smooth[i0:i1]))
    half = smooth[i0:i1] >= floor + 0.5 * (level - floor)
    if half.any():
        idx = np.nonzero(half)[0]
        i0, i1 = i0 + int(idx[0]), i0 + int(idx[-1]) + 1
    lo, hi = a0 + i0, a0 + i1
    seg = (along >= lo) & (along <= hi)
    length = hi - lo
    if length < min_len:
        return None
    filled = np.bincount(np.floor(along[seg] - lo).astype(int), minlength=int(length) + 1) > 0
    total = float(wts[on][seg].sum())
    # the same stretch of noise, 3 px wide (the +-1 px band): its expected sum and spread
    n = 3.0 * length
    snr = (total - n * per_px) / (math.sqrt(n) * sd_px + 1e-6)
    if snr < FAINT_SNR or filled.mean() < FAINT_FILL:
        return None
    c0, c1 = (lo + hi) / 2, (hi - lo) / 2
    cx, cy = r * nx - c0 * ny, r * ny + c0 * nx
    x0, y0, x1, y1 = cx + c1 * ny, cy - c1 * nx, cx - c1 * ny, cy + c1 * nx
    edge = min(x0, y0, x1, y1, w - 1 - max(x0, x1), h - 1 - max(y0, y1)) < 3
    return {"x": round(cx, 1), "y": round(cy, 1), "length": round(length, 1), "angle": round((a + 90) % 180, 1),
            "x0": round(x0, 1), "y0": round(y0, 1), "x1": round(x1, 1), "y1": round(y1, 1),
            "dashed": False, "flare": False, "touches_edge": bool(edge), "segments": 1, "faint": True,
            "snr": round(snr, 1)}


def find_streak(prev: np.ndarray, cur: np.ndarray, sigma: float = 6.0, min_len: float = 25.0) -> dict | None:
    """Something that moved through the field between two frames (grey, same size): a long thin bright change.

    Returns {x, y, length, angle} in the frames' pixels, or None. Stars shifting a little (guide corrections,
    seeing) change many small spots all over the frame: not long, not thin, so not a streak. A cosmic ray or a
    hot pixel is short. The whole field changing (a slew, a cloud, the exposure changed) is not looked at."""
    if prev.shape != cur.shape:
        return None
    d = cur.astype(np.float32) - prev.astype(np.float32)
    med = float(np.median(d))
    noise = 1.4826 * float(np.median(np.abs(d - med))) + 0.5
    mask = d - med > sigma * noise
    n = int(mask.sum())
    if n < min_len or n > 0.01 * mask.size:
        return None
    # keep pixels with a changed neighbour: a streak is joined up, noise is scattered
    nb = np.zeros(mask.shape, np.uint8)
    nb[1:, :] += mask[:-1, :]
    nb[:-1, :] += mask[1:, :]
    nb[:, 1:] += mask[:, :-1]
    nb[:, :-1] += mask[:, 1:]
    nb[1:, 1:] += mask[:-1, :-1]
    nb[:-1, :-1] += mask[1:, 1:]
    nb[1:, :-1] += mask[:-1, 1:]
    nb[:-1, 1:] += mask[1:, :-1]
    ys, xs = np.nonzero(mask & (nb >= 2))
    if len(xs) < min_len / 2:
        return None
    w = np.maximum(d[ys, xs] - med, 0.0)
    cx, cy = float(np.average(xs, weights=w)), float(np.average(ys, weights=w))
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    vals, vecs = np.linalg.eigh(cov)
    major, minor = float(max(vals[1], 1e-6)), float(max(vals[0], 1e-6))
    vx, vy = vecs[0, 1], vecs[1, 1]
    # the extent along the long axis, from the points themselves (a uniform line of length L has sd L/sqrt(12))
    along = (xs - cx) * vx + (ys - cy) * vy
    length = float(np.percentile(along, 98) - np.percentile(along, 2))
    if length < min_len or major / minor < 30:
        return None
    lo, hi = float(np.percentile(along, 1)), float(np.percentile(along, 99))
    bins = np.floor(along - lo).astype(int)
    keep = (bins >= 0) & (bins <= int(hi - lo))
    nb_ = int(hi - lo) + 1
    filled = np.bincount(bins[keep], minlength=nb_)[:nb_] > 0
    flux = np.bincount(bins[keep], weights=w[keep], minlength=nb_)[:nb_]
    # a blinking aircraft: a row of dots; a meteor or satellite: one line
    runs = int(np.sum(filled[1:] & ~filled[:-1])) + int(filled[0])
    gaps = 1.0 - float(filled.mean())
    dashed = runs >= 3 and gaps > 0.3
    if len(xs) < 0.6 * length and not dashed:  # mostly gaps and no pattern: unrelated spots that happen to line up
        return None
    lit = flux[filled]
    flare = bool(len(lit) >= 8 and float(np.max(lit)) > 3.0 * float(np.median(lit)))
    x0, y0, x1, y1 = cx + lo * vx, cy + lo * vy, cx + hi * vx, cy + hi * vy
    h, wd = mask.shape
    edge = min(x0, y0, x1, y1, wd - 1 - max(x0, x1), h - 1 - max(y0, y1)) < 3
    return {"x": round(cx, 1), "y": round(cy, 1), "length": round(length, 1),
            "angle": round(math.degrees(math.atan2(vy, vx)) % 180, 1),
            "x0": round(x0, 1), "y0": round(y0, 1), "x1": round(x1, 1), "y1": round(y1, 1),
            "dashed": dashed, "flare": flare, "touches_edge": bool(edge), "segments": runs}


class _Ffmpeg:
    """One video file being written: JPEG frames in, H.264 MP4 (in fragments) out."""

    def __init__(self, ffmpeg: str, path: Path, fps: int, crf: int) -> None:
        # -probesize: start at once (frames come every few seconds; by default ffmpeg reads 5 MB first)
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-probesize", "32", "-analyzeduration", "0",
               "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-g", str(fps * 5), "-threads", "1",
               "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
               "-flush_packets", "1", str(path)]   # a quiet sky compresses so well a fragment sits in the buffer
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,  # noqa: S603
                                     stderr=subprocess.PIPE)

    def write(self, jpeg: bytes) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(jpeg)
        self.proc.stdin.flush()

    def close(self) -> str:
        """Finish the file; returns ffmpeg's complaint, if any."""
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return "ffmpeg did not finish"
        err = b""
        if self.proc.stderr:
            err = self.proc.stderr.read()
            self.proc.stderr.close()
        text = err.decode(errors="replace").strip()
        return text[-300:] if self.proc.returncode else ""


class GuideRecorder:
    def __init__(self, data_dir: Path, state_dir: Path, ffmpeg: str | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.dir = Path(data_dir) / FOLDER
        self.file = Path(state_dir) / "guide-video.json"
        self.index_file = Path(state_dir) / "guide-video-index.json"
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg") or ""
        self.clock = clock
        self.settings = RecordSettings()
        try:
            saved = json.loads(self.file.read_text())
            self.settings = RecordSettings(**{k: v for k, v in saved.items()
                                              if k in {f.name for f in fields(RecordSettings)}})
        except (OSError, ValueError, TypeError):
            pass
        try:
            self.index: dict = json.loads(self.index_file.read_text())
        except (OSError, ValueError):
            self.index = {"files": {}, "events": []}
        self.busy: Callable[[], bool] | None = None  # the mount is slewing: frames are not compared
        self.pointing: Callable[[], dict] | None = None  # the mount's position (ra_hours, dec_deg) now
        self.on_sky: Callable[[], bool] | None = None  # the scope looks at the sky (tracking, not parked)
        self.parked: Callable[[], bool] | None = None  # the mount is parked: no recording at all
        self.classifier = None  # transients.TransientClassifier: what a streak was
        # plate solves the guide picture a streak was found in (path, ra_deg, dec_deg, radius_deg,
        # fov_deg) -> center.astap_solver's dict; its map replaces PHD2's calibration angles (transients.solved_wcs)
        self.solver: Callable[[Path, float | None, float | None, float, float], dict] | None = None
        self._wcs_cache: tuple[float, tuple[float, float], tuple[int, int], dict] | None = None
        self.on_event: Callable[[dict, float], None] | None = None  # told of each streak (the crossing guard)
        self._clips_due: list[tuple[float, str, Path]] = []   # (event time, event id, clip path): made once past
        self.error = ""
        self.dropped = 0
        self._q: deque[tuple[bytes, float, dict]] = deque(maxlen=QUEUE)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._enc: _Ffmpeg | None = None
        self._cur: dict | None = None  # the file being written: {path, start, last, frames, size}
        self._recent: deque[tuple[float, bytes]] = deque()  # (time, stamped JPEG): the last RECENT_S
        self._recent_bytes = 0
        self._prev: np.ndarray | None = None
        self._bgframes: deque[np.ndarray] = deque(maxlen=BG_FRAMES)   # the last steady frames: the background
        self._prev_t = 0.0
        self._still_after = 0.0  # frames before this time may hold a slew
        self._last_pos: tuple[float, float] | None = None
        self._thread: threading.Thread | None = None
        self._font = None
        self._encoder: Callable[[Path, int], object] | None = None  # tests: a stand-in for ffmpeg

    # ------------------------------------------------------------ settings
    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - {f.name for f in fields(RecordSettings)}
        if unknown:
            raise ConfigError(f"unknown guide recording setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(RecordSettings, self.settings, changes)
        new.check()
        restart = (new.fps, new.crf) != (self.settings.fps, self.settings.crf) or not new.enabled
        self.settings = new
        tmp = self.file.with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(asdict(new), indent=1) + "\n")
        os.replace(tmp, self.file)
        if restart:
            self._q.append((b"", 0.0, {"cut": True}))   # the worker closes the file in its own time
            self._wake.set()
        return self.status()

    def wants_frames(self) -> bool:
        """Guide frames are wanted even with nobody looking at the guide view."""
        return self.settings.enabled and bool(self.ffmpeg) and not (self.parked and self._safe(self.parked))

    # -------------------------------------------------------------- frames
    def add_frame(self, jpeg_path: Path, info: dict | None = None) -> None:
        """A guide frame (the view's JPEG) was made: queue it (called from the guide thread; quick)."""
        if not self.wants_frames():
            return
        try:
            data = Path(jpeg_path).read_bytes()
        except OSError:
            return
        if len(self._q) == self._q.maxlen:
            self.dropped += 1
        self._q.append((data, self.clock(), dict(info or {})))
        self._wake.set()

    def start(self) -> GuideRecorder:
        self._thread = threading.Thread(target=self._loop, name="guide-video", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=70)
        self._close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(5.0)
            self._wake.clear()
            while self._q and not self._stop.is_set():
                self._take_one()
            if self._cur and self.clock() - self._cur["last"] > GAP_S:
                self._close()   # PHD2 stopped: finish the file
        # stopping (restart, update, shutdown): the frames already queued still go into the file, so the
        # last seconds are not lost on a slower computer (a J4125 can have 24 of 120 waiting)
        deadline = time.monotonic() + STOP_DRAIN_S
        while self._q and time.monotonic() < deadline:
            self._take_one()
        if self._q:
            log.warning("guide recording: %d frames left unwritten at stop", len(self._q))

    def _take_one(self) -> None:
        data, t, info = self._q.popleft()
        try:
            if info.get("cut"):
                self._close()
            else:
                self.process(data, t, info)
        except Exception as exc:  # noqa: BLE001 - one bad frame must not stop the recording
            self.error = f"guide recording: {exc}"
            log.exception("guide recording")
            self._close()

    def process(self, data: bytes, t: float, info: dict) -> None:
        """One frame: compare it with the last, stamp it and send it to the video file."""
        from PIL import Image, ImageDraw  # noqa: PLC0415

        img = Image.open(io.BytesIO(data))
        img.load()
        grey = np.asarray(img.convert("L").reduce(2), dtype=np.float32)
        event = None
        s = self.settings
        # guiding in trouble (star lost lately, or faded under cloud) is not steady either
        steady = not info.get("settling") and not info.get("trouble") and self._still(t, info) \
            and (self.on_sky is None or self._safe(self.on_sky))
        if not steady or t - self._prev_t >= 30 or (self._bgframes and self._bgframes[-1].shape != grey.shape):
            self._bgframes.clear()   # a slew, settling, a gap, a new size: the background starts again
        if s.detect and self._prev is not None and steady and self._bgframes:
            bg = background(list(self._bgframes))
            event = find_streak(bg, grey, s.sensitivity, s.min_length_px / 2) \
                or find_faint_streak(bg, grey, s.min_length_px / 2)
        if event and self._on_guide_star(event, info, img.size):
            event = None   # the guide star moving under the guiding, not something crossing the field
        if steady:
            self._bgframes.append(grey)
        self._prev, self._prev_t = grey, t
        if self._cur is not None and (t - self._cur["start"] >= s.segment_min * 60 or t - self._cur["last"] > GAP_S
                                      or img.size != tuple(self._cur["size"])):
            self._close()
        if self._cur is None:
            self._open(t, img.size)
        frame = img.convert("RGB")
        draw = ImageDraw.Draw(frame)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t))
        state = str(info.get("state") or "")
        text = stamp + (f" · {state}" if state else "")
        font = self._stamp_font(frame.size[1])
        draw.rectangle((0, 0, frame.size[0], font.size + 8 if hasattr(font, "size") else 22), fill=(0, 0, 0))
        draw.text((6, 3), text, fill=(235, 235, 235), font=font)
        if event:
            self._event(frame, event, t, info, img.size)
        buf = io.BytesIO()
        frame.save(buf, "JPEG", quality=88)
        jpeg = buf.getvalue()
        with self._lock:
            self._recent.append((t, jpeg))
            self._recent_bytes += len(jpeg)
            while self._recent and (t - self._recent[0][0] > RECENT_S or self._recent_bytes > RECENT_BYTES):
                self._recent_bytes -= len(self._recent.popleft()[1])
        if self._clips_due and t - self._clips_due[0][0] >= CLIP_AFTER_S:
            self._make_clips(t)
        assert self._enc is not None and self._cur is not None
        self._enc.write(jpeg)
        self._cur["frames"] += 1
        self._cur["last"] = t
        self.error = ""

    def add_catch(self, name: str, t: float, norad: str = "", speed_deg_s: float | None = None,
                  pa_deg: float | None = None, picture: bytes | None = None, clip: bytes | None = None,
                  source: str = "satellite tracker") -> dict:
        """A satellite caught on purpose (the satellite tracker's intercepts) as a crossing of its own, so an ISS
        video is also among the objects that cross the field (the streak finder may be off to keep the frame rate up, and a tracked object sits still in a jump's field). Its picture is the guide frame
        nearest ``t`` (or ``picture``), its video the frames round it (or ``clip``)."""
        day = self.dir / time.strftime("%Y-%m-%d", time.localtime(t))
        (day / "events").mkdir(parents=True, exist_ok=True)
        stem = f"event_{time.strftime('%Y%m%d_%H%M%S', time.localtime(t))}"
        if picture is None:
            with self._lock:
                near = min(self._recent, key=lambda f: abs(f[0] - t), default=None)
            if near is not None and abs(near[0] - t) <= 10:
                picture = near[1]
        e: dict = {"id": stem[6:], "utc": _utc(t), "kind": "satellite", "label": f"satellite {name} (tracked)",
                   "satellite": {"name": name, "norad": norad}, "source": source, "tracked": True,
                   "direction_known": pa_deg is not None}
        if speed_deg_s is not None:
            e["speed_deg_s"] = round(float(speed_deg_s), 3)
        if pa_deg is not None:
            e["pa_deg"] = round(float(pa_deg), 1)
        if picture:
            (day / "events" / (stem + ".jpg")).write_bytes(picture)
            e["file"] = (day / "events" / (stem + ".jpg")).relative_to(self.dir).as_posix()
        if clip:
            (day / "events" / (stem + ".mp4")).write_bytes(clip)
            e["clip"] = (day / "events" / (stem + ".mp4")).relative_to(self.dir).as_posix()
        elif picture is not None:
            with self._lock:   # made from the frames round it once they are in (as for a streak)
                self._clips_due.append((t, e["id"], day / "events" / (stem + ".mp4")))
        with self._lock:
            self.index["events"] = [x for x in self.index["events"] if x.get("id") != e["id"]] + [e]
            del self.index["events"][:-500]
        self._sidecar(e)
        self._save_index()
        log.info("guide camera: %s at %s (%s)", e["label"], e["utc"], source)
        return e

    def _make_clips(self, now: float) -> None:
        """Each crossing's own short video: the guide frames
        from CLIP_BEFORE_S before it to CLIP_AFTER_S after, beside its picture; the event then names it."""
        with self._lock:
            due = [c for c in self._clips_due if now - c[0] >= CLIP_AFTER_S]
            self._clips_due = [c for c in self._clips_due if now - c[0] < CLIP_AFTER_S]
            recent = list(self._recent)
        for t_ev, eid, path in due:
            frames = [j for tt, j in recent if t_ev - CLIP_BEFORE_S <= tt <= t_ev + CLIP_AFTER_S]
            if len(frames) < 3 or not (self.ffmpeg or self._encoder):
                continue
            try:
                enc = _Ffmpeg(self.ffmpeg, path, CLIP_FPS, self.settings.crf) if self._encoder is None \
                    else self._encoder(path, CLIP_FPS)
                for j in frames:
                    enc.write(j)
                err = enc.close()
            except Exception as exc:  # noqa: BLE001 - the picture and the long video still have it
                err = str(exc)
            if err:
                path.unlink(missing_ok=True)
                log.info("crossing clip %s: %s", path.name, err)
                continue
            rel = path.relative_to(self.dir).as_posix()
            with self._lock:
                ev = next((e for e in self.index["events"] if e.get("id") == eid), None)
                if ev is not None:
                    ev["clip"] = rel
            if ev is not None:
                self._sidecar(ev)
                self._save_index()
            log.info("crossing clip: %s (%d frames)", rel, len(frames))

    @staticmethod
    def _on_guide_star(ev: dict, info: dict, size: tuple[int, int], radius_px: float = 12.0) -> bool:
        """A track with an end (or its middle) on the guide star: the star jumping, not a passing object (under a
        cloud a false "meteor" or "aircraft" can start on the guide star). ``ev`` is at half the picture's
        size; the star is in guide-camera pixels."""
        star, src_w = info.get("star_xy"), info.get("src_width")
        if not star or not src_w or not size[0]:
            return False
        k = size[0] / float(src_w)
        sx, sy = float(star[0]) * k, float(star[1]) * k
        pts = [(ev[a] * 2, ev[b] * 2) for a, b in (("x0", "y0"), ("x1", "y1"), ("x", "y")) if a in ev and b in ev]
        return any(math.hypot(x - sx, y - sy) <= radius_px for x, y in pts)

    def _still(self, t: float, info: dict) -> bool:
        """The mount held still for this frame and the one before: no slew during either exposure. Stars
        trail while it slews (Home and flip slews can give 'meteors' and a geostationary 'match');
        the mount's slewing flag can lag the frame, so where it points is compared too."""
        exp_s = max(0.5, float(info.get("exposure_ms") or 1000) / 1000.0)
        if self.busy and self._safe(self.busy):
            self._still_after = t + 2 * exp_s + 2.0
        try:
            pos = self.pointing() if self.pointing else None
        except Exception:  # noqa: BLE001 - unknown: rely on the slewing flag
            pos = None
        if pos and "ra_hours" in pos and "dec_deg" in pos:
            last, self._last_pos = self._last_pos, (float(pos["ra_hours"]), float(pos["dec_deg"]))
            if last:
                dra = (self._last_pos[0] - last[0] + 12) % 24 - 12
                moved = math.hypot(dra * 15 * math.cos(math.radians(last[1])), self._last_pos[1] - last[1])
                if moved > 0.05:
                    self._still_after = t + 2 * exp_s + 2.0
        return t > self._still_after

    @staticmethod
    def _safe(f: Callable[[], bool]) -> bool:
        try:
            return bool(f())
        except Exception:  # noqa: BLE001 - unknown: assume still
            return False

    def _stamp_font(self, height: int):
        if self._font is None:
            from PIL import ImageFont  # noqa: PLC0415
            try:
                self._font = ImageFont.load_default(size=max(12, height // 40))
            except TypeError:   # Pillow without FreeType
                self._font = ImageFont.load_default()
        return self._font

    def _event(self, frame, ev: dict, t: float, info: dict, size: tuple[int, int]) -> None:
        from PIL import ImageDraw  # noqa: PLC0415

        assert self._cur is not None
        ev = {**ev, **{k: ev[k] * 2 for k in ("x", "y", "x0", "y0", "x1", "y1") if k in ev}}   # found at half size
        if "x0" in ev:   # the ring around the streak itself (the brightness-weighted centre can lean to one end)
            ev["x"], ev["y"] = (ev["x0"] + ev["x1"]) / 2, (ev["y0"] + ev["y1"]) / 2
        x, y, r = ev["x"], ev["y"], ev["length"] * 2
        snap = frame.copy()
        ImageDraw.Draw(snap).ellipse((x - r * 0.6 - 8, y - r * 0.6 - 8, x + r * 0.6 + 8, y + r * 0.6 + 8),
                                     outline=(255, 170, 40), width=2)
        day = Path(self._cur["path"]).parent
        (day / "events").mkdir(parents=True, exist_ok=True)
        name = f"event_{time.strftime('%Y%m%d_%H%M%S', time.localtime(t))}.jpg"
        rel = (day / "events" / name).relative_to(self.dir).as_posix()
        video_s = round(self._cur["frames"] / self.settings.fps, 1)
        e = {"id": name[6:-4], "utc": _utc(t), "file": rel, "video": self._cur["rel"], "video_s": video_s,
             "length_px": round(ev["length"] * 2), "angle_deg": ev["angle"], "x": round(x), "y": round(y),
             "state": str(info.get("state") or ""), "kind": "unknown", "label": "streak", "faint": bool(ev.get("faint")),
             # kept so it can be worked out again later (newer satellite orbits, a fix)
             "px": {k: ev[k] for k in ("x0", "y0", "x1", "y1", "dashed", "flare", "touches_edge") if k in ev},
             "size": list(size), "geom": {k: info.get(k) for k in ("exposure_ms", "pixel_scale", "src_width", "cal")}}
        try:
            pos = self.pointing() if self.pointing else {}
        except Exception:  # noqa: BLE001 - mount unknown
            pos = {}
        if pos and "ra_hours" in pos:
            e["pointing"] = {"ra_hours": pos["ra_hours"], "dec_deg": pos["dec_deg"]}
        wcs = self._solve_picture(frame, t, size, e.get("pointing"), info)
        if wcs:
            e["geom"]["wcs"] = wcs
            info = {**info, "wcs": wcs}
        self._classify(e, ev, info, size, t)
        # saved once it is known what it was: the picture carries that itself (a meteor passes too
        # fast to pause on; copied to the NAS or opened on a computer, the snapshot should still say what it was)
        snap.save(day / "events" / name, "JPEG", quality=90, exif=_exif(e))
        if not e.get("continues"):   # a short video of it, made once the seconds after have passed
            with self._lock:
                self._clips_due.append((t, e["id"], day / "events" / (name[:-4] + ".mp4")))
        self._sidecar(e)
        with self._lock:
            self.index["events"].append(e)
            del self.index["events"][:-500]
        self._save_index()
        log.info("guide camera: %s at %s (%d px streak%s): %s", e["label"], e["utc"], e["length_px"],
                 f", {e['speed_deg_s']} deg/s" if e.get("speed_deg_s") else "", rel)
        if self.on_event is not None:
            try:
                self.on_event(dict(e), t)
            except Exception:  # noqa: BLE001 - recording goes on whatever the guard does
                log.exception("crossing hook")

    def _solve_picture(self, picture, t: float, size: tuple[int, int], pointing: dict | None, info: dict,
                       path: Path | None = None) -> dict | None:
        """The guide picture's own plate solve as a sky map (transients.solved_wcs), or None (no solver, too few
        stars: then PHD2's calibration angles are used). A solve is reused for 10 min while the mount points the
        same way (a dither moves it far less than 0.05 deg); a new target or a rotator turn means a slew first."""
        if self.solver is None:
            return None
        from .transients import solved_wcs  # noqa: PLC0415
        here = (float(pointing["ra_hours"]), float(pointing["dec_deg"])) if pointing and "ra_hours" in pointing else None
        c = self._wcs_cache
        if path is None and c and here and t - c[0] < WCS_REUSE_S and c[2] == tuple(size) \
                and abs(c[1][0] - here[0]) * 15 * math.cos(math.radians(here[1])) < 0.05 and abs(c[1][1] - here[1]) < 0.05:
            return c[3]
        src_w, scale = info.get("src_width"), info.get("pixel_scale")
        k = float(src_w) / size[0] if isinstance(src_w, (int, float)) and src_w else 1.0
        fov = size[1] * k * float(scale) / 3600.0 if isinstance(scale, (int, float)) and scale > 0 else 0.0
        tmp = None
        try:
            if path is None:
                tmp = self.dir / ".solve.jpg"
                picture.save(tmp, "JPEG", quality=92)
                path = tmp
            sol = self.solver(path, here[0] * 15.0 if here else None, here[1] if here else None, 5.0, fov)
            wcs = solved_wcs(sol, size, datetime.fromtimestamp(t, timezone.utc))
        except Exception as exc:  # noqa: BLE001 - not solved: PHD2's angles instead
            log.info("guide picture not plate solved: %s", exc)
            return None
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        if wcs and here:
            self._wcs_cache = (t, here, tuple(size), wcs)
        return wcs

    def _classify(self, e: dict, ev: dict, info: dict, size: tuple[int, int], t: float) -> None:
        if self.classifier is None:
            return
        try:
            c = self.classifier.classify(ev, info, tuple(size), e.get("pointing") or {}, t)
            upd = c.pop("update", None)
            e.update(c)
            self.classifier.remember_id(e["id"])
            if upd:   # this continues an earlier streak: that one was the same object
                with self._lock:
                    for old in self.index["events"]:
                        if old.get("id") == upd["id"]:
                            old.update({k: v for k, v in upd.items() if k != "id"}, continued_by=e["id"])
                            for k in ("shower", "speed_min_deg_s", "entry", "entry_most"):   # not a meteor after all
                                old.pop(k, None)
                            self._relabel(old)
                e["continues"] = upd["id"]
        except Exception:  # noqa: BLE001 - the picture is kept even if the sums fail
            log.exception("classifying a streak")

    def events_between(self, t0: float, t1: float) -> list[str]:
        """Streaks seen between two unix times, one short line each (for a main camera frame's FITS header).
        Events found after that frame was written are not in it."""
        from .transients import brief  # noqa: PLC0415
        out = []
        with self._lock:
            events = list(self.index["events"])
        for e in events:
            try:
                t = datetime.fromisoformat(str(e["utc"]).replace("Z", "+00:00")).timestamp()
            except (KeyError, ValueError):
                continue
            if t0 <= t <= t1 + 1.0 and e.get("kind") != "static":
                out.append(brief(e))
        return out

    def _sidecar(self, e: dict) -> None:
        """Everything known about an event, in a .json beside its picture (it travels with it)."""
        try:
            from .transients import describe  # noqa: PLC0415
            write_atomic((self.dir / e["file"]).with_suffix(".json"),
                         json.dumps({"summary": describe(e), **e}, indent=1, default=str) + "\n")
        except Exception as exc:  # noqa: BLE001 - the picture and the index have it anyway
            log.info("event sidecar %s: %s", e.get("file"), exc)

    def _relabel(self, e: dict) -> None:
        """An event worked out again: its sidecar, and its picture's metadata without re-compressing it."""
        self._sidecar(e)
        try:
            set_jpeg_exif(self.dir / e["file"], _exif(e))
        except Exception as exc:  # noqa: BLE001 - the sidecar has it
            log.info("event picture metadata %s: %s", e.get("file"), exc)

    def reclassify(self, info: dict | None = None, pointing: dict | None = None, only_unknown: bool = False,
                   solve: bool = True) -> dict:
        """Work out again what each kept streak was, oldest first (so streaks in following frames join up).
        Events from before their pointing and geometry were kept use ``pointing`` and ``info`` (the guide
        camera's geometry now) instead; their ends come from the centre, length and angle."""
        if self.classifier is None:
            raise DeviceError("no classifier")
        with self._lock:
            events = sorted(self.index["events"], key=lambda e: e["utc"])
        self.classifier._last = None  # noqa: SLF001 - start afresh
        done = 0
        for e in events:
            e.setdefault("id", Path(e.get("file", "")).stem.replace("event_", "") or e["utc"])   # kept before ids
            if only_unknown and e.get("kind") not in (None, "unknown"):
                continue
            px = dict(e.get("px") or {})
            if "x0" not in px:
                a, half = math.radians(e.get("angle_deg", 0.0)), e.get("length_px", 0) / 2
                px.update(x0=e["x"] - half * math.cos(a), y0=e["y"] - half * math.sin(a),
                          x1=e["x"] + half * math.cos(a), y1=e["y"] + half * math.sin(a))
            t = datetime.fromisoformat(e["utc"].replace("Z", "+00:00")).timestamp()
            px.setdefault("x", (px["x0"] + px["x1"]) / 2)
            px.setdefault("y", (px["y0"] + px["y1"]) / 2)
            geom = e.get("geom") or info or {}
            f = self.dir / e.get("file", "")
            if solve and not geom.get("wcs") and f.is_file():   # kept pictures solved afresh
                wcs = self._solve_picture(None, t, tuple(e.get("size") or (640, 480)), e.get("pointing") or pointing,
                                          geom, path=f)
                if wcs:
                    geom = e["geom"] = {**geom, "wcs": wcs}
            if not e.get("pointing") and pointing:
                e["pointing"] = {"ra_hours": float(pointing["ra_hours"]), "dec_deg": float(pointing["dec_deg"])}
            for k in ("continues", "continued_by", "satellite", "aircraft", "shower", "update"):
                e.pop(k, None)
            self._classify(e, px, geom, tuple(e.get("size") or (640, 480)), t)
            if (self.dir / e.get("file", "")).is_file():
                self._relabel(e)
            done += 1
        self._save_index()
        return {"events": done, "kinds": {k: sum(1 for e in events if e.get("kind") == k)
                                          for k in {e.get("kind") for e in events}}}

    # --------------------------------------------------------------- files
    def _open(self, t: float, size: tuple[int, int]) -> None:
        if not self.ffmpeg:
            raise DeviceError("ffmpeg is not installed (sudo apt install ffmpeg)")
        self._clean()   # first: it removes empty folders, and the new one is empty until ffmpeg writes
        lt = time.localtime(t)
        day = self.dir / time.strftime("%Y-%m-%d", lt)
        day.mkdir(parents=True, exist_ok=True)
        path = day / f"guide_{time.strftime('%Y%m%d_%H%M%S', lt)}.mp4"
        self._enc = (_Ffmpeg(self.ffmpeg, path, self.settings.fps, self.settings.crf) if self._encoder is None
                     else self._encoder(path, self.settings.fps))
        rel = path.relative_to(self.dir).as_posix()
        self._cur = {"path": str(path), "rel": rel, "start": t, "last": t, "frames": 0, "size": list(size)}
        log.info("guide recording: %s", rel)

    def _close(self) -> None:
        enc, cur = self._enc, self._cur
        self._enc, self._cur = None, None
        if enc is None or cur is None:
            return
        err = enc.close()
        if err:
            self.error = f"guide recording: ffmpeg: {err}"
            log.warning("guide recording %s: %s", cur["rel"], err)
        path = Path(cur["path"])
        if cur["frames"] == 0:
            path.unlink(missing_ok=True)
            return
        with self._lock:
            self.index["files"][cur["rel"]] = {"start_utc": _utc(cur["start"]), "end_utc": _utc(cur["last"]),
                                               "frames": cur["frames"], "fps": self.settings.fps}
        self._save_index()

    def _save_index(self) -> None:
        with self._lock:
            text = json.dumps(self.index, indent=1) + "\n"
        write_atomic(self.index_file, text)

    def _clean(self) -> None:
        """Oldest recordings first: past keep_days, then until the folder fits max_gb. Not the open file."""
        s, now = self.settings, self.clock()
        if not self.dir.exists():
            return
        files = sorted((p for p in self.dir.rglob("*") if p.is_file()), key=lambda p: p.stat().st_mtime)
        keep = {self._cur["path"]} if self._cur else set()
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if str(p) in keep:
                continue
            old = now - p.stat().st_mtime > s.keep_days * 86400
            if not old and total <= s.max_gb * 1e9:
                break
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
            rel = p.relative_to(self.dir).as_posix()
            with self._lock:
                self.index["files"].pop(rel, None)
                self.index["events"] = [e for e in self.index["events"] if e["file"] != rel]
        for d in sorted((d for d in self.dir.rglob("*") if d.is_dir()), reverse=True):
            try:
                d.rmdir()   # only when empty
            except OSError:
                pass

    def clip(self, minutes: float = 3.0, fps: int | None = None) -> dict:
        """A video of the last ``minutes`` of guide frames, now (from the frames kept in memory)."""
        if not 0.1 <= minutes <= RECENT_S / 60:
            raise ConfigError(f"a clip is 0.1-{RECENT_S // 60} minutes")
        fps = int(fps or self.settings.fps)
        if not 1 <= fps <= 60:
            raise ConfigError("fps 1-60")
        now = self.clock()
        with self._lock:
            frames = [(t, j) for t, j in self._recent if t >= now - minutes * 60]
        if not frames:
            why = "recording is off" if not self.settings.enabled else "PHD2 has not been taking exposures"
            raise ConfigError(f"no guide frames from the last {minutes:g} min ({why})")
        if not self.ffmpeg:
            raise DeviceError("ffmpeg is not installed (sudo apt install ffmpeg)")
        out = self.dir / "Clips"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"clip_{time.strftime('%Y%m%d_%H%M%S', time.localtime(frames[-1][0]))}_{minutes:g}min.mp4"
        enc = _Ffmpeg(self.ffmpeg, path, fps, self.settings.crf) if self._encoder is None else self._encoder(path, fps)
        for _, j in frames:
            enc.write(j)
        err = enc.close()
        if err:
            path.unlink(missing_ok=True)
            raise DeviceError(f"making the clip: {err}")
        rel = path.relative_to(self.dir).as_posix()
        with self._lock:
            self.index["files"][rel] = {"start_utc": _utc(frames[0][0]), "end_utc": _utc(frames[-1][0]),
                                        "frames": len(frames), "fps": fps, "clip": True}
        self._save_index()
        log.info("guide clip: %s (%d frames, %s to %s)", rel, len(frames), _utc(frames[0][0]), _utc(frames[-1][0]))
        return {"path": rel, "frames": len(frames), "start_utc": _utc(frames[0][0]), "end_utc": _utc(frames[-1][0]),
                "seconds": round(len(frames) / fps, 1), "size": path.stat().st_size}

    # ----------------------------------------------------------- the page
    def path_of(self, rel: str) -> Path:
        """A recording or event picture, by its path in the folder (nothing outside it)."""
        p = (self.dir / rel).resolve()
        if self.dir.resolve() not in p.parents or not p.is_file() or p.suffix not in (".mp4", ".jpg"):
            raise ConfigError("no such recording")
        return p

    def delete(self, rel: str) -> dict:
        p = self.path_of(rel)
        if self._cur and Path(self._cur["path"]).resolve() == p:
            raise ConfigError("that file is being recorded now")
        p.unlink()
        if p.suffix == ".jpg":
            p.with_suffix(".json").unlink(missing_ok=True)
        with self._lock:
            self.index["files"].pop(rel, None)
            self.index["events"] = [e for e in self.index["events"] if e.get("file") != rel and e.get("video") != rel]
        self._save_index()
        return self.status()

    def brief(self) -> dict:
        """For the status sent every second: no folder listing."""
        cur = self._cur
        return {"state": self._state(), "events": sum(1 for e in self.index["events"] if e.get("kind") != "static"),
                "last_event_utc": self.index["events"][-1]["utc"] if self.index["events"] else "",
                "current": {"frames": cur["frames"], "seconds": round(cur["last"] - cur["start"])} if cur else None}

    def _state(self) -> str:
        return ("off" if not self.settings.enabled else "error" if not self.ffmpeg or self.error
                else "parked" if self.parked and self._safe(self.parked)
                else "recording" if self._cur else "waiting")

    def status(self) -> dict:
        cur = self._cur
        recs = []
        if self.dir.exists():
            for p in sorted(self.dir.glob("*/guide_*.mp4"), reverse=True)[:100]:
                rel = p.relative_to(self.dir).as_posix()
                st = p.stat()
                meta = self.index["files"].get(rel, {})
                now = bool(cur and cur["rel"] == rel)
                frames = cur["frames"] if now else meta.get("frames")
                recs.append({"path": rel, "size": st.st_size, "recording": now, "frames": frames,
                             "start_utc": _utc(cur["start"]) if now else meta.get("start_utc", _utc(st.st_mtime)),
                             "end_utc": _utc(cur["last"]) if now else meta.get("end_utc"),
                             "events": sum(1 for e in self.index["events"] if e.get("video") == rel)})
        clips = []
        for p in sorted((self.dir / "Clips").glob("clip_*.mp4"), reverse=True)[:50] if self.dir.exists() else []:
            rel = p.relative_to(self.dir).as_posix()
            meta = self.index["files"].get(rel, {})
            clips.append({"path": rel, "size": p.stat().st_size, "frames": meta.get("frames"),
                          "start_utc": meta.get("start_utc", _utc(p.stat().st_mtime)), "end_utc": meta.get("end_utc")})
        with self._lock:
            recent = (round(self._recent[-1][0] - self._recent[0][0]) if len(self._recent) > 1 else 0, len(self._recent))
        shown = [e for e in self.index["events"] if e.get("kind") != "static"]   # lights near the scope: hidden
        return {"settings": asdict(self.settings), "state": self._state(), "clips": clips,
                "recent": {"seconds": recent[0], "frames": recent[1], "max_minutes": RECENT_S // 60},
                "error": "ffmpeg is not installed (sudo apt install ffmpeg)" if not self.ffmpeg else self.error,
                "current": {"path": cur["rel"], "frames": cur["frames"], "start_utc": _utc(cur["start"]),
                            "seconds": round(cur["last"] - cur["start"])} if cur else None,
                "recordings": recs, "events": list(reversed(shown[-100:])),
                "total_mb": round(sum(r["size"] for r in recs) / 1e6, 1), "dropped": self.dropped}
