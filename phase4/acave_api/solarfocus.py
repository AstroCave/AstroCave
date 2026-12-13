"""Focus on the Sun (or the Moon): no stars, so the sharpness of the disk's edge and surface decides.

Night autofocus measures star sizes (autofocus.py). The Sun has none, but its limb, sunspots and granulation are
sharpest at focus. Live video is used: many short frames a second, so at every focuser position the best frames can
be kept and the seeing's blur mostly ridden out ("lucky" frames). The exposure is metered on the disk first and then
held, so a change in brightness cannot pass for a change in sharpness.

Sharpness of a frame: one over the width of the disk's edge (10 % to 90 % of the brightness step, the median round
the rim), which brightness, thin cloud and exposure do not change. That width (35 px at focus) is mostly
limb darkening, which focus does not change: near focus it moved 1.5 px over 1000 steps, where the limb's steepest
slope and a sunspot changed by half over 300 (a spot focused by eye agreed). Now the wide pass scores the limb's
steepest slope (one over the width of its steepest part), and with a sunspot in view the fine passes zoom onto the
spot at full resolution and score its edges. At each position the SCORE_PCT percentile of
FRAMES frames is kept (frames dimmed by cloud dropped); a wide pass (COARSE_X times the fine step) finds the region,
a fine pass the best; a curve that does not clearly bottom out leaves the focuser where it was.

Lucky focus (sunspot focus curves can be flat inside the seeing). The fine passes are where the seeing misleads: one gust at one point bends
the curve. With ``lucky`` (the default) each fine-pass point is a burst of LUCKY_FRAMES frames scored by its sharpest
LUCKY_KEEP share (the moments of good seeing, as lucky imaging keeps), and the pass is walked out and back (every point
twice, the second time in reverse order). The two looks at a point differ only by the seeing's change between them,
so the seeing's trend through the pass is measured from them (a share per second, fitted over all the points) and each
look is corrected for it before the looks are averaged: seeing that slowly worsens or improves through the pass then
cannot tilt the curve (in the tests a one-way walk was pulled ~40 steps towards its start, out and back corrected ~7). The frames are resampled (bootstrap) to give the
answer a +/- in focuser steps; when that is wider than the pass's step, one more out-and-back walk is made. Every lucky
move arrives from below (backlash), the way back included.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from .camera import _utc
from .livevideo import full_res

log = logging.getLogger(__name__)

FRAMES = 20  # frames scored at each focuser position
SCORE_PCT = 90  # the sharpest tenth: seeing blurs the rest
CLOUD_DIM = 0.85  # a frame dimmer than this share of the brightest at the position: cloud, dropped
NEAR_X = 2    # a refocus near a known focus scans this many fine steps apart (not COARSE_X)
COARSE_X = 5  # the first pass: this many times the fine step (wide: day focus here was 1000 steps from night's)
SETTLE_S = 0.6  # after a move: frames from before it arrived are dropped
FRAME_TIMEOUT_S = 30.0  # a busy Pi (video, satellite checks) analysed a frame a second or less
FLAT_RATIO = 1.15  # best/worst score below this: the scan saw no focus change, so the step was too small
MAX_WIDEN = 3  # the step doubles at most this many times
FALLBACK_STEP_FRACTION = 0.002  # no night autofocus to go by: a step of this share of the focuser's travel
LIVE_EVERY_S = 0.5  # the live edge meter (focusing by hand): one frame this often, while the page shows it
LIVE_FRAMES = 8  # its reading at a focuser position: from this many frames, as a run's points are (SCORE_PCT)
LIVE_POINTS = 30  # positions measured by hand kept for the graph
SPOT_MIN = 0.08  # a sunspot: at least this much darker than the disk around it (measured: 0.41 at focus, 0.08 at
#                  400 steps off with 20 cm at f/7)
SPOT_TRACK_PX = 40  # in the zoom the spot is looked for this near (colour cells) where it was (it drifts slowly)
LUCKY_FRAMES = 30  # lucky focus: frames in each look at a fine-pass point
LUCKY_KEEP = 0.2  # ... scored by the mean of their sharpest fifth
LUCKY_VISITS = 2  # ... each point looked at this many times, walking out and back
LUCKY_MORE = 1  # ... extra out-and-back walks when the answer's +/- is wider than the step
LUCKY_BOOT = 200  # ... resamplings of the frames for the +/-
SPOT_WIN = 6  # its edges: measured in a window this far round its darkest point (pixels of one colour cell; the zoom
#               uses every sensor pixel, twice as many)


@dataclass
class FocusSettings:
    """Per rig (a small solar scope on a 5 V EAF: the scan's 1000-step points went far past focus, ~900, and its
    long moves while the video streamed dropped the camera and the focuser off USB).
    ``coarse_step``: the wide pass's spacing (0: five times the night autofocus's step, as before).
    ``span``: the scan stays this many steps either side of where it started (0: anywhere on the focuser).
    ``quiet_moves``: the video stops while the focuser moves and starts again after (moves with an idle camera were
    clean there).
    ``lucky``: the fine passes as lucky focus (bursts scored by their sharpest frames, walked out and back)."""
    coarse_step: int = 0
    span: int = 0
    quiet_moves: bool = False
    lucky: bool = True

    def check(self) -> None:
        if self.coarse_step < 0 or self.span < 0:
            raise ConfigError("coarse_step and span are 0 (automatic) or more")
        if self.span and self.coarse_step and self.span < self.coarse_step:
            raise ConfigError("span must be at least one coarse step")


def first_step(af) -> int:
    """The focuser step to start with: the night autofocus's, once it has worked here; else a small share of the
    focuser's travel (a scan then widens itself until sharpness changes)."""
    if any(h.get("position") is not None for h in getattr(af, "history", []) or []):
        return int(af.settings.step)
    top = af.focuser.status().get("max")
    return max(5, int(round((float(top) if top else 50000.0) * FALLBACK_STEP_FRACTION)))


def limb_width(img: np.ndarray) -> tuple[float, float] | None:
    """The width of the disk's edge in pixels (10 % to 90 % of the step, median round the rim) and the disk's
    brightness, or None without a whole disk. Under thin cloud and midday seeing this gave a clean
    curve (45 -> 25 px over 3000 focuser steps) where a gradient score did not."""
    a = np.asarray(img, float)
    bg, top = np.percentile(a, 5), np.percentile(a, 97)
    if top - bg < 20:
        return None
    m = a > bg + 0.5 * (top - bg)
    ys, xs = np.nonzero(m)
    if xs.size < 500:
        return None
    cx, cy, r = xs.mean(), ys.mean(), float(np.sqrt(xs.size / np.pi))
    band = max(12.0, 0.3 * r)   # wide enough for a badly defocused edge
    d = np.arange(r - band, r + band, 0.5)
    widths = []
    for ang in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        px, py = cx + d * np.cos(ang), cy + d * np.sin(ang)
        ok = (px >= 0) & (px < a.shape[1] - 1) & (py >= 0) & (py < a.shape[0] - 1)
        if ok.sum() < len(d) * 0.9:
            continue   # this part of the rim is off the frame
        prof, dd = a[py[ok].astype(int), px[ok].astype(int)], d[ok]
        n = max(4, len(prof) // 8)
        inner, outer = float(np.median(prof[:n])), float(np.median(prof[-n:]))
        if inner - outer < 20:
            continue
        f = (prof - outer) / (inner - outer)
        i90, i10 = np.nonzero(f < 0.9)[0], np.nonzero(f < 0.1)[0]
        if i90.size:   # an edge too blurred to fall to 10 % in the strip: at least this wide (far from focus)
            widths.append(float((dd[i10[0]] if i10.size else dd[-1]) - dd[i90[0]]))
    if len(widths) < 20:
        return None
    return float(np.median(widths)), float(top)


def _disk(a: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """The disk's middle, radius, the dark sky and the bright disk level, or None. (Levels from every 4th pixel:
    the full-frame percentiles were a fifth of a frame's time on the Pi.)"""
    bg, top = np.percentile(a[::4, ::4], (5, 97))
    if top - bg < 20:
        return None
    ys, xs = np.nonzero(a > bg + 0.5 * (top - bg))
    if xs.size < 500:
        return None
    return float(xs.mean()), float(ys.mean()), float(np.sqrt(xs.size / np.pi)), float(bg), float(top)


def limb_slope(img: np.ndarray) -> tuple[float, float] | None:
    """The limb's steepest slope (a share of the edge's brightness step per pixel, the median round the rim) and the
    disk's brightness, or None without a whole disk. One over it is the width of the edge's steep part: about 5 px at
    focus, where the 10-90 % width (limb_width) is mostly limb darkening."""
    a = np.asarray(img, float)
    dk = _disk(a)
    if dk is None:
        return None
    cx, cy, r, bg, top = dk
    d = np.arange(r - max(12.0, 0.12 * r), r + max(12.0, 0.12 * r), 0.5)
    slopes = []
    for ang in np.linspace(0, 2 * np.pi, 90, endpoint=False):
        px, py = cx + d * np.cos(ang), cy + d * np.sin(ang)
        if px.min() < 0 or py.min() < 0 or px.max() >= a.shape[1] - 1 or py.max() >= a.shape[0] - 1:
            continue   # this part of the rim is off the frame
        x0, y0 = px.astype(int), py.astype(int)
        fx, fy = px - x0, py - y0   # bilinear: a step of half a pixel along the radius
        prof = (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy) + a[y0 + 1, x0] * (1 - fx) * fy
                + a[y0 + 1, x0 + 1] * fx * fy)
        n = max(4, len(prof) // 10)
        if float(prof[:n].mean() - prof[-n:].mean()) < 10:   # (np.median: 1 ms a call on the Pi, 180 a frame)
            continue
        # a share of the whole disk's step (sky to bright disk) per pixel: brightness and cloud do not matter, and a
        # blur wider than this strip still lowers it (scaled by the strip's own step it stopped falling at ~12 px)
        slopes.append(float(-np.diff(prof).min()) / 0.5 / (top - bg))
    if len(slopes) < 20:
        return None
    return float(np.median(slopes)), top


def _box(a: np.ndarray, k: int) -> np.ndarray:
    """The mean of a k x k box round each pixel (k odd), the edges padded."""
    p = k // 2
    c = np.pad(a, p, mode="edge").cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def find_spot(img: np.ndarray, near: tuple[float, float] | None = None, least: float = SPOT_MIN,
              px: int = 1) -> dict | None:
    """The darkest sunspot: where the disk dips most below its surroundings, at least ``least`` (a share of them).
    With a whole disk, only well inside the limb; in a zoom (no limb), where the surroundings are bright disk, and
    within SPOT_TRACK_PX of ``near``. ``px``: image pixels per colour cell (2 in a full_res zoom).
    {x, y, depth, level} or None."""
    a = np.asarray(img, float)
    local = _box(a, 25 * px + (1 - px % 2))
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    dk = _disk(a)
    if dk is not None and dk[2] < 0.45 * min(a.shape):   # a whole disk in the frame
        cx, cy, r, _, top = dk
        ok = (xx - cx) ** 2 + (yy - cy) ** 2 < (0.92 * r) ** 2
    else:   # a zoom on the disk: no limb to stay inside, but the spot's surroundings must be bright disk
        top = float(np.percentile(a, 99))
        e = 12 * px
        ok = (local > 0.7 * top) & (xx >= e) & (yy >= e) & (xx < a.shape[1] - e) & (yy < a.shape[0] - e)
    if near is not None:
        ok &= (xx - near[0]) ** 2 + (yy - near[1]) ** 2 < (SPOT_TRACK_PX * px) ** 2
    if top < 20 or not ok.any():
        return None
    small = _box(a, 5 * px + (1 - px % 2))   # the spot's middle, not one dark pixel at its edge
    dip = np.where(ok, (local - small) / np.maximum(local, 1.0), -1.0)
    y, x = np.unravel_index(int(np.argmax(dip)), a.shape)
    if dip[y, x] < least:
        return None
    return {"x": int(x), "y": int(y), "depth": float(dip[y, x]), "level": float(local[y, x])}


def spot_sharpness(img: np.ndarray, spot: dict, px: int = 1) -> float:
    """How sharp a sunspot's edges are: the steepest brightness changes round it (95th percentile of the gradient in
    its window), a share of the disk's brightness there per pixel. Larger: sharper. ``px``: image pixels per colour
    cell (2 for a full_res zoom)."""
    a = np.asarray(img, float)
    y, x, r = spot["y"], spot["x"], SPOT_WIN * px
    win = a[max(0, y - r): y + r + 1, max(0, x - r): x + r + 1]
    gy, gx = np.gradient(win)
    return float(np.percentile(np.hypot(gx, gy), 95)) / max(spot["level"], 1.0)


def detail_sharpness(img: np.ndarray, px: int = 2, interior: bool = False) -> tuple[float, float] | None:
    """How sharp a zoomed patch of the Sun is, whatever it shows (there is not always a
    sunspot, but focus must still be exact): its steepest brightness changes (the mean of the top 0.3 % of the
    gradient over 2 pixels: a small sunspot's edge is under 1 % of the patch) as a share of the disk's brightness.
    ``interior``: only well inside the disk (the limb and sky masked out), so a sunspot near the limb is judged by its
    own edges. ``px``: image pixels per colour cell (2 in a full_res zoom). (score, disk level) or None."""
    a = np.asarray(img, float)
    level = float(np.percentile(a, 95))
    if level < 20:
        return None
    gy, gx = np.gradient(a, px)
    g = np.hypot(gx, gy)
    if interior:
        k = 25 * px + (1 - px % 2)
        inside = _box(a, k) > 0.85 * level        # well inside the disk: the limb's ramp and the sky are left out
        g = g[inside]
        if g.size < 2000:
            return None
    else:
        g = g.ravel()
    n = max(20, int(0.003 * g.size))
    return float(np.partition(g, g.size - n)[-n:].mean()) / level, level


def limb_point(img: np.ndarray, room: float = 0.12) -> tuple[float, float] | None:
    """A point on the limb for a zoom when there is no sunspot (fractions across and down the picture): of the limb
    points round the disk, the one with the most room to the picture's edges (at least ``room`` of the picture)."""
    a = np.asarray(img, float)
    dk = _disk(a)
    if dk is None:
        return None
    cx, cy, r, _, _ = dk
    h, w = a.shape
    best = None
    for ang in np.radians(np.arange(0, 360, 15)):
        x, y = cx + r * np.sin(ang), cy - r * np.cos(ang)
        margin = min(x / w, 1 - x / w, y / h, 1 - y / h)
        if best is None or margin > best[0]:
            best = (margin, x, y)
    if best is None or best[0] < room:
        return None
    return round(best[1] / w, 4), round(best[2] / h, 4)


def moon_point(img: np.ndarray, room: float = 0.12) -> tuple[float, float] | None:
    """Where the Moon shows the most detail (fractions across and down the picture), at least ``room`` from the
    picture's edges: the brightness changes summed over boxes a tenth of the picture across."""
    a = np.asarray(img, float)
    h, w = a.shape
    if float(np.percentile(a, 99)) < 20:
        return None
    gy, gx = np.gradient(a)
    k = max(5, (min(h, w) // 10) | 1)
    busy = _box(np.hypot(gx, gy), k)
    y0, y1, x0, x1 = int(room * h), int((1 - room) * h), int(room * w), int((1 - room) * w)
    if y1 <= y0 or x1 <= x0:
        return None
    sub = busy[y0:y1, x0:x1]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    if sub[iy, ix] <= 0:
        return None
    return round((x0 + ix + 0.5) / w, 4), round((y0 + iy + 0.5) / h, 4)


def sharpness(img: np.ndarray) -> float | None:
    """How sharp the disk is in one frame (larger: sharper): its limb's steepest slope. None without a disk."""
    ls = limb_slope(img)
    return ls[0] if ls else None


def scan_points(start: int, step: int, points: int, hi: int) -> list[int]:
    """The coarse scan round ``start``: ``points`` each way, ``step`` apart; points outside 0..hi are left out
    (clamped to 0 they could send the focuser from 702 to 0)."""
    return sorted({start + step * i for i in range(-points, points + 1) if 0 <= start + step * i <= hi})


@dataclass
class SolarFocusRun:
    id: str = ""
    state: str = "idle"  # running | done | failed | cancelled
    step: str = ""
    error: str = ""
    points: list[dict] = field(default_factory=list)
    result: dict = field(default_factory=dict)
    started_utc: str = ""
    finished_utc: str = ""


class SolarFocus:
    def __init__(self, video, af, suncentre, active: Callable[[], bool], sleep=time.sleep,
                 moon: Callable[[], bool] = lambda: False, settings_path: Path | None = None) -> None:
        self.settings_path = settings_path
        self.settings = self._load()
        self.moon = moon   # the scope is on the Moon (lunar tracking): focus on its craters
        self.on_done: Callable[[dict], None] | None = None   # a good Sun focus (the Sun watch keeps it)
        self._moon = False
        self._near = False
        self.video, self.af, self.centre, self.active, self.sleep = video, af, suncentre, active, sleep
        self.run = SolarFocusRun()
        self._scores: list[float] | None = None   # collecting while a list
        self._after = 0.0
        self._cancel = threading.Event()
        self._spread = 0.0
        # the live meter: the edge width now, and positions measured while focusing by hand
        self.live: dict = {}
        self.manual: list[dict] = []
        self._live_wanted = self._live_at = 0.0
        self._live_pos: float | None = None
        self._live_w: list[float] = []
        self.mode = "limb"   # what a run scores now: "limb" (the limb's steepest slope) or "detail" (in the zoom)
        self._interior = False   # in the zoom: a sunspot's own edges only (the limb masked out)
        self._spot: tuple[float, float] | None = None   # where the spot was in the last frame (plane pixels)
        self.last_plane: tuple[np.ndarray, str] | None = None   # the newest frame's colour plane, and its field
        self._kept: list[float] = []   # the last look's frame scores (cloud dropped)
        self._looks: dict[int, list[tuple[float, list[float]]]] = {}   # lucky focus: each point's looks (time, frames)
        self._clock = time.monotonic

    def start(self, confirm: bool, near: bool = False) -> SolarFocusRun:
        if not confirm:
            raise DeviceError("focusing moves the focuser: it needs confirming")
        self._moon = bool(self.moon()) and not self.active()
        if not self.active() and not self._moon:
            raise DeviceError("focusing on the Sun needs solar mode (confirm the solar filter first); "
                              "on the Moon, go to it with Moon tracking first")
        if self.run.state == "running":
            raise DeviceError("already focusing")
        if self.af.run_state.state == "running":
            raise DeviceError("an autofocus is running")
        if self.af.focuser.status().get("position") is None:
            raise DeviceError("the focuser has not reported its position")
        self._near = bool(near)
        self._cancel.clear()
        self._af_cancel_clear()   # a stopped run left it set: this run's moves would give up at once
        self.manual = []   # a new curve: the hand-measured points belonged to the last
        self.run = SolarFocusRun(uuid.uuid4().hex[:8], "running", "starting", started_utc=_utc())
        threading.Thread(target=self._run, args=(self.run,), name="solar-focus", daemon=True).start()
        return self.run

    def _load(self) -> FocusSettings:
        try:
            if self.settings_path is not None and self.settings_path.exists():
                fs = FocusSettings(**json.loads(self.settings_path.read_text()))
                fs.check()
                return fs
        except (OSError, ValueError, TypeError, ConfigError) as exc:
            log.warning("solar focus: settings not read (%s): defaults", exc)
        return FocusSettings()

    def update_settings(self, changes: dict) -> dict:
        known = {f.name for f in fields(FocusSettings)}
        bad = sorted(set(changes) - known)
        if bad:
            raise ConfigError(f"unknown setting(s): {', '.join(bad)}")
        if self.run.state == "running":
            raise DeviceError("not while focusing")
        d = {**asdict(self.settings), **changes}
        def flag(v) -> bool:
            return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "on", "yes")
        try:
            new = FocusSettings(coarse_step=int(float(d["coarse_step"])), span=int(float(d["span"])),
                                quiet_moves=flag(d["quiet_moves"]), lucky=flag(d["lucky"]))
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"bad setting: {exc}") from exc
        new.check()
        self.settings = new
        if self.settings_path is not None:
            tmp = self.settings_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(new)) + "\n")
            os.replace(tmp, self.settings_path)
        return asdict(new)

    def _move(self, position: int, approach: bool) -> None:
        """The focuser to ``position`` (the night autofocus's moves, backlash and all); with ``quiet_moves`` the video
        stops first and starts again as it was once the focuser has stopped."""
        if not self.settings.quiet_moves or not self.video.state.get("on"):
            self.af._move(position, approach=approach)   # noqa: SLF001
            return
        v = dict(self.video.state)
        self.video.stop(wait=True)
        try:
            self.af._move(position, approach=approach)   # noqa: SLF001
        finally:
            fld, at = v.get("field") or "centre", v.get("at")
            if fld == "zoom" and not at:
                fld = "centre"
            self.video.start(float(v["exposure_ms"]), v.get("gain"), fld, auto=bool(v.get("auto")),
                             at=tuple(at) if fld == "zoom" and at else None)
            self.video.watching()

    def stop(self) -> None:
        """Stop now (waiting for the focuser's move to finish, up to 20 s, looked ignored): the
        move under way is cut short too, and the run then takes the focuser back to where it started."""
        if self.run.state != "running":
            return
        self._cancel.set()
        self.run.step = "stopping: the focuser goes back to where focusing started"
        af_cancel = getattr(self.af, "_cancel", None)
        if af_cancel is not None:
            af_cancel.set()   # the autofocus's move loop (shared) gives up at its next look
        try:
            self.af.focuser.abort()
        except Exception as exc:  # noqa: BLE001 - the move loop stops it anyway
            log.info("solar focus: focuser abort: %s", exc)

    def _af_cancel_clear(self) -> None:
        af_cancel = getattr(self.af, "_cancel", None)
        if af_cancel is not None:
            af_cancel.clear()

    def status(self, live: bool = False) -> dict:
        """The run; with ``live`` (the page's focus window is open) the edge meter runs for the next few seconds."""
        now = time.monotonic()
        if live:
            self._live_wanted = now + 5.0
        return {**asdict(self.run), "live": self.live if now < self._live_wanted else {}, "manual": self.manual,
                "settings": asdict(self.settings)}

    # ------------------------------------------------------------------ frames
    def video_frame(self, data: bytes, w: int, h: int, binning: int, fld: str, *_more) -> None:
        if fld == "centre":   # for finding a sunspot to zoom onto
            self.last_plane = (np.frombuffer(data, np.uint8).reshape(h, w)[::2, ::2], fld)
        scores = self._scores   # the list being filled now (it may be closed while this frame is scored)
        if scores is None:
            if time.monotonic() < self._live_wanted and self.run.state != "running":
                self._live_frame(data, w, h, binning, fld)
            return
        if time.monotonic() < self._after:
            return
        raw = np.frombuffer(data, np.uint8).reshape(h, w)
        # one colour of a Bayer frame (no mosaic edges); in the zoom every sensor pixel, the phases balanced
        img = full_res(raw)[0] if fld == "zoom" else raw[::2, ::2]
        sc = self._frame_score(img, fld)
        if sc is not None:
            scores.append(sc)

    def _frame_score(self, img: np.ndarray, fld: str) -> tuple[float, float] | None:
        """(sharpness, brightness) of one frame as the run scores now: the spot's edges in the zoom, else the limb."""
        if self._moon and self.mode == "limb":
            # the Moon is seldom a whole disk: the limb's slope round a circle does not fit a crescent or a half Moon.
            # Its craters and the limb are sharp detail across the field: the same measure as the zoom's
            return detail_sharpness(img, 1)
        if self.mode == "detail":
            # The whole zoomed patch (a sunspot, or the limb when there is none), not a window round the
            # spot: on the rig the spot window put focus 90 steps from where the patch, spot or limb, agreed (34771,
            # 34759). There is not always a sunspot, but focus must still be exact
            return detail_sharpness(img, 2, interior=self._interior) if fld == "zoom" else None
        ls = limb_slope(img)
        return ls if ls else None

    def _live_frame(self, data: bytes, w: int, h: int, binning: int, fld: str = "centre") -> None:
        """The edge meter while focusing by hand: the edge width at the focuser's position now, measured as a run's
        points are (the sharp end of LIVE_FRAMES frames); each position measured is kept for the graph. In the zoom
        the sunspot's edge width instead (one over spot_sharpness): the graph starts again on a change."""
        now = time.monotonic()
        if now - self._live_at < LIVE_EVERY_S:
            return
        self._live_at = now
        fs = self.af.focuser.status()
        pos, moving = fs.get("position"), bool(fs.get("moving"))
        if pos is None:
            return
        if moving or pos != self._live_pos:   # a new position: frames from before it arrived do not count
            self._live_pos, self._live_w = (None if moving else pos), []
            self.live = {"position": pos, "moving": moving, "edge_px": None, "frames": 0, "measure": self._live_m()}
            return
        raw = np.frombuffer(data, np.uint8).reshape(h, w)
        moon = fld != "zoom" and self.moon()   # the Moon's whole field: its detail (a half Moon has no round limb)
        measure = "spot" if fld == "zoom" or moon else "limb"
        img = full_res(raw)[0] if fld == "zoom" else raw[::2, ::2]
        if measure != getattr(self, "_live_measure", measure):
            self.manual, self._live_w = [], []   # another measure: its own graph
        self._live_measure = measure
        if moon:
            ds = detail_sharpness(img, 1)
            width = 1.0 / max(ds[0], 1e-3) if ds else None
        elif measure == "spot":   # the zoom: its detail (spot, limb or surface), as the run's fine passes
            ds = detail_sharpness(img, 2, interior=True) or detail_sharpness(img, 2)   # a spot's own edges, else the limb
            width = 1.0 / max(ds[0], 1e-3) / 2 if ds else None   # in colour cells, as the limb
        else:
            ls = limb_slope(img)
            # in the centre field's units (a run's): a binned (whole) field's pixels are twice as wide
            width = 1.0 / max(ls[0], 1e-3) * binning if ls else None
        if width is None:
            return
        self._live_w = (self._live_w + [width])[-LIVE_FRAMES:]
        edge = round(float(np.percentile(self._live_w, 100 - SCORE_PCT)), 2)
        self.live = {"position": pos, "moving": False, "edge_px": edge, "frames": len(self._live_w), "measure": measure}
        if len(self._live_w) >= LIVE_FRAMES // 2:
            self.manual = [m for m in self.manual if m["position"] != pos][-(LIVE_POINTS - 1):] \
                + [{"position": pos, "edge_px": edge}]

    def _live_m(self) -> str:
        return getattr(self, "_live_measure", "limb")

    # ------------------------------------------------------------------ the zoom
    def zoom_at(self) -> dict | None:
        """Where to zoom for fine focus: the darkest sunspot, else a piece of the limb (always there). On the Moon: the
        busiest detail (craters along the terminator, mostly)."""
        if self._moon or (self.moon() and not self.active()):
            lp = self.last_plane
            pt = moon_point(lp[0]) if lp is not None else None
            return {"at_x": pt[0], "at_y": pt[1], "what": "the Moon's craters"} if pt else None
        sp = self.spot_at()
        if sp:
            return {**sp, "what": f"a sunspot ({100 * sp['depth']:.0f} % darker)"}
        lp = self.last_plane
        pt = limb_point(lp[0]) if lp is not None else None
        return {"at_x": pt[0], "at_y": pt[1], "what": "the limb (no sunspot)"} if pt else None

    def spot_at(self) -> dict | None:
        """A sunspot in the newest centre-field frame: where (fractions across and down, for the zoom), how dark."""
        lp = self.last_plane
        if lp is None:
            return None
        sp = find_spot(lp[0])
        if sp is None:
            return None
        h, w = lp[0].shape
        return {"at_x": round((sp["x"] + 0.5) / w, 4), "at_y": round((sp["y"] + 0.5) / h, 4),
                "depth": round(sp["depth"], 3)}

    def _score(self, frames: int = FRAMES, lucky: bool = False) -> float:
        """One look at the focuser's position: ``frames`` frames scored, those dimmed by cloud dropped; the
        SCORE_PCT percentile, or with ``lucky`` the mean of the sharpest LUCKY_KEEP share."""
        self._after = time.monotonic() + SETTLE_S
        self._scores = []
        end = time.monotonic() + FRAME_TIMEOUT_S
        while len(self._scores) < frames and time.monotonic() < end:
            if self._cancel.is_set():
                raise DeviceError("stopped")
            if not self.video.state["on"]:
                raise DeviceError(f"the video stopped: {self.video.state.get('error') or 'stopped'}")
            self.video.watching()
            self.sleep(0.05)
        got, self._scores = self._scores, None
        if got:
            bright = max(b for _, b in got)
            got = [sc for sc, b in got if b >= CLOUD_DIM * bright]   # a cloud in front: that frame does not count
        if len(got) < max(3, frames // 3):
            why = ("the Moon was not found in the video (cloud, or off the centre field)" if self._moon
                   else "the Sun's disk was not found in the video (cloud, or off the centre field)")
            raise DeviceError(self.centre.why_no_sun(why) if hasattr(self.centre, "why_no_sun") else why)
        self._spread = float(np.percentile(got, 90) - np.percentile(got, 25))   # the seeing's scatter here
        self._kept = [float(g) for g in got]
        return lucky_score(got) if lucky else float(np.percentile(got, SCORE_PCT))

    # ------------------------------------------------------------------ the run
    def _video(self, auto: bool, exposure_ms: float, field_: str = "centre", at=None) -> None:
        v = self.video.state
        self.video.start(exposure_ms, v.get("gain") if v.get("gain") is not None else 0, field_, auto=auto, at=at)
        self.video.watching()

    def _run(self, run: SolarFocusRun) -> None:
        keep, v0 = self.centre.keep, dict(self.video.state)
        self.centre.keep = False   # no centring moves while sharpness is compared
        self.mode, self._spot, self.last_plane, self._looks, self._trend = "limb", None, None, {}, 0.0
        start = int(self.af.focuser.status()["position"])
        top = self.af.focuser.status().get("max")
        hi = int(top) if top is not None else 10 ** 9
        fs = self.settings
        lo = max(0, start - fs.span) if fs.span else 0
        if fs.span:
            hi = min(hi, start + fs.span)
        try:
            run.step = "metering the Moon" if self._moon else "metering the Sun"
            self._video(True, v0.get("exposure_ms") or 1.0)
            end = time.monotonic() + 20
            while not self.video.state.get("settled") and time.monotonic() < end:
                if not self.video.state["on"]:
                    raise DeviceError(f"the video stopped: {self.video.state.get('error')}")
                self.video.watching()
                self.sleep(0.2)
            if not self.video.state.get("settled"):
                why = "could not meter the Sun (cloud or trees in front of it?)"   # trees can hide it too
                raise DeviceError(self.centre.why_no_sun(why) if hasattr(self.centre, "why_no_sun") else why)
            exp = float(self.video.state["exposure_ms"])
            self._video(False, exp)   # held: brightness must not change during the scan
            fine_step, points = first_step(self.af), 3
            step = fine_step * COARSE_X   # wide first: the Sun's focus can be far from the night's (a warm tube)
            if fs.coarse_step:   # this rig's own spacing (a small solar scope wants ~100, not 1000)
                step = fs.coarse_step
                fine_step = max(2, min(fine_step, step // COARSE_X))
            if self._near:
                # A refocus during a Sun watch (the tube warmed a few degrees) scanned +-3000 from
                # a good focus. Near the focus it has: the fine step's spacing (the scan widens if the best is at an end)
                step = min(step, max(fine_step * NEAR_X, 2))
            for widen in range(MAX_WIDEN + 1):
                run.points = []
                # Points below 0 clamped to 0 made a scan round 702 send the focuser to 0 (702 steps;
                # some USB links drop on long focuser moves). Points outside the focuser's range are left out, not moved
                positions = [p for p in scan_points(start, step, points, hi) if p >= lo]
                self._scan(run, positions)
                if not self._flat(run.points) or widen == MAX_WIDEN:
                    break
                step *= 2   # nothing changed across the scan: the step is too small for this focuser
                run.step = f"sharpness did not change: trying a step of {step}"
            run.result = {"step": step}
            fit = self._fit(run)
            if fit.get("edge"):
                run.step = f"sharpest at the {fit['edge']} end: scanning further"
                ends = [p["position"] for p in run.points]
                more = sorted({min(ends) - step * i for i in range(1, points + 1) if min(ends) - step * i >= lo}) \
                    if fit["edge"] == "low" else \
                    sorted({max(ends) + step * i for i in range(1, points + 1) if max(ends) + step * i <= hi})
                self._scan(run, more)
                fit = self._fit(run)
            run.result["measure"] = "limb"
            if not fit.get("error") and not fit.get("edge") and self._zoom_on_spot(run, int(round(fit["best"])), exp):
                # zoomed onto a sunspot, else the limb: the fine passes there, a curve of their own; spaced
                # from the wide pass (a quarter of 1000 steps; the spot halved its sharpness in ~300)
                limb_fit, limb_points = fit, [dict(p) for p in run.points]
                centre, fine = int(round(fit["best"])), max(fine_step, step // 4)
                run.result = {**run.result, "measure": "zoom", "limb_best": centre, "limb_points": limb_points}
                run.points = []
                run.step = f"zoomed: fine pass around {centre}, {fine} apart"
                self._fine(run, sorted({min(hi, max(lo, centre + fine * i)) for i in range(-2, 3)}))
                fit = self._fit(run, near=centre, within=2.5 * fine, lucky=fs.lucky)
                if not fit.get("error") and not fit.get("edge"):
                    centre, fine = int(round(fit["best"])), max(2, fine // 2)
                    run.step = f"zoomed: finest pass around {centre}, {fine} apart"
                    self._fine(run, sorted({min(hi, max(lo, centre + fine * i)) for i in range(-2, 3)}))
                    fit = self._fit(run, near=centre, within=2.5 * fine, lucky=fs.lucky)
                    fit = self._steady(run, fit, centre, fine)
                if fit.get("error") or fit.get("edge") or not self._clear(run.points, fit):
                    # the zoom did not settle it (seeing, cloud): the limb's wide answer stands
                    log.info("solar focus: the zoom's curve was unclear (%s): the limb's best is used",
                             fit.get("error") or fit.get("edge") or "no clear change")
                    run.result = {**run.result, "measure": "limb", "spot_unclear": True}
                    run.points, fit, fine = limb_points, limb_fit, step
                    self.mode = "limb"
                    self._video(False, exp)
            elif not fit.get("error") and not fit.get("edge"):
                fine = max(2, min(fine_step * 2, step // 2))   # then closer, around the best of the wide pass
                centre = int(round(fit["best"]))
                run.step = f"fine pass around {centre}, {fine} apart"
                self._fine(run, sorted({min(hi, max(lo, centre + fine * i)) for i in range(-2, 3)}))
                fit = self._fit(run, near=centre, within=2.5 * fine, lucky=fs.lucky)
                if fine > fine_step and not fit.get("error") and not fit.get("edge"):
                    centre = int(round(fit["best"]))   # last, at the night autofocus's own step
                    run.step = f"finest pass around {centre}, {fine_step} apart"
                    self._fine(run, sorted({min(hi, max(lo, centre + fine_step * i)) for i in range(-2, 3)}))
                    fine = fine_step
                    fit = self._fit(run, near=centre, within=2.5 * fine, lucky=fs.lucky)
                fit = self._steady(run, fit, centre, fine)
                if not fit.get("error") and not fit.get("edge") and not self._clear(run.points, fit):
                    fit = {"error": "can't tell where focus is (seeing or cloud): left where it was"}
            if fit.get("error") or fit.get("edge"):
                raise DeviceError(fit.get("error") or f"still sharpest at the {fit['edge']} end: focus closer by hand")
            run.result["fine_step"] = fine
            if "lucky" in fit:
                run.result["lucky"] = fit["lucky"]
            best = int(round(fit["best"]))
            run.step = f"moving to best focus {best}"
            self.video.watching()
            self._move(best, approach=True)   # the same backlash handling as night autofocus
            check = self._score()
            run.result = {**run.result, "position": best, "score": round(check, 6), "peak_score": round(fit["peak"], 6),
                          "start_position": start, "exposure_ms": exp, "utc": _utc()}
            run.state, run.step = "done", f"focused at {best}"
            log.info("solar focus: %s (score %.4g, curve peak %.4g)", run.step, check, fit["peak"])
            if self.on_done is not None and not self._moon:
                try:
                    self.on_done(dict(run.result))
                except Exception as exc:  # noqa: BLE001 - kept for the next start only
                    log.info("solar focus: not kept: %s", exc)
        except Exception as exc:  # noqa: BLE001 - reported to the page
            run.state = "cancelled" if self._cancel.is_set() else "failed"
            run.error = str(exc)
            log.warning("solar focus: %s", exc)
            try:   # never leave the focuser at a scan point
                self._af_cancel_clear()   # stopped: the way back must not be stopped too
                self._move(start, approach=True)
            except Exception as exc2:  # noqa: BLE001
                log.warning("solar focus: could not return to %d: %s", start, exc2)
        finally:
            self._scores = None
            self.mode, self._spot, self._moon = "limb", None, False
            self.centre.keep = keep
            run.finished_utc = _utc()
            try:   # back to the video as it was (auto exposure, the field the user chose)
                if self.video.state["on"]:   # auto exposure on unless the user had it off in a running video
                    # A run started from the sunspot zoom could come back zoomed on the sensor's middle
                    # (its place was not kept): the zoom where it was, or the centre field
                    fld0, at0 = v0.get("field") or "whole", v0.get("at")
                    if fld0 == "zoom" and not at0:
                        fld0 = "centre"
                    self._video(bool(v0.get("auto")) if v0.get("on") else True, float(self.video.state["exposure_ms"]),
                                fld0, tuple(at0) if fld0 == "zoom" else None)
            except Exception as exc:  # noqa: BLE001
                log.info("solar focus: video not restored: %s", exc)

    def _zoom_on_spot(self, run: SolarFocusRun, best: int, exp: float) -> bool:
        """At the wide pass's best: a sunspot in the centre field? Then the video zooms onto it (exposure held) and the
        run scores the spot from here on. False (and the limb kept) without one."""
        run.step = f"looking for the Moon's craters at {best}" if self._moon else f"looking for a sunspot at {best}"
        self._move(best, approach=True)
        # With one frame deciding, a blurred one (seeing; a busy computer) meant no zoom and the coarser
        # limb measure: look at frames for up to 6 s and take the first that shows the spot
        self.last_plane, end = None, time.monotonic() + 6.0 + SETTLE_S
        self.sleep(SETTLE_S)
        sp = None
        while time.monotonic() < end:
            if self.last_plane is not None:
                sp = self.zoom_at()
                if sp is not None:
                    break
                self.last_plane = None   # this frame showed nothing: the next one
            self.video.watching()
            self.sleep(0.1)
        if sp is None:
            log.info("solar focus: no sunspot and no limb to zoom onto: the limb's wide pass decides")
            return False
        self._video(False, exp, "zoom", (sp["at_x"], sp["at_y"]))
        self.mode, self._spot = "detail", None
        self._interior = "depth" in sp and not self._moon   # a sunspot: its own edges, not the limb that may share the zoom
        run.result["zoom"] = sp
        log.info("solar focus: zoomed onto %s at %.3f, %.3f", sp["what"], sp["at_x"], sp["at_y"])
        return True

    def _scan(self, run: SolarFocusRun, positions: list[int]) -> None:
        for n, p in enumerate(positions):
            if self._cancel.is_set():
                raise DeviceError("stopped")
            run.step = f"point {len(run.points) + 1}: focuser {p}"
            self.video.watching()
            self._move(p, approach=n == 0)
            pt = {"position": p, "score": round(self._score(), 6), "spread": round(self._spread, 6)}
            old = next((q for q in run.points if q["position"] == p), None)
            if old is None:
                run.points.append(pt)
            elif pt["score"] > old["score"]:   # measured again (a fine pass): the sharper look counts, as for frames
                old.update(pt)
            run.points.sort(key=lambda q: q["position"])

    def _fine(self, run: SolarFocusRun, positions: list[int], walks: int = LUCKY_VISITS) -> None:
        """A fine pass: as lucky focus (the default), else as the wide pass (_scan)."""
        if not self.settings.lucky:
            self._scan(run, positions)
            return
        for w in range(walks):
            order = positions if w % 2 == 0 else positions[::-1]   # out, then back: slow seeing changes even out
            for p in order:
                if self._cancel.is_set():
                    raise DeviceError("stopped")
                way = "out" if w % 2 == 0 else "back"
                run.step = f"lucky look {w + 1} ({way}): focuser {p}"
                self.video.watching()
                self._move(p, approach=True)   # always from below, the way back too (backlash)
                self._score(LUCKY_FRAMES, lucky=True)
                self._looks.setdefault(p, []).append((self._clock(), list(self._kept)))
                self._lucky_points(run)

    def _lucky_points(self, run: SolarFocusRun) -> None:
        """The run's points from the looks so far, the seeing's trend taken out (a wide-pass point at the same place is
        replaced: one look at another percentile)."""
        scores, trend = lucky_scores(self._looks)
        for p, sc in scores.items():
            looks = self._looks[p]
            spread = float(np.median([np.percentile(f, 90) - np.percentile(f, 25) for _, f in looks]))
            pt = {"position": p, "score": round(sc, 6), "spread": round(spread, 6), "lucky": True, "looks": len(looks)}
            run.points = [q for q in run.points if q["position"] != p] + [pt]
        run.points.sort(key=lambda q: q["position"])
        self._trend = trend

    def _steady(self, run: SolarFocusRun, fit: dict, centre: int, fine: int) -> dict:
        """Lucky focus's +/-: the frames resampled and the curve fitted again each time. Wider than the step: one more
        out-and-back walk over the last pass's points (LUCKY_MORE) and the fit again."""
        if not self.settings.lucky or fit.get("error") or fit.get("edge"):
            return fit
        within = 2.5 * fine
        for more in range(LUCKY_MORE + 1):
            pm = self._plus_minus(run, centre, within)
            walks = max((p.get("looks", 0) for p in run.points if p.get("lucky")), default=0)
            fit = {**fit, "lucky": {"frames": LUCKY_FRAMES, "keep": LUCKY_KEEP, "looks": walks,
                                    "plus_minus": None if pm is None else round(pm, 1),
                                    "seeing_trend_pct_min": round(100 * 60 * getattr(self, "_trend", 0.0), 2)}}
            if more == LUCKY_MORE or (pm is not None and pm <= fine):
                break
            run.step = (f"lucky: \u00b1{pm:.0f} steps is wider than {fine}: walking out and back again" if pm is not None
                        else "lucky: the curve moves with the frames: walking out and back again")
            pos = sorted(p for p in self._looks if abs(p - centre) <= within)
            self._fine(run, pos)
            new = self._fit(run, near=centre, within=within, lucky=True)
            if new.get("error") or new.get("edge"):
                return new
            fit = new
        return fit

    def _plus_minus(self, run: SolarFocusRun, centre: float, within: float) -> float | None:
        """Half the 16-84 % range of the best position over LUCKY_BOOT resamplings of the fine pass's frames (None: the
        resampled curves mostly had no clear best)."""
        pos = [p for p in sorted(self._looks) if abs(p - centre) <= within]
        if len(pos) < 4:
            return None
        rng = np.random.default_rng(len(pos) * 7919 + int(centre))
        bests = []
        for _ in range(LUCKY_BOOT):
            scores, _ = lucky_scores({p: [(t, rng.choice(f, len(f))) for t, f in self._looks[p]] for p in pos})
            f = fit_points([{"position": p, "score": sc} for p, sc in scores.items()], near=centre, within=within)
            if "best" in f:
                bests.append(f["best"])
        if len(bests) < LUCKY_BOOT // 2:
            return None
        lo, hi = np.percentile(bests, (16, 84))
        return float(hi - lo) / 2

    @staticmethod
    def _flat(points: list[dict]) -> bool:
        """Did the scan see no focus change? The sharpness must change by FLAT_RATIO, and clearly more than the
        seeing scatters the frames at one position, along a trend (the outer points both duller than the inner
        best): a single blurred point is seeing, not focus."""
        sc = np.array([p["score"] for p in points])
        spread = float(np.median([p.get("spread", 0.0) for p in points]))
        change = float(sc.max() - sc.min())
        if sc.max() < FLAT_RATIO * sc.min() or change < 3 * spread:
            return True
        k = max(2, len(sc) // 3)   # a trend: the best third clearly above at least one end third
        inner = float(np.sort(sc)[-k:].mean())
        return not (inner > FLAT_RATIO * sc[:k].mean() or inner > FLAT_RATIO * sc[-k:].mean())

    @staticmethod
    def _clear(points: list[dict], fit: dict) -> bool:
        """The edge narrowed clearly more than the seeing scatters it: judged in pixels of edge width (in 1/width
        the scatter near focus looks larger than it is)."""
        sc = np.array([p["score"] for p in points])
        w = 1.0 / sc
        noise = float(np.median([p.get("spread", 0.0) / p["score"] ** 2 for p in points]))   # width scatter, px
        change = float(w.max() - 1.0 / max(fit["peak"], 1e-9))
        return change > max(2 * noise, (FLAT_RATIO - 1) * float(w.min()))

    def _fit(self, run: SolarFocusRun, near: float | None = None, within: float | None = None,
             lucky: bool = False) -> dict:
        """``lucky``: the lucky points only (a wide-pass point is one look at another percentile)."""
        pts = [p for p in run.points if p.get("lucky")] if lucky else run.points
        return fit_points(pts, near, within)


def lucky_score(frames) -> float:
    """One look's score: the mean of its sharpest LUCKY_KEEP share of frames (at least 3)."""
    a = np.sort(np.asarray(frames, float))
    return float(a[-max(3, int(round(LUCKY_KEEP * a.size))):].mean())


def lucky_scores(looks: dict) -> tuple[dict, float]:
    """Each point's score from its looks {position: [(time, frames), ...]}, and the seeing's trend (a share of the
    sharpness per second). The trend is fitted from the points looked at more than once (the log of each look's lucky
    score against its time, each point its own level); every look is then brought to the pass's middle time and a
    point's looks averaged (geometric mean)."""
    logs = {p: [(t, float(np.log(max(lucky_score(f), 1e-12)))) for t, f in lk] for p, lk in looks.items()}
    num = den = 0.0
    for lk in logs.values():
        if len(lk) > 1:
            t = np.array([a for a, _ in lk])
            y = np.array([b for _, b in lk])
            num += float(((t - t.mean()) * (y - y.mean())).sum())
            den += float(((t - t.mean()) ** 2).sum())
    trend = num / den if den > 0 else 0.0
    tm = float(np.mean([t for lk in logs.values() for t, _ in lk])) if logs else 0.0
    return {p: float(np.exp(np.mean([y - trend * (t - tm) for t, y in lk]))) for p, lk in logs.items()}, trend


def fit_points(points: list[dict], near: float | None = None, within: float | None = None) -> dict:
    """Best focus from points {position, score}: ``near``/``within`` keep the points of a fine pass."""
    pts = points if near is None else [p for p in points if abs(p["position"] - near) <= within] or points
    if len(pts) < 5:
        return {"error": "too few points"}
    top = max(pts, key=lambda p: p["score"])
    xs = [p["position"] for p in pts]
    if near is None and top["position"] == min(xs) and top["position"] > 0:
        return {"edge": "low"}
    if near is None and top["position"] == max(xs):
        return {"edge": "high"}
    # all points near the sharpest, from every pass, and their edge width SQUARED: like a star's HFR, the width
    # grows about linearly either side of focus over a seeing floor, so its square is a parabola.
    # A parabola through the 5 nearest scores (mixed passes) landed 250 steps off (34911; the data said 35190)
    gaps = np.diff(sorted(set(xs)))
    half = within if near is not None else 2.2 * float(np.median(gaps)) if len(gaps) else 1.0
    win = [p for p in pts if abs(p["position"] - top["position"]) <= half]
    if len(win) < 4:
        win = sorted(pts, key=lambda p: abs(p["position"] - top["position"]))[:5]
    x = np.array([p["position"] for p in win], float)
    y = np.array([1.0 / max(p["score"], 1e-9) for p in win], float) ** 2
    x0, sc = x.mean(), max(1.0, float(np.ptp(x)) / 4)
    a, b, c = np.polyfit((x - x0) / sc, y, 2)
    if a <= 0:
        # a flat bottom (focus barely changes over these steps): the middle of the narrowest stretch, the
        # points within 5 % of the narrowest edge in the window
        widths = np.sqrt(y)
        flat = x[widths <= 1.05 * widths.min()]
        if flat.size >= 2 or widths.min() < 0.9 * widths.max():
            return {"best": float(flat.mean()), "peak": float(1.0 / widths.min()), "narrow": False}
        return {"error": "no clear focus in the edge width (seeing, cloud, or a step too small)"}
    best = x0 + sc * (-b / (2 * a))
    best = min(max(best, float(x.min())), float(x.max()))
    y_min = max(float(np.polyval([a, b, c], (best - x0) / sc)), 1e-9)
    return {"best": float(best), "peak": float(1.0 / np.sqrt(y_min)), "narrow": False}
