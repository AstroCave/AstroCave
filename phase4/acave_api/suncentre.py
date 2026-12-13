"""Centre the Sun (or the Moon) in the camera: find the disk in a frame and move the mount until it is in the middle.

A Go To to the Sun can land a disk's width off (e.g. 45 arcmin, the Sun outside the live video's centre crop):
the mount's pointing is not plate-solved by day. Here the disk itself is the reference. Which way the picture moves
for each mount direction depends on the camera's rotation and the pier side, so it is measured first: a short move
west, then north, each followed by a frame. The offset of the disk from the frame's centre is then solved for the
two moves that cancel it, and repeated until the disk is within ``DONE_ARCMIN`` of the centre.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError, DeviceError

from . import fits as fitsio
from .camera import Capture, _utc
from .livevideo import AUTO_BAND, next_exposure
from .horizon import gain_factor
from .preview import BAYER, debayer, release_memory

log = logging.getLogger(__name__)

BINNING = 2
RATE = "20x"  # 5 arcmin a second: fine enough to land, fast enough for a disk's width
RATE_ARCMIN_S = 20 * 15.041 / 60.0
# a measure can read north 95 deg off (checked against SDO with 3 sunspots) and turn every later picture
# wrong when only "under ~11.5 deg apart" is refused. The test moves must be square to each other and alike in
# length (both axes nudge at 20x; RA's cos(dec) is >= 0.88 for the Sun and Moon); otherwise measured once more with
# longer moves, each after a short move the same way that takes up the gears' slack (Dec backlash)
MEASURE_SQUARE_DEG = 20.0
MEASURE_LENGTH_RATIO = (0.6, 1.6)   # west / north, px per second
MEASURE_RETRY_S = 2.0
SLACK_S = 0.5
DONE_ARCMIN = 2.0
KEEP_ARCMIN = 3.0  # during live video: correct when the disk has drifted this far (3 checks in a row)
KEEP_MAX_ARCMIN = 10.0  # ... but never further than this on its own: more means the Sun was lost or the directions
# are wrong (e.g. a part disk "39.7 arcmin off", directions from the other pier side, 8 s moves)
KEEP_EVERY_S = 2.0
ROT_SAME_DEG = 0.5   # the rotator this close to where the directions were measured: they still hold
KEEP_MAX_S = 3.0  # one correction moves at most this long per axis
KEEP_DRIFT_N = 3          # this many corrections the same way east-west ...
KEEP_DRIFT_WINDOW_S = 120.0   # ... within this long: the Sun drifts (is the mount tracking?)
MAX_ROUNDS = 4
# when the Sun is not (wholly) in the frame, look for its glow and step towards it, with the directions measured on the spot
SEARCH_EXPOSURES_S = (0.002, 0.01, 0.05, 0.2, 1.0)   # the shortest that shows the glow without drowning in it
SEARCH_TEST_S = 2.0    # the two test moves (west, north) that measure how the picture moves
SEARCH_STEP_S = 4.0    # one step towards the glow: at most this long on each axis
SEARCH_MAX_STEPS = 24
SEARCH_MAX_DEG = 5.0   # in all: never wander further than this looking for it (Go Tos have
# missed by 1.2-3.6 deg; 4 was too tight)
# With no glow to follow, a serpentine
# raster from where the Go To put the mount: columns RASTER_STEP_SHARE of the field apart (a ~2.6 deg
# short side: 2 deg; ~1.13 deg: ~0.9), rows to +-RASTER_ROWS_DEG, first towards the last measured offset's side,
# out to RASTER_MAX_DEG, then the other side. Each look one short raw frame judged on its raw numbers (never a
# stretched preview): the disc = raw max above max(RASTER_HIT_FLOOR, 10x the empty sky's) or saturated pixels above
# RASTER_HIT_SAT. Not found: back to the start, saying what was covered (never a park on a miss)
SEARCH_RASTER = True
RASTER_STEP_SHARE = 0.77
RASTER_ROWS_DEG = 2.4
RASTER_MAX_DEG = 8.0
RASTER_RATE = "60x"
RASTER_RATE_X = 60.0
RASTER_EXPOSURE_S = 0.02
RASTER_HIT_FLOOR = 8000.0 / 65535.0   # raw max as a share of full scale
RASTER_HIT_SAT = 0.0005               # 0.05 % of the pixels saturated
RASTER_DEFAULT_FIELD_DEG = 1.0        # the field when the pixel scale is not known
SEARCH_DAMP = 0.6   # each step goes this share of the way: the visible part of a disk lags its centre (no swinging)
SEARCH_MIN_GRADIENT = 0.15   # the glow must be this much brighter on one side than the frame's mean to follow it
MIN_DISK_PX = 50
DISK_RADIUS_ARCMIN = 16.0   # the Sun's (and about the Moon's) radius
DISK_SIZE_RANGE = (0.7, 1.3)   # a disk this share of that size, or it is not the Sun (a glow patch, a glint)
CLOUD_FACTOR = 8.0  # an exposure this many times the last clear one means cloud: stop
TREE_MARGIN_DEG = 2.0  # the Sun this close to (or under) the local horizon line: trees are the likely cause
TREE_PERSIST_S = 60.0  # dimmed this long without recovering, near the line: trees, not a passing cloud
DIM = 0.6  # a disk below this share of its clear brightness counts as dimmed
# this share of the disk missing (dark across it, the rest still bright): something in front of it. Example:
# branches across half the disk (0.47) read "clear", the brightest pixels were as bright as ever; clear disks -0.09
COVERED = 0.15
MEASURE_COVERED = 0.03   # the direction measure: the disk this nearly whole
FULL_MOON_LIT = 0.97  # the Moon at least this lit: its bright disk is the whole disk (no limb fit needed)
TERMINATOR_DIM = 0.12  # the Moon: the share of its lit part too dim near the terminator to count as lit
CLEAR_FOR_SKYLINE = 0.9  # a "clear" Sun lowers the skyline only this bright (a share of the clear Sun)
COVER_FRESH_S = 10.0  # a coverage reading counts this long
COVER_TREES_DEG = 6.0  # covered this close to (or under) the horizon line: trees; higher up: cloud. Examples:
# branches 3 deg above the line in the morning; mottled cloud across 32 % of the disk 16 deg above it at noon
WATCH_SETTLE_S = 3.0  # after a video exposure or gain change, or a new stream, the sky watch ignores frames this long
CLEAR_RANK = 3  # the clear Sun's brightness: the 3rd brightest reading of the last 5 min (an odd frame or two ignored)
CLOUD_WAIT_S = 120.0  # a passing cloud: keep looking this long for the Sun to come back
CLOUD_RETRY_S = 5.0
BRIGHT_CHANGE = 0.35  # the disk's brightness may change this much between frames (more: cloud passing)  # pixels above half-brightness: less is a glint, not a disk
# find the Sun by its shape, not just by its brightness: the glare alone shows where it is, and shape helps on
# cloudy days. A search judged by brightness alone can pass over a Sun that is in (or glaring into) the frame and say
# "not found": e.g. the whole disk in a 1.6 ms frame through cloud with a peak of only 49/255. Each look is now judged two ways on
# the raw frame (never the stretched preview): by brightness (the old disk finder, the raw max, the glare's
# quadrants: TL 15 TR 59 BL 23 BR 186 is never "no Sun") and by shape (smoothed, background the 20th percentile, cut
# halfway to the 99.5th, holes filled, the biggest blob: a round blob the Sun's size is the disk however dim; one
# running off the edge gives the disk's centre from its limb; any other blob is glare and points the way)
LOOK_FACTORS = (1, 4, 16)       # each look at the set exposure, then x4 and x16 while it is inconclusive ...
LOOK_BASE_S = 0.0016            # ... from the last good exposure, or this (1.6 / 6.4 / 26 ms; 8 ms missed a disk
READ_WAIT_S = 3.0   # a frame still being written is read again for this long
LOOK_MAX_S = 0.5                # through cloud that 50 ms showed plainly); never longer than this (a filtered Sun)
LOOK_SAT_SHARE = 0.05           # this share of a frame saturated: also a 4x shorter one (the disk inside the glare)
SHAPE_SMOOTH_PX = 2.0
SHAPE_BG_PCT, SHAPE_TOP_PCT = 20.0, 99.5
SHAPE_MIN_SNR = 6.0             # the blob's level above the background, in noise: less is noise, never a disk
SHAPE_MIN_CONTRAST = 0.006      # ... and at least this share of full scale (a part disk seen at 0.049)
DISK_NEAR = 1.5                 # bright pieces this far (in disk radii) from the disk's centre are part of it
SHAPE_MIN_AREA_SHARE = 0.02     # a blob at least this share of the Sun's disk area (a glint is not the Sun)
SHAPE_ROUND = 0.72              # a whole disk fills at least this share of the circle across its widest extent
SHAPE_FIT_RMS_PX = 4.0          # a part disk: its limb this close (rms) to the fitted circle
SHAPE_LIMB_DROP = 0.2           # the Sun's limb is an edge: from 0.85 r to 1.15 r the level falls at least this share
#                                 of the frame's range (an even, vignetted sky's round patch only drifts down)
SHAPE_LEVELS = (0.5, 0.8, 0.95)   # cut levels tried in turn (a saturated disk inside its own glare: the higher ones)
GLARE_RATIO = 3.0               # the brightest quadrant this many times the dimmest: glare from that side
GLARE_MIN_LEVEL = 0.01          # ... and this much brighter (share of full scale): not a dark frame's noise
GLARE_MIN_OFFSET = 0.08         # the light's centre this share of the frame off its middle to give a direction
FOLLOW_WORSE = 0.7              # a step that leaves less than this share of the light (and nothing better seen):
#                                 the directions were wrong (another pier side's, a reversed north nudge): undone
SEARCH_KEEP_RUNS = 10           # failed searches whose frames are kept on the rig for replay
SEARCH_SAVE_MAX = 60            # frames kept per failed search (the judged frame of each look, raw, half size)


@dataclass
class CentreRun:
    id: str = ""
    state: str = "idle"  # running | done | failed
    step: str = ""
    error: str = ""
    offset_arcmin: list[float] = field(default_factory=list)
    started_by: str = ""   # "page" | "after Go To" | "watch" (who started it, shown on the page)
    started_utc: str = ""
    finished_utc: str = ""


def find_disk(img: np.ndarray) -> dict | None:
    """The bright disk in a frame: centre (x, y) in pixels, its share of the frame, peak level (share of the
    frame's maximum value range is the caller's business). None when nothing disk-like stands out."""
    a = np.asarray(img, float)
    bg, peak = float(np.median(a)), float(np.percentile(a, 99.9))
    if peak - bg < 8 * max(float(np.std(a[a <= np.percentile(a, 50)])), 1.0):
        return None
    m = a > bg + 0.5 * (peak - bg)
    n = int(m.sum())
    if n < MIN_DISK_PX:
        return None
    ys, xs = np.nonzero(m)
    xs, ys = _near_disk(m, xs, ys)
    n = int(xs.size)
    return {"x": float(xs.mean()), "y": float(ys.mean()), "px": n, "peak": peak, "covered": _covered(xs, ys, m.shape)}


def _near_disk(m: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Only the bright parts on or next to the disk count. A ghost, glint or reflection off to one side
    widens the disk's extent and makes the real disk look a quarter covered (a clean, centred disk can read
    "something is across 20-31 % of the disk"). The disk is the largest bright piece; pieces within DISK_NEAR of
    its size from its centre stay (a branch across the disk splits it into pieces that all lie inside its circle),
    the rest go."""
    try:
        from scipy import ndimage  # noqa: PLC0415
    except ImportError:   # no scipy: as before
        return xs, ys
    lab, k = ndimage.label(m)
    if k <= 1:
        return xs, ys
    sizes = np.bincount(lab[ys, xs])
    sizes[0] = 0
    big = int(np.argmax(sizes))
    pick = lab[ys, xs] == big
    bx, by = xs[pick], ys[pick]
    cx, cy = float(bx.mean()), float(by.mean())
    r = max(float(np.ptp(bx)), float(np.ptp(by)), 1.0) / 2.0
    keep = np.zeros(k + 1, bool)
    keep[big] = True
    for j in range(1, k + 1):
        if j == big or sizes[j] == 0:
            continue
        sel = lab[ys, xs] == j
        d = np.hypot(xs[sel] - cx, ys[sel] - cy)
        keep[j] = bool(np.percentile(d, 90) <= DISK_NEAR * r)
    sel = keep[lab[ys, xs]]
    return xs[sel], ys[sel]


_KIND_RANK = {"none": 0, "glow": 1, "part": 2, "disk": 3}


def _shape(a: np.ndarray, want_r: float | None) -> dict | None:
    """The shape test: the biggest blob after a percentile cut, judged by its shape and size, never by its
    absolute brightness. {"kind": "disk" | "part" | "glow", "x", "y" (the disk's centre, maybe off the frame; for a
    glow the blob's middle), "r", "level"} or None (nothing stands out of the noise)."""
    from scipy import ndimage as nd  # noqa: PLC0415
    h, w = a.shape
    s = nd.gaussian_filter(a, SHAPE_SMOOTH_PX)
    bg, top = float(np.percentile(s, SHAPE_BG_PCT)), float(np.percentile(s, SHAPE_TOP_PCT))
    d = a - s   # the pixel-to-pixel noise (a glare's slope is not noise)
    noise = float(np.median(np.abs(d - np.median(d)))) * 1.4826
    if top - bg < max(SHAPE_MIN_CONTRAST, SHAPE_MIN_SNR * noise):
        return None
    min_area = SHAPE_MIN_AREA_SHARE * math.pi * (want_r or 0.1 * min(h, w)) ** 2
    glow = None
    yy, xx = np.mgrid[0:h, 0:w]

    def limb(cx: float, cy: float, r: float) -> bool:
        d = np.hypot(xx - cx, yy - cy)
        inner, outer = s[(d > 0.75 * r) & (d < 0.85 * r)], s[(d > 1.15 * r) & (d < 1.25 * r)]
        if inner.size < 20 or outer.size < 20:
            return False
        return float(np.median(inner) - np.median(outer)) >= SHAPE_LIMB_DROP * (top - bg)

    for level in SHAPE_LEVELS:
        m = nd.binary_fill_holes(s > bg + level * (top - bg))
        lab, n = nd.label(m)
        if n == 0:
            continue
        sizes = nd.sum(m, lab, range(1, n + 1))
        k = int(np.argmax(sizes))
        if sizes[k] < min_area:
            continue
        blob = lab == k + 1
        ys, xs = np.nonzero(blob)
        area = float(xs.size)
        cx, cy = float(xs.mean()), float(ys.mean())
        if glow is None:
            glow = {"kind": "glow", "x": cx, "y": cy, "r": math.sqrt(area / math.pi), "level": level}
        touches = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2
        size_ok = (lambda r: DISK_SIZE_RANGE[0] * want_r <= r <= DISK_SIZE_RANGE[1] * want_r) if want_r else \
            (lambda r: r <= 0.45 * min(h, w))
        if not touches:
            extent = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1.0
            r = math.sqrt(area / math.pi)
            if area / (math.pi * (extent / 2.0) ** 2) >= SHAPE_ROUND and size_ok(r) and limb(cx, cy, r):
                return {"kind": "disk", "x": cx, "y": cy, "r": r, "level": level}
            continue
        # running off the frame: a circle through its limb (the edge pixels not on the frame's edge)
        inner = nd.binary_erosion(blob)
        ey, ex = np.nonzero(blob & ~inner)
        keep = (ex > 2) & (ey > 2) & (ex < w - 3) & (ey < h - 3)
        ex, ey = ex[keep].astype(float), ey[keep].astype(float)
        if ex.size < 20:
            continue
        fit = _circle_lsq(ex, ey)
        if fit is None:
            continue
        fx, fy, fr = fit
        rms = float(np.sqrt(np.mean((np.hypot(ex - fx, ey - fy) - fr) ** 2)))
        if rms <= SHAPE_FIT_RMS_PX and size_ok(fr) and float(np.hypot(xs - fx, ys - fy).max()) <= fr + 3.0 \
                and limb(fx, fy, fr):
            return {"kind": "part", "x": float(fx), "y": float(fy), "r": float(fr), "level": level}
    return glow


def judge_look(img: np.ndarray, want_r: float | None = None) -> dict:
    """One raw frame (0-1, one pixel per colour cell) judged by brightness AND by shape. Returns
    {"kind": "disk" | "part" | "glow" | "none", "x", "y": where the disk's centre is (px, maybe off the frame) for
    disk/part, "dir": (dx, dy) unit vector towards the light for a glow, "ratio": brightest / dimmest quadrant,
    "mean", "max", "sat", "how": "shape" | "brightness" | "shape+brightness"}."""
    a = np.asarray(img, float)
    h, w = a.shape
    qs = [float(a[:h // 2, :w // 2].mean()), float(a[:h // 2, w // 2:].mean()),
          float(a[h // 2:, :w // 2].mean()), float(a[h // 2:, w // 2:].mean())]
    ratio = max(qs) / max(min(qs), 1e-4)
    out = {"kind": "none", "ratio": round(ratio, 2), "quadrants": [round(q, 4) for q in qs], "mean": float(a.mean()),
           "max": float(a.max()), "sat": float((a >= 0.98).mean()), "how": "", "w": w, "h": h}
    shape = _shape(a, want_r)
    # the brightness tests (as before): the disk finder on camera units, and the glare's quadrants
    bright = find_disk(a * 65535.0)
    if bright is not None and bright.get("covered") is not None and bright["covered"] <= MEASURE_COVERED:
        r = math.sqrt(bright["px"] / math.pi)
        if want_r and not DISK_SIZE_RANGE[0] * want_r <= r <= DISK_SIZE_RANGE[1] * want_r:
            bright = None
    else:
        bright = None
    if shape is not None and shape["kind"] in ("disk", "part"):
        out.update(kind=shape["kind"], x=shape["x"], y=shape["y"], r=round(shape["r"], 1),
                   how="shape+brightness" if bright is not None else "shape")
    elif bright is not None:
        out.update(kind="disk", x=bright["x"], y=bright["y"], r=round(math.sqrt(bright["px"] / math.pi), 1),
                   how="brightness")
    else:
        glare = ratio >= GLARE_RATIO and max(qs) - min(qs) >= GLARE_MIN_LEVEL
        v = None
        if shape is not None:
            v = np.array([shape["x"] - w / 2.0, shape["y"] - h / 2.0])
        if glare and (v is None or np.hypot(v[0] / w, v[1] / h) < GLARE_MIN_OFFSET):
            v = np.array([(qs[1] + qs[3]) - (qs[0] + qs[2]), (qs[2] + qs[3]) - (qs[0] + qs[1])]) / sum(qs) * min(w, h)
        if v is not None and np.hypot(v[0] / w, v[1] / h) >= GLARE_MIN_OFFSET and (shape is not None or glare):
            out.update(kind="glow", dir=tuple(float(x) for x in v / float(np.hypot(*v))),
                       how="shape+brightness" if shape is not None and glare else "shape" if shape else "brightness")
    if out["kind"] in ("disk", "part"):
        out["off"] = (out["x"] - w / 2.0, out["y"] - h / 2.0)
    return out


LIMB_FIT_TRIES = 400        # random three-point circles tried on the Moon's edge
LIMB_TOL_PX = 1.5           # an edge pixel this close to the circle counts for it
LIMB_MIN_ARC = 0.25         # the circle must run along this share of its circumference in lit edge (a limb seen)
LIMB_OUTSIDE_MAX = 0.02     # lit pixels outside the circle: at most this share (it must hold the whole lit part)
LIMB_RADIUS_RANGE = (0.8, 1.2)   # the fitted radius this share of the expected one (when the scale is known)


def moon_disk(img: np.ndarray, radius_px: float | None = None, seed: int = 0) -> dict | None:
    """The Moon's whole disk from its lit part: a circle fitted
    to the sunlit limb, so a half Moon is centred on the Moon, not on its bright half (the middle of the lit pixels
    sits up to 0.4 radii off). The limb is a sharp edge against the sky; the terminator is a soft one and is not a
    circle of the Moon's radius, so the circle is fitted (RANSAC) to the sharpest edge pixels, and must hold every lit
    pixel. ``x, y``: the circle's centre (it may lie off the frame); ``r`` its radius; ``covered``: 0 when the whole
    circle is in the frame and the fit is good, None when the circle runs off the frame. None: no Moon found."""
    from scipy import ndimage as nd  # noqa: PLC0415
    a = np.asarray(img, np.float32)
    bg, peak = float(np.median(a)), float(np.percentile(a, 99.9))
    if peak - bg < 8 * max(float(np.std(a[a <= np.percentile(a, 50)])), 1.0):
        return None
    lit = a > bg + 0.25 * (peak - bg)
    lit = nd.binary_opening(lit, iterations=1)
    lab, n = nd.label(lit)
    if n == 0:
        return None
    sizes = nd.sum(lit, lab, range(1, n + 1))
    lit = lab == (int(np.argmax(sizes)) + 1)   # the Moon: the biggest lit patch (not a star, a glint)
    npx = int(lit.sum())
    if npx < MIN_DISK_PX:
        return None
    edge = lit & ~nd.binary_erosion(lit)
    g = nd.gaussian_filter(a, 1.0)
    grad = np.hypot(nd.sobel(g, 0), nd.sobel(g, 1))
    ey, ex = np.nonzero(edge)
    eg = grad[ey, ex]
    sharp = eg >= np.percentile(eg, 50)          # the limb: the sharper half of the edge
    py, px = ey[sharp].astype(np.float64), ex[sharp].astype(np.float64)
    if px.size < 12:
        return None
    ly, lx = np.nonzero(lit)
    sub = np.random.default_rng(seed).choice(ly.size, min(ly.size, 4000), replace=False)
    ly, lx = ly[sub].astype(np.float64), lx[sub].astype(np.float64)
    rng = np.random.default_rng(seed)
    best, best_score = None, -1.0
    for _ in range(LIMB_FIT_TRIES):
        i = rng.choice(px.size, 3, replace=False)
        c = _circle3(px[i], py[i])
        if c is None:
            continue
        cx, cy, r = c
        if radius_px and not LIMB_RADIUS_RANGE[0] * radius_px <= r <= LIMB_RADIUS_RANGE[1] * radius_px:
            continue
        if r < 10:
            continue
        on = np.abs(np.hypot(px - cx, py - cy) - r) <= LIMB_TOL_PX
        score = float(on.sum())
        if score <= best_score:
            continue
        outside = float((np.hypot(lx - cx, ly - cy) > r + 2 * LIMB_TOL_PX).mean())
        if outside > LIMB_OUTSIDE_MAX:
            continue
        best, best_score = (cx, cy, r, on), score
    if best is None:
        return None
    cx, cy, r, on = best
    fit = _circle_lsq(px[on], py[on]) or (cx, cy, r)   # refined on its own edge pixels
    cx, cy, r = fit
    if best_score < LIMB_MIN_ARC * 2 * np.pi * r * 0.5:   # half the edge kept as "sharp": about every other pixel
        return None
    h, w = a.shape
    inside = cx - r >= 1 and cy - r >= 1 and cx + r <= w - 2 and cy + r <= h - 2
    return {"x": float(cx), "y": float(cy), "r": float(r), "px": npx, "peak": peak,
            "covered": 0.0 if inside else None, "fit": "limb"}


def _circle3(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float] | None:
    (x1, x2, x3), (y1, y2, y3) = xs, ys
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return float(cx), float(cy), float(np.hypot(x1 - cx, y1 - cy))


def _circle_lsq(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float] | None:
    """The circle through many points (algebraic least squares)."""
    if xs.size < 3:
        return None
    A = np.column_stack([xs, ys, np.ones_like(xs)])
    b = -(xs * xs + ys * ys)
    try:
        (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = -D / 2.0, -E / 2.0
    r2 = cx * cx + cy * cy - F
    return (float(cx), float(cy), float(np.sqrt(r2))) if r2 > 0 else None


def _covered(xs: np.ndarray, ys: np.ndarray, shape: tuple[int, ...]) -> float | None:
    """The share of the disk that is not bright: its size from its widest extent, so branches across it (or the
    edge of a tree) leave the circle that size but fill less of it. About -0.09 for a clear disk (the extent's
    percentiles cut its rim). None when the disk runs off the frame."""
    x0, x1 = np.percentile(xs, [0.5, 99.5])
    y0, y1 = np.percentile(ys, [0.5, 99.5])
    if min(x0, y0) < 2 or x1 > shape[1] - 3 or y1 > shape[0] - 3:
        return None
    r = max(x1 - x0, y1 - y0) / 2.0
    return round(1.0 - xs.size / (np.pi * r * r), 3) if r > 0 else None


class SunCentre:
    def __init__(self, cam, mount, scale_arcsec: Callable[[], float | None],
                 active: Callable[[], bool] = lambda: True) -> None:
        self.cam, self.mount, self.scale = cam, mount, scale_arcsec   # scale(): arcsec per unbinned pixel, or None
        self.active = active   # solar mode: the only time the Sun is kept centred
        self.free_camera: Callable[[], None] | None = None   # stops live video before centring takes frames
        self.sun_radec: Callable[[], tuple[float, float]] | None = None   # where the Sun is (JNow): sync to it
        self.run = CentreRun()
        self.exposure_s, self.gain = 0.25, 0
        self.good_exposure: float | None = None   # the last exposure that showed the disk well (cloud-free)
        self._stop = threading.Event()
        self.after_goto, self.keep = True, True   # centre after a Go To to the Sun; keep it centred in live video
        self.m: np.ndarray | None = None   # learned: px (binned 2x2, colour cells) per second of west, north
        self._m_pier: str | None = None   # the pier side they were learned on (a flip turns the picture)
        # the directions are measured again at the start of every solar session and whenever the
        # rotator has turned: a CAA not where it says (turned by hand, after a power-up) turned every picture
        self._m_at, self._m_rot = 0.0, None   # when (wall clock) and at what rotator angle they were measured
        self.mirror_file: Path | None = None   # where the rig's mirroring is kept (app.py: the state folder)
        self._mirror: bool | None = None
        self.mirror_conflict: dict | None = None
        self.orientation_unsure: dict | None = None   # the last measure's test moves did not agree: no orientation
        self.rotator_angle: Callable[[], float | None] | None = None
        self.session_start: Callable[[], float] | None = None   # when this solar session began (wall clock)
        self.lit: Callable[[], float] | None = None   # the share of the disk lit: 1 for the Sun, the Moon's phase
        self.where: Callable[[], tuple[float, float, float]] | None = None   # Sun alt, az, horizon line alt there
        # (monotonic time, disk brightness per ms of exposure, kind: what measured it, e.g. "video1", "still2")
        self._seen: list[tuple[float, float, str]] = []
        self._cover: tuple[float, float] | None = None   # (monotonic time, share of the disk covered)
        self._clear_level: float | None = None   # the brightest seen lately: the Sun in a clear sky
        # told when the Sun is seen clearly in view or behind trees: (state, alt, az, line) -> the horizon learner
        self.on_sky: Callable[[str, float, float, float], None] | None = None
        self._told: tuple[str, float] = ("", 0.0)
        self._kept_at, self._out, self._moving = 0.0, 0, False
        self._search_moves: dict | None = None   # while searching: seconds moved per axis (to go back)
        self._search_from: tuple[float, float] | None = None
        self.search_failed, self.search_part = "", False
        self._colour = True   # the learned directions are in colour cells (2x2) when the camera is a colour one
        self._before: float | None = None   # the offset before the last correction
        self.kept = {"corrections": 0, "last_arcmin": None}
        self._stop_why = ""
        # may a dim Sun near the horizon line be called "behind the trees"? Only on a line
        # measured for this rig (app.py: Horizon.measured_here); None: no such check (counted as measured)
        self.line_measured: Callable[[], bool] | None = None
        # the last good Sun sync's pointing offset, kept for the first Sun Go To after a Home
        self.offset_file: Path | None = None
        self.home_utc: Callable[[], str] | None = None   # when the mount was last homed (a Home drops the sync)
        self.on_offset: Callable[[str], None] | None = None   # told once a measured pointing offset is known
        # told when keep-centred keeps pushing the same way (the mount is not tracking)
        self.on_drift: Callable[[str], None] | None = None
        self._keep_hist: list[tuple[float, float]] = []   # (when, seconds west) of the recent corrections
        # every offset found at a sync, for the daily audit
        # record for replaying a night
        self.on_record: Callable[[dict], None] | None = None
        self.settings_file: Path | None = None   # after_goto / keep kept across restarts
        # the picture directions per pier side ({pier: (m, wall clock)}): after a meridian flip
        # the search uses the new side's, else the other side's turned 180 deg, and says which
        self._dirs: dict[str, tuple[np.ndarray, float]] = {}
        self.dirs_used = ""   # which directions the last search used (shown in its steps and the log)
        # where failed searches keep their frames for replay (app.py: the state folder)
        self.search_dir: Path | None = None
        self._looks: list[tuple[str, float, np.ndarray, dict]] = []
        # when the mount last lost its sync (a Home or a Park; mount.sync_lost_utc)
        self.sync_lost: Callable[[], str] | None = None
        # told after a sync on the centred Sun
        # (this rig becomes the Sun master), and asked for advice when a search fails (sunmaster.py)
        self.on_synced: Callable[[float | None, str], None] | None = None
        self.lost_advice: Callable[[], str] | None = None

    @staticmethod
    def _sep_arcmin(a: tuple[float, float], b: tuple[float, float]) -> float:
        """Arcminutes between two (RA hours, Dec deg) positions."""
        import math  # noqa: PLC0415
        r1, d1, r2, d2 = (math.radians(a[0] * 15), math.radians(a[1]), math.radians(b[0] * 15), math.radians(b[1]))
        c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
        return math.degrees(math.acos(max(-1.0, min(1.0, c)))) * 60.0

    # ----------------------------------------------------------------- control
    def start(self, confirm: bool, exposure_s: float | None = None, gain: int | None = None,
              started_by: str = "page") -> CentreRun:
        if not confirm:
            raise DeviceError("centring moves the mount: it needs confirming")
        if self.run.state == "running":
            raise DeviceError("already centring")
        if exposure_s is not None:
            if not 0.00003 <= exposure_s <= 5:
                raise ConfigError("exposure must be 0.00003-5 s")
            self.exposure_s = exposure_s
        if gain is not None:
            self.gain = int(gain)
        if exposure_s is None and self.good_exposure:
            self.exposure_s = self.good_exposure   # a cloud can have left it long (e.g. 2 s)
        self.mount.device()
        if self.free_camera is not None:
            self.free_camera()
        self._stop.clear()
        self._stop_why = ""
        self.run = CentreRun(uuid.uuid4().hex[:8], "running", "starting", started_by=started_by, started_utc=_utc())
        threading.Thread(target=self._run, args=(self.run,), name="sun-centre", daemon=True).start()
        return self.run

    def stop(self, why: str = "") -> None:
        """Stop a running centring; ``why`` is shown as its error (e.g. a nudge or STOP by hand)."""
        if self.run.state == "running":
            self._stop_why = why
        self._stop.set()

    def wait_stopped(self, timeout: float = 15.0) -> bool:
        end = time.monotonic() + timeout
        while self.run.state == "running" and time.monotonic() < end:
            time.sleep(0.1)
        return self.run.state != "running"

    @property
    def auto(self) -> bool:
        """A running centring started by something other than the page (after a Go To, or the Sun watch)."""
        return self.run.state == "running" and self.run.started_by not in ("", "page")

    def status(self) -> dict:
        return {**asdict(self.run), "sky": self.sky(), "exposure_s": self.exposure_s, "gain": self.gain,
                "after_goto": self.after_goto,
                "keep": self.keep, "learned": self.m is not None, "kept": dict(self.kept), "picture": self.picture(),
                "mirror_conflict": self.mirror_conflict, "orientation_unsure": self.orientation_unsure}

    def _rot(self) -> float | None:
        try:
            v = self.rotator_angle() if self.rotator_angle else None
            return float(v) if v is not None else None
        except Exception:  # noqa: BLE001 - no rotator
            return None

    def _still_valid(self) -> bool:
        """The measured directions hold: this solar session, and the rotator where it was."""
        start = self.session_start() if self.session_start else 0.0
        if self._m_at < start:
            return False
        if self._m_at < float(getattr(self.mount, "connected_at", 0.0) or 0.0):
            return False   # the mount (re)connected since: its directions may have changed
        rot = self._rot()
        return self._m_rot is None or rot is None or abs((rot - self._m_rot + 540.0) % 360.0 - 180.0) <= ROT_SAME_DEG

    @staticmethod
    def _mirrored(m: np.ndarray) -> bool:
        north, east = -m[:, 1], m[:, 0]
        return float(north[0] * east[1] - north[1] * east[0]) > 0

    def _mirror_disagrees(self, m: np.ndarray) -> bool:
        ref = self._mirror_ref()
        return ref is not None and ref != self._mirrored(m)

    def _mirror_ref(self) -> bool | None:
        """Whether this rig's picture is mirrored, as its first good measure found (kept across restarts)."""
        if self._mirror is None and self.mirror_file is not None:
            try:
                self._mirror = bool(json.loads(self.mirror_file.read_text())["mirrored"])
            except (OSError, ValueError, KeyError):
                pass
        return self._mirror

    def _remember_mirror(self, m: np.ndarray) -> None:
        if self._mirror_ref() is not None:
            return
        self._mirror = self._mirrored(m)
        if self.mirror_file is not None:
            try:
                self.mirror_file.write_text(json.dumps({"mirrored": self._mirror, "utc": _utc()}) + "\n")
            except OSError as exc:
                log.warning("could not keep the picture's mirroring: %s", exc)

    def set_mirror(self, mirrored: bool) -> dict:
        """Set the rig's picture mirroring by hand (the mirror kept from its first measure can be
        wrong; check against SDO). The directions learned are dropped, so the next
        centring measures again and its north is read with the right mirror."""
        self._mirror = bool(mirrored)
        if self.mirror_file is not None:
            self.mirror_file.write_text(json.dumps({"mirrored": self._mirror, "utc": _utc(), "source": "set by hand"})
                                        + "\n")
        self.m, self._m_pier, self._m_at = None, None, 0.0
        self._dirs = {}
        self.mirror_conflict = None
        log.info("Sun centring: the picture's mirroring set by hand: %s", "mirrored" if self._mirror else "not mirrored")
        return {"mirrored": self._mirror}

    def picture(self) -> dict | None:
        """Which way celestial north and east point in the camera's picture (x right, y down; degrees clockwise
        from up), from the centring's test moves: a nudge north moves the disk south in the picture, a nudge west
        moves it east. With the Sun's P angle this turns a picture solar north up. None until learned."""
        if self.m is None:
            return None
        north, east = -self.m[:, 1], self.m[:, 0]
        ang = lambda v: round(float(np.degrees(np.arctan2(v[0], -v[1]))) % 360.0, 1)  # noqa: E731
        # seen on the sky, east is 90 deg anticlockwise of north (north up, east left); the other way: a mirror
        mirrored = float(north[0] * east[1] - north[1] * east[0]) > 0
        extra = {}
        ref = self._mirror_ref()
        if ref is not None and ref != mirrored:
            # e.g. a scope with a diagonal (mirrored, checked against SDO to 4 deg): on pier west the
            # mount's "north" nudge can move the scope south, so the measure reads north half
            # round and the picture unmirrored, and every turned Sun picture is wrong. The optics
            # cannot change the mirror: a measure that reads the other one has its north reversed
            north, mirrored = -north, ref
            extra["north_nudge_reversed"] = True
        now = self._pier()
        if now and self._m_pier and now != self._m_pier:
            # after a flip, the other side's directions must not be shown unsaid
            extra["pier_now"] = now
            extra["note"] = (f"measured on {self._m_pier}; the mount is now on {now}: these are not this side's "
                             "(the search turns them 180 deg until Centre measures this side)")
        return {"north_deg": ang(north), "east_deg": ang(east), "mirrored": mirrored, "pier": self._m_pier, **extra,
                "measured_utc": datetime.fromtimestamp(self._m_at, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                if self._m_at else None, "rotator_deg": self._m_rot, "this_session": self._still_valid()}

    def nudge_moves(self) -> dict | None:
        """Which way the picture's content moves (degrees clockwise from up) for each nudge, as measured by the test
        moves (the live view's nudge pad puts each button on the side it moves the picture
        towards). None until measured."""
        m, which = self.search_directions()
        if m is None:
            return None
        ang = lambda v: round(float(np.degrees(np.arctan2(v[0], -v[1]))) % 360.0, 1)  # noqa: E731
        w, n = m[:, 0], m[:, 1]
        # per pier side; after a flip the other side's turned 180 deg, and it says so
        return {"west": ang(w), "east": ang(-w), "north": ang(n), "south": ang(-n), "source": which}

    def settings(self, after_goto: bool | None = None, keep: bool | None = None) -> dict:
        if after_goto is not None:
            self.after_goto = bool(after_goto)
        if keep is not None:
            self.keep = bool(keep)
        if (after_goto is not None or keep is not None) and self.settings_file is not None:
            try:
                self.settings_file.write_text(json.dumps({"after_goto": self.after_goto, "keep": self.keep,
                                                          "utc": _utc()}) + "\n")
            except OSError as exc:
                log.warning("Sun centring settings not saved: %s", exc)
        return self.status()

    def load_settings(self) -> None:
        """The page's choices (after_goto, keep) as last set (Auto-centre off stays off after a restart)."""
        try:
            d = json.loads(self.settings_file.read_text()) if self.settings_file else {}
        except (OSError, ValueError):
            return
        self.after_goto = bool(d.get("after_goto", self.after_goto))
        self.keep = bool(d.get("keep", self.keep))

    def centre_after(self, op) -> None:
        """Once a Go To to the Sun is done (``op``), centre the disk (the user asked for the Go To in solar mode)."""
        if not self.after_goto:
            return

        def wait() -> None:
            while op.state == "running":
                time.sleep(0.5)
            if op.state == "done" and self.run.state != "running":
                time.sleep(2.0)   # settle
                try:
                    self.start(confirm=True, started_by="after Go To")
                except Exception as exc:  # noqa: BLE001 - reported in the log; the user can press Centre
                    log.warning("centring after the Go To: %s", exc)
        threading.Thread(target=wait, name="sun-centre-after", daemon=True).start()

    def video_frame(self, data: bytes, w: int, h: int, binning: int, field: str, exposure_ms: float | None = None,
                    gain: int | None = None) -> None:
        """Live video (whole field, binned 2x2): keep the disk in the middle with small corrections, using the
        directions learned by the last centring."""
        now = time.monotonic()
        if (exposure_ms, gain) != getattr(self, "_watch_exp", None) or now - getattr(self, "_frame_at", 0.0) > 5.0:
            # the camera keeps sending a frame or two at the old exposure after a change, labelled
            # with the new one: a 1 ms frame read as 2.94 ms looked a third as bright, "cloud". Wait for new frames.
            self._watch_exp, self._watch_quiet = (exposure_ms, gain), now + WATCH_SETTLE_S   # (or a new stream)
        self._frame_at = now
        if exposure_ms and self.active() and field != "zoom" and now >= getattr(self, "_watch_quiet", 0.0) \
                and now - getattr(self, "_watched_at", 0.0) >= 2.0:
            self._watched_at = now   # the sky watch: how bright the disk is now
            a = np.frombuffer(data, np.uint8)
            frame = a.reshape(h, w)
            seen = find_disk(frame[::2, ::2] if self._colour else frame)
            self.note_cover(seen)
            self.note_level(float(np.percentile(a[:: max(1, a.size // 100000)], 99.5)) / 255.0 / exposure_ms
                            / gain_factor(int(gain or 0)), f"video{binning}")
        if not self.keep or self.m is None or field not in ("whole", "centre") or self._moving \
                or self.run.state == "running" or now - self._kept_at < KEEP_EVERY_S or not self.active():
            return
        self._kept_at = now
        img = np.frombuffer(data, np.uint8).reshape(h, w)
        if self._colour:
            img = img[::2, ::2]   # one pixel per colour cell
        # the centre field is the middle of the same sensor at full resolution: its pixels are 1/BINNING of the
        # learned ones (else keep-centred does nothing in the centre field, the better view of the Sun)
        k = binning / BINNING
        disk = find_disk(img)
        if disk is None or disk.get("covered") is None or disk["covered"] > MEASURE_COVERED:
            self._out = 0   # no disk, or not all of it in view: its centre is not where it seems
            return
        if getattr(self.mount, "position_lost", None) or getattr(self.mount, "reconnected", None) \
                or self._pier() != self._m_pier or not self._still_valid():
            self._out = 0   # the directions are from another pier side or before a reconnect: never move on them
            return
        off = np.array([img.shape[1] / 2.0 - disk["x"], img.shape[0] / 2.0 - disk["y"]]) * k
        arc = self._arcmin(float(np.hypot(*off)))
        self.kept["last_arcmin"] = round(arc, 1) if arc is not None else None
        if self._before is not None and arc is not None:
            if arc > self._before * 1.5 and arc > KEEP_ARCMIN:
                # a correction made it worse: the directions no longer hold (a meridian flip turns the picture)
                self.m, self._before = None, None
                log.warning("keeping the Sun centred: a correction moved it further off; press Centre the Sun to learn "
                            "the directions again")
                return
            self._before = None
        if arc is not None and arc > KEEP_MAX_ARCMIN:
            if self._out >= 0:
                log.warning("keeping the Sun centred: %.0f arcmin off is too far to correct on its own: press Centre "
                            "the Sun", arc)
            self._out = -1000   # quiet until it is back within range
            return
        self._out = max(self._out, 0)
        self._out = self._out + 1 if arc is not None and arc > KEEP_ARCMIN else 0
        if self._out < 3:
            return
        self._out = 0
        sw, sn = np.linalg.solve(self.m, off)
        self._moving, self._before = True, arc
        self._drift_check(now, float(sw), arc)

        def correct() -> None:
            try:
                for d, s in (("west" if sw > 0 else "east", abs(sw)), ("north" if sn > 0 else "south", abs(sn))):
                    if s >= 0.2:
                        self.mount.nudge(d, min(KEEP_MAX_S, s), RATE)
                self.kept["corrections"] += 1
                log.info("Sun kept centred: %.1f arcmin off, moved %.1f s W/E, %.1f s N/S", arc, sw, sn)
            except Exception as exc:  # noqa: BLE001 - try again later
                log.info("keeping the Sun centred: %s", exc)
            finally:
                self._kept_at, self._moving = time.monotonic(), False
        threading.Thread(target=correct, name="sun-keep", daemon=True).start()

    def _drift_check(self, now: float, sw: float, arc: float | None) -> None:
        """Keep-centred can correct the same way again and again (e.g. 1 s west every 21 s) while the
        mount has stopped tracking, and the drift goes unseen until the next recording. Three corrections the same way
        east-west, each half a second or more, within two minutes: say the Sun is drifting (is the mount tracking?)."""
        self._keep_hist = [h for h in self._keep_hist if now - h[0] <= KEEP_DRIFT_WINDOW_S] + [(now, sw)]
        last = self._keep_hist[-KEEP_DRIFT_N:]
        if len(last) == KEEP_DRIFT_N and all(abs(w) >= 0.5 for _, w in last) \
                and len({w > 0 for _, w in last}) == 1:
            way = "west" if sw > 0 else "east"
            text = (f"keeping the Sun centred: it keeps drifting {way} ({KEEP_DRIFT_N} corrections the same way in "
                    f"{now - last[0][0]:.0f} s, {arc or 0:.1f}' off): is the mount still tracking?")
            log.warning(text)
            self._keep_hist = []
            if self.on_drift is not None:
                try:
                    self.on_drift(text)
                except Exception:  # noqa: BLE001 - the alarm is extra
                    pass

    # ----------------------------------------------------------------- work
    def _shot(self) -> tuple[dict | None, tuple[int, int]]:
        """One binned frame at an exposure that keeps the disk out of saturation: the disk and the frame size."""
        for _ in range(6):
            with self.cam.exclusive(timeout=10.0) as dev:
                self.cam.configure(dev, "light", self.gain, None, BINNING)
                cap = Capture(f"sun{self.run.id}", "exposing", "light", self.exposure_s, "none", "", _utc())
                cap.purpose = f"centring: {self.run.step or 'finding the disk'}"   # the Sun / Moon view
                self.cam.capture = cap
                self.cam.frame(dev, cap, 1, keep=True)
                cap.state, cap.finished_utc = "done", _utc()
            path = Path(cap.path) if cap.path else None
            if path is None:
                raise DeviceError("the camera returned no frame")
            try:
                h, img = fitsio.read_image(path)
            finally:
                path.unlink(missing_ok=True)
            full = 255.0 if img.dtype == np.uint8 else 65535.0
            pattern = h.get("BAYERPAT") if isinstance(h.get("BAYERPAT"), str) else None
            self._colour = bool(pattern and pattern.upper() in BAYER)
            if self._colour:   # a colour sensor: its 2x2 cells as one pixel
                img, full = debayer(img, pattern).sum(axis=-1), full * 3.0
            size = (img.shape[1], img.shape[0])
            disk = self._disk(img)
            release_memory()
            self.note_cover(disk)
            level = (disk["peak"] if disk else float(np.percentile(img, 99.9))) / full
            if disk and disk.get("covered") is not None:
                # a frame without the disk in it (the Sun off the frame, only its glow or a clipped
                # part) is not a dim Sun, else the sky watch calls a clear sky "cloud": only a disk wholly
                # in the frame tells how bright the Sun is
                self.note_level(level / max(self.exposure_s * 1000.0, 1e-6) / gain_factor(int(self.gain or 0)),
                                f"still{BINNING}")
            if AUTO_BAND[0] * 0.5 <= level <= 0.95 and disk:
                self.good_exposure = self.exposure_s
                return disk, size
            new = next_exposure(self.exposure_s * 1000.0, level) / 1000.0
            if self.good_exposure and new > self.good_exposure * CLOUD_FACTOR:
                if disk is not None and disk.get("covered") is not None and disk["covered"] < COVERED:
                    # cloud is not absence: the whole disk plain through thin cloud
                    # (e.g. peak 49/255) is centred on as it is
                    return disk, size
                # far dimmer than a clear Sun: cloud. Lengthening further would measure the cloud, not the disk
                raise DeviceError("the Sun is much dimmer than before (cloud?): try again when it is clear")
            if abs(new - self.exposure_s) / self.exposure_s < 0.05:
                return disk, size   # at a limit: use what there is
            self.exposure_s = new
            self.run.step = f"exposure {self.exposure_s * 1000:.1f} ms"
        return disk, size

    # ---------------------------------------------------------------- search
    def _raw(self, exposure_s: float) -> np.ndarray:
        """One binned frame at a fixed exposure, as a 0-1 image (one pixel per colour cell).

        A frame read in the same second the camera saves it can still be half-written ("not a FITS file (no END
        card)"), and one such read must not end the whole search. So the file is read again for up to READ_WAIT_S while it completes, and if it never does, the frame is taken once
        more; only then does the look fail."""
        for attempt in (1, 2):
            with self.cam.exclusive(timeout=10.0) as dev:
                self.cam.configure(dev, "light", self.gain, None, BINNING)
                cap = Capture(f"sunsearch{self.run.id}", "exposing", "light", exposure_s, "none", "", _utc())
                cap.purpose = f"searching for the Sun: {self.run.step or 'its glow'} ({exposure_s * 1000:g} ms)"
                self.cam.capture = cap
                self.cam.frame(dev, cap, 1, keep=True)
                cap.state, cap.finished_utc = "done", _utc()
            path = Path(cap.path) if cap.path else None
            if path is None:
                raise DeviceError("the camera returned no frame")
            h = img = None
            err: Exception | None = None
            deadline = time.monotonic() + READ_WAIT_S
            try:
                while True:
                    try:
                        h, img = fitsio.read_image(path)
                        break
                    except (OSError, ValueError, DeviceError) as exc:   # half-written: no END card / short data
                        err = exc
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.2)
            finally:
                path.unlink(missing_ok=True)
            if img is not None:
                break
            log.warning("search frame unreadable after %.0f s (%s): %s", READ_WAIT_S, err,
                        "taking it again" if attempt == 1 else "giving up on this look")
        if img is None:
            raise DeviceError(f"the camera's frame could not be read twice ({err})")
        full = 255.0 if img.dtype == np.uint8 else 65535.0
        pattern = h.get("BAYERPAT") if isinstance(h.get("BAYERPAT"), str) else None
        if pattern and pattern.upper() in BAYER:
            img, full = debayer(img, pattern).sum(axis=-1), full * 3.0
        return np.asarray(img, float) / full

    @staticmethod
    def glow(img: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Where the light comes from: (the brightness-weighted centre minus the frame's centre, in px; how much
        brighter the brightest ninth of the frame is than the mean, as a share; the brightest level)."""
        h, w = img.shape
        a = np.clip(img - float(np.percentile(img, 2)), 0, None)
        tot = float(a.sum())
        if tot <= 0:
            return np.zeros(2), 0.0, float(img.max())
        yy, xx = np.mgrid[0:h, 0:w]
        c = np.array([float((a * xx).sum()) / tot - w / 2.0, float((a * yy).sum()) / tot - h / 2.0])
        cells = [a[i * h // 3:(i + 1) * h // 3, j * w // 3:(j + 1) * w // 3].mean() for i in range(3) for j in range(3)]
        mean = float(np.mean(cells))
        return c, (max(cells) - mean) / mean if mean > 0 else 0.0, float(img.max())

    def _glow_shot(self, exposures: tuple[float, ...] = SEARCH_EXPOSURES_S) -> tuple[np.ndarray, float, dict | None,
                                                                                    np.ndarray]:
        """The glow at the shortest exposure that shows it, and the disk if it is in the frame."""
        best = None
        for e in exposures:
            img = self._raw(e)
            vec, grad, peak = self.glow(img)
            # find_disk's noise floor is in camera units (on this 0-1 image it would never see a disk, so a
            # search would never know the Sun was in view and wander on to its limit)
            best = (vec, grad, self._disk(img * 65535.0), img)
            self._keep_look("glow", e, img, {"grad": round(grad, 3), "peak": round(peak, 4)})
            if peak >= 0.3 and grad >= SEARCH_MIN_GRADIENT:
                break
        return best

    def _field_deg(self, shape: tuple[int, ...]) -> float:
        """The camera's field (its shorter side, degrees) from the pixel scale; RASTER_DEFAULT_FIELD_DEG unknown."""
        try:
            scale = self.scale()
        except Exception:  # noqa: BLE001
            scale = None
        if not scale:
            return RASTER_DEFAULT_FIELD_DEG
        return min(shape[:2]) * BINNING * float(scale) / 3600.0

    def _partial_centre(self, img: np.ndarray, disk: dict) -> np.ndarray | None:
        """A disk running off the frame has its visible part's middle well inside it, and stepping towards
        that (60 % of the way) crept. Its limb is a circle: fitted to the limb pixels inside the frame it gives the
        whole disk's centre, off the frame too (the raw frame, not a stretched preview). None when no fit holds."""
        a = np.asarray(img, float)
        bg, peak = float(np.median(a)), float(np.percentile(a, 99.9))
        m = a > bg + 0.5 * (peak - bg)
        if int(m.sum()) < MIN_DISK_PX:
            return None
        inner = m.copy()
        inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        edge = m & ~inner
        h, w = m.shape
        edge[:3, :] = edge[-3:, :] = False
        edge[:, :3] = edge[:, -3:] = False
        ys, xs = np.nonzero(edge)
        if xs.size < 12:
            return None
        fit = _circle_lsq(xs.astype(float), ys.astype(float))
        if fit is None:
            return None
        cx, cy, r = fit
        want = self._want_radius()
        if want and not DISK_SIZE_RANGE[0] * want <= r <= DISK_SIZE_RANGE[1] * want:
            return None
        if not want and r > 3 * max(h, w):
            return None
        return np.array([cx - w / 2.0, cy - h / 2.0])

    def _nudge_deg(self, direction: str, deg: float) -> float:
        """Move ``deg`` one way at RASTER_RATE, measured by the mount's own moved_deg where it gives one (not
        seconds x rate). Returns the degrees moved."""
        rate_deg_s = RASTER_RATE_X * 15.041 / 3600.0
        moved, tries = 0.0, 0
        while deg - moved > 0.02 and tries < 12:
            tries += 1
            sec = min(self.mount.mcfg.max_nudge_s, max(0.2, (deg - moved) / rate_deg_s))
            if self._stop.is_set():
                raise DeviceError("stopped" + (f" ({self._stop_why})" if self._stop_why else ""))
            out = self.mount.nudge(direction, sec, RASTER_RATE) or {}
            moves = getattr(self, "_search_moves", None)
            if moves is not None:
                axis, sign = {"west": ("west", 1), "east": ("west", -1), "north": ("north", 1),
                              "south": ("north", -1)}[direction]
                moves[axis] += sign * sec * RASTER_RATE_X / float(RATE.rstrip("x"))
            got = out.get("moved_deg") if isinstance(out, dict) else None
            moved += float(got) if isinstance(got, (int, float)) and got > 0 else sec * rate_deg_s
        return moved

    def _raw_look(self) -> tuple[float, float, np.ndarray]:
        """One short raw frame: (its max as a share of full scale, the share of saturated pixels, the image)."""
        img = self._raw(RASTER_EXPOSURE_S)
        return float(img.max()), float((img >= 0.98).mean()), img

    def _first_side(self) -> str:
        """The side to search first: the last measured offset's."""
        off = self.last_offset() or {}
        try:
            d_ra = float(off.get("d_ra_hours"))   # mount minus true: the Sun lies the other way
        except (TypeError, ValueError):
            return "west"
        return "west" if d_ra > 0 else "east"

    def _raster(self, run: CentreRun, shape: tuple[int, ...], looks: bool = False) -> tuple[bool, tuple | dict | None,
                                                                                           str]:
        """The serpentine raster. (True, the glow shot, "") on a hit; (False, None, what was
        covered) after the whole range, the mount back where it began."""
        field_deg = self._field_deg(shape)
        step = RASTER_STEP_SHARE * field_deg
        nrow = max(1, int(RASTER_ROWS_DEG / step + 1e-6))
        rows = [k * step for k in range(-nrow, nrow + 1)]
        ncol = max(1, int(RASTER_MAX_DEG / step + 1e-6))
        base_max, _, _ = self._raw_look()
        hit_max = max(RASTER_HIT_FLOOR, 10.0 * base_max)
        first = self._first_side()
        other = "east" if first == "west" else "west"
        x = y = 0.0   # degrees: x west positive, y north positive
        n = 0

        def go(tx: float, ty: float) -> None:
            nonlocal x, y
            if ty > y + 1e-6:
                y += self._nudge_deg("north", ty - y)
            elif ty < y - 1e-6:
                y -= self._nudge_deg("south", y - ty)
            if tx > x + 1e-6:
                x += self._nudge_deg("west", tx - x)
            elif tx < x - 1e-6:
                x -= self._nudge_deg("east", x - tx)

        log.info("Sun search: raster, %.2f deg steps (field %.2f deg), %s first, out to %.0f deg; empty sky max %.4f",
                 step, field_deg, first, RASTER_MAX_DEG, base_max)
        for side in (first, other):
            sign = 1.0 if side == "west" else -1.0
            for c in range(1, ncol + 1):
                col_rows = rows if c % 2 else list(reversed(rows))
                for r in col_rows:
                    n += 1
                    run.step = (f"searching: raster look {n}, {c * step:.1f} deg {side}, "
                                f"{abs(r):.1f} deg {'north' if r >= 0 else 'south'}")
                    go(sign * c * step, r)
                    if looks:   # each raster look at several exposures, brightness and shape
                        lk = self._look(f"raster {n}")
                        if lk["kind"] != "none" or lk["max"] > hit_max or lk["sat"] > RASTER_HIT_SAT:
                            log.info("Sun search: raster look %d saw %s (%.1f deg %s, %.1f deg %s of the Go To)", n,
                                     lk["kind"], c * step, side, abs(r), "north" if r >= 0 else "south")
                            self.raster_hit = {"deg_ew": round(c * step, 2), "side": side, "deg_ns": round(r, 2)}
                            if lk["kind"] != "none":
                                return True, lk, ""
                        continue
                    peak, sat, img = self._raw_look()
                    vec, grad, peak2 = self.glow(img)
                    disk = self._disk(img * 65535.0)
                    if peak > hit_max or sat > RASTER_HIT_SAT or disk is not None:
                        log.info("Sun search: the disc at %.1f deg %s, %.1f deg %s of the Go To (raw max %.3f, sat %.2f%%)",
                                 c * step, side, abs(r), "north" if r >= 0 else "south", peak, 100 * sat)
                        self.raster_hit = {"deg_ew": round(c * step, 2), "side": side, "deg_ns": round(r, 2)}
                        return True, (vec, grad, disk, img), ""
            go(0.0, y)   # back over the start before the other side
        go(0.0, 0.0)
        return False, None, (f"raster of {n} looks, {RASTER_MAX_DEG:.0f} deg each side, "
                             f"+-{rows[-1]:.1f} deg north-south, {step:.2f} deg steps")

    def _search_by_test_moves(self, run: CentreRun) -> bool:
        """Bring the Sun wholly into the frame: follow its glow (or the part of the disk in view, its centre from the
        limb), with the picture directions measured by two test moves; with no glow at all, spiral out first. True
        when the whole disk is in view; False when it is not found within SEARCH_MAX_DEG (back where it started)."""
        run.step = "looking for the Sun's glow"
        self._search_moves = {"west": 0.0, "north": 0.0}   # seconds moved (negative: east, south), to go back
        self._search_from = self._radec()
        self.search_failed, self.search_part = "", False
        self.raster_hit = None
        vec, grad, disk, img = self._glow_shot()
        if disk is not None and disk.get("covered") is not None:
            return True
        if disk is None and grad < SEARCH_MIN_GRADIENT:
            if self.sky().get("state") == "cloud":
                log.info("Sun search: no glow to follow (%.2f) and the sky watch says cloud", grad)
                self.search_failed = "no glow to follow in the frame, and the sky watch says cloud"
                return False
            found, shot, covered = self._raster(run, img.shape)
            if not found:
                self._search_moves = {"west": 0.0, "north": 0.0}   # the raster went back by degrees already
                self.search_failed = (f"Sun not in the field within {RASTER_MAX_DEG:.0f} deg of where it started "
                                      f"({covered}); back where it started")
                return False
            vec, grad, disk, img = shot
            if disk is not None and disk.get("covered") is not None and self._inside(disk):
                return True
            self._search_from = self._radec()   # following it from here: its own limit counts from the hit

        def where(v, d, im):   # the disk's centre (from its limb when it runs off the frame), else the glow's
            h, w = im.shape
            if d is None:
                return v
            if d.get("covered") is None:
                c = self._partial_centre(im, d)
                if c is not None:
                    return c
            return np.array([d["x"] - w / 2.0, d["y"] - h / 2.0])
        travel = self._moved_deg()
        cols = []
        for d in ("west", "north"):   # how the picture moves for each direction, measured here and now
            run.step = f"measuring the {d} direction (searching)"
            p0 = where(vec, disk, img)
            self._move(d, SEARCH_TEST_S)
            travel += SEARCH_TEST_S * RATE_ARCMIN_S / 60.0
            vec, grad, disk, img = self._glow_shot()
            cols.append((where(vec, disk, img) - p0) / SEARCH_TEST_S)
        m = np.array(cols).T   # px per second: columns west, north
        if abs(np.linalg.det(m)) < 1e-3:
            log.info("Sun search: the test moves did not move the glow measurably: stopped")
            self._search_back(run)
            self.search_failed = "the glow did not move with the test moves"
            return False
        field_s = RASTER_STEP_SHARE * self._field_deg(img.shape) * 60.0 / RATE_ARCMIN_S   # 0.7 field at RATE
        cap, last = max(SEARCH_STEP_S, field_s), None
        for n in range(SEARCH_MAX_STEPS):
            h, w = img.shape
            off = where(vec, disk, img)
            if self._inside(disk) and abs(off[0]) <= w / 4.0 and abs(off[1]) <= h / 4.0:
                # whole and near the middle: room for the direction measure's test moves
                log.info("Sun search: the whole disk is in view after %d steps (%.1f deg moved)", n, travel)
                return True
            if disk is None:
                # only a glow: its middle is in the frame however far the Sun is, so stepping to it crept; a step of
                # RASTER_STEP_SHARE of the field towards the brighter side
                norm = float(np.hypot(*off)) or 1.0
                want = -off / norm * RASTER_STEP_SHARE * min(h, w)
                sw, sn = np.linalg.solve(m, want)
            else:
                want = -off   # move the picture so that the disk's centre comes to the middle
                full = disk.get("covered") is None and self._partial_centre(img, disk) is not None
                sw, sn = np.linalg.solve(m, want) * (1.0 if full else SEARCH_DAMP)
            if last is not None and (sw * last[0] < 0 or sn * last[1] < 0):
                cap = max(0.5, cap / 2.0)   # it went past: smaller steps from here (no swinging to and fro)
            sw, sn = (float(np.clip(x, -cap, cap)) for x in (sw, sn))
            last = (sw, sn)
            step = (abs(sw) + abs(sn)) * RATE_ARCMIN_S / 60.0
            # a search move can run on past its time (the mount's watchdog stops it), and a
            # search counting only the seconds it asked for can leave the mount degrees off: count where it really is
            travel = max(travel, self._moved_deg())
            if travel + step > SEARCH_MAX_DEG + 0.5 * self._field_deg(img.shape):
                log.info("Sun search: not found within %.1f deg: stopped", SEARCH_MAX_DEG)
                self._search_back(run)
                self.search_failed = f"Sun not in the field within {SEARCH_MAX_DEG:.0f} deg of where it started"
                return False
            run.step = f"searching: step {n + 1} towards the Sun"
            for d, sec in (("west" if sw > 0 else "east", abs(sw)), ("north" if sn > 0 else "south", abs(sn))):
                while sec >= 0.2:
                    part = min(sec, self.mount.mcfg.max_nudge_s)
                    self._move(d, part)
                    sec -= part
            travel += step
            vec, grad, disk, img = self._glow_shot()
        if self._inside(disk):
            return True
        if disk is not None and self._edge_ok(disk):
            self.search_part = True   # part of the disk in view: centring goes on from it (no going back)
            return False
        self._search_back(run)
        self.search_failed = f"Sun not in the field: not found in {SEARCH_MAX_STEPS} steps"
        return False

    # ------------------------------------------------ the search by looks
    def _keep_dirs(self) -> None:
        if self.m is not None and self._m_pier:
            self._dirs[self._m_pier] = (np.array(self.m, float), self._m_at or time.time())

    def search_directions(self, pier: str | None = None) -> tuple[np.ndarray | None, str]:
        """The picture directions for the pier side the mount is on now: measured on it; else the other
        side's turned 180 deg (a German mount's flip turns the field half round); else none. (m, which) where m is px
        per second of west, north."""
        pier = pier if pier is not None else self._pier()
        if self.m is not None and self._m_pier and self._m_pier not in self._dirs:
            self._keep_dirs()
        if pier and pier in self._dirs:
            return self._dirs[pier][0], f"measured on {pier}"
        if pier and self._dirs:
            other, (m, _) = max(self._dirs.items(), key=lambda kv: kv[1][1])
            return -m, f"{other}'s turned 180 deg (the mount is on {pier} after a meridian flip; not measured there yet)"
        if not pier and self.m is not None:
            return self.m, f"measured on {self._m_pier or 'an unknown pier side'} (the pier side is not known now)"
        return None, ""

    def _look(self, label: str) -> dict:
        """One look: raw frames at the set exposure, then x4 and x16 while they say nothing for sure
        (8 ms through thin cloud missed a disk 50 ms showed plainly), judged by brightness and by shape. The best
        verdict wins (disk > part > glow > none); "light": the frame's mean per second of exposure (unsaturated)."""
        base = min(max(self.good_exposure or LOOK_BASE_S, 0.0002), LOOK_MAX_S)
        want = self._want_radius()
        best, light, first = None, None, True
        exps = [min(base * f, LOOK_MAX_S) for f in LOOK_FACTORS]
        tried: list[float] = []
        while exps:
            e = exps.pop(0)
            if any(abs(e - t) < 1e-6 for t in tried):
                continue
            tried.append(e)
            if self._stop.is_set():
                raise DeviceError("stopped" + (f" ({self._stop_why})" if self._stop_why else ""))
            img = self._raw(e)
            j = judge_look(img, want)
            j["exposure_s"] = e
            if j["sat"] < 0.01 and j["mean"] > 0:
                light = max(light or 0.0, j["mean"] / e)
            self._keep_look(label, e, img, {k: v for k, v in j.items() if k not in ("w", "h")})
            if first and j["sat"] >= LOOK_SAT_SHARE and base / 4 >= 0.0001:
                exps.insert(0, base / 4)   # the disk may be inside its own glare: a shorter one too
            first = False
            if best is None or _KIND_RANK[j["kind"]] > _KIND_RANK[best["kind"]] or (
                    j["kind"] == best["kind"] == "glow" and j["ratio"] > best["ratio"]):
                best = j
            if best["kind"] in ("disk", "part"):
                break
        best = dict(best)
        best["light"] = light
        best["img"] = None
        log.info("Sun search look (%s): %s by %s at %.1f ms%s", label, best["kind"], best["how"] or "-",
                 best["exposure_s"] * 1000, f", centre ({best['x']:.0f}, {best['y']:.0f})" if "x" in best else
                 (f", light towards ({best['dir'][0]:+.2f}, {best['dir'][1]:+.2f})" if "dir" in best else ""))
        return best

    def _keep_look(self, label: str, e: float, img: np.ndarray, j: dict) -> None:
        """A look's frame for the replay of a failed search: half size, 16 bit (a Pi 4 with 2 GB: never all of them
        at full size), the newest SEARCH_SAVE_MAX."""
        small = np.clip(np.asarray(img)[::2, ::2] * 65535.0, 0, 65535).astype(np.uint16)
        self._looks = (self._looks + [(label, e, small, j)])[-SEARCH_SAVE_MAX:]

    def _look_inside(self, look: dict) -> bool:
        if look["kind"] != "disk":
            return False
        r, w, h = look.get("r") or 0, look["w"], look["h"]
        return r < look["x"] < w - r and r < look["y"] < h - r

    @staticmethod
    def _worse(old: dict, new: dict) -> bool:
        """After a step: did it go the wrong way? Less of the Sun seen, a disk further off, or far less light."""
        ro, rn = _KIND_RANK[old["kind"]], _KIND_RANK[new["kind"]]
        if rn != ro:
            return rn < ro
        if rn >= 2:
            return float(np.hypot(*new["off"])) > float(np.hypot(*old["off"])) * 1.1 + 5.0
        if rn == 1:
            lo, ln = old.get("light"), new.get("light")
            return bool(lo and ln is not None and ln < FOLLOW_WORSE * lo)
        return False

    def _step(self, m: np.ndarray, want_px: np.ndarray, cap_s: float) -> tuple[float, float]:
        """Move so the picture's content shifts by ``want_px``: seconds west, north (each capped), as moved."""
        sw, sn = np.linalg.solve(m, want_px)
        sw, sn = float(np.clip(sw, -cap_s, cap_s)), float(np.clip(sn, -cap_s, cap_s))
        for d, sec in (("west" if sw > 0 else "east", abs(sw)), ("north" if sn > 0 else "south", abs(sn))):
            while sec >= 0.2:
                part = min(sec, self.mount.mcfg.max_nudge_s)
                self._move(d, part)
                sec -= part
        return sw, sn

    def _unstep(self, sw: float, sn: float) -> None:
        for d, sec in (("east" if sw > 0 else "west", abs(sw)), ("south" if sn > 0 else "north", abs(sn))):
            while sec >= 0.2:
                part = min(sec, self.mount.mcfg.max_nudge_s)
                self._move(d, part)
                sec -= part

    def _search(self, run: CentreRun) -> bool:
        """Bring the Sun wholly into the frame: look (several exposures, brightness and shape); a disk or
        part of one gives where the Sun is, glare the way to it: step there with the picture directions of this pier
        side (or the other side's turned 180 deg), each step checked by the next look and undone when it made things
        worse (then the other ways the directions could be). No directions known: the test-move search; nothing seen
        at all: the raster, last. True: the whole disk in view."""
        run.step = "looking for the Sun (several exposures, by brightness and by shape)"
        self._search_moves = {"west": 0.0, "north": 0.0}
        self._search_from = self._radec()
        self.search_failed, self.search_part = "", False
        self.raster_hit = None
        self._looks = []
        look = self._look("start")
        if self._look_inside(look):
            return True
        m, which = self.search_directions()
        self.dirs_used = which
        if m is None:
            log.info("Sun search: no picture directions measured yet: measuring them on the glow (test moves)")
            return self._search_by_test_moves(run)
        log.info("Sun search: picture directions %s", which)
        if look["kind"] == "none":
            if self.sky().get("state") == "cloud":
                self.search_failed = "nothing seen at any exposure, and the sky watch says cloud"
                return False
            found, shot, covered = self._raster(run, (look["h"], look["w"]), looks=True)
            if not found:
                self._search_moves = {"west": 0.0, "north": 0.0}
                self.search_failed = (f"Sun not in the field within {RASTER_MAX_DEG:.0f} deg of where it started "
                                      f"({covered}, each look at {len(LOOK_FACTORS)} exposures); back where it started")
                return False
            look = shot
            if self._look_inside(look):
                return True
            self._search_from = self._radec()
        # the ways the directions could be: as known; north reversed (AM3/AM5 on one side); west reversed; half round
        cands = [m, m * np.array([1.0, -1.0]), m * np.array([-1.0, 1.0]), -m]
        ci = 0
        field = min(look["w"], look["h"])
        field_s = RASTER_STEP_SHARE * self._field_deg((look["h"], look["w"])) * 60.0 / RATE_ARCMIN_S
        cap = max(SEARCH_STEP_S, field_s)
        travel = self._moved_deg()
        for n in range(SEARCH_MAX_STEPS):
            w, h = look["w"], look["h"]
            if look["kind"] == "disk" and self._look_inside(look) and abs(look["off"][0]) <= w / 4.0 \
                    and abs(look["off"][1]) <= h / 4.0:
                log.info("Sun search: the whole disk is in view after %d steps (%s)", n, which)
                return True
            if look["kind"] in ("disk", "part"):
                want = -np.array(look["off"], float)   # the disk's centre to the middle: we know where it is
                what = f"the {'disk' if look['kind'] == 'disk' else 'part disk'} {float(np.hypot(*want)):.0f} px off"
            elif look["kind"] == "glow":
                share = float(np.clip(1.5 / max(look["ratio"], 1.0), 0.25, RASTER_STEP_SHARE))
                want = -np.array(look["dir"], float) * share * field
                what = f"glare (x{look['ratio']:.1f}), {share:.2f} of a field"
            else:
                break   # lost it: nothing to follow
            step_deg = float(np.hypot(*np.clip(np.linalg.solve(cands[ci], want), -cap, cap))) * RATE_ARCMIN_S / 60.0
            travel = max(travel, self._moved_deg())
            if travel + step_deg > SEARCH_MAX_DEG + 0.5 * self._field_deg((h, w)):
                log.info("Sun search: not found within %.1f deg: stopped", SEARCH_MAX_DEG)
                self.search_failed = f"Sun not in the field within {SEARCH_MAX_DEG:.0f} deg of where it started"
                break
            run.step = f"searching: step {n + 1} towards the Sun ({what}; directions {which})"
            sw, sn = self._step(cands[ci], want, cap)
            travel += step_deg
            new = self._look(f"step {n + 1}")
            if self._worse(look, new):
                ci += 1
                log.warning("Sun search: step %d made it worse (%s -> %s): undone; trying the directions %s", n + 1,
                            look["kind"], new["kind"], ("north reversed", "west reversed", "turned half round",
                                                        "")[min(ci - 1, 3)])
                self._unstep(sw, sn)
                if ci >= len(cands):
                    self.search_failed = "every way the picture directions could be made it worse"
                    break
                look = self._look(f"step {n + 1} undone")
                continue
            if ci:
                which = f"{which}, then {('north reversed', 'west reversed', 'turned half round')[ci - 1]} (worked)"
                self.dirs_used = which
            look = new
        if self._look_inside(look):
            return True
        if look["kind"] in ("disk", "part"):
            self.search_part = True   # part of the disk in view: centring goes on from it (no going back)
            return False
        self._search_back(run)
        self.search_failed = self.search_failed or f"Sun not in the field: not found in {SEARCH_MAX_STEPS} steps"
        return False

    def _save_search(self, run: CentreRun, why: str) -> Path | None:
        """A failed search keeps its frames (the judged raw frames of each look, half size, 16 bit) and
        what each was judged, for replay. The newest SEARCH_KEEP_RUNS are kept."""
        if self.search_dir is None or not self._looks:
            return None
        try:
            d = self.search_dir / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{run.id}"
            d.mkdir(parents=True, exist_ok=True)
            frames, notes = {}, []
            for i, (label, e, img, j) in enumerate(self._looks[-SEARCH_SAVE_MAX:]):
                key = f"look{i:03d}"
                frames[key] = img
                notes.append({"frame": key, "look": label, "exposure_ms": round(e * 1000, 3),
                              **{k: (list(v) if isinstance(v, tuple) else v) for k, v in j.items() if k != "img"}})
            np.savez_compressed(d / "frames.npz", **frames)
            (d / "looks.json").write_text(json.dumps({"run": run.id, "utc": _utc(), "why": why,
                                                       "directions": self.dirs_used, "pier": self._pier(),
                                                       "half_size": True, "looks": notes}, indent=1, default=str)
                                          + "\n")
            old = sorted(p for p in self.search_dir.iterdir() if p.is_dir())
            for p in old[:-SEARCH_KEEP_RUNS]:
                for f in p.iterdir():
                    f.unlink(missing_ok=True)
                p.rmdir()
            log.info("Sun search: its frames kept for replay in %s", d)
            return d
        except Exception as exc:  # noqa: BLE001 - the record is extra
            log.warning("Sun search frames not kept: %s", exc)
            return None
        finally:
            self._looks = []

    # ------------------------------------------------- the pointing offset
    @staticmethod
    def _offset_words(d_ra_h: float, d_dec: float, dec: float) -> tuple[float, str]:
        """(degrees, "0.6 deg W, 1.0 deg S"): where the Sun really was from where the mount said it pointed."""
        ew = ((d_ra_h + 12.0) % 24.0 - 12.0) * 15.0 * math.cos(math.radians(dec))
        total = math.hypot(ew, d_dec)
        return total, (f"{abs(ew):.1f} deg {'E' if ew > 0 else 'W'}, {abs(d_dec):.1f} deg {'N' if d_dec > 0 else 'S'}")

    def _lost_utc(self) -> str:
        """When the mount last lost its sync (a Home or a Park); "" when not known."""
        for f in (self.sync_lost, self.home_utc):
            if f is None:
                continue
            try:
                v = f()
            except Exception:  # noqa: BLE001
                v = ""
            if v:
                return str(v)
        return ""

    def _keep_offset(self, mount_said: tuple[float, float], sun: tuple[float, float]) -> str:
        """At a good sync: how far the mount's own idea of where it pointed was from the Sun. Kept (offset_file) for
        the first Sun Go To after the sync is lost (a Home or a Park), and named in an alarm when it is 1 deg or more.

        What is kept is the mount's own error with no sync in it ("raw"), per pier side. A second sync a few
        minutes after the first reads 0.0 deg off (the sync is holding); kept as is, that 0.0 would overwrite the
        real offset, leaving nothing to apply after the park. A sync since the last loss is
        already in the mount's model: raw = this sync's offset + the model's (the last raw since the loss)."""
        d_ra = ((mount_said[0] - sun[0] + 12.0) % 24.0) - 12.0   # mount minus true: add to a target to hit it
        d_dec = mount_said[1] - sun[1]
        total, words = self._offset_words(-d_ra, -d_dec, sun[1])
        prev = self.last_offset() or {}
        lost = self._lost_utc()
        model = prev.get("model") if (prev.get("lost_utc", None) == lost and str(prev.get("utc", "")) >= lost) else None
        m_ra, m_dec = (float(model["d_ra_hours"]), float(model["d_dec_deg"])) if isinstance(model, dict) else (0.0, 0.0)
        raw_ra, raw_dec = ((d_ra + m_ra + 12.0) % 24.0) - 12.0, d_dec + m_dec
        raw_deg, raw_words = self._offset_words(-raw_ra, -raw_dec, sun[1])
        pier = self._pier()
        by_pier = {k: v for k, v in (prev.get("by_pier") or {}).items() if isinstance(v, dict)}
        raw = {"d_ra_hours": round(raw_ra, 5), "d_dec_deg": round(raw_dec, 4), "deg": round(raw_deg, 2),
               "words": f"the Sun was {raw_words} of where the unsynced mount pointed", "utc": _utc()}
        if pier:
            by_pier[pier] = raw
        rec = {"d_ra_hours": raw["d_ra_hours"], "d_dec_deg": raw["d_dec_deg"], "deg": raw["deg"],
               "words": raw["words"], "utc": _utc(), "pier": pier, "lost_utc": lost,
               "model": {"d_ra_hours": raw["d_ra_hours"], "d_dec_deg": raw["d_dec_deg"]}, "by_pier": by_pier,
               "this_sync": {"d_ra_hours": round(d_ra, 5), "d_dec_deg": round(d_dec, 4), "deg": round(total, 2),
                             "words": f"the Sun was {words} of where the mount pointed"}}
        if self.offset_file is not None:
            try:
                tmp = self.offset_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec) + "\n")
                tmp.replace(self.offset_file)
            except OSError as exc:
                log.warning("pointing offset not kept: %s", exc)
        if self.on_record is not None:
            try:
                self.on_record({**{k: v for k, v in rec.items() if k not in ("by_pier", "model", "this_sync")},
                                "deg": round(total, 2), "words": rec["this_sync"]["words"], "raw_deg": raw["deg"]})
            except Exception:  # noqa: BLE001 - the record is extra
                log.warning("pointing offset not recorded in the audit record", exc_info=True)
        if total >= 1.0 and self.on_offset is not None:
            try:
                self.on_offset(f"pointing offset measured on the Sun: {total:.1f} deg ({rec['this_sync']['words']}); "
                               "synced, so the next Go Tos land on target")
            except Exception:  # noqa: BLE001 - the alarm is extra
                pass
        return f"the mount had been {total:.1f} deg off" if total >= 0.1 else ""

    def last_offset(self) -> dict | None:
        try:
            return json.loads(self.offset_file.read_text()) if self.offset_file else None
        except (OSError, ValueError):
            return None

    def goto_correction(self, pier: str | None = None) -> dict | None:
        """For a Sun Go To expected to end on ``pier``: what to add to the Sun's RA/Dec so the mount lands on it.
        After a Home or a Park (the AM3/AM5 drop the sync): that pier side's raw offset (or the last one
        kept). Synced since: only the difference between that side's raw offset and the one the sync put in the model
        (synced on one side, a flip to the other can land ~2.5 deg off). {"d_ra_hours", "d_dec_deg",
        "deg", "note"} or None."""
        off = self.last_offset()
        if not off:
            return None
        lost = self._lost_utc()
        by_pier = off.get("by_pier") if isinstance(off.get("by_pier"), dict) else {}
        raw = by_pier.get(pier) if pier else None
        side = pier if raw else ""
        if raw is None:
            raw = by_pier.get(off.get("pier") or "") or (off if "by_pier" not in off else None)
            side = off.get("pier") or ""
        if not raw:
            return None
        synced = bool(lost) and str(off.get("utc", "")) >= lost and (off.get("lost_utc", lost) == lost)
        if not lost and "by_pier" not in off:
            return None   # an old record and no Home/Park known: the mount may hold the sync
        d_ra, d_dec = float(raw["d_ra_hours"]), float(raw["d_dec_deg"])
        if synced or (not lost and isinstance(off.get("model"), dict)):
            if not pier or pier not in by_pier or not isinstance(off.get("model"), dict):
                return None   # synced since, and nothing better known for this side: the mount knows
            d_ra -= float(off["model"]["d_ra_hours"])
            d_dec -= float(off["model"]["d_dec_deg"])
            why = f"synced on {off.get('pier')}, Go To on {pier} (its own offset known)"
        else:
            why = f"the last Sun sync is lost since the {('Home/Park at ' + lost) if lost else 'restart'}"
        d_ra = ((d_ra + 12.0) % 24.0) - 12.0
        try:
            dec = float(self.sun_radec()[1]) if self.sun_radec else 0.0
        except Exception:  # noqa: BLE001
            dec = 0.0
        deg = math.hypot(d_ra * 15.0 * math.cos(math.radians(dec)), d_dec)
        if deg < 0.2 or deg > 10.0:
            return None   # nothing worth adding, or not believable
        return {"d_ra_hours": d_ra, "d_dec_deg": d_dec, "deg": round(deg, 2), "pier": side,
                "note": f"{why}: aimed {deg:.1f} deg off to match it (the offset measured "
                        f"{('on ' + side + ' ') if side else ''}{raw.get('utc', '')})"}

    # ------------------------------------------- the picture directions alone
    def measure(self, confirm: bool) -> CentreRun:
        """Measure which way the picture moves for north and west (two short moves) without centring: the live
        view's N/S/E/W and its nudge pad. Needs the Sun or the Moon in view."""
        if not confirm:
            raise DeviceError("measuring moves the mount (two short moves): it needs confirming")
        if self.run.state == "running":
            raise DeviceError("already centring")
        self.mount.device()
        if self.free_camera is not None:
            self.free_camera()
        self._stop.clear()
        self._stop_why = ""
        self.run = CentreRun(uuid.uuid4().hex[:8], "running", "measuring the picture directions",
                             started_by="page", started_utc=_utc())

        def go(run: CentreRun) -> None:
            try:
                disk, size = self._clear_shot()
                disk = self._whole_shot(disk)
                m, _ = self._measure(run, disk, 2.0, slack=False)
                square, why = self._square(m)
                if not square:
                    raise DeviceError(f"the two moves did not agree ({why}): try again in a clear spell")
                self.m, self._m_pier, self._m_at, self._m_rot = m, self._pier(), time.time(), self._rot()
                self._keep_dirs()
                self._remember_mirror(m)
                self._move("east", 2.0)    # back to where it was
                self._move("south", 2.0)
                run.state, run.step = "done", "picture directions measured"
            except Exception as exc:  # noqa: BLE001 - reported to the page
                run.state, run.error = "failed", str(exc)
            finally:
                run.finished_utc = _utc()
        threading.Thread(target=go, args=(self.run,), name="sun-measure", daemon=True).start()
        return self.run

    def _radec(self) -> tuple[float, float] | None:
        try:
            pos = self.mount.status().get("position") or {}
            return float(pos["ra_hours"]), float(pos["dec_deg"])
        except Exception:  # noqa: BLE001 - no position: the seconds asked for are the measure
            return None

    def _moved_deg(self) -> float:
        """How far the mount is from where the search started (0 when the mount does not say)."""
        a, b = self._search_from, self._radec()
        if a is None or b is None:
            return 0.0
        ra1, d1, ra2, d2 = map(math.radians, (a[0] * 15.0, a[1], b[0] * 15.0, b[1]))
        c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(ra1 - ra2)
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    def _search_back(self, run: CentreRun) -> None:
        """A search that did not find the Sun goes back to where it started (the Go To's pointing), not left
        wherever it gave up (possibly degrees off)."""
        run.step = "not found: going back to where the search started"
        fast = RASTER_RATE_X / float(RATE.rstrip("x"))
        for axis, (pos, neg) in (("west", ("west", "east")), ("north", ("north", "south"))):
            left = -self._search_moves[axis]   # seconds at RATE
            while abs(left) >= 0.2:
                if abs(left) >= 3 * fast:   # the long way back at the spiral's rate (up to 5 deg)
                    sec = min(abs(left) / fast, self.mount.mcfg.max_nudge_s)
                    self._move(pos if left > 0 else neg, sec, RASTER_RATE)
                    done = sec * fast
                else:
                    sec = min(abs(left), self.mount.mcfg.max_nudge_s)
                    self._move(pos if left > 0 else neg, sec)
                    done = sec
                left -= done if left > 0 else -done

    def _whole_shot(self, disk: dict | None, like: dict | None = None) -> dict:
        """A disk seen whole (or very nearly) for the direction measure: a disk partly behind trees or cloud has
        its middle pulled off, and the measure reads wrong (e.g. mirrored). Waits like _clear_shot."""
        end = time.monotonic() + CLOUD_WAIT_S
        while True:
            if disk is not None and disk.get("covered") is not None and disk["covered"] <= MEASURE_COVERED:
                return disk
            if disk is not None and time.monotonic() > end:
                c = disk.get("covered")
                # "part of the disk is covered (0%)" would be wrong when the coverage was
                # not measured at all (None), not 0 % (e.g. a twilight Moon). Say which it is
                raise DeviceError((f"part of the disk is covered ({c:.0%})" if c is not None else
                                   "the whole disk could not be measured (a part-lit Moon, glare, or the disk at the "
                                   "frame's edge)") + ": the directions need the whole disk; try again in a clear spell")
            if disk is not None:
                self.run.step = "waiting for the whole disk to measure the directions"
                time.sleep(CLOUD_RETRY_S)
            disk, _ = self._clear_shot(like=like)

    def _clear_shot(self, like: dict | None = None) -> tuple[dict | None, tuple[int, int]]:
        """A frame with the Sun in it, clear of cloud: under a passing cloud keep looking (CLOUD_WAIT_S) instead of
        failing; ``like``: a disk the new one must be about as bright as (the same sky)."""
        end = time.monotonic() + CLOUD_WAIT_S
        while True:
            try:
                disk, size = self._shot()
                covered = disk is not None and (disk.get("covered") or 0) >= COVERED
                # a disk seen whole is good to centre on however bright it is: in broken cloud the
                # brightness never holds still for an "about as bright as before" rule, and centring would sit
                # waiting through the breaks. The brightness rule stays for a disk whose coverage is unknown
                # (it runs off the frame), where a cloud could hide part of it unseen.
                whole = disk is not None and disk.get("covered") is not None and not covered
                if disk is not None and not covered and (whole or like is None or abs(disk["peak"] - like["peak"]) <=
                                                         BRIGHT_CHANGE * max(disk["peak"], like["peak"])):
                    return disk, size
                why = ("part of the disk is covered (its middle would be off)" if covered
                       else "the Sun's brightness changed (cloud passing)" if disk is not None else "no Sun in view")
            except DeviceError as exc:
                if "dimmer than before" not in str(exc):
                    raise
                why = "the Sun is behind cloud"
                if self.good_exposure:
                    self.exposure_s = self.good_exposure
            sky = self.sky()
            if sky["state"] == "trees":
                raise DeviceError(f"{sky['why']}: try again when it is clear of them")
            if time.monotonic() > end or self._stop.is_set():
                raise DeviceError(f"{why}: gave up after {CLOUD_WAIT_S:.0f} s; try again in a clear spell")
            self.run.step = f"{why}: waiting for it to clear"
            time.sleep(CLOUD_RETRY_S)

    def _partial_moon(self) -> bool:
        try:
            return self.lit is not None and float(self.lit()) < FULL_MOON_LIT
        except Exception:  # noqa: BLE001 - not known: the plain disk
            return False

    def _want_radius(self) -> float | None:
        """The Sun's (and about the Moon's) radius in the centring frame's pixels, when the scale is known."""
        try:
            scale = self.scale()
        except Exception:  # noqa: BLE001
            return None
        return DISK_RADIUS_ARCMIN * 60.0 / (float(scale) * BINNING) if scale else None

    def _disk(self, img: np.ndarray) -> dict | None:
        """The disk in a frame: on a partly lit Moon the circle fitted to its limb (centring on the
        bright part puts a half Moon 0.4 radii off, and "the whole disk in view" never comes, so centring hangs);
        otherwise the bright disk's middle."""
        if self._partial_moon():
            d = moon_disk(img, self._want_radius())
            if d is not None:
                return d
            plain = find_disk(img)
            if plain is not None:   # a Moon whose limb did not fit: never centred on its bright part as if whole
                plain["covered"] = None
            return plain
        return self._phase(find_disk(img))

    def _phase(self, disk: dict | None) -> dict | None:
        """On the Moon only its lit part shows (e.g. a 45 % Moon read as "something across 68 % of the
        disk"): the share not lit is expected, so only what is missing beyond it counts as covered."""
        if disk is None or disk.get("covered") is None or self.lit is None or disk.get("fit"):
            return disk
        try:
            lit = float(self.lit())
        except Exception:  # noqa: BLE001 - as the Sun
            return disk
        if lit >= 0.98:
            return disk
        # the lit part of a disk of radius r (its widest extent) fills about `lit` of the circle; a gibbous or
        # half Moon's widest extent is still the diameter, a crescent's is too (horn to horn)
        # plus TERMINATOR_DIM: near the terminator the Moon is dim (low sun there), under the half-peak cut
        # (e.g. a 45 % Moon measured 68 % "covered", 13 % beyond its dark part)
        return {**disk, "covered": round(max(-0.1, float(disk["covered"]) - (1.0 - lit) - TERMINATOR_DIM), 3)}

    def note_cover(self, disk: dict | None) -> None:
        if disk is not None and disk.get("covered") is not None:
            self._cover = (time.monotonic(), float(disk["covered"]))

    def note_level(self, per_ms: float, kind: str = "") -> None:
        """Remember how bright the disk is (per ms of exposure, so exposure changes do not count). Readings are only
        compared with others of the same ``kind``: centring's 2x2-binned stills read three times brighter
        a pixel than full-resolution video, and a clear Sun on video would be "cloud" (0.33) next to them."""
        now = time.monotonic()
        self._seen = [e for e in self._seen if now - e[0] < 600] + [(now, float(per_ms), kind)]
        recent = sorted(v for t, v, k in self._seen if now - t < 300 and k == kind)
        # the clear Sun: the brightest seen lately, but not one odd frame (a frame from a video's start,
        # read with the wrong exposure, can come out 3x too bright and make a clear sky "cloud" for minutes)
        self._clear_level = recent[-min(CLEAR_RANK, 1 + len(recent) // 5)] if recent else None   # few: the brightest
        if self.on_sky is not None:
            sky = self.sky()
            st = sky["state"]
            # "clear" teaches the skyline only with the whole disk seen just now: after minutes in the
            # trees the brightest recent frame is itself one through the trees, a dim Sun reads "bright", and
            # the line would be lowered where the disk is partly covered
            whole = self._cover is not None and now - self._cover[0] <= COVER_FRESH_S and self._cover[1] < COVERED
            # ... and at full brightness: the Sun through a gap in the branches can read 0.8 of clear with
            # its visible part round, and the line would be lowered where the disk is mostly covered
            if st == "clear" and (not whole or (sky.get("brightness") or 0) < CLEAR_FOR_SKYLINE):
                st = ""
            if st in ("clear", "trees") and "sun_alt" in sky and (st != self._told[0] or now - self._told[1] > 300):
                self._told = (st, now)   # a new state, or every 5 min of the same: the Sun measures the trees
                try:
                    self.on_sky(st, sky["sun_alt"], sky["sun_az"], sky["sun_alt"] - sky["above_line_deg"])
                except Exception as exc:  # noqa: BLE001 - only a suggestion
                    log.info("horizon from the Sun: %s", exc)

    def why_no_sun(self, otherwise: str) -> str:
        """Why the Sun cannot be seen, as the sky watch knows it (e.g. behind the trees, not
        "cloud, or off the centre field"), else ``otherwise``."""
        sky = self.sky()
        if sky.get("state") == "trees":
            return f"the Sun is behind the trees ({sky['why']}): try again when it is clear of them"
        if sky.get("state") == "cloud":
            return f"cloud in front of the Sun ({sky['why']}): try again when it passes"
        return otherwise

    def reading(self) -> dict:
        """The latest look at the disk for the Sun watch: fresh when both the brightness and the cover
        were measured within COVER_FRESH_S; ``level``: the disk's brightness per ms (``kind``: what measured it)."""
        now = time.monotonic()
        sky = self.sky()
        last = self._seen[-1] if self._seen else None
        fresh = bool(self._cover and last and now - self._cover[0] <= COVER_FRESH_S and now - last[0] <= COVER_FRESH_S)
        return {"fresh": fresh, "brightness": sky.get("brightness"), "covered": self._cover[1] if fresh else None,
                "state": sky.get("state"), "why": sky.get("why"), "level": last[1] if fresh else None,
                "kind": last[2] if fresh else None}

    def sky(self) -> dict:
        """Clear, cloud passing, or the Sun going behind trees (both dim it the same way). Trees:
        the Sun near or under the local horizon line and dimmed without recovering for a minute; anything else
        that dims it is cloud (it comes and goes)."""
        now = time.monotonic()
        out: dict = {"state": "unknown", "why": ""}
        near = None
        if self.where is not None:
            try:
                alt, az, line = self.where()
                near = alt - line
                out.update({"sun_alt": round(alt, 1), "sun_az": round(az, 1), "above_line_deg": round(near, 1)})
            except Exception:  # noqa: BLE001 - no position: by brightness alone
                pass
        if self._cover and now - self._cover[0] <= COVER_FRESH_S and self._cover[1] >= COVERED:
            out["covered"] = round(self._cover[1], 2)
            if near is not None and near < COVER_TREES_DEG:
                out.update(state="trees", why=f"something is across {self._cover[1]:.0%} of the disk, {near:.1f} deg "
                                              "from your horizon line: the Sun is partly behind trees")
            else:
                where = f", {near:.1f} deg above your horizon line" if near is not None else ""
                out.update(state="cloud", why=f"cloud across {self._cover[1]:.0%} of the disk{where}")
            return out
        if not self._seen or not self._clear_level:
            return out
        kind = self._seen[-1][2]
        level = self._seen[-1][1] / self._clear_level
        out["brightness"] = round(level, 2)
        if level >= DIM:
            out.update(state="clear", why="the Sun is bright")
            return out
        dimmed_since = now
        for t, v, k in reversed(self._seen):   # how long it has stayed dim
            if k != kind:
                continue
            if v / self._clear_level >= DIM:
                break
            dimmed_since = t
        dim_for = now - dimmed_since
        if near is not None and not self._line_measured():
            # a line borrowed from another rig can say "going behind the trees" where there are none:
            # a dim Sun near a line not measured for this rig is not trees. Only a disk seen partly covered is
            out.update(state="cloud", why=f"dimmed for {dim_for:.0f} s ({near:.1f} deg from a horizon line not "
                                          "measured for this rig: not taken as trees)")
            return out
        if near is not None and near < TREE_MARGIN_DEG and dim_for >= TREE_PERSIST_S:
            out.update(state="trees", why=f"the Sun is {near:.1f} deg from your horizon line and has stayed dim "
                                          f"for {dim_for:.0f} s: going behind the trees")
        elif near is not None and near < 0:
            out.update(state="trees", why=f"the Sun is {-near:.1f} deg under your horizon line")
        else:
            out.update(state="cloud", why=f"dimmed for {dim_for:.0f} s, {near:.1f} deg above your horizon line"
                       if near is not None else f"dimmed for {dim_for:.0f} s")
        return out

    def _line_measured(self) -> bool:
        try:
            return True if self.line_measured is None else bool(self.line_measured())
        except Exception:  # noqa: BLE001 - not known: not measured (never a trees verdict on a guess)
            return False

    def _inside(self, disk: dict | None) -> bool:
        """The whole disk in the frame, not clipped by its edge: what the direction measure needs (a
        search that stops on a disk just touching the edge leaves centring waiting for a whole one). And the size of
        the Sun (or Moon) at this scale: a round patch of glow at 1 s can read as "the whole disk in
        view" degrees from the Sun."""
        if disk is None or disk.get("covered") is None or disk["covered"] > MEASURE_COVERED:
            return False
        try:
            scale = self.scale()
        except Exception:  # noqa: BLE001 - no scale: shape alone
            scale = None
        if scale:
            want = DISK_RADIUS_ARCMIN * 60.0 / (float(scale) * BINNING)   # px in the binned frame
            r = float(disk["r"]) if disk.get("r") else math.sqrt(float(disk.get("px", 0)) / math.pi)
            if not DISK_SIZE_RANGE[0] * want <= r <= DISK_SIZE_RANGE[1] * want:
                return False
        return True

    @staticmethod
    def _edge_ok(disk: dict) -> bool:
        """Part of a disk in view (running off the frame): centring can work from that."""
        return disk.get("px", 0) >= MIN_DISK_PX

    def _pier(self) -> str | None:
        try:
            return (self.mount.status().get("position") or {}).get("pier_side")
        except Exception:  # noqa: BLE001 - unknown: learn again
            return None

    def _move(self, direction: str, seconds: float, rate: str = RATE) -> None:
        if self._stop.is_set():
            raise DeviceError("stopped" + (f" ({self._stop_why})" if self._stop_why else ""))
        seconds = min(self.mount.mcfg.max_nudge_s, max(0.2, seconds))
        self.mount.nudge(direction, seconds, rate)
        moves = getattr(self, "_search_moves", None)
        if moves is not None:   # counted in seconds at RATE (a faster move counts for more)
            axis, sign = {"west": ("west", 1), "east": ("west", -1), "north": ("north", 1),
                          "south": ("north", -1)}[direction]
            factor = float(rate.rstrip("x")) / float(RATE.rstrip("x"))
            moves[axis] += sign * seconds * factor

    def _measure(self, run, disk: dict, t: float, slack: bool) -> tuple[np.ndarray, dict]:
        """How the picture moves for each mount direction: px per second of a move west and north. ``slack``: each
        measured move comes after a short unmeasured one the same way (takes up backlash), and a move the other way
        before it, so the disk ends near where it was."""
        vecs = []
        for d, back in (("west", "east"), ("north", "south")):
            run.step = f"measuring the {d} direction" + (" again" if slack else "")
            if slack:
                self._move(back, t / 2)
                self._move(d, SLACK_S)
                disk = self._whole_shot(None, like=disk)
            self._move(d, t)
            d1 = self._whole_shot(None, like=disk)   # a cloud between the two frames: wait for the same sky
            v = np.array([d1["x"] - disk["x"], d1["y"] - disk["y"]]) / t   # px per second of move
            if np.hypot(*v) < 1.0:
                raise DeviceError(f"the disk did not move when the mount moved {d} (a stuck axis?)")
            vecs.append(v)
            disk = d1
        m = np.column_stack(vecs)
        if abs(np.linalg.det(m)) < 0.2 * np.hypot(*vecs[0]) * np.hypot(*vecs[1]):
            raise DeviceError("the two directions moved the disk the same way: cannot centre")
        return m, disk

    @staticmethod
    def _square(m: np.ndarray) -> tuple[bool, str]:
        """Whether the two test moves look right: about square to each other, about as long. Logs them."""
        w, n = m[:, 0], m[:, 1]
        ang = float(np.degrees(np.arctan2(abs(w[0] * n[1] - w[1] * n[0]), float(w @ n))))
        ratio = float(np.hypot(*w) / max(np.hypot(*n), 1e-9))
        log.info("Sun centring: test moves west (%.1f, %.1f) north (%.1f, %.1f) px/s: %.0f deg apart, lengths %.2f",
                 w[0], w[1], n[0], n[1], ang, ratio)
        bad = []
        if abs(ang - 90.0) > MEASURE_SQUARE_DEG:
            bad.append(f"{ang:.0f} deg apart, not 90")
        if not MEASURE_LENGTH_RATIO[0] <= ratio <= MEASURE_LENGTH_RATIO[1]:
            bad.append(f"west {ratio:.2f} x as long as north")
        return not bad, ", ".join(bad)

    def _arcmin(self, px: float, size: tuple[int, int] | None = None) -> float | None:
        s = self.scale()
        return px * s * BINNING / 60.0 if s else None

    def _run(self, run: CentreRun) -> None:
        self._search_moves = None
        self.dirs_used = ""
        try:
            run.step = "finding the disk"
            try:
                first, _ = self._shot()
            except DeviceError as exc:
                if "dimmer than before" not in str(exc):
                    raise
                first = None   # far dimmer: cloud, or the Sun outside the frame (a Go To that missed): look
            if first is None or first.get("covered") is None:   # not in view, or running off the frame
                try:
                    found = self._search(run)
                except Exception as exc:
                    # a search that ends on an error keeps its frames to replay too
                    kept = self._save_search(run, f"the search stopped on an error: {exc}")
                    if kept:
                        raise DeviceError(f"{exc}; the search's frames are kept in {kept}") from exc
                    raise
                self._search_moves = None
                if not found and not self.search_part:
                    kept = self._save_search(run, self.search_failed)
                    # a search that finds nothing must not fall through to the cloud wait, or a clear sky
                    # is reported as "the Sun is behind cloud: gave up after 120 s". Off the frame is not cloud:
                    # only the sky watch (a disk seen dimming) may say cloud or trees
                    away = self._moved_deg()
                    raise DeviceError(self.why_no_sun(
                        f"Sun not in the field: no Sun in the camera's view, and the search did not find it "
                        f"({self.search_failed})"
                        + (f"; the mount is {away:.1f} deg from where the search started" if away >= 0.5 else
                           "; the mount is back where it started")
                        + (f"; picture directions {self.dirs_used}" if self.dirs_used else "")
                        + (f"; its frames are kept in {kept}" if kept else "")
                        + ": Go To the Sun again, or nudge towards it until part of the disk shows"))
                self._looks = []
                try:
                    first, _ = self._shot()
                except DeviceError as exc:
                    if "dimmer than before" not in str(exc):
                        raise
                    first, _ = self._clear_shot()   # cloud is a wait, not "not in the field"
            if first is None and not self.good_exposure:
                raise DeviceError(self.why_no_sun("no Sun in the camera's view (cloud, or more than a frame away): "
                                                  "nudge towards it"))
            whole = first is not None and (first.get("covered") or 0) < COVERED
            disk, size = (first, _) if whole else self._clear_shot()
            cx, cy = size[0] / 2.0, size[1] / 2.0
            pier = self._pier()
            measured = None
            if self.m is not None and pier is not None and pier == self._m_pier and self._still_valid():
                m = self.m   # learned before on this pier side: no test moves (fewer frames, less to go wrong)
            else:
                # how the picture moves for each mount direction (camera rotation, pier side): measured
                off = float(np.hypot(disk["x"] - cx, disk["y"] - cy))
                arc = self._arcmin(off, size) or 10.0
                t = min(4.0, max(1.0, arc / RATE_ARCMIN_S / 2))
                disk = self._whole_shot(disk)
                m, disk = self._measure(run, disk, t, slack=False)
                square, why = self._square(m)
                self.orientation_unsure = None
                if not square:
                    log.warning("Sun centring: the test moves do not agree (%s): measuring again with %.0f s moves",
                                why, max(MEASURE_RETRY_S, t))
                    try:
                        self._move("east", t)     # back to where the test moves started
                        self._move("south", t)
                        disk = self._whole_shot(None)
                        m2, disk = self._measure(run, disk, max(MEASURE_RETRY_S, t), slack=True)
                        m = m2
                        square, why = self._square(m)
                    except DeviceError as exc:
                        if "stopped" in str(exc):
                            raise
                        why = f"{why}; measuring again failed: {exc}"
                        disk, _ = self._clear_shot()
                    if not square:
                        # centre on them (each round looks again, so they need only be roughly right) but keep
                        # no picture orientation: a wrong one turns every picture the wrong way
                        self.orientation_unsure = {"utc": _utc(), "why": why}
                        log.warning("Sun centring: the test moves still do not agree (%s): centring without a "
                                    "picture orientation", why)
                # kept only when the centring succeeds (a measure taken with trees across the disk can
                # read the picture mirrored; kept after a failed centring, it would turn later recordings the
                # wrong way)
                measured = (m, pier, time.time(), self._rot()) if square else None
            for i in range(MAX_ROUNDS):
                off_px = np.array([cx - disk["x"], cy - disk["y"]])
                arc = self._arcmin(float(np.hypot(*off_px)), size)
                run.offset_arcmin.append(round(arc, 1) if arc is not None else -1)
                if arc is not None and arc <= DONE_ARCMIN or float(np.hypot(*off_px)) < 3:
                    break
                sw, sn = np.linalg.solve(m, off_px)   # seconds west, seconds north (negative: the other way)
                run.step = f"round {i + 1}: moving {abs(sw):.1f} s {'west' if sw > 0 else 'east'}, " \
                           f"{abs(sn):.1f} s {'north' if sn > 0 else 'south'}"
                if abs(sw) >= 0.2:
                    self._move("west" if sw > 0 else "east", abs(sw))
                if abs(sn) >= 0.2:
                    self._move("north" if sn > 0 else "south", abs(sn))
                disk, _ = self._clear_shot()
            off_px = np.array([cx - disk["x"], cy - disk["y"]])
            arc = self._arcmin(float(np.hypot(*off_px)), size)
            if measured is not None and self._mirror_disagrees(measured[0]):
                # the measure reads the other mirror than the rig's: the mount's north
                # nudge is reversed on this pier side (picture() turns north back). The directions themselves are
                # right for moving: kept
                self.mirror_conflict = {"utc": _utc(), "pier": measured[1], "north_nudge_reversed": True}
                log.info("Sun centring: on %s the mount's north nudge reads reversed (the picture's mirror is "
                         "the rig's): north turned back for the pictures", measured[1])
            if self.orientation_unsure is not None and measured is None:
                self.m, self._m_pier, self._m_at = None, None, 0.0   # nothing kept: the next centring measures again
            if measured is not None:
                self.m, self._m_pier, self._m_at, self._m_rot = measured   # for live video and the next centring
                self._keep_dirs()
                self._remember_mirror(measured[0])
                log.info("Sun centring: picture directions measured (north %s deg, rotator %s)",
                         (self.picture() or {}).get("north_deg"), self._m_rot)
            run.state = "done"
            run.step = f"centred: {arc:.1f} arcmin from the middle" if arc is not None else "centred"
            if self.orientation_unsure is not None and measured is None:
                run.step += "; the picture's orientation was not measured (the test moves disagreed)"
            if self.dirs_used:
                run.step += f"; searched with the picture directions {self.dirs_used}"
            if self.sun_radec is not None and (arc is None or arc <= 2 * DONE_ARCMIN):
                # the Sun is a known target: tell the mount where it really points, as a plate solve does at night
                # (else the sky map's crosshair can sit 17 arcmin from the Sun after centring)
                try:
                    ra, dec = self.sun_radec()
                    before = self._radec()
                    self.mount.sync(ra, dec)
                    run.step += "; mount synced to the Sun"
                    if self.on_synced is not None:
                        try:
                            self.on_synced(None if before is None else self._sep_arcmin(before, (ra, dec)), "Centre")
                        except Exception:  # noqa: BLE001 - the master record is extra
                            pass
                    if before is not None:
                        note = self._keep_offset(before, (ra, dec))
                        if note:
                            run.step += f" ({note})"
                except Exception as exc:  # noqa: BLE001 - centred either way
                    log.info("syncing the mount to the Sun: %s", exc)
            if self.on_sky is not None and self.where is not None and (self.lit is None or float(self.lit()) >= 0.999):
                # a Sun centred here is proof the line is clear here (a suggestion only)
                try:
                    alt, az, line = self.where()
                    self.on_sky("clear", alt, az, line)
                except Exception:  # noqa: BLE001 - the suggestion is extra
                    pass
            log.info("Sun centred: %s", run.step)
        except Exception as exc:  # noqa: BLE001 - reported to the page
            run.state, run.error = "failed", (f"stopped: {self._stop_why}" if self._stop_why and self._stop.is_set()
                                              else str(exc))
            if self.lost_advice is not None and not (self._stop_why and self._stop.is_set()):
                try:
                    tip = self.lost_advice()
                    if tip:
                        run.error += f". {tip}"
                except Exception:  # noqa: BLE001 - the advice is extra
                    pass
            log.warning("centring the Sun failed: %s", run.error)
        finally:
            run.finished_utc = _utc()
