"""Live stacking: Autorun light frames aligned and averaged as they arrive, shown as one deepening image.

AstroCave's own implementation (numpy only; no OpenCV on the Pi), from standard, published methods:

0. **Calibration** (calib.py), when masters exist: dark (or bias), flat, hot and bad pixels, all in
   float. A master that does not fit the frame is skipped with a note on the page.
1. **Frame in.** Each saved Autorun light frame of the current target (the raw FITS stays on disk as
   usual: stacking never replaces the frames). Colour frames are combined into 2x2 "superpixels"
   (R, G, B per cell): half the resolution, plenty for watching a target build up, a quarter of the work.
2. **Stars.** Local maxima well above the background, centred on their light-weighted centroid; the
   brightest ``stars`` are kept with their HFR.
3. **Quality.** A frame with far fewer stars than the reference (clouds) or much bigger stars
   (wind, focus, guiding) is rejected, with the reason counted. Frames that arrive while the previous one
   is still being stacked are counted separately ("busy"), never mixed up with quality rejections.
4. **Alignment.** Triangles of neighbouring bright stars are compared by shape (side ratios do not change
   with shift, rotation or scale); matching triangles vote for star pairs; a similarity transform (shift,
   rotation, scale) is fitted to the pairs with RANSAC and refined on the inliers. This copes with
   dithering, field rotation and a meridian flip (180 deg).
5. **Accumulation, per pixel.** The frame is resampled onto the first frame's grid (bilinear) and each
   pixel keeps its own running mean, variance and count (Welford). Pixels a frame does not cover (edges
   after rotation or a flip) are simply not counted, so borders are averaged over the frames they really
   had, not darkened. From ``reject_after`` frames on, a pixel value further than ``kappa`` standard
   deviations from that pixel's mean is left out (kappa-sigma rejection): satellite and aircraft trails,
   cosmic rays and hot pixels (which move against the stars with dithering) disappear from the stack.
6. **Out.** A stretched JPEG preview after every frame; Save writes the stack as a 32-bit float FITS
   (R, G, B planes) with the frame count, written to a temporary file and then renamed, so a power cut
   cannot leave a half-written stack.

The stack restarts when the target, filter, binning, exposure or image size changes (frames that
cannot be averaged together), or on Reset.
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError

from .files import write_atomic, merged_settings
from . import fits
from .calib import Calibration
from .camera import CameraService, Capture
from .config import ApiConfig
from .preview import BAYER, debayer, release_memory, stretch

log = logging.getLogger(__name__)


@dataclass
class StackSettings:
    enabled: bool = False
    stars: int = 40  # brightest stars used to align
    min_star_ratio: float = 0.4  # fewer, or dimmer, stars than this x the reference: rejected (clouds?)
    max_hfr_ratio: float = 1.6  # stars bigger than this x the reference: rejected (wind, focus, guiding)
    kappa: float = 3.0  # per-pixel outlier rejection (0 = plain mean)
    reject_after: int = 5  # start rejecting once a pixel has this many values
    min_matches: int = 6  # star pairs needed to trust an alignment
    max_rms_px: float = 1.5  # alignment residual limit (superpixels)
    use_bias: bool = True  # calibrate with the matching masters when there are some
    use_dark: bool = True
    use_flat: bool = True

    def check(self) -> None:
        if not 10 <= self.stars <= 200 or not 0 <= self.kappa <= 10 or not 3 <= self.reject_after <= 50:
            raise ConfigError("stars 10-200, kappa 0-10, reject after 3-50 frames")
        if not 0 < self.min_star_ratio < 1 or not 1 < self.max_hfr_ratio <= 5:
            raise ConfigError("star ratio 0-1, HFR ratio 1-5")
        if not 3 <= self.min_matches <= 50 or not 0.2 <= self.max_rms_px <= 10:
            raise ConfigError("matches 3-50, residual 0.2-10 px")


@dataclass
class StackState:
    key: str = ""  # what the frames have in common (target, filter, binning, exposure, size)
    target: str = ""
    stacked: int = 0
    rejected: dict = field(default_factory=dict)  # reason -> count
    busy: int = 0
    last: dict = field(default_factory=dict)  # the latest frame: accepted or why not, shift, rotation, stars
    exposure_s: float = 0.0
    started_utc: str = ""
    updated_utc: str = ""
    saved_path: str = ""
    error: str = ""
    calibration: dict = field(default_factory=dict)  # masters used for this stack, and notes


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- stars
def _smooth(a: np.ndarray) -> np.ndarray:
    """A [1 2 1] x [1 2 1] / 16 blur: a matched filter for small stars. A lone noise or hot pixel drops to a
    quarter of its height while a star, spread over neighbouring pixels, keeps most of it."""
    p = np.pad(a, 1, mode="edge")
    r = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
    return (r[:-2] + 2 * r[1:-1] + r[2:]) / 16.0


def find_stars(lum: np.ndarray, count: int = 40, sigma: float = 5.0, box: int = 4) -> np.ndarray:
    """(N, 4) rows of x, y, flux, hfr for the brightest ``count`` stars (centroids, sub-pixel).

    Stars are found and ranked on a slightly smoothed copy. On the raw pixels, undersampled stars (a
    short focal length, binning, colour superpixels: 9"/px, for example) look like single noise spikes,
    and ranking by the brightest single pixel filled each frame's list with different spikes, so frames
    could not be matched. Centroids, flux and HFR are measured on the raw pixels.
    """
    a = lum.astype(np.float32, copy=False)
    sm = _smooth(a)
    h, w = a.shape
    step = max(1, int(math.sqrt(a.size / 250_000)))
    s = sm[::step, ::step]
    bg = float(np.median(s))
    noise = float(np.median(np.abs(s - bg))) * 1.4826 or 1.0
    c = sm[1:-1, 1:-1]
    peak = c > bg + sigma * noise
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                peak &= c >= sm[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
    ys, xs = np.nonzero(peak)
    ys, xs = ys + 1, xs + 1
    ok = (ys >= box) & (ys < h - box) & (xs >= box) & (xs < w - box)
    ys, xs = ys[ok], xs[ok]
    order = np.argsort(sm[ys, xs])[::-1]
    yy, xx = np.mgrid[-box:box + 1, -box:box + 1]
    out, taken = [], np.zeros((h // (2 * box) + 2, w // (2 * box) + 2), bool)
    full = float(a.max())
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        gy, gx = y // (2 * box), x // (2 * box)
        if taken[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2].any():
            continue
        if full > 0 and a[y - 1:y + 2, x - 1:x + 2].max() >= 0.98 * full:
            continue  # saturated: its centre is not reliable
        f = np.clip(a[y - box:y + box + 1, x - box:x + box + 1] - bg, 0, None)
        flux = float(f.sum())
        if flux <= 0:
            continue
        cy, cx = float((f * yy).sum() / flux), float((f * xx).sum() / flux)
        hfr = float((f * np.hypot(yy - cy, xx - cx)).sum() / flux)
        taken[gy, gx] = True
        out.append((x + cx, y + cy, flux, hfr))
        if len(out) >= count:
            break
    return np.array(out, dtype=np.float64).reshape(-1, 4)


# ------------------------------------------------------------ alignment
def _triangles(xy: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of each star with pairs of its k nearest neighbours: (vertex indices, shape invariants)."""
    n = len(xy)
    if n < 3:
        return np.zeros((0, 3), int), np.zeros((0, 2))
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    tris = set()
    for i in range(n):
        near = np.argsort(d[i])[1:k + 1]
        for a, b in combinations(near, 2):
            tris.add(tuple(sorted((i, int(a), int(b)))))
    idx, inv = [], []
    for t in tris:
        p = xy[list(t)]
        sides = [np.hypot(*(p[1] - p[2])), np.hypot(*(p[0] - p[2])), np.hypot(*(p[0] - p[1]))]  # opposite each vertex
        o = np.argsort(sides)[::-1]  # longest first
        s = np.array(sides)[o]
        if s[0] < 1e-6 or s[2] / s[0] < 0.1:
            continue  # too thin to compare reliably
        idx.append([t[j] for j in o])  # vertices ordered by the side opposite them, longest first
        inv.append([s[1] / s[0], s[2] / s[0]])
    return np.array(idx, int).reshape(-1, 3), np.array(inv).reshape(-1, 2)


def _similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 matrix M (dst = M @ [x, y, 1]) of the best rotation + scale + shift, least squares."""
    a = np.zeros((2 * len(src), 4))
    a[0::2] = np.column_stack([src[:, 0], -src[:, 1], np.ones(len(src)), np.zeros(len(src))])
    a[1::2] = np.column_stack([src[:, 1], src[:, 0], np.zeros(len(src)), np.ones(len(src))])
    p, *_ = np.linalg.lstsq(a, dst.reshape(-1), rcond=None)
    c, s, tx, ty = p
    return np.array([[c, -s, tx], [s, c, ty]])


def match_transform(ref: np.ndarray, new: np.ndarray, min_matches: int = 6,
                    tol_px: float = 2.0, seed: int = 0) -> tuple[np.ndarray, int, float] | None:
    """Similarity transform taking ``new`` star positions onto ``ref``: (2x3 matrix, inliers, rms px).
    Star triangles first (any shift, rotation or flip); if they fail, a shift-only match by position."""
    return _match_triangles(ref, new, min_matches, tol_px, seed) or _match_shift(ref, new, min_matches, tol_px)


def _match_shift(ref: np.ndarray, new: np.ndarray, min_matches: int, tol_px: float,
                 max_shift_px: float = 60.0) -> tuple[np.ndarray, int, float] | None:
    """Guided frames barely move, but the brightest-N star lists can share only a third of their stars (the Moon's
    glow across the field reorders them: once only 15 of 40), too few for triangles. Every pair of stars
    closer than ``max_shift_px`` votes for its offset; the most-voted offset's pairs give the transform."""
    d = new[:, None, :2] - ref[None, :, :2]          # (new, ref, 2): offset of each candidate pair
    near = np.hypot(d[..., 0], d[..., 1]) < max_shift_px
    if near.sum() < min_matches:
        return None
    offs = d[near]
    cell = np.round(offs / tol_px).astype(int)
    keys, counts = np.unique(cell, axis=0, return_counts=True)
    top = keys[counts.argmax()] * tol_px
    ni, ri = np.nonzero(near & (np.hypot(d[..., 0] - top[0], d[..., 1] - top[1]) < 1.5 * tol_px))
    if len(ni) < min_matches or len(set(ni)) < min_matches or len(set(ri)) < min_matches:
        return None
    m = _similarity(new[ni, :2], ref[ri, :2])
    err = np.hypot(*(new[ni, :2] @ m[:, :2].T + m[:, 2] - ref[ri, :2]).T)
    keep = err < tol_px
    if keep.sum() < min_matches:
        return None
    m = _similarity(new[ni[keep], :2], ref[ri[keep], :2])
    err = np.hypot(*(new[ni[keep], :2] @ m[:, :2].T + m[:, 2] - ref[ri[keep], :2]).T)
    return m, int(keep.sum()), float(np.sqrt(np.mean(err ** 2)))


def _match_triangles(ref: np.ndarray, new: np.ndarray, min_matches: int, tol_px: float,
                     seed: int) -> tuple[np.ndarray, int, float] | None:
    ti_r, iv_r = _triangles(ref[:, :2])
    ti_n, iv_n = _triangles(new[:, :2])
    if not len(iv_r) or not len(iv_n):
        return None
    dist = np.hypot(*(iv_n[:, None, :] - iv_r[None, :, :]).transpose(2, 0, 1))
    best = dist.argmin(axis=1)
    good = dist[np.arange(len(best)), best] < 0.01
    votes = np.zeros((len(new), len(ref)), int)
    for tn, tr in zip(ti_n[good], ti_r[best[good]]):
        for a, b in zip(tn, tr):
            votes[a, b] += 1
    pairs = [(i, int(votes[i].argmax())) for i in range(len(new)) if votes[i].max() >= 2]
    if len(pairs) < 3:
        return None
    src = np.array([new[i, :2] for i, _ in pairs])
    dst = np.array([ref[j, :2] for _, j in pairs])
    rng = np.random.default_rng(seed)
    best_in = None
    for _ in range(200):  # RANSAC over pairs of pairs
        pick = rng.choice(len(pairs), 2, replace=False)
        m = _similarity(src[pick], dst[pick])
        err = np.hypot(*(src @ m[:, :2].T + m[:, 2] - dst).T)
        inl = err < tol_px
        if best_in is None or inl.sum() > best_in.sum():
            best_in = inl
    if best_in is None or best_in.sum() < min_matches:
        return None
    m = _similarity(src[best_in], dst[best_in])
    err = np.hypot(*(src[best_in] @ m[:, :2].T + m[:, 2] - dst[best_in]).T)
    return m, int(best_in.sum()), float(np.sqrt(np.mean(err ** 2)))


PREVIEW_W = 1600  # the stack preview's width (pixels) at most
MIN_FREE_MB = 250  # a frame is left out of the stack (not taken out of Autorun) below this much free memory


def mem_available_mb() -> float | None:
    """MemAvailable from /proc/meminfo (None where there is none)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


STRIP_ROWS = 128  # frames are aligned and added this many rows at a time: a 26 MP colour frame's full-size
#                    temporaries were ~0.5 GB, enough for a 2 GB Pi 4 to kill AstroCave mid-Autorun


def _warp_rows(img: np.ndarray, m: np.ndarray, y0: int, y1: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows y0..y1 of ``img`` resampled onto the reference grid (bilinear): (rows, coverage mask)."""
    a, t = m[:, :2], m[:, 2]
    inv = np.linalg.inv(a).astype(np.float32)
    yy, xx = np.mgrid[y0:y1, 0:w].astype(np.float32)
    xx -= np.float32(t[0])
    yy -= np.float32(t[1])
    sx = inv[0, 0] * xx + inv[0, 1] * yy
    sy = inv[1, 0] * xx + inv[1, 1] * yy
    ih, iw = img.shape[:2]
    ok = (sx >= 0) & (sy >= 0) & (sx <= iw - 1.001) & (sy <= ih - 1.001)
    x0 = np.clip(np.floor(sx).astype(np.int32), 0, iw - 2)
    yi = np.clip(np.floor(sy).astype(np.int32), 0, ih - 2)
    fx, fy = (sx - x0)[..., None], (sy - yi)[..., None]
    out = img[yi, x0] * ((1 - fx) * (1 - fy))
    out += img[yi, x0 + 1] * (fx * (1 - fy))
    out += img[yi + 1, x0] * ((1 - fx) * fy)
    out += img[yi + 1, x0 + 1] * (fx * fy)
    return out.astype(np.float32, copy=False), ok


def warp(img: np.ndarray, m: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Resample ``img`` (H, W, C) onto the reference grid: (warped, coverage mask). ``m`` maps img -> ref."""
    h, w = shape
    out = np.empty((h, w, img.shape[2]), np.float32)
    ok = np.empty((h, w), bool)
    for y0 in range(0, h, STRIP_ROWS):
        y1 = min(h, y0 + STRIP_ROWS)
        out[y0:y1], ok[y0:y1] = _warp_rows(img, m, y0, y1, w)
    return out, ok


class LiveStack:
    def __init__(self, cfg: ApiConfig, camera: CameraService, calib: Calibration | None = None) -> None:
        self.cfg, self.camera = cfg, camera
        self.data_dir = getattr(camera, "data_dir", cfg.data_dir)  # where the camera saves frames
        self.calib = calib or Calibration(self.data_dir)
        self.file = cfg.state_dir / "livestack.json"
        self.preview_file = cfg.state_dir / "preview" / "livestack.jpg"
        self.settings = StackSettings()
        try:
            d = json.loads(self.file.read_text())
            self.settings = StackSettings(**{k: v for k, v in d.items() if k in asdict(StackSettings())})
        except (OSError, ValueError, TypeError):
            pass
        self.state = StackState()
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._reset_arrays()
        camera.after_frame.append(self.after_frame)
        threading.Thread(target=self._worker, name="livestack", daemon=True).start()

    def _reset_arrays(self) -> None:
        self.mean = self.m2 = self.count = self.ref_stars = None
        self.ref_hfr = self.ref_n = None

    # -------------------------------------------------------- settings
    def update_settings(self, changes: dict) -> dict:
        unknown = set(changes) - set(asdict(StackSettings()))
        if unknown:
            raise ConfigError(f"unknown live stacking setting(s): {', '.join(sorted(unknown))}")
        new = merged_settings(StackSettings, self.settings, changes)
        new.check()
        self.settings = new
        self.file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.file, json.dumps(asdict(new), indent=2) + "\n")
        return asdict(new)

    def reset(self) -> dict:
        with self._lock:
            self._reset_arrays()
            self.state = StackState()
            self.preview_file.unlink(missing_ok=True)
        return self.status()

    # ------------------------------------------------------------ input
    def after_frame(self, dev: str, cap: Capture) -> None:
        """An Autorun light frame was saved: queue it (never blocks the camera)."""
        if not self.settings.enabled or not cap.path:
            return
        try:
            self._queue.put_nowait((self.data_dir / cap.path, cap.target, float(cap.seconds)))
        except queue.Full:
            self.state.busy += 1  # the previous frame is still being stacked: not a quality rejection

    def _worker(self) -> None:
        while True:
            path, target, seconds = self._queue.get()
            try:
                self.add(Path(path), target, seconds)
            except Exception as exc:  # noqa: BLE001 - one bad frame must not stop live stacking
                log.exception("live stacking failed on %s", path)
                self.state.error = f"{Path(path).name}: {exc}"
            finally:
                release_memory()

    def _reject(self, why: str, info: dict) -> dict:
        self.state.rejected[why] = self.state.rejected.get(why, 0) + 1
        self.state.last = {**info, "accepted": False, "why": why}
        log.info("live stack: frame rejected (%s)", why)
        return self.state.last

    def add(self, path: Path, target: str = "", seconds: float = 0.0) -> dict:
        """Stack one FITS frame (also used directly by tests)."""
        s = self.settings
        free = mem_available_mb()
        if free is not None and free < MIN_FREE_MB:   # better one frame left out than AstroCave killed mid-Autorun
            return self._reject("not enough free memory on the Pi", {"file": path.name, "free_mb": round(free),
                                                                     "utc": _utc()})
        hdr, raw = fits.read_image(path)
        try:
            raw, cal = self.calib.apply(raw, hdr, {"bias": s.use_bias, "dark": s.use_dark, "flat": s.use_flat})
        except ConfigError as exc:  # checked before the frame was touched: nothing half-calibrated
            cal = {"used": [], "notes": [f"calibration skipped: {exc}"], "id": "error"}
        pattern = hdr.get("BAYERPAT") if isinstance(hdr.get("BAYERPAT"), str) else None
        img = debayer(raw, pattern) if pattern and pattern.upper() in BAYER else raw.astype(np.float32)[..., None]
        img = img.astype(np.float32, copy=False)
        del raw   # the full-size calibrated frame: not needed once debayered
        key = json.dumps([target, hdr.get("FILTER"), hdr.get("XBINNING"), round(seconds, 3), list(img.shape),
                          cal["id"]])  # other masters: a new stack (calibrated and raw frames do not mix)
        lum = img.sum(axis=-1)
        stars = find_stars(lum, s.stars)
        info = {"file": path.name, "stars": len(stars),
                "hfr": round(float(np.median(stars[:, 3])), 2) if len(stars) else None, "utc": _utc()}
        with self._lock:
            st = self.state
            if self.mean is None or key != st.key:
                if len(stars) < max(s.min_matches, 8):
                    return self._reject("too few stars to start", info)
                self.state = st = StackState(key=key, target=target, exposure_s=seconds, started_utc=_utc(),
                                             calibration=cal)
                self.ref_stars, self.ref_n, self.ref_hfr = stars, len(stars), info["hfr"]
                self.ref_flux = float(np.median(stars[:, 2]))
                self.mean = img.copy()
                self.m2 = np.zeros_like(img)
                self.count = np.ones(img.shape[:2], np.uint16)
                st.stacked, st.updated_utc = 1, _utc()
                st.last = {**info, "accepted": True, "reference": True}
                self._write_preview()
                log.info("live stack: started on %s (%d stars)", path.name, len(stars))
                return st.last
            if len(stars) < s.min_star_ratio * self.ref_n:
                return self._reject("clouds? few stars", info)
            # star detection is deep enough to find a full list through thin cloud: cloud shows as dimmer stars
            flux = float(np.median(stars[:, 2]))
            if getattr(self, "ref_flux", 0.0) and flux < s.min_star_ratio * self.ref_flux:
                return self._reject("clouds? stars dimmer", {**info, "light_pct": round(100 * flux / self.ref_flux)})
            if self.ref_hfr and info["hfr"] and info["hfr"] > s.max_hfr_ratio * self.ref_hfr:
                return self._reject("soft stars (wind, focus, guiding)", info)
            fit = match_transform(self.ref_stars, stars, s.min_matches)
            if fit is None:
                return self._reject("could not align", info)
            m, n_in, rms = fit
            if rms > s.max_rms_px:
                return self._reject("alignment too loose", {**info, "rms_px": round(rms, 2)})
            h, w = self.mean.shape[:2]
            for y0 in range(0, h, STRIP_ROWS):   # strip by strip: never a second full-size frame in memory
                y1 = min(h, y0 + STRIP_ROWS)
                self._accumulate(*_warp_rows(img, m, y0, y1, w), rows=(y0, y1))
            st.stacked += 1
            st.updated_utc = _utc()
            st.calibration = cal
            rot = math.degrees(math.atan2(m[1, 0], m[0, 0]))
            st.last = {**info, "accepted": True, "shift_px": [round(float(m[0, 2]), 1), round(float(m[1, 2]), 1)],
                       "rotation_deg": round(rot, 2), "matches": n_in, "rms_px": round(rms, 2)}
            self._write_preview()
            return st.last

    def _accumulate(self, frame: np.ndarray, ok: np.ndarray, rows: tuple[int, int] | None = None) -> None:
        """Welford running mean/variance per pixel, with kappa-sigma rejection once a pixel has history.
        ``rows``: the frame is that strip of the stack (each pixel is on its own, so strips are exact)."""
        s = self.settings
        sl = slice(*rows) if rows else slice(None)
        cnt, mean, m2 = self.count[sl], self.mean[sl], self.m2[sl]   # views: updated in place
        use = ok.copy()
        if s.kappa > 0:
            judged = ok & (cnt >= s.reject_after)
            if judged.any():
                lum_mean = mean.sum(axis=-1)
                lum_var = m2.sum(axis=-1) / np.maximum(cnt - 1, 1)
                dev = np.abs(frame.sum(axis=-1) - lum_mean)
                floor = 0.02 * np.maximum(lum_mean, 1.0)  # never reject on noise that is tiny anyway
                out = judged & (dev > s.kappa * np.sqrt(lum_var) + floor)
                use &= ~out
        n = cnt.astype(np.float32) + use
        delta = frame - mean
        mean += np.where(use[..., None], delta / np.maximum(n, 1.0)[..., None], np.float32(0.0))
        m2 += np.where(use[..., None], delta * (frame - mean), np.float32(0.0))
        cnt += use.astype(np.uint16)

    # ----------------------------------------------------------- output
    def _write_preview(self) -> None:
        # the page's preview: binned down to <= PREVIEW_W wide first (at full size it took ~300 MB on a 26 MP frame)
        k = max(1, -(-self.mean.shape[1] // PREVIEW_W))
        h, w = self.mean.shape[0] // k * k, self.mean.shape[1] // k * k
        covered = (self.count[:h, :w] > 0).reshape(h // k, k, w // k, k).all(axis=(1, 3))
        img = self.mean[:h, :w].reshape(h // k, k, w // k, k, -1).mean(axis=(1, 3), dtype=np.float32)
        img[~covered] = 0
        step = max(1, img.shape[0] * img.shape[1] // 2_000_000)   # a sample: a full-size sort copies the frame
        full = float(np.percentile(img.reshape(-1, img.shape[-1])[::step], 99.99)) or 1.0
        if img.shape[-1] == 3:  # remove the background's colour cast before stretching
            bg = np.median(img.reshape(-1, 3)[:: max(1, img.size // 3 // 200_000)], axis=0)
            img = np.clip(img - bg + bg.mean(), 0, None)
        out = np.stack([stretch(img[..., i], full) for i in range(img.shape[-1])], axis=-1)
        from PIL import Image  # noqa: PLC0415
        arr = (out * 255.0 + 0.5).astype(np.uint8)
        im = Image.fromarray(arr[..., 0] if arr.shape[-1] == 1 else arr)
        self.preview_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.preview_file.with_suffix(".tmp.jpg")
        im.save(tmp, "JPEG", quality=88)
        tmp.replace(self.preview_file)

    def save(self) -> dict:
        """Write the stack as a 32-bit float FITS under Live/<target>/ (temporary file, then renamed)."""
        with self._lock:
            if self.mean is None:
                raise ConfigError("nothing stacked yet")
            st = self.state
            img = self.mean.copy()
            img[self.count == 0] = 0
            folder = self.data_dir / "Live" / (st.target or "stack")
            folder.mkdir(parents=True, exist_ok=True)
            name = (f"Stack_{st.target or 'stack'}_{st.stacked}x{st.exposure_s:g}s_"
                    f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.fit")
            dst = folder / name
            tmp = dst.with_suffix(".tmp")
            fits.write_float(tmp, img[..., 0] if img.shape[-1] == 1 else img, {
                "OBJECT": (st.target, "target"), "STACKCNT": (st.stacked, "frames stacked"),
                "EXPTIME": (st.exposure_s * st.stacked, "total exposure (s)"),
                "SUBEXP": (st.exposure_s, "single frame exposure (s)"),
                "STACKREJ": (int(self.settings.kappa > 0), "kappa-sigma pixel rejection"),
                "KAPPA": (float(self.settings.kappa), "rejection threshold (sigma)"),
                "CREATOR": ("AstroCave live stack", "")})
            os.replace(tmp, dst)
            st.saved_path = str(dst.relative_to(self.data_dir))
            log.info("live stack saved: %s", st.saved_path)
            return {"path": st.saved_path}

    def status(self) -> dict:
        st = asdict(self.state)
        st["total_exposure_s"] = round(self.state.exposure_s * self.state.stacked, 1)
        st["has_preview"] = self.preview_file.exists() and self.mean is not None
        return {"settings": asdict(self.settings), "state": st}
