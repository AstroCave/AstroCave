"""Frames to aligned night stacks (ported from the first blink search).

2x2 superpixel luminance of each raw Bayer frame (every cell summed, so the Bayer pattern does not matter), hot
pixels replaced, stars found, aligned on star triangles (a similarity fit: shift, turn, scale), clipped mean.
"""

from __future__ import annotations

import os

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from .packed import fits  # frames kept compressed (.fz/.zst) read too
from scipy import ndimage
from scipy.spatial import cKDTree


CALIBRATE = True   # subtract the matching master dark (calib.py) when there is one


SAT_RAW = 60000.0   # a raw 16-bit pixel at or above this is clipped, or close enough to full that it no longer counts light truly


def luminance(path: Path, calibrate: bool | None = None, sat: list | None = None) -> np.ndarray:
    """2x2 superpixel luminance of a raw Bayer frame (float32), the matching master dark subtracted first (when
    there is one), lone hot pixels replaced by the local median. A debayered 3-plane image is summed over its
    planes and binned 2x2 to the same scale (never dark-subtracted). ``sat`` (a list) receives one boolean map of
    the same shape: superpixels holding a clipped raw pixel (framephot.py: a star's light is not all there)."""
    raw = fits.getdata(path)
    if sat is not None:
        r2 = raw if raw.ndim == 2 else raw.max(axis=0)
        hh, ww = r2.shape[0] // 2 * 2, r2.shape[1] // 2 * 2
        c = r2[:hh, :ww] >= SAT_RAW
        sat.append(c[0::2, 0::2] | c[0::2, 1::2] | c[1::2, 0::2] | c[1::2, 1::2])
    a = raw.astype(np.float32)
    if (CALIBRATE if calibrate is None else calibrate) and a.ndim == 2:
        from . import calib
        try:
            got = calib.master_for(Path(path))
        except Exception:  # noqa: BLE001 - a dark that cannot be read leaves the light raw
            got = None
        if got is not None and got[1].shape == a.shape:
            a = a - got[1]
    green = band() == "G"
    if a.ndim == 3:
        a = a[1] * 2.0 if green else a.sum(axis=0)   # a debayered image: its green plane (x2: two green pixels a cell)
    else:
        warm = None
        if CALIBRATE if calibrate is None else calibrate:
            from . import calib
            try:
                warm = calib.warm_map(a.shape)   # the camera's warm pixels, dark or no dark
            except Exception:  # noqa: BLE001 - no map: the lone-hot-pixel test still runs
                warm = None
        lone_hot(a, warm)
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    if green and raw.ndim == 2:
        return green_cells(a, _bayer(path))
    return a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]


# TW Tri: AAVSO's rule for colour (Bayer) cameras is the green channel, reported as TG; the 2x2
# luminance (all four cells) is kept for finding things, the green channel for measurements that go to AAVSO.
# The band is set through the environment so the stacking worker processes see it too.
BAND_ENV = "ACAVE_BAND"


def band() -> str:
    """"L" (2x2 luminance, the default) or "G" (the two green pixels of each 2x2 Bayer cell)."""
    return "G" if os.environ.get(BAND_ENV, "L").strip().upper() == "G" else "L"


def band_key() -> str:
    """Part of every cache key: a green stack is never taken for a luminance one, nor the other way round."""
    return f"lum{LUM_VERSION}" + ("|G" if band() == "G" else "")


def _bayer(path) -> str:
    from .packed import fits as _f
    try:
        pat = str(_f.getheader(path).get("BAYERPAT", "RGGB")).upper().strip()
    except Exception:  # noqa: BLE001
        pat = "RGGB"
    return pat if len(pat) == 4 and sorted(pat) == ["B", "G", "G", "R"] else "RGGB"


def green_cells(a: np.ndarray, pat: str) -> np.ndarray:
    """The sum of the two green pixels of each 2x2 cell, for the cell order ``pat`` (RGGB, BGGR, GRBG, GBRG)."""
    cells = {0: a[0::2, 0::2], 1: a[0::2, 1::2], 2: a[1::2, 0::2], 3: a[1::2, 1::2]}
    g = [cells[i] for i, c in enumerate(pat) if c == "G"]
    return g[0] + g[1]


HOT_SIGMA = 8.0      # a raw pixel this far above its own colour's local level ...
HOT_NEIGHBOUR = 0.10 # ... whose eight raw neighbours all stay under this share of it (and under HOT_QUIET sigma) is a hot pixel
HOT_QUIET = 3.0
LUM_VERSION = "3"    # 3: the warm-pixel map patched in every light. Part of every stack's and every frame measurement's cache key: the loader changed what a frame is


def lone_hot(a: np.ndarray, warm: np.ndarray | None = None) -> int:
    """Replace lone hot pixels of a raw frame, in place; returns how many.

    Why: the old test worked on the 2x2 superpixels, where these optics put a star's core in ONE pixel
    (FWHM about 1): "hot, and no faint neighbour above 3 sigma" was true of the middle of every bright star (all its
    neighbours were hot themselves and were not counted) and of sharp faint stars. Measured on an M 81 frame: 97 %
    of the G 11-12 stars lost 0.4 mag, 72 % at G 13-13.5 lost 0.07 (up to 0.3), a different share in every frame.
    That was the +-0.1 mag floor of every brightness measured here, the "flat-topped" stars, and the stars "clipped
    near G 12".

    Now on the raw pixels, where a star (FWHM 2 raw pixels or so) always lights its neighbours whatever their
    colour, and a hot pixel does not: a pixel HOT_SIGMA above its own colour's local level whose eight neighbours
    each stay under HOT_NEIGHBOUR of its excess and under HOT_QUIET sigma. It takes its colour's local median."""
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    if h < 12 or w < 12:
        return 0
    ex = np.empty((h, w), np.float32)
    med = np.empty((h, w), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            pl = np.ascontiguousarray(a[dy:h:2, dx:w:2])
            m = cv2.medianBlur(pl, 5)                      # that colour's local level (a star covers under half of 5x5)
            med[dy:h:2, dx:w:2] = m
            ex[dy:h:2, dx:w:2] = pl - m
    s = 1.4826 * float(np.median(np.abs(ex[::7, ::7]))) + 1e-6
    ring = np.ones((3, 3), np.uint8); ring[1, 1] = 0
    nb = cv2.dilate(ex, ring)                              # the brightest of the eight neighbours
    hot = (ex > HOT_SIGMA * s) & (nb < HOT_QUIET * s) & (nb < HOT_NEIGHBOUR * ex)
    if warm is not None:   # the master darks' warm pixels (calib.warm_map), whatever this frame shows there
        hot |= warm[:h, :w]
    n = int(hot.sum())
    if n:
        a[:h, :w][hot] = med[hot]
    return n


def background(img: np.ndarray, box: int = 64) -> np.ndarray:
    th, tw = max(img.shape[0] // box, 1), max(img.shape[1] // box, 1)
    t = np.nan_to_num(img[:th * box, :tw * box]).reshape(th, box, tw, box).transpose(0, 2, 1, 3).reshape(th, tw, -1)
    small = ndimage.median_filter(np.median(t, axis=2).astype(np.float32), 5)
    return cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def stars(img: np.ndarray, n: int = 200) -> np.ndarray:
    """The n brightest point sources: (x, y, peak) rows, centroided."""
    sub = np.nan_to_num(img - background(img))
    s = 1.4826 * np.median(np.abs(sub[::4, ::4] - np.median(sub[::4, ::4]))) + 1e-6
    sm = cv2.GaussianBlur(sub, (0, 0), 1.2)
    peak = (sm == ndimage.maximum_filter(sm, 9)) & (sm > 8 * s)
    ys, xs = np.nonzero(peak)
    keep = (xs > 10) & (ys > 10) & (xs < img.shape[1] - 10) & (ys < img.shape[0] - 10)
    ys, xs = ys[keep], xs[keep]
    flux = sm[ys, xs]
    o = np.argsort(-flux)[:n]
    yy, xx = np.mgrid[-3:4, -3:4]
    out = []
    for y, x, f in zip(ys[o], xs[o], flux[o]):
        p = np.clip(sub[y - 3:y + 4, x - 3:x + 4], 0, None)
        t = p.sum()
        if t > 0:
            out.append((x + (p * xx).sum() / t, y + (p * yy).sum() / t, f))
    return np.array(out, np.float64).reshape(-1, 3)


def _triangles(pts: np.ndarray, k: int = 6):
    tree = cKDTree(pts)
    keys, idx = [], []
    for i, p in enumerate(pts):
        _, nb = tree.query(p, min(k + 1, len(pts)))
        nb = nb[1:]
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                tri = [i, nb[a], nb[b]]
                d = sorted([(np.hypot(*(pts[tri[u]] - pts[tri[v]])), tri[3 - u - v]) for u, v in ((0, 1), (0, 2), (1, 2))])
                if d[2][0] <= 0:
                    continue
                keys.append((d[0][0] / d[2][0], d[1][0] / d[2][0]))
                idx.append((d[0][1], d[1][1], d[2][1]))
    return np.array(keys).reshape(-1, 2), np.array(idx).reshape(-1, 3)


def match(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """A similarity transform (2x3) taking src star positions onto dst's, or None."""
    a, b = src[:60, :2], dst[:60, :2]
    if len(a) < 6 or len(b) < 6:
        return None
    ka, ia = _triangles(a)
    kb, ib = _triangles(b)
    if not len(ka) or not len(kb):
        return None
    d, j = cKDTree(kb).query(ka, 1, distance_upper_bound=0.01)
    votes: dict = defaultdict(int)
    for t, (dist, jj) in enumerate(zip(d, j)):
        if np.isfinite(dist):
            for u in range(3):
                votes[(ia[t][u], ib[jj][u])] += 1
    used_a, used_b, P, Q = set(), set(), [], []
    for (u, v), n in sorted(votes.items(), key=lambda kv: -kv[1]):
        if n < 2 or u in used_a or v in used_b:
            continue
        used_a.add(u); used_b.add(v); P.append(a[u]); Q.append(b[v])
    if len(P) < 6:
        return None
    M, inl = cv2.estimateAffinePartial2D(np.array(P, np.float32), np.array(Q, np.float32), method=cv2.RANSAC,
                                         ransacReprojThreshold=2.0, maxIters=5000)
    if M is None or inl.sum() < 6:
        return None
    return M


def apply(M: np.ndarray, xy) -> np.ndarray:
    xy = np.asarray(xy, float)
    return np.array([M[0, 0] * xy[0] + M[0, 1] * xy[1] + M[0, 2], M[1, 0] * xy[0] + M[1, 1] * xy[1] + M[1, 2]])


def warp(img: np.ndarray, M: np.ndarray, shape) -> np.ndarray:
    return cv2.warpAffine(img, M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR, borderValue=np.nan)


def clipped_mean(stack: np.ndarray) -> np.ndarray:
    if len(stack) < 3:
        return np.nanmean(stack, axis=0)
    med = np.nanmedian(stack, axis=0)
    s = 1.4826 * np.nanmedian(np.abs(stack - med), axis=0) + 1e-3
    ok = np.abs(stack - med) <= 3 * s
    return np.nansum(np.where(ok, stack, 0), axis=0) / np.maximum(np.sum(ok & np.isfinite(stack), axis=0), 1)


# Proper coaddition: each frame
# weighted by what it adds to a faint star's S/N: its light (transparency t), its sky noise and its star size.
# A star's light in frame i is t_i f; the best combination of the frames brought to one scale (x_i / t_i) weights them
# by (t_i / (sigma_i * fwhm_i))^2. Outliers are still clipped against the median, as in clipped_mean.
WEIGHTED = __import__('os').environ.get('ACAVE_STACK_WEIGHTED', '0') == '1'   # off until measured on real nights


def frame_fwhm(img: np.ndarray) -> float:
    """The median FWHM (px) of bright unsaturated stars, from their second moments."""
    st = stars(img, 80)
    top = 0.8 * float(np.nanmax(img))
    yy, xx = np.mgrid[-5:6, -5:6]
    w = []
    for x, y, _ in st:
        xi, yi = int(round(x)), int(round(y))
        p = img[yi - 5:yi + 6, xi - 5:xi + 6]
        if p.shape != (11, 11) or not np.isfinite(p).all() or p.max() > top:
            continue
        p = np.clip(p - np.median(np.r_[p[0], p[-1]]), 0, None)
        t = p.sum()
        if t <= 0:
            continue
        my, mx = (p * yy).sum() / t, (p * xx).sum() / t
        w.append(2.3548 * np.sqrt(((p * (yy - my) ** 2).sum() + (p * (xx - mx) ** 2).sum()) / (2 * t)))
    return float(np.median(w)) if len(w) >= 5 else float("nan")


def weighted_clipped_mean(stack: np.ndarray, w: np.ndarray) -> np.ndarray:
    """clipped_mean with a weight per frame (the frames already on one scale)."""
    if len(stack) < 3:
        return np.nansum(stack * w[:, None, None], axis=0) / max(float(np.sum(w)), 1e-12)
    med = np.nanmedian(stack, axis=0)
    s = 1.4826 * np.nanmedian(np.abs(stack - med), axis=0) + 1e-3
    ok = (np.abs(stack - med) <= 3 * s) & np.isfinite(stack)
    W = np.where(ok, w[:, None, None], 0.0)
    return (np.nansum(np.where(ok, stack, 0) * W, axis=0) / np.maximum(W.sum(axis=0), 1e-12)).astype(np.float32)


CLOUD_KEEP = 0.5   # a frame with less than this share of the night's clear-sky light is left out (cloud, dew)


def ap_sum(img: np.ndarray, xy: np.ndarray, r: float = 4.0) -> np.ndarray:
    """Aperture light of each position (ring-subtracted); NaN off the image."""
    out = np.full(len(xy), np.nan)
    yy, xx = np.mgrid[-10:11, -10:11]
    for k, (x, y) in enumerate(xy):
        xi, yi = int(round(x)), int(round(y))
        p = img[yi - 10:yi + 11, xi - 10:xi + 11]
        if p.shape != (21, 21) or not np.all(np.isfinite(p)):
            continue
        rr = np.hypot(xx - (x - xi), yy - (y - yi))
        out[k] = p[rr <= r].sum() - np.median(p[(rr > 6) & (rr <= 10)]) * (rr <= r).sum()
    return out


def transparency(frames_aligned: list[np.ndarray], exptimes: list[float]) -> np.ndarray:
    """Each aligned frame's light per second on the same unsaturated stars, as a share of the night's clearest
    (the 90th percentile frame). Grey, so it is cloud, dew or haze, not a filter."""
    med = np.nanmedian(np.array(frames_aligned, np.float32), axis=0)
    st = stars(np.nan_to_num(med), 300)
    top = 0.5 * np.nanmax(med)
    pts = np.array([(x, y) for x, y, _ in st if med[int(y), int(x)] < top][:150]).reshape(-1, 2)
    base = ap_sum(med, pts)
    ok = np.isfinite(base) & (base > 0)
    light = []
    for im, e in zip(frames_aligned, exptimes):
        f = ap_sum(im, pts[ok])
        g = np.isfinite(f)
        light.append(float(np.median(f[g] / base[ok][g])) / max(e, 1e-6) if g.sum() >= 10 else np.nan)
    light = np.array(light)
    best = np.nanpercentile(light, 90) if np.isfinite(light).any() else np.nan
    return light / best if np.isfinite(best) and best > 0 else np.full(len(light), np.nan)


CR_CLEAN = True     # cosmic rays cleaned from nights with fewer than CR_MIN_FRAMES frames
CR_MIN_FRAMES = 3   # from 3 frames up the clipped mean already throws a one-frame spike out
CR_SIGMA = 8.0      # a spike this far over the local sky is looked at
CR_TRACK_STRONG = 0.40   # two frames: the other frame shows nothing there (< 3 sigma) and the third-brightest
                         # neighbour is under this share (a 2-4 pixel track; wider is not a cosmic ray)
CR_LONE_SIGMA = 20.0     # one frame: at least this strong...
CR_LONE_SHARP = 0.03     # ...and the second-brightest neighbour under this share (stars one pixel wide still light
                         # their neighbours ~0.1; cosmic-ray hits ~0.005)


def clean_cosmics(img: np.ndarray, other: np.ndarray | None = None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Cosmic rays (Cygnus R3C1: "weird blocks" in a one-frame night that looked like artifacts): one- and
    two-pixel spikes sharper than any star, put back to the local sky. With one or two frames in a night the stack
    cannot vote a cosmic ray out (a one-frame night: three spikes of 142-311 sigma with ~0 sigma beside them).
    A star spreads over several pixels, so its second-brightest neighbour is about half its peak; a cosmic ray's
    is near nothing (a two-pixel track: the second neighbour still is). Returns (cleaned copy, [(x, y), ...]).
    Same field: 2-3 pixel TRACKS (diagonal or straight, 38-156 sigma, in one frame only) got
    through, their two bright neighbours lying along the track. A star lifts all its neighbours, a track at most
    the two along its line: with ``other`` (the night's other frame, aligned) a spike whose third-brightest
    neighbour is under CR_TRACK_STRONG of it and that the other frame does not show (under 3 sigma) is a track too; a
    real star is in both frames. With one frame the strict rule above stands alone."""
    from scipy.ndimage import maximum_filter, median_filter
    a = np.nan_to_num(np.asarray(img, np.float32))
    bg = median_filter(a, size=7)
    d = a - bg
    s = 1.4826 * float(np.median(np.abs(d[::4, ::4]))) + 1e-6
    peaks = (d > CR_SIGMA * s) & (d == maximum_filter(d, size=3))
    out, where = np.asarray(img, np.float32).copy(), []
    H, W = a.shape
    od = os_ = None
    if other is not None:
        o = np.nan_to_num(np.asarray(other, np.float32))
        od = o - median_filter(o, size=7)
        os_ = 1.4826 * float(np.median(np.abs(od[::4, ::4]))) + 1e-6
    for y, x in zip(*np.nonzero(peaks)):
        if not (2 <= y < H - 2 and 2 <= x < W - 2):
            continue
        nb = np.sort(np.delete(d[y - 1:y + 2, x - 1:x + 2].ravel(), 4))
        # at 4.5"/px many real stars are one pixel wide in a single frame (one night: 70 of
        # 118 "spikes" were reference-night stars), so shape alone never decides. With the night's other frame: a
        # spike it does not show at all (a real star is in both) and not wider than a fat track. With one frame only:
        # an extreme spike with essentially no light beside it (the one-frame blocks: 142-311 sigma, neighbours ~0)
        if od is not None:
            hit = (float(od[y - 2:y + 3, x - 2:x + 3].max()) < 3 * os_ and nb[-3] < CR_TRACK_STRONG * d[y, x])
        else:
            hit = d[y, x] >= CR_LONE_SIGMA * s and nb[-2] < CR_LONE_SHARP * d[y, x]
        if hit:
            box = (slice(y - 1, y + 2), slice(x - 1, x + 2))
            out[box] = np.where(d[box] > 3 * s, bg[box], out[box])
            where.append((int(x), int(y)))
    return out, where


def stack_parts(frames: list[Path]) -> dict | None:
    """The night stacked on its first good frame, with what the search needs as well: {"full", "h1", "h2" (the
    first and second half of the frames kept: a mover shifts between them, a cosmic ray is in one only), "cover"
    (the share of kept frames covering each pixel), "used" (the frames kept), "transparency" ({frame name: share
    of the night's clear-sky light})}. Frames that cannot be aligned (cloud, a different field) and frames under
    CLOUD_KEEP of the night's clear-sky light are left out, and so are not counted in the night's time (a
    night's first hour can be clouded, frames down to 1 % of the light)."""
    from .packed import fits as _f  # frames kept compressed too
    ref, refstars, aligned, used, exps = None, None, [], [], []
    for p in frames:
        try:
            lum = luminance(p)
            e = float(_f.getheader(p).get("EXPTIME") or 1.0)
        except Exception:  # noqa: BLE001
            continue
        st = stars(lum)
        if ref is None:
            if len(st) < 20:
                continue
            ref, refstars = lum, st
            aligned.append(lum); used.append(p); exps.append(e)
            continue
        M = match(st, refstars)
        if M is None:
            continue
        aligned.append(warp(lum, M, ref.shape)); used.append(p); exps.append(e)
    if ref is None:
        return None
    tr = transparency(aligned, exps) if len(aligned) >= 3 else np.ones(len(aligned))
    keep = [i for i in range(len(aligned)) if not np.isfinite(tr[i]) or tr[i] >= CLOUD_KEEP]
    if not keep:
        keep = list(range(len(aligned)))
    info = {used[i].name: (round(float(tr[i]), 3) if np.isfinite(tr[i]) else None) for i in range(len(used))}
    cleaned: dict[str, list] = {}
    if CR_CLEAN and len(keep) < CR_MIN_FRAMES:
        orig = {i: aligned[i] for i in keep}
        for i in keep:
            other = next((orig[j] for j in keep if j != i), None)   # two frames: each is the other's witness
            aligned[i], where = clean_cosmics(orig[i], other)
            if where:
                cleaned[used[i].name] = where
    A = np.array([aligned[i] for i in keep], np.float32)
    half = max(1, len(A) // 2)
    comb = clipped_mean
    if WEIGHTED and len(A) >= 3:
        t = np.array([tr[i] if np.isfinite(tr[i]) and tr[i] > 0 else 1.0 for i in keep]) * np.array([exps[i] for i in keep])
        t = t / np.median(t)
        sig = np.array([1.4826 * float(np.nanmedian(np.abs(a[::5, ::5] - np.nanmedian(a[::5, ::5])))) + 1e-6 for a in A])
        fw = np.array([frame_fwhm(np.nan_to_num(a)) for a in A])
        fw = np.where(np.isfinite(fw), fw, np.nanmedian(fw) if np.isfinite(fw).any() else 3.0)
        w = (t / (sig * fw)) ** 2
        w = w / w.mean()
        A = A / t[:, None, None]              # every frame on one scale (the night's typical light)
        full = weighted_clipped_mean(A, w)
        h1 = weighted_clipped_mean(A[:half], w[:half]) if len(A) > 1 else None
        h2 = weighted_clipped_mean(A[half:], w[half:]) if len(A) > 1 else None
        return {"full": full, "h1": h1, "h2": h2, "cover": np.isfinite(A).mean(axis=0).astype(np.float32),
                "used": [used[i] for i in keep], "transparency": info, "cleaned": cleaned}
    return {"full": comb(A), "h1": comb(A[:half]) if len(A) > 1 else None,
            "h2": comb(A[half:]) if len(A) > 1 else None, "cover": np.isfinite(A).mean(axis=0).astype(np.float32),
            "used": [used[i] for i in keep], "transparency": info, "cleaned": cleaned}


def stack_night(frames: list[Path]) -> tuple[np.ndarray, list[Path], dict] | None:
    """(clipped-mean stack on the first good frame, the frames actually used, {frame name: transparency})."""
    r = stack_parts(frames)
    return None if r is None else (r["full"], r["used"], r["transparency"])


class SkyMap:
    """Pixel <-> sky for top-down arrays from a FITS WCS of the same image. FITS counts rows from the bottom, the
    arrays from the top; without this flip every position is mirrored (checks.solve_ok catches it)."""

    def __init__(self, wcs, height: int, flip: bool = True):
        self.w, self.h, self.flip = wcs, height, flip

    def to_sky(self, x: float, y: float) -> tuple[float, float]:
        s = self.w.pixel_to_world(x, self.h - 1 - y if self.flip else y)
        return float(s.ra.deg), float(s.dec.deg)

    def to_pixel(self, ra: float, dec: float) -> tuple[float, float]:
        x, y = self.w.world_to_pixel_values(ra, dec)
        return float(x), float(self.h - 1 - y if self.flip else y)

    def scale_arcsec(self) -> float:
        from astropy.wcs.utils import proj_plane_pixel_scales
        return float(proj_plane_pixel_scales(self.w.celestial)[0] * 3600)
