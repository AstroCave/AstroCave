"""Same-night mover completeness, measured by planting fake asteroids in the night's own frames.

inject.py plants still fake stars in a night's stacks; a mover has to move, so here the fakes go into every single
frame, each at the place its motion puts it at that frame's mid time, and the frames are then stacked and searched
for movers exactly as the same-night search does. The fakes are:

  * shaped like the night's stars: an empirical PSF, the median of bright unsaturated isolated stars of the night's
    first frame, normalised so that the search's own aperture (search.aperture, r = 5) reads 1;
  * as bright as a magnitude says through the night's zero point (search.zero_point: Gaia G of one unit of aperture
    light in a stack, which is on one frame's scale);
  * moving at a chosen rate (deg/day) and position angle, on random empty sky (no star in the stack within a few
    pixels of any place on the track, away from the known asteroids, SPACING px from each other);
  * fixed by a seed.

A fake is found when the search returns a mover whose positions lie on the fake's track (MATCH_PX) at its looks'
times. recall() bins the found share by magnitude and by rate; limits() reads the 50 % and 90 % magnitudes.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from . import align

SPACING = 60          # px between fakes (start and end)
MATCH_PX = 3.0        # a mover's position within this of the fake's track at that time
PSF_R = 8
MAG_BIN = 0.25


# ------------------------------------------------------------------------------------------------ frames and stacks
def frame_matrices(lums: list[np.ndarray], n_stars: int = 200) -> list[np.ndarray | None]:
    """Each frame's similarity transform onto the first frame's grid (align.match), None when it cannot be matched."""
    ref = align.stars(lums[0], n_stars)
    out = [np.eye(2, 3)]
    for a in lums[1:]:
        out.append(align.match(align.stars(a, n_stars), ref))
    return out


def _compose(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A after B (2x3 affines)."""
    A3, B3 = np.vstack([A, [0, 0, 1]]), np.vstack([B, [0, 0, 1]])
    return (A3 @ B3)[:2]


def stack_cached(lums: list[np.ndarray], M0: list[np.ndarray], idx: list[int]) -> dict:
    """The frames ``idx`` stacked on the first of them as align.stack_parts does (clipped mean; halves = first
    len//2 frames and the rest; cover), with the transforms already measured (``M0``: frame -> frame 0)."""
    import cv2
    g = idx[0]
    to_g = cv2.invertAffineTransform(np.asarray(M0[g], np.float64))
    shape = lums[g].shape
    A = []
    for i in idx:
        M = _compose(to_g, M0[i])
        A.append(lums[i] if i == g else align.warp(lums[i], M, shape))
    A = np.array(A, np.float32)
    half = max(1, len(A) // 2)
    return {"full": align.clipped_mean(A), "h1": align.clipped_mean(A[:half]) if len(A) > 1 else None,
            "h2": align.clipped_mean(A[half:]) if len(A) > 1 else None,
            "cover": np.isfinite(A).mean(axis=0).astype(np.float32), "used": list(idx), "M_to_frame0": M0[g]}


# ------------------------------------------------------------------------------------------------ the fakes
def empirical_psf(img: np.ndarray, fwhm: float, n: int = 60, r: int = PSF_R) -> np.ndarray:
    """Median of bright, unsaturated, isolated stars' stamps (background-free, centred by sub-pixel shift),
    normalised to search.aperture(r=5) = 1."""
    from .search import aperture
    bg = np.nan_to_num(img - align.background(img))
    st = align.stars(bg, 600)
    top = 0.5 * float(np.nanmax(bg))
    h, w = bg.shape
    stamps = []
    for x, y, pk in st:
        if pk > top or not (3 * r < x < w - 3 * r and 3 * r < y < h - 3 * r):
            continue
        others = np.hypot(st[:, 0] - x, st[:, 1] - y)
        if np.sum(others < 4 * r) > 1:
            continue
        xi, yi = int(round(x)), int(round(y))
        p = bg[yi - r:yi + r + 1, xi - r:xi + r + 1].astype(np.float64)
        p = ndimage.shift(p, (yi - y, xi - x), order=3, mode="nearest")
        s = p[r - 5:r + 6, r - 5:r + 6].sum()
        if s <= 0:
            continue
        stamps.append(p / s)
        if len(stamps) >= n:
            break
    if len(stamps) < 5:     # too few: a Gaussian of the night's width
        s_ = max(fwhm, 1.0) / 2.3548
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        psf = np.exp(-(xx ** 2 + yy ** 2) / (2 * s_ * s_))
    else:
        psf = np.median(stamps, axis=0)
        psf = psf - np.median(np.concatenate([psf[0], psf[-1], psf[:, 0], psf[:, -1]]))
    pad = np.zeros((2 * r + 9 + 2 * 4, 2 * r + 9 + 2 * 4))
    c = pad.shape[0] // 2
    pad[c - r:c + r + 1, c - r:c + r + 1] = psf
    norm = aperture(pad, np.array([[c, c]], float), 5)[0]
    return psf / norm if norm > 0 else psf / psf.sum()


def add_psf(img: np.ndarray, x: float, y: float, flux: float, psf: np.ndarray) -> None:
    """Add ``flux`` x psf centred at (x, y), sub-pixel by shifting the stamp (in place)."""
    r = psf.shape[0] // 2
    xi, yi = int(round(x)), int(round(y))
    p = ndimage.shift(psf, (y - yi, x - xi), order=3, mode="constant")
    h, w = img.shape
    if r <= xi < w - r and r <= yi < h - r:
        img[yi - r:yi + r + 1, xi - r:xi + r + 1] += (flux * p).astype(img.dtype)


def plan(n: int, shape: tuple, stack: np.ndarray, mask: np.ndarray, t0: float, t1: float, scale_arcsec: float,
         mags: tuple = (15.5, 19.0), rates: tuple = (0.1, 1.0), avoid: np.ndarray | None = None,
         seed: int = 7) -> list[dict]:
    """``n`` fakes on empty sky of ``stack`` (look 0's grid = frame 0's), inside ``mask``: {x0, y0 (at t0), vx, vy
    (px/day), mag, rate_deg_day, pa_img_deg}. Magnitudes uniform in ``mags``, rates uniform in ``rates``, directions
    uniform; their tracks from t0 to t1 on empty sky (nothing over 5 sigma within 3 px), SPACING px apart and from
    ``avoid`` (rows x, y: e.g. the known asteroids)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    sub = np.nan_to_num(stack - align.background(np.nan_to_num(stack)))
    noise = 1.4826 * float(np.median(np.abs(sub[::9, ::9] - np.median(sub[::9, ::9])))) + 1e-6
    busy = ndimage.maximum_filter(np.abs(sub) > 5 * noise, size=7)
    out, placed = [], []
    tries = 0
    while len(out) < n and tries < 400 * n:
        tries += 1
        rate = float(rng.uniform(*rates))
        ang = float(rng.uniform(0, 360))
        v = rate * 3600.0 / scale_arcsec      # px/day
        vx, vy = v * math.cos(math.radians(ang)), v * math.sin(math.radians(ang))
        x0, y0 = float(rng.uniform(40, w - 40)), float(rng.uniform(40, h - 40))
        pts = [(x0 + vx * s * (t1 - t0), y0 + vy * s * (t1 - t0)) for s in np.linspace(0, 1, 7)]
        if any(not (40 <= px < w - 40 and 40 <= py < h - 40) for px, py in pts):
            continue
        if any(not mask[int(py), int(px)] or busy[int(py), int(px)] for px, py in pts):
            continue
        P = np.array([pts[0], pts[-1]])
        if placed and np.min(np.hypot(*(np.array(placed)[:, None, :] - P[None, :, :]).transpose(2, 0, 1))) < SPACING:
            continue
        if avoid is not None and len(avoid) and np.min(np.hypot(avoid[:, None, 0] - P[None, :, 0],
                                                                avoid[:, None, 1] - P[None, :, 1])) < SPACING:
            continue
        placed.extend(P.tolist())
        out.append({"x0": x0, "y0": y0, "vx": vx, "vy": vy, "t0": t0, "mag": float(rng.uniform(*mags)),
                    "rate_deg_day": round(rate, 4), "pa_img_deg": round(ang, 1)})
    return out


def plant(lums: list[np.ndarray], jds: list[float], M0: list[np.ndarray], fakes: list[dict], psf: np.ndarray,
          zp: float) -> list[np.ndarray]:
    """Copies of the frames with every fake added where its motion puts it at each frame's mid time (frame 0's grid
    taken to each frame's own through the inverse of ``M0``)."""
    import cv2
    out = []
    for a, jd, M in zip(lums, jds, M0):
        b = np.array(a, np.float32, copy=True)
        inv = cv2.invertAffineTransform(np.asarray(M, np.float64))
        for f in fakes:
            x, y = f["x0"] + f["vx"] * (jd - f["t0"]), f["y0"] + f["vy"] * (jd - f["t0"])
            fx, fy = align.apply(inv, (x, y))
            add_psf(b, float(fx), float(fy), 10 ** (-0.4 * (f["mag"] - zp)), psf)
        out.append(b)
    return out


def found(fakes: list[dict], movers: list[dict], match_px: float = MATCH_PX, slack_days: float = 0.0) -> list[int | None]:
    """For each fake, the index of the mover on its track (every position of the mover within ``match_px`` of where
    the fake was at that position's time, plus its motion over ``slack_days``: a fast fake trailed through a long look
    with a gap in it centroids off the look's mean time), or None. Movers' positions on frame 0's grid: a track's
    ``positions`` or a pair's x1/y1 at jd1 and x2/y2 at jd2."""
    out = []
    for f in fakes:
        hit = None
        tol = match_px + math.hypot(f["vx"], f["vy"]) * slack_days
        for i, m in enumerate(movers):
            P = m.get("positions") or [{"x": m["x1"], "y": m["y1"], "jd": m["jd1"]}, {"x": m["x2"], "y": m["y2"], "jd": m["jd2"]}]
            ok = all(math.hypot(p["x"] - (f["x0"] + f["vx"] * (p["jd"] - f["t0"])),
                                p["y"] - (f["y0"] + f["vy"] * (p["jd"] - f["t0"]))) <= tol for p in P)
            if ok:
                hit = i
                break
        out.append(hit)
    return out


# ------------------------------------------------------------------------------------------------ the numbers
def recall(rows: list[dict], key: str, edges: list[float]) -> list[dict]:
    """rows: {key, found (bool)}; the found share in each [edges[i], edges[i+1]) bin."""
    out = []
    for lo, hi in zip(edges, edges[1:]):
        r = [x for x in rows if lo <= x[key] < hi]
        out.append({"lo": round(lo, 3), "hi": round(hi, 3), "n": len(r), "found": sum(bool(x["found"]) for x in r),
                    "frac": round(sum(bool(x["found"]) for x in r) / len(r), 3) if r else None})
    return out


def limits(bins: list[dict], levels=(0.5, 0.9)) -> dict:
    """The magnitudes where the found share (by magnitude bins, brightest first) last falls through each level,
    interpolated between bin centres: {"50": mag, "90": mag} (None when never reached)."""
    pts = [((b["lo"] + b["hi"]) / 2, b["frac"]) for b in bins if b["frac"] is not None]
    out = {}
    for lev in levels:
        m = None
        for (m0, f0), (m1, f1) in zip(pts, pts[1:]):
            if f0 >= lev > f1:
                m = m0 + (f0 - lev) / max(f0 - f1, 1e-9) * (m1 - m0)
        if m is None and pts and all(f >= lev for _, f in pts):
            m = pts[-1][0]
        out[str(int(lev * 100))] = round(m, 2) if m is not None else None
    return out
