"""Where the sky ends in one frame: a tree or roof edge from where the stars are, not how many there are.

A frame's star count alone cannot tell an obstruction from haze, moonlight, thin cloud or a sparse part of
the sky: all of them show fewer stars (a Skyline Scan on a hazy night once put the horizon above sky that
imaged well). What tells them apart is *where* the stars are missing:

* haze, moonlight or a sparse field thin the stars out evenly across the frame;
* a tree, a roof or a wall leaves a region with no stars at all, cut off by an edge, and stars beyond it.

So each frame is its own reference: its star density is measured in a grid of cells, and every straight
split of the frame (every direction, every position) is tested for "no stars on one side, the frame's own
density on the other" against "the same density everywhere" (a Poisson likelihood ratio). An empty region
too large to be chance at that density is an obstruction, and the split line is its edge: its distance from
the frame centre, times the pixel scale, places the edge in altitude to a fraction of a degree, anywhere in
the frame. The side with the stars is the sky (so the camera's rotation does not need to be known).

The **silhouette** is a second, independent signal: against a sky lit by twilight, the Moon or skyglow, trees
and roofs are darker. The frame's background (block medians, which ignore stars) is fitted with a smooth sky
(a plane plus vignetting) with and without a straight step; a step much better than the smooth sky alone,
dark on one side, with a clean, even sky on the other, is an edge. It works when there are too few stars to
judge (twilight, a bright Moon) and confirms or places the star edge. The stars arbitrate: a "dark" side that
still shows stars at the sky's density is not an obstruction (a gradient or thin cloud). ``judge`` combines
both.

**By day** (``judge_day``) there are no stars: the silhouette alone finds the edge, against a bright sky and
dark trees, its best case. A frame without an edge is sky when it is about as bright as open sky was (per
second of exposure), else it is all obstruction.
"""

from __future__ import annotations

import math

import numpy as np

GRID = 16  # cells across the longer side
MIN_LLR = 12.0  # likelihood ratio (natural log) an empty region must reach: chance odds below ~1e-5
MIN_MISSING = 6.0  # the empty region must be where at least this many stars were expected
EMPTY_RATIO = 0.2  # "empty": at most this fraction of the density on the starry side
ANGLE_STEP = 10  # degrees between tested edge directions
SIL_GRID = 32  # background blocks across the longer side (silhouette)
SIL_MIN_SCORE = 150.0  # how much better a step fits than a smooth sky, in squared noise units (~12 sigma)
SIL_MIN_CONTRAST = 0.02  # the dark side at least this share darker than the sky's background
SIL_MAX_TEXTURE = 0.25  # the sky side's own spread at most this share of the step (canopy gaps are not sky)
SIL_MIN_SKY_STARS = 2  # stars a silhouette's sky side shows at night ...
SIL_STARLESS_CONTRAST = 0.15  # ... or, without them, at least this contrast (twilight, before the stars)


def find_edge(xs: np.ndarray | list, ys: np.ndarray | list, width: int, height: int, min_stars: int = 12) -> dict:
    """What a frame shows: {"kind": "clear" | "edge" | "dark", "stars", ...}.

    * "dark": too few stars to tell (behind trees, or under cloud: the scan looks again, longer);
    * "clear": stars across the frame (evenly thinned by haze still counts as clear);
    * "edge": an empty region with an edge. ``offset_px`` is the edge's distance from the frame centre
      towards the stars (the sky): negative when the edge is below the centre. ``up_deg`` is that direction
      in the image (0 = +x, 90 = +y), ``llr`` the evidence and ``empty_frac`` the share of the frame behind it.
    """
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    n = len(xs)
    if n < min_stars:
        return {"kind": "dark", "stars": n}
    cell = max(width, height) / GRID
    gx, gy = max(2, round(width / cell)), max(2, round(height / cell))
    counts, _, _ = np.histogram2d(np.clip(ys, 0, height - 1e-6), np.clip(xs, 0, width - 1e-6), bins=[gy, gx],
                                  range=[[0, height], [0, width]])
    counts = counts.ravel()
    cy, cx = np.mgrid[0:gy, 0:gx]
    px = ((cx + 0.5) * width / gx).ravel()
    py = ((cy + 0.5) * height / gy).ravel()
    lam = n / counts.size  # stars per cell over the whole frame
    best: dict | None = None
    for deg in range(0, 360, ANGLE_STEP):
        ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        proj = px * ux + py * uy
        order = np.argsort(proj, kind="stable")
        c = np.cumsum(counts[order])
        k = np.arange(1, counts.size + 1)
        nb, ab = c[:-1], k[:-1]  # the low side (behind the edge)
        na, aa = n - nb, counts.size - ab  # the high side (the sky)
        ok = (ab >= 0.08 * counts.size) & (aa >= 0.08 * counts.size) & (na > 0)
        ok &= nb / ab <= EMPTY_RATIO * na / np.maximum(aa, 1)
        ok &= ab * lam >= MIN_MISSING
        if not ok.any():
            continue
        llr = _xlogx(nb, ab * lam) + _xlogx(na, aa * lam)
        llr = np.where(ok, llr, -np.inf)
        i = int(np.argmax(llr))
        if best is None or llr[i] > best["llr"]:
            p = proj[order]
            best = {"llr": float(llr[i]), "deg": deg, "edge": float((p[i] + p[i + 1]) / 2),
                    "centre": width / 2 * ux + height / 2 * uy, "empty_frac": float(ab[i] / counts.size)}
    if best is None or best["llr"] < MIN_LLR:
        return {"kind": "clear", "stars": n}
    edge = _refine(xs, ys, width, height, best["deg"], best["edge"], cell)
    return {"kind": "edge", "stars": n, "offset_px": round(edge - best["centre"], 1),
            "up_deg": best["deg"], "llr": round(best["llr"], 1), "empty_frac": round(best["empty_frac"], 2)}


def judge(xs: np.ndarray | list, ys: np.ndarray | list, width: int, height: int, blocks: np.ndarray | None = None,
          min_stars: int = 12) -> dict:
    """Stars and silhouette together: the ``find_edge`` result, with ``source`` "stars", "silhouette" or "both"."""
    st = find_edge(xs, ys, width, height, min_stars)
    sil = find_silhouette(blocks, width, height) if blocks is not None else None
    if sil is not None:
        xs_a, ys_a = np.asarray(xs, float), np.asarray(ys, float)
        ux, uy = math.cos(math.radians(sil["up_deg"])), math.sin(math.radians(sil["up_deg"]))
        p = (xs_a - width / 2) * ux + (ys_a - height / 2) * uy - sil["offset_px"]
        n_sky, n_dark = int((p > 0).sum()), int((p <= 0).sum())
        f = sil["dark_frac"]
        if n_sky + n_dark >= 3 and n_dark / max(f, 1e-3) > 0.5 * n_sky / max(1 - f, 1e-3):
            sil = None  # stars show through the "dark" side at the sky's density: a gradient or thin cloud
        elif n_sky < SIL_MIN_SKY_STARS and sil["contrast"] < SIL_STARLESS_CONTRAST:
            # a starless night frame's faint gradient (contrast 0.09) can read as a
            # treeline at 4.6 deg under trees ~40 deg high. A sky side with no stars counts only when it is clearly
            # brighter than the trees (twilight: 0.3)
            sil = None
    if st["kind"] == "edge":
        both = sil is not None and abs((sil["up_deg"] - st["up_deg"] + 180) % 360 - 180) <= 30
        out = {**st, "source": "both" if both else "stars"}
        if both:
            out["sil_offset_px"] = sil["offset_px"]
        return out
    if sil is not None:
        return {"kind": "edge", "stars": st["stars"], "offset_px": sil["offset_px"], "up_deg": sil["up_deg"],
                "llr": None, "empty_frac": round(sil["dark_frac"], 2), "source": "silhouette",
                "contrast": sil["contrast"]}
    return {**st, "source": "stars"}


DAY_CLEAR_RATIO = 0.25  # daylight: sky is at least this bright (per second) vs. metered open sky (dusk: north ~0.35)
# with the Sun well up, metered high on open sky: low sky is as bright or brighter. With the Sun 20 deg up,
# metered at alt 76, a uniform out-of-focus obstruction at 0.31 passed the dusk ratio and put the horizon at 0
DAY_CLEAR_RATIO_SUNNY = 0.65
DAY_SMOOTH = 0.05  # daylight: open sky departs at most this much from a smooth sky (measured: open 0.002-0.013,
                   # through bare branches 0.27-0.61)
DAY_SKY_SIDE_SMOOTH = 0.12  # daylight: an edge's sky side at most this rough (edges seen: 0.003-0.11)


def roughness(blocks: np.ndarray, mask: np.ndarray | None = None) -> float | None:
    """How far a frame's background departs from a smooth sky (a plane plus vignetting), as a share of its level
    (the 90th percentile of the residuals): ~0.01 for open sky, several tenths through branches."""
    b = np.asarray(blocks, float)
    gy, gx = b.shape
    yy, xx = np.mgrid[0:gy, 0:gx]
    m = np.ones_like(b, bool) if mask is None else mask
    x, y, v = xx[m] / gx - 0.5, yy[m] / gy - 0.5, b[m]
    if v.size < 12:
        return None
    a = np.c_[np.ones_like(x), x, y, x * x, y * y, x * y]
    coef, *_ = np.linalg.lstsq(a, v, rcond=None)
    return float(np.percentile(np.abs(v - a @ coef), 90)) / max(float(np.median(v)), 1e-9)


def judge_day(blocks: np.ndarray, width: int, height: int, per_s: float, sky_level: float | None,
              fine: np.ndarray | None = None, clear_ratio: float = DAY_CLEAR_RATIO) -> dict:
    """A daylight frame: no stars, so the silhouette alone. ``per_s`` turns a block's value into its level per
    second of exposure; ``sky_level`` is open sky's (None: not metered yet); ``fine`` is a finer grid of blocks
    for judging smoothness (default ``blocks``).

    Open sky is bright *and smooth*: frames through bare winter branches can be bright enough to pass
    for sky and put the horizon at 0 deg under a tree. An edge counts only when its sky side is as bright as open
    sky (frames black on both sides, deep shade or a wall, gave "edges" from faint gradients) and smooth. A frame
    with neither is an obstruction."""
    b = np.asarray(blocks, float)
    f = np.asarray(fine if fine is not None else blocks, float)
    level = float(np.median(b)) * per_s
    sil = find_silhouette(b, width, height)
    if sil is not None and sky_level:
        ux, uy = math.cos(math.radians(sil["up_deg"])), math.sin(math.radians(sil["up_deg"]))

        def sky_mask(g: np.ndarray) -> np.ndarray:
            gy, gx = g.shape
            cy, cx = np.mgrid[0:gy, 0:gx]
            xs, ys = (cx + 0.5) * width / gx - width / 2, (cy + 0.5) * height / gy - height / 2
            return (xs * ux + ys * uy - sil["offset_px"]) > 0
        side = b[sky_mask(b)]
        rough = roughness(f, sky_mask(f))
        if not side.size or float(np.median(side)) * per_s < clear_ratio * sky_level \
                or (rough is not None and rough > DAY_SKY_SIDE_SMOOTH):
            sil = None   # no open sky in this frame: shade, a wall, or branches against the sky
    if sil is not None:
        return {"kind": "edge", "stars": 0, "offset_px": sil["offset_px"], "up_deg": sil["up_deg"], "llr": None,
                "empty_frac": round(sil["dark_frac"], 2), "source": "silhouette", "contrast": sil["contrast"]}
    rough = roughness(f)
    clear = (sky_level is None or level >= clear_ratio * sky_level) and (rough is None or rough <= DAY_SMOOTH)
    return {"kind": "clear" if clear else "dark", "stars": 0, "source": "daylight",
            "sky_ratio": round(level / sky_level, 2) if sky_level else None,
            "roughness": round(rough, 3) if rough is not None else None}


def block_medians(img: np.ndarray, cells: int = SIL_GRID) -> np.ndarray:
    """The frame's background in blocks (``cells`` across the longer side): medians, so stars do not count."""
    h, w = img.shape
    c = max(h, w) / cells
    gx, gy = max(2, round(w / c)), max(2, round(h / c))
    bh, bw = h // gy, w // gx
    step = max(1, min(bh, bw) // 16)  # a sample of each block is plenty for its median
    a = np.asarray(img[:gy * bh, :gx * bw], dtype=np.float32).reshape(gy, bh, gx, bw)[:, ::step, :, ::step]
    return np.median(a, axis=(1, 3))


def find_silhouette(blocks: np.ndarray, width: int, height: int) -> dict | None:
    """A straight dark-against-bright edge in the frame's background, or None.

    {"offset_px", "up_deg", "score", "contrast" (share darker), "dark_frac"}: as ``find_edge``'s edge, the
    offset is from the frame centre towards the brighter side (the sky)."""
    b = np.asarray(blocks, float)
    gy, gx = b.shape
    vals = b.ravel()
    cy, cx = np.mgrid[0:gy, 0:gx]
    px = ((cx + 0.5) * width / gx).ravel()
    py = ((cy + 0.5) * height / gy).ravel()
    x, y = (px / width - 0.5) * 2, (py / height - 0.5) * 2
    q, _ = np.linalg.qr(np.column_stack([np.ones_like(x), x, y, x * x + y * y]))  # smooth sky: plane + vignetting
    r = vals - q @ (q.T @ vals)
    d = np.concatenate([np.diff(b, axis=0).ravel(), np.diff(b, axis=1).ravel()])
    sigma = max(1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2), 1e-6)  # cell-to-cell noise
    n = vals.size
    best: dict | None = None
    for deg in range(0, 360, ANGLE_STEP):
        ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        proj = px * ux + py * uy
        order = np.argsort(proj, kind="stable")
        cr = np.cumsum(r[order])[:-1]
        cq = np.cumsum(q[order], axis=0)[:-1]
        k = np.arange(1, n)
        denom = k - (cq ** 2).sum(axis=1)  # the low side's indicator, less what the smooth sky explains
        ok = (denom > 1e-6) & (k >= 0.08 * n) & (n - k >= 0.08 * n)
        safe = np.where(ok, denom, 1.0)
        step = np.where(ok, cr / safe, 0.0)  # the low side's level against the rest
        score = np.where(ok & (step < 0), cr ** 2 / safe / sigma ** 2, -np.inf)
        i = int(np.argmax(score))
        if np.isfinite(score[i]) and (best is None or score[i] > best["score"]):
            p = proj[order]
            best = {"score": float(score[i]), "deg": deg, "i": i, "step": float(step[i]), "order": order,
                    "edge": float((p[i] + p[i + 1]) / 2), "centre": width / 2 * ux + height / 2 * uy}
    if best is None or best["score"] < SIL_MIN_SCORE:
        return None
    low = np.zeros(n, bool)
    low[best["order"][: best["i"] + 1]] = True
    sky_level, dark_level = float(np.median(vals[~low])), float(np.median(vals[low]))
    contrast = (sky_level - dark_level) / max(abs(sky_level), 1e-6)
    z = low.astype(float)
    resid = r - best["step"] * (z - q @ (q.T @ z))
    texture = 1.4826 * float(np.median(np.abs(resid[~low] - np.median(resid[~low]))))
    if contrast < SIL_MIN_CONTRAST or texture > SIL_MAX_TEXTURE * abs(best["step"]):
        return None
    return {"offset_px": round(best["edge"] - best["centre"], 1), "up_deg": best["deg"],
            "score": round(best["score"], 1), "contrast": round(contrast, 3), "dark_frac": float(low.mean()),
            "texture": round(texture / abs(best["step"]), 3)}


def _refine(xs: np.ndarray, ys: np.ndarray, width: int, height: int, deg: int, coarse: float, cell: float) -> float:
    """The edge from the stars themselves, finer than the grid: the first star on the sky side lies on average
    one star spacing (along the normal) beyond it; the coarse edge, on cell boundaries, can be most of a cell off."""
    ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    p = np.sort(xs * ux + ys * uy)
    corners = [0.0, width * ux, height * uy, width * ux + height * uy]
    top = max(corners)
    sky = p[p > coarse]
    if len(sky) < 3 or top <= coarse:
        return coarse
    spacing = (top - coarse) / len(sky)  # mean distance between successive stars along the normal
    near = p[p > coarse - cell]
    if not len(near):
        return coarse
    first = near[0]
    if len(near) > 1 and near[1] - near[0] > 3 * spacing:  # a stray (a hot pixel, a gap in the trees): skip it
        first = near[1]
    return float(max(coarse - cell, min(coarse + cell, first - spacing)))


def _xlogx(obs: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """obs * ln(obs / expected) (0 where obs is 0): one side's share of the Poisson likelihood ratio."""
    obs = np.asarray(obs, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(obs > 0, obs * np.log(obs / np.maximum(expected, 1e-12)), 0.0)
