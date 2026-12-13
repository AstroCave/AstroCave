"""Find stars and measure their half-flux radius (HFR), numpy only (no scipy on the Pi).

Stars are local maxima above ``median + sigma * noise`` (noise from the median absolute deviation),
kept apart by ``radius`` (brightest first). For each star, against the median of a ring at ``radius``
as local background:

* the light is background-subtracted **without clipping** the noise at zero (clipped noise looks like
  light spread over the whole box and made faint stars all read the same, about 2/3 of ``radius``);
* the centre is the light-weighted centroid (not the brightest pixel, which is off-centre on small,
  undersampled stars);
* the aperture shrinks to about three HFRs around the star (twice), so the box's own noise and
  neighbours do not dominate small stars;
* stars whose peak is below ``min_snr`` times the local noise are skipped (too faint to measure).

``HFR = sum(r * I) / sum(I)`` (the light-weighted mean radius, as focusing tools use). Saturated
stars, stars on the edge and hot pixels (no light in the neighbouring pixels) are skipped. The
frame's HFR is the median over the brightest ``max_stars``.
"""

from __future__ import annotations

import numpy as np


def measure(img: np.ndarray, full: float = 65535.0, sigma: float = 5.0, radius: int = 8,
            max_stars: int = 200, min_snr: float = 8.0) -> dict:
    """{"stars": count, "hfr": median HFR in pixels of ``img`` (None without stars)}."""
    found = detect(img, full, sigma, radius, max_stars, min_snr)
    hfrs = [f[2] for f in found]
    return {"stars": len(hfrs), "hfr": round(float(np.median(hfrs)), 3) if hfrs else None}


def sky_noise(sample: np.ndarray, bg: float) -> float:
    """The sky's noise (one sigma): the median absolute deviation, unless the camera's values are coarser than it.

    In a Skyline Scan, an ASI120MM-S guide camera (12-bit, stored in steps of 16) at gain 0 on a dark sky
    read exactly 32 in over half its pixels, so the deviation was 0, the noise fell back to 1 count, and every
    one-step flicker passed as a star (1015 "stars" where ~70 were real, 421 behind solid trees). Then the noise is
    the spread of the sky with the stars clipped out (3 sigma, a few rounds), and never under half a value step.
    """
    mad = float(np.median(np.abs(sample - bg))) * 1.4826
    vals = np.unique(sample[:400, :400])
    whole = vals.size > 1 and np.all(vals == np.round(vals))
    step = int(np.gcd.reduce(np.diff(vals).astype(np.int64))) if whole else 1
    if mad >= max(step, 1):
        return mad
    x = sample.astype(np.float64).ravel()
    s = float(x.std())
    for _ in range(5):
        keep = np.abs(x - bg) <= 3.0 * s
        if not keep.any():
            break
        s_new = float(x[keep].std())
        if abs(s_new - s) < 1e-9:
            break
        s = s_new
    return max(s, 0.5 * step, 1e-6)


def detect(img: np.ndarray, full: float = 65535.0, sigma: float = 5.0, radius: int = 8,
           max_stars: int = 200, min_snr: float = 8.0, min_core_snr: float = 0.0) -> list[tuple[float, float, float]]:
    """The stars of ``img``, brightest first: (x, y, HFR) in pixels.

    ``min_core_snr`` (0: off): a star's light within 2 px of its peak must be at least this many times the sky
    noise over those pixels. Single bright pixels and clumps of noise pass the peak tests on a coarse, dark,
    camera's frame but carry little light (on test Skyline frames, behind solid trees at most
    8 reached 15, in clear sky 106-125 stars did); the Skyline Scan uses it, focusing does not.
    """
    a = img.astype(np.float32, copy=False)
    h, w = a.shape
    if h < 2 * radius + 3 or w < 2 * radius + 3:
        return []
    step = max(1, int(np.sqrt(a.size / 250_000)))
    sample = a[::step, ::step]
    bg = float(np.median(sample))
    noise = sky_noise(sample, bg)
    thr = bg + sigma * noise
    floor = 0.5 * noise   # a ring of identical values (a coarse ADC on a dark sky) has no spread of its own
    c = a[1:-1, 1:-1]
    peak = c > thr
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                peak &= c >= a[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
    ys, xs = np.nonzero(peak)
    ys, xs = ys + 1, xs + 1
    inside = (ys >= radius) & (ys < h - radius) & (xs >= radius) & (xs < w - radius)
    ys, xs = ys[inside], xs[inside]
    order = np.argsort(a[ys, xs])[::-1][: max_stars * 5]
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    rr = np.hypot(yy, xx).astype(np.float32)
    border = ~(np.hypot(yy, xx) <= radius - 1)
    core_px = rr <= 2.0
    core_need = min_core_snr * noise * float(np.sqrt(core_px.sum()))
    taken = np.zeros((h // radius + 2, w // radius + 2), dtype=bool)  # coarse grid: one star per cell area
    found: list[tuple[float, float, float]] = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        gy, gx = y // radius, x // radius
        if taken[max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2].any():
            continue
        if a[y, x] >= full * 0.95:
            taken[gy, gx] = True
            continue
        box = a[y - radius:y + radius + 1, x - radius:x + radius + 1]
        ring = box[border]
        local = float(np.median(ring))
        rnoise = max(float(np.median(np.abs(ring - local))) * 1.4826, floor)
        if a[y, x] - local < min_snr * max(rnoise, 1e-6):
            continue
        neigh = (a[y - 1, x] + a[y + 1, x] + a[y, x - 1] + a[y, x + 1]) / 4.0
        if neigh - local < 0.2 * (a[y, x] - local):  # a lone hot pixel, not a star
            continue
        d = box - local  # signed: noise averages out instead of adding fake light
        if min_core_snr and float(d[core_px].sum()) < core_need:
            continue
        core = np.clip(np.where(rr <= 2.5, d, 0.0), 0, None)
        if core.sum() <= 0:
            continue
        cy = float((core * yy).sum() / core.sum())
        cx = float((core * xx).sum() / core.sum())
        rc = np.hypot(yy - cy, xx - cx)
        ap, hfr = float(radius), 0.0
        for _ in range(3):
            m = rc <= ap
            flux = float(d[m].sum())
            if flux <= 0:
                hfr = 0.0
                break
            hfr = float((d[m] * rc[m]).sum() / flux)
            ap = min(float(radius), max(3.0, 3.0 * hfr + 1.0))
        if hfr < 0.5:
            continue
        taken[gy, gx] = True
        found.append((x + cx, y + cy, hfr))
        if len(found) >= max_stars:
            break
    return found
