"""Sky brightness from one calibrated frame: stars give the zero point, the sky between them the SQM.

All numpy (the Pi has no scipy). Pixel coordinates are 0-based array (x = column, y = row) of the frame as
read; the plate solution's CD matrix is in FITS pixels, so both row orders are tried and the one whose
catalogue stars land on found stars wins (and the same for the solve's parity when only a rotation is known).
"""
from __future__ import annotations

import math

import numpy as np

BORTLE_LIMITS = ((21.99, 1), (21.89, 2), (21.69, 3), (20.49, 4), (19.50, 5), (18.94, 6), (18.38, 7), (17.80, 8))
BAND_NOTE = "calibrated on Gaia BP; a handheld SQM meter reads within about 0.1-0.2"


def sqm_to_bortle(sqm: float) -> int:
    for limit, cls in BORTLE_LIMITS:
        if sqm >= limit:
            return cls
    return 9


def bin2x2(img: np.ndarray) -> np.ndarray:
    """A colour (Bayer) frame as grey: each 2x2 cell summed, so every output pixel holds all four colours."""
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[:h, :w].astype(np.float32)
    return a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]


def sky_level(img: np.ndarray, centre_frac: float = 0.6) -> tuple[float, float]:
    """The sky between the stars (median, after clipping stars and hot pixels) in the middle of the frame (away
    from vignetting), and its noise."""
    h, w = img.shape
    m = (1 - centre_frac) / 2
    a = img[int(h * m):int(h * (1 - m)), int(w * m):int(w * (1 - m))].astype(np.float64).ravel()
    step = max(1, a.size // 400_000)
    a = a[::step]
    med = float(np.median(a))
    sig = float(np.median(np.abs(a - med))) * 1.4826 or float(a.std()) or 1.0
    for _ in range(5):
        keep = np.abs(a - med) < 3 * sig
        med_new = float(np.median(a[keep]))
        sig = float(np.median(np.abs(a[keep] - med_new))) * 1.4826 or sig
        if abs(med_new - med) < 1e-6:
            break
        med = med_new
    return med, sig


def aperture(img: np.ndarray, xy: np.ndarray, r: float, r_in: float, r_out: float) -> np.ndarray:
    """Background-subtracted flux in a circle of radius ``r`` (local background: median of the r_in..r_out ring)."""
    h, w = img.shape
    R = int(math.ceil(r_out)) + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    out = np.full(len(xy), np.nan)
    for i, (x, y) in enumerate(xy):
        ix, iy = int(round(x)), int(round(y))
        if ix - R < 0 or iy - R < 0 or ix + R >= w or iy + R >= h:
            continue
        box = img[iy - R:iy + R + 1, ix - R:ix + R + 1].astype(np.float64)
        d = np.hypot(xx - (x - ix), yy - (y - iy))
        ring = box[(d >= r_in) & (d <= r_out)]
        bg = float(np.median(ring))
        out[i] = float((box[d <= r] - bg).sum())
    return out


def project(cat: np.ndarray, ra0: float, dec0: float, cd: np.ndarray, shape: tuple[int, int], flip_y: bool) -> np.ndarray:
    """Catalogue RA/Dec (deg) to pixel x, y (gnomonic projection about the frame centre)."""
    a, d = np.radians(cat[:, 0]), np.radians(cat[:, 1])
    a0, d0 = math.radians(ra0), math.radians(dec0)
    cosc = np.sin(d) * math.sin(d0) + np.cos(d) * math.cos(d0) * np.cos(a - a0)
    xi = np.degrees(np.cos(d) * np.sin(a - a0) / cosc)
    eta = np.degrees((np.sin(d) * math.cos(d0) - np.cos(d) * math.sin(d0) * np.cos(a - a0)) / cosc)
    inv = np.linalg.inv(cd)
    dx = inv[0, 0] * xi + inv[0, 1] * eta
    dy = inv[1, 0] * xi + inv[1, 1] * eta
    h, w = shape
    x = (w - 1) / 2 + dx
    y = (h - 1) / 2 + (-dy if flip_y else dy)
    return np.stack([x, y], 1)


def cd_options(solution: dict, scale_arcsec: float) -> list[np.ndarray]:
    """CD matrices to try: the solve's own (both row orders are tried by the caller), else rotation with
    both parities."""
    s = scale_arcsec / 3600.0
    if solution.get("cd"):
        c = np.array(solution["cd"], float).reshape(2, 2)
        k = s / math.sqrt(abs(np.linalg.det(c)))  # rescaled to this frame's pixels (a 2x2 grey frame is coarser)
        return [c * k]
    t = math.radians(float(solution.get("rotation_deg") or 0.0))
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return [s * rot @ np.diag([-1.0, 1.0]), s * rot]


def match(px: np.ndarray, found: np.ndarray, tol: float) -> np.ndarray:
    """For each projected catalogue star, the index of the found star within ``tol`` px (nearest; -1 if none)."""
    out = np.full(len(px), -1)
    if len(found) == 0:
        return out
    for i, (x, y) in enumerate(px):
        d = np.hypot(found[:, 0] - x, found[:, 1] - y)
        j = int(np.argmin(d))
        if d[j] <= tol:
            out[i] = j
    return out


def measure_frame(img: np.ndarray, exposure_s: float, solution: dict, catalog, bayer: str | None = None,
                  pedestal: float = 0.0, full: float = 65535.0, detect=None, mag_range=(8.0, 14.5),
                  min_stars: int = 8) -> dict:
    """Sky brightness of a calibrated frame (camera signal already subtracted, or given as ``pedestal``).

    ``solution``: {ra_deg, dec_deg, scale_arcsec_px (of ``img`` as taken), rotation_deg, cd?}; ``catalog``: an
    object with ``cone(ra, dec, radius, mag_max)``; ``detect``: (img, full) -> [(x, y, hfr)] (the host's star
    finder). Returns {sqm, bortle, error, zp, stars, sky_adu_s, scale_arcsec_px, notes}; raises ValueError when it
    cannot (too few stars matched)."""
    if exposure_s <= 0:
        raise ValueError("exposure must be positive")
    notes: list[str] = []
    a = img.astype(np.float32) - np.float32(pedestal)
    scale = float(solution["scale_arcsec_px"])
    if bayer and bayer.strip().upper() not in ("", "NONE", "MONO"):
        a = bin2x2(a)
        scale *= 2.0
        full *= 4.0
        notes.append("colour sensor: 2x2 cells summed to grey")
    h, w = a.shape
    sky, sky_noise = sky_level(a)
    if sky <= 0:
        raise ValueError("the sky reads at or below zero after the camera's signal was taken off: the dark or "
                         "cap-on frame does not match this frame")
    if detect is None:
        raise ValueError("no star finder given")
    found = np.array([(x, y, r) for x, y, r in detect(a, full)], float).reshape(-1, 3)
    if len(found) < min_stars:
        raise ValueError(f"only {len(found)} stars found: clouds, dew, focus or too short an exposure")
    hfr = float(np.median(found[:, 2]))
    radius = math.hypot(w, h) / 2 * scale / 3600.0
    cat = catalog.cone(float(solution["ra_deg"]), float(solution["dec_deg"]), radius, mag_range[1])
    cat = cat[cat[:, 2] >= mag_range[0]] if len(cat) else cat
    if len(cat) < min_stars:
        raise ValueError(f"only {len(cat)} catalogue stars of BP {mag_range[0]:g}-{mag_range[1]:g} in the field")
    tol = max(3.0, 2.5 * hfr)
    best = None
    for cd in cd_options(solution, scale):
        for flip in (False, True):
            px = project(cat, float(solution["ra_deg"]), float(solution["dec_deg"]), cd, (h, w), flip)
            inside = (px[:, 0] > 12) & (px[:, 1] > 12) & (px[:, 0] < w - 13) & (px[:, 1] < h - 13)
            m = match(px[inside], found[:, :2], tol)
            n = int((m >= 0).sum())
            if best is None or n > best[0]:
                best = (n, px[inside], cat[inside], m)
    n, px, cs, m = best
    if n < min_stars:
        raise ValueError(f"only {n} catalogue stars matched found stars: is the plate solution right?")
    xy = found[m[m >= 0], :2]
    mags = cs[m >= 0, 2]
    r = max(3.0, 2.5 * hfr)
    flux = aperture(a, xy, r, r + 3, r + 7)
    ok = np.isfinite(flux) & (flux > 0)
    zps = mags[ok] + 2.5 * np.log10(flux[ok] / exposure_s)
    if zps.size < min_stars:
        raise ValueError(f"only {zps.size} stars could be measured")
    for _ in range(4):   # clip blends, variables and saturated cores
        med = float(np.median(zps))
        mad = float(np.median(np.abs(zps - med))) * 1.4826 or 0.05
        keep = np.abs(zps - med) <= 3 * mad
        if keep.all() or keep.sum() < min_stars:
            break
        zps = zps[keep]
    zp = float(np.median(zps))
    spread = float(np.median(np.abs(zps - zp))) * 1.4826
    err_zp = 1.2533 * spread / math.sqrt(zps.size)
    per_arcsec2 = sky / exposure_s / scale ** 2
    sqm = zp - 2.5 * math.log10(per_arcsec2)
    err_sky = 1.0857 * (sky_noise / math.sqrt(max(1, (h * w) // 4))) / sky
    error = math.sqrt(err_zp ** 2 + err_sky ** 2 + 0.1 ** 2)   # 0.1: BP vs the visual band, colour of the sky
    notes.append(BAND_NOTE)
    return {"sqm": round(sqm, 2), "bortle": sqm_to_bortle(sqm), "error": round(error, 2), "zp": round(zp, 3),
            "zp_spread": round(spread, 3), "stars": int(zps.size), "matched": n, "hfr_px": round(hfr, 2),
            "sky_adu": round(sky, 2), "sky_adu_s": round(sky / exposure_s, 4), "scale_arcsec_px": round(scale, 3),
            "notes": notes}
