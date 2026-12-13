"""spectrakit capture decisions: what a test frame through the grating says to do next.

Pure functions, no telescope: a frame and a few numbers in, a decision out. The host program (AstroCave, or a plugin
for another capture program later) takes the frames and moves the mount; see host.py for the whole procedure and __main__.py for the
same decisions from a command line.

* ``measure``        the star (zero order) near where it is expected, which side its spectrum lies, its slope, how
                     far its light reaches, and how bright the spectrum's brightest pixel is (never the star's);
* ``next_exposure``  the exposure that brings the spectrum's brightest pixel to about 60 % of full scale, never
                     above 80 % (a clipped spectrum frame is useless);
* ``goal``           where the star should sit: at the edge opposite its spectrum, so the spectrum has the frame;
* sky <-> pixel      the solved scale and angle turn a pixel offset into a pointing offset. Which way the camera's
                     axes run on the sky (mirror, 180 deg turn, angle sign) is not assumed: ``learn_mapping`` picks
                     it from one measured move, and the host keeps it.
"""
from __future__ import annotations

import math

import numpy as np

from .engine import REACH_FRACTION, extract, find_trace, intensity, zero_orders

PEAK_GOAL = 0.60      # the spectrum's brightest pixel, as a share of full scale above the background
PEAK_LOW = 0.45       # below this a longer exposure is worth it
PEAK_HIGH = 0.80      # above this (or any clipped pixel) the frame is too bright
NEAR_STAR_PX = 120    # the spectrum is measured from this far out (the star's glare is not the spectrum)
MIN_CONTRAST = 8.0    # a trace this far above the other directions counts as a spectrum
EDGE_PX = 120         # the star is kept this far in from the frame edge (plus the centring tolerance)
MIN_EXPOSURE_S, MAX_EXPOSURE_S = 0.001, 300.0

# how the camera's axes may lie on the sky: (angle sign, mirror, half turn)
CANDIDATES = [(s, p, f) for s in (1, -1) for p in (1, -1) for f in (1, -1)]


class NoSpectrum(ValueError):
    """No star, or no spectrum beside it, in the test frame."""


# ------------------------------------------------------------------------------------------------ one test frame
def measure(a: np.ndarray, h: dict, ceiling: float | None, expect=None, radius: float | None = None) -> dict:
    """The star nearest ``expect`` (sensor pixels; None: the brightest anywhere) and its spectrum.
    {"star": [x, y], "direction", "slope", "contrast", "room", "reach": [first, last] | None, "peak", "background",
     "ceiling", "fraction", "clipped", "cut_off", "spectrum": bool, "shape": [h, w]}."""
    v, f = intensity(a, h)
    zs = zero_orders(v, 12)
    if expect is not None and radius:
        zs = [z for z in zs if math.hypot(z["x"] * f - expect[0], z["y"] * f - expect[1]) <= radius]
    if not zs:
        raise NoSpectrum("no star in the test frame" + (" where it was expected" if expect is not None else ""))
    z = max(zs, key=lambda z: z["score"])
    star = [z["x"] * f, z["y"] * f]
    hgt, w = a.shape[:2]
    background = float(np.median(a))
    out = {"star": star, "shape": [hgt, w], "background": round(background, 1), "ceiling": ceiling,
           "spectrum": False, "direction": None, "slope": None, "contrast": 0.0, "room": 0, "reach": None,
           "peak": None, "fraction": None, "clipped": 0, "cut_off": False}
    rooms = {-1: star[0] - 40, 1: w - star[0] - 40}
    try:
        t = find_trace(a, h, star, window=(NEAR_STAR_PX, max(rooms.values())))
    except ValueError:
        return out
    out.update(direction=t["direction"], slope=t["slope"], contrast=t["contrast"], room=int(rooms[t["direction"]]))
    if t["contrast"] < MIN_CONTRAST or out["room"] < NEAR_STAR_PX + 60:
        return out
    try:
        prof, chk = extract(a, h, ceiling, star, slope=t["slope"], direction=t["direction"],
                            window=(NEAR_STAR_PX, out["room"]))
    except ValueError:
        return out
    d, fl = prof[:, 0], np.convolve(prof[:, 1], np.ones(15) / 15, "same")
    on = np.where(fl > REACH_FRACTION * max(fl.max(), 1e-9))[0]
    if len(on) >= 20:
        out["reach"] = [float(d[on.min()]), float(d[on.max()])]
        out["cut_off"] = bool(out["reach"][1] >= d[-1] - 30)
    peak = float(chk["spectral_peak"])
    out.update(spectrum=True, peak=round(peak, 1), clipped=int(chk["clipped_pixels"]),
               star=[int(chk["zero_order"][0]), int(chk["zero_order"][1])])
    if ceiling:
        out["fraction"] = round(max(0.0, (peak - background) / max(1.0, ceiling - background)), 3)
    return out


def next_exposure(m: dict | None, seconds: float, lo: float = MIN_EXPOSURE_S, hi: float = MAX_EXPOSURE_S
                  ) -> tuple[float, str]:
    """(the next exposure, why). The same exposure back means it is right."""
    if m is None or not m.get("spectrum"):
        return _clamp(seconds * 3, lo, hi), "no spectrum seen: longer"
    frac = m.get("fraction")
    if frac is None:   # no known full scale (a floating-point frame): leave it
        return seconds, "full scale unknown: exposure kept"
    if m.get("clipped") or frac > PEAK_HIGH:
        factor = PEAK_GOAL / frac if frac < 0.97 else 0.3
        why = f"spectrum at {frac:.0%} of full scale{' and clipped' if m.get('clipped') else ''}: shorter"
    elif frac < PEAK_LOW:
        factor, why = PEAK_GOAL / max(frac, 0.02), f"spectrum at {frac:.0%} of full scale: longer"
    else:
        return seconds, f"spectrum at {frac:.0%} of full scale"
    return _clamp(seconds * min(10.0, max(0.05, factor)), lo, hi), why


def _clamp(s: float, lo: float, hi: float) -> float:
    s = min(hi, max(lo, s))
    return float(f"{s:.3g}")


# ------------------------------------------------------------------------------------------------ placement
def goal(shape, direction: int, slope: float, margin: float, reach: float | None = None) -> list[float]:
    """Where the star should sit (sensor pixels): ``margin`` in from the edge opposite its spectrum, at the height
    that keeps the sloping trace in the middle rows."""
    hgt, w = shape[:2]
    x = w - margin if direction < 0 else margin
    span = min(reach or (w - 2 * margin), w - 2 * margin)
    y = hgt / 2 - slope * span / 2
    return [float(x), float(min(hgt - margin, max(margin, y)))]


def pixel_to_sky(dx: float, dy: float, scale: float, rotation_deg: float, cand) -> tuple[float, float]:
    """A pixel offset (columns right, rows down) to a sky offset (arcsec east, north) under one axis candidate."""
    s, p, f = cand
    th = math.radians(s * rotation_deg)
    u, v = f * dx, f * p * dy
    return scale * (math.cos(th) * u - math.sin(th) * v), scale * (math.sin(th) * u + math.cos(th) * v)


def sky_to_pixel(xi: float, eta: float, scale: float, rotation_deg: float, cand) -> tuple[float, float]:
    s, p, f = cand
    th = math.radians(s * rotation_deg)
    u = (math.cos(th) * xi + math.sin(th) * eta) / scale
    v = (-math.sin(th) * xi + math.cos(th) * eta) / scale
    return f * u, f * p * v


def sky_offset(ra_h: float, dec: float, ra2_h: float, dec2: float) -> tuple[float, float]:
    """Point 2 seen from point 1 on the tangent plane: (arcsec east, arcsec north)."""
    a1, d1, a2, d2 = math.radians(ra_h * 15), math.radians(dec), math.radians(ra2_h * 15), math.radians(dec2)
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(a2 - a1)
    xi = math.cos(d2) * math.sin(a2 - a1) / c
    eta = (math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(a2 - a1)) / c
    return math.degrees(xi) * 3600, math.degrees(eta) * 3600


def offset_point(ra_h: float, dec: float, xi: float, eta: float) -> tuple[float, float]:
    """The point at (arcsec east, arcsec north) from (ra, dec) on the tangent plane: (ra hours, dec deg)."""
    x, y = math.radians(xi / 3600), math.radians(eta / 3600)
    a0, d0 = math.radians(ra_h * 15), math.radians(dec)
    den = math.cos(d0) - y * math.sin(d0)
    a = a0 + math.atan2(x, den)
    d = math.atan2(math.sin(d0) + y * math.cos(d0), math.hypot(x, den))
    return (math.degrees(a) / 15) % 24, math.degrees(d)


def aim_for(star_radec, want_px, centre_px, scale: float, rotation_deg: float, cand) -> tuple[float, float]:
    """Where to centre the frame so the star (J2000 ra hours, dec) lands on ``want_px``."""
    dx, dy = want_px[0] - centre_px[0], want_px[1] - centre_px[1]
    xi, eta = pixel_to_sky(dx, dy, scale, rotation_deg, cand)
    aim = offset_point(star_radec[0], star_radec[1], -xi, -eta)
    for _ in range(3):   # the tangent plane is the frame centre's, not the star's: refine to a fraction of a pixel
        seen = predict(star_radec, {"ra_hours": aim[0], "dec_deg": aim[1], "scale_arcsec_px": scale,
                                    "rotation_deg": rotation_deg}, centre_px, cand)
        ex, ey = pixel_to_sky(seen[0] - want_px[0], seen[1] - want_px[1], scale, rotation_deg, cand)
        aim = offset_point(aim[0], aim[1], ex, ey)
    return aim


def predict(star_radec, solved, centre_px, cand) -> tuple[float, float]:
    """Where the star should appear (sensor pixels) in a frame whose centre solved to ``solved``."""
    xi, eta = sky_offset(solved["ra_hours"], solved["dec_deg"], *star_radec)
    dx, dy = sky_to_pixel(xi, eta, solved["scale_arcsec_px"], solved["rotation_deg"], cand)
    return centre_px[0] + dx, centre_px[1] + dy


def learn_mapping(star_radec, solved, centre_px, seen_px) -> tuple[tuple, float]:
    """(the axis candidate that puts the star where it was seen, its miss in pixels)."""
    best = min(((math.hypot(*np.subtract(predict(star_radec, solved, centre_px, c), seen_px)), c)
                for c in CANDIDATES), key=lambda t: t[0])
    return best[1], best[0]
