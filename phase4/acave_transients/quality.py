"""How good each night of a search is, before anything is compared.

Why: on one M 74 night all ten frames were washed out: the Moon 3.6 deg away and 90 % lit, the sky 14x brighter
than on a dark night, hardly a star left, and that night was made the search's reference because it was the newest. Now each night is measured first:

  sky        the stack's sky level per second of exposure, against the darkest night of the search
  stars      how many stars the stack shows, against the night with the most
  moon       how far the Moon was from the field at the night's middle, how much of it was lit, whether it was up

A night is WASHED OUT when it shows under WASHED_STARS of the best night's stars, or its sky is over WASHED_SKY_ALONE
times the darkest night's, or over WASHED_SKY with under half the stars (M 106 at dawn twilight:
sky 5x and 78 % of the stars, searched well: shallower, not washed out; it gets a note). A washed-out night is never the reference and is not searched (it stays in the blink, said
so). A night with fewer than THIN_FRAMES frames is THIN: searched, but a find seen only on thin nights is held until
a fuller night agrees (M 106: 4 frames, two "finds" that no single frame showed).
"""

from __future__ import annotations

import math

import numpy as np
from .packed import fits  # frames kept compressed (.fz/.zst) read too
from astropy.time import Time

from . import align

WASHED_SKY = 4.0
WASHED_SKY_ALONE = 10.0
WASHED_STARS = 0.3
BRIGHT_NOTE = 2.0      # a sky this many times the darkest night's is named (shallower)
THIN_FRAMES = 6
MOON_NOTE_DEG = 30.0    # the Moon nearer than this (and up, over a quarter lit) is named in the night's notes


def _sun_moon(jd: float):
    """Low-precision Sun and Moon (RA, Dec in degrees) and the Moon's lit fraction (Astronomical Almanac)."""
    n = jd - 2451545.0
    t = n / 36525.0
    L, g = math.radians((280.46 + 0.9856474 * n) % 360), math.radians((357.528 + 0.9856003 * n) % 360)
    lam_s = L + math.radians(1.915) * math.sin(g) + math.radians(0.02) * math.sin(2 * g)
    eps = math.radians(23.439 - 0.0000004 * n)

    def radec(lam, beta):
        x = math.cos(beta) * math.cos(lam)
        y = math.cos(beta) * math.sin(lam) * math.cos(eps) - math.sin(beta) * math.sin(eps)
        z = math.cos(beta) * math.sin(lam) * math.sin(eps) + math.sin(beta) * math.cos(eps)
        return math.degrees(math.atan2(y, x)) % 360, math.degrees(math.asin(z))

    s = lambda a, b: math.sin(math.radians(a + b * t))  # noqa: E731
    lam_m = 218.32 + 481267.881 * t + 6.29 * s(135.0, 477198.87) - 1.27 * s(259.3, -413335.36) \
        + 0.66 * s(235.7, 890534.22) + 0.21 * s(269.9, 954397.74) - 0.19 * s(357.5, 35999.05) - 0.11 * s(186.5, 966404.03)
    beta_m = 5.13 * s(93.3, 483202.02) + 0.28 * s(228.2, 960400.89) - 0.28 * s(318.3, 6003.15) - 0.17 * s(217.6, -407332.21)
    sun, moon = radec(lam_s, 0.0), radec(math.radians(lam_m), math.radians(beta_m))
    elong = _sep(*sun, *moon)
    return sun, moon, (1 - math.cos(math.radians(elong))) / 2


def _sep(ra1, d1, ra2, d2) -> float:
    a = math.sin(math.radians(d1)) * math.sin(math.radians(d2)) + \
        math.cos(math.radians(d1)) * math.cos(math.radians(d2)) * math.cos(math.radians(ra1 - ra2))
    return math.degrees(math.acos(max(-1.0, min(1.0, a))))


def _alt(jd: float, ra: float, dec: float, lat: float, lon: float) -> float:
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360
    ha = math.radians((gmst + lon - ra) % 360)
    la, de = math.radians(lat), math.radians(dec)
    return round(math.degrees(math.asin(math.sin(la) * math.sin(de) + math.cos(la) * math.cos(de) * math.cos(ha))), 1)


def moon_at(jd: float, ra: float, dec: float, lat: float | None = None, lon: float | None = None) -> dict:
    """{"sep_deg", "lit", "alt_deg", "sun_alt_deg" (None without a site)} for a field at (ra, dec) degrees."""
    (sra, sdec), (mra, mdec), lit = _sun_moon(jd)
    out = {"sep_deg": round(_sep(ra, dec, mra, mdec), 1), "lit": round(lit, 2), "alt_deg": None, "sun_alt_deg": None}
    if lat is not None and lon is not None:
        out["alt_deg"] = _alt(jd, mra, mdec, lat, lon)
        out["sun_alt_deg"] = _alt(jd, sra, sdec, lat, lon)
    return out


def site_of(path) -> tuple[float | None, float | None]:
    """The site from a frame's header (used here only, never written out)."""
    try:
        h = fits.getheader(path)
    except Exception:  # noqa: BLE001
        return None, None
    lat = h.get("SITELAT", h.get("LAT-OBS"))
    lon = h.get("SITELONG", h.get("LONG-OBS"))
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None, None


def measure(stacks: dict, nights: dict, ra: float, dec: float) -> dict:
    """Each night's quality: {night: {"sky_per_s", "sky_x", "stars", "stars_x", "moon", "washed", "thin", "why"}}.
    ``stacks``: {night: stack dict with "full"}; ``nights``: {night: frames.Night}."""
    q: dict = {}
    for n, S in stacks.items():
        full = np.nan_to_num(S["full"])
        nt = nights[n]
        exp = float(np.median([f.exptime_s for f in nt.frames])) or 1.0
        sky = float(np.median(full[::8, ::8]))
        stars = int(len(align.stars(full, 4000)))
        lat, lon = site_of(nt.frames[0].path)
        q[n] = {"sky_per_s": round(sky / exp, 2), "stars": stars, "frames": len(nt.frames),
                "moon": moon_at(nt.mid_jd, ra, dec, lat, lon)}
    if not q:
        return q
    dark = min(v["sky_per_s"] for v in q.values() if v["sky_per_s"] > 0) if any(v["sky_per_s"] > 0 for v in q.values()) else 1.0
    best = max(v["stars"] for v in q.values()) or 1
    for n, v in q.items():
        v["sky_x"] = round(v["sky_per_s"] / dark, 1) if dark > 0 else 1.0
        v["stars_x"] = round(v["stars"] / best, 2)
        why = []
        if v["sky_x"] > BRIGHT_NOTE:
            why.append(f"sky {v['sky_x']:.0f}x brighter than the darkest night")
        if v["stars_x"] < 0.5:
            why.append(f"only {v['stars']} stars ({v['stars_x']:.0%} of the best night's)")
        m = v["moon"]
        moon_up = m["alt_deg"] is None or m["alt_deg"] > -2
        if why and moon_up and m["lit"] > 0.25 and m["sep_deg"] < 60:
            why.append(f"the Moon {m['sep_deg']:.0f}° away, {m['lit']:.0%} lit")
        sa = m.get("sun_alt_deg")
        if why and sa is not None and sa > -18:
            why.append(f"twilight (the Sun {-sa:.0f}° below the horizon)")
        v["washed"] = v["stars_x"] < WASHED_STARS or v["sky_x"] > WASHED_SKY_ALONE or (v["sky_x"] > WASHED_SKY and v["stars_x"] < 0.5)
        v["bright"] = bool(why) and not v["washed"]
        v["why"] = "; ".join(why)
        v["thin"] = v["frames"] < THIN_FRAMES
        v["moon_near"] = bool(moon_up and m["lit"] > 0.25 and m["sep_deg"] < MOON_NOTE_DEG)
    return q
