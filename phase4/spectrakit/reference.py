"""A reference star for the night (a reference star every night, on by default).

Bright A-type stars show the hydrogen Balmer lines plainly, so the wavelength calibration can be checked on the
night rather than only carried over. ``choose`` picks one that is up now, near the target's altitude (the same
air, roughly), clear of the horizon.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

# name, RA (J2000 hours), Dec (J2000 deg), V magnitude, spectral type: normal A0-A7 stars (no peculiar ones)
STARS = [
    ("Vega", 18.61565, 38.78369, 0.03, "A0V"),
    ("Sirius", 6.75248, -16.71612, -1.46, "A1V"),
    ("Altair", 19.84639, 8.86832, 0.77, "A7V"),
    ("Menkalinan", 5.99215, 44.94743, 1.90, "A1IV"),
    ("Deneb", 20.69053, 45.28034, 1.25, "A2Ia"),
    ("Fomalhaut", 22.96085, -29.62224, 1.16, "A3V"),
    ("Castor", 7.57663, 31.88828, 1.58, "A1V"),
    ("Alhena", 6.62853, 16.39928, 1.93, "A1IV"),
    ("Denebola", 11.81766, 14.57206, 2.13, "A3V"),
    ("Merak", 11.03069, 56.38243, 2.37, "A1IV"),
    ("Phecda", 11.89718, 53.69476, 2.44, "A0V"),
    ("Mizar", 13.39876, 54.92536, 2.23, "A2V"),
    ("Alphecca", 15.57813, 26.71469, 2.22, "A0V"),
    ("Rasalhague", 17.58224, 12.56004, 2.08, "A5III"),
    ("Zosma", 11.23514, 20.52372, 2.56, "A4V"),
    ("Ruchbah", 1.43026, 60.23528, 2.68, "A5IV"),
    ("Sheratan", 1.91067, 20.80805, 2.64, "A5V"),
    ("Alderamin", 21.30966, 62.58557, 2.45, "A8V"),
]


def altaz(ra_h: float, dec: float, lat: float, lon: float, when: datetime) -> tuple[float, float]:
    """(altitude, azimuth from north through east), degrees; J2000 coordinates used as of date (close enough to
    choose a star)."""
    jd = when.timestamp() / 86400.0 + 2440587.5
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360.0
    ha = math.radians((gmst + lon - ra_h * 15.0) % 360.0)
    la, de = math.radians(lat), math.radians(dec)
    alt = math.asin(math.sin(la) * math.sin(de) + math.cos(la) * math.cos(de) * math.cos(ha))
    az = math.atan2(-math.cos(de) * math.sin(ha), math.sin(de) * math.cos(la) - math.cos(de) * math.sin(la) * math.cos(ha))
    return math.degrees(alt), math.degrees(az) % 360.0


def choose(lat: float, lon: float, target_alt: float | None = None, when: datetime | None = None,
           min_alt: float = 30.0, horizon=None) -> dict | None:
    """The reference star to shoot now: {name, ra_hours, dec_deg, mag, type, alt_deg, az_deg}, or None.
    ``horizon(az) -> alt`` is the site's local horizon, if known."""
    when = when or datetime.now(timezone.utc)
    best = None
    for name, ra, dec, mag, sp in STARS:
        alt, az = altaz(ra, dec, lat, lon, when)
        floor = max(min_alt, (horizon(az) + 5.0) if horizon else 0.0)
        if alt < floor:
            continue
        score = abs(alt - (target_alt if target_alt is not None else 60.0)) + 2.0 * max(0.0, mag - 1.0)
        if best is None or score < best[0]:
            best = (score, {"name": name, "ra_hours": ra, "dec_deg": dec, "mag": mag, "type": sp,
                            "alt_deg": round(alt, 1), "az_deg": round(az, 1)})
    return best[1] if best else None
