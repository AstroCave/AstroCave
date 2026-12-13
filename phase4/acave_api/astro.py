"""Small, dependency-free positional astronomy: sidereal time, hour angle, alt/az, the Sun.

Accuracy is a few arc-seconds for sidereal time and ~0.01 deg for the Sun, plenty for park
positions and safety checks. Angles are degrees, RA and hour angles are hours, longitudes are
east-positive degrees (INDI reports 0-360; both forms work).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

UTC = timezone.utc   # datetime.UTC is Python 3.11+; a processing computer may run 3.10


def julian_date(t: datetime) -> float:
    if t.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    return t.timestamp() / 86400.0 + 2440587.5


def gmst_hours(t: datetime) -> float:
    """Greenwich mean sidereal time (IAU 1982 expression)."""
    d = julian_date(t) - 2451545.0
    c = d / 36525.0
    deg = 280.46061837 + 360.98564736629 * d + 0.000387933 * c * c - c ** 3 / 38710000.0
    return (deg % 360.0) / 15.0


def lst_hours(t: datetime, longitude_deg: float) -> float:
    return (gmst_hours(t) + longitude_deg / 15.0) % 24.0


def wrap_hours(h: float) -> float:
    """Hour angle into [-12, 12)."""
    return (h + 12.0) % 24.0 - 12.0


def hour_angle(t: datetime, longitude_deg: float, ra_hours: float) -> float:
    return wrap_hours(lst_hours(t, longitude_deg) - ra_hours)


def ra_from_ha(t: datetime, longitude_deg: float, ha_hours: float) -> float:
    return (lst_hours(t, longitude_deg) - ha_hours) % 24.0


def altaz(ha_hours: float, dec_deg: float, lat_deg: float) -> tuple[float, float]:
    """(altitude, azimuth) in degrees; azimuth from north through east."""
    h, d, p = math.radians(ha_hours * 15.0), math.radians(dec_deg), math.radians(lat_deg)
    sin_alt = math.sin(d) * math.sin(p) + math.cos(d) * math.cos(p) * math.cos(h)
    alt = math.asin(max(-1.0, min(1.0, sin_alt)))
    az = math.atan2(-math.cos(d) * math.sin(h), math.sin(d) * math.cos(p) - math.cos(d) * math.sin(p) * math.cos(h))
    return math.degrees(alt), math.degrees(az) % 360.0


def radec_from_altaz(alt_deg: float, az_deg: float, lat_deg: float, lon_deg: float, t: datetime) -> tuple[float, float]:
    """Equinox-of-date RA (hours) and Dec of a direction in the sky at ``t``."""
    a, z, p = math.radians(alt_deg), math.radians(az_deg), math.radians(lat_deg)
    dec = math.asin(max(-1.0, min(1.0, math.sin(a) * math.sin(p) + math.cos(a) * math.cos(p) * math.cos(z))))
    ha = math.atan2(-math.sin(z) * math.cos(a), math.sin(a) * math.cos(p) - math.cos(a) * math.sin(p) * math.cos(z))
    return ra_from_ha(t, lon_deg, math.degrees(ha) / 15.0), math.degrees(dec)


def refraction_deg(true_alt_deg: float) -> float:
    """How much the air lifts a true altitude (Saemundsson, 10 C and 1010 hPa), deg: 0.57 at the horizon, 0.03 at
    60 deg. Held below -1.9 deg (under the ground anyway) so true -> apparent stays one-to-one. The sky map draws
    with it; altitude checks (Go To limits, the horizon line) compare true altitudes, as the mount works in them."""
    if true_alt_deg > 89.9:
        return 0.0
    h = max(true_alt_deg, -1.9)
    return 1.02 / math.tan(math.radians(h + 10.3 / (h + 5.11))) / 60.0


def unrefract_deg(apparent_alt_deg: float) -> float:
    """The true altitude that the air shows at ``apparent_alt_deg`` (inverts refraction_deg)."""
    h = apparent_alt_deg
    for _ in range(10):
        h = apparent_alt_deg - refraction_deg(h)
    return h


def altaz_j2000(ra_hours: float, dec_deg: float, t: datetime, lat_deg: float, lon_deg: float) -> tuple[float, float]:
    """True alt/az now of a J2000 (catalogue) position: precessed to today's equator first (0.36 deg in 2026)."""
    ra, dec = precess_from_j2000(ra_hours, dec_deg, t)
    return altaz(hour_angle(t, lon_deg, ra), dec, lat_deg)


GEO_RADIUS_KM, EARTH_RADIUS_KM = 42164.0, 6378.137


def geo_belt_dec(ha_hours: float, lat_deg: float) -> float | None:
    """The declination of the geostationary belt as seen from latitude ``lat_deg`` at hour angle ``ha_hours``
    (the satellites hang still over the equator, so from a mid-northern site the belt sits a few degrees south of
    the celestial equator, lowest on the meridian). None where no geostationary satellite is above the horizon."""
    phi = math.radians(lat_deg)
    ox, oz = EARTH_RADIUS_KM * math.cos(phi), EARTH_RADIUS_KM * math.sin(phi)

    def look(lam: float) -> tuple[float, float]:
        dx, dy, dz = GEO_RADIUS_KM * math.cos(lam) - ox, GEO_RADIUS_KM * math.sin(lam), -oz
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        return -math.degrees(math.atan2(dy, dx)) / 15.0, math.degrees(math.asin(dz / d))   # (HA h, dec deg)

    lo, hi = math.radians(-80.0), math.radians(80.0)   # satellite longitude east (+) / west (-) of the site
    if not look(hi)[0] <= ha_hours <= look(lo)[0]:
        return None
    for _ in range(60):   # the hour angle falls as the satellite's longitude rises: bisect
        mid = (lo + hi) / 2
        if look(mid)[0] > ha_hours:
            lo = mid
        else:
            hi = mid
    return look((lo + hi) / 2)[1]


def separation_deg(ra1_h: float, dec1: float, ra2_h: float, dec2: float) -> float:
    a1, a2 = math.radians(ra1_h * 15), math.radians(ra2_h * 15)
    d1, d2 = math.radians(dec1), math.radians(dec2)
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(a1 - a2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def sun_radec(t: datetime) -> tuple[float, float]:
    """Apparent-ish Sun position (RA hours, Dec degrees), low-precision almanac formula."""
    n = julian_date(t) - 2451545.0
    mean_lon = (280.460 + 0.9856474 * n) % 360.0
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = math.radians(mean_lon + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    ra = math.degrees(math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))) % 360.0
    dec = math.degrees(math.asin(math.sin(eps) * math.sin(lam)))
    return ra / 15.0, dec


def sun_orientation(t: datetime) -> tuple[float, float]:
    """The Sun's P angle (its north pole from celestial north, degrees, positive to the east) and B0 (the
    heliographic latitude of the disk's centre), Meeus ch. 29 to about 0.1 deg: what turns a Sun picture solar
    north up."""
    jd = julian_date(t)
    n = jd - 2451545.0
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = math.radians((280.460 + 0.9856474 * n) % 360.0 + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    i = math.radians(7.25)
    k = math.radians(73.6667 + 1.3958333 * (jd - 2396758.0) / 36525.0)
    x = math.atan(-math.cos(lam) * math.tan(eps))
    y = math.atan(-math.cos(lam - k) * math.tan(i))
    return math.degrees(x + y), math.degrees(math.asin(math.sin(lam - k) * math.sin(i)))


def precess_from_j2000(ra_hours: float, dec_deg: float, t: datetime) -> tuple[float, float]:
    """J2000 catalogue coordinates to the equinox of date (what EQUATORIAL_EOD_COORD uses).

    IAU 1976 precession angles; good to well under an arcsecond for decades around 2000
    (nutation and aberration, up to ~20", are left out).
    """
    tc = (julian_date(t) - 2451545.0) / 36525.0
    zeta = math.radians((2306.2181 * tc + 0.30188 * tc ** 2 + 0.017998 * tc ** 3) / 3600.0)
    z = math.radians((2306.2181 * tc + 1.09468 * tc ** 2 + 0.018203 * tc ** 3) / 3600.0)
    theta = math.radians((2004.3109 * tc - 0.42665 * tc ** 2 - 0.041833 * tc ** 3) / 3600.0)
    ra0, dec0 = math.radians(ra_hours * 15.0), math.radians(dec_deg)
    a = math.cos(dec0) * math.sin(ra0 + zeta)
    b = math.cos(theta) * math.cos(dec0) * math.cos(ra0 + zeta) - math.sin(theta) * math.sin(dec0)
    c = math.sin(theta) * math.cos(dec0) * math.cos(ra0 + zeta) + math.cos(theta) * math.sin(dec0)
    ra = math.atan2(a, b) + z
    dec = math.asin(max(-1.0, min(1.0, c)))
    return (math.degrees(ra) / 15.0) % 24.0, math.degrees(dec)


def precess_to_j2000(ra_hours: float, dec_deg: float, t: datetime) -> tuple[float, float]:
    """Equinox of date back to J2000 (inverts precess_from_j2000 by iteration)."""
    r, d = ra_hours, dec_deg
    for _ in range(4):
        pr, pd = precess_from_j2000(r, d, t)
        r, d = r - ((pr - ra_hours + 12.0) % 24.0 - 12.0), d - (pd - dec_deg)
    return r % 24.0, max(-90.0, min(90.0, d))


def parse_hours(text: str | float) -> float:
    """'5 35 17.3', '5:35:17', '5h35m17s' or '5.588' -> hours."""
    return _sexagesimal(text, "RA", 0.0, 24.0)


def parse_degrees(text: str | float) -> float:
    """'-5 23 28', '-05:23:28', '-5d23m28s' or '-5.391' -> degrees."""
    return _sexagesimal(text, "Dec", -90.0, 90.0)


def _sexagesimal(text: str | float, what: str, lo: float, hi: float) -> float:
    if isinstance(text, (int, float)):
        v = float(text)
    else:
        s = str(text).strip().lower()
        for ch in "hdms:°'\"":
            s = s.replace(ch, " ")
        parts = s.split()
        if not parts or len(parts) > 3:
            raise ValueError(f"{what} {text!r} is not a number or d m s")
        neg = parts[0].startswith("-")
        nums = [abs(float(p)) for p in parts]
        v = nums[0] + (nums[1] / 60.0 if len(nums) > 1 else 0.0) + (nums[2] / 3600.0 if len(nums) > 2 else 0.0)
        v = -v if neg else v
    if not lo <= v <= hi:
        raise ValueError(f"{what} must be {lo:g}..{hi:g}")
    return v


# Keplerian elements for approximate positions of the major planets (E. M. Standish, JPL; valid
# 1800-2050, J2000 ecliptic): a [au], e, I, L, long. perihelion, long. node [deg], each + rate per century.
PLANET_ELEMENTS = {
    "Mercury": (0.38709927, 0.00000037, 0.20563593, 0.00001906, 7.00497902, -0.00594749, 252.25032350,
                149472.67411175, 77.45779628, 0.16047689, 48.33076593, -0.12534081),
    "Venus": (0.72333566, 0.00000390, 0.00677672, -0.00004107, 3.39467605, -0.00078890, 181.97909950,
              58517.81538729, 131.60246718, 0.00268329, 76.67984255, -0.27769418),
    "Earth": (1.00000261, 0.00000562, 0.01671123, -0.00004392, -0.00001531, -0.01294668, 100.46457166,
              35999.37244981, 102.93768193, 0.32327364, 0.0, 0.0),
    "Mars": (1.52371034, 0.00001847, 0.09339410, 0.00007882, 1.84969142, -0.00813131, -4.55343205,
             19140.30268499, -23.94362959, 0.44441088, 49.55953891, -0.29257343),
    "Jupiter": (5.20288700, -0.00011607, 0.04838624, -0.00013253, 1.30439695, -0.00183714, 34.39644051,
                3034.74612775, 14.72847983, 0.21252668, 100.47390909, 0.20469106),
    "Saturn": (9.53667594, -0.00125060, 0.05386179, -0.00050991, 2.48599187, 0.00193609, 49.95424423,
               1222.49362201, 92.59887831, -0.41897216, 113.66242448, -0.28867794),
    "Uranus": (19.18916464, -0.00196176, 0.04725744, -0.00004397, 0.77263783, -0.00242939, 313.23810451,
               428.48202785, 170.95427630, 0.40805281, 74.01692503, 0.04240589),
    "Neptune": (30.06992276, 0.00026291, 0.00859048, 0.00005105, 1.77004347, 0.00035372, -55.12002969,
                218.45945325, 44.96476227, -0.32241464, 131.78422574, -0.00508664),
}
OBLIQUITY_J2000 = 23.43928


def _helio(name: str, tc: float) -> tuple[float, float, float]:
    a, da, e, de, i, di, L, dL, w, dw, node, dnode = PLANET_ELEMENTS[name]
    a, e, i, L, w, node = a + da * tc, e + de * tc, i + di * tc, L + dL * tc, w + dw * tc, node + dnode * tc
    m = math.radians((L - w + 180.0) % 360.0 - 180.0)
    E = m + e * math.sin(m)
    for _ in range(8):  # Kepler's equation
        E -= (E - e * math.sin(E) - m) / (1 - e * math.cos(E))
    xp, yp = a * (math.cos(E) - e), a * math.sqrt(1 - e * e) * math.sin(E)
    om, nd, inc = math.radians(w - node), math.radians(node), math.radians(i)
    x = (math.cos(om) * math.cos(nd) - math.sin(om) * math.sin(nd) * math.cos(inc)) * xp + \
        (-math.sin(om) * math.cos(nd) - math.cos(om) * math.sin(nd) * math.cos(inc)) * yp
    y = (math.cos(om) * math.sin(nd) + math.sin(om) * math.cos(nd) * math.cos(inc)) * xp + \
        (-math.sin(om) * math.sin(nd) + math.cos(om) * math.cos(nd) * math.cos(inc)) * yp
    z = math.sin(om) * math.sin(inc) * xp + math.cos(om) * math.sin(inc) * yp
    return x, y, z


def _ecl_to_radec(x: float, y: float, z: float) -> tuple[float, float]:
    eps = math.radians(OBLIQUITY_J2000)
    ye, ze = y * math.cos(eps) - z * math.sin(eps), y * math.sin(eps) + z * math.cos(eps)
    ra = math.degrees(math.atan2(ye, x)) % 360.0
    return ra / 15.0, math.degrees(math.atan2(ze, math.hypot(x, ye)))


def planet_radec(name: str, t: datetime) -> tuple[float, float]:
    """Geocentric J2000 RA (hours) / Dec (deg) of a planet; good to an arcminute or so for 1800-2050."""
    tc = (julian_date(t) - 2451545.0) / 36525.0
    px, py, pz = _helio(name, tc)
    ex, ey, ez = _helio("Earth", tc)
    return _ecl_to_radec(px - ex, py - ey, pz - ez)


def moon(t: datetime) -> dict:
    """Low-precision Moon (Astronomical Almanac): RA/Dec of date (~0.3 deg), illuminated fraction, waxing."""
    tc = (julian_date(t) - 2451545.0) / 36525.0
    s = lambda a, b: math.sin(math.radians(a + b * tc))  # noqa: E731
    lam = 218.32 + 481267.881 * tc + 6.29 * s(135.0, 477198.87) - 1.27 * s(259.3, -413335.36) \
        + 0.66 * s(235.7, 890534.22) + 0.21 * s(269.9, 954397.74) - 0.19 * s(357.5, 35999.05) \
        - 0.11 * s(186.5, 966404.03)
    beta = 5.13 * s(93.3, 483202.02) + 0.28 * s(228.2, 960400.89) - 0.28 * s(318.3, 6003.15) \
        - 0.17 * s(217.6, -407332.21)
    lr, br = math.radians(lam), math.radians(beta)
    ra, dec = _ecl_to_radec(math.cos(br) * math.cos(lr), math.cos(br) * math.sin(lr), math.sin(br))
    sra, sdec = sun_radec(t)
    elong = separation_deg(ra, dec, sra, sdec)
    sun_lon = math.degrees(math.atan2(math.sin(math.radians(sra * 15)) * math.cos(math.radians(OBLIQUITY_J2000))
                                      + math.tan(math.radians(sdec)) * math.sin(math.radians(OBLIQUITY_J2000)),
                                      math.cos(math.radians(sra * 15))))
    c = lambda a, b: math.cos(math.radians(a + b * tc))  # noqa: E731
    parallax = 0.9508 + 0.0518 * c(135.0, 477198.87) + 0.0095 * c(259.3, -413335.36) \
        + 0.0078 * c(235.7, 890534.22) + 0.0028 * c(269.9, 954397.74)   # horizontal parallax, deg (same almanac)
    return {"ra": ra, "dec": dec, "illumination": (1 - math.cos(math.radians(elong))) / 2,
            "waxing": (lam - sun_lon) % 360.0 < 180.0, "elongation_deg": elong, "parallax_deg": parallax}


def topocentric(ra_hours: float, dec_deg: float, parallax_deg: float, lat_deg: float, lon_deg: float,
                t: datetime) -> tuple[float, float]:
    """Where a near body (the Moon) is seen from the site rather than from the Earth's centre (Meeus ch. 40,
    sea level). Without it a Moon Go To can land ~1 deg off: at 38 deg up the Moon sits ~0.75 deg lower."""
    sp = math.sin(math.radians(parallax_deg))
    u = math.atan(0.99664719 * math.tan(math.radians(lat_deg)))
    rs, rc = 0.99664719 * math.sin(u), math.cos(u)   # rho sin(phi'), rho cos(phi')
    h = math.radians(hour_angle(t, lon_deg, ra_hours) * 15.0)
    d = math.radians(dec_deg)
    da = math.atan2(-rc * sp * math.sin(h), math.cos(d) - rc * sp * math.cos(h))
    d2 = math.atan2((math.sin(d) - rs * sp) * math.cos(da), math.cos(d) - rc * sp * math.cos(h))
    return (ra_hours + math.degrees(da) / 15.0) % 24.0, math.degrees(d2)


def now() -> datetime:
    return datetime.now(UTC)
