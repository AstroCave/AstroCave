"""Comets: orbits from the Minor Planet Center, positions and brightness worked out on the Pi.

The MPC publishes the current orbit of every known comet (``CometEls.txt``, ~1000 lines, ~160 kB, updated
daily). AstroCave fetches it about once a week (only the file is requested: nothing about the site or user),
keeps it in ``<state_dir>/comets``, and uses the kept copy when offline.

Each line gives the perihelion time T, perihelion distance q, eccentricity e and the orientation (argument
of perihelion, node, inclination; J2000 ecliptic), plus the magnitude parameters H and G. Positions come
from a two-body orbit (elliptic, parabolic or hyperbolic), seen from the Earth (astro's planet orbits),
with one light-time correction: good to about an arcminute for a comet with a fresh orbit, enough to
Go To and then centre by plate solving. Brightness uses the MPC's comet formula
``m = H + 5 log10(delta) + 2.5 G log10(r)``; comet magnitudes are notoriously uncertain (a comet can
outburst or fade), so they are shown as estimates.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import astro

log = logging.getLogger(__name__)
URL = "https://www.minorplanetcenter.net/iau/MPCORB/CometEls.txt"
USER_AGENT = "ACave/1 (open astro controller)"
K_GAUSS = 0.01720209895  # Gaussian gravitational constant, rad/day
LIGHT_DAYS_PER_AU = 0.0057755183


def _fetch(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URL
        return r.read()


def parse_line(line: str) -> dict | None:
    """One line of the MPC's comet orbit format (fixed columns); None when it is not a usable orbit."""
    if len(line) < 105:
        return None
    try:
        y, mo, d = int(line[14:18]), int(line[19:21]), float(line[22:29])
        q, e = float(line[30:39]), float(line[41:49])
        peri, node, incl = float(line[51:59]), float(line[61:69]), float(line[71:79])
    except ValueError:
        return None
    try:
        h, g = float(line[91:95]), float(line[96:100])
    except ValueError:
        h, g = None, None  # no magnitude: shown on search, not on the map
    name = line[102:158].strip()
    if not name or q <= 0 or e < 0:
        return None
    t_peri = astro.julian_date(datetime(y, mo, 1, tzinfo=timezone.utc)) + d - 1.0
    cid = name.split(" (")[0].replace(" ", "").replace("/", "-").lower()
    return {"id": cid, "name": name, "t_peri_jd": t_peri, "q": q, "e": e, "peri": peri, "node": node, "incl": incl,
            "H": h, "G": g, "perihelion": f"{y:04d}-{mo:02d}-{int(d):02d}"}


def parse(text: str) -> list[dict]:
    return [c for c in (parse_line(ln.rstrip("\n")) for ln in text.splitlines()) if c]


def _true_anomaly_r(c: dict, jd: float) -> tuple[float, float]:
    """True anomaly (rad) and Sun distance (au) at ``jd``, for any eccentricity."""
    q, e, dt = c["q"], c["e"], jd - c["t_peri_jd"]
    if abs(e - 1.0) < 1e-6:  # parabola: Barker's equation
        w = 3.0 * K_GAUSS * dt / math.sqrt(2.0 * q ** 3)
        y = (w / 2.0 + math.sqrt(w * w / 4.0 + 1.0)) ** (1.0 / 3.0)
        s = y - 1.0 / y
        return 2.0 * math.atan(s), q * (1.0 + s * s)
    if e < 1.0:
        a = q / (1.0 - e)
        m = math.remainder(K_GAUSS * dt / a ** 1.5, 2.0 * math.pi)
        ecc = math.pi * math.copysign(1.0, m) if e > 0.8 else m
        for _ in range(60):
            step = (ecc - e * math.sin(ecc) - m) / (1.0 - e * math.cos(ecc))
            ecc -= step
            if abs(step) < 1e-12:
                break
        nu = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(ecc / 2.0), math.sqrt(1.0 - e) * math.cos(ecc / 2.0))
        return nu, a * (1.0 - e * math.cos(ecc))
    a = q / (e - 1.0)
    m = K_GAUSS * dt / a ** 1.5
    hh = math.asinh(m / e) if abs(m) > 1 else m
    for _ in range(80):
        step = (e * math.sinh(hh) - hh - m) / (e * math.cosh(hh) - 1.0)
        hh -= step
        if abs(step) < 1e-12:
            break
    nu = 2.0 * math.atan(math.sqrt((e + 1.0) / (e - 1.0)) * math.tanh(hh / 2.0))
    return nu, a * (e * math.cosh(hh) - 1.0)


def _helio(c: dict, jd: float) -> tuple[float, float, float, float]:
    """Heliocentric J2000 ecliptic x, y, z (au) and distance."""
    nu, r = _true_anomaly_r(c, jd)
    om, nd, inc = math.radians(c["peri"]), math.radians(c["node"]), math.radians(c["incl"])
    u = om + nu
    x = r * (math.cos(nd) * math.cos(u) - math.sin(nd) * math.sin(u) * math.cos(inc))
    y = r * (math.sin(nd) * math.cos(u) + math.cos(nd) * math.sin(u) * math.cos(inc))
    z = r * math.sin(u) * math.sin(inc)
    return x, y, z, r


def position(c: dict, t: datetime) -> dict:
    """Geocentric J2000 RA (h) / Dec, Sun and Earth distances (au), estimated magnitude, tail direction."""
    jd = astro.julian_date(t)
    ex, ey, ez = astro._helio("Earth", (jd - 2451545.0) / 36525.0)
    x, y, z, r = _helio(c, jd)
    delta = math.dist((x, y, z), (ex, ey, ez))
    x, y, z, r = _helio(c, jd - delta * LIGHT_DAYS_PER_AU)  # where it was when the light left
    gx, gy, gz = x - ex, y - ey, z - ez
    delta = math.sqrt(gx * gx + gy * gy + gz * gz)
    ra, dec = astro._ecl_to_radec(gx, gy, gz)
    # the tail points away from the Sun: a point a little further out along the Sun-comet line
    f = 1.0 + 0.02 * delta / max(r, 1e-6)
    tra, tdec = astro._ecl_to_radec(x * f - ex, y * f - ey, z * f - ez)
    mag = None
    if c.get("H") is not None and delta > 0 and r > 0:
        mag = c["H"] + 5.0 * math.log10(delta) + 2.5 * (c["G"] or 4.0) * math.log10(r)
    return {"ra": ra, "dec": dec, "r_au": r, "delta_au": delta, "mag": mag,
            "tail_pa_deg": _position_angle(ra, dec, tra, tdec)}


def _position_angle(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Position angle (deg, north through east) of point 2 seen from point 1."""
    a1, d1, a2, d2 = math.radians(ra1 * 15), math.radians(dec1), math.radians(ra2 * 15), math.radians(dec2)
    da = a2 - a1
    return math.degrees(math.atan2(math.sin(da) * math.cos(d2),
                                   math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(da))) % 360


class Comets:
    def __init__(self, state_dir: Path, fetch: Callable[[str], bytes] | None = None,
                 max_age_days: float = 7.0, retry_s: float = 7200.0) -> None:
        self.dir = Path(state_dir) / "comets"
        self.file = self.dir / "CometEls.txt"
        self.fetch = fetch or _fetch
        self.max_age_s, self.retry_s = max_age_days * 86400, retry_s
        self.orbits: list[dict] = []
        self.loaded_mtime = 0.0
        self.error = ""
        self._next_try = 0.0
        self._lock = threading.Lock()
        self._cache: tuple[float, float, list[dict]] = (0.0, 0.0, [])

    # ----------------------------------------------------------- the orbits
    def refresh(self, force: bool = False) -> None:
        """Fetch the MPC file when the kept one is older than a week (or missing); keep using it if offline."""
        with self._lock:
            age = time.time() - self.file.stat().st_mtime if self.file.exists() else None
            if (force or age is None or age > self.max_age_s) and (force or time.time() >= self._next_try):
                try:
                    data = self.fetch(URL)
                    if len(parse(data.decode("ascii", "replace"))) < 100:
                        raise ValueError("the file has too few comet orbits")
                    self.dir.mkdir(parents=True, exist_ok=True)
                    tmp = self.file.with_suffix(".tmp")
                    tmp.write_bytes(data)
                    os.replace(tmp, self.file)
                    self.error = ""
                    log.info("comets: orbits updated from the MPC")
                except Exception as exc:  # noqa: BLE001 - offline: the kept copy carries on
                    self.error = f"could not update the comet orbits: {exc}"
                    self._next_try = time.time() + self.retry_s
                    log.warning("comets: %s", self.error)
            if self.file.exists() and self.file.stat().st_mtime != self.loaded_mtime:
                self.orbits = parse(self.file.read_text(encoding="ascii", errors="replace"))
                self.loaded_mtime = self.file.stat().st_mtime
                self._cache = (0.0, 0.0, [])

    def start(self) -> Comets:
        def run() -> None:
            while True:
                try:
                    self.refresh()
                except Exception:  # noqa: BLE001 - tried again later
                    log.exception("comet refresh failed")
                time.sleep(3600)
        threading.Thread(target=run, name="comets", daemon=True).start()
        return self

    # ------------------------------------------------------------ positions
    def visible(self, t: datetime, mag_limit: float = 12.0) -> list[dict]:
        """Comets brighter than ``mag_limit`` now (worked out at most once a minute)."""
        key = time.time() // 60
        if self._cache[0] == key and self._cache[1] == mag_limit:
            return self._cache[2]
        out = []
        for c in self.orbits:
            if c["H"] is None or c["H"] > mag_limit + 8:  # cannot get near the limit: skip the maths
                continue
            p = position(c, t)
            if p["mag"] is not None and p["mag"] <= mag_limit:
                out.append(self._brief(c, p))
        out.sort(key=lambda o: o["mag"])
        self._cache = (key, mag_limit, out)
        return out

    @staticmethod
    def _brief(c: dict, p: dict) -> dict:
        return {"id": "comet:" + c["id"], "name": c["name"], "ra": round(p["ra"], 5), "dec": round(p["dec"], 4),
                "mag": None if p["mag"] is None else round(p["mag"], 1), "r_au": round(p["r_au"], 3),
                "delta_au": round(p["delta_au"], 3), "tail_pa_deg": round(p["tail_pa_deg"], 1),
                "perihelion": c["perihelion"], "q_au": round(c["q"], 3), "e": c["e"]}

    def find(self, cid: str) -> dict | None:
        cid = cid.removeprefix("comet:").lower()
        return next((c for c in self.orbits if c["id"] == cid), None)

    def detail(self, cid: str, t: datetime, days: int = 14) -> dict | None:
        """Where it is now, how fast it moves, and its path over the coming nights (one point a day)."""
        c = self.find(cid)
        if c is None:
            return None
        p = position(c, t)
        p1 = position(c, t + timedelta(hours=1))
        motion = astro.separation_deg(p["ra"], p["dec"], p1["ra"], p1["dec"]) * 60.0
        path = []
        for d in range(0, days + 1):
            q = position(c, t + timedelta(days=d))
            path.append([round(q["ra"], 5), round(q["dec"], 4), None if q["mag"] is None else round(q["mag"], 1)])
        return {**self._brief(c, p), "motion_arcmin_h": round(motion, 2), "path": path, "path_step_days": 1}

    def search(self, query: str, t: datetime, limit: int = 20) -> list[dict]:
        q = query.strip().lower().replace(" ", "")
        if len(q) < 2:
            return []
        hits = [c for c in self.orbits if q in c["name"].lower().replace(" ", "")]
        out = [self._brief(c, position(c, t)) for c in hits[:200]]
        out.sort(key=lambda o: 99 if o["mag"] is None else o["mag"])
        return out[:limit]

    def status(self) -> dict:
        return {"orbits": len(self.orbits), "error": self.error,
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.loaded_mtime)) if self.loaded_mtime else ""}
