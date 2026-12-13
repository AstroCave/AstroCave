"""What flew through the guide camera's field: where it went on the sky, how fast, and what it probably was.

A streak found in a guide frame (guidevideo.find_streak) is put on the sky using what AstroCave already
knows: where the mount points (the guide scope looks the same way, give or take its mounting), the guide
camera's pixel scale and its orientation from PHD2's calibration (the image direction a star moves when the
mount is pulsed West is +RA, East on the sky; North pulses move stars South). The streak's two ends become
RA/Dec and alt/az, its length degrees on the sky, its direction a position angle (0 = north, 90 = east).

Then, in order:
  1. a catalogued satellite (the ~16 000 orbits the sky map uses) that was there during the exposure, moving
     along the same line: its name, NORAD number and true speed;
  2. an aircraft (the sky map's ADS-B list) there along the same line;
  3. the same streak continuing in the next frame along the same line: a satellite not in the catalogue
     (or, dotted, an aircraft), with its speed measured between the frames;
  4. a dotted or blinking streak: an aircraft's lights;
  5. otherwise, seen in one frame only: a meteor. If its line, run backwards, passes an active shower's
     radiant it is named as a member (an Orionid, a Perseid...); one that flared is more surely a meteor.
A meteor usually lasts less than the exposure, so its speed from one frame is only a lower limit.

Every streak with a sky position also gets its constellation. A shower member's entry angle (its path's angle to
the ground) is its radiant's altitude. A sporadic meteor's radiant is somewhere on its line run backwards, but one
camera cannot tell where (that needs a second station), so it gets only the most it could have been: the highest
point of that line, up to BACK_DEG behind either end (one frame does not tell which end it began at).

Positions are as good as the guide scope's alignment with the main scope (typically within a degree);
directions and speeds are better than that, since an offset moves the whole streak alike.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from . import astro

log = logging.getLogger(__name__)
AIRCRAFT_MIN_DEG_S = 0.06  # slower than this across the sky: not an aircraft (see classify)
UAP_SPEED_RATIO = 3.0  # speed changed more than this between sightings seconds apart: unexplained
FRAME_LAGS_S = (1.0, 2.0, 3.0)  # how late a guide frame may be taken as (see _satellite)
UAP_TURN_DEG = 30.0  # turned more than this between sightings: unexplained
UAP_TURN_MAX_DEG = 150.0  # ... but not straight back along its own line (jitter in where a streak's middle falls)
UAP_MIN_DEG_S = 0.02  # slower objects than this are left out (measurement error is a larger share of their motion)
UAP_NEAR_DEG = 0.15  # the new streak must start this near where the object was heading (plus 25 % of its move)

# IMO working list (major showers): code, name, (start m, d), (peak m, d), (end m, d), radiant at the peak
# RA, Dec (deg, J2000), radiant drift per day (RA, Dec deg), geocentric speed km/s
SHOWERS = [
    ("QUA", "Quadrantid", (12, 28), (1, 3), (1, 12), 230.0, 49.0, (0.8, -0.2), 41),
    ("LYR", "Lyrid", (4, 14), (4, 22), (4, 30), 271.0, 34.0, (1.1, 0.0), 49),
    ("ETA", "Eta Aquariid", (4, 19), (5, 6), (5, 28), 338.0, -1.0, (0.9, 0.4), 66),
    ("CAP", "Alpha Capricornid", (7, 3), (7, 30), (8, 15), 307.0, -10.0, (0.9, 0.3), 23),
    ("SDA", "Southern Delta Aquariid", (7, 12), (7, 30), (8, 23), 340.0, -16.0, (0.8, 0.2), 41),
    ("PER", "Perseid", (7, 17), (8, 12), (8, 24), 48.0, 58.0, (1.3, 0.2), 59),
    ("DRA", "Draconid", (10, 6), (10, 8), (10, 10), 262.0, 54.0, (0.0, 0.0), 20),
    ("STA", "Southern Taurid", (9, 10), (10, 10), (11, 20), 32.0, 9.0, (0.8, 0.3), 27),
    ("ORI", "Orionid", (10, 2), (10, 21), (11, 7), 95.0, 16.0, (0.7, 0.1), 66),
    ("NTA", "Northern Taurid", (10, 20), (11, 12), (12, 10), 58.0, 22.0, (0.8, 0.2), 29),
    ("LEO", "Leonid", (11, 6), (11, 17), (11, 30), 152.0, 22.0, (0.7, -0.4), 71),
    ("GEM", "Geminid", (12, 4), (12, 14), (12, 20), 112.0, 33.0, (1.0, -0.15), 35),
    ("URS", "Ursid", (12, 17), (12, 22), (12, 26), 217.0, 76.0, (0.0, 0.0), 33),
]
RADIANT_TOL_DEG = 5.0  # the line must pass this close to the radiant (drift and pointing errors)
GRAZING_DEG = 15.0  # a shower meteor entering below this angle to the ground skims the air: an earthgrazer
BACK_DEG = 100.0  # a meteor is seen at most about this far from its radiant
GV_DIRS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def _vec(ra_deg: float, dec_deg: float) -> np.ndarray:
    a, d = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)])


def _radec(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    return math.degrees(math.atan2(v[1], v[0])) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))


def _constellation(ra_deg: float, dec_deg: float) -> str:
    try:
        from .sky import constellation   # noqa: PLC0415 - the boundaries load on first use
        return constellation(ra_deg / 15.0, dec_deg)["name"]
    except Exception:  # noqa: BLE001 - only a label
        return ""


def describe(e: dict) -> str:
    """One line for a picture's metadata: what it was, where, how fast, which way, how it entered the air."""
    parts = [str(e.get("label") or e.get("kind") or "streak")]
    if e.get("constellation"):
        parts.append(f"in {e['constellation']}")
    if e.get("speed_deg_s") is not None:
        parts.append(f"{e['speed_deg_s']:g} deg/s")
    elif e.get("speed_min_deg_s") is not None:
        parts.append(f"at least {e['speed_min_deg_s']:g} deg/s")
    if e.get("direction_known") and e.get("pa_deg") is not None:
        parts.append(f"moving PA {e['pa_deg']:g} deg on the sky")
    en, most = e.get("entry"), e.get("entry_most")
    if en:
        parts.append(f"entered the air {en['angle_deg']:g} deg to the ground heading "
                     f"{GV_DIRS[round(en['heading_az'] / 45) % 8]}" + (" (earthgrazer)" if en.get("grazing") else ""))
    elif most:
        parts.append(f"entered the air at most {most['max_deg']:g} deg to the ground (one camera cannot tell more)")
    if e.get("utc"):
        parts.append(str(e["utc"]))
    return "; ".join(parts)


def brief(e: dict) -> str:
    """At most 68 characters (a FITS card's text): time, what, where, speed, entry angle."""
    utc = str(e.get("utc") or "")
    parts = [utc[11:19] + "Z" if len(utc) >= 19 else ""]
    sh = e.get("shower") or {}
    kind = str(e.get("kind") or "streak")
    what = {"satellite": (e.get("satellite") or {}).get("name"), "aircraft": (e.get("aircraft") or {}).get("callsign")}
    parts.append(f"{kind} {sh['code']}" if sh else (f"{kind} {what[kind]}" if what.get(kind) else kind))
    if e.get("constellation"):
        parts.append(str(e["constellation"]))
    sp = e.get("speed_deg_s", e.get("speed_min_deg_s"))
    if sp is not None:
        parts.append(f"{'' if 'speed_deg_s' in e else '>'}{sp:g}d/s")
    if e.get("entry"):
        parts.append(f"entry {e['entry']['angle_deg']:g}d")
    elif e.get("entry_most"):
        parts.append(f"entry <={e['entry_most']['max_deg']:g}d")
    return " ".join(p for p in parts if p)[:68]


def _sep(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(np.dot(a, b))))


def _offset(ra_deg: float, dec_deg: float, pa_deg: float, dist_deg: float) -> np.ndarray:
    """The point ``dist_deg`` from (ra, dec) in direction ``pa_deg`` (east of north), as a unit vector."""
    d, a, p, r = map(math.radians, (dec_deg, ra_deg, pa_deg, dist_deg))
    d2 = math.asin(math.sin(d) * math.cos(r) + math.cos(d) * math.sin(r) * math.cos(p))
    a2 = a + math.atan2(math.sin(p) * math.sin(r) * math.cos(d), math.cos(r) - math.sin(d) * math.sin(d2))
    return _vec(math.degrees(a2), math.degrees(d2))


def position_angle(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Direction from point 1 to point 2 on the sky, degrees east of north."""
    a1, d1, a2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    y = math.sin(a2 - a1) * math.cos(d2)
    x = math.cos(d1) * math.sin(d2) - math.sin(d1) * math.cos(d2) * math.cos(a2 - a1)
    return math.degrees(math.atan2(y, x)) % 360.0


def active_showers(t: datetime) -> list[dict]:
    """The showers active on ``t``, each with its radiant moved along its drift to that date."""
    out = []
    for code, name, start, peak, end, ra, dec, drift, v in SHOWERS:
        y = t.year
        def day(md: tuple[int, int], year: int) -> datetime:
            return datetime(year, md[0], md[1], tzinfo=timezone.utc)
        # a shower over New Year: its dates belong to the season around t
        for yy in (y - 1, y, y + 1):
            s, e = day(start, yy), day(end, yy)
            if e < s:
                e = day(end, yy + 1)
            if s <= t <= e + timedelta(days=1):
                p = day(peak, yy if peak >= start else yy + 1)
                dd = (t - p).total_seconds() / 86400.0
                out.append({"code": code, "name": name, "ra": (ra + drift[0] * dd) % 360.0, "dec": dec + drift[1] * dd,
                            "speed_kms": v, "days_from_peak": round(dd, 1)})
                break
    return out


def shower_member(start: np.ndarray, end: np.ndarray, t: datetime) -> dict | None:
    """The active shower whose radiant lies on this streak's line, behind its start (either end: one frame
    does not tell which end it began at). None for a sporadic meteor."""
    n = np.cross(start, end)
    if np.linalg.norm(n) < 1e-12:
        return None
    n = n / np.linalg.norm(n)
    best = None
    for sh in active_showers(t):
        r = _vec(sh["ra"], sh["dec"])
        off = abs(math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(r, n)))))))
        if off > RADIANT_TOL_DEG:
            continue
        # behind one end: the radiant is not between the two ends, and the streak points away from it
        d_s, d_e, length = _sep(r, start), _sep(r, end), _sep(start, end)
        if min(d_s, d_e) + length <= max(d_s, d_e) + 0.5 and max(d_s, d_e) < 100:
            if best is None or off < best["off_deg"]:
                best = {**sh, "off_deg": round(off, 1), "from_radiant_deg": round(min(d_s, d_e), 1),
                        "moving_away_from": "start" if d_s < d_e else "end"}
    return best


@dataclass
class Geometry:
    """How guide frame pixels (the view's JPEG) map to the sky."""
    width: int  # JPEG pixels
    height: int
    k: float  # camera pixels per JPEG pixel
    scale: float  # arcsec per camera pixel
    x_angle: float  # PHD2: image direction of +RA (deg, image coordinates, y down)
    y_angle: float  # PHD2: image direction of -Dec
    ra0: float  # where the scope points (deg)
    dec0: float
    wcs: dict | None = None  # a plate solve of the guide picture itself (see solved_wcs): used instead of the above

    def radec(self, x: float, y: float) -> tuple[float, float]:
        if self.wcs:
            w = self.wcs
            sx, sy = w["w"] / self.width, w["h"] / self.height   # solved at another size: scale the pixels
            # ASTAP numbers a JPEG's rows from the bottom (FITS order): row 0 at the top is its y = h. Checked:
            # a guide picture and PHD2's FITS of the same moment solve with y flipped
            # between them, and with this a night's streaks lay on Starlink and Kuiper tracks within 0.3 deg.
            dx = (x * sx + 1.0) - w["crpix1"]
            dy = (w["h"] - y * sy) - w["crpix2"]
            cd = w["cd"]
            east, north = cd[0] * dx + cd[1] * dy, cd[2] * dx + cd[3] * dy
        else:
            dx, dy = (x - self.width / 2) * self.k, (y - self.height / 2) * self.k
            ex = (math.cos(math.radians(self.x_angle)), math.sin(math.radians(self.x_angle)))
            ey = (math.cos(math.radians(self.y_angle)), math.sin(math.radians(self.y_angle)))
            east = (dx * ex[0] + dy * ex[1]) * self.scale / 3600.0
            north = -(dx * ey[0] + dy * ey[1]) * self.scale / 3600.0
        # tangent plane at the pointing
        c = _vec(self.ra0, self.dec0)
        e = np.array([-math.sin(math.radians(self.ra0)), math.cos(math.radians(self.ra0)), 0.0])
        nn = np.cross(c, e)
        return _radec(c + math.radians(east) * e + math.radians(north) * nn)

    def radius_deg(self) -> float:
        if self.wcs:
            cd = self.wcs["cd"]
            per_px = math.sqrt(abs(cd[0] * cd[3] - cd[1] * cd[2]))
            return math.hypot(self.wcs["w"], self.wcs["h"]) / 2 * per_px
        return math.hypot(self.width, self.height) / 2 * self.k * self.scale / 3600.0


def solved_wcs(solution: dict, size: tuple[int, int], t: datetime) -> dict | None:
    """A plate solve of a guide picture (center.astap_solver's dict: J2000 centre and CD matrix) as the map
    Geometry uses: its centre precessed to the date (the satellites are worked out in the equator of date).

    A map from PHD2's calibration angles can come out mirrored and some 20-30 deg turned against the sky (then
    almost no streaks get named); the guide picture's own solve is the truth."""
    cd = solution.get("cd")
    if not solution.get("solved") or not cd or len(cd) != 4:
        return None
    ra_h, dec = astro.precess_from_j2000(float(solution["ra_deg"]) / 15.0, float(solution["dec_deg"]), t)
    w, h = int(size[0]), int(size[1])
    return {"crval1": round(ra_h * 15.0, 6), "crval2": round(dec, 6), "crpix1": (w + 1) / 2.0, "crpix2": (h + 1) / 2.0,
            "cd": [float(v) for v in cd], "w": w, "h": h, "utc": t.strftime("%Y-%m-%dT%H:%M:%SZ")}


class TransientClassifier:
    """Puts streaks on the sky and says what they probably were (see the module notes)."""

    def __init__(self, traffic=None, site: Callable[[], tuple[float, float]] | None = None) -> None:
        self.traffic, self.site = traffic, site
        self._last: dict | None = None  # the last streak not yet explained, to join with the next frame's

    # ----------------------------------------------------------- the sky
    def geometry(self, info: dict, size: tuple[int, int], pointing: dict) -> Geometry | None:
        cal, scale = info.get("cal") or {}, info.get("pixel_scale")
        src_w = info.get("src_width")
        wcs = info.get("wcs")
        if isinstance(wcs, dict) and all(k in wcs for k in ("crval1", "crval2", "crpix1", "crpix2", "cd", "w", "h")):
            k = float(src_w) / size[0] if isinstance(src_w, (int, float)) and src_w else 1.0
            return Geometry(size[0], size[1], k, float(scale or 0.0), 0.0, 0.0, float(wcs["crval1"]),
                            float(wcs["crval2"]), wcs)
        if not isinstance(scale, (int, float)) or scale <= 0 or not pointing or "ra_hours" not in pointing:
            return None
        xa, ya = cal.get("xAngle"), cal.get("yAngle")
        if not isinstance(xa, (int, float)) or not isinstance(ya, (int, float)):
            return None
        k = float(src_w) / size[0] if isinstance(src_w, (int, float)) and src_w else 1.0
        return Geometry(size[0], size[1], k, float(scale), float(xa), float(ya), float(pointing["ra_hours"]) * 15.0,
                        float(pointing["dec_deg"]))

    def _altaz(self, ra: float, dec: float, t: datetime) -> tuple[float, float] | None:
        if not self.site:
            return None
        try:
            lat, lon = self.site()
        except Exception:  # noqa: BLE001 - no site: no alt/az
            return None
        return astro.altaz(astro.hour_angle(t, lon, ra / 15.0), dec, lat)

    # ------------------------------------------------------------ public
    def classify(self, ev: dict, info: dict, size: tuple[int, int], pointing: dict, t_unix: float) -> dict:
        """``ev``: the streak (JPEG pixels: x0, y0, x1, y1, and its profile). Returns what is known about it;
        an ``update`` entry names an earlier event this one continues (to re-label it)."""
        exp_s = max(0.05, float(info.get("exposure_ms") or 1000) / 1000.0)
        t_end = datetime.fromtimestamp(t_unix, timezone.utc)   # the frame was fetched just after it ended
        t_mid = t_end - timedelta(seconds=exp_s / 2)
        out: dict = {"exposure_s": round(exp_s, 2), "dashed": bool(ev.get("dashed")), "flare": bool(ev.get("flare")),
                     "touches_edge": bool(ev.get("touches_edge"))}
        g = self.geometry(info, size, pointing)
        if g is None:
            out.update(kind="unknown", label="streak (no sky position: PHD2 not calibrated or mount position unknown)")
            return out
        out["sky_map"] = "plate solve" if g.wcs else "PHD2 calibration"
        (ra1, de1), (ra2, de2) = g.radec(ev["x0"], ev["y0"]), g.radec(ev["x1"], ev["y1"])
        v1, v2 = _vec(ra1, de1), _vec(ra2, de2)
        length = _sep(v1, v2)
        pa = position_angle(ra1, de1, ra2, de2)
        out.update(start={"ra_h": round(ra1 / 15, 4), "dec": round(de1, 3)}, end={"ra_h": round(ra2 / 15, 4), "dec": round(de2, 3)},
                   length_deg=round(length, 3), pa_deg=round(pa % 180.0, 1), direction_known=False)
        for key, (ra, de) in (("start", (ra1, de1)), ("end", (ra2, de2))):
            out[key]["con"] = _constellation(ra, de)   # a fireball report asks where it began and ended
            aa = self._altaz(ra, de, t_mid)
            if aa:
                out[key].update(alt=round(aa[0], 2), az=round(aa[1], 2))
        out["constellation"] = _constellation(*_radec(v1 + v2))
        out["whole_trail"] = not ev.get("touches_edge")
        speed_min = length / exp_s
        line = {"v1": v1, "v2": v2, "t": t_unix, "pa": pa, "mid": _vec(*_radec(v1 + v2))}

        sat = self._satellite(g, v1, v2, t_mid, exp_s)
        if sat:
            out.update(kind="satellite", label=f"satellite {sat['name']}", satellite=sat,
                       speed_deg_s=sat["speed_deg_s"], pa_deg=sat["pa_deg"], direction_known=True)
            self._last = None
            return out
        plane = self._aircraft(v1, v2, t_mid, exp_s)
        if plane:
            out.update(kind="aircraft", label=f"aircraft {plane['callsign'] or plane['id']}", aircraft=plane,
                       speed_deg_s=plane["speed_deg_s"], pa_deg=plane["pa_deg"], direction_known=True)
            self._last = None
            return out
        prev = self._last
        frame_speed = length / exp_s if not ev.get("touches_edge") else None   # the streak's own: deg/s in the frame
        line["frame_speed"] = frame_speed
        uap = None if ev.get("dashed") else self._uap_turn(prev, line, t_unix, exp_s)
        if uap:
            out.update(uap)
            self._last = {**line, "dashed": ev.get("dashed"), "speed": uap["speed_deg_s"], "pa_dir": uap["pa_deg"],
                          "sightings": (prev or {}).get("sightings", 1) + 1}
            return out
        if prev and 0 < t_unix - prev["t"] <= 4 * exp_s + 6 and self._continues(prev, line):
            dt = t_unix - prev["t"]
            speed = _sep(prev["mid"], line["mid"]) / dt
            pra, pde = _radec(prev["mid"])
            nra, nde = _radec(line["mid"])
            pa_dir = position_angle(pra, pde, nra, nde)
            blinking = bool(ev.get("dashed") or prev.get("dashed"))
            if blinking and frame_speed:
                # a blinking aircraft's dashes can move its streak's middle back and forth (0.006-0.3 deg/s
                # between sightings, the direction flipping); the streak's own length over the exposure was a steady
                # 0.19-0.3 deg/s. For blinking lights the streak itself gives the speed, and the direction stays
                if prev.get("pa_dir") is not None and abs((pa_dir - prev["pa_dir"] + 180) % 360 - 180) > 90:
                    pa_dir = prev["pa_dir"]
                speed = max(speed, frame_speed)   # a glint lights only part of the streak: then the middles' speed
            kind = "aircraft" if ev.get("dashed") or prev.get("dashed") else "satellite"
            label = ("aircraft (blinking lights, not in the ADS-B list)" if kind == "aircraft"
                     else "satellite not in the catalogue (seen in two frames)")
            ends = min(_sep(prev["v1"], line["v1"]) + _sep(prev["v2"], line["v2"]),
                       _sep(prev["v1"], line["v2"]) + _sep(prev["v2"], line["v1"]))
            if ends < 0.03:   # the same streak in the same place: a light or a reflection, not something in the sky
                kind, label = "static", "not moving: a light or a reflection near the scope, not in the sky"
            elif not blinking and prev.get("speed") and max(speed, prev["speed"]) > UAP_MIN_DEG_S \
                    and self._frames_agree(prev, frame_speed, speed) \
                    and max(speed, prev["speed"]) / max(min(speed, prev["speed"]), 1e-6) > UAP_SPEED_RATIO:
                # an object that suddenly moves faster, or against how normal craft move, gets a UAP label. Satellites keep their speed; aircraft change it
                # slowly; a jump this size between sightings seconds apart is not explained by either
                change = speed / prev["speed"]
                kind = "uap"
                label = (f"UAP: unexplained motion ({'sped up' if change > 1 else 'slowed'} "
                         f"{max(change, 1 / change):.1f}x in {dt:.0f} s)")
            elif kind == "aircraft" and speed < AIRCRAFT_MIN_DEG_S:
                # "aircraft (blinking lights)" at 0.012-0.03 deg/s near the GEO belt: no aircraft is that
                # slow seen from the ground (at 10 km and 40 deg up, 250 km/h is 0.1 deg/s); a blinking object that
                # slow is a tumbling satellite or rocket body glinting in the sunlight
                kind, label = "satellite", "tumbling satellite or rocket body (glinting; not in the catalogue)"
            out.update(kind=kind, label=label, speed_deg_s=round(speed, 3), pa_deg=round(pa_dir, 1),
                       direction_known=True, update={"id": prev.get("id"), "kind": kind, "label": label,
                                                     "speed_deg_s": round(speed, 3), "pa_deg": round(pa_dir, 1),
                                                     "direction_known": True})
            self._last = {**line, "dashed": ev.get("dashed"), "speed": speed, "pa_dir": pa_dir,
                          "sightings": prev.get("sightings", 1) + 1}
            return out
        self._last = {**line, "dashed": ev.get("dashed")}
        if ev.get("dashed"):
            out.update(kind="aircraft", label="aircraft (blinking lights)", speed_min_deg_s=round(speed_min, 3))
            return out
        sh = shower_member(v1, v2, t_mid)
        out["speed_min_deg_s"] = round(speed_min, 3)
        if sh:
            # it moved away from the radiant: the end nearer the radiant is where it began
            a, b = ((ra1, de1), (ra2, de2)) if sh["moving_away_from"] == "start" else ((ra2, de2), (ra1, de1))
            out.update(kind="meteor", label=f"meteor: {sh['name']} ({sh['code']})", shower=sh,
                       pa_deg=round(position_angle(*a, *b), 1), direction_known=True)
            entry = self.entry(sh, t_mid)
            if entry:
                out["entry"] = entry
        elif ev.get("flare"):
            out.update(kind="meteor", label="meteor (sporadic; it flared)")
        else:
            out.update(kind="meteor?", label="meteor, or a satellite not in the catalogue (one frame only)")
        if not sh:
            most = self.entry_most(v1, v2, t_mid)
            if most:
                out["entry_most"] = most
        return out

    def entry_most(self, v1: np.ndarray, v2: np.ndarray, t: datetime) -> dict | None:
        """The steepest a sporadic meteor could have entered the air: its radiant is on its line, behind one end
        (up to BACK_DEG), and its entry angle is that radiant's altitude, so the line's highest point above the
        horizon there is the most it could be. None without a site, or with that whole stretch below the horizon."""
        n = np.cross(v1, v2)
        if np.linalg.norm(n) < 1e-12 or not self.site:
            return None
        n = n / np.linalg.norm(n)
        w = np.cross(n, v1)   # from the start towards the end
        length = _sep(v1, v2)
        best = None
        for th in [*np.arange(-BACK_DEG, 0.0, 1.0), *np.arange(length + 1.0, length + BACK_DEG + 1.0, 1.0)]:
            r = math.radians(th)
            aa = self._altaz(*_radec(v1 * math.cos(r) + w * math.sin(r)), t)
            if aa and aa[0] > 0 and (best is None or aa[0] > best):
                best = aa[0]
        if best is None:
            return None
        return {"max_deg": round(best, 1), "grazing_only": best < GRAZING_DEG,
                "why": "one camera: the radiant is somewhere on this line, behind the meteor; a second station "
                       "would pin it down"}

    def entry(self, sh: dict, t: datetime) -> dict | None:
        """How a shower meteor came into the air: every member flies in from its radiant, so its path's angle
        to the ground is the radiant's altitude (to a degree or two: the meteor burns up to a few hundred km
        away, where "the ground" tilts a little). It travels away from the radiant's azimuth. Below 15 deg it
        grazes the atmosphere: long, slow-looking trails. None without a site, or with the radiant below the
        horizon (no member could be seen then). A sporadic meteor's path needs a second station."""
        aa = self._altaz(sh["ra"], sh["dec"], t)
        if not aa or aa[0] <= 0:
            return None
        alt, az = aa
        return {"angle_deg": round(alt, 1), "radiant_alt": round(alt, 1), "radiant_az": round(az % 360, 1),
                "heading_az": round((az + 180) % 360, 1), "grazing": alt < GRAZING_DEG}

    def remember_id(self, eid: str) -> None:
        """The id the last streak was stored under (so the next frame's can re-label it)."""
        if self._last is not None:
            self._last["id"] = eid

    # ----------------------------------------------------------- helpers
    @staticmethod
    def _frames_agree(prev: dict, frame_speed: float | None, speed: float) -> bool:
        """A speed jump counts only when the streaks' own lengths show it too (both whole in the frame, their
        speeds differing as much): a jump seen only in where the streaks' middles fell is measurement, not motion."""
        a, b = prev.get("frame_speed"), frame_speed
        if not a or not b:
            return False
        return max(a, b) / max(min(a, b), 1e-6) > UAP_SPEED_RATIO and (b > a) == (speed > prev["speed"])

    @staticmethod
    def _uap_turn(prev: dict | None, line: dict, t_unix: float, exp_s: float) -> dict | None:
        """A sharp turn: an object whose motion was established (seen moving along a line, ``prev`` has its speed
        and direction) starts a new streak right where it was heading to be, but in a direction more than UAP_TURN_DEG
        away. Satellites move in straight lines and aircraft turn slowly; this is "unexplained", nothing more."""
        if not prev or not prev.get("speed") or prev["speed"] < UAP_MIN_DEG_S / 4 or prev.get("dashed"):
            return None   # blinking lights: their streaks' middles jump about, no turn can be told
        dt = t_unix - prev["t"]
        if not 0 < dt <= 4 * exp_s + 6:
            return None
        pra, pde = _radec(prev["mid"])
        # where it should be now, on its line: the previous middle moved on by speed x time along its direction
        ahead = _offset(pra, pde, prev["pa_dir"], prev["speed"] * dt)
        d1, d2 = _sep(ahead, line["v1"]), _sep(ahead, line["v2"])
        start, end = (line["v1"], line["v2"]) if d1 <= d2 else (line["v2"], line["v1"])
        if min(d1, d2) > UAP_NEAR_DEG + 0.25 * prev["speed"] * dt:
            return None   # not where it was heading: another object
        sra, sde = _radec(start)
        era, ede = _radec(end)
        pa_new = position_angle(sra, sde, era, ede)
        turn = abs((pa_new - prev["pa_dir"] + 180) % 360 - 180)
        if turn < UAP_TURN_DEG or turn > UAP_TURN_MAX_DEG:
            return None   # near 180: back along its own line, which is how measurement jitter looks, not a turn
        speed = _sep(start, end) / max(exp_s, 0.05)
        return {"kind": "uap", "label": f"UAP: unexplained motion (turned {turn:.0f} deg in {dt:.0f} s)",
                "speed_deg_s": round(speed, 3), "pa_deg": round(pa_new, 1), "direction_known": True,
                "uap": {"turn_deg": round(turn, 1), "seconds": round(dt, 1), "speed_before_deg_s": round(prev["speed"], 3)},
                "update": {"id": prev.get("id"), "kind": "uap", "label": f"UAP: unexplained motion (turned {turn:.0f} deg)"}}

    @staticmethod
    def _continues(prev: dict, line: dict) -> bool:
        n = np.cross(prev["v1"], prev["v2"])
        if np.linalg.norm(n) < 1e-12:
            return False
        n = n / np.linalg.norm(n)
        off = abs(math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(line["mid"], n)))))))
        dpa = abs((line["pa"] - prev["pa"] + 90) % 180 - 90)
        return off < 0.3 and dpa < 15   # not moving at all is caught after: a light near the scope

    def _match(self, alt: np.ndarray, az: np.ndarray, v1: np.ndarray, v2: np.ndarray, t_mid: datetime
               ) -> tuple[int, float, float, float] | None:
        """The object (rows of alt/az at start, middle, end of the exposure) moving along the streak's line
        near it: (row, distance from the line deg, direction difference deg, speed deg/s)."""
        site = self.site() if self.site else None
        if site is None:
            return None
        lat, lon = site

        def to_eq(a: np.ndarray, z: np.ndarray) -> np.ndarray:
            # alt/az -> RA/Dec unit vectors (equator of date), for arrays
            ar, zr, p = np.radians(a), np.radians(z), math.radians(lat)
            sd = np.sin(ar) * math.sin(p) + np.cos(ar) * math.cos(p) * np.cos(zr)
            dec = np.arcsin(np.clip(sd, -1, 1))
            ha = np.arctan2(-np.sin(zr) * np.cos(ar), np.sin(ar) * math.cos(p) - np.cos(ar) * math.sin(p) * np.cos(zr))
            ra = np.radians(astro.lst_hours(t_mid, lon) * 15.0) - ha
            return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)

        p0, pm, p1 = to_eq(alt[:, 0], az[:, 0]), to_eq(alt[:, 1], az[:, 1]), to_eq(alt[:, 2], az[:, 2])
        mid = v1 + v2
        mid = mid / np.linalg.norm(mid)
        half = _sep(v1, v2) / 2
        near = np.degrees(np.arccos(np.clip(pm @ mid, -1, 1))) < half + 2.0
        near &= alt[:, 1] > 0
        if not near.any():
            return None
        n = np.cross(v1, v2)
        n = n / max(np.linalg.norm(n), 1e-12)
        best = None
        for i in np.nonzero(near)[0]:
            off = abs(math.degrees(math.asin(max(-1.0, min(1.0, float(pm[i] @ n))))))
            d = p1[i] - p0[i]
            if np.linalg.norm(d) < 1e-9:
                continue
            s = v2 - v1
            cosang = abs(float(d @ s)) / (np.linalg.norm(d) * np.linalg.norm(s))
            dang = math.degrees(math.acos(min(1.0, cosang)))
            if off < 1.0 and dang < 12.0 and (best is None or off + dang / 12 < best[1] + best[2] / 12):
                best = (int(i), off, dang, _sep(p0[i], p1[i]))
        return best

    def _times(self, t_mid: datetime, exp_s: float) -> list[datetime]:
        return [t_mid - timedelta(seconds=exp_s / 2), t_mid, t_mid + timedelta(seconds=exp_s / 2)]

    def _satellite(self, g: Geometry, v1, v2, t_mid: datetime, exp_s: float) -> dict | None:
        tr = self.traffic
        if tr is None:
            return None
        # the frame reaches AstroCave a second or two after it ended (PHD2 saves it, then it is
        # fetched): streaks lie on their satellites' tracks 1.5-2 s before the time it was taken as
        # having. Each lag is tried; the best match wins.
        lags = [0.0, *FRAME_LAGS_S]
        times = [t for lag in lags for t in self._times(t_mid - timedelta(seconds=lag), exp_s)]
        try:
            res = tr.sat_altaz(times)
        except Exception as exc:  # noqa: BLE001 - no orbits: not identified
            log.debug("satellite match: %s", exc)
            return None
        if res is None:
            return None
        alt_all, az_all, lit_all = res
        best = None
        for j, lag in enumerate(lags):
            cols = slice(3 * j, 3 * j + 3)
            m = self._match(alt_all[:, cols], az_all[:, cols], v1, v2, t_mid - timedelta(seconds=lag))
            if m is not None and (best is None or m[1] + m[2] / 12 < best[1][1] + best[1][2] / 12):
                best = (j, m)
        if best is None:
            return None
        j, (i, off, dang, sep) = best
        cols = slice(3 * j, 3 * j + 3)
        alt, az, lit = alt_all[:, cols], az_all[:, cols], lit_all[:, cols]
        tt = times[3 * j:3 * j + 3]
        names, ids, groups = (getattr(tr, a, None) or [] for a in ("_sat_names", "_sat_ids", "_sat_groups"))
        name = names[i] if i < len(names) else "?"
        norad = ids[i] if i < len(ids) else ""
        group = groups[i] if i < len(groups) else ""
        ra0, de0 = _radec(self._eq(alt[i, 0], az[i, 0], tt[0]))
        ra1, de1 = _radec(self._eq(alt[i, 2], az[i, 2], tt[2]))
        return {"name": name, "norad": norad, "group": group, "sunlit": bool(lit[i, 1]),
                "speed_deg_s": round(sep / exp_s, 3), "pa_deg": round(position_angle(ra0, de0, ra1, de1), 1),
                "off_line_deg": round(off, 2), "angle_diff_deg": round(dang, 1), "lag_s": lags[j],
                "alt": round(float(alt[i, 1]), 1), "az": round(float(az[i, 1]), 1)}

    def _eq(self, alt: float, az: float, t: datetime) -> np.ndarray:
        lat, lon = self.site() if self.site else (0.0, 0.0)
        a, z, p = math.radians(alt), math.radians(az), math.radians(lat)
        dec = math.asin(math.sin(a) * math.sin(p) + math.cos(a) * math.cos(p) * math.cos(z))
        ha = math.atan2(-math.sin(z) * math.cos(a), math.sin(a) * math.cos(p) - math.cos(a) * math.sin(p) * math.cos(z))
        ra = math.radians(astro.lst_hours(t, lon) * 15.0) - ha
        return np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])

    def _aircraft(self, v1, v2, t_mid: datetime, exp_s: float) -> dict | None:
        tr = self.traffic
        planes = list(getattr(tr, "aircraft", None) or []) if tr is not None else []
        if not planes:
            return None
        times = self._times(t_mid, exp_s)
        try:
            res = tr.plane_altaz(times, planes)
        except Exception as exc:  # noqa: BLE001
            log.debug("aircraft match: %s", exc)
            return None
        if res is None:
            return None
        alt, az, dist = res
        m = self._match(alt, az, v1, v2, t_mid)
        if m is None:
            return None
        i, off, dang, sep = m
        p = planes[i]
        ra0, de0 = _radec(self._eq(alt[i, 0], az[i, 0], times[0]))
        ra1, de1 = _radec(self._eq(alt[i, 2], az[i, 2], times[2]))
        return {"id": p.get("id", ""), "callsign": (p.get("callsign") or "").strip(), "alt_m": p.get("alt_m"),
                "distance_km": round(float(dist[i, 1]), 1), "speed_deg_s": round(sep / exp_s, 3),
                "pa_deg": round(position_angle(ra0, de0, ra1, de1), 1), "off_line_deg": round(off, 2)}
