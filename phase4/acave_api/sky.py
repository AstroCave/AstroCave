"""Sky atlas: search the catalogue, where objects are now and tonight, data for the page's sky map.

The catalogue (data/catalog.json, built by tools/build_sky.py from OpenNGC and d3-celestial; see
data/ATTRIBUTION.md) holds J2000 coordinates. Visibility uses the mount's site (GEOGRAPHIC_COORD) and
the Pi's clock; gotos precess to the equinox of date (MountService.goto with j2000=True).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import astro
from .files import write_atomic

DATA = Path(__file__).parent / "data" / "catalog.json"
BOUNDS = Path(__file__).parent / "data" / "constellations.bounds.json"
CON_NAMES = dict(x.split(":") for x in (
    "And:Andromeda Ant:Antlia Aps:Apus Aqr:Aquarius Aql:Aquila Ara:Ara Ari:Aries Aur:Auriga Boo:Boötes Cae:Caelum "
    "Cam:Camelopardalis Cnc:Cancer CVn:Canes_Venatici CMa:Canis_Major CMi:Canis_Minor Cap:Capricornus Car:Carina "
    "Cas:Cassiopeia Cen:Centaurus Cep:Cepheus Cet:Cetus Cha:Chamaeleon Cir:Circinus Col:Columba Com:Coma_Berenices "
    "CrA:Corona_Australis CrB:Corona_Borealis Crv:Corvus Crt:Crater Cru:Crux Cyg:Cygnus Del:Delphinus Dor:Dorado "
    "Dra:Draco Equ:Equuleus Eri:Eridanus For:Fornax Gem:Gemini Gru:Grus Her:Hercules Hor:Horologium Hya:Hydra "
    "Hyi:Hydrus Ind:Indus Lac:Lacerta Leo:Leo LMi:Leo_Minor Lep:Lepus Lib:Libra Lup:Lupus Lyn:Lynx Lyr:Lyra "
    "Men:Mensa Mic:Microscopium Mon:Monoceros Mus:Musca Nor:Norma Oct:Octans Oph:Ophiuchus Ori:Orion Pav:Pavo "
    "Peg:Pegasus Per:Perseus Phe:Phoenix Pic:Pictor Psc:Pisces PsA:Piscis_Austrinus Pup:Puppis Pyx:Pyxis "
    "Ret:Reticulum Sge:Sagitta Sgr:Sagittarius Sco:Scorpius Scl:Sculptor Sct:Scutum Ser:Serpens Sex:Sextans "
    "Tau:Taurus Tel:Telescopium Tri:Triangulum TrA:Triangulum_Australe Tuc:Tucana UMa:Ursa_Major UMi:Ursa_Minor "
    "Vel:Vela Vir:Virgo Vol:Volans Vul:Vulpecula").split())
_bounds: list[tuple[str, list[list[tuple[float, float]]]]] | None = None


def _inside(x: float, y: float, ring: list[tuple[float, float]]) -> bool:
    c, n = False, len(ring)
    for i in range(n):
        (x1, y1), (x2, y2) = ring[i], ring[i - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


def _unwrap(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Longitudes made continuous (an outline across RA 180 deg jumps by 360); an outline round a pole, which then
    does not close, is closed over the pole."""
    out = [ring[0]]
    for x, y in ring[1:]:
        px = out[-1][0]
        x += 360.0 * round((px - x) / 360.0)
        out.append((x, y))
    gap = out[-1][0] - out[0][0]
    if abs(gap) > 180.0:   # round a pole: close it over the pole on the side its points are
        pole = 90.0 if sum(y for _, y in out) > 0 else -90.0
        out += [(out[-1][0], pole), (out[0][0], pole)]
    return out


def constellation(ra_hours: float, dec_deg: float) -> dict:
    """The IAU constellation a J2000 position lies in (d3-celestial's J2000 boundaries)."""
    global _bounds
    if _bounds is None:
        _bounds = []
        for f in json.loads(BOUNDS.read_text())["features"]:
            g = f["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            _bounds.append((f["id"], [_unwrap([(float(a), float(b)) for a, b in poly[0]]) for poly in polys]))
    ra, dec_deg = ra_hours * 15.0, max(-89.999, min(89.999, dec_deg))
    for cid, polys in _bounds:
        for ring in polys:
            if any(_inside(x, dec_deg, ring) for x in (ra - 720.0, ra - 360.0, ra, ra + 360.0, ra + 720.0)):
                return {"id": cid, "name": CON_NAMES.get(cid, cid).replace("_", " ")}
    return {"id": "", "name": ""}


def galactic(ra_hours: float, dec_deg: float) -> tuple[float, float]:
    """J2000 RA/Dec -> galactic longitude l, latitude b (deg)."""
    ra, dec = math.radians(ra_hours * 15.0), math.radians(dec_deg)
    rp, dp, l_ncp = math.radians(192.85948), math.radians(27.12825), math.radians(122.93192)
    sb = math.sin(dec) * math.sin(dp) + math.cos(dec) * math.cos(dp) * math.cos(ra - rp)
    b = math.asin(max(-1.0, min(1.0, sb)))
    y = math.cos(dec) * math.sin(ra - rp)
    x = math.sin(dec) * math.cos(dp) - math.cos(dec) * math.sin(dp) * math.cos(ra - rp)
    return (math.degrees(l_ncp - math.atan2(y, x)) % 360.0, math.degrees(b))


def _norm(s: str) -> str:
    """'M 31' / 'm31' / 'NGC 0224' / 'ngc224' -> comparable keys."""
    s = re.sub(r"[\s\-_]+", "", s.lower())
    return re.sub(r"(?<=[a-z])0+(?=\d)", "", s)


class SkyCatalog:
    def __init__(self, path: Path = DATA) -> None:
        self.objects: list[dict] = json.loads(path.read_text()) if path.exists() else []
        self.by_id = {o["id"]: o for o in self.objects}
        self._keys = [(o, [_norm(n) for n in [o["name"], *o["aliases"]]], [c.lower() for c in o["common"]])
                      for o in self.objects]

    def search(self, query: str, limit: int = 20) -> list[dict]:
        q = query.strip()
        if not q:
            return []
        nq, lq = _norm(q), q.lower()
        scored = []
        for o, keys, common in self._keys:
            score = None
            if nq in keys:
                score = 0
            elif any(c == lq for c in common):
                score = 1
            elif any(k.startswith(nq) for k in keys):
                score = 2 + min(len(k) for k in keys if k.startswith(nq)) / 100
            elif any(lq in c for c in common):
                score = 3
            if score is not None:
                bright = o["mag"] if o["mag"] is not None else 15.0
                scored.append((score, 0 if o["name"].startswith("M ") else 1, bright, o["name"], o))
        scored.sort(key=lambda t: t[:4])
        return [t[4] for t in scored[:limit]]

    def get(self, oid: str) -> dict | None:
        o = self.by_id.get(oid)
        if o is None:  # also accept "M 31", "NGC224", ...
            hits = self.search(oid, 1)
            o = hits[0] if hits and _norm(oid) in [_norm(n) for n in [hits[0]["name"], *hits[0]["aliases"]]] else None
        return o

    def nearest(self, ra_hours: float, dec_deg: float, radius_deg: float) -> dict | None:
        """The most prominent deep-sky object within ``radius_deg`` of a position (e.g. a plate-solved centre)."""
        best = None
        for o in self.objects:
            if o["type"] == "star":
                continue
            sep = astro.separation_deg(ra_hours, dec_deg, o["ra"], o["dec"])
            if sep > radius_deg:
                continue
            t = self.tier(o)
            rank = (0 if o["name"].startswith("M ") else 1, t if t is not None else 9, sep)
            if best is None or rank < best[0]:
                best = (rank, o)
        return best[1] if best else None

    def around(self, ra_hours: float, dec_deg: float, radius_deg: float, limit: int = 12) -> list[dict]:
        """Catalogued objects (deep sky and named stars) within ``radius_deg``, nearest first, with separations."""
        out = []
        for o in self.objects:
            if abs(o["dec"] - dec_deg) > radius_deg:
                continue
            sep = astro.separation_deg(ra_hours, dec_deg, o["ra"], o["dec"])
            if sep <= radius_deg:
                out.append((sep, o))
        out.sort(key=lambda t: t[0])
        return [{"id": o["id"], "name": o["name"], "type": o["type"], "mag": o["mag"], "size": o["size"],
                 "minor": o.get("minor"), "pa": o.get("pa"), "ra": o["ra"], "dec": o["dec"],
                 "common": o["common"][:1], "sep_arcmin": round(sep * 60, 1)} for sep, o in out[:limit]]

    @staticmethod
    def tier(o: dict) -> int | None:
        """How zoomed in the map must be to show an object: 0 always ... 3 close up; None never."""
        m = o["mag"] if o["mag"] is not None else 99.0
        size = o["size"] or 0.0
        nebula = any(k in o["type"] for k in ("nebula", "HII", "remnant"))
        if o["name"].startswith("M ") or m <= 7 or size >= 60:
            return 0
        if m <= 9 or size >= 20 or o["common"]:
            return 1
        if m <= 11 or size >= 8 or (nebula and size >= 2):
            return 2
        if m <= 12.5 or size >= 4 or nebula:
            return 3
        return None

    def map_objects(self) -> list[list]:
        """Deep-sky objects for the map: [id, name, ra_h, dec, type, mag, size', common, minor', pa, tier]."""
        out = []
        for o in self.objects:
            if o["type"] == "star":
                continue  # stars come from static/sky/stars.json (with labels)
            t = self.tier(o)
            if t is None:
                continue
            out.append([o["id"], o["name"], round(o["ra"], 4), round(o["dec"], 3), o["type"], o["mag"], o["size"],
                        o["common"][0] if o["common"] else "", o.get("minor"), o.get("pa"), t])
        return out


STEPS = 16 * 6 + 1  # next 16 hours in 10-minute steps
BACK_STEPS = 4 * 6  # the altitude curve also shows the 4 hours before (with a "now" line on the chart)


def dark_mask(lat: float, lon: float, t: datetime) -> list[bool]:
    """Astronomical darkness (Sun below -12 deg) at each step; the same for every object."""
    out = []
    for i in range(STEPS):
        ti = t + timedelta(minutes=10 * i)
        sra, sdec = astro.sun_radec(ti)
        out.append(astro.altaz(astro.hour_angle(ti, lon, sra), sdec, lat)[0] < -12.0)
    return out


def where(o: dict, lat: float, lon: float, t: datetime, min_alt: float, dark: list[bool] | None = None,
          horizon=None) -> dict:
    """Now: alt/az. Tonight (next 16 h, 10-minute steps): transit, and hours high enough while dark."""
    dark = dark or dark_mask(lat, lon, t)
    ra, dec = astro.precess_from_j2000(o["ra"], o["dec"], t)   # catalogue J2000 -> today's equator (0.36 deg)
    ha = astro.hour_angle(t, lon, ra)
    alt, az = astro.altaz(ha, dec, lat)
    curve, dark_up = [], 0.0
    for i in range(-BACK_STEPS, 0, 3):   # before: on the chart only (not in the hours or the highest point)
        ti = t + timedelta(minutes=10 * i)
        a, _z = astro.altaz(astro.hour_angle(ti, lon, ra), dec, lat)
        sra, sdec = astro.sun_radec(ti)
        dk = astro.altaz(astro.hour_angle(ti, lon, sra), sdec, lat)[0] < -12.0
        curve.append([ti.strftime("%Y-%m-%dT%H:%M:%SZ"), round(a, 1), dk])
    best = (-90.0, t)
    for i in range(STEPS):
        ti = t + timedelta(minutes=10 * i)
        a, z = astro.altaz(astro.hour_angle(ti, lon, ra), dec, lat)
        if i % 3 == 0:
            curve.append([ti.strftime("%Y-%m-%dT%H:%M:%SZ"), round(a, 1), dark[i]])
        if dark[i] and a >= min_alt and (horizon is None or a >= horizon(z)):
            dark_up += 10 / 60
        if a > best[0]:
            best = (a, ti)
    return {"alt_deg": round(alt, 1), "az_deg": round(az, 1), "ha_hours": round(ha, 3),
            "max_alt_deg": round(90.0 - abs(lat - dec), 1), "highest_utc": best[1].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dark_hours_above_limit": round(dark_up, 1), "curve": curve}


def brief(o: dict, lat: float | None, lon: float | None, t: datetime) -> dict:
    out = {k: o[k] for k in ("id", "name", "aliases", "common", "type", "ra", "dec", "mag", "size", "con")}
    if lat is not None and lon is not None:
        alt, az = astro.altaz_j2000(o["ra"], o["dec"], t, lat, lon)
        out.update({"alt_deg": round(alt, 1), "az_deg": round(az, 1)})
    return out


def sqm_to_bortle(sqm: float) -> int:
    """Approximate Bortle class from zenith sky brightness (a common conversion; Bortle is visual)."""
    for limit, cls in ((21.99, 1), (21.89, 2), (21.69, 3), (20.49, 4), (19.50, 5), (18.94, 6), (18.38, 7), (17.8, 8)):
        if sqm >= limit:
            return cls
    return 9


class SiteQuality:
    """The observing site's sky darkness (SQM, Bortle), kept in <state_dir>/sky-site.json."""

    def __init__(self, state_dir: Path) -> None:
        self.file = state_dir / "sky-site.json"
        try:
            self.data = json.loads(self.file.read_text())
        except (OSError, ValueError):
            self.data = {}

    def set(self, sqm: float | None, bortle: int | None, note: str = "", source: str = "manual") -> dict:
        if sqm is not None and not 16.0 <= sqm <= 22.1:
            raise ValueError("SQM must be 16-22.1 mag/arcsec2")
        if bortle is not None and not 1 <= bortle <= 9:
            raise ValueError("Bortle class must be 1-9")
        if sqm is None and bortle is None:
            raise ValueError("give an SQM value or a Bortle class")
        if sqm is None:  # middle of the class's usual SQM range
            sqm = {1: 22.0, 2: 21.93, 3: 21.79, 4: 21.1, 5: 20.0, 6: 19.2, 7: 18.65, 8: 18.1, 9: 17.5}[int(bortle)]
        self.data = {"sqm": round(float(sqm), 2), "bortle": int(bortle) if bortle else sqm_to_bortle(sqm),
                     "note": note[:300], "source": source if source in ("manual", "measured") else "manual",
                     "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2) + "\n")
        tmp.replace(self.file)
        return self.data


class MyTargets:
    """The user's own targets: any point of the sky, named, with a note (a field to study, something seen, a
    survey patch). Kept in J2000 like the catalogue, drawn on the map, usable for Go To, Framing and plans."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            self.items: list[dict] = json.loads(path.read_text())
        except (OSError, ValueError):
            self.items = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, json.dumps(self.items, indent=1) + "\n")

    def add(self, name: str, ra_hours: float, dec_deg: float, note: str = "") -> dict:
        name, note = name.strip()[:80], note.strip()[:2000]
        if not name:
            raise ValueError("give the target a name")
        if not (0 <= ra_hours < 24 and -90 <= dec_deg <= 90):
            raise ValueError("RA must be 0-24 h and Dec -90..90 deg")
        n = max([int(i["id"][3:]) for i in self.items if i["id"][3:].isdigit()] + [0]) + 1
        con = constellation(ra_hours, dec_deg)
        item = {"id": f"my:{n}", "name": name, "ra": round(ra_hours, 6), "dec": round(dec_deg, 5), "note": note,
                "con": con["id"], "added": astro.now().strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.items.append(item)
        self._save()
        return item

    def update(self, tid: str, name: str | None = None, note: str | None = None) -> dict:
        for i in self.items:
            if i["id"] == tid:
                if name is not None and name.strip():
                    i["name"] = name.strip()[:80]
                if note is not None:
                    i["note"] = note.strip()[:2000]
                self._save()
                return i
        raise KeyError(tid)

    def delete(self, tid: str) -> None:
        self.items = [i for i in self.items if i["id"] != tid]
        self._save()


# -- object details: the information shown when an object is clicked, like a planetarium's info panel. Everything here is worked out from the position, the site and the time.
SIDEREAL = 1.00273790935   # sidereal hours per solar hour
H0_STAR = -0.5667          # rise/set altitude of a point source (refraction at the horizon), deg

# J2000 equatorial -> ecliptic (mean obliquity J2000); galactic() is above
_OBL = math.radians(23.4392911)


def _vec(ra_h: float, dec: float) -> tuple[float, float, float]:
    a, d = math.radians(ra_h * 15), math.radians(dec)
    return (math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d))


def _lonlat(v) -> tuple[float, float]:
    return math.degrees(math.atan2(v[1], v[0])) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))


def ecliptic(ra_h: float, dec: float) -> tuple[float, float]:
    x, y, z = _vec(ra_h, dec)
    return _lonlat((x, y * math.cos(_OBL) + z * math.sin(_OBL), -y * math.sin(_OBL) + z * math.cos(_OBL)))


def airmass(alt: float) -> float | None:
    """Kasten & Young (1989); None below the horizon."""
    if alt <= 0:
        return None
    return 1.0 / (math.sin(math.radians(alt)) + 0.50572 * (alt + 6.07995) ** -1.6364)


def parallactic(ha_h: float, dec: float, lat: float) -> float:
    h, d, p = math.radians(ha_h * 15), math.radians(dec), math.radians(lat)
    return math.degrees(math.atan2(math.sin(h), math.tan(p) * math.cos(d) - math.sin(d) * math.cos(h)))


def rise_transit_set(ha_h: float, dec: float, lat: float, t: datetime, h0: float = H0_STAR) -> dict:
    """The next transit, rise and set after t (a fixed point on the sky: stars and deep sky), or circumpolar /
    never rises. Times are UTC ISO; the page shows them in the rig's local time."""
    iso = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    nxt = lambda ha_target: t + timedelta(hours=((ha_target - ha_h) % 24.0) / SIDEREAL)  # noqa: E731
    out = {"transit_utc": iso(nxt(0.0)), "transit_alt_deg": round(90.0 - abs(lat - dec), 1)}
    p, d = math.radians(lat), math.radians(dec)
    c = (math.sin(math.radians(h0)) - math.sin(p) * math.sin(d)) / (math.cos(p) * math.cos(d) or 1e-12)
    if c <= -1:
        out["circumpolar"] = True
    elif c >= 1:
        out["never_rises"] = True
    else:
        h = math.degrees(math.acos(c)) / 15.0
        out.update(rise_utc=iso(nxt(-h)), set_utc=iso(nxt(h)))
    return out


def details(ra_j2000: float, dec_j2000: float, lat: float, lon: float, t: datetime) -> dict:
    ra, dec = astro.precess_from_j2000(ra_j2000, dec_j2000, t)
    ha = astro.hour_angle(t, lon, ra)
    alt, az = astro.altaz(ha, dec, lat)
    app_alt = alt + astro.refraction_deg(alt) if alt > -2 else alt
    gl, gb = galactic(ra_j2000, dec_j2000)
    el, eb = ecliptic(ra_j2000, dec_j2000)
    sra, sdec = astro.sun_radec(t)
    s_alt, s_az = astro.altaz(astro.hour_angle(t, lon, sra), sdec, lat)
    m = astro.moon(t)
    m_alt, m_az = astro.altaz(astro.hour_angle(t, lon, m["ra"]), m["dec"], lat)
    am = airmass(app_alt)
    return {
        "ra_date": round(ra, 6), "dec_date": round(dec, 5), "ha_hours": round(ha, 5),
        "lst_hours": round(astro.lst_hours(t, lon), 5),
        "alt_deg": round(alt, 3), "alt_apparent_deg": round(app_alt, 3), "az_deg": round(az, 3),
        "airmass": round(am, 2) if am else None,
        "parallactic_deg": round(parallactic(ha, dec, lat), 2),
        "galactic": [round(gl, 4), round(gb, 4)], "ecliptic": [round(el, 4), round(eb, 4)],
        "constellation": constellation(ra_j2000, dec_j2000)["name"],
        **rise_transit_set(ha, dec, lat, t),
        "sun": {"alt_deg": round(s_alt, 2), "az_deg": round(s_az, 2),
                "sep_deg": round(astro.separation_deg(ra, dec, sra, sdec), 1)},
        "moon": {"alt_deg": round(m_alt, 2), "az_deg": round(m_az, 2), "illumination": round(m["illumination"], 3),
                 "sep_deg": round(astro.separation_deg(ra, dec, m["ra"], m["dec"]), 1)},
        "utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
