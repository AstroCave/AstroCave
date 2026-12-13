"""Known asteroids from a copy of the Minor Planet Center's orbit file on this computer (local
copies for what the app looks up, the internet only under rules).

SkyBoT (ssp.imcce.fr) answers "which known asteroids were here at this time" online. This module answers it with no
network: MPCORB.DAT (every numbered and unnumbered minor planet, about 1.5 million orbits, ~95 MB gzipped) is read
once into arrays; each question propagates every orbit to the time asked (two-body Kepler from the file's epoch, one
light-time step, Earth from astropy's built-in ephemeris) and keeps those in the cone and brighter than the limit.

Two-body propagation ignores the planets' pull since the file's epoch. Measured against SkyBoT (8 fields
and nights, 23 asteroids to V 19, orbits about six months from their epoch): median 4.1", worst 8.0", none missing; the search
matches within 20". So the search asks this copy first and SkyBoT only when the copy is missing or older than
STALE_DAYS; the report says which source named each asteroid. Renew the file monthly (refresh.py).

    python -m acave_transients.mpcorblocal build [MPCORB.DAT.gz]
    python -m acave_transients.mpcorblocal cone 24.15 32.01 1.0 2461379.48 [maglimit]
"""

from __future__ import annotations

import gzip
import math
import sys
import time
from pathlib import Path

import numpy as np

FOLDER = Path.home() / "ACave-dev" / "transients" / "catalogues" / "mpcorb"
SOURCE = FOLDER / "MPCORB.DAT.gz"
ARRAYS = FOLDER / "mpcorb.npz"
STALE_DAYS = 60
K = 0.01720209895          # Gauss's constant (au^1.5 / day)
OBLIQUITY = math.radians(23.4392911)


def unpack_epoch(s: str) -> float:
    """MPC packed date (e.g. K2669 = 2026-06-09) -> JD (TT, 0h)."""
    cent = {"I": 1800, "J": 1900, "K": 2000}[s[0]]
    y = cent + int(s[1:3])
    dig = lambda c: int(c) if c.isdigit() else ord(c) - 55   # A=10 ...
    m, d = dig(s[3]), dig(s[4])
    a = (14 - m) // 12
    yy, mm = y + 4800 - a, m + 12 * a - 3
    return d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045 - 0.5


def build(src: Path = SOURCE, out: Path = ARRAYS, say=print) -> int:
    names, rows = [], []
    with gzip.open(src, "rt", encoding="latin-1") as f:
        started = False
        for line in f:
            if not started:
                started = line.startswith("-----")
                continue
            if len(line) < 104 or not line[0].strip():
                continue
            try:
                rows.append((float(line[8:13]) if line[8:13].strip() else 99.0,
                             float(line[14:19]) if line[14:19].strip() else 0.15,
                             unpack_epoch(line[20:25]), float(line[26:35]), float(line[37:46]), float(line[48:57]),
                             float(line[59:68]), float(line[70:79]), float(line[80:91]), float(line[92:103])))
            except (ValueError, KeyError):
                continue
            names.append((line[166:194].strip() or line[0:7].strip()))
    a = np.array(rows, np.float64)
    np.savez(out, H=a[:, 0], G=a[:, 1], epoch=a[:, 2], M=a[:, 3], peri=a[:, 4], node=a[:, 5], incl=a[:, 6],
             e=a[:, 7], n=a[:, 8], a=a[:, 9], name=np.array(names), built=time.time(),
             file_date=time.strftime("%Y-%m-%d", time.gmtime(src.stat().st_mtime)))
    say(f"{len(names)} orbits from {src.name} -> {out}")
    return len(names)


_cache: dict = {}


def _load(path: Path = ARRAYS) -> dict:
    key = (str(path), path.stat().st_mtime)
    if _cache.get("key") != key:
        z = np.load(path, allow_pickle=False)
        _cache.clear()
        _cache.update({k: z[k] for k in z.files}, key=key)
    return _cache


def available(path: Path = ARRAYS) -> bool:
    return path.exists()


def info(path: Path = ARRAYS) -> dict:
    if not path.exists():
        return {}
    z = _load(path)
    age = (time.time() - path.stat().st_mtime) / 86400
    return {"orbits": int(len(z["H"])), "file_date": str(z["file_date"]), "age_days": round(age),
            "stale": age > STALE_DAYS, "epoch_jd": float(np.median(z["epoch"]))}


def _helio(z: dict, jd: float, sel=None) -> np.ndarray:
    """Heliocentric equatorial (J2000) positions, au, (N, 3)."""
    g = (lambda k: z[k]) if sel is None else (lambda k: z[k][sel])
    a, e = g("a"), g("e")
    M = np.radians(g("M") + g("n") * (jd - g("epoch")))
    E = M + e * np.sin(M)
    for _ in range(12):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    x = a * (np.cos(E) - e)
    y = a * np.sqrt(np.clip(1 - e * e, 0, None)) * np.sin(E)
    w, O, i = np.radians(g("peri")), np.radians(g("node")), np.radians(g("incl"))
    cw, sw, cO, sO, ci, si = np.cos(w), np.sin(w), np.cos(O), np.sin(O), np.cos(i), np.sin(i)
    X = (cw * cO - sw * sO * ci) * x + (-sw * cO - cw * sO * ci) * y
    Y = (cw * sO + sw * cO * ci) * x + (-sw * sO + cw * cO * ci) * y
    Z = (sw * si) * x + (cw * si) * y
    ce, se = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
    return np.stack([X, Y * ce - Z * se, Y * se + Z * ce], axis=1)


def _earth(jd: float) -> np.ndarray:
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    t = Time(jd, format="jd", scale="utc")
    v = (get_body_barycentric("earth", t) - get_body_barycentric("sun", t)).xyz.to_value("au")
    return np.asarray(v, float)


def cone(ra: float, dec: float, radius_deg: float, jd: float, mag_limit: float = 21.0, path: Path = ARRAYS) -> list[dict]:
    """Known minor planets within the cone at ``jd`` (UTC), brighter than ``mag_limit`` (V, rough):
    {"name", "number", "ra", "dec", "vmag", "source": "MPCORB on this computer"}."""
    z = _load(path)
    earth = _earth(jd)
    h = _helio(z, jd)
    geo = h - earth
    d = np.linalg.norm(geo, axis=1)
    h = _helio(z, jd - d * 0.0057755183)   # light time (days per au)
    geo = h - earth
    d = np.linalg.norm(geo, axis=1)
    r = np.linalg.norm(h, axis=1)
    u = geo / d[:, None]
    dec_a = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))
    ra_a = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360
    dra = (ra_a - ra + 180) % 360 - 180
    sep = np.hypot(dra * math.cos(math.radians(dec)), dec_a - dec)
    near = np.nonzero(sep <= radius_deg)[0]
    out = []
    if len(near):
        es = np.linalg.norm(earth)
        cosb = np.clip((r[near] ** 2 + d[near] ** 2 - es ** 2) / (2 * r[near] * d[near]), -1, 1)
        beta = np.arccos(cosb)
        G = z["G"][near]
        phi1 = np.exp(-3.33 * np.tan(beta / 2) ** 0.63)
        phi2 = np.exp(-1.87 * np.tan(beta / 2) ** 1.22)
        V = z["H"][near] + 5 * np.log10(r[near] * d[near]) - 2.5 * np.log10((1 - G) * phi1 + G * phi2)
        for k, i in enumerate(near):
            if V[k] <= mag_limit:
                nm = str(z["name"][i])
                num = nm[1:nm.index(")")] if nm.startswith("(") and ")" in nm else None
                out.append({"name": nm, "number": int(num) if num and num.isdigit() else None, "vmag": round(float(V[k]), 1),
                            "ra": float(ra_a[i]), "dec": float(dec_a[i]), "source": "MPCORB on this computer"})
    return out


def _radec(z: dict, idx: np.ndarray, jd: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(ra, dec, r_sun, delta) in degrees and au for the chosen orbits at ``jd``, with one light-time step."""
    earth = _earth(jd)
    h = _helio(z, jd, idx)
    d = np.linalg.norm(h - earth, axis=1)
    h = _helio(z, jd - d * 0.0057755183, idx)
    geo = h - earth
    d = np.linalg.norm(geo, axis=1)
    u = geo / d[:, None]
    return (np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360, np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1))),
            np.linalg.norm(h, axis=1), d)


def tracks(ra: float, dec: float, radius_deg: float, jds: list[float], mag_limit: float = 21.0,
           path: Path = ARRAYS) -> list[dict]:
    """For track-stacking: every known minor planet within the cone at the middle time and brighter than
    ``mag_limit``, with its position at each of ``jds``: {"name", "number", "vmag", "ra": [...], "dec": [...]}.
    The whole file is searched once (at the middle time, the cone widened by how far an object can move); then only
    those few orbits are followed through the frames."""
    z = _load(path)
    jds = list(jds)
    mid = float(np.median(jds))
    span = (max(jds) - min(jds)) if jds else 0.0
    wide = cone(ra, dec, radius_deg + 0.5 * span * 24 * 0.05 + 0.05, mid, mag_limit, path)   # <= 3 deg/day movers
    names = {x["name"]: x for x in wide}
    idx = np.array([i for i, n in enumerate(z["name"]) if str(n) in names], int)
    if not len(idx):
        return []
    out = {int(i): {"name": str(z["name"][i]), "number": names[str(z["name"][i])]["number"],
                    "vmag": names[str(z["name"][i])]["vmag"], "ra": [], "dec": []} for i in idx}
    for jd in jds:
        r_, d_, _rs, _dl = _radec(z, idx, jd)
        for k, i in enumerate(idx):
            out[int(i)]["ra"].append(float(r_[k]))
            out[int(i)]["dec"].append(float(d_[k]))
    return list(out.values())


def check(samples: list[tuple[float, float, float]], radius: float = 1.0, online=None, say=print) -> dict:
    """Offline against SkyBoT at (ra, dec, jd) samples: how far apart the same asteroids land (arcsec)."""
    from .search import _sep, skybot
    online = online or skybot
    seps, missing = [], 0
    for ra, dec, jd in samples:
        on = {a["name"]: a for a in online(ra, dec, jd, radius) if (a.get("vmag") or 99) <= 19}
        off = {a["name"]: a for a in cone(ra, dec, radius + 0.1, jd, 21.0)}
        for n, a in on.items():
            b = off.get(n)
            if b is None:
                missing += 1
                continue
            seps.append(_sep(a["ra"], a["dec"], b["ra"], b["dec"]))
    s = np.array(seps) if seps else np.array([np.nan])
    res = {"matched": len(seps), "missing_offline": missing, "median_arcsec": round(float(np.nanmedian(s)), 1),
           "p95_arcsec": round(float(np.nanpercentile(s, 95)), 1), "max_arcsec": round(float(np.nanmax(s)), 1)}
    say(res)
    return res


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a and a[0] == "build":
        build(Path(a[1]).expanduser() if len(a) > 1 else SOURCE)
        return 0
    if len(a) >= 5 and a[0] == "cone":
        got = cone(float(a[1]), float(a[2]), float(a[3]), float(a[4]), float(a[5]) if len(a) > 5 else 21.0)
        for x in sorted(got, key=lambda x: x["vmag"])[:30]:
            print(f"{x['name']:28s} {x['ra']:10.5f} {x['dec']:+9.5f} V {x['vmag']}")
        print(f"{len(got)} objects; {info()}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
