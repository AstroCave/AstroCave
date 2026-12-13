"""A find's history in the public surveys, and what the sky looked like there.

Example: M 33's S1, a G 13.5 K dwarf ~0.9 mag fainter on two nights, needed its survey history to judge.
For each find worth a look: Pan-STARRS1 DR2's mean magnitudes there (2010-2014, MAST catalogue API), ZTF's light
curve (2018 on, IRSA), a Pan-STARRS colour picture of the spot, and a link that opens it in Aladin. All free, no
account. Each answer is cached per position; a survey that does not answer is said ("not reachable"), never taken
for "nothing there". Only the matching star's own record is used: Pan-STARRS also lists ghost detections in a
bright star's glare, so the object with the most detections nearest the position is the star.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import statistics
import urllib.parse
import urllib.request
from pathlib import Path

UA = {"User-Agent": "AstroCave transient engine (amateur observatory)"}
MATCH_ARCSEC = 2.5
PICTURE_PX = 240          # Pan-STARRS pixels are 0.25": one arcminute across
TIMEOUT = 60


def _get(url: str, timeout: float = TIMEOUT) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def _mjd_date(mjd: float) -> str:
    import datetime as dt
    return (dt.datetime(1858, 11, 17) + dt.timedelta(days=mjd)).strftime("%Y-%m-%d")


def ps1_mean(ra: float, dec: float) -> dict | None:
    """Pan-STARRS1 DR2 mean PSF magnitudes of the star there ({} when nothing is listed within MATCH_ARCSEC)."""
    cols = "[objID,raMean,decMean,nDetections,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag,gMeanPSFMagStd,rMeanPSFMagStd]"
    q = urllib.parse.urlencode({"ra": ra, "dec": dec, "radius": MATCH_ARCSEC / 3600, "columns": cols})
    rows = list(csv.DictReader(io.StringIO(_get("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv?" + q).decode())))
    rows = [r for r in rows if r.get("objID")]
    if not rows:
        return {}
    best = max(rows, key=lambda r: int(float(r.get("nDetections") or 0)))
    num = lambda k: (round(float(best[k]), 3) if best.get(k) not in (None, "", "-999.0") and float(best[k]) > -900 else None)
    return {"n": int(float(best["nDetections"])), "g": num("gMeanPSFMag"), "r": num("rMeanPSFMag"), "i": num("iMeanPSFMag"),
            "g_std": num("gMeanPSFMagStd"), "r_std": num("rMeanPSFMagStd")}


def ztf(ra: float, dec: float) -> dict:
    """ZTF's light curve there, summarised per band (clean points only): {band: {n, first, last, median, std, min, max}}."""
    q = f"POS=CIRCLE%20{ra:.6f}%20{dec:.6f}%20{MATCH_ARCSEC / 3600:.6f}&BANDNAME=g,r&FORMAT=csv"
    rows = list(csv.DictReader(io.StringIO(_get("https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?" + q).decode())))
    out = {}
    for band in ("zg", "zr"):
        pts = [(float(r["mjd"]), float(r["mag"])) for r in rows if r.get("filtercode") == band and r.get("catflags") == "0"]
        if len(pts) < 3:
            continue
        m = [p[1] for p in pts]
        out[band[1]] = {"n": len(pts), "first": _mjd_date(min(p[0] for p in pts)), "last": _mjd_date(max(p[0] for p in pts)),
                        "median": round(statistics.median(m), 3), "std": round(statistics.pstdev(m), 3),
                        "min": round(min(m), 2), "max": round(max(m), 2)}
    return out


def ps1_picture(ra: float, dec: float, size: int = PICTURE_PX) -> bytes:
    """A Pan-STARRS1 colour (g r i) JPEG of the spot, north up, nothing drawn in it."""
    q = urllib.parse.urlencode({"ra": ra, "dec": dec, "filters": "gri", "type": "stack"})
    lines = _get("https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?" + q).decode().splitlines()
    head = lines[0].split()
    files = {r.split()[head.index("filter")]: r.split()[head.index("filename")] for r in lines[1:] if r.strip()}
    if not all(k in files for k in "gri"):
        raise ValueError("Pan-STARRS does not cover this spot")
    q = urllib.parse.urlencode({"ra": ra, "dec": dec, "size": size, "format": "jpg",
                                "red": files["i"], "green": files["r"], "blue": files["g"]})
    return _get("https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?" + q)


def aladin_url(ra: float, dec: float, fov_deg: float = 0.08) -> str:
    return "https://aladin.cds.unistra.fr/AladinLite/?" + urllib.parse.urlencode(
        {"target": f"{ra:.6f} {dec:+.6f}", "fov": fov_deg, "survey": "CDS/P/PanSTARRS/DR1/color-z-zg-g"})


def lookup(ra: float, dec: float, cache_dir: Path, asks=None) -> dict:
    """{ps1, ztf, picture (data: URL), aladin, failed: [...]}. Cached per position (an answer is kept; a failure is
    asked again next time). ``asks`` replaces the three online calls (tests)."""
    A = asks or {"ps1": ps1_mean, "ztf": ztf, "picture": ps1_picture}
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"hist_{ra:.5f}_{dec:+.5f}.json"
    try:
        have = json.loads(f.read_text()) if f.exists() else {}
    except (OSError, ValueError):
        have = {}
    out = {"aladin": aladin_url(ra, dec), "failed": []}
    for k in ("ps1", "ztf", "picture"):
        if k in have:
            out[k] = have[k]; continue
        try:
            v = A[k](ra, dec)
            out[k] = ("data:image/jpeg;base64," + base64.b64encode(v).decode()) if k == "picture" else v
            have[k] = out[k]
        except Exception:  # noqa: BLE001 - a survey that does not answer is said, never "nothing there"
            out["failed"].append({"ps1": "Pan-STARRS", "ztf": "ZTF", "picture": "Pan-STARRS picture"}[k])
    try:
        f.write_text(json.dumps(have))
    except OSError:
        pass
    return out


def summary(h: dict) -> str:
    """One line for the page: what the surveys say about the star there."""
    parts = []
    p = h.get("ps1")
    if p:
        mags = ", ".join(f"{b} {p[b]:.2f}" + (f" ±{p[b + '_std']:.2f}" if p.get(b + "_std") else "") for b in ("g", "r") if p.get(b))
        parts.append(f"Pan-STARRS 2010-14: {mags} ({p['n']} detections)")
    elif p == {}:
        parts.append("Pan-STARRS 2010-14: no star listed here")
    z = h.get("ztf")
    if z:
        parts.append("ZTF " + "; ".join(f"{b}: {v['n']} nights {v['first'][:4]}-{v['last'][:4]}, {v['median']:.2f} "
                                        f"(range {v['min']:.2f}-{v['max']:.2f}, scatter {v['std']:.2f})" for b, v in z.items()))
    elif z == {}:
        parts.append("ZTF: no light curve here")
    if h.get("failed"):
        parts.append("not reachable: " + ", ".join(h["failed"]))
    return " · ".join(parts)


# ------------------------------------------------------------------------ a TESS event
TESS_RADIUS = 30.0        # arcsec: a TESS pixel is 21", so every star within about one and a half pixels
EVENT_BEFORE, EVENT_AFTER = 10.0, 30.0   # days round the TESS peak that ZTF is read for the event
BASE_GAP = 60.0           # baseline: ZTF points more than this many days from the peak


def ztf_event(ra: float, dec: float, mjd_peak: float, radius: float = TESS_RADIUS, rows=None,
              event_mag: float | None = None) -> dict:
    """ZTF round a TESS event: for every ZTF object within ``radius``, its
    points from EVENT_BEFORE days before to EVENT_AFTER after the TESS peak against its own baseline. Says which object
    (if any) was brighter then; how often ZTF looked; and that a source new since ZTF's reference images (a supernova
    on a galaxy) has no ZTF object of its own, so "no brightening" never rules an event out."""
    if rows is None:
        q = f"POS=CIRCLE%20{ra:.6f}%20{dec:.6f}%20{radius / 3600:.6f}&BANDNAME=g,r&FORMAT=csv"
        rows = list(csv.DictReader(io.StringIO(_get("https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?" + q,
                                                    timeout=180).decode())))   # a 30" cone can take IRSA minutes
    by: dict = {}
    for r in rows:
        if r.get("catflags") != "0":
            continue
        try:
            by.setdefault(r["oid"], []).append((float(r["mjd"]), float(r["mag"]), r.get("filtercode", ""),
                                                float(r.get("ra") or ra), float(r.get("dec") or dec)))
        except (KeyError, ValueError):
            continue
    lo, hi = mjd_peak - EVENT_BEFORE, mjd_peak + EVENT_AFTER
    objs, looked = [], set()
    for oid, pts in by.items():
        win = [p for p in pts if lo <= p[0] <= hi]
        base = [p for p in pts if abs(p[0] - mjd_peak) > BASE_GAP]
        looked |= {round(p[0], 1) for p in win}
        if not win or len(base) < 5:
            continue
        band = win[0][2]
        bm = [p[1] for p in base if p[2] == band]
        if len(bm) < 5:
            continue
        med, sd = statistics.median(bm), statistics.pstdev(bm)
        wb = sorted((p for p in win if p[2] == band), key=lambda p: p[1])
        brightest = wb[0]
        jump = med - brightest[1]
        # NGC 1068 S31_002: one ZTF point of a 20th-magnitude star 0.8 mag up was called "ZTF saw it" for a
        # TESS event of mag 16. A brightening must hold on two nights (or be far beyond the scatter on one), and the
        # extra light must be a fair part of what TESS saw
        lim = max(0.3, 4 * sd)
        held = sum(1 for p in wb if med - p[1] > lim) >= 2 or jump > max(0.5, 8 * sd)
        extra = 10 ** (-0.4 * brightest[1]) - 10 ** (-0.4 * med)
        extra_mag = -2.5 * math.log10(extra) if extra > 0 else 99.0
        enough = event_mag is None or extra_mag <= event_mag + 1.5
        sep = math.hypot((brightest[3] - ra) * math.cos(math.radians(dec)), brightest[4] - dec) * 3600
        objs.append({"oid": oid, "band": band[1:], "sep_arcsec": round(sep, 1), "baseline": round(med, 2),
                     "scatter": round(sd, 3), "event_mag": round(brightest[1], 2), "event_date": _mjd_date(brightest[0]),
                     "brighter_by": round(jump, 2), "n_window": len(win),
                     "extra_mag": round(extra_mag, 1), "held": held, "enough": enough,
                     "brightened": jump > lim and held and enough,
                     "small": jump > lim and held and not enough})
    objs.sort(key=lambda o: (not o["brightened"], o["sep_arcsec"]))
    seen = [o for o in objs if o["brightened"]]
    small = [o for o in objs if o.get("small")]
    if seen:
        o = seen[0]
        verdict = (f"ZTF saw it: object {o['sep_arcsec']}\" away was {o['brighter_by']:.2f} mag brighter on "
                   f"{o['event_date']} ({o['band']} {o['event_mag']:.2f} against {o['baseline']:.2f})")
    elif small:
        o = small[0]
        verdict = (f"ZTF looked on {len(looked)} nights: a faint star {o['sep_arcsec']}\" away brightened ({o['band']} "
                   f"{o['baseline']:.2f} to {o['event_mag']:.2f} on {o['event_date']}), far too little light to be the TESS "
                   f"event (mag {event_mag:.1f}); no catalogued star within {radius:.0f}\" brightened enough")
    elif looked:
        verdict = (f"ZTF looked on {len(looked)} nights round the event: no catalogued star within {radius:.0f}\" brightened "
                   "(a new source with no ZTF object of its own would not show here)")
    else:
        verdict = "ZTF did not look here round the event"
    return {"verdict": verdict, "nights_in_window": len(looked), "objects": objs[:8], "confirmed": bool(seen)}


def ps1_near(ra: float, dec: float, radius: float = TESS_RADIUS) -> dict:
    """What Pan-STARRS lists within ``radius`` (stars and galaxies to ~22 mag): count and the brightest few."""
    cols = "[objID,raMean,decMean,nDetections,rMeanPSFMag,rMeanKronMag]"
    q = urllib.parse.urlencode({"ra": ra, "dec": dec, "radius": radius / 3600, "columns": cols})
    rows = [r for r in csv.DictReader(io.StringIO(_get("https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv?" + q).decode()))
            if r.get("objID") and int(float(r.get("nDetections") or 0)) >= 3]
    out = []
    for r in rows:
        psf, kron = float(r["rMeanPSFMag"]), float(r["rMeanKronMag"])
        if psf < -900:
            continue
        sep = math.hypot((float(r["raMean"]) - ra) * math.cos(math.radians(dec)), float(r["decMean"]) - dec) * 3600
        out.append({"r": round(psf, 2), "sep_arcsec": round(sep, 1),
                    "extended": kron > -900 and psf - kron > 0.05})   # the usual star/galaxy cut (PSF - Kron > 0.05)
    out.sort(key=lambda o: o["r"])
    return {"n": len(out), "galaxies": sum(o["extended"] for o in out), "brightest": out[:5]}


def tess_event(ra: float, dec: float, mjd_peak: float, cache_dir: Path, event_mag: float | None = None) -> dict:
    """The TESS review's public-record panel: ZTF round the event, Pan-STARRS near it, a 2' Pan-STARRS picture, an
    Aladin link. Cached per candidate; a survey that does not answer is said."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"tess2_{ra:.5f}_{dec:+.5f}_{mjd_peak:.2f}.json"
    try:
        have = json.loads(f.read_text()) if f.exists() else {}
    except (OSError, ValueError):
        have = {}
    out = {"aladin": aladin_url(ra, dec, 0.1), "failed": []}
    for k, fn in (("ztf", lambda: ztf_event(ra, dec, mjd_peak, event_mag=event_mag)), ("ps1", lambda: ps1_near(ra, dec)),
                  ("picture", lambda: "data:image/jpeg;base64," + base64.b64encode(ps1_picture(ra, dec, 480)).decode())):
        if k in have:
            out[k] = have[k]; continue
        try:
            out[k] = have[k] = fn()
        except Exception:  # noqa: BLE001
            out["failed"].append({"ztf": "ZTF", "ps1": "Pan-STARRS", "picture": "Pan-STARRS picture"}[k])
    try:
        f.write_text(json.dumps(have))
    except OSError:
        pass
    return out
