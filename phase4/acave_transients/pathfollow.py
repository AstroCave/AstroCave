"""Follow a moving object along its predicted path on later nights, and check it is where the path says: the
telescope captures the predicted path on other nights to check the orbit, a quick follow-up to an object identified
or possibly identified.

predict(): the path for the coming nights, [[unix time, RA hours, Dec deg], ...] every STEP_MIN:
  - a known minor planet: two-body from the MPCORB copy on this computer (mpcorblocal);
  - an unknown mover: its measured motion on the sky, straight on (good for a day or two: a main-belt rock bends
    its path by well under a field's width in that time, and the check looks around the predicted place).
check(): the new frames of the follow-up target, plate-solved, stacked ALONG the predicted motion (the rock still,
  the stars clipped out), and the rock looked for within SEARCH_ARCSEC of the predicted place:
  - seen or not (S/N in the stack, and in each half of the frames on its own);
  - O-C, split into ALONG the path (the orbit's timing: where on its path it is) and ACROSS the path (the orbit's
    plane: a path in the wrong place on the sky) - what a follow-up confirms or corrects;
  - a picture of the stack (as it is, nothing drawn) and, for a known minor planet, its orbit page with every
    sighting on it (orbitview).
Frames read-only; numbers from code.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import time
from pathlib import Path

import numpy as np

STEP_MIN = 10
DAYS = 3
SEARCH_ARCSEC = 300.0   # how far from the predicted place the check looks (an unknown's straight-on path drifts)
SEEN_SN = 5.0
HALF_SN = 3.0
HALF = 40               # cutout half size (px)
NEAR_ARCSEC = 40.0      # looked at first: the rock where the path says (the wide search alone took a star's
                        # leftover 270" off for 3392 Setouchi, which sat 21" from the prediction at S/N 50)
HALVES_AGREE = 0.4      # the weaker half's S/N at least this share of the stronger (a real rock is in both alike)
FOLLOW_GAIN = 1.4       # a mover is this much stronger added along its motion than added with the sky held still; a
                        # star's leftover is the other way round (it holds still). A "no star under it" test was tried
                        # and dropped: 1 spot in 10 sits on a star in a Milky Way field (Setouchi itself did)
AWAY_FWHM = 2.5         # a frame's stars-only patch comes from frames where the rock is this many star widths away
MIN_FAR = 3


# The M 74 blind test (a straight line through two nights' positions missed (4666) Dietz by 108"
# two days on and 453" after seven): an unknown's path is FITTED to every position it has, on the tangent plane about
# their mean, x and y as polynomials in time: a straight line (rate) from two positions, rate + acceleration from three
# or more over at least MIN_CURVE_DAYS. Every predicted point carries an uncertainty radius: the fit's own (its
# covariance, positions good to POS_ERR_ARCSEC or their scatter if larger) plus what the model leaves out, bounded by
# the Lagrange remainder of the next order: a line misses half an acceleration times (t - t_first)(t - t_last), a
# curve a sixth of a jerk times (t - t1)(t - t_mid)(t - t_last). ACCEL_TYP and JERK_TYP are the 99th percentiles of
# 26,612 numbered minor planets at night-sky elongations (> 90 deg) on 12 dates of one year, from the MPCORB copy
# (acceleration median 14, 99 % 35"/day^2; jerk 0.22 / 1.4).
# A path is trustworthy while its radius is under TRUST_ARCSEC (NEAR_ARCSEC: where check() looks first): a line from two
# positions one day apart is for about a day (radius 40" at ~1.1 day past the last), a three-night curve for weeks.
POS_ERR_ARCSEC = 3.0      # one measured position (plate solve + centroid + the topocentric parallax a geocentric
                          # path leaves out, a few arcsec for a main-belt rock)
ACCEL_TYP = 40.0          # arcsec / day^2 (the 99th percentile, 35, rounded up: the blind test's 1999 XP19 bent by ~36)
JERK_TYP = 1.5            # arcsec / day^3
TRUST_ARCSEC = NEAR_ARCSEC
RADIUS_K = 2.0            # the fit's covariance taken at 2 sigma


def _tangent(ra0: float, dec0: float, ra: np.ndarray, dec: np.ndarray):
    """Gnomonic projection about (ra0, dec0): (xi, eta) arcsec."""
    a0, d0, a, d = (np.radians(v) for v in (ra0, dec0, np.asarray(ra, float), np.asarray(dec, float)))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.degrees(xi) * 3600.0, np.degrees(eta) * 3600.0


def _untangent(ra0: float, dec0: float, xi: np.ndarray, eta: np.ndarray):
    a0, d0 = math.radians(ra0), math.radians(dec0)
    x, y = np.radians(np.asarray(xi, float) / 3600.0), np.radians(np.asarray(eta, float) / 3600.0)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, y * np.sin(c) * np.cos(d0) / np.where(rho > 0, rho, 1), 0))
        a = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(a) % 360.0, np.degrees(d)


def fit_path(positions: list[dict]) -> dict:
    """An unknown mover's path from its measured positions [{jd, ra_deg, dec_deg}] (2 or more, distinct times), on
    the tangent plane about their mean direction: x and y quadratic in time, weighted least squares with the positions
    good to POS_ERR_ARCSEC (or their scatter when larger) and the acceleration held to the population's (a prior of
    ACCEL_TYP at 2 sigma): two positions give a line whose bend the prior bounds, three or more over days measure the
    bend. {"model": "line" | "curve" (the data, not the prior, set the acceleration), "jd0", "ra0", "dec0", "cx",
    "cy" (arcsec; days from jd0; constant, rate, half acceleration), "cov" (one axis, arcsec^2), "sigma_arcsec",
    "jds", "residual_arcsec", "rate_arcsec_day", "accel_arcsec_day2", "accel_err_arcsec_day2"}."""
    P = sorted(({"jd": float(p["jd"]), "ra": float(p["ra_deg"]), "dec": float(p["dec_deg"])} for p in positions),
               key=lambda p: p["jd"])
    if len(P) < 2 or P[-1]["jd"] - P[0]["jd"] <= 0:
        raise ValueError("a path needs two or more positions at different times")
    t = np.array([p["jd"] for p in P])
    jd0 = float(t.mean())
    v = np.array([[math.cos(math.radians(p["dec"])) * math.cos(math.radians(p["ra"])),
                   math.cos(math.radians(p["dec"])) * math.sin(math.radians(p["ra"])), math.sin(math.radians(p["dec"]))]
                  for p in P]).mean(0)
    ra0, dec0 = math.degrees(math.atan2(v[1], v[0])) % 360.0, math.degrees(math.asin(v[2] / np.linalg.norm(v)))
    xi, eta = _tangent(ra0, dec0, [p["ra"] for p in P], [p["dec"] for p in P])
    tt = t - jd0
    A = np.vander(tt, 3, increasing=True)
    s_prior = ACCEL_TYP / 2.0 / 2.0           # sigma of the half-acceleration coefficient (ACCEL_TYP = 2 sigma)

    def solve(sig):
        W = np.vstack([A / sig, [[0.0, 0.0, 1.0 / s_prior]]])
        cov = np.linalg.inv(W.T @ W)
        cx = cov @ (W.T @ np.r_[xi / sig, 0.0])
        cy = cov @ (W.T @ np.r_[eta / sig, 0.0])
        return cx, cy, cov
    sig = POS_ERR_ARCSEC
    cx, cy, cov = solve(sig)
    res = np.hypot(xi - A @ cx, eta - A @ cy)
    if len(P) > 3:   # the positions' own scatter, when they are worse than POS_ERR_ARCSEC
        sig2 = float(np.sqrt(np.sum(res ** 2) / (2 * (len(P) - 3))))
        if sig2 > sig:
            sig = sig2
            cx, cy, cov = solve(sig)
            res = np.hypot(xi - A @ cx, eta - A @ cy)
    a_err = 2.0 * math.sqrt(cov[2, 2])
    measured = math.sqrt(cov[2, 2]) < 0.5 * s_prior
    return {"model": "curve" if measured else "line", "degree": 2, "jd0": jd0, "ra0": ra0, "dec0": dec0,
            "cx": cx.tolist(), "cy": cy.tolist(), "cov": cov.tolist(), "sigma_arcsec": round(sig, 2),
            "jds": t.tolist(), "residual_arcsec": [round(float(r), 2) for r in res],
            "rate_arcsec_day": round(float(math.hypot(cx[1], cy[1])), 2),
            "accel_arcsec_day2": round(float(2 * math.hypot(cx[2], cy[2])), 2), "accel_err_arcsec_day2": round(a_err, 2)}


def path_at(fit: dict, jd: float) -> tuple[float, float, float]:
    """(RA deg, Dec deg, uncertainty radius arcsec) of a fitted path at ``jd``: the fit's covariance (both axes) at
    RADIUS_K sigma, and the jerk the quadratic leaves out (JERK_TYP / 6 x (t - t_first)(t - t_mid)(t - t_last))."""
    tt = float(jd) - fit["jd0"]
    a = np.array([1.0, tt, tt * tt])
    x, y = float(a @ np.array(fit["cx"])), float(a @ np.array(fit["cy"]))
    ra, dec = _untangent(fit["ra0"], fit["dec0"], x, y)
    s_fit = RADIUS_K * math.sqrt(2.0 * max(float(a @ np.array(fit["cov"]) @ a), 0.0))
    tj = fit["jds"]
    model = JERK_TYP / 6.0 * abs((jd - tj[0]) * (jd - 0.5 * (tj[0] + tj[-1])) * (jd - tj[-1]))
    return float(ra), float(dec), float(math.hypot(s_fit, model))


def trust_days(fit: dict, limit_arcsec: float = TRUST_ARCSEC, horizon_days: float = 60.0) -> dict:
    """How far before the first and after the last position the path stays within ``limit_arcsec``:
    {"before_days", "after_days"} (to 0.01 day, at most ``horizon_days``)."""
    out = {}
    for key, edge, sgn in (("after_days", fit["jds"][-1], 1), ("before_days", fit["jds"][0], -1)):
        lo, hi = 0.0, horizon_days
        if path_at(fit, edge + sgn * hi)[2] <= limit_arcsec:
            out[key] = horizon_days; continue
        if path_at(fit, edge)[2] > limit_arcsec:
            out[key] = 0.0; continue
        while hi - lo > 0.01:
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if path_at(fit, edge + sgn * m)[2] <= limit_arcsec else (lo, m)
        out[key] = round(lo, 2)
    return out


def motion_positions(motion: dict) -> list[dict]:
    """The positions a motion dict carries: its own "positions" list (2 or more), else the two ends of its measured
    rate over ``baseline_days`` (default: one hour, a same-night mover) centred on its jd."""
    if motion.get("positions") and len(motion["positions"]) >= 2:
        return [{"jd": float(p["jd"]), "ra_deg": float(p["ra_deg"]), "dec_deg": float(p["dec_deg"])} for p in motion["positions"]]
    jd0, ra0, dec0 = float(motion["jd"]), float(motion["ra_deg"]), float(motion["dec_deg"])
    half = 0.5 * float(motion.get("baseline_days") or 1.0 / 24.0)
    out = []
    for s in (-half, half):
        m = s * 1440.0
        dec = dec0 + float(motion["ddec_arcsec_min"]) * m / 3600.0
        ra = ra0 + float(motion["dra_arcsec_min"]) * m / 3600.0 / max(math.cos(math.radians(dec)), 1e-6)
        out.append({"jd": jd0 + s, "ra_deg": ra % 360.0, "dec_deg": dec})
    return out


def _jd(ts: float) -> float:
    return ts / 86400.0 + 2440587.5


def _ts(jd: float) -> float:
    return (jd - 2440587.5) * 86400.0


HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"


def horizons(obj: str, start_ts: float, days: float, step_min: float, timeout: float = 30.0) -> tuple[list, float | None]:
    """JPL Horizons' astrometric RA/Dec (ICRF, the plate solve's frame) for a numbered or named minor planet, seen
    from the Earth's CENTRE (500@399): no site position leaves this computer (the parallax this leaves out is a few
    arcsec for a main-belt rock, inside the check's window). ([[ts, ra_h, dec], ...], V mag or None); raises on
    any failure (the caller falls back to the MPCORB copy)."""
    import urllib.parse
    import urllib.request
    t0 = time.strftime("%Y-%m-%d %H:%M", time.gmtime(start_ts))
    t1 = time.strftime("%Y-%m-%d %H:%M", time.gmtime(start_ts + days * 86400))
    q = {"format": "json", "COMMAND": f"'{obj};'", "EPHEM_TYPE": "OBSERVER", "CENTER": "'500@399'",
         "START_TIME": f"'{t0}'", "STOP_TIME": f"'{t1}'", "STEP_SIZE": f"'{int(round(step_min))} m'",
         "QUANTITIES": "'1,9'", "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES", "MAKE_EPHEM": "YES", "OBJ_DATA": "NO"}
    req = urllib.request.Request(HORIZONS + "?" + urllib.parse.urlencode(q), headers={"User-Agent": "AstroCave"})
    r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())["result"]
    if "$$SOE" not in r:
        raise ValueError(f"Horizons: no ephemeris for {obj} ({r.strip().splitlines()[-1][:120] if r.strip() else ''})")
    eph, vmag = [], None
    for line in r.split("$$SOE", 1)[1].split("$$EOE", 1)[0].strip().splitlines():
        c = [x.strip() for x in line.split(",")]
        ts = time.mktime(time.strptime(c[0], "%Y-%b-%d %H:%M")) - time.timezone
        eph.append([round(ts, 1), round(float(c[3]) / 15.0 % 24.0, 7), round(float(c[4]), 6)])
        if vmag is None and c[5] not in ("", "n.a."):
            vmag = float(c[5])
    if len(eph) < 2:
        raise ValueError(f"Horizons: {len(eph)} point(s) for {obj}")
    return eph, vmag


def predict(obj: str, ra_deg: float | None = None, dec_deg: float | None = None, motion: dict | None = None,
            start_ts: float | None = None, days: float = DAYS, step_min: float = STEP_MIN,
            use_horizons: bool = True) -> dict:
    """{"name", "how": "orbit" | "motion", "vmag", "ephem": [[ts, ra_h, dec], ...]}. A known minor planet by its
    number or name (MPCORB copy); else ``motion`` {"jd", "ra_deg", "dec_deg", "dra_arcsec_min" (RA * cos Dec),
    "ddec_arcsec_min"} straight on."""
    start = time.time() if start_ts is None else float(start_ts)
    ts = start + np.arange(0, days * 86400 + 1, step_min * 60.0)
    try:
        from . import mpcorblocal, orbitview
        z = mpcorblocal._load(mpcorblocal.ARRAYS)
        i = orbitview._index(str(obj))
    except (ValueError, OSError, KeyError):
        i = None
    if i is not None and use_horizons:
        # the MPCORB two-body path put 3392 Setouchi 19" off JPL's (perturbations since the orbit's
        # epoch); Horizons first, the local copy when it cannot be reached
        why = ""
        for attempt in range(3):   # one Horizons failure must not fall back silently (21" not 4")
            try:
                eph, vmag = horizons(str(obj).strip(), start, days, step_min)
                return {"name": str(mpcorblocal._load(mpcorblocal.ARRAYS)["name"][i]), "how": "orbit",
                        "source": "JPL Horizons (geocentric)", "vmag": vmag, "ephem": eph}
            except Exception as exc:  # noqa: BLE001 - offline or unknown to Horizons: the local copy, SAID
                why = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(5 * (attempt + 1))
        horizons_error = why
    if i is not None:
        idx = np.array([i])
        eph = []
        for t in ts:
            r, d, *_ = mpcorblocal._radec(z, idx, _jd(float(t)))
            eph.append([round(float(t), 1), round(float(r[0]) / 15.0 % 24.0, 7), round(float(d[0]), 6)])
        vmag = None
        try:
            near = mpcorblocal.cone(eph[0][1] * 15.0, eph[0][2], 0.05, _jd(eph[0][0]), 25.0)
            hit = [a for a in near if a["name"] == str(z["name"][i])]
            vmag = hit[0]["vmag"] if hit else None
        except Exception:  # noqa: BLE001 - the brightness is a nicety
            pass
        out = {"name": str(z["name"][i]), "how": "orbit", "source": "MPCORB copy (two-body)", "vmag": vmag, "ephem": eph}
        if use_horizons and locals().get("horizons_error"):
            out["source"] = f"MPCORB copy (two-body): JPL Horizons could not be reached ({locals()['horizons_error']})"
        return out
    if not motion:
        raise ValueError(f"{obj} is not in the MPCORB copy and no motion was given: no path to follow")
    motion = dict(motion)
    motion.setdefault("ra_deg", ra_deg)
    motion.setdefault("dec_deg", dec_deg)
    fit = fit_path(motion_positions(motion))
    eph, radius = [], []
    for t in ts:
        ra, dec, r = path_at(fit, _jd(float(t)))
        if abs(dec) > 89.9:
            break
        eph.append([round(float(t), 1), round(ra / 15.0 % 24.0, 7), round(dec, 6)])
        radius.append(round(r, 1))
    tr = trust_days(fit)
    n = len(fit["jds"])
    src = (f"{n} measured positions over {fit['jds'][-1] - fit['jds'][0]:.2f} days: "
           + ("rate + acceleration fitted" if fit["model"] == "curve" else "a straight line (no acceleration from these)")
           + f"; good to {TRUST_ARCSEC:.0f}\" for {tr['after_days']:.1f} days after the last position")
    return {"name": str(obj), "how": "motion", "source": src, "vmag": motion.get("vmag"), "ephem": eph,
            "radius_arcsec": radius, "fit": {k: fit[k] for k in ("model", "sigma_arcsec", "rate_arcsec_day",
                                                                 "accel_arcsec_day2", "residual_arcsec")},
            "trust": tr, "trust_arcsec": TRUST_ARCSEC}


def at(ephem: list, ts: float) -> tuple[float, float] | None:
    """(RA deg, Dec deg) on the path at unix time ts, straight between its points; None outside."""
    if not ephem or ts < ephem[0][0] or ts > ephem[-1][0]:
        return None
    for (t0, r0, d0), (t1, r1, d1) in zip(ephem, ephem[1:]):
        if t0 <= ts <= t1:
            f = 0.0 if t1 == t0 else (ts - t0) / (t1 - t0)
            dr = (r1 - r0 + 12.0) % 24.0 - 12.0
            return ((r0 + f * dr) % 24.0) * 15.0, d0 + f * (d1 - d0)
    return None


def _png(a: np.ndarray) -> str:
    from PIL import Image
    lo, hi = np.percentile(a, 5), np.percentile(a, 99.7)
    v = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    im = Image.fromarray((v * 255).astype(np.uint8)).resize((a.shape[1] * 3, a.shape[0] * 3), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def check(name: str, files: list[Path], ephem: list, work: Path, say=print, radius: list | None = None) -> dict:
    """The follow-up frames looked at along the predicted path (see the module's words). ``radius``: the path's
    uncertainty at each ephemeris point (predict's "radius_arcsec"), said with the verdict."""
    from astropy.io import fits as afits
    from scipy import ndimage
    from . import align
    from .packed import fits as pfits
    from .run import solve
    from .trackstack import _mid_jd, _measure
    files = sorted(files)
    if len(files) < 4:
        raise ValueError(f"{len(files)} frames of {name}: too few to check (4 or more)")
    say(f"{len(files)} frames of {name}: aligning")
    R = align.luminance(files[0])
    rs = align.stars(R, 4000)
    A, ts = [], []
    for f in files:
        lum = R if f == files[0] else align.luminance(f)
        M = np.array([[1.0, 0, 0], [0, 1.0, 0]]) if f == files[0] else align.match(align.stars(lum, 4000), rs)
        jd = _mid_jd(f)
        if M is not None and jd is not None:
            A.append(align.warp(lum, M, R.shape))
            ts.append(_ts(jd))
    if len(A) < 4:
        raise ValueError("fewer than 4 frames could be aligned")
    A = np.nan_to_num(np.stack(A).astype(np.float32))
    ts = np.array(ts)
    still = np.median(A, axis=0)
    h0 = pfits.getheader(files[0])
    mid = at(ephem, float(np.median(ts)))
    if mid is None:
        raise ValueError("the frames were taken outside the predicted path's times")
    say("plate solving the stack")
    w = solve(still - np.median(still), work / "solve", mid[0], mid[1], float(h0.get("FOCALLEN") or 360),
              float(h0.get("XPIXSZ") or 3.76))
    if w is None:
        raise ValueError("Siril could not plate-solve the follow-up frames")
    sm = align.SkyMap(w, still.shape[0])
    scale = sm.scale_arcsec()
    pred = []
    for t in ts:
        p = at(ephem, float(t))
        pred.append(sm.to_pixel(*p) if p else (np.nan, np.nan))
    pred = np.array(pred)
    h, wd = still.shape
    xm, ym = pred[np.argmin(np.abs(ts - np.median(ts)))]
    out = {"name": name, "frames": int(len(ts)), "arcsec_per_pixel": round(scale, 2),
           "night_mid_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(float(np.median(ts)))),
           "jd_mid": round(_jd(float(np.median(ts))), 5), "predicted_ra_dec": [round(mid[0], 6), round(mid[1], 6)],
           "predicted_pixel": [round(float(xm), 1), round(float(ym), 1)]}
    if radius:
        k = int(np.argmin([abs(e[0] - float(np.median(ts))) for e in ephem]))
        out["path_radius_arcsec"] = radius[min(k, len(radius) - 1)]
    R_ = int(min(SEARCH_ARCSEC / scale, 200))
    big = HALF + R_
    if not (big + 2 < xm < wd - big - 2 and big + 2 < ym < h - big - 2):
        out.update(seen=False, verdict="the predicted place is off the frames (or too near their edge): the scope "
                                       "was not pointed at it, or the path is far off")
        return out
    # each frame less the stars ON THAT PATCH, taken only from the frames where the rock had moved at least
    # AWAY_FWHM star widths on (a median of all frames holds a slow rock still and takes it out with the stars)
    from .search import psf_width
    fwhm = float(psf_width(still - np.median(still)))
    away = AWAY_FWHM * fwhm
    cuts, kept = [], []
    for k, (x, y) in enumerate(pred):
        ix, iy = int(round(x)), int(round(y))
        far = [j for j in range(len(pred)) if math.hypot(*(pred[j] - pred[k])) >= away]
        if len(far) < MIN_FAR:
            continue
        sl = (slice(iy - big - 1, iy + big + 2), slice(ix - big - 1, ix + big + 2))
        p = A[k][sl]
        if p.shape != (2 * big + 3,) * 2:
            continue
        ref = np.median(np.stack([A[j][sl] for j in far]), axis=0)
        cuts.append(ndimage.shift(p - ref, (iy - y, ix - x), order=1)[1:-1, 1:-1])
        kept.append(k)
    out["moved_arcsec"] = round(float(np.hypot(*(pred[-1] - pred[0]))) * scale, 1)
    out["star_fwhm_arcsec"] = round(fwhm * scale, 1)
    if len(cuts) < 4:
        out.update(seen=False, verdict=f"it moved only {out['moved_arcsec']}\" over these frames (stars here are "
                                       f"{out['star_fwhm_arcsec']}\" across): too little to tell it from a star; a "
                                       "longer block (or a second visit) is needed")
        return out
    C = np.stack(cuts)

    def stack(S):
        med = np.median(S, 0)
        sd = 1.4826 * np.median(np.abs(S - med), 0) + 1e-6
        keep = np.abs(S - med) <= 3 * sd
        return np.where(keep, S, 0).sum(0) / np.maximum(keep.sum(0), 1)
    T = stack(C)
    sm_ = ndimage.gaussian_filter(T, 1.0)
    n2 = len(C) // 2
    T1, T2 = stack(C[:n2]), stack(C[n2:])
    sm_ = ndimage.gaussian_filter(T, 1.0)
    # the same leftovers added with the sky held still (each cut moved back by its frame's path offset)
    Fx = stack(np.stack([ndimage.shift(c, (ym - pred[k][1], xm - pred[k][0]), order=1, cval=0.0)
                         for k, c in zip(kept, C)]))

    def look(r):
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        win = np.where(np.hypot(xx, yy) <= r, sm_[big - r:big + r + 1, big - r:big + r + 1], -np.inf)
        jy, jx = np.unravel_index(int(np.argmax(win)), win.shape)
        px, py = big + jx - r, big + jy - r
        _, sn, cx, cy = _measure(np.pad(T, HALF, mode="reflect"), px + HALF, py + HALF)
        hv = [float(_measure(np.pad(S, HALF, mode="reflect"), px + HALF, py + HALF)[1]) for S in (T1, T2)]
        dx, dy = px + cx - big, py + cy - big
        held = float(_measure(np.pad(Fx, HALF, mode="reflect"), px + HALF, py + HALF)[1])
        agree = min(hv) / max(max(hv), 1e-6) >= HALVES_AGREE
        moves = not (held == held) or float(sn) >= FOLLOW_GAIN * max(held, 0.0)
        return {"px": px, "py": py, "dx": dx, "dy": dy, "sn": float(sn), "halves": hv, "held_sn": held,
                "agree": agree, "moves": moves, "ok": bool(sn >= SEEN_SN and min(hv) >= HALF_SN and agree)}
    rn = max(int(math.ceil(NEAR_ARCSEC / scale)), 3)
    L = look(min(rn, R_))
    where = "at the prediction"
    if not L["ok"]:
        W = look(R_)
        # away from the prediction only a spot in both halves alike, with no star under it, counts
        W["ok"] = bool(W["ok"] and W["moves"])
        if W["ok"] or W["sn"] > L["sn"]:
            L, where = W, "away from the prediction (wide search)"
    px, py, dx, dy, sn, halves = L["px"], L["py"], L["dx"], L["dy"], L["sn"], L["halves"]
    # along / across the path: the predicted motion's direction on the frames
    v = pred[-1] - pred[0]
    u = v / (np.hypot(*v) or 1.0)
    along = float(dx * u[0] + dy * u[1]) * scale
    across = float(-dx * u[1] + dy * u[0]) * scale
    seen = L["ok"]
    ra, dec = sm.to_sky(xm + dx, ym + dy)
    out.update(seen=seen, sn=round(sn, 1), sn_halves=[round(x, 1) for x in halves], found_where=where,
               sn_sky_held_still=round(L["held_sn"], 1),
               o_minus_c_arcsec=round(math.hypot(dx, dy) * scale, 1) if seen else None,
               along_arcsec=round(along, 1) if seen else None, across_arcsec=round(across, 1) if seen else None,
               found_ra_dec=[round(ra, 6), round(dec, 6)] if seen else None, frames_used=int(len(C)))
    if seen:
        out["verdict"] = (f"seen on its path {where}: S/N {sn:.1f} ({halves[0]:.1f} and {halves[1]:.1f} in each "
                          f"half), {out['o_minus_c_arcsec']}\" from the prediction ({along:+.0f}\" along the path, "
                          f"{across:+.0f}\" across it)")
    else:
        why = []
        if sn >= SEEN_SN and not L["agree"]:
            why.append("the halves disagree (one half only: a star's leftover or a hot spot, not a rock)")
        if where.startswith("away") and not L["moves"]:
            why.append(f"the best spot is as strong with the sky held still (S/N {L['held_sn']:.0f}): a star's "
                       "leftover, not something moving along the path")
        out["verdict"] = (f"not seen within {R_ * scale / 60:.1f}' of the prediction (best spot S/N {sn:.1f} "
                          f"{where}, halves {halves[0]:.1f} / {halves[1]:.1f}"
                          f"{'; ' + '; '.join(why) if why else ''}): too faint for these frames, or the path is off")
    if out.get("path_radius_arcsec") and out["path_radius_arcsec"] > SEARCH_ARCSEC:
        out["verdict"] += (f" (the path is uncertain by {out['path_radius_arcsec']:.0f}\" here, more than the "
                           f"{SEARCH_ARCSEC:.0f}\" looked through: a three-night path, or a nearer night, is needed)")
    c0 = big - HALF
    out["_cut"] = _png(T[c0:c0 + 2 * HALF + 1, c0:c0 + 2 * HALF + 1] if not seen else
                       T[max(0, py - HALF):py + HALF + 1, max(0, px - HALF):px + HALF + 1])
    return out


def report(r: dict, orbit_link: str = "") -> str:
    E = html.escape
    rows = "".join(f"<tr><th>{E(k)}</th><td>{E(str(v))}</td></tr>" for k, v in r.items()
                   if not k.startswith("_") and k not in ("verdict",))
    img = f'<p><img src="{r["_cut"]}" width="360" alt="stack along the path"></p><p class="sub">The frames added ' \
          'along the predicted motion (the rock held still, the stars clipped out), as they are.</p>' if r.get("_cut") else ""
    orb = f'<p><a href="{E(orbit_link)}" target="_blank">Orbit with every sighting</a></p>' if orbit_link else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Path check {E(r.get('name', ''))}</title>
<style>body{{font:15px/1.5 -apple-system,sans-serif;margin:16px;max-width:900px}} th,td{{text-align:left;padding:3px 8px;
border-bottom:1px solid #ddd}} .sub{{color:#666;font-size:13px}}</style></head><body>
<h1>Path check: {E(r.get('name', ''))}</h1><p><b>{E(r.get('verdict', ''))}</b></p>{img}{orb}
<table>{rows}</table></body></html>"""
