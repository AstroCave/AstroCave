"""Known variables, measured every night.

The search reports what is NEW. A catalogued variable changing as its catalogue says (M 81's ES UMa, GSC 04383-01387
and TSVSC1: eclipsing binaries of 0.3-0.4 mag) is below its 50 % rule by design, so the nights' record of every
known variable in the field went unused. This module measures them: each VSX variable bright enough for the
stacks, on every usable night, against Gaia stars round it, so each search leaves a light curve per variable and
says which ones changed.

  which        VSX stars inside the picture, brighter than MAX_MAG at maximum, not at a clipped star, with no
               other catalogued star inside BLEND_PX that could carry more than BLEND_SHARE of its light
  how          the same aperture as the search (radius AP_R, a ring for the sky) on each night's stack laid on the
               reference grid; the night's zero point from COMP_MIN or more Gaia stars G COMP_MAG within
               COMP_PX that are not VSX variables themselves (median; its scatter is in the error)
  errors       measured, not assumed (M 106's first run: 56 of 80 "changed", among them rotating stars
               of 0.03 mag: the photon errors of 0.02 were far too small). On each night every comparison star is
               measured as if it were a variable, against its own neighbours. A star's colour shifts its level by a
               fixed 0.1-0.2 mag (all colours summed against Gaia G), the same every night; what a steady star's
               result does from night to night about its own mean is the error of a CHANGE, per brightness (flat
               field, focus, crowding and all). A variable's error is the larger of that and its photon error
  clipped      a night whose bright comparison stars come out too faint has clipped them (long exposures clip
               fainter stars): that night measures nothing brighter than where that begins
               and a star whose own peak holds too small a share of its light that night (flat-topped) is left
               out of that night, as a variable and as a comparison star
  gone         supernovae and novae of years ago are not measured (M 77: "SN 2018ivc 4 mag brighter" was the
               galaxy's core where it was)
  what it is   "G-like" magnitudes: all colours of the camera summed, zero point Gaia G. Good for CHANGES between
               nights (the same stars compare every night); the level can sit a few tenths off the catalogue's V
               or other band. NOT AAVSO-ready: a report needs the green channel and the chart's V comparison stars
               ("Follow" does that for one star)
  changed      a star whose nights differ by CHANGE_MIN mag and CHANGE_SIGMA times their error; and one FAR_MAG
               outside its catalogue range (an outburst, a deep fade), said apart
  precision    measured on M 81 and M 106: a steady star scattered about 0.1 mag from night to night
               in the stacks, so changes showed only from about 0.7 mag. The cause was found while
               building the frame-by-frame way (framephot.py): the frame loader's hot-pixel test took the middle out
               of stars (align.lone_hot). With that mended a night measures a steady star to 0.02-0.03 mag, and the
               "stars clipped near G 12" below were that fault, not the camera. The search now measures frame by
               frame (framephot.monitor); this module's stack way is its fallback, and its choice of stars,
               comparison stars, error model and judgement are shared. The report says the field's own figure
  phase        with VSX's period and epoch, each night's phase (0 = the epoch: an eclipse's middle, a pulsator's
               maximum), so an eclipsing binary's nights can be read against its cycle

Nothing is sent anywhere.
"""

from __future__ import annotations

import math
import re

import numpy as np

MAX_MAG = 15.5        # at maximum; fainter variables are too noisy in a night's stack to say much
MAX_STARS = 80        # the brightest this many in the field
AP_R = 5
COMP_MAG = (11.0, 15.0)
COMP_PX = 700.0       # comparison stars within this of the variable (reference pixels, ~4.5" each)
COMP_MIN = 8
COMP_MAX = 60
VAR_ARCSEC = 10.0     # a Gaia star this close to a VSX star is that variable: never a comparison star
BLEND_PX = 10.0       # the aperture and its sky ring
BLEND_SHARE = 0.10
BRIGHT_MAG = 10.5     # brighter than this at maximum, or measured brighter than COMP_MAG's bright end: clipped in the frames
ERR_BINS = np.arange(10.75, 15.76, 0.5)   # brightness bins of the measured error
ERR_BIN_MIN = 8
FLAT_TOP = 0.75       # a star whose peak is under this share of its light, against fainter stars' typical share: flat-topped
CLIPPED_MAG = 0.10    # a brightness bin whose comparison stars sit this far off their neighbours' level: clipped
# M 77 ("SN 2018ivc 4.2 mag brighter than its maximum" was the galaxy's core where the supernova was):
# one-time events of the past are not there to measure
GONE = re.compile(r"^(SN|N$|NA|NB|NC|N:|GRB|TDE|KN)", re.I)
CHANGE_MIN = 0.12
CHANGE_SIGMA = 5.0    # M 81: at 4 two steady stars were "changed" by one twilight night (the errors' tail)
FAR_MAG = 1.0
EDGE = 30


AMP_BARE_MAX = 3.0   # a bare VSX "min" under this and under the maximum is an amplitude


def _mag_of(s: str) -> tuple[float | None, bool, bool]:
    """(value, is a limit, is an amplitude) from VSX's "10.99", "<22", "(0.19)"."""
    s = (s or "").strip()
    amp = s.startswith("(")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return (float(m.group()) if m else None), ("<" in s or ">" in s), amp


def _apertures(img: np.ndarray, xy: np.ndarray, r: int = AP_R) -> tuple[np.ndarray, np.ndarray]:
    """Aperture light and its noise at each (x, y): the sum inside r less the ring's median; noise from the ring."""
    yy, xx = np.mgrid[-r - 4:r + 5, -r - 4:r + 5]
    rr = np.hypot(yy, xx)
    inner, ring = rr <= r, (rr > r + 1) & (rr <= r + 4)
    f, e = [], []
    for x, y in np.asarray(xy, float).reshape(-1, 2):
        xi, yi = int(round(x)), int(round(y))
        p = img[yi - r - 4:yi + r + 5, xi - r - 4:xi + r + 5] if yi - r - 4 >= 0 and xi - r - 4 >= 0 else None
        if p is None or p.shape != rr.shape or not np.isfinite(p).all():
            f.append(np.nan); e.append(np.nan); continue
        bg = float(np.median(p[ring]))
        sd = 1.4826 * float(np.median(np.abs(p[ring] - bg))) + 1e-9
        f.append(float(p[inner].sum() - bg * inner.sum()))
        e.append(sd * math.sqrt(inner.sum() * (1.0 + inner.sum() / ring.sum())))
    return np.array(f), np.array(e)


def _peaks(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The brightest pixel within one pixel of each (x, y)."""
    out = []
    for x, y in np.asarray(xy, float).reshape(-1, 2):
        xi, yi = int(round(x)), int(round(y))
        p = img[yi - 1:yi + 2, xi - 1:xi + 2] if yi >= 1 and xi >= 1 else np.zeros((0, 0))
        out.append(float(np.max(p)) if p.shape == (3, 3) and np.isfinite(p).all() else np.nan)
    return np.array(out)


def flat_topped(peak: np.ndarray, flux: np.ndarray, typical: float | None) -> np.ndarray:
    """True where a star's peak holds too small a share of its light: its top was clipped in the frames (on that night:
    sharper stars clip at fainter magnitudes), so its light is not all there."""
    if typical is None:
        return np.zeros(len(peak), bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (peak / flux) < FLAT_TOP * typical


def pick(variables: list[dict], field: list, to_pixel, shape, ref_bg: np.ndarray, sat_level: float) -> list[dict]:
    """The variables worth measuring, each with its reference pixel: [{..., "x", "y", "max_mag", "min_mag", "amp"}]."""
    h, w = shape
    fx = np.array([to_pixel(s.ra, s.dec) for s in field], float).reshape(-1, 2) if field else np.zeros((0, 2))
    fm = np.array([s.mag for s in field], float) if field else np.zeros(0)
    out = []
    for v in variables:
        mx, mx_lim, _ = _mag_of(v.get("max", ""))
        if mx is None or mx_lim or mx > MAX_MAG or mx < BRIGHT_MAG:
            continue
        if GONE.match((v.get("type") or "").strip()):
            continue                                   # a supernova or nova of years ago: its place now holds only its host
        x, y = to_pixel(v["ra"], v["dec"])
        if not (EDGE < x < w - EDGE and EDGE < y < h - EDGE):
            continue
        if float(np.nanmax(ref_bg[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3])) >= sat_level:
            continue                                   # clipped in the reference: its light is not all there
        mn, mn_lim, amp = _mag_of(v.get("min", ""))
        # M 108 (NSVS 2601262 "12.8 mag FAINTER than its catalogue minimum (0.95)"): an amplitude given
        # without its brackets. A minimum is never brighter than the maximum: a small one under it is the amplitude
        if not amp and mn is not None and not mn_lim and mn < mx and mn < AMP_BARE_MAX:
            amp = True
        amp_mag = mn if amp else (mn - mx if mn is not None and not mn_lim else None)
        if len(fx):
            d = np.hypot(fx[:, 0] - x, fx[:, 1] - y)
            near = (d < BLEND_PX) & (d > 0.7)          # another star in the aperture (the variable itself sits at ~0)
            if near.any() and 10 ** (-0.4 * (fm[near].min() - mx)) > BLEND_SHARE:
                continue
        out.append({**v, "x": float(x), "y": float(y), "max_mag": mx, "min_mag": None if amp else mn,
                    "amp": None if amp_mag is None else round(float(amp_mag), 3)})
    out.sort(key=lambda v: v["max_mag"])
    return out[:MAX_STARS]


def comparison_stars(field: list, variables: list[dict], to_pixel, shape, ref_bg: np.ndarray, sat_level: float) -> np.ndarray:
    """Gaia stars fit to compare with: rows (x, y, G). In the magnitude range, on the picture, not clipped, and not
    themselves in VSX."""
    h, w = shape
    vra = np.array([v["ra"] for v in variables], float)
    vde = np.array([v["dec"] for v in variables], float)
    rows = []
    for s in field:
        if not COMP_MAG[0] < s.mag < COMP_MAG[1]:
            continue
        if len(vra):
            d = np.hypot((vra - s.ra) * math.cos(math.radians(s.dec)), vde - s.dec) * 3600.0
            if d.min() < VAR_ARCSEC:
                continue
        x, y = to_pixel(s.ra, s.dec)
        if EDGE < x < w - EDGE and EDGE < y < h - EDGE and ref_bg[int(y), int(x)] < sat_level:
            rows.append((x, y, s.mag))
    rows = np.array(rows, float).reshape(-1, 3)
    if len(rows) and field:   # alone in its aperture and ring, as the variables must be
        fx = np.array([to_pixel(s.ra, s.dec) for s in field], float).reshape(-1, 2)
        fm = np.array([s.mag for s in field], float)
        from scipy.spatial import cKDTree
        tree = cKDTree(fx)
        keep = []
        for x, y, g in rows:
            near = [j for j in tree.query_ball_point((x, y), BLEND_PX) if math.hypot(fx[j, 0] - x, fx[j, 1] - y) > 0.7]
            keep.append(not near or 10 ** (-0.4 * (fm[near].min() - g)) <= BLEND_SHARE)
        rows = rows[np.array(keep, bool)]
    return rows


def _residuals(comps: np.ndarray, zp_all: np.ndarray) -> np.ndarray:
    """Each comparison star measured as if it were a variable: its zero point less its neighbours' median (NaN where
    it could not be measured)."""
    from scipy.spatial import cKDTree
    res = np.full(len(comps), np.nan)
    ok = np.where(np.isfinite(zp_all))[0]
    if len(ok) < 3 * ERR_BIN_MIN:
        return res
    tree = cKDTree(comps[ok, :2])
    for j in ok:
        nb = ok[tree.query_ball_point(comps[j, :2], COMP_PX)]
        nb = nb[nb != j]
        if len(nb) >= COMP_MIN:
            d = np.hypot(comps[nb, 0] - comps[j, 0], comps[nb, 1] - comps[j, 1])
            res[j] = zp_all[j] - np.median(zp_all[nb[np.argsort(d)[:COMP_MAX]]])
    return res


def _binned(g: np.ndarray, val: np.ndarray, spread: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per brightness bin: the robust spread of ``val`` (or its median). Bins with too few stars are left out."""
    cen, out = [], []
    for lo, hi in zip(ERR_BINS[:-1], ERR_BINS[1:]):
        m = (g >= lo) & (g < hi) & np.isfinite(val)
        if m.sum() >= ERR_BIN_MIN:
            med = float(np.median(val[m]))
            cen.append((lo + hi) / 2)
            out.append(1.4826 * float(np.median(np.abs(val[m] - med))) if spread else med)
    return np.array(cen), np.array(out)


def error_model(comps: np.ndarray, res: dict) -> dict:
    """From the comparison stars' own results on every night ({night: residuals}): per night
      "change"  (bin centres, sigma): how much a steady star's result differs from its own mean over the nights. A
                star's colour shifts its level by a fixed amount (0.1-0.2 mag here: all colours summed against Gaia
                G), the same every night, so it drops out: this is the error of a CHANGE
      "level"   (bin centres, sigma): the spread of the level itself (colour and all): the error against a catalogue
      "bright"  the brightest magnitude that night measures truly: brighter comparison stars come out too faint
                (clipped in the frames: long exposures clip fainter stars)
    Nights whose comparison stars could not be measured are left out."""
    nights = [n for n in res if np.isfinite(res[n]).sum() >= 3 * ERR_BIN_MIN]
    if not nights:
        return {}
    R = np.array([res[n] for n in nights])
    count = np.isfinite(R).sum(axis=0)
    mean = np.where(count >= 2, np.nansum(R, axis=0) / np.maximum(count, 1), np.nan)
    g = comps[:, 2]
    out = {}
    for i, n in enumerate(nights):
        lev_c, lev_s = _binned(g, R[i], True)
        if not len(lev_c):
            continue
        # with N nights the mean took 1/N of each star's own scatter with it
        fac = np.sqrt(np.maximum(count, 2) / np.maximum(count - 1, 1))
        chg_c, chg_s = _binned(g, (R[i] - mean) * fac, True) if len(nights) >= 2 else (lev_c, lev_s)
        if not len(chg_c):
            chg_c, chg_s = lev_c, lev_s
        med_c, med = _binned(g, R[i], False)
        bright = COMP_MAG[0] - 0.25
        for c, m_ in zip(med_c, med):                      # from the bright end down, while the stars come out too faint
            if m_ < -CLIPPED_MAG:                          # too faint for their Gaia brightness: light lost to clipping
                bright = float(c) + 0.25
            else:
                break
        out[n] = {"change": (chg_c, chg_s), "level": (lev_c, lev_s), "bright": bright}
    return out


def measure(stars: list[dict], comps: np.ndarray, images: dict, night_jd: dict) -> dict:
    """Each star's magnitude on each night: adds "points" [{night, jd, mag, err, err_level, comps, phase}]. Returns
    each night's measured errors ({night: {"change": [[mag, sigma], ...], "level": [...], "bright": mag}})."""
    xy = np.array([(v["x"], v["y"]) for v in stars], float).reshape(-1, 2)
    for v in stars:
        v["points"] = []
    zps, res, typical = {}, {}, {}
    for n in sorted(images):
        img = images[n]
        if img is None or not len(comps):
            continue
        cf, ce = _apertures(img, comps[:, :2])
        # M 106 (stars of 12.3-12.8 "changed" 0.3-0.5 mag between nights; these exposures clip stars near
        # G 12, more on a sharp night): the share of a star's light in its peak, against fainter stars' typical share
        with np.errstate(invalid="ignore", divide="ignore"):
            share = _peaks(img, comps[:, :2]) / cf
        faint = (comps[:, 2] > COMP_MAG[1] - 1.5) & np.isfinite(share) & (cf > 20 * ce)
        typical[n] = float(np.median(share[faint])) if faint.sum() >= ERR_BIN_MIN else None
        clipped = flat_topped(share * cf, cf, typical[n])
        zps[n] = comps[:, 2] + 2.5 * np.log10(np.where((cf > 0) & ~clipped, cf, np.nan))
        res[n] = _residuals(comps, zps[n])
    models = error_model(comps, res)
    for n in sorted(models):
        zp_all, model = zps[n], models[n]
        vf, ve = _apertures(images[n], xy)
        vclip = flat_topped(_peaks(images[n], xy), vf, typical.get(n))
        for i, v in enumerate(stars):
            if not np.isfinite(vf[i]) or vf[i] <= 0 or vf[i] < 5 * ve[i]:
                continue
            if vclip[i]:
                v["clipped"] = v.get("clipped", 0) + 1     # flat-topped on this night: its light is not all there
                continue
            d = np.hypot(comps[:, 0] - v["x"], comps[:, 1] - v["y"])
            use = np.isfinite(zp_all) & (d < COMP_PX) & (d > 2 * AP_R)
            if use.sum() < COMP_MIN:
                continue
            z = zp_all[use][np.argsort(d[use])[:COMP_MAX]]
            zp = float(np.median(z))
            z_err = 1.4826 * float(np.median(np.abs(z - zp))) / math.sqrt(len(z))
            mag = zp - 2.5 * math.log10(vf[i])
            if mag < model["bright"]:
                continue                               # brighter than this night measures truly: clipped in its frames
            photon = math.hypot(1.0857 * ve[i] / vf[i], z_err)
            p = {"night": n, "jd": round(float(night_jd[n]), 5) if n in night_jd else None, "mag": round(mag, 3),
                 "err": round(max(photon, float(np.interp(mag, *model["change"])), 0.005), 3),
                 "err_level": round(max(photon, float(np.interp(mag, *model["level"]))), 3), "comps": int(len(z))}
            if v.get("period") and v.get("epoch") and p["jd"]:
                p["phase"] = round(((p["jd"] - v["epoch"]) / v["period"]) % 1.0, 3)
            v["points"].append(p)
    return {n: {"change": [[round(float(a_), 2), round(float(b_), 3)] for a_, b_ in zip(*m["change"])],
                "level": [[round(float(a_), 2), round(float(b_), 3)] for a_, b_ in zip(*m["level"])],
                "bright": round(float(m["bright"]), 2)} for n, m in models.items()}


def judge(v: dict) -> None:
    """Adds "spread", "changed" and "note" from the star's points."""
    pts = v.get("points") or []
    v["changed"], v["far"], v["note"] = False, False, ""
    if not pts:
        v["note"] = ("too bright for these exposures (clipped)" if v.get("clipped") else
                     "not measured (too faint in the stacks, or too few comparison stars)")
        return
    m = np.array([p["mag"] for p in pts]); e = np.array([p["err"] for p in pts])
    v["mean_mag"] = round(float(np.mean(m)), 2)
    if len(pts) >= 2:
        i, j = int(np.argmin(m)), int(np.argmax(m))
        spread = float(m[j] - m[i])
        v["spread"] = round(spread, 3)
        sig = spread / math.hypot(e[i], e[j])
        v["changed"] = bool(spread >= CHANGE_MIN and sig >= CHANGE_SIGMA)
        if v["changed"]:
            v["note"] = (f"changed {spread:.2f} mag: brightest {m[i]:.2f} on {pts[i]['night']}, faintest {m[j]:.2f} on "
                         f"{pts[j]['night']}" + (f" (catalogue amplitude {v['amp']:.2f})" if v.get("amp") else ""))
    lo, hi = v.get("max_mag"), v.get("min_mag")
    el = np.array([p.get("err_level", p["err"]) for p in pts])
    out = ("BRIGHTER", lo - float(m.min()), lo, "maximum", int(np.argmin(m)), "an outburst?") \
        if lo is not None and float(m.min()) < lo - FAR_MAG - 2 * float(el[int(np.argmin(m))]) else \
          ("FAINTER", float(m.max()) - hi, hi, "minimum", int(np.argmax(m)), "a deep fade?") \
        if hi is not None and float(m.max()) > hi + FAR_MAG + 2 * float(el[int(np.argmax(m))]) else None
    if out:
        way, by, cat, end, k, what = out
        # M 81 (frame by frame: a 13.7 mag eclipsing binary read 12.4 and NSV 4753 13.0 against 11-11.8,
        # the same on all four nights): a star that sits off its catalogue range and does NOT change is another band,
        # a neighbour in the aperture or a doubtful catalogue entry, not an event
        if v["changed"] or len(pts) == 1:
            v["far"] = True
            v["note"] = (f"{by:.1f} mag {way} than its catalogue {end} ({cat:g}) on {pts[k]['night']}: {what}  "
                         + (v["note"] or "(one night so far)")).strip()
        else:
            v["offset"] = round(float(by if way == "FAINTER" else -by), 2)
            v["note"] = (f"steady, {by:.1f} mag {way.lower()} than its catalogue {end} ({cat:g}) on every night: another "
                         "band, a neighbour in the aperture or the catalogue's entry, not a change")
    if not v["note"]:
        v["note"] = "steady within its errors" if len(pts) >= 2 else "one night so far"


def monitor(variables: list[dict], field: list, to_pixel, ref_bg: np.ndarray, sat_level: float, images: dict,
            night_jd: dict, say=print) -> dict:
    """The whole pass. ``images``: night -> that night's stack on the reference grid, sky removed (or None)."""
    stars = pick(variables, field, to_pixel, ref_bg.shape, ref_bg, sat_level)
    if not stars:
        return {"stars": [], "measured": 0, "changed": 0, "far": 0, "in_field": len(variables), "nights": sorted(images)}
    comps = comparison_stars(field, variables, to_pixel, ref_bg.shape, ref_bg, sat_level)
    models = measure(stars, comps, images, night_jd)
    for v in stars:
        judge(v)
    keep = ("name", "type", "ra", "dec", "max", "min", "band", "period", "epoch", "amp", "x", "y", "points", "mean_mag", "clipped",
            "spread", "changed", "far", "note", "offset")
    rows = [{k: v.get(k) for k in keep} for v in stars]
    rows.sort(key=lambda v: (not v["far"], not v["changed"], -(v.get("spread") or 0)))
    out = {"stars": rows, "measured": sum(bool(v["points"]) for v in rows), "changed": sum(v["changed"] for v in rows),
           "far": sum(v["far"] for v in rows), "in_field": len(variables), "nights": sorted(n for n in images if images[n] is not None),
           "comparison_stars": int(len(comps)), "measured_error": models}
    sig = [b for m in models.values() for _, b in m["change"]]
    if sig:   # what these nights can show: a steady star's night-to-night scatter, and the change that stands out of it
        out["precision_mag"] = round(float(np.median(sig)), 2)
        out["shows_changes_from_mag"] = round(max(CHANGE_MIN, CHANGE_SIGMA * math.sqrt(2.0) * float(np.median(sig))), 1)
    say(f"known variables: {out['measured']} of {len(variables)} in the field measured on {len(out['nights'])} nights, "
        f"{out['changed']} changed, {out['far']} far outside their catalogue range")
    return out


def html(vr: dict, esc) -> str:
    """The report's section: the changed ones open (with their frames when measured frame by frame), the rest folded."""
    if not vr or not vr.get("stars"):
        return ""
    nights = vr.get("nights") or []
    by_frames = vr.get("method") == "frames"

    def row(v):
        by = {p["night"]: p for p in v.get("points") or []}
        cells = "".join(
            (f'<td class="num">{by[n]["mag"]:.2f}<span class="meta"> ±{by[n]["err"]:.2f}'
             + (f' φ{by[n]["phase"]:.2f}' if by[n].get("phase") is not None else "") + "</span></td>") if n in by
            else '<td class="num meta">–</td>' for n in nights)
        per = f'{v["period"]:.4g} d' if v.get("period") else ""
        cls = "far" if v.get("far") else "chg" if v.get("changed") else ""
        return (f'<tr class="{cls}"><td><b>{esc(v["name"])}</b><div class="meta">{v["ra"]:.5f} {v["dec"]:+.5f}</div></td>'
                f'<td>{esc(v.get("type") or "")}</td><td class="num">{esc(str(v.get("max") or ""))}–{esc(str(v.get("min") or ""))} '
                f'<span class="meta">{esc(v.get("band") or "")}</span></td><td class="num">{per}</td>{cells}'
                f'<td>{esc(v.get("note") or "")}</td></tr>')
    head = ("<thead><tr><th>Variable (VSX)</th><th>Type</th><th class='num'>Catalogue range</th><th class='num'>Period</th>"
            + "".join(f"<th class='num'>{esc(n[5:])}</th>" for n in nights) + "<th>What it did</th></tr></thead>")
    hot = [v for v in vr["stars"] if v.get("far") or v.get("changed")]
    rest = [v for v in vr["stars"] if not (v.get("far") or v.get("changed")) and v.get("points")]
    table = lambda rows: f'<div class="tablewrap"><table class="vars">{head}<tbody>{"".join(row(v) for v in rows)}</tbody></table></div>'  # noqa: E731
    prec = (f' <b>These nights measure a steady star to about ±{vr["precision_mag"]:.2f} mag a night, so a change shows from '
            f'about {vr["shows_changes_from_mag"]:.2g} mag</b>' + (
                "." if by_frames else " (smaller ones, such as most eclipsing binaries' 0.3-0.4 mag, are recorded in the "
                                      "table but not called changes).")) if vr.get("precision_mag") else ""
    how = (f'each was measured on every single frame ({vr.get("frames", 0)} frames) where the camera recorded it, against Gaia '
           'stars round it; a night is the median of its frames' + (
               f' (one frame: about ±{vr["frame_precision_mag"]:.2f} mag)' if vr.get("frame_precision_mag") else "")
           ) if by_frames else 'each was measured on every usable night\'s stack against Gaia stars round it'
    parts = [f'<p class="meta">{vr["measured"]} of the field\'s {vr["in_field"]} VSX variables are bright enough to measure '
             f'(to about magnitude {MAX_MAG:g} at maximum); {how}. Magnitudes are "G-like" (all colours summed, Gaia G zero '
             'point): right for changes, a few tenths off the catalogue\'s own band, and not AAVSO-ready (Follow measures one '
             'star properly). φ is the phase in the star\'s catalogued cycle (0 = an eclipse\'s middle or a pulsator\'s '
             f'maximum).{prec}' + (' Every frame\'s value is in <code>variables_frames.csv</code> beside this report.'
                                   if by_frames else "") + '</p>']
    if hot:
        parts.append(f"<h3>Changed: {len(hot)}</h3>" + table(hot))
        if by_frames:
            from . import framephot
            for v in hot[:12]:
                g = framephot.svg(v)
                if g:
                    parts.append(f'<figure class="lc"><figcaption><b>{esc(v["name"])}</b> <span class="meta">{esc(v.get("type") or "")}'
                                 f' · every frame, a panel a night; up is brighter; dashes: the night\'s value</span></figcaption>{g}</figure>')
    else:
        parts.append("<p>None changed by more than its errors.</p>")
    if rest:
        parts.append(f'<details class="aside"><summary>Steady, or one night so far: {len(rest)}</summary>{table(rest)}</details>')
    return ('<section class="panel" id="variables"><p class="eyebrow">Known variables</p><h2>Known variables, '
            + ("frame by frame" if by_frames else "night by night") + '</h2>' + "".join(parts) + "</section>")


CSS = ("table.vars tr.far td{background:rgba(220,80,60,.14)}table.vars tr.chg td{background:rgba(230,180,60,.12)}"
       "table.vars td .meta{font-size:.82em}figure.lc{margin:.8em 0}")
