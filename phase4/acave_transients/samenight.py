"""Movers within one night: two looks at the same field, linked as a bright spot and its own dark spot.

The asteroid-field test ("Asteroid field Taurus", two looks 43 min apart): 3 of 19 known asteroids to
V 17.5 caught, 0 false. The misses were the search's own rule, not faintness: an asteroid that moved only ~5 px between
the looks sits next to its own dark spot from the other look, and find() sets every bright/dark pair aside as a
misaligned star ((1032) Pafuri, V 15.2, lost at difference S/N 24-33). Letting every pair link (a what-if) found more
but added 10 false movers, all bright-star residuals "moving" 1-2 px (0.05-0.08 deg/day).

So a night with two looks (a break in its frames, or one night only: its two halves) is searched here as well:
look 2 minus look 1, both matched as the search matches a night to its reference. A bright spot (where it is in look 2)
and a dark spot (where it was in look 1) are one mover when ALL of these hold:

  * both ends are star-shaped (a trail or a satellite streak is not; nothing sharper than the stars: a hot pixel or a
    cosmic ray is not), each at least END_SIGMA and together PAIR_SIGMA (in quadrature) in the difference;
  * they are at least OFFSET_FWHM star widths apart (a misaligned star's dipole is 1-2 px) and the implied rate is
    RATE[0]-RATE[1] deg/day (slower: a misaligned star; faster: a satellite or a glint);
  * each look's own halves agree with that motion: the spot shifts between the look's first and second half by what
    the rate predicts, in the same direction (a star residual stays put; a cosmic ray or a glint is in one half only);
  * the pair's light agrees (bright / dark within FLUX_RATIO): one object, the same light at both ends;
  * neither end is masked (saturated or flat-topped stars, the edges) nor beside a star BRIGHT_RATIO times brighter
    than the change (what is left of a bright star after subtraction);
  * the motion is not the camera's own drift between the looks (a warm pixel rides the camera, not the sky).

Everything that fails stays with the search's existing rule (a bright/dark pair is a misaligned star). The movers are
sources of kind "moving (same night)" with both positions and times, the rate and the position angle; the search's
asteroid lookup (SkyBoT / the local MPCORB copy) names them at each look's own time.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from . import align

KIND = "moving (same night)"
LOOK_GAP_MIN = 15.0      # minutes: a break in a night's frames this long splits it into two looks (the asteroid-field test: 18 min)
LOOK_GAP_SEARCH = 20.0   # minutes: in a search of several nights, a night is searched as two looks from this break on
OFFSET_FWHM = 2.0        # the ends at least this many star widths apart
RATE = (0.1, 2.0)        # deg/day
END_SIGMA = 4.0          # each end in the difference (aperture S/N)
PAIR_SIGMA = 7.0         # both ends together (quadrature)
PEAK_Z = 3.5             # peaks looked at in the aperture S/N map
FLUX_RATIO = 2.5         # bright / dark light within 1/x .. x
HALF_SIGMA = 2.0         # the spot in each half of its look (aperture S/N in that half's difference)
HALF_TOL_PX = 1.2        # a half-to-half shift within max(this, HALF_TOL_FRAC x expected) of what the rate predicts
HALF_TOL_FRAC = 0.5
HALF_SHOW_PX = 1.0       # the longer look must be long enough to show the motion between its halves (px)
CAMERA_PX = 1.5          # the motion within this of the camera's own drift between the looks: a warm pixel
BRIGHT_RATIO = 20.0      # a star this many times the end's light ...
BRIGHT_FWHM = 3.0        # ... within this many star widths: a bright-star residual
SHARP_FRAC, SHARP_MIN_PX = 0.6, 1.8   # as search.py: narrower than this is a hot pixel or a cosmic ray
MAX_ELONG = 2.5
PAIR_CONTROL_SCALES = (1.0, 1.25, 1.5, 2.0, 3.0)
ON_STAR_FWHM = 0.6      # an end within this many star widths of a star of look 1 ...
ON_STAR_RATIO = 3.0      # ... this many times the end's light: the star's leftover
SMEAR_FWHM = 3.0         # (the archive: main's pairs of 1.2-1.9 deg/day between 60-70 min halves, 22-48 a
                         # visit): a mover that crosses more than this many star widths within one look is a smear in
                         # that look's stack, never a star-shaped end: faster pairs (and tracks) are not linked


def smear_rate(fwhm: float, scale_arcsec: float, look_days: float) -> float:
    """The fastest rate (deg/day) at which a mover stays star-shaped in a look ``look_days`` long."""
    return float("inf") if look_days <= 0 else SMEAR_FWHM * fwhm * scale_arcsec / 3600.0 / look_days


# ------------------------------------------------------------------------------------------------ looks
def split_looks(frames_: list, gap_min: float = LOOK_GAP_MIN, halves: bool = False, min_frames: int = 3):
    """A night's frames (objects with .mid_jd) as two looks: split at its longest break when that is ``gap_min`` or
    more, else (``halves``) at the middle frame. (look1, look2, how) or None when either look would have fewer than
    ``min_frames``."""
    fr = sorted(frames_, key=lambda f: f.mid_jd)
    if len(fr) < 2 * min_frames:
        return None
    gaps = np.diff([f.mid_jd for f in fr]) * 1440.0
    # the longest break that leaves enough frames on both sides
    order = [int(i) for i in np.argsort(-gaps) if min_frames <= i + 1 <= len(fr) - min_frames]
    if order and gaps[order[0]] >= gap_min:
        k = order[0] + 1
        return fr[:k], fr[k:], f"a {gaps[order[0]]:.0f} min break in the frames"
    if halves:
        k = len(fr) // 2
        return fr[:k], fr[k:], "no break in the frames: the night's first and second half"
    return None


# The frame gate. In the asteroid-field test frames 7-10 were trailed (wind: star
# widths 3.6-5.1 px against 2.2-2.4, elongation 1.9-3.2 against 1.1); in a look they smear every star and fill the
# break between two looks, and they had to be left out by hand. Every frame of a night searched as looks is measured
# (frame_shape) and a frame whose stars are drawn out or swollen against the night's own is left out of the looks,
# each with its reason in the search's log and report (never silently).
GATE_ELONG = 1.6          # stars this elongated (median, second moments) are trailed whatever the night ...
GATE_ELONG_REL = 1.3      # ... and so is a frame this many times the night's median elongation (a night all a little
                          # elongated by its optics keeps its frames)
GATE_FWHM_REL = 1.4       # a frame whose stars are this many times wider than the night's median: a jump (wind,
                          # focus, cloud) (asteroid-field test: 1.5-2.3x on the trailed frames, the rest within 1.1x)


def frame_shape(lum: np.ndarray, n: int = 150) -> dict:
    """One frame's star shape: the median FWHM (px) and elongation (major/minor axis, second moments) of its bright
    unsaturated stars, and the long axis's median angle (deg, image x/y). {"fwhm", "elong", "angle", "stars"}."""
    img = np.nan_to_num(np.asarray(lum, np.float32))
    st = align.stars(img, n)
    top = 0.6 * float(np.max(img)) if img.size else 0.0
    yy, xx = np.mgrid[-6:7, -6:7]
    fw, el, an = [], [], []
    for x, y, _ in st:
        xi, yi = int(round(x)), int(round(y))
        q = img[yi - 6:yi + 7, xi - 6:xi + 7]
        if q.shape != (13, 13) or q.max() > top:
            continue
        q = np.clip(q - np.median(np.r_[q[0], q[-1]]), 0, None)
        t = q.sum()
        if t <= 0:
            continue
        my, mx = (q * yy).sum() / t, (q * xx).sum() / t
        a, b, c = (q * (xx - mx) ** 2).sum() / t, (q * (yy - my) ** 2).sum() / t, (q * (xx - mx) * (yy - my)).sum() / t
        r = math.sqrt(((a - b) / 2) ** 2 + c * c)
        l1, l2 = (a + b) / 2 + r, (a + b) / 2 - r
        fw.append(2.3548 * math.sqrt((a + b) / 2))
        el.append(math.sqrt(l1 / max(l2, 1e-6)))
        an.append(0.5 * math.degrees(math.atan2(2 * c, a - b)))
    if len(fw) < 5:
        return {"fwhm": None, "elong": None, "angle": None, "stars": len(fw)}
    return {"fwhm": round(float(np.median(fw)), 2), "elong": round(float(np.median(el)), 2),
            "angle": round(float(np.median(an)), 1), "stars": len(fw)}


def gate_frames(frames_: list, shapes: dict) -> tuple[list, list[dict], str]:
    """The frames fit for looks and those left out: (kept, [{name, fwhm, elong, why}], note). ``shapes``: {frame file
    name: frame_shape()}; a frame with no measure (too few stars) is kept here (the stacking's own cloud gate and
    alignment judge it). Never leaves out more than half the night: a night whose frames are mostly "bad" against
    its own median has no good median, so it is kept whole and the note says so."""
    name = lambda f: Path(str(f.path)).name   # noqa: E731
    meas = [(f, shapes.get(name(f)) or {}) for f in frames_]
    fws = [s["fwhm"] for _, s in meas if s.get("fwhm")]
    els = [s["elong"] for _, s in meas if s.get("elong")]
    if len(fws) < 3:
        return list(frames_), [], "too few frames measured to judge them against the night"
    mf, me = float(np.median(fws)), float(np.median(els))
    lim_e = max(GATE_ELONG, GATE_ELONG_REL * me)
    kept, out = [], []
    for f, s in meas:
        why = ""
        if s.get("elong") and s["elong"] > lim_e:
            why = f"trailed: stars {s['elong']:.2f}x as long as wide (the night's median {me:.2f}, limit {lim_e:.2f})"
        elif s.get("fwhm") and s["fwhm"] > GATE_FWHM_REL * mf:
            why = (f"star size jumped: {s['fwhm']:.2f} px against the night's median {mf:.2f} px "
                   f"(over {GATE_FWHM_REL}x: wind, focus or cloud)")
        if why:
            out.append({"name": name(f), "fwhm": s.get("fwhm"), "elong": s.get("elong"), "why": why})
        else:
            kept.append(f)
    if len(out) * 2 > len(meas):
        return list(frames_), [], (f"{len(out)} of {len(meas)} frames measured trailed or swollen against the night's "
                                   "own median: no good median, so the night is kept whole")
    return kept, out, (f"star size median {mf:.2f} px, elongation {me:.2f}; " +
                       (f"{len(out)} frame{'s' if len(out) != 1 else ''} left out of the looks" if out else "every frame fit for the looks"))


def longest_gap_min(frames_: list) -> float:
    fr = sorted(f.mid_jd for f in frames_)
    return float(np.max(np.diff(fr)) * 1440.0) if len(fr) > 1 else 0.0


def look_times(jds: list[float]) -> dict:
    """A look's times from its stacked frames' mid times, in stacking order: the halves as align.stack_parts makes
    them (first len//2 frames, the rest)."""
    u = list(jds)
    half = max(1, len(u) // 2)
    return {"mid": float(np.mean(u)), "h1": float(np.mean(u[:half])), "h2": float(np.mean(u[half:])),
            "first": float(min(u)), "last": float(max(u)), "n": len(u)}


# ------------------------------------------------------------------------------------------------ measures
def _ap(img, x, y, r):
    from .search import aperture
    v = aperture(img, np.array([[x, y]], float), r)[0]
    return float(v) if np.isfinite(v) else float("nan")


def _peak(img: np.ndarray, x: float, y: float, r: int = 4):
    """The brightest place near (x, y) in a lightly smoothed image, refined by the centroid round it: (x, y) or None."""
    h, w = img.shape
    xi, yi = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, xi - r - 3), max(0, yi - r - 3), min(w, xi + r + 4), min(h, yi + r + 4)
    win = cv2.GaussianBlur(np.nan_to_num(img[y0:y1, x0:x1]).astype(np.float32), (0, 0), 1.0)
    if win.size == 0:
        return None
    inner = np.full(win.shape, -np.inf, np.float32)
    cy, cx = yi - y0, xi - x0
    inner[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] = win[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
    j, i = np.unravel_index(int(np.argmax(inner)), inner.shape)
    p = np.clip(win[max(0, j - 2):j + 3, max(0, i - 2):i + 3], 0, None)
    if p.sum() <= 0:
        return float(x0 + i), float(y0 + j)
    yy, xx = np.mgrid[max(0, j - 2):max(0, j - 2) + p.shape[0], max(0, i - 2):max(0, i - 2) + p.shape[1]]
    return float(x0 + (p * xx).sum() / p.sum()), float(y0 + (p * yy).sum() / p.sum())


def _pa(ra1, dec1, ra2, dec2) -> float:
    """Position angle of the motion, degrees east of north."""
    dra = (ra2 - ra1) * math.cos(math.radians((dec1 + dec2) / 2))
    return (math.degrees(math.atan2(dra, dec2 - dec1)) + 360.0) % 360.0


# ------------------------------------------------------------------------------------------------ the linker
def link(D: np.ndarray, mask: np.ndarray, halves1: tuple, halves2: tuple, T1: dict, T2: dict, fwhm: float,
         scale_arcsec: float, ref_stars: np.ndarray | None = None, ref_light: np.ndarray | None = None,
         M21: np.ndarray | None = None, sig_r: int | None = None, trace: list | None = None,
         ends_out: dict | None = None, sigma_scale: float = 1.0) -> list[dict]:
    """Movers in ``D`` = look 2 minus look 1 (matched, on look 1's grid): bright = where it is in look 2, dark =
    where it was in look 1. ``halves1``/``halves2``: each look's (first half, second half) minus the other look, on the
    same grid. ``T1``/``T2``: look_times. ``ref_stars``/``ref_light``: look 1's stars and their light (bright-star
    test); ``M21``: look 2's own grid to look 1's (the camera's drift). ``trace`` collects every pair looked at and the
    rule that decided it. Returns the movers, strongest first: {x1, y1, x2, y2, jd1, jd2, sn1, sn2, rate_px_day, ...}."""
    from .search import aperture_noise, sig_radius, _shape
    dt = T2["mid"] - T1["mid"]
    if dt <= 0:
        return []
    rs = sig_r or sig_radius(D)
    Dn = np.nan_to_num(D).astype(np.float32)
    noise = aperture_noise(Dn, mask, r=rs)
    if not noise > 0:
        return []
    hn = [[aperture_noise(np.nan_to_num(h), mask, r=rs) for h in hh] for hh in (halves1, halves2)]
    # the aperture S/N at every pixel (the difference summed in the significance aperture over its measured noise):
    # peaks of it, both signs. (The smoothed-over-local-noise map find() uses read the dark ends at half their S/N.)
    yy, xx = np.mgrid[-rs:rs + 1, -rs:rs + 1]
    z = cv2.filter2D(Dn, -1, (xx ** 2 + yy ** 2 <= rs * rs).astype(np.float32), borderType=cv2.BORDER_CONSTANT) / noise
    px_day = lambda d: d * scale_arcsec / 3600.0 / dt     # noqa: E731  px -> deg/day
    min_px = max(OFFSET_FWHM * fwhm, RATE[0] * 3600.0 * dt / scale_arcsec)
    look_days = max(T1.get("last", T1["mid"]) - T1.get("first", T1["mid"]), T2.get("last", T2["mid"]) - T2.get("first", T2["mid"]))
    max_px = min(RATE[1], smear_rate(fwhm, scale_arcsec, look_days)) * 3600.0 * dt / scale_arcsec
    sharp_px = max(SHARP_MIN_PX, SHARP_FRAC * fwhm)
    h, w = Dn.shape

    def ends(sign):
        zz = z * sign
        pk = (zz == ndimage.maximum_filter(zz, 5)) & (zz > PEAK_Z) & mask
        out = []
        for y, x in zip(*np.nonzero(pk)):
            if not (6 <= x < w - 6 and 6 <= y < h - 6):
                continue
            s = _shape(np.clip(sign * Dn[y - 5:y + 6, x - 5:x + 6], 0, None))
            if s is None:
                continue
            mx, my, fw, el = s
            px, py = float(x + mx), float(y + my)
            sn = sign * _ap(Dn, px, py, rs) / noise
            if not np.isfinite(sn) or sn < END_SIGMA * sigma_scale:
                continue
            why = ("not star-shaped (a trail or a streak)" if el > MAX_ELONG or fw > 6.0 else
                   "sharper than the stars (a hot pixel or a cosmic ray)" if fw < sharp_px else "")
            out.append({"x": px, "y": py, "sn": float(sn), "fwhm_px": float(fw), "elong": float(el), "why": why,
                        "light": float(sign * _ap(Dn, px, py, rs))})
        return out
    B, K = ends(1), ends(-1)            # bright = look 2 position, dark = look 1 position
    if ends_out is not None:
        ends_out.update(bright=B, dark=K, noise=noise, aperture_r=rs)
    if not B or not K:
        return []
    from scipy.spatial import cKDTree
    tree = cKDTree(np.array([[k["x"], k["y"]] for k in K]))
    T = (lambda **kw: trace.append(kw)) if trace is not None else (lambda **kw: None)   # noqa: E731
    cands = []
    for bi, b in enumerate(B):
        for ki in tree.query_ball_point([b["x"], b["y"]], max_px):
            k = K[ki]
            d = math.hypot(b["x"] - k["x"], b["y"] - k["y"])
            rec = {"x1": k["x"], "y1": k["y"], "x2": b["x"], "y2": b["y"], "sn1": round(k["sn"], 1), "sn2": round(b["sn"], 1),
                   "offset_px": round(d, 2), "rate_deg_day": round(px_day(d), 3)}
            if d < min_px:
                T(rule=f"ends {d:.1f} px apart, under {min_px:.1f} (2 star widths / {RATE[0]} deg/day): a misaligned star",
                  **rec); continue
            if math.hypot(k["sn"], b["sn"]) < PAIR_SIGMA * sigma_scale:
                T(rule=f"too weak together ({math.hypot(k['sn'], b['sn']):.1f} < {PAIR_SIGMA * sigma_scale:.1f})", **rec); continue
            if k["why"] or b["why"]:
                T(rule=k["why"] or b["why"], **rec); continue
            ratio = b["light"] / k["light"] if k["light"] > 0 else float("inf")
            rec["flux_ratio"] = round(ratio, 2)
            if not 1 / FLUX_RATIO <= ratio <= FLUX_RATIO:
                T(rule=f"bright and dark light differ x{ratio:.2f}: not one object", **rec); continue
            if M21 is not None:
                cam = align.apply(M21, (k["x"], k["y"]))
                drift = math.hypot(cam[0] - k["x"], cam[1] - k["y"])
                if drift > 0.5 and math.hypot(cam[0] - b["x"], cam[1] - b["y"]) < CAMERA_PX:
                    T(rule=f"moves with the camera's own drift ({drift:.1f} px): a warm pixel", **rec); continue
            bright_ratio = 0.0
            if ref_stars is not None and ref_light is not None and len(ref_stars):
                for e in (k, b):
                    dd = np.hypot(ref_stars[:, 0] - e["x"], ref_stars[:, 1] - e["y"])
                    near = (dd < BRIGHT_FWHM * fwhm) & np.isfinite(ref_light)
                    if near.any() and e["light"] > 0:
                        bright_ratio = max(bright_ratio, float(np.nanmax(ref_light[near]) / e["light"]))
            if bright_ratio > BRIGHT_RATIO:
                T(rule=f"beside a star {bright_ratio:.0f}x brighter than the change: a bright-star residual", **rec); continue
            if ref_stars is not None and ref_light is not None and len(ref_stars):
                # (the archive, NGC 2264: a 10-min look against a 117-min one, 15 pairs a visit at
                # 0.10-0.16 deg/day): an end sitting ON a star of look 1 several times its own light is that star's
                # leftover (the looks' star shapes differ), not a mover; a mover's dark end is the mover itself in
                # look 1 (about its own light)
                on = ""
                for nm_, e in (("dark", k), ("bright", b)):
                    dd = np.hypot(ref_stars[:, 0] - e["x"], ref_stars[:, 1] - e["y"])
                    near = (dd < ON_STAR_FWHM * fwhm) & np.isfinite(ref_light)
                    if near.any() and e["light"] > 0 and float(np.nanmax(ref_light[near])) > ON_STAR_RATIO * e["light"]:
                        on = f"the {nm_} end sits on a star {float(np.nanmax(ref_light[near])) / e['light']:.0f}x its light: a star's leftover"
                        break
                if on:
                    T(rule=on, **rec); continue
            # each look's halves: the spot shifts between them as the rate says
            v = np.array([b["x"] - k["x"], b["y"] - k["y"]]) / dt          # px/day
            halves, bad = [], ""
            for look, (e, hh, tt, nn) in enumerate(((k, halves1, T1, hn[0]), (b, halves2, T2, hn[1])), 1):
                exp = v * (tt["h2"] - tt["h1"])
                r = int(min(8, max(3, round(np.hypot(*exp) / 2 + 2.5))))
                pa = _peak(hh[0], e["x"] - exp[0] / 2, e["y"] - exp[1] / 2, r)
                pb = _peak(hh[1], e["x"] + exp[0] / 2, e["y"] + exp[1] / 2, r)
                if pa is None or pb is None:
                    bad = f"look {look}: no spot in its halves"; break
                sa = _ap(np.nan_to_num(hh[0]), *pa, rs) / nn[0] if nn[0] > 0 else 0.0
                sb = _ap(np.nan_to_num(hh[1]), *pb, rs) / nn[1] if nn[1] > 0 else 0.0
                got = np.array(pb) - np.array(pa)
                err = float(np.hypot(*(got - exp)))
                tol = max(HALF_TOL_PX, HALF_TOL_FRAC * float(np.hypot(*exp)))
                halves.append({"look": look, "expected_px": [round(float(exp[0]), 2), round(float(exp[1]), 2)],
                               "got_px": [round(float(got[0]), 2), round(float(got[1]), 2)], "err_px": round(err, 2),
                               "tol_px": round(tol, 2), "half_sigma": [round(float(sa), 1), round(float(sb), 1)],
                               "half_xy": [[round(pa[0], 2), round(pa[1], 2)], [round(pb[0], 2), round(pb[1], 2)]]})
                if not (sa >= HALF_SIGMA and sb >= HALF_SIGMA):
                    bad = f"look {look}: in one half only ({sa:.1f} / {sb:.1f} sigma): a cosmic ray, a glint"; break
                if err > tol:
                    bad = (f"look {look}: its halves shift {np.hypot(*got):.1f} px, the motion says {np.hypot(*exp):.1f} px "
                           f"(off by {err:.1f}): not moving like that"); break
            rec["halves"] = halves
            if bad:
                T(rule=bad, **rec); continue
            if max(np.hypot(*h_["expected_px"]) for h_ in halves) < HALF_SHOW_PX:
                T(rule=f"the looks are too short to show the motion between their halves (under {HALF_SHOW_PX} px)", **rec)
                continue
            score = math.hypot(k["sn"], b["sn"]) - sum(h_["err_px"] for h_ in halves)
            cands.append((score, ki, bi, rec | {"jd1": T1["mid"], "jd2": T2["mid"], "rate_px_day": float(np.hypot(*v)),
                                                "fwhm_px": [round(k["fwhm_px"], 2), round(b["fwhm_px"], 2)]}))
            T(rule="linked", **rec)
    cands.sort(key=lambda c: -c[0])
    used_k, used_b, out = set(), set(), []
    for _, ki, bi, rec in cands:
        if ki in used_k or bi in used_b:
            continue
        used_k.add(ki); used_b.add(bi)
        out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ two stacks
def prepare(L: dict) -> dict:
    """What the search needs of a look as its "reference": background-free stack, stars, saturated/flat mask, width."""
    from .search import flat_topped, psf_width
    full = np.nan_to_num(L["full"])
    bg = full - align.background(full)
    stars = align.stars(full, 4000)
    sat_level = 0.85 * float(np.nanmax(full))
    sat = ndimage.binary_dilation(full > sat_level, iterations=8)
    flat, _ = flat_topped(bg, stars, radius=2)      # the flat-topped stars' cores (widened by the caller)
    return {"bg": bg, "stars": stars, "sat": sat, "flat": flat, "fwhm": psf_width(bg)}


def search_looks(L1: dict, L2: dict, T1: dict, T2: dict, scale_arcsec: float, sky=None, trace: list | None = None,
                 ends_out: dict | None = None) -> dict:
    """Two looks of one night (stack parts as align.stack_parts makes them; T1/T2 from look_times) searched for movers.
    ``sky(x, y)`` -> (ra, dec) on look 1's grid. {"movers", "M21", "C", "fwhm", "look1_bg"} (C: look 2 matched onto
    look 1, as search.compare makes it)."""
    from .search import aperture, compare
    P = prepare(L1)
    R = dict(L1, stars=P["stars"])
    M21 = align.match(align.stars(np.nan_to_num(L2["full"]), 4000), P["stars"])
    if M21 is None:
        return {"movers": [], "why": "the two looks could not be aligned"}
    # a flat-topped (clipped) star is flat in both looks at one place; a bright mover smeared within one look only
    # reads "flat-topped" too, so only what both looks flag is masked (the synthetic test's asteroid)
    P2 = prepare(L2)
    flat2 = align.warp(P2["flat"].astype(np.float32), M21, P["bg"].shape)
    sat = P["sat"] | ndimage.binary_dilation(P["flat"] & (np.nan_to_num(flat2) > 0.5), iterations=9)
    C = compare(L2, R, P["bg"], M21, sat, P["fwhm"])
    D = C["im"] - C["ref"]
    l1h = [(np.nan_to_num(h) - align.background(np.nan_to_num(h))) * 1.0 if h is not None else None for h in (L1["h1"], L1["h2"])]
    if any(h is None for h in l1h) or C["h1"] is None or C["h2"] is None:
        return {"movers": [], "why": "a look has too few frames for its halves", "M21": M21, "C": C}
    halves1 = tuple(h - C["im"] for h in l1h)
    halves2 = (C["h1"] - C["ref"], C["h2"] - C["ref"])
    light = aperture(P["bg"], P["stars"][:, :2])
    fw = max(P["fwhm"], float(C["fwhm"] or 0))
    # (the archive: v2's pairs at 0.10-0.18 deg/day across 74-284 min breaks, 9-14 a visit, none an
    # asteroid): a control, the difference turned over (look 1 minus look 2, each look's halves in the other's role):
    # a real mover then runs backwards within its looks and is not linked, a star's leftover dipole links just the
    # same. While the control links anything the ends' thresholds go up (PAIR_CONTROL_SCALES); the pairs are taken
    # at the first that links nothing, or not at all
    control = {"steps": []}
    for sc_ in PAIR_CONTROL_SCALES:
        fake = link(-D, C["mask"], halves2, halves1, T1, T2, fw, scale_arcsec, P["stars"], light, None, sigma_scale=sc_)
        control["steps"].append({"scale": sc_, "control_pairs": len(fake)})
        if not fake:
            control["scale"] = sc_
            break
    else:
        control["scale"] = None
    if control["scale"] is None:
        return {"movers": [], "M21": M21, "C": C, "fwhm": fw, "look1_bg": P["bg"], "control": control,
                "why": "star leftovers pair up by chance (the turned-over difference links pairs even at "
                       f"{PAIR_CONTROL_SCALES[-1]}x the thresholds): no pairs taken from these two looks"}
    movers = link(D, C["mask"], halves1, halves2, T1, T2, fw, scale_arcsec, P["stars"], light, M21, trace=trace,
                  ends_out=ends_out, sigma_scale=control["scale"])
    for m in movers:
        if sky is not None:
            m["ra1"], m["dec1"] = (round(float(v), 6) for v in sky(m["x1"], m["y1"]))
            m["ra2"], m["dec2"] = (round(float(v), 6) for v in sky(m["x2"], m["y2"]))
            m["pa_deg"] = round(_pa(m["ra1"], m["dec1"], m["ra2"], m["dec2"]), 1)
            sep = math.hypot((m["ra2"] - m["ra1"]) * math.cos(math.radians(m["dec1"])), m["dec2"] - m["dec1"])
            m["rate_deg_day"] = round(sep / (T2["mid"] - T1["mid"]), 3)
        m["kind"] = KIND
    return {"movers": movers, "M21": M21, "C": C, "fwhm": fw, "look1_bg": P["bg"], "control": control}


def look_name(night: str, k: int) -> str:
    """The name a look goes by in the search's sources, the blink and the asteroid lookups."""
    return f"{night} look {k}"


def as_sources(movers: list[dict], night: str, T1: dict, T2: dict, to_ref=None) -> list[dict]:
    """The search's sources for one night's same-night movers (kind KIND): two spots, one a look, each at its look's
    own time (the asteroid lookup names them there). ``to_ref(x, y)``: look 1's grid to the reference's (the
    blink's and the report's pixels); positions on the sky are the movers' own."""
    from astropy.time import Time
    to_ref = to_ref or (lambda x, y: (x, y))
    utc = lambda jd: Time(jd, format="jd", scale="utc").iso[:19]   # noqa: E731
    out = []
    for i, m in enumerate(movers):
        spots = []
        for k, T in ((1, T1), (2, T2)):
            x, y = (float(v) for v in to_ref(m[f"x{k}"], m[f"y{k}"]))
            spots.append({"id": f"{night}_sn{i:02d}_{k}", "night": look_name(night, k), "look": k, "kind": KIND,
                          "x": round(x, 2), "y": round(y, 2), "x_look": round(m[f"x{k}"], 2), "y_look": round(m[f"y{k}"], 2),
                          "ra": m.get(f"ra{k}"), "dec": m.get(f"dec{k}"), "sigma": m[f"sn{k}"], "fwhm_px": m["fwhm_px"][k - 1],
                          "jd": round(T["mid"], 6), "utc": utc(T["mid"]),
                          "half_xy": (m["halves"][k - 1].get("half_xy") if m.get("halves") else None)})
        a, b = spots
        dt_min = (T2["mid"] - T1["mid"]) * 1440
        out.append({"ra": b["ra"], "dec": b["dec"], "x": round(b["x"], 1), "y": round(b["y"], 1), "spots": spots,
                    "nights": [a["night"], b["night"]], "moving": True, "kind": KIND, "same_night": {
                        "night": night, "rate_deg_day": m["rate_deg_day"], "pa_deg": m.get("pa_deg"),
                        "offset_px": m["offset_px"], "flux_ratio": m.get("flux_ratio"), "halves": m.get("halves"),
                        "looks": [{"look": k, "utc": s["utc"], "jd": s["jd"], "ra": s["ra"], "dec": s["dec"],
                                   "x": s["x"], "y": s["y"], "sigma": s["sigma"]} for k, s in ((1, a), (2, b))],
                        "minutes_apart": round(dt_min, 1)},
                    "flags": [f"moving within the night: {m['rate_deg_day']:.2f} deg a day"
                              + (f" toward PA {m['pa_deg']:.0f} deg" if m.get("pa_deg") is not None else "")
                              + f", {m['offset_px']:.1f} px between two looks {dt_min:.0f} min apart; each look's halves "
                              "shift with it (a bright spot and its own dark spot, not a misaligned star)"],
                    "poor_only": False, "max_sigma": max(a["sigma"], b["sigma"]), "sharp": False, "gaia": None,
                    "track": [{"night": s["night"], "x": round(s["x"], 1), "y": round(s["y"], 1), "faint": False} for s in spots],
                    "rate_deg_day": m["rate_deg_day"], "pa_deg": m.get("pa_deg")})
    return out


# ================================================================================================ N looks
# A night broken into three or more looks (breaks of LOOK_GAP_MIN or more) gives a mover three
# or more positions. Three positions on one straight line at one steady rate are far harder for noise to fake than a
# bright/dark pair, so a track is taken at a lower threshold than a two-look pair:
#
#   * each look is matched to the first look's grid (same star width, same light scale) and differenced against the
#     MEAN OF THE OTHER LOOKS: a mover is a positive spot in its own look's difference (its other positions are
#     negative there); each positive spot of TRACK_END_SIGMA or more that is star-shaped (or trailed no longer than
#     its look allows), not sharper than the stars and not beside a star BRIGHT_RATIO times brighter is a detection;
#   * a track is one detection in each of TRACK_MIN_LOOKS or more looks, fitted as a straight line at a steady rate
#     (x and y linear in time): every position within TRACK_RES_FWHM star widths of the line, the rate RATE[0]-RATE[1]
#     deg/day, all detections together TRACK_SIGMA or more (quadrature) with TRACK_STRONG of them END_SIGMA (v1's 4)
#     or more, their light within TRACK_FLUX_RATIO, and not
#     the camera's own drift (a warm pixel stays on one sensor pixel through the looks);
#   * a detection belongs to one track only (strongest first).
#
# Two looks keep v1's rules (link() above). A night with three or more looks is ALSO searched as two looks (its longest
# break, as v1); a v1 pair that is one of the tracks is folded into it (merge_movers).
TRACK_MIN_LOOKS = 3
TRACK_END_SIGMA = 3.0     # each detection (aperture S/N in its look's difference)
TRACK_SIGMA = 8.0         # the track's detections together (quadrature)
TRACK_STRONG = 2          # ... and at least this many of them END_SIGMA (v1's 4) or more: a v1-grade pair plus more
                          # positions (injection tests: noise tracks of one 7-8 sigma spot and two 3-sigma ones)
TRACK_RES_FWHM = 0.5      # every position within this many star widths of the fitted line (asteroid-field test: the 18 known
                          # asteroids' tracks were off by 0.45 star widths at most, the noise tracks by 0.63 or more)
TRACK_FLUX_RATIO = 3.0    # brightest / faintest detection light (looser than a pair's: 3-sigma lights scatter +-33 %)
TRACK_PEAK_Z = 2.5        # peaks looked at in each look's aperture S/N map
TRACK_REF_FRAC = 0.0      # look k's reference: the mean of the looks this share of the farthest one's time away or more
                          # (0: all the others. Asteroid-field test: 0.6 caught 16 of 19 with 5 false, 0 caught 17 with 0 false)
TRAIL_ELONG = 4.0         # a detection longer than this is a trail or a streak; one longer than TRAIL_CHECK_ELONG ...
TRAIL_CHECK_ELONG = 3.0   # ... (a mover trailed within its look, or blended) must lie along the track's motion:
TRAIL_ANGLE = 30.0        # its long axis within this of the motion (deg)

# Plans of looks ("modes"), each linked with its own rules (slow and fast movers):
#   "breaks": the night split at its breaks (v2);
#   "sub":    the whole night cut into SUB_MAX or fewer equal-time looks of SUB_LOOK_MIN or more (a night with no
#             break had only its two halves; a slow rock, 0.03-0.2 deg/day, needs the night's whole length to move
#             two star widths, and three or more positions on one line to tell it from a star's leftover);
#   "fast":   FAST_N short looks of FAST_LOOK_MIN or less spread over the night (a rock at 1 deg/day moves ~3 star
#             widths in a 15-min look and is clipped out of its stack as a smear; a short look holds it still).
# A plan's track must move min_motion_fwhm star widths over its looks and be found in min_looks (and min_share) of
# them; a sub-look track moves 0.03-0.75 deg/day (faster smears within a 15+ min look: asteroid-field test, four false "fast"
# sub-look tracks at 1.6-1.8), a fast-look track 0.5-2.5. A track one plan found is kept once (merge_tracks).
SUB_LOOK_MIN = 15.0       # minutes a sub-look covers at least
SUB_MAX = 6
SUB_SPAN_MIN = 45.0       # a night shorter than this has no sub-looks
FAST_LOOK_MIN = 5.0       # minutes a fast look covers at most (consecutive frames)
FAST_N = 8                # fast looks spread over the night
FAST_MIN_N = 5            # fewer possible: no fast plan
FAST_SPAN_MIN = 25.0
FAST_SPAN_MAX = 90.0      # minutes: the fast looks sit in the middle of a longer night (a fast rock crosses the field
                          # in hours; the linking's search grows with the square of the time between looks)
SEED_SPAN = 2             # a track is seeded from two looks with one or two looks between them (v2's three looks:
                          # looks 1 and 3 as before); the others are found where the seed says (seeding from
                          # every pair of 6-8 looks over a 9-hour visit ran for an hour)
CONTROL_MODES = ("breaks", "sub", "fast")
CONTROL_SIGMAS = (3.0, 3.5, 4.0, 5.0, 6.0)
MODES_MULTI = False       # sub/fast plans in a one-night search only: a search of many nights keeps v2's plans
                          # (its nights' movers are linked night to night)
MODE_TEXT = {"breaks": "the breaks in the frames", "sub": "the night cut in equal sub-looks",
             "fast": "short looks for fast movers"}
MODE_RULES = {"breaks": {"min_looks": TRACK_MIN_LOOKS, "rate": RATE, "min_motion_fwhm": 0.0},
              "sub": {"min_looks": TRACK_MIN_LOOKS, "rate": (0.03, 0.75), "min_motion_fwhm": 2.0,
                      "min_share": 0.75},
              "fast": {"min_looks": 4, "rate": (0.5, 2.5), "min_motion_fwhm": 3.0, "min_share": 0.75, "sigma": 10.0}}
# The archive's first visits: every false sub-look track was in 4 of 6 looks (the true ones mostly 5-6),
# every false fast track in exactly 4 of 8 single 300 s frames at 8-15 sigma: three quarters of the looks, and a
# fast track 10 sigma together


def mode_rules(mode: str | None) -> dict:
    """The linking rules of a plan of looks (min_looks, rate (deg/day), min_motion_fwhm: the track's motion over
    its looks at least this many star widths)."""
    return dict(MODE_RULES.get(mode or "breaks", MODE_RULES["breaks"]))


def split_looks_n(frames_: list, gap_min: float = LOOK_GAP_MIN, min_frames: int = 3):
    """A night's frames (objects with .mid_jd) split at EVERY break of ``gap_min`` or more: (looks, how). A look with
    fewer than ``min_frames`` is joined to its nearer neighbour. None when fewer than two looks remain."""
    fr = sorted(frames_, key=lambda f: f.mid_jd)
    if len(fr) < 2 * min_frames:
        return None
    looks = [[fr[0]]]
    for a, b in zip(fr, fr[1:]):
        if (b.mid_jd - a.mid_jd) * 1440.0 >= gap_min:
            looks.append([])
        looks[-1].append(b)
    while len(looks) > 1 and min(len(lk) for lk in looks) < min_frames:
        i = min(range(len(looks)), key=lambda j: len(looks[j]))
        if i == 0:
            j = 1
        elif i == len(looks) - 1:
            j = i - 1
        else:   # the nearer neighbour in time
            before = looks[i][0].mid_jd - looks[i - 1][-1].mid_jd
            after = looks[i + 1][0].mid_jd - looks[i][-1].mid_jd
            j = i - 1 if before <= after else i + 1
        a, b = sorted((i, j))
        looks[a:b + 1] = [looks[a] + looks[b]]
    if len(looks) < 2:
        return None
    gaps = [(b[0].mid_jd - a[-1].mid_jd) * 1440.0 for a, b in zip(looks, looks[1:])]
    return looks, f"{len(looks)} looks at breaks of " + ", ".join(f"{g:.0f}" for g in gaps) + " min"


def night_plan(frames_: list, only: bool, min_frames: int = 3, shapes: dict | None = None) -> dict:
    """How a night is searched for movers within it: {"pair": split_looks() or None (two looks, v1),
    "tracks": [(looks, how, mode)] (N-look searches), "left_out": gate_frames()' list, "gate": its note,
    "frames": the frames kept}. ``only``: the search has this night only (its two halves when it has no break);
    ``shapes``: {frame name: frame_shape()} (no gate without them)."""
    gap = LOOK_GAP_MIN if only else LOOK_GAP_SEARCH
    kept, left, note = gate_frames(frames_, shapes) if shapes else (list(frames_), [], "")
    pair = split_looks(kept, gap_min=gap, halves=only, min_frames=min_frames)
    tracks = []
    spn = split_looks_n(kept, gap_min=gap, min_frames=min_frames)
    if spn and len(spn[0]) >= TRACK_MIN_LOOKS:
        tracks.append((spn[0], spn[1], "breaks"))
    if only or MODES_MULTI:
        sub = sub_looks(kept, min_frames)
        if sub:
            tracks.append((sub[0], sub[1], "sub"))
        fast = fast_looks(kept)
        if fast:
            tracks.append((fast[0], fast[1], "fast"))
    return {"pair": pair, "tracks": tracks, "left_out": left, "gate": note, "frames": kept}


def sub_looks(frames_: list, min_frames: int = 3):
    """The night cut into N equal-time looks (N = its length / SUB_LOOK_MIN, 3 to SUB_MAX), each of ``min_frames``
    or more (fewer looks when not): (looks, how) or None."""
    fr = sorted(frames_, key=lambda f: f.mid_jd)
    if len(fr) < TRACK_MIN_LOOKS * min_frames:
        return None
    t = np.array([f.mid_jd for f in fr])
    span = (t[-1] - t[0]) * 1440.0
    if span < SUB_SPAN_MIN:
        return None
    for n in range(min(SUB_MAX, int(span // SUB_LOOK_MIN)), TRACK_MIN_LOOKS - 1, -1):
        edges = t[0] + (t[-1] - t[0]) * np.arange(1, n) / n
        k = np.searchsorted(t, edges, side="right")
        looks = [fr[a:b] for a, b in zip(np.r_[0, k], np.r_[k, len(fr)])]
        if all(len(lk) >= min_frames for lk in looks):
            return looks, f"{n} sub-looks of ~{span / n:.0f} min over the night's {span:.0f} min"
    return None


def fast_looks(frames_: list):
    """FAST_N short looks (consecutive frames within FAST_LOOK_MIN, one frame when the exposures are long) spread
    evenly over the night: (looks, how) or None."""
    fr = sorted(frames_, key=lambda f: f.mid_jd)
    if len(fr) < FAST_MIN_N:
        return None
    t = np.array([f.mid_jd for f in fr])
    span = (t[-1] - t[0]) * 1440.0
    if span < FAST_SPAN_MIN:
        return None
    if span > FAST_SPAN_MAX:
        mid = 0.5 * (t[0] + t[-1])
        keep = np.abs(t - mid) <= FAST_SPAN_MAX / 2880.0
        fr, t = [f for f, k in zip(fr, keep) if k], t[keep]
        if len(fr) < FAST_MIN_N:
            return None
        span = (t[-1] - t[0]) * 1440.0
    # groups: from each frame, the frames within FAST_LOOK_MIN of it; FAST_N starts spread over the night
    starts = np.unique(np.searchsorted(t, t[0] + (t[-1] - t[0]) * np.linspace(0, 1, FAST_N) - 1e-9))
    looks, last = [], -1
    for s0 in starts:
        s0 = max(int(s0), last + 1)
        if s0 >= len(fr):
            break
        e = s0
        while e + 1 < len(fr) and (t[e + 1] - t[s0]) * 1440.0 <= FAST_LOOK_MIN:
            e += 1
        looks.append(fr[s0:e + 1])
        last = e
    if len(looks) < FAST_MIN_N:
        return None
    return looks, (f"{len(looks)} fast looks of {min(len(lk) for lk in looks)}-{max(len(lk) for lk in looks)} frames "
                   f"(within {FAST_LOOK_MIN:.0f} min each) over {span:.0f} min")


def _shape_angle(p: np.ndarray):
    """(dx, dy, FWHM, elongation, long-axis angle deg in image x/y) of a positive 11x11 patch, or None."""
    t = p.sum()
    if t <= 0 or p.shape != (11, 11):
        return None
    yy, xx = np.mgrid[-5:6, -5:6]
    my, mx = (p * yy).sum() / t, (p * xx).sum() / t
    sxx, syy = (p * (xx - mx) ** 2).sum() / t, (p * (yy - my) ** 2).sum() / t
    sxy = (p * (xx - mx) * (yy - my)).sum() / t
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    ell = np.sqrt(max(tr * tr / 4 - det, 0))
    ang = 0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))
    return mx, my, 2.3548 * np.sqrt(tr / 2), (tr / 2 + ell) / max(tr / 2 - ell, 1e-3), ang


def detections(D: np.ndarray, mask: np.ndarray, fwhm: float, noise: float, rs: int, ref_stars=None, ref_light=None,
               sigma: float = TRACK_END_SIGMA) -> list[dict]:
    """Positive star-like spots of ``sigma`` or more (aperture S/N) in one look's difference: {x, y, sn, light,
    fwhm_px, elong, angle, why} (``why`` empty when usable as a track's detection)."""
    Dn = np.nan_to_num(D).astype(np.float32)
    yy, xx = np.mgrid[-rs:rs + 1, -rs:rs + 1]
    z = cv2.filter2D(Dn, -1, (xx ** 2 + yy ** 2 <= rs * rs).astype(np.float32), borderType=cv2.BORDER_CONSTANT) / noise
    pk = (z == ndimage.maximum_filter(z, 5)) & (z > TRACK_PEAK_Z) & mask
    h, w = Dn.shape
    sharp_px = max(SHARP_MIN_PX, SHARP_FRAC * fwhm)
    out = []
    for y, x in zip(*np.nonzero(pk)):
        if not (6 <= x < w - 6 and 6 <= y < h - 6):
            continue
        s = _shape_angle(np.clip(Dn[y - 5:y + 6, x - 5:x + 6], 0, None))
        if s is None:
            continue
        mx, my, fw, el, ang = s
        px, py = float(x + mx), float(y + my)
        light = _ap(Dn, px, py, rs)
        sn = light / noise
        if not np.isfinite(sn) or sn < sigma:
            continue
        why = ("not star-shaped (a trail or a streak)" if el > TRAIL_ELONG or fw > 8.0 else
               "sharper than the stars (a hot pixel or a cosmic ray)" if fw < sharp_px else "")
        if not why and ref_stars is not None and ref_light is not None and len(ref_stars) and light > 0:
            dd = np.hypot(ref_stars[:, 0] - px, ref_stars[:, 1] - py)
            near = (dd < BRIGHT_FWHM * fwhm) & np.isfinite(ref_light)
            if near.any() and float(np.nanmax(ref_light[near])) / light > BRIGHT_RATIO:
                why = "beside a star far brighter than the change: a bright-star residual"
        out.append({"x": px, "y": py, "sn": float(sn), "light": float(light), "fwhm_px": float(fw), "elong": float(el),
                    "angle": float(ang), "why": why})
    return out


def _fit_line(t: np.ndarray, xy: np.ndarray):
    """Least-squares x(t), y(t) lines: (p0 at t=0, v per day, residuals px)."""
    A = np.stack([np.ones_like(t), t], axis=1)
    cx, *_ = np.linalg.lstsq(A, xy[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(A, xy[:, 1], rcond=None)
    fit = np.stack([A @ cx, A @ cy], axis=1)
    return np.array([cx[0], cy[0]]), np.array([cx[1], cy[1]]), np.hypot(*(xy - fit).T)


def _inv(M: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(np.asarray(M, np.float64))


def link_tracks(dets: list[list[dict]], times: list[float], fwhm: float, scale_arcsec: float,
                Ms: list | None = None, trace: list | None = None, rules: dict | None = None) -> list[dict]:
    """Tracks through N >= 3 looks' detections (``dets[k]``: detections(), all on one grid; ``times[k]``: look k's
    mid JD; ``Ms[k]``: look k's own grid -> the common grid, for the camera-drift test). Every pair of detections in two
    looks with at least one look between them predicts where the mover is in the other looks; the detections found
    there (within TRACK_RES_FWHM x 1.5 star widths) are fitted as one line. Returns the tracks, strongest first:
    {positions: [{look, x, y, jd, sn, light}], n_looks, rate_px_day, v_px_day, residual_px (max), residual_rms_px,
    sn_total, flux_ratio, ...}."""
    from scipy.spatial import cKDTree
    R_ = mode_rules(None) | (rules or {})
    min_looks, rate_lo, rate_hi = R_["min_looks"], R_["rate"][0], R_["rate"][1]
    n = len(dets)
    min_looks = max(min_looks, int(math.ceil(R_.get("min_share", 0.0) * n)))
    if n < min_looks:
        return []
    T = (lambda **kw: trace.append(kw)) if trace is not None else (lambda **kw: None)   # noqa: E731
    t = np.asarray(times, float)
    use = [[d for d in dk if not d["why"] and d["sn"] >= TRACK_END_SIGMA] for dk in dets]
    pts = [np.array([[d["x"], d["y"]] for d in u], float).reshape(-1, 2) for u in use]
    trees = [cKDTree(p) if len(p) else None for p in pts]
    px_deg = scale_arcsec / 3600.0                      # px -> deg
    res_tol = TRACK_RES_FWHM * fwhm
    cands, seen = [], set()
    for i in range(n):
        for j in range(i + 2, min(n, i + 2 + SEED_SPAN)):
            dt = t[j] - t[i]
            if dt <= 0 or trees[j] is None or not len(pts[i]):
                continue
            lo, hi = rate_lo * dt / px_deg, rate_hi * dt / px_deg
            for ai, a in enumerate(pts[i]):
                for bj in trees[j].query_ball_point(a, hi):
                    b = pts[j][bj]
                    d = float(np.hypot(*(b - a)))
                    if d < lo * 0.8:
                        continue
                    v = (b - a) / dt
                    members = {i: ai, j: bj}
                    for m in range(n):
                        if m in members or trees[m] is None:
                            continue
                        p = a + v * (t[m] - t[i])
                        dd, k = trees[m].query(p, 1, distance_upper_bound=1.5 * res_tol)
                        if np.isfinite(dd):
                            members[m] = int(k)
                    if len(members) < min_looks:
                        continue
                    key = tuple(sorted(members.items()))
                    if key in seen:
                        continue
                    seen.add(key)
                    looks = sorted(members)
                    xy = np.array([pts[m][members[m]] for m in looks])
                    tt = t[looks] - t[looks[0]]
                    p0, vv, res = _fit_line(tt, xy)
                    # drop the worst position while it is off the line and enough remain
                    while res.max() > res_tol and len(looks) > min_looks:
                        w_ = int(np.argmax(res))
                        looks.pop(w_)
                        xy = np.delete(xy, w_, axis=0)
                        tt = t[looks] - t[looks[0]]
                        p0, vv, res = _fit_line(tt, xy)
                    ds = [use[m][members[m]] for m in looks]
                    sn = [dd_["sn"] for dd_ in ds]
                    rec = {"looks": looks, "xy": xy.round(2).tolist(), "sn": [round(s, 1) for s in sn],
                           "residual_px": round(float(res.max()), 2)}
                    rate = float(np.hypot(*vv)) * px_deg
                    rec["rate_deg_day"] = round(rate, 3)
                    if res.max() > res_tol:
                        T(rule=f"off a straight line by {res.max():.1f} px (over {res_tol:.1f}: {TRACK_RES_FWHM} star widths)",
                          **rec); continue
                    if not rate_lo <= rate <= rate_hi:
                        T(rule=f"rate {rate:.3f} deg/day outside {rate_lo}-{rate_hi}", **rec); continue
                    span_px = float(np.hypot(*vv)) * float(tt[-1] - tt[0])
                    if span_px < R_["min_motion_fwhm"] * fwhm:
                        T(rule=f"moves {span_px:.1f} px over its looks, under {R_['min_motion_fwhm']} star widths", **rec); continue
                    tot = float(np.sqrt(np.sum(np.square(sn))))
                    if tot < R_.get("sigma", TRACK_SIGMA):
                        T(rule=f"too weak together ({tot:.1f} < {R_.get('sigma', TRACK_SIGMA)})", **rec); continue
                    if sum(x >= END_SIGMA for x in sn) < min(TRACK_STRONG, len(sn)):
                        T(rule=f"fewer than {TRACK_STRONG} detections of {END_SIGMA} sigma", **rec); continue
                    lights = np.array([dd_["light"] for dd_ in ds])
                    fr = float(lights.max() / lights.min()) if lights.min() > 0 else float("inf")
                    if fr > TRACK_FLUX_RATIO:
                        T(rule=f"light differs x{fr:.2f} between looks: not one object", **rec); continue
                    # a detection trailed past MAX_ELONG must lie along the motion
                    mang = math.degrees(math.atan2(vv[1], vv[0]))
                    bad_trail = [dd_ for dd_ in ds if dd_["elong"] > TRAIL_CHECK_ELONG and
                                 abs(((dd_["angle"] - mang) + 90) % 180 - 90) > TRAIL_ANGLE]
                    if bad_trail:
                        T(rule="a detection is drawn out across the motion: a streak, not this mover", **rec); continue
                    if Ms is not None and all(Ms[m] is not None for m in looks):
                        s0 = align.apply(_inv(Ms[looks[0]]), xy[0])         # the first position on its look's sensor
                        cam = np.array([align.apply(Ms[m], s0) for m in looks])
                        drift = float(np.hypot(*(cam[-1] - cam[0])))
                        if drift > 0.5 and float(np.max(np.hypot(*(cam - xy).T))) < CAMERA_PX:
                            T(rule=f"moves with the camera's own drift ({drift:.1f} px): a warm pixel", **rec); continue
                    score = tot * (len(looks) / n) - float(res.max())
                    cands.append((score, [(m, members[m]) for m in looks], {
                        "positions": [{"look": int(m), "x": round(float(x_), 2), "y": round(float(y_), 2), "jd": float(t[m]),
                                       "sn": round(float(s_), 1), "light": round(float(dd_["light"]), 2),
                                       "fwhm_px": round(dd_["fwhm_px"], 2), "elong": round(dd_["elong"], 2)}
                                      for m, (x_, y_), s_, dd_ in zip(looks, xy, sn, ds)],
                        "n_looks": len(looks), "v_px_day": [round(float(vv[0]), 2), round(float(vv[1]), 2)],
                        "rate_px_day": round(float(np.hypot(*vv)), 2), "rate_deg_day": round(rate, 3),
                        "residual_px": round(float(res.max()), 2), "residual_rms_px": round(float(np.sqrt(np.mean(res ** 2))), 2),
                        "residual_fwhm": round(float(res.max()) / fwhm, 2), "sn_total": round(tot, 1),
                        "flux_ratio": round(fr, 2)}))
                    T(rule="linked", **rec)
    cands.sort(key=lambda c: -c[0])
    used, out = set(), []
    for _, mem, rec in cands:
        if any(u in used for u in mem):
            continue
        used.update(mem)
        out.append(rec)
    return out


def _blur_to(img: np.ndarray, fw: float, target: float) -> np.ndarray:
    s = np.sqrt(max(target ** 2 - fw ** 2, 0.0)) / 2.3548
    return cv2.GaussianBlur(img, (0, 0), s) if s > 0.2 else img


def search_n_looks(Ls: list[dict], Ts: list[dict], scale_arcsec: float, sky=None, trace: list | None = None,
                   dets_out: list | None = None, mode: str = "breaks") -> dict:
    """Three or more looks of one night (stack parts; Ts from look_times, in time order) searched for movers as tracks.
    Every look is put on look 0's grid at one star width and one light scale; look k's difference is it minus the mean
    of the others. ``sky(x, y)`` -> (ra, dec) on look 0's grid. {"movers", "Ms", "D", "mask", "fwhm", "noise"}."""
    from .search import aperture, aperture_noise, psf_width, ratio_map, sig_radius
    n = len(Ls)
    if n < TRACK_MIN_LOOKS:
        return {"movers": [], "why": f"{n} looks: a track needs {TRACK_MIN_LOOKS}"}
    P = prepare(Ls[0])
    shape = P["bg"].shape
    Ms, imgs, covs, flats = [np.eye(2, 3)], [P["bg"]], [np.asarray(Ls[0]["cover"], np.float32)], [P["flat"]]
    for L in Ls[1:]:
        M = align.match(align.stars(np.nan_to_num(L["full"]), 4000), P["stars"])
        if M is None:
            return {"movers": [], "why": "a look could not be aligned with the first"}
        im = align.warp(np.asarray(L["full"], np.float32), M, shape)
        Ms.append(M)
        valid = np.isfinite(im)
        im = np.nan_to_num(im)
        im = np.where(valid, im - align.background(im), 0.0)
        imgs.append(im)
        covs.append(np.nan_to_num(align.warp(np.asarray(L["cover"], np.float32), M, shape)) * valid)
        Pk = prepare(L)
        flats.append(np.nan_to_num(align.warp(Pk["flat"].astype(np.float32), M, shape)) > 0.5)
    fws = [psf_width(im) for im in imgs]
    fw = max(fws)
    imgs = [_blur_to(im.astype(np.float32), f, fw) for im, f in zip(imgs, fws)]
    # every look on look 0's light scale (no flats: a smooth ratio over the frame, as search.compare)
    st0 = align.stars(imgs[0], 600)
    from scipy.spatial import cKDTree
    for k in range(1, n):
        ps = align.stars(imgs[k], 600)
        dd, j = cKDTree(st0[:, :2]).query(ps[:, :2], 1, distance_upper_bound=2.0)
        ok = np.isfinite(dd)
        fk, f0 = aperture(imgs[k], ps[ok, :2]), aperture(imgs[0], st0[j[ok], :2])
        good = (fk > 0) & (f0 > 0)
        if good.sum() >= 5:
            imgs[k] = imgs[k] * ratio_map(ps[ok][good, :2], f0[good] / fk[good], shape)
    flat_n = np.sum(flats, axis=0)
    sat = P["sat"] | ndimage.binary_dilation(flats[0] & (flat_n >= 2), iterations=9)
    mask = ndimage.binary_erosion(np.all([c >= 0.8 for c in covs], axis=0), iterations=15) & ~sat
    light0 = aperture(P["bg"], P["stars"][:, :2])
    rs = sig_radius(imgs[0])
    dets, Ds, noises, refs = [], [], [], []
    tm = [T["mid"] for T in Ts]
    for k in range(n):
        # the reference of look k: the mean of the looks at least TRACK_REF_FRAC of the farthest look's time away (a
        # slow mover's near positions, in the near looks, would take light off its own spot)
        far = max(abs(tm[j] - tm[k]) for j in range(n) if j != k)
        ref = [j for j in range(n) if j != k and abs(tm[j] - tm[k]) >= TRACK_REF_FRAC * far]
        D = imgs[k] - np.mean([imgs[j] for j in ref], axis=0)
        refs.append(ref)
        noise = aperture_noise(D, mask, r=rs)
        dk = detections(D, mask, fw, noise, rs, P["stars"], light0) if noise > 0 else []
        dets.append(dk); Ds.append(D); noises.append(noise)
    if dets_out is not None:
        dets_out.extend(dets)
    rules = mode_rules(mode)
    look_days = max(T.get("last", T["mid"]) - T.get("first", T["mid"]) for T in Ts)
    rules["rate"] = (rules["rate"][0], min(rules["rate"][1], smear_rate(fw, scale_arcsec, look_days)))
    tm = [T["mid"] for T in Ts]
    control = None
    if mode in CONTROL_MODES:
        # (the archive's Lagoon Nebula visit: 87 sub/fast "tracks" through a crowded Milky Way field): the
        # same detections linked with the looks' times shuffled; a track there is chance. Each detection's threshold
        # is raised until the shuffled times link nothing, and the night's tracks are taken at that threshold
        control = {"steps": []}
        for sig in CONTROL_SIGMAS:
            dk = [[d for d in dl if d["sn"] >= sig] for dl in dets]
            fake = sum(len(link_tracks(dk, [tm[k] for k in perm], fw, scale_arcsec, None, rules=rules))
                       for perm in _shuffles(len(tm)))
            control["steps"].append({"sigma": sig, "control_tracks": fake})
            if fake == 0:
                control["sigma"] = sig
                break
        else:
            control["sigma"] = None
        if control["sigma"] is None:
            return {"movers": [], "why": f"too crowded: tracks link by chance with the looks' times shuffled even from "
                                         f"{CONTROL_SIGMAS[-1]} sigma", "control": control, "Ms": Ms, "D": Ds,
                    "mask": mask, "fwhm": fw, "noise": noises, "look0_bg": P["bg"], "images": imgs, "refs": refs}
        dets = [[d for d in dl if d["sn"] >= control["sigma"]] for dl in dets]
    tracks = link_tracks(dets, tm, fw, scale_arcsec, Ms, trace=trace, rules=rules)
    for m in tracks:
        finish_track(m, Ts, sky)
        if control is not None:
            m["control_sigma"] = control["sigma"]
    return {"movers": tracks, "Ms": Ms, "D": Ds, "mask": mask, "fwhm": fw, "noise": noises, "look0_bg": P["bg"],
            "images": imgs, "refs": refs, "control": control}


def _shuffles(n: int) -> list[list[int]]:
    """Two orders of n looks' times that no steady mover follows: evens then odds, and the halves swapped."""
    a = list(range(0, n, 2)) + list(range(1, n, 2))
    b = list(range(n // 2, n)) + list(range(0, n // 2))
    return [p for p in (a, b) if p != list(range(n))]


def finish_track(m: dict, Ts: list[dict], sky=None) -> dict:
    """A track's sky positions, rate and position angle, and the first/last positions as x1/y1, x2/y2 (as v1's pairs)."""
    a, b = m["positions"][0], m["positions"][-1]
    m.update(x1=a["x"], y1=a["y"], x2=b["x"], y2=b["y"], jd1=a["jd"], jd2=b["jd"], sn1=a["sn"], sn2=b["sn"],
             offset_px=round(float(math.hypot(b["x"] - a["x"], b["y"] - a["y"])), 2), kind=KIND,
             fwhm_px=[a["fwhm_px"], b["fwhm_px"]], n_looks_night=len(Ts))
    if sky is not None:
        for p in m["positions"]:
            p["ra"], p["dec"] = (round(float(v), 6) for v in sky(p["x"], p["y"]))
        m["ra1"], m["dec1"], m["ra2"], m["dec2"] = a["ra"], a["dec"], b["ra"], b["dec"]
        m["pa_deg"] = round(_pa(a["ra"], a["dec"], b["ra"], b["dec"]), 1)
        sep = math.hypot((b["ra"] - a["ra"]) * math.cos(math.radians(a["dec"])), b["dec"] - a["dec"])
        m["rate_deg_day"] = round(sep / (b["jd"] - a["jd"]), 3) if b["jd"] > a["jd"] else m["rate_deg_day"]
    return m


def merge_movers(pairs: list[dict], tracks: list[dict], tol_arcsec: float = 15.0, tol_px: float = 4.0) -> list[dict]:
    """Tracks, then the two-look pairs that are not one of them (a pair is a track's when both its ends lie on the
    track's line at the pair's times, on the sky when both have it, else in pixels). A folded pair marks its track
    ``also_pair``."""
    out = [dict(t) for t in tracks]

    def pos(t, jd, k):
        P = t["positions"]
        tt = np.array([p["jd"] for p in P]) - P[0]["jd"]
        xy = np.array([[p[k[0]], p[k[1]]] for p in P], float)
        p0, v, _ = _fit_line(tt, xy)
        return p0 + v * (jd - P[0]["jd"])
    for m in pairs:
        dup = None
        for t in out:
            if "positions" not in t:
                continue
            if all(p.get("ra") is not None for p in t["positions"]) and m.get("ra1") is not None:
                cosd = math.cos(math.radians(m["dec1"]))
                e = [math.hypot((pos(t, m[f"jd{k}"], ("ra", "dec"))[0] - m[f"ra{k}"]) * cosd,
                                pos(t, m[f"jd{k}"], ("ra", "dec"))[1] - m[f"dec{k}"]) * 3600 for k in (1, 2)]
                ok = max(e) <= tol_arcsec
            else:
                e = [math.hypot(*(pos(t, m[f"jd{k}"], ("x", "y")) - np.array([m[f"x{k}"], m[f"y{k}"]]))) for k in (1, 2)]
                ok = max(e) <= tol_px
            if ok:
                dup = t
                break
        if dup is not None:
            dup["also_pair"] = True
        else:
            out.append(dict(m, n_looks=2))
    return out


def merge_tracks(tracks: list[dict], more: list[dict], tol_px: float = 3.0) -> list[dict]:
    """Tracks of one plan of looks, then another plan's that are not one of them. A new track with ANY position
    within ``tol_px`` of a kept track's line at that time (on the first plan's grid via x_ref/y_ref when both have
    them, else on the sky within 10") is the kept one's: the same mover, or (asteroid-field test, the fast plan) a slow
    asteroid's sightings linked with noise at another rate. The first plan's track is kept."""
    out = list(tracks)

    def line(t, k):
        P = t["positions"]
        tt = np.array([p["jd"] for p in P]) - P[0]["jd"]
        xy = np.array([[p[k[0]], p[k[1]]] for p in P], float)
        p0, v, _ = _fit_line(tt, xy)
        return lambda jd: p0 + v * (jd - P[0]["jd"])
    for m in more:
        dup = False
        for t in out:
            if all(p.get("x_ref") is not None for p in t["positions"] + m["positions"]):
                f = line(t, ("x_ref", "y_ref"))
                e = [float(np.hypot(*(f(p["jd"]) - np.array([p["x_ref"], p["y_ref"]])))) for p in m["positions"]]
                dup = min(e) <= tol_px
            elif all(p.get("ra") is not None for p in t["positions"] + m["positions"]):
                f = line(t, ("ra", "dec"))
                cosd = math.cos(math.radians(m["positions"][0]["dec"]))
                e = [math.hypot((f(p["jd"])[0] - p["ra"]) * cosd, f(p["jd"])[1] - p["dec"]) * 3600 for p in m["positions"]]
                dup = min(e) <= 10.0
            if dup:
                t.setdefault("also_modes", []).append(m.get("mode"))
                break
        if not dup:
            out.append(m)
    return out


MODE_LOOK = {"breaks": ("look", "tk"), "sub": ("sub-look", "ts"), "fast": ("fast look", "tf")}


def look_name_n(night: str, k: int, n: int, mode: str = "breaks") -> str:
    """The name of look k (1-based) of a night split into n looks (the N-look search's own stacks); a plan other
    than the breaks names its looks its own way ("sub-look 3 of 6")."""
    return f"{night} {MODE_LOOK.get(mode, (mode, 't' + mode[:1]))[0]} {k} of {n}"


def as_sources_n(tracks: list[dict], night: str, Ts: list[dict], to_ref=None, mode: str = "breaks") -> list[dict]:
    """The search's sources for an N-look night's tracks: one spot a position, each at its look's own time."""
    from astropy.time import Time
    to_ref = to_ref or (lambda x, y: (x, y))
    utc = lambda jd: Time(jd, format="jd", scale="utc").iso[:19]   # noqa: E731
    n = len(Ts)
    out = []
    for i, m in enumerate(tracks):
        spots = []
        for p in m["positions"]:
            k = p["look"] + 1
            x, y = (float(v) for v in to_ref(p["x"], p["y"]))
            spots.append({"id": f"{night}_{MODE_LOOK.get(mode, (mode, 't' + mode[:1]))[1]}{i:02d}_{k}",
                          "night": look_name_n(night, k, n, mode), "look": k, "kind": KIND,
                          "x": round(x, 2), "y": round(y, 2), "x_look": p["x"], "y_look": p["y"], "ra": p.get("ra"),
                          "dec": p.get("dec"), "sigma": p["sn"], "fwhm_px": p["fwhm_px"], "jd": round(p["jd"], 6),
                          "utc": utc(p["jd"])})
        a, b = spots[0], spots[-1]
        mins = (b["jd"] - a["jd"]) * 1440
        out.append({"ra": b["ra"], "dec": b["dec"], "x": round(b["x"], 1), "y": round(b["y"], 1), "spots": spots,
                    "nights": [s["night"] for s in spots], "moving": True, "kind": KIND, "same_night": {
                        "night": night, "n_looks": m["n_looks"], "rate_deg_day": m["rate_deg_day"], "pa_deg": m.get("pa_deg"),
                        "offset_px": m["offset_px"], "flux_ratio": m.get("flux_ratio"), "residual_px": m["residual_px"],
                        "residual_fwhm": m["residual_fwhm"], "sn_total": m["sn_total"],
                        "looks": [{"look": s["look"], "utc": s["utc"], "jd": s["jd"], "ra": s["ra"], "dec": s["dec"],
                                   "x": s["x"], "y": s["y"], "sigma": s["sigma"]} for s in spots],
                        "minutes_apart": round(mins, 1)},
                    "flags": [f"moving within the night: {m['rate_deg_day']:.2f} deg a day"
                              + (f" toward PA {m['pa_deg']:.0f} deg" if m.get("pa_deg") is not None else "")
                              + f", {m['n_looks']} looks over {mins:.0f} min on one straight line at a steady rate "
                              f"(off it by {m['residual_px']:.1f} px at most)"],
                    "poor_only": False, "max_sigma": max(s["sigma"] for s in spots), "sharp": False, "gaia": None,
                    "track": [{"night": s["night"], "x": round(s["x"], 1), "y": round(s["y"], 1), "faint": False} for s in spots],
                    "rate_deg_day": m["rate_deg_day"], "pa_deg": m.get("pa_deg")})
    return out
