"""Checks that run before anything is measured or reported.

solve_ok        bright catalogue stars, put on the image through the plate solution, must land on stars. Without
                this check a solution read upside down placed every candidate in the wrong part of M 31.
fingerprint     what the light path really was, from the stars: light per second and colour (red/green, blue/green)
                against a reference night. A night with a blank filter header can collect 0.07 of the light
                with red stars (a triband filter); broadband light-pollution filter nights are not a standard band either. Only nights that look
                unfiltered (or UV/IR cut) are valid for CV photometry.
"""

from __future__ import annotations

import json

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from .packed import fits  # frames kept compressed (.fz/.zst) read too
from scipy.spatial import cKDTree

from . import align
from .frames import filter_is_cv, same_filter

SOLVE_MATCH_PX = 2.0      # a catalogue star must land this close to a detected star
SOLVE_MIN_SHARE = 0.7     # ... for at least this share of the bright catalogue stars in the frame


def solve_ok(img: np.ndarray, skymap: align.SkyMap, catalogue: list[tuple[float, float, float]], n: int = 25
             ) -> tuple[bool, str]:
    """(passed, why). ``catalogue``: (ra, dec, mag) of stars in the field; the n brightest unsaturated-looking
    ones are tested. Also tries the opposite row order, so a flipped solution is named as such."""
    det = align.stars(img, 3000)
    if len(det) < 10:
        return False, "too few stars in the image to check the plate solution"
    tree = cKDTree(det[:, :2])
    h, w = img.shape
    cat = sorted(catalogue, key=lambda c: c[2])

    def share(sm: align.SkyMap) -> tuple[float, int]:
        hits = tried = 0
        for ra, dec, _ in cat:
            x, y = sm.to_pixel(ra, dec)
            if not (15 < x < w - 15 and 15 < y < h - 15):
                continue
            tried += 1
            if tree.query((x, y))[0] <= SOLVE_MATCH_PX:
                hits += 1
            if tried >= n:
                break
        return (hits / tried if tried else 0.0), tried

    s, tried = share(skymap)
    if tried < 5:
        return False, f"only {tried} catalogue stars fall in the frame"
    if s >= SOLVE_MIN_SHARE:
        return True, f"{s:.0%} of {tried} bright catalogue stars land on stars"
    other = align.SkyMap(skymap.w, skymap.h, not skymap.flip)
    s2, _ = share(other)
    if s2 >= SOLVE_MIN_SHARE:
        return False, f"the plate solution is upside down (rows counted from the other end): {s2:.0%} match when flipped"
    return False, f"only {s:.0%} of {tried} bright catalogue stars land on stars"


# ------------------------------------------------------------------------------------------ filter fingerprint
def channels(path: Path) -> np.ndarray:
    """(h/2, w/2, 3) red, green, blue from a raw Bayer frame (BAYERPAT, default RGGB)."""
    a = fits.getdata(path).astype(np.float32)
    pat = str(fits.getheader(path).get("BAYERPAT", "RGGB")).upper().strip() or "RGGB"
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    cells = {pat[0]: [a[0:h:2, 0:w:2]], pat[1]: [], pat[2]: [], pat[3]: []}
    cells.setdefault(pat[1], []).append(a[0:h:2, 1:w:2])
    cells.setdefault(pat[2], []).append(a[1:h:2, 0:w:2])
    cells.setdefault(pat[3], []).append(a[1:h:2, 1:w:2])
    return np.stack([np.mean(cells["R"], axis=0), np.mean(cells["G"], axis=0), np.mean(cells["B"], axis=0)], axis=2)


def _star_flux(rgb: np.ndarray, xy: np.ndarray, r: float = 3.0) -> np.ndarray:
    n = 9
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    out = np.full((len(xy), 3), np.nan)
    hh, ww = rgb.shape[:2]
    for k, (x, y) in enumerate(xy):
        cx, cy = int(round(x)), int(round(y))
        if not (n <= cx < ww - n and n <= cy < hh - n):
            continue
        cut = rgb[cy - n:cy + n + 1, cx - n:cx + n + 1].astype(np.float64)
        d = np.hypot(xx - (x - cx), yy - (y - cy))
        bg = np.median(cut[(d >= 6) & (d <= 9)], axis=0)
        out[k] = (cut[d <= r] - bg).sum(axis=0)
    return out


_PLANES: dict = {}


def _planes(path: Path):
    """(colour planes, star list) of a frame, kept for the run (each frame is read once from the network drive)."""
    key = str(path)
    if key not in _PLANES:
        if len(_PLANES) > 40:
            _PLANES.pop(next(iter(_PLANES)))
        _PLANES[key] = (channels(path), align.stars(align.luminance(path), 150))
    return _PLANES[key]


@dataclass
class Fingerprint:
    throughput: float          # light per second against the reference (1 = the same)
    colour: tuple[float, float, float]   # per colour, against the reference
    kind: str
    cv_ok: bool
    why: str


def classify(throughput: float, colour) -> str:
    """The same bands as acave_api.filterid.classify (kept here so the engine has no Pi dependencies)."""
    if throughput < 0.005:
        return "dark"
    r, g, b = colour
    spread = max(colour) / max(min(colour), 1e-3)
    if throughput >= 0.85 and spread < 1.3:
        return "clear"
    if throughput >= 0.3:
        return "broadband"
    gb = max(g, b)
    if r > 3 * gb:
        return "ha"
    if gb > 3 * r:
        return "oiii"
    return "multiband"


def fingerprint(frame: Path, exptime: float, ref_frame: Path, ref_exptime: float, header_filter: str = ""
                ) -> Fingerprint:
    """Light per second and colour of the same stars in ``frame`` against ``ref_frame`` (an unfiltered night)."""
    # stars found on the hot-pixel-cleaned luminance (same 2x2 grid as the colour planes): raw sums are full of
    # hot pixels that ruin the matching (otherwise good nights "had too few stars in common")
    a, sa = _planes(frame)
    b, sb = _planes(ref_frame)
    M = align.match(sb, sa)
    if M is None:
        return Fingerprint(float("nan"), (np.nan,) * 3, "unknown", False, "could not match the stars to the reference night")
    pts_b = sb[:120, :2]
    pts_a = np.array([align.apply(M, p) for p in pts_b])
    fa, fb = _star_flux(a, pts_a) / exptime, _star_flux(b, pts_b) / ref_exptime
    top_a, top_b = 0.8 * np.nanmax(a), 0.8 * np.nanmax(b)
    peak_ok = np.array([np.nanmax(a[int(round(y)), int(round(x))]) < top_a if 0 <= int(round(y)) < a.shape[0]
                        and 0 <= int(round(x)) < a.shape[1] else False for x, y in pts_a])
    peak_ok &= np.array([np.nanmax(b[int(round(y)), int(round(x))]) < top_b for x, y in pts_b])
    ok = np.all(np.isfinite(fa) & np.isfinite(fb) & (fb > 0), axis=1) & peak_ok
    if ok.sum() < 8:
        return Fingerprint(float("nan"), (np.nan,) * 3, "unknown", False, "too few unsaturated stars in common")
    ratio = fa[ok] / fb[ok]
    col = tuple(float(np.median(ratio[:, c])) for c in range(3))
    thr = float(np.median(fa[ok].sum(axis=1) / fb[ok].sum(axis=1)))
    rel = tuple(c / max(thr, 1e-6) for c in col)
    kind = classify(thr, rel)
    spread = max(rel) / max(min(rel), 1e-3)
    looks_cv = thr >= 0.6 and spread < 1.3
    if header_filter and not filter_is_cv(header_filter):
        return Fingerprint(thr, rel, kind, False, f"the header says {header_filter}, not a standard CV band")
    if not looks_cv:
        return Fingerprint(thr, rel, kind, False, f"{thr:.2f} of the reference light per second, colour "
                                                  f"{rel[0]:.2f}/{rel[1]:.2f}/{rel[2]:.2f} (R/G/B): looks like a "
                                                  f"{kind} filter whatever the header says")
    return Fingerprint(thr, rel, kind, True, f"{thr:.2f} of the reference light per second, ordinary colours")


def frame_light(path: Path, exptime: float, ref_stars: np.ndarray, pts: np.ndarray, ref_flux: np.ndarray):
    """(light per second against the reference stack, R/G, B/G) of one frame, on the same unsaturated stars found
    through an alignment to the reference stack (matching two single frames picked wrong stars)."""
    a, sa = _planes(path)
    lum = align.luminance(path)
    M = align.match(ref_stars, align.stars(lum, 300))
    if M is None:
        return np.nan, np.nan, np.nan
    q = np.array([align.apply(M, p) for p in pts])
    f = align.ap_sum(lum, q)
    ok = np.isfinite(f) & (ref_flux > 0)
    if ok.sum() < 10:
        return np.nan, np.nan, np.nan
    light = float(np.median(f[ok] / ref_flux[ok])) / max(exptime, 1e-6)
    ch = [align.ap_sum(a[..., c], q[ok]) for c in range(3)]
    good = np.isfinite(ch[0]) & np.isfinite(ch[2]) & (ch[1] > 0)
    rg = float(np.median(ch[0][good] / ch[1][good])) if good.sum() >= 10 else np.nan
    bg = float(np.median(ch[2][good] / ch[1][good])) if good.sum() >= 10 else np.nan
    return light, rg, bg


def night_fingerprints(nights: dict, ref_stack: np.ndarray, n: int = 6, cache: Path | None = None,
                      band: str | None = None) -> dict:
    """{night: Fingerprint} for {night: (frames.Frame list, header filters)}. Each night is judged on its CLEAREST
    sampled frame (cloud comes and goes, a filter dims every frame alike), against the median of the nights whose
    headers claim no filter; its colour (R/G, B/G of the same stars) against theirs. With ``band`` (a
    target only ever shot through one filter, such as mosaic panels shot only through a narrowband filter) the nights through that filter
    stand in for the unfiltered ones: like is compared with like."""
    ok_header = (lambda x: same_filter(x, band)) if band else filter_is_cv
    rs = align.stars(ref_stack, 300)
    top = 0.5 * np.nanmax(ref_stack)
    pts = np.array([(x, y) for x, y, _ in rs if ref_stack[int(y), int(x)] < top][:150]).reshape(-1, 2)
    ref_flux = align.ap_sum(ref_stack, pts)
    meas = {}
    cache_file = cache if cache is not None else None
    memo = json.loads(cache_file.read_text()) if cache_file is not None and cache_file.exists() else {}
    key0 = f"{ref_stack.shape}:{float(np.nansum(ref_flux)):.1f}"
    if memo.get("_ref") != key0:
        memo = {"_ref": key0}
    for k, (fr, _) in nights.items():
        lights = [f for f in fr if f.kind == "Light"] or list(fr)
        pick = [lights[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(lights) - 1, min(n, len(lights)))})]
        vals = []
        for f in pick:
            if str(f.path) not in memo:
                memo[str(f.path)] = list(frame_light(f.path, f.exptime_s, rs, pts, ref_flux))
            vals.append(tuple(np.nan if v is None else v for v in memo[str(f.path)]))
        vals = [v for v in vals if np.isfinite(v[0])]
        meas[k] = (max(v[0] for v in vals), float(np.median([v[1] for v in vals])), float(np.median([v[2] for v in vals])),
                   len(vals)) if vals else None
    if cache_file is not None:
        cache_file.write_text(json.dumps({k: [None if (isinstance(x, float) and not np.isfinite(x)) else x for x in v]
                                          if k != "_ref" else v for k, v in memo.items()}))
    cvn = [k for k, (_, filt) in nights.items() if all(ok_header(x) for x in filt) and meas.get(k)]
    norm = float(np.median([meas[k][0] for k in cvn])) if cvn else 1.0
    rg0 = float(np.median([meas[k][1] for k in cvn])) if cvn else 1.0
    bg0 = float(np.median([meas[k][2] for k in cvn])) if cvn else 1.0
    out = {}
    for k, (fr, filt) in nights.items():
        bad_header = next((x for x in filt if not ok_header(x)), "")
        m = meas.get(k)
        if m is None:
            out[k] = Fingerprint(float("nan"), (np.nan,) * 3, "unknown", False, "no frame of this night could be aligned to the reference")
            continue
        thr, col = m[0] / norm, (m[1] / rg0, 1.0, m[2] / bg0)
        kind = classify(thr, col)
        spread = max(col) / max(min(col), 1e-3)
        if bad_header:
            out[k] = Fingerprint(thr, col, kind, False, f"the header says {bad_header}, not {band}" if band else
                                 f"the header says {bad_header}, not a standard CV band")
        # filters show as LIGHT (triband 0.05, broadband light-pollution 0.43 of a typical night); a 25-35 % tint is the
        # altitude (blue lost low in the sky) and is not a reason; only an extreme colour is
        elif thr < 0.6 or spread >= 1.6:
            out[k] = Fingerprint(thr, col, kind, False, f"its clearest frame got {thr:.2f} of a typical night's light per second, "
                                 f"colour {col[0]:.2f}/1/{col[2]:.2f} (R/G/B against a typical night): a {kind} filter, "
                                 "whatever the header says")
        else:
            tint = "ordinary colours" if spread < 1.3 else f"tinted {col[0]:.2f}/1/{col[2]:.2f} R/G/B (low in the sky?)"
            out[k] = Fingerprint(thr, col, kind, True, f"clearest frame {thr:.2f} of a typical night's light, {tint} "
                                 f"({m[3]} frames sampled)")
    return out
