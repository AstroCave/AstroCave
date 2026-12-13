"""Track-stacking: a night's frames added along each known asteroid's predicted path, to find
fainter objects in our pictures.

A normal stack holds the stars still, so an asteroid that moves over the night is spread along a streak and its light
is lost in the noise. Here, for each known minor planet in the field (the MPCORB copy on this computer), every frame
has the night's star-still median taken out (only things that move are left), is shifted so that the asteroid stays
still at its predicted place, and the frames are combined (sigma-clipped mean). Then, at that place:
  - S/N of the asteroid in the track stack, and in the normal (star-still) stack at its middle-time place, for
    comparison: what track-stacking gained;
  - where its light actually is against where the orbit put it (O-C, arcsec): a check of our positions;
  - a rough G magnitude from the search's own zero point (Gaia stars in the reference).
Cutouts (track stack, normal stack) as they are, nothing drawn. All numbers from code; frames read-only.

    python -m acave_transients.trackstack --target "M 33" --night YYYY-MM-DD [--mag 19] [--out DIR]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import align, frames as framesmod, mpcorblocal
from .packed import fits as pfits

HALF = 30          # cutout half size (superpixels)
MIN_SN = 5.0       # "seen" in the track stack
SEEK = 3           # px: how far from the predicted place the light may be (orbit error)
SLOW_FWHM = 2.5    # moving less than this many star widths over the night's frames, an asteroid stays in
                   # the star-still median and the track stack takes it out with the stars ((91252) 1999 CS49 on M 31,
                   # near its stationary point: "not seen", though it was there). Such a
                   # slow one is measured against the search's reference night instead, where it was elsewhere
AWAY_FWHM = 3.0    # ... when on the reference night it was at least this many star widths from tonight's place


def _png(a: np.ndarray) -> str:
    from PIL import Image
    lo, hi = np.percentile(a, 5), np.percentile(a, 99.7)
    v = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    im = Image.fromarray((v * 255).astype(np.uint8)).resize((a.shape[1] * 4, a.shape[0] * 4), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _mid_jd(path: Path) -> float | None:
    from astropy.time import Time
    h = pfits.getheader(path)
    t = h.get("DATE-OBS")
    if not t:
        return None
    return float(Time(str(t).replace(" ", "T"), scale="utc").jd + float(h.get("EXPTIME") or 0) / 2 / 86400)


def _measure(img: np.ndarray, x: float, y: float, r: int = 4) -> tuple[float, float, float, float]:
    """(flux, S/N, centroid dx, dy) at (x, y): aperture r, the noise from the ring's scatter."""
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
    rr = np.hypot(xx, yy)
    xi, yi = int(round(x)), int(round(y))
    p = img[yi - HALF:yi + HALF + 1, xi - HALF:xi + HALF + 1]
    if p.shape != rr.shape:
        return float("nan"), float("nan"), 0.0, 0.0
    ring = p[(rr > r + 3) & (rr <= r + 12)]
    sky = float(np.median(ring))
    sig = float(1.4826 * np.median(np.abs(ring - sky))) or 1e-6
    core = (rr <= r)
    flux = float((p[core] - sky).sum())
    sn = flux / (sig * math.sqrt(core.sum()))
    w = np.clip(p - sky, 0, None) * core
    t = w.sum()
    dx = float((w * xx).sum() / t) if t > 0 else 0.0
    dy = float((w * yy).sum() / t) if t > 0 else 0.0
    return flux, sn, dx, dy


def run(target: str, night: str, work: Path, folders: list[Path], mag_limit: float = 19.5, say=print) -> dict:
    from astropy.io import fits
    from astropy.wcs import WCS
    from .whynot import newest_search
    job = newest_search(work, target)
    if job is None:
        raise ValueError(f"no search of {target} on this computer: search it first")
    res = json.loads((job / "result.json").read_text())
    ref = res.get("reference")
    zp = res.get("zero_point_G")
    w = WCS(fits.getheader(job / "solve" / "ref_solved.fit"))
    scale = float(w.proj_plane_pixel_scales()[0].to_value("arcsec"))
    files = list(framesmod.group_nights(framesmod.target_frames(target, folders)).get(night) or [])
    if not files:
        raise ValueError(f"no frames of {target} on {night} in {', '.join(map(str, folders))}")
    files = sorted(files)
    say(f"{len(files)} frames of {target} on {night}; aligning each to the reference {ref}")
    R = None
    cache = work / "cache" / "".join(ch if ch.isalnum() else "_" for ch in target)
    try:
        R = np.nan_to_num(np.load(cache / f"{ref}.parts.npz")["full"]).astype(np.float32)
    except OSError:
        pass
    aligned, jds = [], []
    rstars = align.stars(R, 4000) if R is not None else None
    for k, f in enumerate(files):
        lum = align.luminance(f)
        if R is None:
            R, rstars = lum, align.stars(lum, 4000)
        M = align.match(align.stars(lum, 4000), rstars)
        jd = _mid_jd(f)
        if M is None or jd is None:
            continue
        aligned.append(align.warp(lum, M, R.shape))
        jds.append(jd)
        if (k + 1) % 10 == 0:
            say(f"  {k + 1}/{len(files)} frames aligned")
    if len(aligned) < 3:
        raise ValueError("fewer than 3 frames could be aligned")
    A = np.stack(aligned).astype(np.float32)
    del aligned
    h, wd = R.shape
    sm = align.SkyMap(w, h)          # FITS rows count from the bottom, arrays from the top
    cra, cdec = sm.to_sky(wd / 2, h / 2)
    radius = math.hypot(wd, h) / 2 * scale / 3600
    found = mpcorblocal.tracks(cra, cdec, radius, jds, mag_limit)
    say(f"{len(found)} known asteroids to V {mag_limit} cross the field during the night")
    static = np.mean(A, axis=0)
    still = np.median(A, axis=0)          # the stars, held still: taken out of every frame so only movers remain
    from .search import psf_width
    static0 = np.nan_to_num(static)       # the aligned frames' empty edges are NaN: they spread into every sum
    fwhm_px = float(psf_width(static0 - align.background(static0)))
    if not np.isfinite(fwhm_px) or fwhm_px <= 0:
        fwhm_px = 2.5                     # superpixels: these optics' usual star width
    # the reference night (the search's), matched in brightness by its stars: an empty-sky template for slow movers
    ref_diff, ref_jd = None, res.get("reference_mid_jd")
    if ref and ref != night and R is not None and R.shape == static.shape:
        R0 = np.nan_to_num(R)
        Rb, Sb = R0 - align.background(R0), static0 - align.background(static0)
        bright = (Rb > np.percentile(Rb, 99.5)) & (static0 != 0)
        ratio = Sb[bright] / np.maximum(Rb[bright], 1e-3)
        k = float(np.nanmedian(ratio[np.isfinite(ratio)])) if np.isfinite(ratio).any() else float("nan")
        ref_diff = (Sb - k * Rb) if np.isfinite(k) and k > 0 else None
        if ref_jd is None:
            mid = ((res.get("nights") or {}).get(ref) or {}).get("mid_utc")
            if mid:
                from astropy.time import Time
                ref_jd = float(Time(str(mid).replace(" ", "T").rstrip("Z"), scale="utc").jd)
        if ref_jd is None:
            try:
                ref_jd = float(np.mean(np.load(cache / f"{ref}.frames.npz")["jd"]))
            except (OSError, KeyError):
                ref_jd = None
    out = []
    for a in sorted(found, key=lambda x: x["vmag"]):
        px = np.array([sm.to_pixel(r_, d_) for r_, d_ in zip(a["ra"], a["dec"])], float)
        inside = (px[:, 0] > HALF + 2) & (px[:, 0] < wd - HALF - 2) & (px[:, 1] > HALF + 2) & (px[:, 1] < h - HALF - 2)
        if inside.sum() < 3:
            continue
        mid = int(np.argsort(np.array(jds))[len(jds) // 2])
        x0, y0 = px[mid]
        cuts = []
        for k in np.nonzero(inside)[0]:
            xs, ys = px[k]
            ix, iy = int(round(xs)), int(round(ys))
            c = (A[k] - still)[iy - HALF - 1:iy + HALF + 2, ix - HALF - 1:ix + HALF + 2]
            if c.shape != (2 * HALF + 3, 2 * HALF + 3):
                continue
            c = ndimage.shift(c, (iy - ys, ix - xs), order=1, mode="nearest")[1:-1, 1:-1]   # the asteroid at the centre
            cuts.append(c)
        if len(cuts) < 3:
            continue
        C = np.stack(cuts)
        med = np.median(C, axis=0)
        sd = 1.4826 * np.median(np.abs(C - med), axis=0) + 1e-6
        keep = np.abs(C - med) <= 3 * sd                       # stars move through the track: clipped out
        track = np.where(keep, C, 0).sum(0) / np.maximum(keep.sum(0), 1)
        # the orbit can be off by a pixel or two: measure at the brightest smoothed point within SEEK px of the
        # prediction, and the distance is the O-C
        sm_ = ndimage.gaussian_filter(track, 1.0)
        yy, xx = np.mgrid[-SEEK:SEEK + 1, -SEEK:SEEK + 1]
        win = np.where(np.hypot(xx, yy) <= SEEK, sm_[HALF - SEEK:HALF + SEEK + 1, HALF - SEEK:HALF + SEEK + 1], -np.inf)
        jy, jx = np.unravel_index(int(np.argmax(win)), win.shape)
        px_, py_ = HALF + jx - SEEK, HALF + jy - SEEK
        tflux, tsn, dx, dy = _measure(np.pad(track, HALF, mode="reflect"), px_ + HALF, py_ + HALF)   # core+ring stay in real data
        dx, dy = dx + px_ - HALF, dy + py_ - HALF
        ix0, iy0 = int(round(x0)), int(round(y0))
        scut = static[iy0 - HALF:iy0 + HALF + 1, ix0 - HALF:ix0 + HALF + 1]
        sflux, ssn, _, _ = _measure(static, x0, y0)
        g = round(zp - 2.5 * math.log10(tflux), 2) if zp and tflux > 0 and tsn >= MIN_SN else None
        move = math.hypot(*(px[inside][-1] - px[inside][0])) * scale
        method, seen, oc, sn_use = "track", bool(tsn >= MIN_SN), (round(math.hypot(dx, dy) * scale, 1) if tsn >= MIN_SN else None), tsn
        why = ""
        if move < SLOW_FWHM * fwhm_px * scale:
            # too slow for the track stack: tonight's stack less the reference night's, where it was elsewhere
            span_d = (max(jds) - min(jds)) or 1e-6
            rate_px_d = math.hypot(*(px[inside][-1] - px[inside][0])) / span_d
            away_px = rate_px_d * abs(ref_jd - float(np.median(jds))) if ref_jd else None
            if ref_diff is None or away_px is None:
                method, seen, oc, why = "too slow", False, None, ("it moved too little over the frames for the track stack, "
                                                                  "and no reference night to compare with")
            elif away_px < AWAY_FWHM * fwhm_px:
                method, seen, oc, why = "too slow", False, None, (f"it moved too little tonight, and on the reference night "
                                                                  f"it was only {away_px * scale:.0f}\" away: no empty sky to compare with")
            else:
                d_ = np.pad(ref_diff, HALF, mode="reflect")
                best = max(((_measure(d_, x0 + HALF + ox, y0 + HALF + oy), ox, oy) for ox in range(-SEEK, SEEK + 1)
                            for oy in range(-SEEK, SEEK + 1) if math.hypot(ox, oy) <= SEEK), key=lambda t: t[0][1])
                (rflux, rsn, rdx, rdy), ox, oy = best
                method, sn_use = "against the reference night", rsn
                seen = bool(rsn >= MIN_SN)
                oc = round(math.hypot(ox + rdx, oy + rdy) * scale, 1) if seen else None
                # rough: for 1999 CS49 on M 31 these came out 0.2-1.3 mag off the prediction (M 31's glow is not
                # taken out evenly by another night); positions agreed within 2-7". Said so in the report
                g = round(zp - 2.5 * math.log10(rflux), 2) if zp and rflux > 0 and seen else None
                why = (f"moved {move:.0f}\" tonight (under {SLOW_FWHM} star widths): measured against the reference night "
                       f"{ref}, when it was {away_px * scale / 60:.1f}' away; its brightness this way is rough (+-1 mag)")
        out.append({"name": a["name"], "number": a["number"], "V_predicted": a["vmag"], "frames": len(cuts),
                    "moved_arcsec": round(move), "sn_track": round(tsn, 1), "sn_normal_stack": round(ssn, 1),
                    "method": method, "sn": round(float(sn_use), 1), "why": why,
                    "seen": seen, "G_measured": g, "o_minus_c_arcsec": oc,
                    "_cut_track": _png(track), "_cut_normal": _png(scut) if scut.shape == (2 * HALF + 1,) * 2 else ""})
        say(f"  {a['name']} V {a['vmag']}: track stack S/N {tsn:.1f}, normal stack {ssn:.1f}, moved {move:.0f}\"")
    return {"target": target, "night": night, "frames": int(A.shape[0]), "reference": ref, "search_job": job.name,
            "arcsec_per_pixel": round(scale, 2), "mag_limit": mag_limit, "asteroids": out}


def report(r: dict) -> str:
    import html
    from .search_report import follow_path_link
    E = html.escape
    rows = []
    for a in r["asteroids"]:
        ident = a["number"] or a["name"]
        rows.append(
            f'<tr><td><b>{E(a["name"])}</b><br><a href="https://minorplanetcenter.net/db_search/show_object?object_id={E(str(ident))}" '
            f'target="_blank">MPC</a> · <a href="https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr={E(str(ident))}" target="_blank">JPL</a>'
            f' · {follow_path_link(a["name"], r["target"])}</td>'
            f'<td>{a["V_predicted"]}</td><td>{a["G_measured"] if a["G_measured"] is not None else "—"}</td>'
            f'<td><b>{a["sn_track"]}</b>{"<br><span style=color:#666>" + E(a.get("method", "")) + ": " + str(a.get("sn")) + "</span>" if a.get("method", "track") != "track" else ""}</td><td>{a["sn_normal_stack"]}</td><td>{a["moved_arcsec"]}″</td>'
            f'<td>{a["o_minus_c_arcsec"] if a["o_minus_c_arcsec"] is not None else "—"}</td>'
            f'<td><img src="{a["_cut_track"]}" width="160"></td><td>{"<img src=" + chr(34) + a["_cut_normal"] + chr(34) + " width=160>" if a["_cut_normal"] else ""}</td></tr>')
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Track stack {E(r['target'])} {E(r['night'])}</title>
<style>body{{font:15px/1.5 -apple-system,sans-serif;margin:16px}} td,th{{padding:4px 8px;border-bottom:1px solid #ddd;vertical-align:middle;text-align:left}}</style></head><body>
<h1>Track stack: {E(r['target'])}, {E(r['night'])}</h1>
<p>{r['frames']} frames added along each known asteroid's predicted path (MPCORB on this computer), stars clipped out;
compared with the normal star-still stack. S/N ≥ {MIN_SN} counts as seen. G from the search's zero point (rough).
Search <a href="/api/transients/jobs/{E(r['search_job'])}/report.html" target="_blank">report</a>.</p>
<table><tr><th>Asteroid</th><th>V predicted</th><th>G measured</th><th>S/N track</th><th>S/N normal</th><th>moved</th>
<th>O−C</th><th>track stack</th><th>normal stack</th></tr>{''.join(rows)}</table></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--night", required=True)
    ap.add_argument("--mag", type=float, default=19.5)
    ap.add_argument("--folders", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    work = Path.home() / "ACave-dev" / "transients"
    folders = a.folders or [work / "frame-cache"]
    r = run(a.target, a.night, work, folders, a.mag)
    out = a.out or (work / "trackstack" / f"{a.target.replace(' ', '_')}_{a.night}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({**r, "asteroids": [{k: v for k, v in x.items() if not k.startswith("_")}
                                                                    for x in r["asteroids"]]}, indent=1))
    (out / "report.html").write_text(report(r))
    print(out / "report.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
