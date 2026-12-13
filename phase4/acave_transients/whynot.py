"""Why not caught? A saved point on the blink page, checked against what the search did, so the app names
the exact rule itself.

For one point (RA, Dec) on one night of a target, from the newest search of that target on this computer (its night
stacks, its plate solution, its lists), every measurement here is code, the same every time:
  - inside the night's frames? (the stacks' coverage at the point)
  - the light there in the night minus the reference (aperture, over the local noise): S/N
  - in the search's sources? in its "too faint" list? (within MATCH_ARCSEC)
  - what that night could reach (the search's fake-star test: half found down to G x)
  - known objects there: asteroids at the night's time (the MPCORB copy), VSX variables, GCVS
  - the strongest change within NEAR_PX and what it is
  - cutouts of night, reference and difference (as they are: nothing drawn)
then a verdict in plain words (verdict()). The explanation in sentences may come from local models (explain.py);
the verdict and the numbers never do.
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np

MATCH_ARCSEC = 15.0
NEAR_PX = 40
LINKS = {"mpc": "https://minorplanetcenter.net/db_search/show_object?object_id={}",
         "jpl": "https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html#/?sstr={}",
         "vsx": "https://vsx.aavso.org/index.php?view=results.get&ident={}"}


def _sep(ra1, dec1, ra2, dec2) -> float:
    dra = (ra1 - ra2 + 180) % 360 - 180
    return math.hypot(dra * math.cos(math.radians(dec1)), dec1 - dec2) * 3600


def newest_search(work: Path, target: str) -> Path | None:
    best = None
    for r in work.glob("*/result.json"):
        try:
            d = json.loads(r.read_text())
        except (OSError, ValueError):
            continue
        if d.get("kind") == "search" and d.get("target") == target and (best is None or r.stat().st_mtime > best.stat().st_mtime):
            best = r
    return best.parent if best else None


def _aperture(img, x, y, r=3, ri=6, ro=10):
    yy, xx = np.mgrid[-ro:ro + 1, -ro:ro + 1]
    rr = np.hypot(xx, yy)
    p = img[y - ro:y + ro + 1, x - ro:x + ro + 1]
    if p.shape != rr.shape:
        return None, None
    ring = p[(rr >= ri) & (rr <= ro)]
    sky = float(np.median(ring))
    noise = float(1.4826 * np.median(np.abs(ring - sky)))
    return float((p[rr <= r] - sky).sum()), noise


def _png(a: np.ndarray, diff: bool = False) -> str:
    from PIL import Image
    if diff:
        k = float(np.percentile(np.abs(a), 99.5)) or 1.0
        v = np.clip(0.5 + a / (2 * k), 0, 1)
    else:
        lo, hi = np.percentile(a, 5), np.percentile(a, 99.7)
        v = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    im = Image.fromarray((v * 255).astype(np.uint8)).resize((a.shape[1] * 3, a.shape[0] * 3), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def facts(target: str, ra: float, dec: float, night: str, work: Path, cache: Path) -> dict:
    """Every measurement for the point (see the module's note). Raises ValueError when there is no search to go by."""
    from astropy.io import fits
    from astropy.time import Time
    from astropy.wcs import WCS
    from . import align
    job = newest_search(work, target)
    if job is None:
        raise ValueError(f"no search of {target} on this computer: search it first")
    res = json.loads((job / "result.json").read_text())
    ref = res.get("reference")
    nights = res.get("nights") or {}
    if night not in nights:
        raise ValueError(f"{night} is not one of the search's nights ({', '.join(sorted(nights))})")
    f: dict = {"target": target, "ra": ra, "dec": dec, "night": night, "reference": ref, "search_job": job.name,
               "night_mid_utc": nights[night].get("mid_utc"), "night_frames": nights[night].get("frames")}
    nq = nights[night]
    f["night_searched"] = bool(nq.get("searched", True)) and night != ref
    f["night_why_not_searched"] = nq.get("why", "")
    f["night_depth_G"] = (nq.get("limit") or {}).get("limit_mag")
    w = WCS(fits.getheader(job / "solve" / "ref_solved.fit"))
    scale = float(w.proj_plane_pixel_scales()[0].to_value("arcsec"))
    skymap = align.SkyMap(w, int(fits.getheader(job / "solve" / "ref_solved.fit")["NAXIS2"]))   # rows: bottom-up in FITS
    x, y = skymap.to_pixel(ra, dec)
    xi, yi = int(round(x)), int(round(y))
    f["pixel_in_reference"] = [round(x, 1), round(y, 1)]
    f["arcsec_per_pixel"] = round(scale, 2)
    cdir = cache / "".join(ch if ch.isalnum() else "_" for ch in target)
    R = np.nan_to_num(np.load(cdir / f"{ref}.parts.npz")["full"]).astype(np.float32)
    z = np.load(cdir / f"{night}.parts.npz")
    N = np.nan_to_num(z["full"]).astype(np.float32)
    M = align.match(align.stars(N, 4000), align.stars(R, 4000))
    if M is None:
        raise ValueError(f"{night} could not be aligned with the reference here")
    Nw = align.warp(N, M, R.shape)
    h, wd = R.shape
    margin = 12
    f["inside_frame"] = bool(margin <= xi < wd - margin and margin <= yi < h - margin)
    cover = z["cover"] if "cover" in z.files else None
    if cover is not None and f["inside_frame"]:
        cw = align.warp(np.nan_to_num(cover).astype(np.float32), M, R.shape)
        f["frames_covering_share"] = round(float(cw[yi, xi]), 2)
    if f["inside_frame"]:
        d = Nw - R
        win = d[yi - 8:yi + 9, xi - 8:xi + 9]
        j, i = np.unravel_index(int(np.argmax(win)), win.shape)
        px, py = xi - 8 + i, yi - 8 + j
        flux, noise = _aperture(d, px, py)
        f["sn_at_point"] = round(flux / (noise * math.sqrt(29)), 1) if flux is not None and noise else None
        f["night_light_at_point"] = round(_aperture(Nw, px, py)[0] or 0.0, 1)
        f["reference_light_at_point"] = round(_aperture(R, px, py)[0] or 0.0, 1)
        # the strongest change nearby, and what it is
        import cv2
        sm = cv2.GaussianBlur(d, (0, 0), 1.2)
        box = sm[max(0, yi - NEAR_PX):yi + NEAR_PX, max(0, xi - NEAR_PX):xi + NEAR_PX]
        nz = float(1.4826 * np.median(np.abs(box - np.median(box)))) or 1.0
        jj, ii = np.unravel_index(int(np.argmax(box)), box.shape)
        X, Y = max(0, xi - NEAR_PX) + ii, max(0, yi - NEAR_PX) + jj
        nra, ndec = skymap.to_sky(X, Y)
        f["strongest_change_near"] = {"arcsec_from_point": round(math.hypot(X - x, Y - y) * scale),
                                      "z": round(float(box[jj, ii]) / nz, 1), "ra": round(nra, 5), "dec": round(ndec, 5),
                                      "night_peak": round(float(Nw[Y, X])), "reference_peak": round(float(R[Y, X]))}
        hc = 50
        f["_cutouts"] = {k: _png(a[yi - hc:yi + hc, xi - hc:xi + hc], diff=(k == "difference"))
                         for k, a in (("night", Nw), ("reference", R), ("difference", d))
                         if a[yi - hc:yi + hc, xi - hc:xi + hc].shape == (2 * hc, 2 * hc)}
    # the search's own lists
    f["in_sources"] = [{"n": k + 1, "arcsec": round(_sep(ra, dec, s["ra"], s["dec"]), 1),
                        "known": [kk.get("name") for kk in s.get("known") or []]}
                       for k, s in enumerate(res.get("sources") or []) if s.get("ra") is not None
                       and _sep(ra, dec, s["ra"], s["dec"]) < MATCH_ARCSEC]
    lp = {}
    try:
        lp = json.loads((job / "link_points.json").read_text())
    except (OSError, ValueError):
        pass
    f["in_faint_list"] = [{"id": p.get("id"), "sigma": p.get("sigma"), "arcsec": round(_sep(ra, dec, p["ra"], p["dec"]), 1)}
                          for p in (lp.get(night) or []) if isinstance(p, dict) and p.get("ra") is not None
                          and _sep(ra, dec, p["ra"], p["dec"]) < MATCH_ARCSEC]
    f["night_left_out_counts"] = nq.get("left_out") or {}
    # known objects
    f["asteroids"] = []
    try:
        from . import mpcorblocal
        if mpcorblocal.available() and nq.get("mid_utc"):
            jd = Time(nq["mid_utc"].replace(" ", "T")).jd
            for a in mpcorblocal.cone(ra, dec, 120 / 3600, jd, 21.0):
                f["asteroids"].append({"name": a["name"], "number": a.get("number"), "V": a["vmag"],
                                       "arcsec": round(_sep(ra, dec, a["ra"], a["dec"]), 1)})
    except Exception as e:  # noqa: BLE001
        f["asteroids_error"] = str(e)[:120]
    f["variables"] = []
    try:
        from . import vsxlocal
        if vsxlocal.available():
            f["variables"] = [{"name": v["name"], "type": v["type"], "range": f"{v['max']}-{v['min']}",
                               "arcsec": round(_sep(ra, dec, v["ra"], v["dec"]), 1)}
                              for v in vsxlocal.cone(ra, dec, 20 / 3600)]
    except Exception:  # noqa: BLE001
        pass
    if f.get("inside_frame") and f.get("night_searched") and f["night"] != f.get("reference"):
        try:   # the exact rule, from the search's own detector run again at the point
            px = f["pixel_in_reference"]
            old = (job / "result.json").stat().st_mtime < SIG_AP_SINCE
            f["detector_replay"] = replay(cdir, ref, night, px[0], px[1], old_aperture=old)
        except Exception as e:  # noqa: BLE001 - the measurements above still stand
            f["detector_replay"] = {"error": str(e)[:200]}
    f["verdict"] = verdict(f)
    return f


TRACE_PX = 6   # a decision this close to the point is the point's
SIG_AP_SINCE = 1796517660.0   # 2026-12-06 00:41 UTC: searches after this use the star-sized aperture


def replay(cdir: Path, ref: str, night: str, x: float, y: float, old_aperture: bool = True) -> dict:
    """The search's own detector run again on the night at the point (to name the exact rule): the night
    matched to the reference as the search does (compare), its detector map, then find() with its decision trace, with
    the 5-px aperture searches used before SIG_AP_SINCE ("as searched") and with today's search ("today"). Each: the decision
    nearest the point (rule + its numbers), or the detector's strongest value there when no spot was even considered."""
    from scipy import ndimage
    from . import align, search
    S = {n: dict(np.load(cdir / f"{n}.parts.npz", allow_pickle=True)) for n in (ref, night)}
    R = S[ref]
    R["stars"] = align.stars(np.nan_to_num(R["full"]), 4000)
    rf = np.nan_to_num(R["full"])
    rbg = rf - align.background(rf)
    sat = ndimage.binary_dilation(rf > 0.85 * float(np.nanmax(rf)), iterations=8)
    fl, _ = search.flat_topped(rbg, R["stars"])
    sat |= fl
    M = align.match(align.stars(np.nan_to_num(S[night]["full"]), 4000), R["stars"])
    if M is None:
        return {"error": "the night could not be aligned with the reference here"}
    C = search.compare(S[night], R, rbg, M, sat, search.psf_width(rbg))
    zmap = search.detect_map(C, R["stars"], search.DETECTOR)
    xi, yi = int(round(x)), int(round(y))
    out = {"in_mask": bool(C["mask"][yi, xi]) if 0 <= yi < C["mask"].shape[0] and 0 <= xi < C["mask"].shape[1] else False}
    if zmap is not None:
        w = np.nan_to_num(zmap)[max(0, yi - TRACE_PX):yi + TRACE_PX + 1, max(0, xi - TRACE_PX):xi + TRACE_PX + 1]
        out["detector_max_near"] = round(float(w.max()), 1) if w.size else None
    keep = search.SIG_AP_FWHM
    try:
        for label, fwhm in ((("as_searched", 0), ("today", keep)) if old_aperture else (("today", keep),)):
            search.SIG_AP_FWHM = fwhm
            tr: list = []
            search.find(C["im"], C["ref"], C["h1"], C["h2"], C["mask"], C["trend"], faint=[], zmap=zmap, trace=tr)
            near = [t for t in tr if t["sign"] > 0 and math.hypot(t["x"] - x, t["y"] - y) <= TRACE_PX]
            out[label] = min(near, key=lambda t: math.hypot(t["x"] - x, t["y"] - y)) if near else None
        if not old_aperture:
            out["as_searched"] = out["today"]
    finally:
        search.SIG_AP_FWHM = keep
    return out


def _halves(t: dict) -> str:
    h = t.get("half_sigma") or []
    return f"; {h[0]} and {h[1]} sigma in each half of the night" if len(h) == 2 and None not in h else ""


RULE_WORDS = {
    "not star-shaped": lambda t: f"not star-shaped (FWHM {t.get('fwhm_px')} px, elongation {t.get('elongation')}; "
                                 f"the search keeps FWHM {t.get('fwhm_limits')}, elongation under {t.get('elongation_limit')})",
    "a bright and dark pair": lambda t: "a bright spot beside a dark one (how a slightly misaligned star looks)",
    "faint list only": lambda t: (f"kept only on the faint list ({t.get('change_sigma')} sigma in a {t.get('aperture_r')}-px "
                                  f"aperture, needs {t.get('needed_sigma')}): used only to link a mover across nights"),
    "under the detector's cut": lambda t: f"under the detector's cut ({t.get('sigma')} sigma, needs {t.get('detector_cut')})",
    "too small a change": lambda t: (f"its brightness test failed: {t.get('change_sigma')} sigma measured in a "
                                     f"{t.get('aperture_r')}-px aperture, needs {t.get('needed_sigma')}"),
    "fainter, but the night could not show it": lambda t: "a fading the night was not deep enough to show",
    "in one half of the night only": lambda t: (f"seen in only one half of the night{_halves(t)}, "
                                                f"each half needs {t.get('needed_half_sigma')} sigma"),
    "found": lambda t: f"finds it (detector {t.get('sigma')} sigma{_halves(t)})",
    "found (moving)": lambda t: f"finds it as a moving object{_halves(t)}",
}


def rule_words(t: dict | None, detector_max: float | None) -> str:
    if t is None:
        return (f"no spot there was even considered (the detector's strongest value there {detector_max} sigma, its "
                f"faint-list floor is 2.5)") if detector_max is not None else "no spot there was considered"
    return RULE_WORDS.get(t["rule"], lambda t: t["rule"])(t)


def verdict(f: dict) -> str:
    """The plain answer, from the measurements alone."""
    if not f.get("inside_frame"):
        return f"the point is outside (or at the edge of) the {f['night']} frames: the search could not look there"
    if f["night"] == f.get("reference"):
        return f"{f['night']} is the reference night: nothing is searched on it (other nights are compared with it)"
    if not f.get("night_searched"):
        return f"{f['night']} was not searched ({f.get('night_why_not_searched') or 'see the search report'})"
    if f.get("in_sources"):
        s = f["in_sources"][0]
        return f"the search did list it: source S{s['n']}" + (f" ({', '.join(s['known'])})" if s["known"] else "")
    if f.get("in_faint_list"):
        p = f["in_faint_list"][0]
        return (f"the search saw it but only faintly ({p['sigma']} sigma, under its 6-sigma cut): kept only to link a "
                "moving object across nights, never listed alone")
    sn = f.get("sn_at_point")
    ast = [a for a in f.get("asteroids") or [] if a["arcsec"] < 30]
    rp = f.get("detector_replay") or {}
    if rp and not rp.get("error"):
        who = f"; it is {ast[0]['name']} ({ast[0]['arcsec']}\" from where its orbit puts it, V {ast[0]['V']})" if ast else ""
        then = rule_words(rp.get("as_searched"), rp.get("detector_max_near"))
        now = rp.get("today")
        if now and now.get("rule", "").startswith("found") and not (rp.get("as_searched") or {}).get("rule", "").startswith("found"):
            return (f"light there on {f['night']} (S/N {sn}); the search as it ran set it aside: {then}. Today's search "
                    f"(star-sized aperture) {rule_words(now, None)}{who}")
        return f"light there on {f['night']} (S/N {sn}); the search set it aside: {then}{who}"
    depth = f.get("night_depth_G")
    if sn is not None and sn < 3:
        why = f"no light above the noise there on {f['night']} (S/N {sn})"
        if ast and depth is not None and ast[0]["V"] > depth:
            why += (f": {ast[0]['name']} was predicted there at V {ast[0]['V']}, fainter than this night could show "
                    f"(half of the test stars found down to G {depth})")
        elif ast:
            why += f": {ast[0]['name']} was predicted there (V {ast[0]['V']}) but does not show"
        return why
    return (f"some light there (S/N {sn}) but below the search's cut or set aside by its shape checks on {f['night']} "
            "(see the night's left-out counts)")


def report(f: dict, explanation: dict | None = None) -> str:
    import html
    E = html.escape
    rows = []
    for a in f.get("asteroids") or []:
        ident = a.get("number") or a["name"]
        rows.append(f'<li>asteroid <b>{E(a["name"])}</b>, V {a["V"]}, {a["arcsec"]}″ from the point · '
                    f'<a href="{E(LINKS["mpc"].format(ident))}" target="_blank">MPC</a> · '
                    f'<a href="{E(LINKS["jpl"].format(ident))}" target="_blank">JPL</a></li>')
    for v in f.get("variables") or []:
        rows.append(f'<li>variable <b>{E(v["name"])}</b> ({E(str(v["type"]))}, {E(v["range"])}), {v["arcsec"]}″ · '
                    f'<a href="{E(LINKS["vsx"].format(v["name"].replace(" ", "+")))}" target="_blank">VSX</a></li>')
    cut = "".join(f'<figure><img src="{u}" alt="{k}"><figcaption>{E(k)}{" (" + E(f["night"]) + ")" if k == "night" else ""}'
                  f'</figcaption></figure>' for k, u in (f.get("_cutouts") or {}).items())
    sc = f.get("strongest_change_near") or {}
    ex = ""
    if explanation:
        ex = (f'<h2>In words</h2><p>{E(explanation.get("text", ""))}</p><p class="sub">{E(explanation.get("how", ""))}</p>')
    keep = {k: v for k, v in f.items() if not k.startswith("_")}
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Why not caught? {E(f['target'])} {E(f['night'])}</title>
<style>body{{font:15px/1.5 -apple-system,Segoe UI,sans-serif;margin:16px;max-width:980px}} figure{{display:inline-block;margin:6px}}
figcaption{{font-size:13px;color:#666}} .v{{font-size:18px;font-weight:600}} code{{font-size:13px}} .sub{{color:#666}}</style></head><body>
<h1>Why not caught? {E(f['target'])}, {E(f['night'])}</h1>
<p class="v">{E(f['verdict'])}</p>
<p>Point RA {f['ra']:.5f}° Dec {f['dec']:+.5f}° · reference night {E(str(f.get('reference')))} · that night {E(str(f.get('night_frames')))},
reached G {E(str(f.get('night_depth_G')))} (half of the test stars found) · S/N at the point {E(str(f.get('sn_at_point')))} ·
search <a href="/api/transients/jobs/{E(f['search_job'])}/report.html" target="_blank">report</a> ·
<a href="/api/transients/jobs/{E(f['search_job'])}/blink.html" target="_blank">blink</a></p>
<h2>Known objects there</h2><ul>{''.join(rows) or '<li>none in the catalogues on this computer</li>'}</ul>
<h2>The strongest change nearby</h2><p>{sc.get('arcsec_from_point', '?')}″ from the point, {sc.get('z', '?')} sigma
(peak {sc.get('night_peak', '?')} on the night, {sc.get('reference_peak', '?')} on the reference)</p>
{cut}{ex}
<details><summary>Every measurement</summary><pre>{E(json.dumps(keep, indent=1, default=str))}</pre></details>
</body></html>"""
