"""Known variables measured frame by frame.

variables.py measured each known variable on a night's STACK and found a steady star scattering about 0.1 mag from
night to night there (clipped-mean stacks of 8-10 undersampled, shifted frames lose a different share of a star's
core each night), so only changes of about 0.7 mag showed: M 81's 0.3-0.4 mag eclipsing binaries were recorded but
could not be called. This module measures the same stars on every single frame, where the camera recorded them:

  where        each frame is matched to the reference (as the stack was) and the stars' reference positions carried
               back INTO the frame: nothing is resampled. Each star is re-centred on its own light (up to RECENTRE_PX)
  how          a round aperture (radius AP_R superpixels, soft edge) less the sky ring's median, on the frame's 2x2
               luminance (dark-subtracted when a master dark matches)
  clipped      a star with a raw pixel at or above align.SAT_RAW inside its aperture is clipped in THAT frame and is
               not used there, as a variable or as a comparison star (known per frame: no guessing from the peak)
  zero point   per frame and per variable: the median over the Gaia comparison stars round it (variables.py's choice
               of stars), so thin cloud, focus and the field's shading drop out frame by frame
  errors       measured, as in variables.py: every comparison star is measured as if it were a variable. What a
               steady star does from frame to frame is a frame's error (per brightness, per frame); what its nightly
               mean does from night to night is the error of a change between nights (per brightness, per night)
  a night      the median of its frames (MIN_FRAMES or more); its error the larger of the frames' own (scatter over
               root N) and the night-to-night error of steady stars as bright
  within       a star whose frames run up or down through a night by WITHIN_SIGMA times what the comparison stars'
               own runs do that night (and WITHIN_MIN mag): "fading / brightening during the night"
  time         each frame's middle, UTC, and the heliocentric JD for the field's centre (VSX epochs are HJD)

Still "G-like" magnitudes (all colours summed, Gaia G zero point): right for changes, not AAVSO-ready.
Each night's measurements are kept in the search's cache (frames are 52 MB each on network storage): a night is read once.
Nothing is sent anywhere.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from . import align, variables

AP_R = 4.0            # superpixels of the frame
RING = (7.0, 11.0)
HALF = 12             # the cut round a star
RECENTRE_PX = 2.5
MIN_SNR = 8.0         # a comparison star under this in a frame is not used in it
MIN_FRAMES = 3        # a night with fewer measured frames of a star gives it no nightly value
MAX_FRAMES = 60       # per night
MATCH_STARS = 400
WITHIN_MIN = 0.05
WITHIN_SIGMA = 5.0
WITHIN_FRAMES = 6
WITHIN_TOP = 99.0      # a run must beat this share of the steady stars' own runs that night...
WITHIN_OVER = 1.25     # ...by this factor
WITHIN_COMPS = 8      # comparison stars of like brightness needed to say what a steady star's run looks like
VERSION = "1"


def _weights(dx: float, dy: float):
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
    rr = np.hypot(xx - dx, yy - dy)
    return np.clip(AP_R + 0.5 - rr, 0.0, 1.0), (rr > RING[0]) & (rr <= RING[1])


def photometry(lum: np.ndarray, sat: np.ndarray | None, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(light, its noise, clipped) at each frame position; NaN where the star is off the frame."""
    n = len(xy)
    f, e, c = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32), np.zeros(n, bool)
    h, w = lum.shape
    yy, xx = np.mgrid[-3:4, -3:4]
    for k, (x, y) in enumerate(np.asarray(xy, float).reshape(-1, 2)):
        if not (HALF + 4 < x < w - HALF - 4 and HALF + 4 < y < h - HALF - 4):
            continue
        xi, yi = int(round(x)), int(round(y))
        p = lum[yi - HALF:yi + HALF + 1, xi - HALF:xi + HALF + 1]
        if not np.isfinite(p).all():
            continue
        wt, ring = _weights(x - xi, y - yi)
        bg = float(np.median(p[ring]))
        core = np.clip(p[HALF - 3:HALF + 4, HALF - 3:HALF + 4] - bg, 0, None)
        t = float(core.sum())
        if t > 0:   # on its own light: the match is a similarity, good to a pixel or so at the corners
            cx, cy = xi + float((core * xx).sum()) / t, yi + float((core * yy).sum()) / t
            if math.hypot(cx - x, cy - y) <= RECENTRE_PX:
                x, y = cx, cy
                xi, yi = int(round(x)), int(round(y))
                p = lum[yi - HALF:yi + HALF + 1, xi - HALF:xi + HALF + 1]
                wt, ring = _weights(x - xi, y - yi)
                bg = float(np.median(p[ring]))
        sd = 1.4826 * float(np.median(np.abs(p[ring] - bg))) + 1e-6
        area = float(wt.sum())
        f[k] = float((p * wt).sum() - bg * area)
        e[k] = sd * math.sqrt(area * (1.0 + area / float(ring.sum())))
        if sat is not None:
            c[k] = bool(sat[yi - HALF:yi + HALF + 1, xi - HALF:xi + HALF + 1][wt > 0].any())
    return f, e, c


def _frame(job):
    """One frame: (path, mid JD, light, noise, clipped) or (path, None, why)."""
    import cv2
    from .packed import fits  # frames kept compressed (.fz/.zst) read too
    from astropy.time import Time
    path, ref_stars, xy = job
    try:
        h = fits.getheader(path)
        jd = float(Time(h["DATE-OBS"], scale="utc").jd) + float(h.get("EXPTIME") or 0) / 172800.0
        sat: list = []
        lum = align.luminance(Path(path), sat=sat)
        M = align.match(align.stars(lum, MATCH_STARS), ref_stars)
        if M is None:
            return path, None, "not matched to the reference"
        inv = cv2.invertAffineTransform(M.astype(np.float64))
        fxy = np.column_stack([inv[0, 0] * xy[:, 0] + inv[0, 1] * xy[:, 1] + inv[0, 2],
                               inv[1, 0] * xy[:, 0] + inv[1, 1] * xy[:, 1] + inv[1, 2]])
        f, e, c = photometry(lum, sat[0] if sat and sat[0].shape == lum.shape else None, fxy)
        return path, jd, f, e, c
    except Exception as exc:  # noqa: BLE001 - a frame that cannot be read is left out, and said
        return path, None, str(exc)


def _key(paths: list, xy: np.ndarray, ref_stars: np.ndarray) -> str:
    from . import calib
    h = hashlib.sha1()
    h.update(("|".join(Path(p).name for p in paths) + "|" + (calib.tag(paths) if align.CALIBRATE else "") + "|" + VERSION
              + f"|{AP_R}|{RING}|{align.SAT_RAW}|" + align.band_key()).encode())
    h.update(np.round(np.asarray(xy, float), 1).tobytes())
    h.update(np.round(np.asarray(ref_stars, float)[:60, :2], 1).tobytes())
    return h.hexdigest()


def measure_night(night: str, paths: list, xy: np.ndarray, ref_stars: np.ndarray, cache: Path | None, pool=None,
                  say=print) -> dict | None:
    """Every star on every frame of a night: {"jd" [F], "flux" [F, N], "err" [F, N], "clip" [F, N], "frames" [F],
    "left_out" {frame name: why}} in time order, or None when no frame could be measured. Kept in ``cache``."""
    paths = [str(p) for p in paths][:MAX_FRAMES]
    key = _key(paths, xy, ref_stars)
    f = None if cache is None else Path(cache) / f"{night}.frames.npz"
    if f is not None and f.exists():
        try:
            z = np.load(f, allow_pickle=False)
            if str(z["key"]) == key:
                return {"jd": z["jd"], "flux": z["flux"], "err": z["err"], "clip": z["clip"],
                        "frames": [str(s) for s in z["frames"]], "left_out": {}, "cached": True}
        except Exception:  # noqa: BLE001 - an unreadable cache is made again
            pass
    jobs = [(p, ref_stars, np.asarray(xy, float)) for p in paths]
    got = list(pool.map(_frame, jobs)) if pool is not None else [_frame(j) for j in jobs]
    ok = sorted((g for g in got if g[1] is not None), key=lambda g: g[1])
    left = {Path(g[0]).name: g[2] for g in got if g[1] is None}
    for name, why in left.items():
        say(f"frame photometry: {name} left out ({why})")
    if not ok:
        return None
    out = {"jd": np.array([g[1] for g in ok]), "flux": np.array([g[2] for g in ok], np.float32),
           "err": np.array([g[3] for g in ok], np.float32), "clip": np.array([g[4] for g in ok], bool),
           "frames": [Path(g[0]).name for g in ok], "left_out": left}
    if f is not None and not left:   # a night with frames that failed is tried again next time
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, key=key, jd=out["jd"], flux=out["flux"], err=out["err"], clip=out["clip"],
                     frames=np.array(out["frames"]))
        except OSError:
            pass
    return out


def heliocentric(jd: np.ndarray, ra: float, dec: float) -> np.ndarray:
    """UTC JD -> heliocentric JD (UTC) for a place in the sky, as seen from the Earth's centre (within a few ms)."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    t = Time(np.asarray(jd, float), format="jd", scale="utc", location=EarthLocation.from_geocentric(0, 0, 0, unit=u.m))
    return np.asarray((t.utc + t.light_travel_time(SkyCoord(ra * u.deg, dec * u.deg), "heliocentric")).jd, float)


def _neighbours(comps: np.ndarray, at: np.ndarray, own: bool) -> np.ndarray:
    """For each position in ``at``: the indices of its comparison stars (nearest first, up to COMP_MAX, within
    COMP_PX; -1 fills the row). ``own``: ``at`` are the comparison stars themselves (a star is not its own neighbour)."""
    from scipy.spatial import cKDTree
    idx = np.full((len(at), variables.COMP_MAX), -1, int)
    if not len(comps):
        return idx
    tree = cKDTree(comps[:, :2])
    k = min(len(comps), variables.COMP_MAX + 1)
    d, j = tree.query(at, k, distance_upper_bound=variables.COMP_PX)
    d, j = np.asarray(d).reshape(len(at), -1), np.asarray(j).reshape(len(at), -1)
    for i in range(len(at)):
        ok = np.isfinite(d[i]) & (d[i] > (0.5 if own else 2 * AP_R))
        take = j[i][ok][:variables.COMP_MAX]
        idx[i, :len(take)] = take
    return idx


def _against(zp: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The median zero point of each row's neighbours ([F, rows]); NaN with fewer than COMP_MIN of them measured."""
    z = np.where(idx[None, :, :] >= 0, zp[:, np.clip(idx, 0, None)], np.nan)      # [F, rows, COMP_MAX]
    n = np.isfinite(z).sum(axis=2)
    with np.errstate(all="ignore"):
        med = np.nanmedian(z, axis=2)
    return np.where(n >= variables.COMP_MIN, med, np.nan)


def _robust_sd(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) >= 3 else float("nan")


def _run(t: np.ndarray, m: np.ndarray) -> float | None:
    """The change over the span of a straight line through (t, m): mag from the first frame to the last."""
    ok = np.isfinite(m)
    if ok.sum() < WITHIN_FRAMES or np.ptp(t[ok]) <= 0:
        return None
    a, _ = np.polyfit(t[ok], m[ok], 1)
    return float(a * np.ptp(t[ok]))


def reduce(stars: list[dict], comps: np.ndarray, nights: dict, centre: tuple[float, float]) -> dict:
    """``nights``: night -> measure_night()'s answer with the comparison stars first and the variables after them.
    Adds to each star "points" (a night each), "curve" (its frames) and "within" (runs through a night); returns
    the measured errors per night."""
    nc = len(comps)
    order = sorted(nights)
    g = comps[:, 2]
    nb_c = _neighbours(comps, comps[:, :2], True)
    nb_v = _neighbours(comps, np.array([(v["x"], v["y"]) for v in stars], float).reshape(-1, 2), False)
    for v in stars:
        v["points"], v["curve"], v["within"] = [], {}, []
    per, res_night, frame_sig = {}, {}, {}
    for n in order:
        d = nights[n]
        fl, er, cl = d["flux"], d["err"], d["clip"]
        with np.errstate(all="ignore"):
            good = (fl[:, :nc] > MIN_SNR * er[:, :nc]) & ~cl[:, :nc]
            zp = np.where(good, g[None, :] + 2.5 * np.log10(np.where(good, fl[:, :nc], 1.0)), np.nan)   # [F, comps]
            res = zp - _against(zp, nb_c)                                                         # each comp as a variable
            vgood = (fl[:, nc:] > 3.0 * er[:, nc:]) & ~cl[:, nc:]
            vmag = np.where(vgood, _against(zp, nb_v) - 2.5 * np.log10(np.where(vgood, fl[:, nc:], 1.0)), np.nan)
            cnt = np.isfinite(res).sum(axis=0)
            res_night[n] = np.where(cnt >= MIN_FRAMES, np.nanmedian(res, axis=0), np.nan)
            dev = res - res_night[n][None, :]                # a steady star's frames about its own night
        # a frame's error per brightness: what the comparison stars did in that frame
        sig = []
        for j in range(len(fl)):
            c_, s_ = variables._binned(g, dev[j], True)
            sig.append((c_, s_))
        frame_sig[n] = sig
        per[n] = {"vmag": vmag, "res": res, "dev": dev, "hjd": heliocentric(d["jd"], *centre), "jd": d["jd"],
                  "vclip": cl[:, nc:], "vsnr": np.where(er[:, nc:] > 0, fl[:, nc:] / er[:, nc:], np.nan)}
    models = variables.error_model(comps, res_night)
    out = {}
    for n in order:
        if n not in models:
            continue
        P, model = per[n], models[n]
        t = (P["jd"] - P["jd"][0]) * 1440.0               # minutes
        # what a steady star's run through this night looks like, per brightness
        runs = np.array([(_run(t, P["res"][:, i]) if np.isfinite(P["res"][:, i]).sum() >= WITHIN_FRAMES else None) or np.nan
                         for i in range(nc)]) if len(t) >= WITHIN_FRAMES else np.full(nc, np.nan)
        for k, v in enumerate(stars):
            m = P["vmag"][:, k]
            ok = np.isfinite(m)
            if P["vclip"][:, k].sum() > 0.5 * len(m):
                v["clipped"] = v.get("clipped", 0) + 1      # clipped in most of this night's frames
            if ok.sum() < MIN_FRAMES:
                continue
            mag = float(np.median(m[ok]))
            if mag < model["bright"]:
                continue                                    # brighter than this night measures truly
            fe = np.array([float(np.interp(mag, *frame_sig[n][j])) if len(frame_sig[n][j][0]) else np.nan
                           for j in range(len(m))])
            with np.errstate(all="ignore"):
                photon = 1.0857 / P["vsnr"][:, k]
            fe = np.where(np.isfinite(fe), np.maximum(fe, photon), photon)
            rms = _robust_sd(m) if ok.sum() >= 4 else float(np.std(m[ok]))
            own = 1.2533 * (rms if np.isfinite(rms) else float(np.nanmedian(fe[ok]))) / math.sqrt(ok.sum())
            hj = float(np.mean(P["hjd"][ok]))
            p = {"night": n, "jd": round(float(np.mean(P["jd"][ok])), 5), "hjd": round(hj, 5), "mag": round(mag, 3),
                 "err": round(max(own, float(np.interp(mag, *model["change"])), 0.003), 3),
                 "err_level": round(max(own, float(np.interp(mag, *model["level"]))), 3),
                 "frames": int(ok.sum()), "rms": round(float(rms), 3) if np.isfinite(rms) else None,
                 "comps": int((nb_v[k] >= 0).sum())}
            if v.get("period") and v.get("epoch"):
                p["phase"] = round(((hj - v["epoch"]) / v["period"]) % 1.0, 3)
            v["points"].append(p)
            v["curve"][n] = {"hjd": [round(float(x), 5) for x in P["hjd"][ok]], "min": [round(float(x), 2) for x in t[ok]],
                             "mag": [round(float(x), 3) for x in m[ok]], "err": [round(float(x), 3) for x in fe[ok]]}
            # a run through the night, against the comparison stars' own runs at this brightness
            r = _run(t, m)
            like = np.isfinite(runs) & (np.abs(g - mag) < 0.75)
            if r is not None and like.sum() >= WITHIN_COMPS:
                s = max(_robust_sd(runs[like]), 1e-3)
                # M 74, 7 frames in 11 min: 4 of 77 passed 5 sigma; the steady stars' runs have long
                # tails (drift, a passing haze), so the run must also beat nearly every steady star's own run
                top = float(np.nanpercentile(np.abs(runs[like]), WITHIN_TOP))
                # ...and the star's own frame errors (those four were mag 15, +-0.2-0.3 a frame, judged by
                # comparison stars that were brighter): the error of a straight line's run through its frames
                tt, ee = t[ok], np.maximum(fe[ok], 0.003)
                wt = 1.0 / ee ** 2
                sxx = float(np.sum(wt * (tt - np.sum(wt * tt) / np.sum(wt)) ** 2))
                s = max(s, float(np.ptp(tt)) / math.sqrt(sxx) if sxx > 0 else np.inf)
                if abs(r) >= WITHIN_MIN and abs(r) >= WITHIN_SIGMA * s and abs(r) > WITHIN_OVER * top:
                    v["within"].append({"night": n, "mag": round(r, 3), "sigma": round(s, 3),
                                        "minutes": round(float(np.ptp(t[ok])), 1), "frames": int(ok.sum())})
        fs = [b for c_, s_ in frame_sig[n] for b in s_]
        out[n] = {"change": [[round(float(a_), 2), round(float(b_), 3)] for a_, b_ in zip(*model["change"])],
                  "level": [[round(float(a_), 2), round(float(b_), 3)] for a_, b_ in zip(*model["level"])],
                  "bright": round(float(model["bright"]), 2), "frames": int(len(t)),
                  "frame": round(float(np.median(fs)), 3) if fs else None}
    return out


def judge(v: dict) -> None:
    """variables.judge, and the runs within a night."""
    variables.judge(v)
    if v.get("within"):
        w = max(v["within"], key=lambda q: abs(q["mag"]))
        v["changed"] = True
        txt = (f"{'fading' if w['mag'] > 0 else 'brightening'} during {w['night']}: {abs(w['mag']):.2f} mag in "
               f"{w['minutes']:.0f} min ({w['frames']} frames; steady stars as bright run ±{w['sigma']:.2f})")
        v["note"] = txt if v["note"] in ("steady within its errors", "one night so far") else f"{v['note']}; {txt}"


def monitor(vlist: list[dict], field: list, to_pixel, ref_bg: np.ndarray, sat_level: float, night_files: dict,
            ref_stars: np.ndarray, centre: tuple[float, float], cache: Path | None = None, workers: int = 4,
            say=print) -> dict:
    """The whole pass, frame by frame. ``night_files``: night -> the frames its stack used. Same answer as
    variables.monitor, with "method": "frames", each star's "curve" and "within", and the errors measured."""
    stars = variables.pick(vlist, field, to_pixel, ref_bg.shape, ref_bg, sat_level)
    if not stars:
        return {"stars": [], "measured": 0, "changed": 0, "far": 0, "in_field": len(vlist), "nights": sorted(night_files),
                "method": "frames"}
    comps = variables.comparison_stars(field, vlist, to_pixel, ref_bg.shape, ref_bg, sat_level)
    if len(comps) < 3 * variables.ERR_BIN_MIN:
        raise RuntimeError(f"only {len(comps)} comparison stars in the field")
    xy = np.vstack([comps[:, :2], np.array([(v["x"], v["y"]) for v in stars], float).reshape(-1, 2)])
    nights, n_cached = {}, 0
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(max_workers=max(1, workers)) if workers > 1 else None
    try:
        for n in sorted(night_files):
            got = measure_night(n, night_files[n], xy, ref_stars, cache, pool, say)
            if got is not None:
                nights[n] = got
                n_cached += bool(got.get("cached"))
    finally:
        if pool is not None:
            pool.shutdown()
    if not nights:
        raise RuntimeError("no frame could be measured")
    models = reduce(stars, comps, nights, centre)
    for v in stars:
        judge(v)
    keep = ("name", "type", "ra", "dec", "max", "min", "band", "period", "epoch", "amp", "x", "y", "points", "mean_mag", "clipped",
            "spread", "changed", "far", "note", "curve", "within", "offset")
    rows = [{k: v.get(k) for k in keep} for v in stars]
    rows.sort(key=lambda v: (not v["far"], not v["changed"], -(v.get("spread") or 0)))
    out = {"stars": rows, "measured": sum(bool(v["points"]) for v in rows), "changed": sum(bool(v["changed"]) for v in rows),
           "far": sum(bool(v["far"]) for v in rows), "in_field": len(vlist), "nights": sorted(models),
           "comparison_stars": int(len(comps)), "measured_error": models, "method": "frames",
           "frames": int(sum(len(d["jd"]) for d in nights.values())), "within": sum(bool(v["within"]) for v in rows)}
    sig = [b for m in models.values() for _, b in m["change"]]
    if sig:
        out["precision_mag"] = round(float(np.median(sig)), 3)
        out["shows_changes_from_mag"] = round(max(variables.CHANGE_MIN,
                                                  variables.CHANGE_SIGMA * math.sqrt(2.0) * float(np.median(sig))), 2)
    fr = [m["frame"] for m in models.values() if m.get("frame")]
    if fr:
        out["frame_precision_mag"] = round(float(np.median(fr)), 3)
    say(f"known variables, frame by frame: {out['measured']} of {len(vlist)} in the field measured on {out['frames']} frames "
        f"of {len(out['nights'])} nights ({n_cached} nights from the cache), {out['changed']} changed, {out['far']} far "
        "outside their catalogue range")
    return out


def csv_rows(vr: dict) -> list[list]:
    """Every frame of every star: [name, night, HJD (UTC), minutes into the night, magnitude, error]."""
    rows = [["name", "night", "hjd_utc", "minutes", "mag_g_like", "err"]]
    for v in vr.get("stars") or []:
        for n, c in sorted((v.get("curve") or {}).items()):
            rows += [[v["name"], n, h, t, m, e] for h, t, m, e in zip(c["hjd"], c["min"], c["mag"], c["err"])]
    return rows


def svg(v: dict, width: int = 560, height: int = 150) -> str:
    """A star's frames, a panel a night (magnitudes up = brighter), the night's value as a line."""
    cur = v.get("curve") or {}
    nights = [n for n in sorted(cur) if cur[n]["mag"]]
    if not nights:
        return ""
    allm = np.array([m for n in nights for m in cur[n]["mag"]])
    lo, hi = float(allm.min()), float(allm.max())
    pad = max(0.03, 0.15 * (hi - lo))
    lo, hi = lo - pad, hi + pad
    left, top, bottom, gap = 46, 8, 24, 6
    pw = (width - left - 6 - gap * (len(nights) - 1)) / len(nights)
    ph = height - top - bottom
    y = lambda m: top + (m - lo) / (hi - lo) * ph          # noqa: E731 - fainter is lower
    out = [f'<svg class="lc" viewBox="0 0 {width} {height}" role="img" aria-label="frames of {v["name"]}">']
    for m in (lo + pad, hi - pad):
        out.append(f'<text x="{left - 5}" y="{y(m) + 4:.1f}" text-anchor="end">{m:.2f}</text>')
    by = {p["night"]: p for p in v.get("points") or []}
    for i, n in enumerate(nights):
        c = cur[n]
        x0 = left + i * (pw + gap)
        span = max(c["min"][-1] - c["min"][0], 1.0)
        x = lambda t: x0 + 6 + (t - c["min"][0]) / span * (pw - 12)   # noqa: E731
        out.append(f'<rect class="pane" x="{x0:.1f}" y="{top}" width="{pw:.1f}" height="{ph}"/>')
        if n in by:
            out.append(f'<line class="mean" x1="{x0:.1f}" x2="{x0 + pw:.1f}" y1="{y(by[n]["mag"]):.1f}" y2="{y(by[n]["mag"]):.1f}"/>')
        for t, m, e in zip(c["min"], c["mag"], c["err"]):
            out.append(f'<line class="bar" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{y(m - e):.1f}" y2="{y(m + e):.1f}"/>'
                       f'<circle cx="{x(t):.1f}" cy="{y(m):.1f}" r="2"/>')
        lab = n[5:] + (f' φ{by[n]["phase"]:.2f}' if n in by and by[n].get("phase") is not None else "")
        out.append(f'<text x="{x0 + pw / 2:.1f}" y="{height - 12}" text-anchor="middle">{lab}</text>'
                   f'<text class="dim" x="{x0 + pw / 2:.1f}" y="{height - 1}" text-anchor="middle">{span:.0f} min</text>')
    out.append("</svg>")
    return "".join(out)


CSS = ("svg.lc{width:100%;max-width:560px;height:auto;display:block;margin:.3em 0}svg.lc text{font-size:10px;fill:currentColor}"
       "svg.lc text.dim{opacity:.6;font-size:9px}svg.lc rect.pane{fill:none;stroke:currentColor;stroke-opacity:.25}"
       "svg.lc circle{fill:currentColor}svg.lc line.bar{stroke:currentColor;stroke-opacity:.45}"
       "svg.lc line.mean{stroke:currentColor;stroke-opacity:.35;stroke-dasharray:3 3}")
