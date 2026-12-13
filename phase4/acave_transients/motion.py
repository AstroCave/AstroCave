"""Moving within a night: a find's position fitted frame by frame.

Why: M 77's two lights on one night moved over 9 frames in 12 minutes (0.50"/min), where a
night-to-night search only sees them as "gone" spots. A moving spot is an asteroid or
a comet; its path over the night, checked against the asteroid lists at each frame's time, names it, and when no list
has it the positions are what the Minor Planet Center's checker needs.

For each find worth it (unidentified, moving between the night's halves, or a light seen only in the reference night
with no star under it; asteroids already named too, as a check), on the night the light is there:
  - every frame matched to the reference grid, scaled to a template of the same sky without the light (the reference
    stack for a light on a searched night; another night's stack for a light in the reference night) and subtracted;
  - in each difference, the brightest smoothed peak within SEARCH_PX of where the light was last seen, centroided;
  - a straight-line fit of x(t), y(t) over the frames that show it at SEEN sigma or more.
Shift-and-stack (M 106: a light "possibly moving", too faint in any one frame for a clean path).
When the frame-by-frame track fails, the difference frames are added up along every straight path a body could take
(to SYN_MAX_PX of travel over the night), each path's sum searched for a point of light. A faint mover is invisible
in each frame and plain in the sum along its own path; a steady light or noise is brightest (or equally dull) with
no shift at all. It counts when the best path's sum reaches SYN_SIGMA, beats the unshifted sum by SYN_GAIN, travels
SYN_MIN_TRAVEL_PX or more, and shows in both halves of the frames (odd and even) at the same place.

Camera-fixed lights (a shift-and-stack "mover" on M 106: 13 sigma at 3"/min, on a night with no matching
dark): a warm pixel is fixed on the CAMERA, and as the picture drifts and dithers over the frames it crosses the
sky-aligned frames like a mover. Measured there: the light fell on camera pixel (2169.0, 944.0) within 0.3 px in all
8 frames while the picture wandered 5 px, not in a straight line. So each frame's own alignment gives the path of
a point fixed on the camera, and
  - a light whose frames all map back to ONE camera pixel (within CAMERA_RMS_PX) while the picture moved is the
    camera's, however good its "track";
  - the frames are also added up along the camera's own (crooked) path: when that sum comes to CAMERA_NEAR of the
    best straight path's, the light is the camera's.
Such a light is a warm pixel or a mark on the detector, set aside as a hot pixel, never a mover.

A track counts when it has MIN_POINTS such frames, travels at least MIN_TRAVEL_PX, at least TRAVEL_OVER_SCATTER times
its scatter, and its scatter is under MAX_SCATTER_PX. It reports the rate ("/min), the direction (position angle,
north through east), each frame's UTC time and RA/Dec, and what SkyBoT knows along it.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from .packed import fits  # frames kept compressed (.fz/.zst) read too
from astropy.time import Time

from . import align

MAX_SOURCES = 12
MAX_FRAMES = 40
SEARCH_PX = 12        # reference pixels (~4.5" each) round the last position
SEEN = 3.0
MIN_POINTS = 4
MIN_TRAVEL_PX = 1.0
TRAVEL_OVER_SCATTER = 4.0
MAX_SCATTER_PX = 0.85
MATCH_ARCSEC = 30.0   # a SkyBoT body this close to the track at the track's middle time names it
CAMERA_RMS_PX = 0.6   # a light whose frames all fall within this (RMS) of ONE camera pixel is on the camera, not the sky
CAMERA_MIN_PX = 1.0   # ... when the picture moved at least this much over the frames (else a warm pixel stays put)
CAMERA_NEAR = 0.85    # the frames added up along the camera's own path reach this share of the best path's sum: the camera's
CUT = 46              # shift-and-stack works on this half-size round the find (reference pixels)
SYN_MIN_FRAMES = 5
SYN_MAX_PX = 30.0     # travel over the night's frames searched (30 px ~ 135"; 4.5"/min over half an hour)
SYN_SIGMA = 6.5       # thousands of paths are tried: noise alone reaches ~5
SYN_GAIN = 1.0        # ... and it must beat the sum with no shift by this much,
SYN_GAIN_X = 1.12     # and by this factor (a bright steady light gains a few per cent from the resampling alone)
SYN_HALF = 3.0        # in the odd frames and in the even frames, each alone
SYN_MIN_TRAVEL_PX = 4.0   # less travel than this barely smears a steady light: cannot be told from one
SYN_CLIP = 6.0        # a frame's pixel beyond this many of its own sigmas is a star's leftover or a cosmic ray: held


def _mid_jd(path: Path) -> float | None:
    try:
        h = fits.getheader(path)
        return float(Time(h["DATE-OBS"], scale="utc").jd) + float(h.get("EXPTIME") or 0) / 172800.0
    except Exception:  # noqa: BLE001
        return None


def _ap(img, x, y, r=3.0):
    xi, yi = int(round(x)), int(round(y))
    cut = img[yi - 12:yi + 13, xi - 12:xi + 13]
    if cut.shape != (25, 25) or not np.isfinite(cut).all():
        return None
    yy, xx = np.mgrid[-12:13, -12:13]
    rr = np.hypot(xx + xi - x, yy + yi - y)
    ann = cut[(rr > 7) & (rr < 12)]
    bg = np.median(ann)
    sd = 1.4826 * np.median(np.abs(ann - bg)) + 1e-6
    ap = cut[rr <= r]
    return float((ap - bg).sum()), float(sd * math.sqrt(ap.size))


def _scale(frame, template, stars):
    rs = []
    for x, y in np.asarray(stars)[:300, :2]:
        a, b = _ap(template, x, y), _ap(frame, x, y)
        if a and b and a[0] > 20 * a[1] and b[0] > 0:
            rs.append(a[0] / b[0])
        if len(rs) >= 60:
            break
    return float(np.median(rs)) if len(rs) >= 10 else None


def _peak(d, x, y, r):
    """The brightest smoothed peak of d within r of (x, y), centroided: (x, y, sigma) or None."""
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = max(0, yi - r - 6), max(0, xi - r - 6)
    win = np.nan_to_num(d[y0:yi + r + 7, x0:xi + r + 7]).astype(np.float32)
    if win.size == 0:
        return None
    sm = cv2.GaussianBlur(win, (0, 0), 1.2)
    noise = 1.4826 * float(np.median(np.abs(sm - np.median(sm)))) + 1e-6
    yy, xx = np.mgrid[0:sm.shape[0], 0:sm.shape[1]]
    inside = np.hypot(xx + x0 - x, yy + y0 - y) <= r
    if not inside.any():
        return None
    j = np.argmax(np.where(inside, sm, -np.inf))
    py, px = np.unravel_index(j, sm.shape)
    p = np.clip(win[max(0, py - 3):py + 4, max(0, px - 3):px + 4], 0, None)
    t = p.sum()
    if t <= 0:
        return None
    gy, gx = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    cy = (p * gy).sum() / t + max(0, py - 3) + y0
    cx = (p * gx).sum() / t + max(0, px - 3) + x0
    return float(cx), float(cy), float(sm[py, px] / noise)


def _shift_sum(cuts: list, w: np.ndarray, dts: np.ndarray, vx: float, vy: float) -> np.ndarray:
    """The frames' sum along the path (vx, vy px/min), in units of its own noise."""
    acc = np.zeros_like(cuts[0])
    for c, wi, dt in zip(cuts, w, dts):
        if vx == 0 and vy == 0:
            acc += wi * c
        else:
            M = np.float32([[1, 0, -vx * dt], [0, 1, -vy * dt]])
            acc += wi * cv2.warpAffine(c, M, (c.shape[1], c.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0.0)
    noise = 1.4826 * float(np.median(np.abs(acc - np.median(acc)))) + 1e-9
    return acc / noise


def _best_in(S: np.ndarray, r: float) -> tuple[float, int, int]:
    c = S.shape[0] // 2
    yy, xx = np.mgrid[0:S.shape[0], 0:S.shape[1]]
    j = np.argmax(np.where(np.hypot(xx - c, yy - c) <= r, S, -np.inf))
    py, px = np.unravel_index(j, S.shape)
    return float(S[py, px]), int(px), int(py)


def synthetic(cuts: list, x0: float, y0: float, sky, camera: dict | None = None) -> dict | None:
    """Shift-and-stack on ``cuts`` [(jd, difference cut-out centred on (x0, y0))]: {"moving", "sigma", "sigma_still",
    "rate_arcsec_min", "pa_deg", ...} or None when there are too few frames."""
    cuts = [(t, c) for t, c in cuts if c is not None and c.shape == (2 * CUT + 1, 2 * CUT + 1)]
    if len(cuts) < SYN_MIN_FRAMES:
        return None
    cuts.sort(key=lambda z: z[0])
    T = np.array([t for t, _ in cuts])
    dts = (T - T.mean()) * 1440.0
    span = float(dts.max() - dts.min())
    if span <= 0:
        return None
    sm, w = [], []
    for _, c in cuts:
        c = np.nan_to_num(c).astype(np.float32)
        c = c - np.median(c)
        sd = 1.4826 * float(np.median(np.abs(c))) + 1e-6
        sm.append(cv2.GaussianBlur(np.clip(c, -SYN_CLIP * sd, SYN_CLIP * sd), (0, 0), 1.2))
        w.append(1.0 / sd ** 2)
    w = np.array(w, dtype=np.float32) / float(np.sum(w))
    still = _shift_sum(sm, w, dts, 0.0, 0.0)
    sigma_still = _best_in(still, SEARCH_PX + 8)[0]
    step = 1.0 / span                                  # a pixel of travel over the frames
    n = int(SYN_MAX_PX)
    best = (-np.inf, 0.0, 0.0, 0, 0)
    for iy in range(-n, n + 1):
        for ix in range(-n, n + 1):
            if ix * ix + iy * iy > n * n:
                continue
            v, px, py = _best_in(_shift_sum(sm, w, dts, ix * step, iy * step), SEARCH_PX)
            if v > best[0]:
                best = (v, ix * step, iy * step, px, py)
    b0 = best
    for fy in np.arange(-0.75, 0.76, 0.25):              # round the best path, a quarter pixel at a time
        for fx in np.arange(-0.75, 0.76, 0.25):
            if fx == 0 and fy == 0:
                continue
            vx, vy = b0[1] + fx * step, b0[2] + fy * step
            v, px, py = _best_in(_shift_sum(sm, w, dts, vx, vy), SEARCH_PX)
            if v > best[0]:
                best = (v, vx, vy, px, py)
    sig, vx, vy, px, py = best
    travel = float(math.hypot(vx, vy) * span)
    halves = []
    for sel in (slice(0, None, 2), slice(1, None, 2)):
        wh = w[sel] / float(np.sum(w[sel]))
        H = _shift_sum(sm[sel], wh, dts[sel], vx, vy)
        halves.append(float(H[max(0, py - 1):py + 2, max(0, px - 1):px + 2].max()))
    # the same frames added up along the camera's own path: a warm pixel adds up there as well as anywhere
    sigma_camera, cam_travel = None, 0.0
    offs = [(camera or {}).get(t) for t, _ in cuts]
    if all(o is not None for o in offs) and offs:
        o = np.array(offs, float)
        cam_travel = float(np.hypot(*(o.max(axis=0) - o.min(axis=0))))
        acc = np.zeros_like(sm[0])
        for c, wi, (dx, dy) in zip(sm, w, o):
            acc += wi * cv2.warpAffine(c, np.float32([[1, 0, -dx], [0, 1, -dy]]), (c.shape[1], c.shape[0]),
                                       flags=cv2.INTER_LINEAR, borderValue=0.0)
        acc /= 1.4826 * float(np.median(np.abs(acc - np.median(acc)))) + 1e-9
        sigma_camera = _best_in(acc, SEARCH_PX)[0]
    gains = sig >= sigma_still + SYN_GAIN and sig >= sigma_still * SYN_GAIN_X
    moving = bool(sig >= SYN_SIGMA and gains and travel >= SYN_MIN_TRAVEL_PX and min(halves) >= SYN_HALF)
    why = "" if moving else (
        "no light adds up along any path" if sig < SYN_SIGMA else
        "it adds up as well with no shift: a steady light, not a mover" if not gains or travel < SYN_MIN_TRAVEL_PX else
        "it shows in only one half of the frames")
    camera_fixed = bool(sigma_camera is not None and cam_travel >= CAMERA_MIN_PX and sigma_camera >= SYN_SIGMA
                        and sigma_camera >= CAMERA_NEAR * max(sig, sigma_still))
    if camera_fixed:
        moving = False
        why = _camera_why(cam_travel, f"added up along the camera's own path it reaches {sigma_camera:.1f} sigma, "
                                      f"{sig:.1f} along the best straight path")
    out = {"moving": moving, "camera_fixed": camera_fixed,
           "sigma_camera": None if sigma_camera is None else round(float(sigma_camera), 1),
           "sigma": round(float(sig), 1), "sigma_still": round(float(sigma_still), 1),
           "halves": [round(h, 1) for h in halves], "frames": len(cuts), "span_min": round(span, 1),
           "travel_px": round(travel, 2), "paths_tried": int(math.pi * n * n), "why": why}
    # its place at the middle time, then at the first and last frames along the path
    mx, my = x0 - CUT + px, y0 - CUT + py
    ends = [(mx + vx * dt, my + vy * dt) for dt in (float(dts.min()), 0.0, float(dts.max()))]
    (ra0, de0), (ram, dem), (ra1, de1) = (sky(x, y) for x, y in ends)
    dra = (ra1 - ra0) * math.cos(math.radians((de0 + de1) / 2)) * 3600.0
    dde = (de1 - de0) * 3600.0
    out.update({"rate_arcsec_min": round(math.hypot(dra, dde) / span, 2),
                "pa_deg": round((math.degrees(math.atan2(dra, dde)) + 360.0) % 360.0, 0),
                "mid_jd": float(T.mean()), "mid_ra": round(ram, 6), "mid_dec": round(dem, 6),
                "positions": [{"utc": Time(t, format="jd").iso[:19], "ra": round(r_, 6), "dec": round(d_, 6),
                               "sigma": round(float(sig), 1)}
                              for t, (r_, d_) in zip((float(T.min()), float(T.mean()), float(T.max())),
                                                     ((ra0, de0), (ram, dem), (ra1, de1)))]})
    return out


def camera_offsets(Ms: list, x: float, y: float) -> dict:
    """Where a point fixed on the camera, lying at reference (x, y) in the middle frame, falls in each frame:
    {jd: (dx, dy)} in reference pixels from (x, y). ``Ms``: [(jd, frame -> reference transform)]."""
    if len(Ms) < 3:
        return {}
    Ms = sorted(Ms, key=lambda z: z[0])
    mid = Ms[len(Ms) // 2][1]
    u, v = align.apply(cv2.invertAffineTransform(np.asarray(mid, np.float64)), (x, y))
    out = {}
    for t, M in Ms:
        px, py = align.apply(np.asarray(M, np.float64), (u, v))
        out[t] = (float(px - x), float(py - y))
    return out


def on_camera(pts: list, Ms: list) -> tuple[float, float] | None:
    """The frames' measured positions taken back to camera pixels: (their RMS scatter about one camera pixel, how far
    the same positions range over the reference grid), or None with too few. ``pts``: [(jd, x, y, sigma)]."""
    by = {t: M for t, M in Ms}
    cam, ref = [], []
    for t, x, y, _ in pts:
        if t in by:
            cam.append(align.apply(cv2.invertAffineTransform(np.asarray(by[t], np.float64)), (x, y)))
            ref.append((x, y))
    if len(cam) < MIN_POINTS:
        return None
    cam, ref = np.array(cam), np.array(ref)
    rms = float(np.sqrt(np.mean(np.sum((cam - cam.mean(axis=0)) ** 2, axis=1))))
    return rms, float(np.hypot(*(ref.max(axis=0) - ref.min(axis=0))))


def _camera_why(travel: float, how: str) -> str:
    return (f"it moves with the camera, not with the sky: the picture moved {travel:.1f} px over the frames and this light "
            f"stayed on one camera pixel ({how}): a warm pixel or a mark on the detector")


def track(paths, template, ref_stars, x0, y0, sky, shape) -> dict | None:
    res = _track(paths, template, ref_stars, x0, y0, sky, shape)
    cuts, Ms, pts = res.pop("_cuts", []), res.pop("_Ms", []), res.pop("_pts", [])
    oc = on_camera(pts, Ms)
    if oc is not None:
        res["camera_rms_px"], res["camera_travel_px"] = round(oc[0], 2), round(oc[1], 2)
        if oc[0] <= CAMERA_RMS_PX and oc[1] >= CAMERA_MIN_PX:
            res["ok"], res["camera_fixed"] = False, True
            res["why"] = _camera_why(oc[1], f"within {oc[0]:.1f} px in {len(pts)} frames")
            return res
    if res.get("ok"):
        res["method"] = "frame by frame"
        return res
    # too faint to follow frame by frame: the frames added up along every path it could take
    try:
        syn = synthetic(cuts, x0, y0, sky, camera_offsets(Ms, x0, y0))
    except Exception as e:  # noqa: BLE001 - a help, never a reason to lose the frame-by-frame answer
        syn = None
        res["synthetic_error"] = str(e)[:200]
    if syn is not None:
        res["synthetic"] = {k: syn.get(k) for k in ("moving", "sigma", "sigma_still", "sigma_camera", "halves", "frames",
                                                     "span_min", "travel_px", "paths_tried", "why")}
        if syn.get("camera_fixed"):
            res["camera_fixed"], res["why"] = True, syn["why"]
        elif syn["moving"]:
            res.update({"ok": True, "method": "shift-and-stack", "points": syn["frames"], "span_min": syn["span_min"],
                        "travel_px": syn["travel_px"], "scatter_px": None, "why": "",
                        **{k: syn[k] for k in ("rate_arcsec_min", "pa_deg", "mid_jd", "mid_ra", "mid_dec", "positions")}})
    return res


def _track(paths, template, ref_stars, x0, y0, sky, shape) -> dict:
    """Follow a light from (x0, y0) through the frames: the fitted track, or None."""
    pts, cuts, Ms = [], [], []
    x, y = x0, y0
    frames = []
    for p in list(paths)[:MAX_FRAMES]:
        t = _mid_jd(Path(p))
        if t is None:
            continue
        frames.append((t, p))
    frames.sort()
    for t, p in frames:
        try:
            lum = align.luminance(Path(p))
            M = align.match(align.stars(lum, 400), ref_stars)
        except Exception:  # noqa: BLE001
            continue
        if M is None:
            continue
        Ms.append((t, M))
        im = align.warp(lum, M, shape)
        im = np.nan_to_num(im) - align.background(np.nan_to_num(im))
        k = _scale(im, template, ref_stars)
        if k is None:
            continue
        d = im * k - template
        xi0, yi0 = int(round(x0)), int(round(y0))
        cut = d[yi0 - CUT:yi0 + CUT + 1, xi0 - CUT:xi0 + CUT + 1]
        cuts.append((t, cut.copy() if cut.shape == (2 * CUT + 1, 2 * CUT + 1) else None))
        got = _peak(d, x, y, SEARCH_PX)
        if got is None:
            continue
        gx, gy, sig = got
        if sig >= SEEN:
            pts.append((t, gx, gy, sig))
            x, y = gx, gy           # follow the light
    if len(pts) < MIN_POINTS:
        return {"ok": False, "why": f"seen in {len(pts)} frame{'s' if len(pts) != 1 else ''} only (needs {MIN_POINTS})",
                "points": len(pts), "_cuts": cuts, "_Ms": Ms, "_pts": pts}
    T = np.array([q[0] for q in pts])
    X = np.array([q[1] for q in pts])
    Y = np.array([q[2] for q in pts])
    tm = T.mean()
    dt_min = (T - tm) * 1440.0
    A = np.stack([np.ones_like(dt_min), dt_min], 1)
    cx, *_ = np.linalg.lstsq(A, X, rcond=None)
    cy, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = np.hypot(X - A @ cx, Y - A @ cy)
    scatter = float(np.sqrt(np.mean(res ** 2)))
    span = float(dt_min.max() - dt_min.min())
    travel = float(math.hypot(cx[1], cy[1]) * span)
    ok = travel >= MIN_TRAVEL_PX and travel >= TRAVEL_OVER_SCATTER * max(scatter, 0.12) and scatter <= MAX_SCATTER_PX
    # rate and direction on the sky (from the sky positions at the ends of the fit)
    ra0, de0 = sky(cx[0] + cx[1] * dt_min.min(), cy[0] + cy[1] * dt_min.min())
    ra1, de1 = sky(cx[0] + cx[1] * dt_min.max(), cy[0] + cy[1] * dt_min.max())
    dra = (ra1 - ra0) * math.cos(math.radians((de0 + de1) / 2)) * 3600.0
    dde = (de1 - de0) * 3600.0
    rate = math.hypot(dra, dde) / max(span, 1e-6)
    pa = (math.degrees(math.atan2(dra, dde)) + 360.0) % 360.0
    mid_ra, mid_de = sky(cx[0], cy[0])
    positions = []
    for t, px, py, s in pts:
        r_, d_ = sky(px, py)
        positions.append({"utc": Time(t, format="jd").iso[:19], "ra": round(r_, 6), "dec": round(d_, 6), "sigma": round(s, 1)})
    return {"ok": bool(ok), "points": len(pts), "span_min": round(span, 1), "travel_px": round(travel, 2),
            "scatter_px": round(scatter, 2), "rate_arcsec_min": round(rate, 2), "pa_deg": round(pa, 0),
            "mid_jd": float(tm), "mid_ra": round(mid_ra, 6), "mid_dec": round(mid_de, 6), "positions": positions,
            "_cuts": cuts, "_Ms": Ms, "_pts": pts,
            "why": "" if ok else ("too little travel for its scatter" if travel < TRAVEL_OVER_SCATTER * max(scatter, 0.12)
                                  else "too scattered for a straight path" if scatter > MAX_SCATTER_PX else "too little travel")}


def check(sources: list[dict], night_files: dict, refn: str, ref_img: np.ndarray, ref_stars: np.ndarray, night_image,
          sky, skybot=None, say=print) -> int:
    """Adds "motion" to the finds worth following; returns how many moved. ``night_image(n)``: that night's stack on
    the reference grid (sky removed) or None; ``sky(x, y)``: reference pixel to (RA, Dec); ``skybot(ra, dec, jd, r)``."""
    def worth(s):
        gone = all(q.get("kind") == "fainter / gone" for q in s["spots"]) and not s.get("gaia")
        asteroid = any("SkyBoT" in (k.get("catalogue") or "") for k in s.get("known") or [])
        # M 106 S1: movers linked over nights must be looked at here too, or a linked "mover" whose one
        # solid spot sat on a warm camera pixel goes through. Its solid spots are checked like any find
        return s.get("rank", 9) <= 2 or s.get("moving") or gone or asteroid
    want = [s for s in sources if worth(s)][:MAX_SOURCES]
    if not want:
        return 0
    ref = np.nan_to_num(ref_img) - align.background(np.nan_to_num(ref_img))
    shape = ref.shape
    others = [n for n in night_files if n != refn]
    moved = 0
    for s in want:
        solid = [q for q in s["spots"] if not q.get("faint")] or s["spots"]
        q = max(solid, key=lambda q: q.get("sigma") or 0)
        gone = q.get("kind") == "fainter / gone"
        n = refn if gone else q["night"]
        if gone:   # the light was in the reference night: its frames against another night's stack
            tmpl = None
            for o in sorted(others, key=lambda o: -len(night_files.get(o) or [])):
                tmpl = night_image(o)
                if tmpl is not None:
                    break
            if tmpl is None:
                continue
        else:
            tmpl = ref
        x0, y0 = (q.get("half_xy") or [[q["x"], q["y"]]])[0] if q.get("kind") == "moving" else (q["x"], q["y"])
        try:
            tr = track(night_files.get(n) or [], tmpl, ref_stars, x0, y0, sky, shape)
        except Exception as e:  # noqa: BLE001
            say(f"motion of a find left out: {e}")
            continue
        if tr is None:
            continue
        tr["night"] = n
        if tr.get("method") == "shift-and-stack":
            say(f"shift-and-stack: a faint mover at {tr['rate_arcsec_min']}\"/min ({tr['synthetic']['sigma']} sigma along "
                f"its path, {tr['synthetic']['sigma_still']} with no shift)")
        if tr["ok"] and skybot is not None:
            try:
                L = skybot(tr["mid_ra"], tr["mid_dec"], tr["mid_jd"], 0.05)
                best = sorted(((math.hypot((a["ra"] - tr["mid_ra"]) * math.cos(math.radians(tr["mid_dec"])),
                                           a["dec"] - tr["mid_dec"]) * 3600, a) for a in L), key=lambda z: z[0])
                if best and best[0][0] <= MATCH_ARCSEC:
                    a = best[0][1]
                    tr["skybot"] = {"name": a["name"], "vmag": a.get("vmag"), "sep_arcsec": round(best[0][0], 1)}
                else:
                    tr["skybot"] = None
            except Exception:  # noqa: BLE001 - not asked: unknown, not "not an asteroid"
                tr["skybot_failed"] = True
        if s.get("track"):   # a mover over nights keeps its own motion; this night's check is kept beside it
            s["night_motion"] = tr
        else:
            s["motion"] = tr
        if tr.get("camera_fixed"):
            s["flags"].append("moves with the camera, not with the sky (a warm pixel or a mark on the detector): " + tr["why"].split(": ", 1)[-1])
            s["camera_fixed"] = True
            if s.get("track"):
                s["moving"] = False
                s["flags"].append("so the mover linked over nights is set aside: its strongest spot is the camera's")
        if tr["ok"]:
            moved += 1
            s["moving"] = True
            known = tr.get("skybot")
            if known and not any(known["name"] == k.get("name") for k in s.get("known") or []):
                s.setdefault("known", []).append({"catalogue": "SkyBoT (MPC orbits), along its path", "name": known["name"],
                                                  "vmag": known.get("vmag"), "sep_arcsec": known["sep_arcsec"]})
                s["identified"] = True
            if not known and not tr.get("skybot_failed"):
                s["flags"].append(f"moves {tr['rate_arcsec_min']}\"/min toward PA {tr['pa_deg']:.0f}° over "
                                  f"{tr['span_min']:.0f} min ({tr['points']} frames"
                                  + (", found by shift-and-stack" if tr.get("method") == "shift-and-stack" else "")
                                  + ") and no asteroid list has it there: "
                                  "an asteroid or comet not in the lists; its positions are in the report")
    say(f"motion fitted for {len(want)} finds: {moved} moving")
    return moved
