"""Blind search for moving objects, known or not (track-stacking finds only the known ones).

Synthetic tracking: the stars are taken out of every frame (each aligned frame minus the night's star-still median),
then the frames are shifted and added for every motion on a grid (speed and direction) and anything that adds up
into a point at some motion is a mover. Faint: the gain of all the frames together (like track-stacking), without
knowing an orbit. Checked:
  - each pixel measured against its own noise through the night, single-frame spikes clipped;
  - seen in both halves of the night on its own, about equally (a cosmic ray or a glint is in one frame only);
  - really moving (at least 3 binned px over the night), and away from the frame's border;
  - not at a bright star (its residual is masked);
  - star-shaped in the stack along its motion;
  - against the MPCORB copy: a known asteroid ("recovered blind": the proof the method works) or UNKNOWN.
At half resolution (2x2) to keep it to minutes on the processing computer's cores. Frames read-only.

    python -m acave_transients.blindmove --target "M 33" --night YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BIN = 2
MAX_RATE = 1.2         # arcsec / minute (main belt and beyond; NEOs go faster: a later wider grid)
Z_DETECT = 7.0         # in the stack along the motion, over the trial-corrected noise
Z_HALF = 3.5           # each half of the night on its own
MATCH_ARCSEC = 30.0
CLIP = 3.0             # a single frame counts at most this many of its pixel's sigma (a speck cannot carry a sum)
MIN_POSITIVE = 0.70    # a real mover is above the background in most frames; chance alignments of specks are not
EDGE_PX = 12           # binned px kept clear of the (shifted) border
HALF_RATIO = 0.2       # the weaker half at least a fifth of the stronger (a star's mask or haze can dim one half)
CAMERA_RATIO = 0.3     # a "mover" whose track wanders on the CAMERA less than this share of its sky motion is a hot
                       # pixel or dust riding the mount's drift, not the sky
PSF_SIGMA = 0.7        # binned px: the matched filter (a star at 8.9"/px)
STILL_RATIO = 0.5      # a mover is at least twice as strong along its motion as standing still
MERGE_PX = 20          # binned px: candidates closer than this are one object
CONFIRM_SN = 5.0       # the full-resolution track stack must show a point this strong at the centre
CONFIRM_HALF_SN = 3.0  # and in each half of the night on its own
MIN_MOVE_PX = 3.0      # binned px over the night: anything slower is not a mover


def _bin(a: np.ndarray, b: int = BIN) -> np.ndarray:
    h, w = a.shape[-2] // b * b, a.shape[-1] // b * b
    a = a[..., :h, :w]
    return a.reshape(*a.shape[:-2], h // b, b, w // b, b).mean(axis=(-3, -1))


_G: dict = {}


def _init(D, t):
    _G["D"], _G["t"] = D, t


def _shift_add(args):
    """The mean of the frames shifted by (vx, vy) px/min (integer shifts at this resolution), for a list of motions:
    [(vx, vy, best z-map peak list)] as (max z image chunk)."""
    vs, sig = args
    D, t = _G["D"], _G["t"]
    n, h, w = D.shape
    best = np.full((h, w), -np.inf, np.float32)
    arg = np.zeros((h, w), np.int32)
    for k, (vx, vy) in enumerate(vs):
        acc = np.zeros((h, w), np.float32)
        for i in range(n):
            dx, dy = int(round(-vx * t[i])), int(round(-vy * t[i]))
            acc += np.roll(D[i], (dy, dx), axis=(0, 1))
        z = acc / (sig * math.sqrt(n))
        m = z > best
        best[m] = z[m]
        arg[m] = k
    return best, arg


def search(A: np.ndarray, t_min: np.ndarray, scale_arcsec: float, workers: int = 10, say=print,
           debug: dict | None = None) -> list[dict]:
    """A: aligned frames (n, h, w) at full resolution; t_min: minutes from the middle. Candidates at full-res pixels."""
    from scipy import ndimage
    static = np.median(A, axis=0)
    # matched filter: each frame blurred to a star's shape gathers a point's light and averages the noise down
    D = ndimage.gaussian_filter(_bin(A - static[None]), (0, PSF_SIGMA, PSF_SIGMA))
    sb = _bin(static)
    sb_med = float(np.median(sb))
    star = sb > sb_med + 5 * 1.4826 * float(np.median(np.abs(sb - sb_med)))   # stars (and a galaxy's core): masked
    star = ndimage.binary_dilation(star, iterations=3)
    px = scale_arcsec * BIN
    span = float(t_min.max() - t_min.min()) or 1.0
    step = 1.0 / span                                     # px/min: the ends of the night within one pixel
    vmax = MAX_RATE / px
    # every pixel over its OWN noise through the night (a galaxy's core, a star's halo are noisier), and a single
    # frame's spike (a satellite, a cosmic ray) clipped, so one frame cannot make a "mover" on its own
    tsig = 1.4826 * np.median(np.abs(D - np.median(D, axis=0)), axis=0)
    floor = float(np.median(tsig[~star]))
    D = np.clip(D / np.maximum(tsig, floor)[None], -CLIP, CLIP)
    D[:, star] = 0.0
    edge = int(math.ceil(vmax * span / 2)) + EDGE_PX      # shifted frames wrap round: the border is never searched
    border = np.ones(D.shape[1:], bool)
    border[edge:-edge, edge:-edge] = False
    D[:, border] = 0.0
    grid = np.arange(-vmax, vmax + step / 2, step)
    vs = [(vx, vy) for vx in grid for vy in grid]
    sig = 1.0                                             # D is in units of each pixel's own noise now
    say(f"{len(vs)} motions up to {MAX_RATE}\"/min over {span:.0f} min, {D.shape[0]} frames at {px:.1f}\"/px")
    chunks = [vs[k::workers] for k in range(workers)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(D.astype(np.float32), t_min)) as ex:
        parts = list(ex.map(_shift_add, [(c, sig) for c in chunks]))
    best = np.full(D.shape[1:], -np.inf, np.float32)
    which = np.zeros(D.shape[1:], np.int64)
    for k, (b, a) in enumerate(parts):
        m = b > best
        best[m] = b[m]
        which[m] = np.array([vs.index(chunks[k][j]) for j in range(len(chunks[k]))])[a[m]] if m.any() else 0
    best[star | border] = 0
    if debug is not None:
        debug.update(best=best, which=which, vs=vs, D=D, star=star, border=border)
    peaks = (best == ndimage.maximum_filter(best, 9)) & (best > Z_DETECT)
    out = []
    half = t_min < np.median(t_min)
    for y, x in zip(*np.nonzero(peaks)):
        vx, vy = vs[int(which[y, x])]
        zs = []
        for part in (half, ~half):
            acc = np.zeros(D.shape[1:], np.float32)
            for i in np.nonzero(part)[0]:
                acc += np.roll(D[i], (int(round(-vy * t_min[i])), int(round(-vx * t_min[i]))), axis=(0, 1))
            zs.append(float(acc[y, x] / (sig * math.sqrt(part.sum()))))
        if min(zs) < Z_HALF or min(zs) < HALF_RATIO * max(zs):
            continue                                       # a rock is about as bright in both halves
        if math.hypot(vx, vy) * span < MIN_MOVE_PX:
            continue                                       # not moving: a star's or galaxy's residual
        h_, w_ = D.shape[1:]
        along = np.array([D[i, (y + int(round(vy * t_min[i]))) % h_, (x + int(round(vx * t_min[i]))) % w_]
                          for i in range(len(t_min))])
        pos = float((along > 0).mean())
        if pos < MIN_POSITIVE:
            continue                                       # carried by a few frames' specks, not a steady point
        still = float(D[:, y, x].sum() / math.sqrt(len(t_min)))
        if still > STILL_RATIO * float(best[y, x]):
            continue                                       # about as strong standing still: a fixed residual
        out.append({"x": float(x * BIN + BIN / 2), "y": float(y * BIN + BIN / 2), "z": round(float(best[y, x]), 1),
                    "z_halves": [round(v, 1) for v in zs], "frames_above": round(pos, 2),
                    "rate_arcsec_min": round(math.hypot(vx, vy) * px, 3),
                    "pa_deg": round((math.degrees(math.atan2(vx, -vy)) + 360) % 360, 1),
                    "v_px_min": [vx * BIN, vy * BIN]})
    # one object found at several nearby motions: keep its strongest
    out.sort(key=lambda c: -c["z"])
    kept: list[dict] = []
    for c in out:
        if all(math.hypot(c["x"] - k["x"], c["y"] - k["y"]) > MERGE_PX * BIN for k in kept):
            kept.append(c)
    say(f"{len(kept)} movers above {Z_DETECT} sigma, seen in both halves of the night ({len(out) - len(kept)} repeats merged)")
    return kept


def sensor_spread(Ms: list, t_min: np.ndarray, x: float, y: float, v_px_min) -> float:
    """How much a candidate's track moves ON THE CAMERA, as a share of how much it moves on the sky (each frame's
    place on the sky taken back through that frame's alignment), on each side of a meridian flip, the smaller side
    kept: ~1 for a real mover, ~0 for a mark fixed on the sensor (hot pixel, dust) riding the mount's drift."""
    import cv2
    pts, side = [], []
    for M, t in zip(Ms, t_min):
        M = np.asarray(M, np.float64)
        Mi = cv2.invertAffineTransform(M)
        sx, sy = x + v_px_min[0] * t, y + v_px_min[1] * t
        pts.append(Mi @ np.array([sx, sy, 1.0]))
        side.append(int(round(math.degrees(math.atan2(M[1, 0], M[0, 0])) / 90.0)) % 4)   # a meridian flip turns it 180
    pts, side = np.array(pts), np.array(side)
    tt = np.asarray(t_min, float)
    speed = math.hypot(*v_px_min)
    ratio = None
    for s_ in set(side.tolist()):                        # on each side of a meridian flip separately
        k = side == s_
        span = float(tt[k].max() - tt[k].min()) if k.sum() >= 3 else 0.0
        if span < 20 or speed * span < 3:
            continue
        q = pts[k]
        wander = float(np.max(np.hypot(*(q - q.mean(axis=0)).T))) * 2
        r = wander / (speed * span)                      # ~1 for a mover on the sky, ~0 for a mark on the camera
        ratio = r if ratio is None else min(ratio, r)
    return round(ratio, 2) if ratio is not None else 1.0


def confirm(A: np.ndarray, still: np.ndarray, t_min: np.ndarray, c: dict, half: int = 30) -> dict:
    """The candidate checked at full resolution, as track-stacking does: every frame less the star-still median,
    shifted along the candidate's motion, clipped mean; then the S/N of a point at the centre (within 3 px), and in
    each half of the night. A chain of hot-pixel specks has no point there; a real rock does."""
    from scipy import ndimage
    from .trackstack import _measure, SEEK
    vx, vy = c["v_px_min"]
    cuts = []
    for i, t in enumerate(t_min):
        xs, ys = c["x"] + vx * t, c["y"] + vy * t
        ix, iy = int(round(xs)), int(round(ys))
        p = (A[i] - still)[iy - half - 1:iy + half + 2, ix - half - 1:ix + half + 2]
        cuts.append(ndimage.shift(p, (iy - ys, ix - xs), order=1)[1:-1, 1:-1] if p.shape == (2 * half + 3,) * 2 else None)
    ok = [k for k, x in enumerate(cuts) if x is not None]
    if len(ok) < 6:
        return {"sn": 0.0, "sn_halves": [0.0, 0.0]}
    C = np.stack([cuts[k] for k in ok])

    def stack(S):
        med = np.median(S, 0)
        sd = 1.4826 * np.median(np.abs(S - med), 0) + 1e-6
        keep = np.abs(S - med) <= 3 * sd
        return np.where(keep, S, 0).sum(0) / np.maximum(keep.sum(0), 1)

    def sn(img):
        sm_ = ndimage.gaussian_filter(img, 1.0)
        win = sm_[half - SEEK:half + SEEK + 1, half - SEEK:half + SEEK + 1]
        jy, jx = np.unravel_index(int(np.argmax(win)), win.shape)
        return _measure(np.pad(img, half, mode="reflect"), half + jx - SEEK + half, half + jy - SEEK + half)[1]

    n2 = len(C) // 2
    T = stack(C)
    from .trackstack import _png
    return {"sn": round(float(sn(T)), 1), "sn_halves": [round(float(sn(stack(C[:n2]))), 1),
                                                        round(float(sn(stack(C[n2:]))), 1)],
            "_cut": _png(T[half - 25:half + 26, half - 25:half + 26])}


def run(target: str, night: str, work: Path, folders: list[Path], say=print, cube: Path | None = None) -> dict:
    from astropy.io import fits
    from astropy.wcs import WCS
    from . import align, frames as framesmod, mpcorblocal
    from .trackstack import _mid_jd
    from .whynot import newest_search
    job = newest_search(work, target)
    if job is None:
        raise ValueError(f"no search of {target} on this computer")
    res = json.loads((job / "result.json").read_text())
    ref = res.get("reference")
    w = WCS(fits.getheader(job / "solve" / "ref_solved.fit"))
    scale = float(w.proj_plane_pixel_scales()[0].to_value("arcsec"))
    files = sorted(framesmod.group_nights(framesmod.target_frames(target, folders)).get(night) or [])
    if len(files) < 6:
        raise ValueError(f"{len(files)} frames of {target} on {night}: too few for a blind search")
    cache = work / "cache" / "".join(ch if ch.isalnum() else "_" for ch in target)
    R = np.nan_to_num(np.load(cache / f"{ref}.parts.npz")["full"]).astype(np.float32)
    if cube is not None and cube.exists():                # tests: the aligned night kept from an earlier run
        zc = np.load(cube)
        A, jds, Ms = zc["A"], zc["jd"], list(zc["M"])
    else:
        rs = align.stars(R, 4000)
        aligned, jds, Ms = [], [], []
        for f in files:
            lum = align.luminance(f)
            M = align.match(align.stars(lum, 4000), rs)
            jd = _mid_jd(f)
            if M is not None and jd is not None:
                aligned.append(align.warp(lum, M, R.shape))
                jds.append(jd)
                Ms.append(M)
        A = np.stack(aligned).astype(np.float32)
        del aligned
        jds = np.array(jds)
        if cube is not None:
            np.savez(cube, A=A, jd=jds, M=np.array(Ms), R=R)
    t = (jds - np.median(jds)) * 1440.0
    say(f"{len(jds)} frames aligned")
    found = search(np.nan_to_num(A), t, scale, say=say)
    cands, marks = [], []
    for c in found:
        c["camera_ratio"] = sensor_spread(Ms, t, c["x"], c["y"], c["v_px_min"])
        (marks if c["camera_ratio"] < CAMERA_RATIO else cands).append(c)
    say(f"{len(marks)} of them stay put on the camera (hot pixels, dust): set aside")
    A0 = np.nan_to_num(A)
    still = np.median(A0, axis=0)
    confirmed, unconfirmed = [], []
    for c in cands:
        c["confirm"] = confirm(A0, still, t, c)
        good = c["confirm"]["sn"] >= CONFIRM_SN and min(c["confirm"]["sn_halves"]) >= CONFIRM_HALF_SN
        (confirmed if good else unconfirmed).append(c)
    cands = confirmed
    say(f"{len(cands)} confirmed at full resolution (a point in the track stack, S/N >= {CONFIRM_SN}, and in each half); "
        f"{len(unconfirmed)} were not")
    mid = float(np.median(jds))
    h, wd = R.shape
    sm = align.SkyMap(w, h)
    cra, cdec = sm.to_sky(wd / 2, h / 2)
    known = mpcorblocal.tracks(cra, cdec, math.hypot(wd, h) / 2 * scale / 3600, [mid], 22.0)
    for c in cands:
        ra, dec = sm.to_sky(c["x"], c["y"])
        c["ra"], c["dec"] = round(ra, 6), round(dec, 6)
        # its motion ON THE SKY (for a path follow-up of an unknown): its place 30 min either side of the middle
        vx, vy = c["v_px_min"]
        r1, d1 = sm.to_sky(c["x"] - 30 * vx, c["y"] - 30 * vy)
        r2, d2 = sm.to_sky(c["x"] + 30 * vx, c["y"] + 30 * vy)
        dra = ((r2 - r1 + 180) % 360 - 180) * math.cos(math.radians(dec)) * 3600 / 60
        c["motion"] = {"jd": round(mid, 6), "ra_deg": c["ra"], "dec_deg": c["dec"],
                       "dra_arcsec_min": round(dra, 4), "ddec_arcsec_min": round((d2 - d1) * 3600 / 60, 4)}
        best = None
        for k in known:
            d = math.hypot((k["ra"][0] - ra) * math.cos(math.radians(dec)), k["dec"][0] - dec) * 3600
            if d < MATCH_ARCSEC and (best is None or d < best[1]):
                best = (k, d)
        c["known"] = {"name": best[0]["name"], "number": best[0]["number"], "V": best[0]["vmag"],
                      "arcsec": round(best[1], 1)} if best else None
    known_in = [k for k in known if k["vmag"] <= 19.5]
    return {"target": target, "night": night, "frames": int(len(jds)), "search_job": job.name,
            "arcsec_per_pixel": round(scale, 2), "movers": cands, "camera_marks": marks, "not_confirmed": unconfirmed,
            "known_in_field_to_V19.5": [{"name": k["name"], "V": k["vmag"]} for k in known_in],
            "recovered_blind": sorted({c["known"]["name"] for c in cands if c.get("known")}),
            "unknown": [c for c in cands if not c.get("known")]}


def report(r: dict) -> str:
    """The blind search's page: every confirmed mover with its track stack (as it is, nothing drawn), known or not,
    and a "Follow its path" link (an unknown one followed by its measured motion)."""
    import html
    from .search_report import follow_path_link
    E = html.escape
    rows = []
    for k, c in enumerate(r.get("movers", [])):
        kn = c.get("known")
        name = kn["name"] if kn else f"{r['target']} mover {r['night']} #{k + 1}"
        what = (f'<b>{E(kn["name"])}</b> (known, V {kn["V"]}, {kn["arcsec"]}" from its orbit)' if kn
                else '<b>UNKNOWN</b> (no minor planet within 30" in the MPCORB copy)')
        link = follow_path_link(kn["name"] if kn else name, r["target"], None if kn else c.get("motion"))
        img = f'<img src="{c["confirm"]["_cut"]}" width="150">' if c.get("confirm", {}).get("_cut") else ""
        rows.append(f"<tr><td>{img}</td><td>{what}<br>RA {c['ra']:.5f} Dec {c['dec']:+.5f}<br>{c['rate_arcsec_min']}\"/min, "
                    f"PA {c['pa_deg']} deg<br>track stack S/N {c['confirm']['sn']} (halves {c['confirm']['sn_halves'][0]} / "
                    f"{c['confirm']['sn_halves'][1]})<br>{link}</td></tr>")
    nc = len(r.get("not_confirmed", []))
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Movers {E(r['target'])} {E(r['night'])}</title>
<style>body{{font:15px/1.5 -apple-system,sans-serif;margin:16px;max-width:900px}} td{{padding:6px;border-bottom:1px solid #ddd;vertical-align:top}}</style></head><body>
<h1>Movers: {E(r['target'])}, {E(r['night'])}</h1>
<p>{r['frames']} frames searched for anything moving (every motion up to {MAX_RATE}"/min tried; nothing told where to
look), each find confirmed at full resolution in its own track stack. {len(r.get('movers', []))} mover(s);
recovered blind: {E(', '.join(r.get('recovered_blind') or []) or 'none')}; {len(r.get('unknown', []))} unknown;
{nc} candidate(s) not confirmed, {len(r.get('camera_marks', []))} camera mark(s) set aside.</p>
<table>{''.join(rows) or '<tr><td>No moving object found.</td></tr>'}</table></body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--night", required=True)
    ap.add_argument("--folders", nargs="*", type=Path, default=[])
    a = ap.parse_args(argv)
    work = Path.home() / "ACave-dev" / "transients"
    r = run(a.target, a.night, work, a.folders or [work / "frame-cache"])
    out = work / "blindmove" / f"{a.target.replace(' ', '_')}_{a.night}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "movers"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
