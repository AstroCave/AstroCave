"""Is a find in the single frames, or only in the stack?

Example, M 106 F4 and F6: 6-8 sigma in a night's stack, yet under 3 sigma in every one of its
frames: a run of small upward wobbles of the noise adding up, not a star. A real star of that light would show at
about stack-sigma / sqrt(frames) in each frame, in most of them; noise shows in few and at random. For each find
worth a look: every frame of its nights matched to the reference, the spot measured in it, and on the same camera
pixel in other nights' frames (a warm pixel stays on its pixel, the sky moves with the drift and the dithers).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import align

MAX_SOURCES = 10
MAX_FRAMES = 40
SEEN = 3.0          # a frame "shows" the spot at this many sigma
CAMERA_SKY_PX = 5.0 # the same camera pixel counts for the warm-pixel test only where it looks this far from the spot


def _flux(img: np.ndarray, x: float, y: float, r: float = 3.0) -> tuple[float, float] | None:
    """(light in a radius-r circle less the ring's median, that circle's noise from the ring), or None."""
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
    return float((ap - bg).sum()), float(sd * np.sqrt(ap.size))


def _scale(lum: np.ndarray, inv: np.ndarray, ref: np.ndarray, ref_stars: np.ndarray) -> float | None:
    """frame light / reference light for steady stars (the frame's transparency, exposure and star size together)."""
    rs = []
    for x, y in np.asarray(ref_stars)[:300, :2]:
        a, b = _flux(ref, x, y), _flux(lum, *align.apply(inv, (x, y)))
        if a and b and a[0] > 20 * a[1] and b[0] > 0:
            rs.append(b[0] / a[0])
        if len(rs) >= 60:
            break
    return float(np.median(rs)) if len(rs) >= 10 else None


def check(sources: list[dict], nights: dict, ref: np.ndarray, ref_stars: np.ndarray, say=print) -> None:
    """Adds "frames_check" to each source looked at: {"by_night": {night: [sigma of the change, ...]}, "best", "seen",
    "of", "expected_each", "camera_pixel": [the same on other nights' frames, same camera pixel, other sky],
    "warm_pixel", "verdict"}. The change in each frame is its light at the spot less the reference's, scaled by
    that frame's steady stars. ``nights``: {night: [frame paths]}; ``ref``: the reference stack."""
    want = [s for s in sources if s.get("rank", 9) <= 2 and not s.get("moving")][:MAX_SOURCES]
    if not want:
        return
    ref = np.nan_to_num(ref)
    used = sorted({q["night"] for s in want for q in s["spots"]})
    others = [n for n in sorted(nights) if n not in used]
    used += others[:2]   # other nights' frames: the warm-pixel test
    M = {}   # (night, frame) -> (frame image, frame->reference, reference->frame, scale)
    for n in used:
        for f in list(nights.get(n, []))[:MAX_FRAMES]:
            try:
                lum = align.luminance(Path(f))
                T = align.match(align.stars(lum), ref_stars)
            except Exception:  # noqa: BLE001
                continue
            if T is None:
                continue
            inv = np.linalg.inv(np.vstack([T, [0, 0, 1]]))[:2]
            k = _scale(lum, inv, ref, ref_stars)
            if k is not None:
                M[(n, str(f))] = (lum, T, inv, k)

    def change(lum, inv, k, x, y, at=None):
        """sigma of (frame light at the camera place of sky (x, y), or at camera pixel ``at``) less k x reference."""
        fx, fy = at if at is not None else align.apply(inv, (x, y))
        a, b = _flux(lum, fx, fy), _flux(ref, x, y)
        if a is None or b is None:
            return None
        return (a[0] - k * b[0]) / a[1]

    for s in want:
        by: dict = {}
        cam = []
        for q in s["spots"]:
            n = q["night"]
            pix = []
            for (nn, f), (lum, T, inv, k) in M.items():
                if nn != n:
                    continue
                v = change(lum, inv, k, q["x"], q["y"])
                if v is not None:
                    by.setdefault(n, []).append(round(v, 1))
                    pix.append(align.apply(inv, (q["x"], q["y"])))
            if pix:
                px = np.mean(pix, axis=0)
                for (nn, f), (lum, T, inv, k) in M.items():
                    if nn == n:
                        continue
                    # M 106: with little drift the same camera pixel sees the same sky on other nights,
                    # so only frames where it looks at other sky count; there it is compared with the reference's
                    # light at that other sky
                    sx, sy = align.apply(T, px)
                    if np.hypot(sx - q["x"], sy - q["y"]) < CAMERA_SKY_PX:
                        continue
                    v = change(lum, inv, k, sx, sy, at=px)
                    if v is not None:
                        cam.append(round(v, 1))
        # M 77: a spot fainter or gone is "seen" in a frame when that frame is DOWN on the reference
        if any(q.get("kind") == "fainter / gone" for q in s["spots"]):
            by = {n_: [-v for v in vs] for n_, vs in by.items()}
            cam = [-v for v in cam]
        allv = [v for vs in by.values() for v in vs]
        if not allv:
            continue
        stack_sigma = max(q["sigma"] for q in s["spots"])
        nfr = max(len(v) for v in by.values())
        expected = round(stack_sigma / np.sqrt(max(nfr, 1)), 1)
        seen = sum(v >= SEEN for v in allv)
        hot = len(cam) >= 3 and sum(v >= SEEN for v in cam) >= max(2, len(cam) // 3)
        if hot:
            verdict = "the same camera pixel is bright on other nights too: a warm pixel, not the sky"
        elif seen == 0:
            verdict = (f"not in any single frame (best {max(allv):.1f} sigma; a real star this bright would show "
                       f"about {expected:.1f} sigma in each): most likely the noise adding up in the stack")
        elif seen >= max(2, len(allv) // 2):
            verdict = (f"in {seen} of {len(allv)} single frames (best {max(allv):.1f} sigma): there in the frames, not only the stack"
                       + ("; it is a light in the reference night that is not there now" if any(q.get("kind") == "fainter / gone" for q in s["spots"]) else ""))
        else:
            verdict = f"in {seen} of {len(allv)} single frames only (best {max(allv):.1f} sigma): weak; a fuller night would tell"
        s["frames_check"] = {"by_night": by, "best": round(max(allv), 1), "seen": seen, "of": len(allv),
                             "expected_each": expected, "camera_pixel": cam[:40], "warm_pixel": hot, "verdict": verdict}
    say(f"frames checked for {sum('frames_check' in s for s in want)} finds")
