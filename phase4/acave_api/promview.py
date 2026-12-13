"""The prominence picture, made automatically from each Sun watch prominence recording.

A prominence recording (prom_*.ser) overexposes the disk on purpose (the watch's exposure x prom_factor) so the faint
limb shows. From it:
  1. the sharpest third of the frames (at least 10), scored one at a time (the file is memory-mapped: a Pi with 2 GB
     never holds the whole recording as floats);
  2. each aligned on the disk's centre (sub-pixel shift) and averaged;
  3. the scattered glow around the limb (smooth in radius) is measured as a low percentile around each radius and
     subtracted, so what sticks out of it -- the prominences -- remains; that is lifted with an asinh curve.
Outputs, beside the recording: <stem>_prom.tif (16 bit) and <stem>_prom.png (8 bit quick look). The disk stays as
recorded (overexposed, white); nothing is drawn on the picture.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .sunreport import luminance, read_ser, sharpness

KEEP_SHARE = 1 / 3
KEEP_MIN = 10
GLOW_PERCENTILE = 30        # prominences cover a small part of each circle around the Sun: the rest is the glow
SOFT = 0.15                 # asinh softness of the lift (of the brightest prominence light)
EDGE_PX = 6.0               # the limb's soft blend from the disk into the lifted ring


def _disk(img: np.ndarray) -> tuple[float, float, float] | None:
    """(cy, cx, r) of the disk: the biggest piece brighter than half its bright end, holes filled."""
    from scipy import ndimage as nd  # noqa: PLC0415
    a = np.asarray(img, np.float32)
    disk = nd.binary_fill_holes(a > 0.5 * np.percentile(a, 99.5))
    lab, k = nd.label(disk)
    if k == 0:
        return None
    disk = lab == (np.argmax(nd.sum(disk, lab, range(1, k + 1))) + 1)
    ys, xs = np.nonzero(disk)
    if xs.size < 500:
        return None
    return float(ys.mean()), float(xs.mean()), float(np.sqrt(xs.size / np.pi))


def stack(ser: Path) -> tuple[np.ndarray, tuple[float, float, float], int, int]:
    """The sharpest frames aligned on the disk and averaged: (stack, (cy, cx, r), used, frames)."""
    from scipy import ndimage as nd  # noqa: PLC0415
    data, color, _depth, _t0 = read_ser(ser)
    n = int(data.shape[0])
    if n == 0:
        raise ValueError(f"{ser.name}: no frames")
    scores = [sharpness(luminance(data[i], color)) for i in range(n)]
    keep = sorted(range(n), key=lambda i: scores[i], reverse=True)[: max(KEEP_MIN, int(n * KEEP_SHARE))]
    ref = _disk(luminance(data[keep[0]], color))
    if ref is None:
        raise ValueError(f"{ser.name}: no Sun in its sharpest frame")
    acc, used = None, 0
    for i in keep:
        f = luminance(data[i], color)
        c = _disk(f)
        if c is None or abs(c[2] - ref[2]) > 0.05 * ref[2]:   # cloud, or the disk cut by the frame's edge
            continue
        f = nd.shift(f, (ref[0] - c[0], ref[1] - c[1]), order=1, mode="nearest")
        acc = f if acc is None else acc + f
        used += 1
    if not used:
        raise ValueError(f"{ser.name}: no usable frame")
    return acc / used, ref, used, n


def lift(st: np.ndarray, centre: tuple[float, float, float]) -> np.ndarray:
    """0-1 picture: the disk white, the limb's glow taken away, the prominences lifted."""
    from scipy import ndimage as nd  # noqa: PLC0415
    cy, cx, r = centre
    yy, xx = np.indices(st.shape)
    rho = np.hypot(yy - cy, xx - cx)
    out_sky = rho > 1.25 * r
    sky = float(np.median(st[out_sky])) if out_sky.any() else float(np.percentile(st, 1))
    disk_level = float(np.median(st[rho < 0.8 * r]))
    lim = np.clip((st - sky) / max(disk_level - sky, 1e-6), 0, None)
    rb = np.round(rho).astype(int)
    prof = np.zeros(rb.max() + 1, np.float32)
    for k in range(max(0, int(r) - 2), rb.max() + 1):
        v = lim[rb == k]
        if v.size:
            prof[k] = np.percentile(v, GLOW_PERCENTILE)
    prof = nd.uniform_filter1d(prof, 3)
    glow = np.interp(rho, np.arange(prof.size, dtype=np.float32), prof)   # smooth in radius: no ring steps
    resid = np.clip(lim - glow, 0, None)
    ring = (rho > r + 2) & (rho < 1.3 * r)
    top = float(np.percentile(resid[ring], 99.9)) if ring.any() else 0.0
    top = top if top > 0 else 1.0
    lifted = np.arcsinh(resid / top / SOFT) / np.arcsinh(1.0 / SOFT)
    # the limb: a smoothstep over
    # EDGE_PX, measured on the disk's sub-pixel radius, so the disk's rim never shows pixel steps
    t = np.clip((rho - (r - EDGE_PX / 2)) / EDGE_PX, 0, 1)
    edge = t * t * (3 - 2 * t)
    # the lifted ring fades in over the first EDGE_PX / 2 outside the limb: inside, "lifted" is the disk's own
    # (cut) edge, and its drop to the sky would show as a cliff through the blend
    fade = np.clip((rho - r) / (EDGE_PX / 2), 0, 1)
    return np.clip((1 - edge) + edge * fade * np.clip(lifted, 0, 1) * 0.95, 0, 1)


def make(ser: Path) -> dict:
    """Write <stem>_prom.tif and _prom.png beside ``ser``; returns {"tif", "png", "used", "frames", "radius_px"}."""
    from PIL import Image  # noqa: PLC0415
    ser = Path(ser)
    st, c, used, n = stack(ser)
    pic = lift(st, c)
    stem = ser.with_suffix("")
    tif, png = Path(f"{stem}_prom.tif"), Path(f"{stem}_prom.png")
    Image.fromarray((pic * 65535 + 0.5).astype(np.uint16)).save(tif)
    Image.fromarray((pic * 255 + 0.5).astype(np.uint8)).save(png)
    return {"tif": str(tif), "png": str(png), "used": used, "frames": n, "radius_px": round(c[2], 1)}
