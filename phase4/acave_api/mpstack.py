"""Patch-by-patch lucky stack of a whole-disk Sun recording (first used on an H-alpha solar scope).

Seeing blurs different parts of the disk at different moments. A stack of whole frames keeps only frames that
happen to be sharp everywhere and aligns them on one region; on one 800-frame H-alpha recording it could match
only 28 of its 80 best frames. Here each patch of the disk keeps its own sharp moments:

1. every frame is graded by fine detail on the disk (read one at a time from the memory-mapped SER: the Pis have
   1.8-8 GB) and the best ``keep`` share is kept, as many as fit in ``budget_mb``;
2. the kept frames are aligned on the whole disk (phase correlation against the best one);
3. the disk is cut into overlapping tiles; in each, the kept frames are graded again on that patch, the best
   ``tile_keep`` share aligned to the reference patch to a fraction of a pixel and averaged;
4. the tiles are blended back with smooth windows (no seams).

The result is linear (not sharpened, not turned): solarsharp.py sharpens, turns north up and writes the files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import sunreport

TILE = 64
TILE_KEEP = 0.5
KEEP = 0.1
BUDGET_MB = 150.0
LIMB_SHARE = 0.9   # a tile with less of the disk than this (and some) is on the limb


def _phase_shift(ref: np.ndarray, img: np.ndarray) -> tuple[float, float]:
    """(dy, dx) that moves ``img`` onto ``ref``, to ~0.1 px (phase correlation, parabolic peak)."""
    w = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1])).astype(np.float32)
    a = np.fft.rfft2((ref - ref.mean()) * w)
    b = np.fft.rfft2((img - img.mean()) * w)
    r = a * np.conj(b)
    r /= np.abs(r) + 1e-12
    c = np.fft.irfft2(r, s=ref.shape)
    py, px = np.unravel_index(int(np.argmax(c)), c.shape)
    out = []
    for p, n, axis in ((py, c.shape[0], 0), (px, c.shape[1], 1)):
        v = []
        for d in (-1, 0, 1):
            idx = [py, px]
            idx[axis] = (p + d) % n
            v.append(float(c[idx[0], idx[1]]))
        den = v[0] - 2 * v[1] + v[2]
        q = p + (0.5 * (v[0] - v[2]) / den if den != 0 else 0.0)
        out.append(q - n if q > n / 2 else q)
    return out[0], out[1]


def _sharpness(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    from scipy.ndimage import gaussian_filter, laplace  # noqa: PLC0415
    lap = laplace(gaussian_filter(img, 1.0))
    return float((lap[mask] if mask is not None else lap).var())


def _half_diff(frames) -> np.ndarray:
    """The stack's own noise, measured: the mean of the even frames minus the mean of the
    odd ones, scaled so its spread is that of the mean of all of them (what the stack is). Steady detail cancels; the
    frames' noise (and anything that changed between frames) is left."""
    a, b = frames[0::2], frames[1::2]
    na, nb = len(a), len(b)
    if not na or not nb:
        return np.zeros_like(np.asarray(frames[0], np.float32))
    return (np.mean(a, axis=0) - np.mean(b, axis=0)) * float(np.sqrt(na * nb) / (na + nb))


def stack(ser: Path, keep: float = KEEP, tile: int = TILE, tile_keep: float = TILE_KEEP,
          budget_mb: float = BUDGET_MB, with_noise: bool = False):
    """(the stacked disk, float32 linear; frames used per patch; frames in the recording). With ``with_noise`` a fourth:
    the stack's noise image (``_half_diff``, same units), from which the sharpening sets its strength (43.8)."""
    from scipy.ndimage import gaussian_filter, shift as nd_shift  # noqa: PLC0415
    data, color, _depth, _t0 = sunreport.read_ser(ser)
    n = data.shape[0]
    first = sunreport.luminance(data[0], color)
    h, w = first.shape
    disk = first > 0.5 * np.percentile(first, 99.5)   # for grading only; the tiles use the reference's own disk
    inner = gaussian_filter(disk.astype(np.float32), 8) > 0.99
    if inner.sum() < 100:
        inner = disk
    grades = np.empty(n, np.float32)
    for i in range(n):   # one frame at a time: the recording stays on disk
        grades[i] = _sharpness(sunreport.luminance(data[i], color), inner)
    per_frame_mb = h * w * 2 / 1e6   # kept as uint16
    k = int(max(10, min(n * keep, budget_mb / per_frame_mb)))
    k = min(k, n)
    best = np.argsort(grades)[::-1][:k]
    ref = sunreport.luminance(data[best[0]], color)
    top = float(np.percentile(ref, 99.99)) or 1.0
    scale = 60000.0 / top
    aligned = np.empty((k, h, w), np.uint16)
    frac = np.zeros((k, 2), np.float32)
    for j, i in enumerate(best):
        f = sunreport.luminance(data[i], color)
        dy, dx = _phase_shift(ref, f)
        # one resample, not two: the whole-disk move here in whole pixels (exact), its
        # fraction kept and taken up by the patch's own sub-pixel shift below (was bilinear here + cubic there)
        iy, ix = round(dy), round(dx)
        frac[j] = (dy - iy, dx - ix)
        aligned[j] = np.clip(nd_shift(f, (iy, ix), order=0, mode="nearest") * scale, 0, 65535).astype(np.uint16)
    ref = aligned[: max(5, k // 10)].astype(np.float32).mean(axis=0)   # a cleaner reference: the best few
    disk = ref > 0.5 * np.percentile(ref, 99.5)   # the disk where the tiles are (frame 0 may sit elsewhere)
    T, S = tile, tile // 2
    acc = np.zeros((h, w), np.float32)
    nacc = np.zeros((h, w), np.float32) if with_noise else None
    wsum = np.zeros((h, w), np.float32)
    win = np.outer(np.hanning(T), np.hanning(T)).astype(np.float32)
    tk = max(3, int(k * tile_keep))
    for y in range(0, h - T + 1, S):
        for x in range(0, w - T + 1, S):
            tiles = aligned[:, y:y + T, x:x + T].astype(np.float32)
            share = disk[y:y + T, x:x + T].mean()
            if share < 0.05:
                patch = tiles.mean(axis=0)   # the sky: just averaged
                used_frames = tiles
            elif share < LIMB_SHARE:
                # a patch on the limb takes only the whole-disk shift: its own shift
                # locks onto the bright edge and makes the limb wavy; the edge stays round this way
                g = np.array([_sharpness(t) for t in tiles])
                sel = np.argsort(g)[::-1][:tk]
                used_frames = [nd_shift(tiles[i], tuple(frac[i]), order=3, mode="nearest") for i in sel]
                patch = np.mean(used_frames, axis=0)
            else:
                g = np.array([_sharpness(t) for t in tiles])
                sel = np.argsort(g)[::-1][:tk]
                rt = ref[y:y + T, x:x + T]
                outs = []
                for i in sel:
                    dy, dx = _phase_shift(rt, tiles[i])
                    if abs(dy) > T / 4 or abs(dx) > T / 4:
                        continue   # a featureless patch matched badly: that frame left out here
                    outs.append(nd_shift(tiles[i], (dy, dx), order=3, mode="nearest"))
                used_frames = outs if outs else tiles[sel]
                patch = np.mean(used_frames, axis=0)
            acc[y:y + T, x:x + T] += patch * win
            if nacc is not None:
                nacc[y:y + T, x:x + T] += _half_diff(used_frames) * win
            wsum[y:y + T, x:x + T] += win
    out = np.where(wsum > 1e-6, acc / np.maximum(wsum, 1e-6), ref) / scale
    if nacc is not None:
        noise = np.where(wsum > 1e-6, nacc / np.maximum(wsum, 1e-6), 0.0) / scale
        return out.astype(np.float32), tk, n, noise.astype(np.float32)
    return out.astype(np.float32), tk, n


def halpha_finish(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """An H-alpha disk for looking at: the large-scale gradient (the etalon's sweet spot, limb
    darkening) flattened, gently sharpened, stretched; the faint light beyond the limb stretched on its own
    (prominences). Returns (grey 0-1, orange RGB 0-1). Imaging only: nothing is drawn on it."""
    from scipy.ndimage import gaussian_filter  # noqa: PLC0415
    a = np.asarray(img, np.float64)
    a = a / max(float(a.max()), 1e-9)
    disk = a > 0.5 * np.percentile(a, 99.5)
    ys, xs = np.nonzero(disk)
    if len(xs) < 100:
        return a, np.stack([a, a, a], -1)
    cy, cx, r0 = ys.mean(), xs.mean(), np.sqrt(disk.sum() / np.pi)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    r = np.hypot(yy - cy, xx - cx)
    big = gaussian_filter(np.where(disk, a, 0), 40) / np.maximum(gaussian_filter(disk.astype(float), 40), 1e-3)
    flat = np.where(disk, a / np.maximum(big, 1e-4), 0)
    sharp = flat + 1.5 * (flat - gaussian_filter(flat, 1.2)) + 0.6 * (flat - gaussian_filter(flat, 4))
    on = r < r0 * 0.985
    v = sharp[on]
    lo, hi = np.percentile(v, 0.3), np.percentile(v, 99.7)
    out = np.clip((sharp - lo) / max(hi - lo, 1e-9), 0, 1)
    off = ~on
    o = a[off]
    olo, ohi = np.percentile(o, 60), np.percentile(o, 99.95)
    out[off] = np.clip((a[off] - olo) / max(ohi - olo, 1e-9), 0, 1) ** 0.7 * 0.85
    return out, np.stack([out, out ** 1.6, out ** 4.0], -1)
