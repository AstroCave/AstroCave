"""The part of the sky every frame covers.

Multi-night transient stacks of NGC 1023 and M 31 had visible straight lines across them: one night's frames were
taken with the camera turned 56 deg from another night's (CAMANGLE -94.3 against -149.9), so after registration
each night covers a differently turned rectangle. Where only one night's
frames reach, the sky changes along a straight line (each night's own vignetting and gradient, no flats). The
finished picture is cropped to the largest upright rectangle that EVERY registered frame covers, so every pixel in
it is stacked from all the frames.

A registered frame is 0 where it has no data (StarAlignment). The masks are read at 1/STEP scale, intersected, and
the largest all-covered rectangle is found row by row (the largest rectangle in a histogram).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

STEP = 8          # masks read at 1/8 scale: a 6248 px frame is 781 cells, plenty for a crop
INSET = 0.004     # a hair inside the edge (registration interpolation softens it)
MIN_GAIN = 0.01   # only crop when the default trim (3 % x 4 %) would still keep an uncovered strip


def largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """(top, left, bottom, right), exclusive ends, of the largest all-True axis-aligned rectangle; None if none."""
    h, w = mask.shape
    heights = np.zeros(w, dtype=np.int32)
    best, out = 0, None
    for r in range(h):
        heights = np.where(mask[r], heights + 1, 0)
        stack: list[int] = []
        for c in range(w + 1):
            cur = heights[c] if c < w else 0
            while stack and heights[stack[-1]] >= cur:
                top = heights[stack.pop()]
                left = stack[-1] + 1 if stack else 0
                area = top * (c - left)
                if top and area > best:
                    best, out = area, (r - top + 1, left, r + 1, c)
            stack.append(c)
    return out


def covered_mask(frames: list[np.ndarray]) -> np.ndarray:
    """True where every frame has data (any channel above 0). Each frame: (channels, h, w) or (h, w)."""
    cov = None
    for a in frames:
        m = (a.max(axis=0) if a.ndim == 3 else a) > 0
        cov = m if cov is None else (cov & m)
    return cov


def crop_rect(mask: np.ndarray) -> dict | None:
    """The crop as fractions of the image ({cx, cy, w, h}, as DynamicCrop takes them), or None when the frames all
    cover the default trim anyway."""
    box = largest_rectangle(mask)
    if box is None:
        return None
    h, w = mask.shape
    t, l, b, r = box
    fw, fh = (r - l) / w - 2 * INSET, (b - t) / h - 2 * INSET
    if fw >= 0.97 - MIN_GAIN and fh >= 0.96 - MIN_GAIN:
        return None
    return {"cx": round((l + r) / 2 / w, 5), "cy": round((t + b) / 2 / h, 5), "w": round(fw, 5), "h": round(fh, 5)}


def from_registered(reg_dir: Path, read) -> tuple[dict | None, int]:
    """(crop, frames looked at) from the registered frames in ``reg_dir`` (*_r.xisf); ``read`` gives an array."""
    files = sorted(Path(reg_dir).glob("*_r.xisf"))
    masks = []
    for p in files:
        a = read(str(p))   # a memory map: only every STEP-th row and column is read
        masks.append(np.asarray(a[..., ::STEP, ::STEP] if a.ndim == 3 else a[::STEP, ::STEP]))
    if not masks:
        return None, 0
    return crop_rect(covered_mask(masks)), len(masks)
