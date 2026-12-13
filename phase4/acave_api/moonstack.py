"""The Moon picture's stack (the Moon button), an approved method.

From a short burst of full-frame 16-bit FITS (30 frames at a few ms; moonshot.py takes them):

1. the Moon is found in the first frame and every frame is cut to it (with a margin), debayered at full resolution
   (bilinear) on a colour sensor;
2. each frame is graded by fine detail on the lit Moon; the best ``keep`` share (70 %) is used, weighted by grade²;
3. every used frame is aligned to a reference: first as a whole (phase correlation), then locally, patch by patch
   (the seeing bends different parts of the Moon different ways): a smooth field of small shifts (OpenCV's dense
   optical flow where the rig has OpenCV, as the tool; otherwise from overlapping tiles), each frame
   warped by it. Two passes: the second aligns to the first pass's cleaner stack;
4. the luminance is sharpened by Richardson-Lucy (a round Gaussian, sigma 1.3 px, 25 rounds), the colour kept, and
   the lit Moon's colour made neutral (no green cast).

It is the method of the original hand-run stacking tool. OpenCV is optional (some rigs have it; the Pis have
numpy and scipy only): without it the local alignment is tile phase correlation (mpstack.py's), a little softer.

Written next to the frames, never over them, never marked:

    <stem>_stack.tif    the stack, 16 bit, not sharpened
    <stem>_sharp.tif    sharpened, 16 bit (the picture)
    <stem>_sharp.png    a quick look (8 bit)

The 16-bit colour TIFF is written here (plain, uncompressed): Pillow cannot write 16-bit colour.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Callable

import numpy as np

from . import fits as fitsio
from .mpstack import _phase_shift
from .preview import BAYER

KEEP = 0.7
SIGMA = 1.3
ROUNDS = 25
TILE = 32          # local alignment without OpenCV: tile size and step (px)
TILE_STEP = 16
FLOW_SMOOTH = 6.0  # OpenCV dense flow: smoothed over this many px (the tool's)
LIT = 0.15         # the Moon: brighter than this share of its brightest part
BUDGET_MB = 700.0  # frames held in memory at once (uint16): the 2 GB Pis


# ------------------------------------------------------------------ reading
def debayer_full(raw: np.ndarray, pattern: str | None) -> np.ndarray:
    """(H, W, 3) float32 at full resolution (bilinear), or (H, W, 1) for a mono sensor. ``raw`` must start on an
    even row and column of the sensor, so the pattern still applies."""
    from scipy.ndimage import convolve  # noqa: PLC0415
    a = np.asarray(raw, np.float32)
    off = BAYER.get(pattern.upper()) if pattern else None
    if off is None:
        return a[..., None]
    h, w = a.shape
    (ry, rx), (g1y, g1x), (g2y, g2x), (by, bx) = off
    out = np.empty((h, w, 3), np.float32)
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4.0
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4.0
    for ch, cells, k in ((0, [(ry, rx)], k_rb), (1, [(g1y, g1x), (g2y, g2x)], k_g), (2, [(by, bx)], k_rb)):
        m = np.zeros((h, w), np.float32)
        for y, x in cells:
            m[y::2, x::2] = 1.0
        out[..., ch] = convolve(a * m, k, mode="mirror")
    return out


def luminance(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=-1) if img.ndim == 3 else img


SKY_STRIDE = 8      # the sky is fitted on every 8th pixel (a smooth surface: plenty, and cheap on a small computer)


def _sky_fit(img: np.ndarray, stride: int = SKY_STRIDE) -> np.ndarray:
    """The sky's 2nd-order surface coefficients, fitted on a thinned copy with the Moon (and stars) clipped out.

    For a crescent at dawn (Sun -4 deg) the twilight sky is bright and sloped, and "brighter than 15 % of the
    brightest part" can take in half the frame: the box, the edge warning, the exposure and the stack's crop all see
    sky. Fitting the sky first and taking it away leaves the Moon alone (the hand pipeline did this)."""
    s = np.asarray(img[::stride, ::stride], np.float32)
    yy, xx = np.mgrid[0:s.shape[0], 0:s.shape[1]].astype(np.float32)
    yy /= max(s.shape[0], 1)
    xx /= max(s.shape[1], 1)
    # every pixel first, then again and again without what stands well off the fit (the Moon and stars above it,
    # treetops below it): a sloped sky stays in (a start from the darker half bent the surface on a steep dawn sky and called the sky the Moon)
    m = np.ones(s.shape, bool)
    c = np.zeros(6, np.float32)
    for _ in range(6):
        if m.sum() < 12:
            break
        A = np.stack([np.ones(m.sum()), xx[m], yy[m], xx[m] ** 2, yy[m] ** 2, xx[m] * yy[m]], 1)
        c, *_ = np.linalg.lstsq(A, s[m], rcond=None)
        r = s - (c[0] + c[1] * xx + c[2] * yy + c[3] * xx ** 2 + c[4] * yy ** 2 + c[5] * xx * yy)
        sd = float(np.median(np.abs(r[m] - np.median(r[m])))) * 1.4826 + 1e-3
        m = np.abs(r - float(np.median(r[m]))) < 2.5 * sd   # below too: trees in the frame (a low Moon at dawn)
    return c


def _sky_eval(c: np.ndarray, shape: tuple[int, int], y0: float = 0, x0: float = 0, full: tuple[int, int] | None = None,
              step: int = 1) -> np.ndarray:
    """The fitted surface over rows y0.. and columns x0.. (in steps), of a frame ``full`` in size."""
    H, W = full or shape
    y = (y0 + np.arange(shape[0], dtype=np.float32) * step)[:, None] / H
    x = (x0 + np.arange(shape[1], dtype=np.float32) * step)[None, :] / W
    return (c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * y * y + c[5] * x * y).astype(np.float32)


def sky_removed(img: np.ndarray, pattern: str | None = None, box: tuple[slice, slice] | None = None) -> np.ndarray:
    """``img`` (or its ``box``) less the sky; a Bayer frame one colour cell at a time (each colour's sky differs)."""
    img = np.asarray(img)   # not copied to float: only the thinned sample and the box are
    sub = np.asarray(img[box] if box is not None else img, np.float32)
    out = np.empty_like(sub)
    by, bx = (box[0].start or 0, box[1].start or 0) if box is not None else (0, 0)
    cells = [(dy, dx) for dy in (0, 1) for dx in (0, 1)] if pattern else [(0, 0)]
    st = 2 if pattern else 1
    for dy, dx in cells:
        oy, ox = (by + dy) % st, (bx + dx) % st   # this cell's place in the whole frame's 2x2 pattern
        whole = img[oy::st, ox::st]
        c = _sky_fit(whole, max(SKY_STRIDE // st, 1))
        part = sub[dy::st, dx::st]
        out[dy::st, dx::st] = part - _sky_eval(c, part.shape, (by + dy - oy) / st, (bx + dx - ox) / st, whole.shape)
    return out


def _lit(lum: np.ndarray, stride: int = 4) -> tuple[np.ndarray, int] | None:
    """The lit Moon on a thinned, sky-removed copy: (mask, stride); None when there is no Moon."""
    s = np.asarray(lum[::stride, ::stride], np.float32)
    flat = s - _sky_eval(_sky_fit(s, 2), s.shape)
    top = float(np.percentile(flat, 99.95))
    low = flat[flat < np.percentile(flat, 60)]   # the sky's own scatter, the Moon left out
    noise = float(np.median(np.abs(low - np.median(low)))) * 1.4826 + 1e-3
    if top <= 10 * noise:
        return None
    lit = flat > LIT * top
    if lit.sum() * stride * stride < 400:
        return None
    return lit, stride


def lit_mask(lum: np.ndarray) -> np.ndarray | None:
    """The lit Moon's pixels at full size (sky removed first); None when there is no Moon."""
    r = _lit(lum)
    if r is None:
        return None
    lit, st = r
    full = np.repeat(np.repeat(lit, st, 0), st, 1)[:lum.shape[0], :lum.shape[1]]
    if full.shape != lum.shape:
        full = np.pad(full, ((0, lum.shape[0] - full.shape[0]), (0, lum.shape[1] - full.shape[1])))
    return full


def find_moon(lum: np.ndarray, margin_share: float = 0.12) -> tuple[slice, slice] | None:
    """The box round the lit Moon (with a margin), on even rows and columns; None when there is no Moon."""
    r = _lit(lum)
    if r is None:
        return None
    lit, st = r
    ys, xs = np.nonzero(lit)
    ys, xs = ys * st, xs * st
    size = max(ys.max() - ys.min(), xs.max() - xs.min()) + st
    m = int(size * margin_share) + 40
    y0, y1 = max(0, ys.min() - m) // 2 * 2, min(lum.shape[0], ys.max() + st + m)
    x0, x1 = max(0, xs.min() - m) // 2 * 2, min(lum.shape[1], xs.max() + st + m)
    return slice(int(y0), int(y1)), slice(int(x0), int(x1))


def touches_edge(lum: np.ndarray) -> bool:
    """The lit Moon runs off the frame (part of it not in the picture)."""
    r = _lit(lum)
    if r is None:
        return False
    lit, _st = r
    return bool(lit[0].any() or lit[-1].any() or lit[:, 0].any() or lit[:, -1].any())


def moon_centre(lum: np.ndarray) -> tuple[float, float] | None:
    """(x, y) of the lit Moon's middle, or None."""
    r = _lit(lum)
    if r is None:
        return None
    lit, st = r
    ys, xs = np.nonzero(lit)
    return float((xs.min() + xs.max()) / 2 * st), float((ys.min() + ys.max()) / 2 * st)


def grade(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Fine detail on the lit Moon, independent of brightness (Laplacian variance over mean²)."""
    from scipy.ndimage import gaussian_filter, laplace  # noqa: PLC0415
    g = gaussian_filter(luminance(img).astype(np.float32), 0.8)
    lap = laplace(g)
    if mask is None:
        mask = g > g.max() * LIT
    if mask.sum() < 50:
        return 0.0
    m = float(g[mask].mean()) + 1e-6
    return float(lap[mask].var()) / (m * m) * 1e4


def focus_grade(img: np.ndarray) -> float:
    """The focus sweep's score: fine detail INSIDE the lit Moon, its bright limb and the terminator left out.

    Do not focus on the bright edge: scored over the whole lit Moon, the sweep chose the position that made the
    limb's glare edge crispest and the craters were soft. Scored over the lit part eroded by ~4 % of the Moon's size
    (40 px on the ASI2600), it peaked cleanly and the craters were sharp."""
    from scipy.ndimage import binary_erosion, gaussian_filter  # noqa: PLC0415
    g = gaussian_filter(luminance(img).astype(np.float32), 0.8)
    lit = g > g.max() * LIT
    if lit.sum() < 50:
        return 0.0
    ys, xs = np.nonzero(lit)
    size = max(int(ys.max() - ys.min()), int(xs.max() - xs.min()), 1)
    inner = binary_erosion(lit, iterations=max(2, min(40, size // 25)))
    return grade(img, inner if inner.sum() >= 50 else lit)


# --------------------------------------------------------------- alignment
def _cv2():
    try:
        import cv2  # noqa: PLC0415
        return cv2 if hasattr(cv2, "DISOpticalFlow_create") else None
    except Exception:  # noqa: BLE001 - not installed: the tiles
        return None


def flow(ref: np.ndarray, lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The local shift field (dy, dx per pixel) that moves ``lum`` onto ``ref``. OpenCV's dense optical flow (DIS)
    where the rig has it, as the approved tool: on a test set of 30 frames it kept clearly more detail than tiles (the
    sharpened picture's fine-detail grade 42.8 against 33.3 for 32 px tiles, 22.3 with no local alignment)."""
    cv2 = _cv2()
    if cv2 is None:
        return flow_tiles(ref, lum)
    def u8(g: np.ndarray) -> np.ndarray:
        lo, hi = float(g.min()), float(g.max())
        return np.clip((g - lo) / max(hi - lo, 1e-9) * 255.0, 0, 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = dis.calc(u8(ref), u8(lum), None)
    fl = cv2.GaussianBlur(fl, (0, 0), FLOW_SMOOTH)   # the seeing bends the picture smoothly over tens of px
    return -fl[..., 1].astype(np.float32), -fl[..., 0].astype(np.float32)


def flow_tiles(ref: np.ndarray, lum: np.ndarray, tile: int = TILE,
               step: int = TILE_STEP) -> tuple[np.ndarray, np.ndarray]:
    """A smooth field of small shifts (dy, dx per pixel) that moves ``lum`` onto ``ref``: tile phase correlation on
    the lit Moon, doubtful tiles left out, the gaps filled and the field smoothed (the seeing bends the picture
    smoothly over tens of pixels)."""
    from scipy.ndimage import gaussian_filter, zoom  # noqa: PLC0415
    h, w = ref.shape
    ys = list(range(0, max(1, h - tile + 1), step))
    xs = list(range(0, max(1, w - tile + 1), step))
    gy = np.zeros((len(ys), len(xs)), np.float32)
    gx = np.zeros_like(gy)
    wt = np.zeros_like(gy)
    lit_level = float(ref.max()) * LIT
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            r = ref[y:y + tile, x:x + tile]
            if r.shape != (tile, tile) or float(r.mean()) < lit_level or float(r.std()) < 1e-6:
                continue
            dy, dx = _phase_shift(r, lum[y:y + tile, x:x + tile])
            if abs(dy) > tile / 4 or abs(dx) > tile / 4:
                continue   # a featureless patch matched badly: left out
            gy[i, j], gx[i, j], wt[i, j] = dy, dx, 1.0
    if wt.sum() == 0:
        return np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    # gaps filled from their neighbours (normalised smoothing), the field smoothed, the ones far off pulled in
    ws = gaussian_filter(wt, 1.0) + 1e-6
    sy, sx = gaussian_filter(gy * wt, 1.0) / ws, gaussian_filter(gx * wt, 1.0) / ws
    far = gaussian_filter(wt, 3.0) < 0.05
    sy[far], sx[far] = 0.0, 0.0
    # tile centres -> pixels
    fy = zoom(sy, (h / sy.shape[0], w / sy.shape[1]), order=1)[:h, :w]
    fx = zoom(sx, (h / sx.shape[0], w / sx.shape[1]), order=1)[:h, :w]
    out_y = np.zeros((h, w), np.float32)
    out_x = np.zeros((h, w), np.float32)
    out_y[:fy.shape[0], :fy.shape[1]] = fy
    out_x[:fx.shape[0], :fx.shape[1]] = fx
    return out_y, out_x


def warp(img: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    """``img`` moved by the field: out[y, x] = img[y - fy, x - fx]."""
    from scipy.ndimage import map_coordinates  # noqa: PLC0415
    h, w = fy.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coords = np.array([yy - fy, xx - fx])
    if img.ndim == 3:
        return np.stack([map_coordinates(img[..., c], coords, order=3, mode="nearest")
                         for c in range(img.shape[2])], -1).astype(np.float32)
    return map_coordinates(img, coords, order=3, mode="nearest").astype(np.float32)


def align(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """``img`` onto ``ref``: the whole shift, then the local field, in one resampling (each one softens a little)."""
    from scipy.ndimage import shift as nd_shift  # noqa: PLC0415
    lum = luminance(img)
    dy, dx = _phase_shift(ref, lum)
    moved = nd_shift(lum, (dy, dx), order=1, mode="nearest")   # only to measure the local field
    fy, fx = flow(ref, moved)
    return warp(img, fy + np.float32(dy), fx + np.float32(dx))


# ------------------------------------------------------------- sharpening
def deconvolve(img: np.ndarray, sigma: float, rounds: int) -> np.ndarray:
    from .solarsharp import deconvolve as rl  # noqa: PLC0415
    return rl(img, sigma, rounds)


def sharpen(stack: np.ndarray, sigma: float = SIGMA, rounds: int = ROUNDS) -> np.ndarray:
    """Richardson-Lucy on the luminance, the colour kept; then the lit Moon's colour made neutral."""
    L = luminance(stack)
    top = float(L.max()) or 1.0
    Ln = np.clip(L / top, 1e-6, None)
    est = deconvolve(Ln, sigma, rounds)
    ratio = np.clip(est * top / np.clip(L, 1e-3, None), 0.2, 5.0)
    out = stack * (ratio[..., None] if stack.ndim == 3 else ratio)
    return neutral(out)


def neutral(img: np.ndarray) -> np.ndarray:
    if img.ndim != 3 or img.shape[2] != 3:
        return img
    L = img.mean(2)
    m = L > np.percentile(L, 70)
    gm = np.array([max(float(img[..., c][m].mean()), 1e-6) for c in range(3)])
    return img * (gm.mean() / gm)[None, None, :]


# ------------------------------------------------------------------ files
def write_tiff16(path: Path, img: np.ndarray, description: str = "") -> None:
    """A plain uncompressed TIFF, 16 bits a sample, grey or RGB (interleaved). Written to a .part, then moved."""
    a = np.ascontiguousarray(img, dtype="<u2")
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    h, w = a.shape[:2]
    spp = 1 if a.ndim == 2 else a.shape[2]
    data = a.tobytes()
    desc = (description or "AstroCave").encode("ascii", "replace") + b"\0"
    entries = []
    extra = b""
    base = 8   # header; then the data, then the extras, then the IFD

    def put(tag: int, typ: int, count: int, value: int | bytes) -> None:
        entries.append((tag, typ, count, value))
    off_data = base
    off_extra = off_data + len(data)
    bits_at = off_extra
    if spp > 1:
        extra += struct.pack("<" + "H" * spp, *([16] * spp))
    desc_at = off_extra + len(extra)
    extra += desc
    if len(extra) % 2:
        extra += b"\0"
    put(256, 4, 1, w)
    put(257, 4, 1, h)
    put(258, 3, spp, bits_at if spp > 1 else 16)
    put(259, 3, 1, 1)
    put(262, 3, 1, 2 if spp == 3 else 1)
    put(270, 2, len(desc), desc_at)
    put(273, 4, 1, off_data)
    put(277, 3, 1, spp)
    put(278, 4, 1, h)
    put(279, 4, 1, len(data))
    put(284, 3, 1, 1)
    ifd_at = off_extra + len(extra)
    ifd = struct.pack("<H", len(entries))
    for tag, typ, count, value in entries:
        if typ == 3 and count == 1:
            ifd += struct.pack("<HHIHH", tag, typ, count, int(value), 0)
        else:
            ifd += struct.pack("<HHII", tag, typ, count, int(value))
    ifd += struct.pack("<I", 0)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        f.write(b"II*\0" + struct.pack("<I", ifd_at))
        f.write(data)
        f.write(extra)
        f.write(ifd)
    os.replace(tmp, path)


def to16(img: np.ndarray, top: float) -> np.ndarray:
    return (np.clip(img / max(top, 1e-6), 0, 1) * 65535 + 0.5).astype(np.uint16)


def write(stem: Path, stack: np.ndarray, sharp: np.ndarray, how: str) -> list[str]:
    from PIL import Image  # noqa: PLC0415
    top = float(np.percentile(sharp, 99.98))   # both files on one scale: the stack beside the sharpened one
    out = []
    for suf, a in (("_stack.tif", stack), ("_sharp.tif", sharp)):
        p = Path(f"{stem}{suf}")
        write_tiff16(p, to16(a, top), f"AstroCave: the Moon, {how}")
        out.append(p.name)
    q = Path(f"{stem}_sharp.png")
    p8 = (np.clip(sharp / max(top, 1e-6), 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(p8[..., 0] if p8.ndim == 3 and p8.shape[2] == 1 else p8).save(q)
    out.append(q.name)
    return out


CROSS_STRIDE = 16       # crossings are looked for on every 16th pixel (a bird is tens of pixels)
CROSS_DIFF = 0.06       # a pixel this much off its neighbours' mean (a share of the sky) is something passing
CROSS_PX = 50           # this many such pixels (thinned) make a frame a crossing
CROSS_MOST = 0.3        # more than this share of the frames "crossed": the sky itself changed (cloud): none set apart


def crossings(paths: list[Path], box: tuple[slice, slice] | None = None) -> list[int]:
    """Frames where something crosses the sky (birds, a plane): each frame against its neighbours, away from the
    Moon. Frames with birds in them are kept, never stacked and never deleted."""
    th = []
    for p in paths:
        _h, raw = fitsio.read_image(p)
        k = CROSS_STRIDE   # 16 x 16 block means (every 16th pixel alone missed birds in a test)
        hh, ww = raw.shape[0] // k * k, raw.shape[1] // k * k
        t = raw[:hh, :ww].reshape(hh // k, k, ww // k, k).mean(axis=(1, 3), dtype=np.float32)
        th.append(t / max(float(np.median(t)), 1.0))
        del raw
    out = []
    for i in range(len(th)):
        # two each side, the median: a bird in one neighbour does not make this frame look crossed too
        nb = [th[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(th)]
        if len(nb) < 2:
            continue
        ref = np.median(nb, 0)
        r = np.abs(th[i] - ref)
        r[ref > 1.5] = 0                        # the Moon's own (bright) pixels shimmer with the seeing
        if box is not None:
            pad = 3
            r[max(0, box[0].start // CROSS_STRIDE - pad):box[0].stop // CROSS_STRIDE + pad,
              max(0, box[1].start // CROSS_STRIDE - pad):box[1].stop // CROSS_STRIDE + pad] = 0
        if int((r > CROSS_DIFF).sum()) > CROSS_PX:
            out.append(i)
    return [] if len(out) > CROSS_MOST * len(paths) else out


def write_crossing(path: Path, out_dir: Path) -> list[str]:
    """A crossing frame kept apart: the FITS copied as it is, plus a 16-bit TIF and a PNG to look at (no marks)."""
    import shutil  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, out_dir / path.name)
    h, raw = fitsio.read_image(path)
    pattern = h.get("BAYERPAT") if isinstance(h.get("BAYERPAT"), str) else None
    img = debayer_full(np.asarray(raw, np.float32), pattern if pattern and pattern.upper() in BAYER else None)
    lo, hi = float(np.percentile(img, 0.2)), float(np.percentile(img, 99.995))
    v = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8
    stem = out_dir / path.stem
    write_tiff16(Path(f"{stem}.tif"), (v * 65535 + 0.5).astype(np.uint16), "AstroCave: something crossing the sky")
    p8 = (v * 255 + 0.5).astype(np.uint8)
    im = Image.fromarray(p8[..., 0] if p8.shape[2] == 1 else p8)
    im.thumbnail((1600, 1600))
    im.save(f"{stem}_preview.png")
    return [path.name, f"{path.stem}.tif", f"{path.stem}_preview.png"]


def detail(sharp: np.ndarray) -> np.ndarray:
    """The neutral detail version (16-bit, 0-65535): luminance only (a twilight sky turns the colour stack blue), the
    background to black, gamma 0.75, and 45 % of a local-contrast (CLAHE) copy for the craters along the terminator
    when OpenCV is here, as the hand process did."""
    L = luminance(np.asarray(sharp, np.float32))
    L = np.clip(L - float(np.percentile(L, 40)), 0, None)
    L = np.clip(L / max(float(np.percentile(L, 99.97)), 1e-6), 0, 1) ** 0.75
    u16 = (L * 65535 + 0.5).astype(np.uint16)
    cv2 = _cv2()
    if cv2 is None:
        return u16
    cl = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(u16)
    return np.clip(0.55 * u16.astype(np.float32) + 0.45 * cl.astype(np.float32), 0, 65535).astype(np.uint16)


def write_detail(stem: Path, sharp: np.ndarray, how: str) -> list[str]:
    from PIL import Image  # noqa: PLC0415
    d = detail(sharp)
    p = Path(f"{stem}_detail.tif")
    write_tiff16(p, d, f"AstroCave: the Moon, neutral detail, {how}")
    q = Path(f"{stem}_detail.png")
    Image.fromarray((d >> 8).astype(np.uint8)).save(q)
    return [p.name, q.name]


# ------------------------------------------------------------------ stack
def stack(paths: list[Path], keep: float = KEEP, sigma: float = SIGMA, rounds: int = ROUNDS,
          step: Callable[[str], None] = lambda s: None, budget_mb: float = BUDGET_MB) -> dict:
    """Stack and sharpen the burst; returns {"stack", "sharp" (float32 arrays), "used", "frames", "box"}."""
    from .preview import release_memory  # noqa: PLC0415
    paths = [Path(p) for p in paths]
    if len(paths) < 3:
        raise ValueError("a Moon picture needs at least 3 frames")
    step("finding the Moon")
    h0, raw0 = fitsio.read_image(paths[0])
    pattern = h0.get("BAYERPAT") if isinstance(h0.get("BAYERPAT"), str) else None
    if pattern and pattern.upper() not in BAYER:
        pattern = None
    box = find_moon(raw0)
    if box is None:
        raise ValueError("no Moon in the frames (cloud, or the Moon is out of the field)")
    del raw0
    ch = 3 if pattern else 1
    bh, bw = box[0].stop - box[0].start, box[1].stop - box[1].start
    per_mb = bh * bw * ch * 2 / 1e6
    if per_mb * len(paths) > budget_mb:   # too many for memory: the first ones that fit (the burst is seconds long)
        paths = paths[:max(3, int(budget_mb / per_mb))]
    crops: list[np.ndarray] = []
    grades: list[float] = []
    scale = None
    for i, p in enumerate(paths):
        step(f"reading frame {i + 1} of {len(paths)}")
        _h, raw = fitsio.read_image(p)
        c = debayer_full(np.clip(sky_removed(raw, pattern, box), 0, None), pattern)
        del raw
        if scale is None:
            scale = 60000.0 / max(float(np.percentile(c, 99.99)), 1.0)
        grades.append(grade(c))
        crops.append(np.clip(c * scale, 0, 65535).astype(np.uint16))
        release_memory()
    g = np.array(grades)
    order = np.argsort(g)[::-1]
    k = max(3, int(round(len(crops) * keep)))
    best = [int(i) for i in order[:k]]
    weights = g[best] ** 2
    if weights.sum() <= 0:
        weights = np.ones(len(best))
    ref = luminance(crops[best[0]].astype(np.float32))
    st = None
    for pas in (1, 2):
        acc = np.zeros(crops[0].shape, np.float32)
        for n, (i, wgt) in enumerate(zip(best, weights)):
            step(f"aligning frame {n + 1} of {k} (pass {pas} of 2)")
            acc += wgt * align(crops[i].astype(np.float32), ref)
        st = acc / float(weights.sum())
        ref = luminance(st)
    step(f"sharpening ({k} of {len(crops)} frames stacked)")
    sharp = sharpen(st, sigma, rounds)
    st = neutral(st)
    if ch == 1:
        st, sharp = st[..., 0], sharp[..., 0]
    return {"stack": st / scale, "sharp": sharp / scale, "used": k, "frames": len(crops),
            "box": [box[0].start, box[0].stop, box[1].start, box[1].stop]}
