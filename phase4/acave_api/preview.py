"""Turn a raw camera frame into a stretched JPEG for the web page, plus a few statistics.

Colour (Bayer) frames are debayered by 2x2 superpixel (half resolution, no interpolation; plenty
for a preview), then shrunk to ``max_width`` by block averaging. Each channel gets an automatic
screen stretch (PixInsight-style: clip shadows at median - 2.8 MAD, then a midtone curve that puts
the median at 25 % grey), which also roughly balances the colour.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import fits, stars

BAYER = {"RGGB": ((0, 0), (0, 1), (1, 0), (1, 1)),  # (R), (G1), (G2), (B) offsets in each 2x2 cell
         "BGGR": ((1, 1), (0, 1), (1, 0), (0, 0)),
         "GRBG": ((0, 1), (0, 0), (1, 1), (1, 0)),
         "GBRG": ((1, 0), (0, 0), (1, 1), (0, 1))}
TARGET_BG = 0.25
HIST_BINS = 128
HIST_SAMPLES = 400_000  # pixels counted for a histogram (sampled evenly): enough for its shape, quick on a Pi


def _shrink(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def debayer(img: np.ndarray, pattern: str) -> np.ndarray:
    """Superpixel debayer: (H/2, W/2, 3) float32."""
    off = BAYER.get(pattern.upper())
    if off is None:
        raise ValueError(f"unknown Bayer pattern {pattern!r}")
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[:h, :w]   # no full-size float copy: each colour is converted at quarter size
    (ry, rx), (g1y, g1x), (g2y, g2x), (by, bx) = off
    out = np.empty((h // 2, w // 2, 3), np.float32)
    out[..., 0] = a[ry::2, rx::2]
    g = a[g1y::2, g1x::2].astype(np.float32)
    g += a[g2y::2, g2x::2]
    g *= 0.5
    out[..., 1] = g
    out[..., 2] = a[by::2, bx::2]
    return out


def stretch(ch: np.ndarray, full: float) -> np.ndarray:
    x = np.clip(ch / full, 0.0, 1.0)
    sample = x[:: max(1, x.shape[0] // 256), :: max(1, x.shape[1] // 256)]
    med = float(np.median(sample))
    mad = float(np.median(np.abs(sample - med))) * 1.4826
    c0 = max(0.0, med - 2.8 * mad)
    x = np.clip((x - c0) / max(1e-6, 1.0 - c0), 0.0, 1.0)
    mn = (med - c0) / max(1e-6, 1.0 - c0)
    if mn <= 0 or mn >= 1:
        return x
    m = mn * (1 - TARGET_BG) / (mn - 2 * TARGET_BG * mn + TARGET_BG)  # midtone that maps mn to TARGET_BG
    return (m - 1) * x / ((2 * m - 1) * x - m)


def bright_disk(img: np.ndarray) -> bool:
    """A big bright object in the frame (the Sun or the Moon), not a star field: the pixels above half the brightest
    are one compact patch (as far from their middle as a filled disk's are), not scattered stars."""
    s = img[:: max(1, img.shape[0] // 256), :: max(1, img.shape[1] // 256)].astype(np.float32)
    # half way from the background up, not from 0: with offset 10 a night sky can sit at 108 ADU with stars
    # to ~200; half the brightest is then under the sky, and the whole frame counted as one "disk" and showed blue
    bg, top = float(np.median(s)), float(np.percentile(s, 99.9))
    ys, xs = np.nonzero(s > bg + 0.5 * (top - bg)) if top > bg else ((), ())
    if len(xs) < max(30, 0.003 * s.size):
        return False
    r = np.sqrt(len(xs) / np.pi)   # the radius of a disk of that area: its pixels lie within r, rms r/sqrt(2)
    return float(np.sqrt(((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2).mean())) < 1.2 * r


def linear(ch: np.ndarray, black: float, white: float) -> np.ndarray:
    """The levels as they are, from ``black`` to ``white``: the Sun's limb darkening and spots kept, no night stretch."""
    return np.clip((ch - black) / max(1e-6, white - black), 0.0, 1.0)


def stats(img: np.ndarray, full: float) -> dict:
    s = img[:: max(1, img.shape[0] // 512), :: max(1, img.shape[1] // 512)]
    return {"width": int(img.shape[1]), "height": int(img.shape[0]), "min": int(img.min()), "max": int(img.max()),
            "mean": round(float(s.mean()), 1), "median": round(float(np.median(s)), 1),
            "saturated_pct": round(100.0 * float((img >= full * 0.98).mean()), 3)}


def histogram(img: np.ndarray, full: float, pattern: str | None = None) -> dict:
    """Counts of the raw pixel values in HIST_BINS equal bins from 0 to ``full`` (the camera's own levels, not the
    stretched picture: what saturates is in the last bin): per colour on a Bayer frame (each from its own cells),
    else one ("l"). Sampled evenly, an even step keeping the colour pattern."""
    step = max(1, int(np.ceil(np.sqrt(img.size / HIST_SAMPLES))))
    scale = HIST_BINS / (float(full) + 1.0)

    def count(a: np.ndarray) -> np.ndarray:
        i = np.minimum((a.astype(np.float32) * scale).astype(np.int32), HIST_BINS - 1)
        return np.bincount(i.ravel(), minlength=HIST_BINS)

    out: dict = {"full": float(full), "bins": HIST_BINS}
    off = BAYER.get(pattern.upper()) if pattern else None
    if off:
        s = 2 * step
        r, g1, g2, b = (img[y::s, x::s] for y, x in off)
        out.update(r=count(r).tolist(), g=(count(g1) + count(g2)).tolist(), b=count(b).tolist())
    else:
        out["l"] = count(img[::step, ::step]).tolist()
    return out


USED = {"EXPTIME": "exposure_s", "GAIN": "gain", "OFFSET": "offset", "XBINNING": "bin", "FILTER": "filter",
        "CCD-TEMP": "temp_c", "FOCUSPOS": "focus", "DATE-OBS": "utc", "IMAGETYP": "type", "INSTRUME": "camera"}


def used(h: dict, img: np.ndarray) -> dict:
    """What the frame was taken with, from its own header (not the page's settings, which may since have changed or
    never applied: a centring frame at 1 ms, 2x2 and 8 bits otherwise looks like a badly exposed Preview)."""
    out = {name: h[card] for card, name in USED.items() if isinstance(h.get(card), (int, float, str)) and h.get(card) != ""}
    out["bits"] = 8 if img.dtype == np.uint8 else 16
    return out


def hist_file(preview: Path) -> Path:
    """Where a preview's histogram is kept (beside it)."""
    return preview.with_suffix(".hist.json")


def stats_file(preview: Path) -> Path:
    """Where a preview's statistics are kept (beside it): its caption after a restart."""
    return preview.with_suffix(".stats.json")


def make_preview(path: Path, out: Path, max_width: int = 1600, bayer: str | None = None,
                 measure_stars: bool = True) -> dict:
    """Write ``out`` (JPEG) from FITS ``path``; returns image statistics (with star count and HFR).

    HFR is in the frame's own pixels; on colour frames it is measured on the superpixel image and
    scaled back (x2).
    """
    h, img = fits.read_image(path)
    full = 255.0 if img.dtype == np.uint8 else 65535.0
    st = stats(img, full)
    pattern = bayer or (h.get("BAYERPAT") if isinstance(h.get("BAYERPAT"), str) else None)
    # a well exposed Sun (67 % at its brightest) shown with the night stretch looks burnt out, its faint
    # scattered light a big glow: a bright disk is shown on a straight scale instead
    disk = bright_disk(img)
    st["display"] = "linear" if disk else "stretched"
    if pattern and pattern.upper() in BAYER:
        rgb = debayer(img, pattern)
        if measure_stars:
            st.update(stars.measure(rgb.sum(axis=-1), full * 3.0))
            if st["hfr"] is not None:
                st["hfr"] = round(st["hfr"] * 2.0, 3)
        k = max(1, -(-rgb.shape[1] // max_width))
        rgb = np.stack([_shrink(rgb[..., i], k) for i in range(3)], axis=-1)
        if disk:   # one scale for all three: the disk's own colour
            black, white = float(np.median(rgb)), float(np.percentile(rgb, 99.95))
            out_arr = np.stack([linear(rgb[..., i], black, white) for i in range(3)], axis=-1)
        else:
            out_arr = np.stack([stretch(rgb[..., i], full) for i in range(3)], axis=-1)
    else:
        if measure_stars:
            st.update(stars.measure(img, full))
        k = max(1, -(-img.shape[1] // max_width))
        small = _shrink(img.astype(np.float32), k)
        out_arr = linear(small, float(np.median(small)), float(np.percentile(small, 99.95))) if disk \
            else stretch(small, full)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.jpg")
    Image.fromarray((out_arr * 255.0 + 0.5).astype(np.uint8)).save(tmp, "JPEG", quality=85)
    tmp.replace(out)
    try:   # the raw histogram beside the picture, for the page's histogram window
        hp = hist_file(out)
        hp.with_suffix(".tmp").write_text(json.dumps(histogram(img, full, pattern)))
        hp.with_suffix(".tmp").replace(hp)
    except (OSError, ValueError):
        pass
    st["bayer"] = pattern if pattern and pattern.upper() in BAYER else None
    st["used"] = used(h, img)
    try:   # keep the caption (what it was taken with) across updates, beside the picture
        sp = stats_file(out)
        sp.with_suffix(".tmp").write_text(json.dumps(st, default=str))
        sp.with_suffix(".tmp").replace(sp)
    except (OSError, ValueError):
        pass
    st["width"], st["height"] = int(img.shape[1]), int(img.shape[0])   # the frame's own size (the JPEG is smaller)
    return st


def release_memory() -> None:
    """Hand freed memory back to the system after a full-size frame (glibc keeps freed blocks for reuse, and on
    a 2 GB Pi 4 that held ~0.8 GB after one 26 MP colour frame). A no-op where there is no glibc."""
    global _trim
    if _trim is None:
        try:
            import ctypes  # noqa: PLC0415
            _trim = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):
            _trim = False
    if _trim:
        _trim(0)


_trim = None

