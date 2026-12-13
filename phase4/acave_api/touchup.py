"""Touch-up in the Gallery: simple adjustments to a finished picture, including crop and straighten.

The tools follow a common smart-telescope touch-up screen: crop with a ratio (Original, 1:1,
2:3, 3:4, 9:16), a straighten angle, quarter turns and flips; Brightness, Contrast and Saturation (-100..100, an Auto
that suggests them); RGB curves (one for all channels, one each for red, green, blue); and the AI tools (Star
reduction 0..100, Remove stars, Denoise 0..100, Sharpen 0..100, HDR), which are PixInsight tools on the
processing computer (star removal, noise reduction and deconvolution add-ons, HDRMultiscaleTransform).

Our rules on top: the picture is never changed. A touch-up is a recipe (JSON) applied to the full 16-bit picture, and
saved as a NEW picture beside it: ``<stem>_touch<N>.tif`` (16-bit TIFF) with ``<stem>_touch<N>.touch.json`` (the
recipe, the source and its size and time, who and when, what ran where), so every touched picture says how it was made
and can be opened again to go on adjusting. No marks are put on a picture.

The page shows the same recipe live on the screen-size picture (index.html, galTouch*): the maths there is this file's,
line for line (geometry: canvas transforms in the same order; tone: the same formulas; curves: the same monotone
spline into the same 4096-entry table), so what is saved is what was seen.

Memory: a 6248 x 4176 16-bit picture is 156 MB. On the Pi the picture is read through a memory map and the result is
made and written in strips of rows, so a 2 GB Pi never holds more than a few strips (``STRIP_ROWS``).
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import time
from pathlib import Path, PurePosixPath

RATIOS = {"original": None, "free": None, "1:1": 1.0, "2:3": 2 / 3, "3:2": 3 / 2, "3:4": 3 / 4, "4:3": 4 / 3,
          "9:16": 9 / 16, "16:9": 16 / 9}
CURVE_KEYS = ("rgb", "r", "g", "b")
LUT_N = 4096
STRIP_ROWS = 128
MAX_SIDE = 20000
SIDECAR = ".touch.json"
_TOUCHED = re.compile(r"^(.*)_touch(\d+)$")
AI_KEYS = ("star_reduction", "remove_stars", "denoise", "sharpen", "hdr")


# ------------------------------------------------------------------ the recipe
def default_recipe() -> dict:
    return {"version": 1, "rot90": 0, "flip_h": False, "flip_v": False, "angle": 0.0,
            "crop": [0.0, 0.0, 1.0, 1.0], "ratio": "original",
            "brightness": 0, "contrast": 0, "saturation": 0, "pivot": 0.25,
            "curves": {k: [[0.0, 0.0], [1.0, 1.0]] for k in CURVE_KEYS},
            "star_reduction": 0, "remove_stars": False, "denoise": 0, "sharpen": 0, "hdr": False}


def _num(v, lo: float, hi: float, name: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(x) or x < lo or x > hi:
        raise ValueError(f"{name} must be between {lo:g} and {hi:g}")
    return x


def clean_recipe(r: dict | None) -> dict:
    """A recipe from the page, checked: every value in its range, nothing else kept. ValueError says what is wrong."""
    if not isinstance(r, dict):
        raise ValueError("a touch-up needs its settings")
    out = default_recipe()
    out["rot90"] = int(_num(r.get("rot90", 0), 0, 3, "the quarter turn"))
    out["flip_h"], out["flip_v"] = bool(r.get("flip_h")), bool(r.get("flip_v"))
    out["angle"] = round(_num(r.get("angle", 0), -45, 45, "the angle"), 3)
    crop = r.get("crop", [0, 0, 1, 1])
    if not isinstance(crop, (list, tuple)) or len(crop) != 4:
        raise ValueError("the crop must be [x, y, width, height]")
    x, y = _num(crop[0], 0, 1, "the crop's left"), _num(crop[1], 0, 1, "the crop's top")
    w, h = _num(crop[2], 0.01, 1, "the crop's width"), _num(crop[3], 0.01, 1, "the crop's height")
    if x + w > 1.0001 or y + h > 1.0001:
        raise ValueError("the crop goes outside the picture")
    out["crop"] = [round(x, 6), round(y, 6), round(min(w, 1 - x), 6), round(min(h, 1 - y), 6)]
    ratio = str(r.get("ratio", "original"))
    if ratio not in RATIOS:
        raise ValueError(f"the crop ratio must be one of {', '.join(RATIOS)}")
    out["ratio"] = ratio
    for k in ("brightness", "contrast", "saturation"):
        out[k] = int(round(_num(r.get(k, 0), -100, 100, k)))
    out["pivot"] = round(_num(r.get("pivot", 0.25), 0.001, 0.999, "the contrast pivot"), 5)
    curves = r.get("curves") or {}
    if not isinstance(curves, dict):
        raise ValueError("the curves must be {rgb, r, g, b}")
    for k in CURVE_KEYS:
        pts = curves.get(k) or [[0, 0], [1, 1]]
        if not isinstance(pts, (list, tuple)) or not 2 <= len(pts) <= 16:
            raise ValueError(f"the {k} curve needs 2 to 16 points")
        clean = sorted(([_num(p[0], 0, 1, f"a {k} curve point"), _num(p[1], 0, 1, f"a {k} curve point")]
                        for p in pts), key=lambda p: p[0])
        for a, b in zip(clean, clean[1:]):
            if b[0] - a[0] < 0.005:
                raise ValueError(f"two {k} curve points are too close together")
        out["curves"][k] = [[round(a, 5), round(b, 5)] for a, b in clean]
    out["star_reduction"] = int(round(_num(r.get("star_reduction", 0), 0, 100, "star reduction")))
    out["remove_stars"] = bool(r.get("remove_stars"))
    out["denoise"] = int(round(_num(r.get("denoise", 0), 0, 100, "denoise")))
    out["sharpen"] = int(round(_num(r.get("sharpen", 0), 0, 100, "sharpen")))
    out["hdr"] = bool(r.get("hdr"))
    return out


def needs_ai(r: dict) -> bool:
    """True when the recipe has a tool that runs on the processing computer (PixInsight and its add-on tools)."""
    return bool(r.get("star_reduction") or r.get("remove_stars") or r.get("denoise") or r.get("sharpen") or r.get("hdr"))


def is_identity(r: dict) -> bool:
    d = default_recipe()
    return all(r.get(k) == d[k] for k in d if k not in ("pivot", "ratio", "version"))


def describe(r: dict) -> str:
    """The recipe in a line, for the log and the Gallery."""
    bits = []
    if r["rot90"]:
        bits.append(f"turned {90 * r['rot90']}°")
    if r["flip_h"] or r["flip_v"]:
        bits.append("flipped " + " and ".join(x for x, on in (("left-right", r["flip_h"]), ("top-bottom", r["flip_v"])) if on))
    if r["angle"]:
        bits.append(f"straightened {r['angle']:+.1f}°")
    if r["crop"] != [0.0, 0.0, 1.0, 1.0]:
        bits.append(f"cropped to {r['crop'][2] * 100:.0f}% x {r['crop'][3] * 100:.0f}%"
                    + (f" ({r['ratio']})" if r["ratio"] not in ("original", "free") else ""))
    for k in ("brightness", "contrast", "saturation"):
        if r[k]:
            bits.append(f"{k} {r[k]:+d}")
    changed = [k for k in CURVE_KEYS if r["curves"][k] != [[0.0, 0.0], [1.0, 1.0]]]
    if changed:
        bits.append("curves " + ", ".join(k.upper() if k == "rgb" else k for k in changed))
    if r["remove_stars"]:
        bits.append("stars removed")
    elif r["star_reduction"]:
        bits.append(f"star reduction {r['star_reduction']}")
    if r["denoise"]:
        bits.append(f"denoise {r['denoise']}")
    if r["sharpen"]:
        bits.append(f"sharpen {r['sharpen']}")
    if r["hdr"]:
        bits.append("HDR")
    return ", ".join(bits) or "no change"


# ------------------------------------------------------------------ names
def touch_stem(name: str) -> tuple[str, int]:
    """'X_touch3.tif' -> ('X', 3); 'X.tif' -> ('X', 0)."""
    stem = PurePosixPath(name).stem
    m = _TOUCHED.match(stem)
    return (m.group(1), int(m.group(2))) if m else (stem, 0)


def is_touched(name: str) -> bool:
    return touch_stem(name)[1] > 0


def sidecar_of(name: str) -> str:
    return PurePosixPath(name).stem + SIDECAR


def next_name(folder: Path, source_name: str, taken: set[str] | None = None) -> str:
    """The next free '<stem>_touch<N>.tif' beside the source (on the Pi, or named on the network drive: ``taken``)."""
    base, _ = touch_stem(source_name)
    names = set(taken or ())
    if folder.is_dir():
        names |= {p.name for p in folder.iterdir()}
    n = 1 + max([touch_stem(x)[1] for x in names if touch_stem(x)[0] == base and is_touched(x)] or [0])
    return f"{base}_touch{n}.tif"


# ------------------------------------------------------------------ curves and tone (the page has the same maths)
def curve_lut(points) -> "np.ndarray":
    """A monotone cubic (Fritsch-Carlson) through the points, as a LUT_N-entry table on [0, 1]."""
    import numpy as np  # noqa: PLC0415
    pts = sorted((float(a), float(b)) for a, b in points)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    n = len(xs)
    d = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(n - 1)]
    m = [0.0] * n
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        m[i] = 0.0 if d[i - 1] * d[i] <= 0 else (d[i - 1] + d[i]) / 2
    for i in range(n - 1):
        if d[i] == 0:
            m[i] = m[i + 1] = 0.0
            continue
        a, b = m[i] / d[i], m[i + 1] / d[i]
        s = a * a + b * b
        if s > 9:
            t = 3 / math.sqrt(s)
            m[i], m[i + 1] = t * a * d[i], t * b * d[i]
    x = np.linspace(0.0, 1.0, LUT_N)
    out = np.empty(LUT_N)
    for j, v in enumerate(x):
        if v <= xs[0]:
            out[j] = ys[0]
        elif v >= xs[-1]:
            out[j] = ys[-1]
        else:
            i = max(k for k in range(n - 1) if xs[k] <= v)
            h = xs[i + 1] - xs[i]
            t = (v - xs[i]) / h
            h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
            out[j] = h00 * ys[i] + h10 * h * m[i] + h01 * ys[i + 1] + h11 * h * m[i + 1]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _lut_apply(v, lut):
    import numpy as np  # noqa: PLC0415
    f = np.clip(v, 0.0, 1.0) * (LUT_N - 1)
    i = np.minimum(f.astype(np.int32), LUT_N - 2)
    t = f - i
    return lut[i] * (1 - t) + lut[i + 1] * t


class Tone:
    """Brightness, contrast, saturation, then the curves (each channel's curve, then the RGB curve), on 0..1 floats."""

    def __init__(self, r: dict) -> None:
        self.r = r
        self.gamma = 2.0 ** (-r["brightness"] / 100.0)   # +100: midtones up (black and white stay)
        c = r["contrast"] / 100.0
        self.k = 1 + (1.5 * c if c > 0 else 0.8 * c)       # slope around the pivot (the picture's background level)
        self.s = 1 + r["saturation"] / 100.0
        ident = [[0.0, 0.0], [1.0, 1.0]]
        self.luts = {k: (curve_lut(r["curves"][k]) if r["curves"][k] != ident else None) for k in CURVE_KEYS}

    def __call__(self, a):
        import numpy as np  # noqa: PLC0415
        r = self.r
        if r["brightness"]:
            a = np.power(np.clip(a, 0, 1), self.gamma)
        if r["contrast"]:
            a = np.clip(r["pivot"] + (a - r["pivot"]) * self.k, 0, 1)
        if r["saturation"]:
            lum = a[..., 0:1] * 0.2126 + a[..., 1:2] * 0.7152 + a[..., 2:3] * 0.0722
            a = np.clip(lum + (a - lum) * self.s, 0, 1)
        for ch, key in enumerate("rgb"):
            if self.luts[key] is not None:
                a[..., ch] = _lut_apply(a[..., ch], self.luts[key])
        if self.luts["rgb"] is not None:
            a = _lut_apply(a, self.luts["rgb"])
        return a


# ------------------------------------------------------------------ geometry
def turned_size(w0: int, h0: int, r: dict) -> tuple[int, int]:
    return (h0, w0) if r["rot90"] % 2 else (w0, h0)


def out_size(w0: int, h0: int, r: dict) -> tuple[int, int]:
    w1, h1 = turned_size(w0, h0, r)
    return max(1, round(r["crop"][2] * w1)), max(1, round(r["crop"][3] * h1))


def crop_origin(w0: int, h0: int, r: dict) -> tuple[int, int]:
    w1, h1 = turned_size(w0, h0, r)
    wo, ho = out_size(w0, h0, r)
    return min(round(r["crop"][0] * w1), w1 - wo), min(round(r["crop"][1] * h1), h1 - ho)


def source_coords(w0: int, h0: int, r: dict, rows, cols):
    """For output pixels (rows x cols, as arrays), where they come from in the source (continuous x, y)."""
    import numpy as np  # noqa: PLC0415
    w1, h1 = turned_size(w0, h0, r)
    x0, y0 = crop_origin(w0, h0, r)   # whole pixels: a plain crop copies pixels, never resamples them
    X = x0 + cols.astype(np.float64) + 0.5
    Y = y0 + rows.astype(np.float64) + 0.5
    X, Y = np.meshgrid(X, Y)
    th = math.radians(r["angle"])
    if th:
        dx, dy = X - w1 / 2, Y - h1 / 2
        X = w1 / 2 + dx * math.cos(th) + dy * math.sin(th)
        Y = h1 / 2 - dx * math.sin(th) + dy * math.cos(th)
    if r["flip_h"]:
        X = w1 - X
    if r["flip_v"]:
        Y = h1 - Y
    k = r["rot90"] % 4
    if k == 1:
        X, Y = Y, h0 - X
    elif k == 2:
        X, Y = w0 - X, h0 - Y
    elif k == 3:
        X, Y = w0 - Y, X
    return X, Y


def _sample(src, X, Y):
    """Bilinear from ``src`` (H, W, 3, any dtype; a memory map is fine) at continuous X, Y; black outside."""
    import numpy as np  # noqa: PLC0415
    h, w = src.shape[:2]
    x, y = X - 0.5, Y - 0.5
    inside = (x > -1) & (x < w) & (y > -1) & (y < h)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None].astype(np.float32), (y - y0)[..., None].astype(np.float32)
    xa, xb = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    ya, yb = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    if not (np.any(fx) or np.any(fy)) and inside.all():   # whole-pixel: a plain copy (crop / turns / flips only)
        return src[ya, xa].astype(np.float32)
    out = (src[ya, xa].astype(np.float32) * (1 - fx) * (1 - fy) + src[ya, xb].astype(np.float32) * fx * (1 - fy)
           + src[yb, xa].astype(np.float32) * (1 - fx) * fy + src[yb, xb].astype(np.float32) * fx * fy)
    out[~inside] = 0
    return out


# ------------------------------------------------------------------ reading and writing
def open_source(path: Path):
    """(array H x W x 3 [memory-mapped when the TIFF allows], full scale). 16-bit or 8-bit TIFF, JPEG, PNG."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from . import gallery  # noqa: PLC0415
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        lay = gallery._tiff_layout(path)
        if lay is not None:
            dt = np.dtype(lay["e"] + ("u2" if lay["bits"] == 16 else "u1"))
            row_bytes = lay["w"] * lay["spp"] * dt.itemsize
            offs, rows = lay["offsets"], lay["rows"]
            contiguous = all(offs[i] == offs[0] + i * rows * row_bytes for i in range(len(offs)))
            full = float(65535 if lay["bits"] == 16 else 255)
            if contiguous:
                a = np.memmap(path, dtype=dt, mode="r", offset=offs[0], shape=(lay["h"], lay["w"], lay["spp"]))
            else:   # strips scattered in the file: read them into memory, in order
                a = np.empty((lay["h"], lay["w"], lay["spp"]), dt)
                with open(path, "rb") as fh:
                    for i, off in enumerate(offs):
                        y0, y1 = i * rows, min(lay["h"], (i + 1) * rows)
                        fh.seek(off)
                        a[y0:y1] = np.frombuffer(fh.read((y1 - y0) * row_bytes), dtype=dt).reshape(y1 - y0, lay["w"], lay["spp"])
            if lay["spp"] == 1:
                a = np.repeat(np.asarray(a), 3, axis=2)
            elif lay["spp"] > 3:
                a = a[:, :, :3]
            return a, full
        try:
            import tifffile  # noqa: PLC0415 - compressed / tiled 16-bit TIFFs (the processing computer has it)
            a = tifffile.imread(str(path))
            if a.ndim == 2:
                a = np.repeat(a[..., None], 3, axis=2)
            a = a[..., :3]
            return a, float(65535 if a.dtype == np.uint16 else 255 if a.dtype == np.uint8 else 1.0)
        except ImportError:
            pass
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            a = np.asarray(im, dtype=np.uint16)
            return np.repeat(a[..., None], 3, axis=2), 65535.0
        return np.asarray(im.convert("RGB")), 255.0


class TiffWriter:
    """A plain 16-bit RGB TIFF written strip by strip (uncompressed, little-endian): never the whole picture at once."""

    def __init__(self, path: Path, w: int, h: int, rows: int = STRIP_ROWS) -> None:
        self.path, self.w, self.h, self.rows = Path(path), w, h, rows
        self.fh = open(self.path, "wb")
        self.fh.write(b"II*\x00" + struct.pack("<I", 0))
        self.offsets: list[int] = []
        self.counts: list[int] = []
        self.done = 0

    def write(self, block) -> None:
        import numpy as np  # noqa: PLC0415
        a = np.ascontiguousarray(block, dtype="<u2")
        for i in range(0, a.shape[0], self.rows):
            part = a[i:i + self.rows].tobytes()
            self.offsets.append(self.fh.tell())
            self.counts.append(len(part))
            self.fh.write(part)
        self.done += a.shape[0]

    def close(self, software: str = "AstroCave touch-up") -> None:
        if self.done != self.h:
            self.fh.close()
            raise RuntimeError(f"the picture was cut short ({self.done} of {self.h} rows)")
        fh = self.fh
        if fh.tell() % 2:
            fh.write(b"\x00")
        extra = fh.tell()
        bps = extra
        fh.write(struct.pack("<3H", 16, 16, 16))
        offs_at = fh.tell()
        fh.write(struct.pack(f"<{len(self.offsets)}I", *self.offsets))
        cnts_at = fh.tell()
        fh.write(struct.pack(f"<{len(self.counts)}I", *self.counts))
        res_at = fh.tell()
        fh.write(struct.pack("<2I", 72, 1))
        sw = software.encode() + b"\x00"
        sw_at = fh.tell()
        fh.write(sw + (b"\x00" if len(sw) % 2 else b""))
        n = len(self.offsets)
        tags = [(256, 4, 1, self.w), (257, 4, 1, self.h), (258, 3, 3, bps), (259, 3, 1, 1), (262, 3, 1, 2),
                (273, 4, n, offs_at if n > 1 else self.offsets[0]), (277, 3, 1, 3), (278, 4, 1, self.rows),
                (279, 4, n, cnts_at if n > 1 else self.counts[0]), (282, 5, 1, res_at), (283, 5, 1, res_at),
                (284, 3, 1, 1), (296, 3, 1, 2), (305, 2, len(sw), sw_at)]
        ifd = fh.tell()
        fh.write(struct.pack("<H", len(tags)))
        for tag, typ, count, val in tags:
            if typ == 3 and count == 1:
                fh.write(struct.pack("<HHIHH", tag, typ, count, val, 0))
            else:
                fh.write(struct.pack("<HHII", tag, typ, count, val))
        fh.write(struct.pack("<I", 0))
        fh.seek(4)
        fh.write(struct.pack("<I", ifd))
        fh.flush()
        os.fsync(fh.fileno())
        fh.close()


def apply(src: Path, dst: Path, recipe: dict, progress=None) -> dict:
    """The recipe on the full picture ``src``, written as a 16-bit TIFF ``dst`` (atomically, via dst.part)."""
    import numpy as np  # noqa: PLC0415
    r = clean_recipe(recipe)
    a, full = open_source(src)
    h0, w0 = a.shape[:2]
    wo, ho = out_size(w0, h0, r)
    if max(wo, ho) > MAX_SIDE:
        raise ValueError("the result would be too large")
    tone = Tone(r)
    tmp = Path(str(dst) + ".part")
    wr = TiffWriter(tmp, wo, ho)
    cols = np.arange(wo)
    t0 = time.time()
    try:
        for y in range(0, ho, STRIP_ROWS):
            rows = np.arange(y, min(ho, y + STRIP_ROWS))
            X, Y = source_coords(w0, h0, r, rows, cols)
            block = _sample(a, X, Y) / full
            block = tone(block)
            wr.write(np.round(np.clip(block, 0, 1) * 65535).astype(np.uint16))
            if progress:
                progress(min(1.0, (y + len(rows)) / ho))
        wr.close()
    except BaseException:
        try:
            wr.fh.close()
        finally:
            tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dst)
    return {"width": wo, "height": ho, "seconds": round(time.time() - t0, 1), "source_size": [w0, h0]}


def free_needed(w0: int, h0: int, r: dict) -> int:
    wo, ho = out_size(w0, h0, clean_recipe(r))
    return wo * ho * 6 + 1_000_000


def source_size(path: Path) -> tuple[int, int]:
    from . import gallery  # noqa: PLC0415
    lay = gallery._tiff_layout(Path(path)) if Path(path).suffix.lower() in (".tif", ".tiff") else None
    if lay:
        return lay["w"], lay["h"]
    from PIL import Image  # noqa: PLC0415
    with Image.open(path) as im:
        return im.size


def write_sidecar(path: Path, record: dict) -> None:
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(record, indent=1))
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    """python -m acave_api.touchup SRC DST RECIPE.json: run in its own (nice) process so the rig's app stays quick."""
    import sys  # noqa: PLC0415
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print("usage: touchup SRC DST RECIPE.json", file=sys.stderr)
        return 2
    src, dst, rp = args
    recipe = json.loads(Path(rp).read_text())

    def say(f: float) -> None:
        print(f"progress {f:.3f}", flush=True)
    info = apply(Path(src), Path(dst), recipe, say)
    print("done " + json.dumps(info), flush=True)
    return 0



# ------------------------------------------------------------------ the rig's own touch-ups (one at a time)
class Jobs:
    """Touch-ups made on the rig: one at a time, each in its own low-priority process (``nice``), so a night's
    capture and the page are never held up by it. What each did is kept in memory for the page to follow; the
    lasting record is the picture's .touch.json."""

    def __init__(self, state_dir: Path, python: str | None = None, on_done=None) -> None:
        import sys  # noqa: PLC0415
        import threading  # noqa: PLC0415
        self.dir = Path(state_dir) / "touchup"
        self.python = python or sys.executable
        self.on_done = on_done
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()

    def busy(self) -> dict | None:
        with self.lock:
            return next((j for j in self.jobs.values() if j["state"] in ("queued", "running")), None)

    def get(self, jid: str) -> dict:
        with self.lock:
            return dict(self.jobs[jid])

    def start(self, src: Path, dst: Path, recipe: dict, record: dict, fetch=None) -> dict:
        """Run ``recipe`` on ``src`` (``fetch()`` gives it first when it has to come back from the network drive) into
        ``dst``; ``record`` becomes the .touch.json beside it when the picture is made."""
        import secrets  # noqa: PLC0415
        import threading  # noqa: PLC0415
        with self.lock:
            if any(j["state"] in ("queued", "running") for j in self.jobs.values()):
                raise RuntimeError("a touch-up is being made already: one at a time on the rig")
            jid = secrets.token_hex(5)
            job = {"id": jid, "state": "queued", "progress": 0.0, "out": record["path"], "where": "rig",
                   "started": time.time(), "error": ""}
            self.jobs[jid] = job
            for k in [k for k, v in self.jobs.items() if v["state"] in ("done", "failed")][:-20]:
                del self.jobs[k]
        threading.Thread(target=self._run, args=(jid, src, Path(dst), recipe, record, fetch), daemon=True,
                         name=f"touchup-{jid}").start()
        return dict(job)

    def _set(self, jid: str, **kw) -> None:
        with self.lock:
            self.jobs[jid].update(kw)

    def _run(self, jid, src, dst: Path, recipe, record, fetch) -> None:
        import subprocess  # noqa: PLC0415
        self.dir.mkdir(parents=True, exist_ok=True)
        rp = self.dir / f"{jid}.json"
        try:
            self._set(jid, state="running", step="getting the picture")
            src = Path(fetch() if fetch else src)
            rp.write_text(json.dumps(recipe))
            self._set(jid, step="making the picture")
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
            cmd = ["nice", "-n", "15", self.python, "-m", "acave_api.touchup", str(src), str(dst), str(rp)]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            info, tail = {}, []
            for line in p.stdout:
                line = line.strip()
                if line.startswith("progress "):
                    self._set(jid, progress=float(line.split()[1]))
                elif line.startswith("done "):
                    info = json.loads(line[5:])
                elif line:
                    tail = (tail + [line])[-4:]
            p.stdout.close()
            if p.wait() != 0 or not dst.is_file():
                raise RuntimeError(" | ".join(tail) or "the touch-up stopped")
            rec = dict(record, made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), where="rig",
                       width=info.get("width"), height=info.get("height"), seconds=info.get("seconds"))
            write_sidecar(dst.with_name(sidecar_of(dst.name)), rec)
            self._set(jid, state="done", progress=1.0, step="saved")
            if self.on_done:
                self.on_done(rec)
        except Exception as exc:  # noqa: BLE001 - reported to the page
            Path(str(dst) + ".part").unlink(missing_ok=True)
            self._set(jid, state="failed", error=str(exc)[:300])
        finally:
            rp.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
