"""A daytime panorama of the site under the sky map: your real trees, roof and buildings round the horizon line.

The photo (a phone panorama: a full 360-degree photo sphere, or an ordinary wide panorama) is placed by its skyline.
The skyline is found in the photo (bright sky above, the ground below) and fitted to the site's measured horizon line:
which azimuth the photo's first column faces, how many degrees a column and a row are, and which row is altitude 0.
The fit searches every azimuth (and, for a partial panorama, its width in degrees) and solves the vertical scale and
offset by least squares, so no compass or level is needed; sliders can nudge it afterwards. The
Skyline Scan's frames are too small (1.4 x 1.0 deg, 15 deg apart) to show the trees; a phone panorama does.

The sky map asks for a picture of the panorama in its own projection (as for the survey layer), with the sky in the
photo left transparent: rendered on the Pi from the photo it keeps.
"""

from __future__ import annotations

import io
import json
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError
from PIL import Image

from .files import write_atomic

log = logging.getLogger(__name__)

MAX_W = 4096  # the photo is kept at most this wide (0.09 deg a pixel round a full circle)
MAX_BYTES = 40 * 1024 * 1024
FEATHER_PX = 3.0  # the skyline's edge, blended over this many pixels
GOOD_RMS_DEG = 3.0  # an automatic fit worse than this asks for a hand adjustment


def skyline(img: np.ndarray) -> np.ndarray:
    """The row where the sky ends in each column (NaN where the column has no clear sky above ground): the first
    row from the top, after the sky, that is darker than halfway between the column's sky and its ground."""
    a = np.asarray(img, float)
    lum = a[..., 0] * 0.3 + a[..., 1] * 0.59 + a[..., 2] * 0.11 if a.ndim == 3 else a
    h, w = lum.shape
    top = lum[: max(2, h // 8)]
    bottom = lum[int(h * 0.6):]
    sky = np.percentile(top, 80, axis=0)
    ground = np.percentile(bottom, 30, axis=0)
    thr = (sky + ground) / 2
    below = lum < thr[None, :]
    # three dark rows in a row: a leaf or a wire across the sky does not end it
    run = below[:-2] & below[1:-1] & below[2:]
    first = np.where(run.any(axis=0), run.argmax(axis=0), -1).astype(float)
    first[(first < 0) | (sky - ground < 20)] = np.nan
    if w >= 9:   # tidy: a median over neighbouring columns
        pad = np.pad(first, 4, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(pad, 9)
        first = np.nanmedian(np.where(np.isnan(win), np.nan, win), axis=1)
    return first


def _line_grid(points: list[list[float]], step: float = 0.5) -> np.ndarray:
    """The horizon line on a regular azimuth grid (0, step, ..., 360-step), linear between points."""
    if not points:
        raise ConfigError("there is no horizon line to align the panorama with: scan or draw one first")
    p = sorted((float(a) % 360, float(h)) for a, h in points)
    az = np.array([a for a, _ in p] + [p[0][0] + 360])
    alt = np.array([h for _, h in p] + [p[0][1]])
    grid = np.arange(0, 360, step)
    g = np.where(grid < az[0], grid + 360, grid)
    return np.interp(g, az, alt)


def fit(rows: np.ndarray, width: int, height: int, points: list[list[float]], full: bool) -> dict:
    """Place the skyline ``rows`` (one per photo column) on the horizon line: az0 (azimuth of column 0), hfov (deg
    across the photo), v (deg a row) and y0 (the row of altitude 0), least squares over every az0 (and hfov)."""
    step = 0.5
    line = _line_grid(points, step)
    cols = np.nonzero(~np.isnan(rows))[0]
    if cols.size < 20:
        raise ConfigError("no clear skyline found in the photo (take it on a bright day, sky above the trees)")
    cols = cols[:: max(1, cols.size // 600)]
    y = rows[cols]
    best: dict | None = None
    for hfov in ([360.0] if full else np.arange(40.0, 361.0, 2.0)):
        n = line.size
        az0s = np.arange(n)[:, None]
        idx = (az0s + np.round(cols[None, :] * hfov / width / step).astype(int)) % n
        L = line[idx]                                   # (az0, column): the line's altitude there
        ym, Lm = y.mean(), L.mean(axis=1, keepdims=True)
        dy = y - ym
        slope = ((L - Lm) * dy[None, :]).sum(axis=1) / max((dy ** 2).sum(), 1e-9)   # = -v
        resid = L - (Lm + slope[:, None] * dy[None, :])
        rms = np.sqrt((resid ** 2).mean(axis=1))
        ok = (slope < 0) & (-slope > 0.005) & (-slope < 1.0)
        if not ok.any():
            continue
        rms = np.where(ok, rms, np.inf)
        i = int(np.argmin(rms))
        if best is None or rms[i] < best["rms"]:
            v = -float(slope[i])
            y0 = float(ym + Lm[i, 0] / v)                 # alt = (y0 - row) * v
            best = {"az0": round(i * step, 2), "hfov": float(hfov), "v": v, "y0": y0, "rms": float(rms[i])}
    if best is None:
        raise ConfigError("the photo's skyline does not match the horizon line anywhere: adjust it by hand")
    best["rms"] = round(best["rms"], 2)
    best["good"] = best["rms"] <= GOOD_RMS_DEG
    return best


class Panorama:
    def __init__(self, folder: Path, points: Callable[[], list[list[float]]]) -> None:
        self.dir, self.points = folder, points
        self.file, self.meta_file = folder / "pano.jpg", folder / "pano.json"
        self.meta: dict = {}
        self._img: np.ndarray | None = None
        self._rows: np.ndarray | None = None
        self._lock = threading.Lock()
        self._views: OrderedDict = OrderedDict()
        try:
            self.meta = json.loads(self.meta_file.read_text())
        except (OSError, ValueError):
            self.meta = {}

    # ------------------------------------------------------------------ the photo
    def _load(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if self._img is None:
                if not self.file.exists():
                    raise ConfigError("no panorama yet: upload one (Skyline Scan & horizon)")
                self._img = np.asarray(Image.open(self.file).convert("RGB"))
                self._rows = skyline(self._img)
            return self._img, self._rows

    def save(self, data: bytes) -> dict:
        """A new photo: kept (at most MAX_W wide), its skyline found and fitted to the horizon line."""
        if not data or len(data) > MAX_BYTES:
            raise ConfigError(f"the photo must be a JPEG or PNG under {MAX_BYTES // 1024 // 1024} MB")
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as exc:  # noqa: BLE001 - whatever it is, it is not a picture
            raise ConfigError(f"not a picture: {exc}") from None
        im = im.convert("RGB")
        if im.width < 400 or im.width < im.height:
            raise ConfigError("a panorama is wider than it is tall (at least 400 pixels across)")
        if im.width > MAX_W:
            im = im.resize((MAX_W, max(1, round(im.height * MAX_W / im.width))), Image.LANCZOS)
        self.dir.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        tmp = self.file.with_name(f".{self.file.name}.{threading.get_ident()}.tmp")
        tmp.write_bytes(buf.getvalue())
        tmp.replace(self.file)   # all at once: a picture being drawn never reads half a file
        with self._lock:
            self._img, self._rows, self.meta = None, None, {"width": im.width, "height": im.height}
            self._views.clear()
        return self.align()

    def delete(self) -> dict:
        with self._lock:
            self.file.unlink(missing_ok=True)
            self.meta_file.unlink(missing_ok=True)
            self._img, self._rows, self.meta = None, None, {}
            self._views.clear()
        return self.status()

    # ------------------------------------------------------------------ placing it
    def align(self) -> dict:
        """Fit the photo's skyline to the horizon line (automatic)."""
        img, rows = self._load()
        h, w = img.shape[:2]
        full = w >= 1.9 * h   # a photo sphere (2:1) goes all the way round
        f = fit(rows, w, h, self.points(), full)
        self._set({**f, "auto": True, "full": full, "width": w, "height": h})
        log.info("panorama aligned: column 0 at az %.1f, %.0f deg across, %.3f deg a row, rms %.1f deg",
                 f["az0"], f["hfov"], f["v"], f["rms"])
        return self.status()

    def adjust(self, az0: float | None = None, hfov: float | None = None, v: float | None = None,
               y0: float | None = None) -> dict:
        """Nudge the placement by hand (the sliders)."""
        if not self.meta.get("v"):
            raise ConfigError("align the panorama first")
        m = dict(self.meta)
        for k, val, lo, hi in (("az0", az0, -720, 720), ("hfov", hfov, 10, 360), ("v", v, 0.001, 2),
                               ("y0", y0, -1e5, 1e5)):
            if val is not None:
                if not lo <= float(val) <= hi:
                    raise ConfigError(f"{k} out of range")
                m[k] = float(val) % 360 if k == "az0" else float(val)
        m["auto"] = False
        self._set(m)
        return self.status()

    def _set(self, meta: dict) -> None:
        with self._lock:
            self.meta = meta
            self._views.clear()
        self.dir.mkdir(parents=True, exist_ok=True)
        write_atomic(self.meta_file, json.dumps(meta, indent=1) + "\n")

    def status(self) -> dict:
        return {"photo": self.file.exists(), **{k: self.meta.get(k) for k in ("az0", "hfov", "v", "y0", "rms",
                                                                              "good", "auto", "full", "width",
                                                                              "height")}}

    # ------------------------------------------------------------------ the sky map's layer
    def render(self, view_alt: float, view_az: float, k: float, cx: float, w: int, h: int) -> bytes:
        """A PNG ``w`` x ``h`` in the sky map's own projection (stereographic about the view's apparent alt/az, scale
        ``k`` px, centre column ``cx``; as the page's unproject): the ground from the photo, the sky transparent.
        The map draws refracted altitudes; the photo was placed on the horizon line's true ones, so the refraction
        is taken off before the photo is read."""
        if not (16 <= w <= 2400 and 16 <= h <= 2400 and 1 <= k <= 1e7 and -90 <= view_alt <= 90):
            raise ConfigError("bad view")
        m = self.meta
        if not m.get("v"):
            raise ConfigError("the panorama is not placed yet")
        key = (round(view_alt, 3), round(view_az, 3), round(k, 1), round(cx, 1), w, h,
               tuple(round(float(m[q]), 4) for q in ("az0", "hfov", "v", "y0")))
        with self._lock:
            if key in self._views:
                self._views.move_to_end(key)
                return self._views[key]
        img, rows = self._load()
        H, W = img.shape[:2]
        va, vz = math.radians(view_alt), math.radians(view_az)
        f = np.array([math.cos(va) * math.sin(vz), math.cos(va) * math.cos(vz), math.sin(va)])
        r = np.array([math.cos(vz), -math.sin(vz), 0.0])
        u = np.cross(r, f)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        x, y = (xx + 0.5 - cx) / k, -(yy + 0.5 - h / 2) / k
        rho = np.hypot(x, y)
        th = 2 * np.arctan(rho)
        c, s = np.cos(th), np.where(rho > 0, np.sin(th) / np.where(rho > 0, rho, 1), 0)
        p = c[..., None] * f + s[..., None] * (x[..., None] * r + y[..., None] * u)
        app = np.degrees(np.arcsin(np.clip(p[..., 2], -1, 1)))
        az = np.degrees(np.arctan2(p[..., 0], p[..., 1])) % 360
        alt = app.copy()
        for _ in range(8):   # refraction off (vectorised astro.unrefract_deg)
            hh = np.clip(alt, -1.9, 89.9)
            alt = app - 1.02 / np.tan(np.radians(hh + 10.3 / (hh + 5.11))) / 60.0
        col = ((az - m["az0"]) % 360) / m["hfov"] * W
        row = m["y0"] - alt / m["v"]
        inside = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        ci = np.clip(col.astype(np.int32), 0, W - 1)
        ri = np.clip(row.astype(np.int32), 0, H - 1)
        rgb = img[ri, ci]
        sky_row = rows[ci]
        below = np.where(np.isnan(sky_row), -1e9, row - sky_row)   # > 0: below the skyline (ground)
        a = np.clip(below / FEATHER_PX + 0.5, 0, 1) * inside
        out = np.dstack([rgb, (a * 255).astype(np.uint8)])
        buf = io.BytesIO()
        Image.fromarray(out, "RGBA").save(buf, "PNG", compress_level=1)
        data = buf.getvalue()
        with self._lock:
            self._views[key] = data
            while len(self._views) > 12:
                self._views.popitem(last=False)
        return data
