"""The forecast map in AstroCave: the astronomy forecast layers, inside the app.

Environment and Climate Change Canada's open model data (MSC GeoMet, credit on the page), fetched by the rig for the
site's surroundings (a box rounded to whole degrees: the exact site is never sent), coloured here and served to the
page's Forecast tab:

  cloud     HRDPS 2.5 km total cloud                 48 h hourly
  transp    RDPS sky transparency (1 bad .. 5 excellent)
  seeing    RDPS seeing index (Allan Rahill's model, 1 .. 5)
  smoke     RAQDPS-FireWork wildfire smoke plume (vertically integrated PM2.5)
  jet       RDPS 250 mb wind (strong jet = poor seeing)
  temp      RDPS 2 m air temperature
  dewdep    RDPS 2 m dew-point depression (small = dew)
  wind      RDPS 10 m wind speed
  agree     the three Canadian models' cloud (HRDPS, RDPS, GDPS) together: their mean, and where they disagree
  longrange GDPS cloud, 7 days every 3 h
  sat       GOES-East night microphysics / day cloud type, the last 3 h
  lp        light pollution (David Lorenz atlas 2025), when its crop is in the data folder

Frames are cached by valid time and fetched again once their model has had time to run again (STALE_H), so the
forecast follows the newest runs. The point panel gives every layer hour by hour at any map point (the site by
default), with the Sun and the Moon. Nothing here moves anything; it only reads the internet through netguard.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from . import astro

log = logging.getLogger(__name__)

GEOMET = "https://geo.weather.gc.ca/geomet"
UA = {"User-Agent": "AstroCave forecast map"}
HOURS = 48
LONG_HOURS = 168
SAT_HOURS = 3
REFRESH_S = 1800
W, H = 900, 600
UPSCALE = 2
OUT_W = 1350   # pictures are drawn 1.5x the map's width (smooth when zoomed, small to send)
# The map can be moved beyond the site's box: a fixed
# North America picture per hour for the layers a viewer opens (never derived from the site), 0.1 deg a pixel; the sharp
# site-box maps are drawn on top near home. Fetched only for a layer someone looked at in the last WIDE_WANT_H hours.
NA_BOX = (20, 60, -130, -50)
NA_W, NA_H = 800, 400
WIDE_LAYERS = ("cloud", "transp", "seeing", "smoke", "jet", "temp", "dewdep", "wind")
WIDE_WANT_H = 6.0
WIDE_STALE_H = 12.0
STATIC_FM = Path(__file__).parent / "static" / "forecast"
# Street / Topo base: OpenStreetMap / OpenTopoMap tiles, fetched by the rig only
# when the page asks, one at a time, cached a week, re-projected to the map's latitude/longitude grid
TILES = {"osm": ("https://tile.openstreetmap.org/{z}/{x}/{y}.png", 18),
         "topo": ("https://tile.opentopomap.org/{z}/{x}/{y}.png", 17)}
TILE_UA = {"User-Agent": "AstroCave-forecastmap/1.0 (observatory controller; tiles cached a week)"}
TILE_DAYS = 7
_tile_lock = threading.Lock()
STALE_H = {"near": 6.0, "far": 12.0}   # an upcoming frame older than this is fetched again (newer model run)

LAYERS = {
    "cloud": {"cov": "HRDPS.CONTINENTAL_NT", "title": "Cloud cover", "unit": "%", "smooth": 1.2, "size": 1},
    "transp": {"cov": "RDPS_10km_SkyTransparencyIndex", "title": "Transparency", "unit": "1-5", "smooth": 3.5, "size": 2},
    "seeing": {"cov": "RDPS_10km_SeeingIndex", "title": "Seeing", "unit": "1-5", "smooth": 3.5, "size": 2},
    "smoke": {"cov": "RAQDPS.EAtm_PM2.5-WildfireSmokePlume", "title": "Smoke", "unit": "mg/m²", "smooth": 2.5, "size": 2},
    "jet": {"cov": "RDPS_10km_WindSpeed_250mb", "title": "Jet stream", "unit": "kt", "smooth": 3.5, "size": 2},
    "temp": {"cov": "RDPS_10km_AirTemp_2m", "title": "Temperature", "unit": "°F", "smooth": 2.5, "size": 2},
    "dewdep": {"cov": "RDPS_10km_DewPointDepression_2m", "title": "Dew-point spread", "unit": "°F", "smooth": 2.5, "size": 2},
    "wind": {"cov": "RDPS_10km_WindSpeed_10m", "title": "Wind", "unit": "mph", "smooth": 2.5, "size": 2},
    "rdpscloud": {"cov": "RDPS_10km_TotalCloudCover", "title": "RDPS cloud", "unit": "%", "smooth": 3.5, "size": 2,
                  "hidden": True},
    "gdpscloud": {"cov": "GDPS_15km_TotalCloudCover", "title": "GDPS cloud", "unit": "%", "smooth": 4.0, "size": 3,
                  "hidden": True},
    "longrange": {"cov": "GDPS_15km_TotalCloudCover", "title": "Long range cloud (7 days)", "unit": "%", "smooth": 4.0,
                  "size": 3, "hours": LONG_HOURS, "step_h": 3},
}
# NBM, GFS and Kp: the US models' cloud through Open-Meteo (already an allowed site), on a
# 1-degree grid over the same box (grid points only, never the site); NOAA SWPC's planetary Kp forecast for aurora
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
OM_MODELS = {"gfscloud": ("gfs_seamless", "GFS cloud (NOAA)"), "nbmcloud": ("ncep_nbm_conus", "NBM cloud (NOAA)")}
OM_STEP = 1.0
OM_EVERY_H = 6.0
KP_URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json"
KP_EVERY_H = 3.0
AGREE = ("cloud", "rdpscloud", "gdpscloud", "gfscloud", "nbmcloud")
SAT = "GOES-East_1km_DayCloudType-NightMicrophysics"
ORDER = ["cloud", "agree", "gfscloud", "nbmcloud", "transp", "seeing", "smoke", "jet", "temp", "dewdep", "wind",
         "longrange", "sat", "lp"]
TITLES = {**{k: v["title"] for k, v in LAYERS.items()}, "agree": "Model agreement (cloud)", "sat": "Satellite",
          "lp": "Light pollution", **{k: v[1] for k, v in OM_MODELS.items()}}


def box_around(lat: float, lon: float) -> tuple[int, int, int, int]:
    """(lat0, lat1, lon0, lon1): about 6 deg either side, edges on whole degrees (the site itself never leaves)."""
    lon = lon - 360.0 if lon > 180 else lon
    return math.floor(lat - 6), math.ceil(lat + 6), math.floor(lon - 9), math.ceil(lon + 9)


FETCH_GAP_S = 0.8   # GeoMet answers "429 Too Many Requests" to back-to-back fetches: one at a time, spaced
_fetch_lock = threading.Lock()
_last_fetch = [0.0]


def _get(url: str, timeout: int = 90) -> bytes:
    """One GeoMet request, spaced from the last; a 429 waits a minute (then two) and tries again."""
    import urllib.error  # noqa: PLC0415
    for attempt in range(3):
        with _fetch_lock:
            wait = FETCH_GAP_S - (time.monotonic() - _last_fetch[0])
            if wait > 0:
                time.sleep(wait)
            _last_fetch[0] = time.monotonic()
            try:
                return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
            except urllib.error.HTTPError as exc:
                if exc.code != 429 or attempt == 2:
                    raise
        time.sleep(60 * (attempt + 1))
    raise RuntimeError("GeoMet kept answering 429")


def read_tiff(data: bytes) -> np.ndarray:
    """A GeoMet single-band float GeoTIFF as a float32 array (Pillow; no tifffile on the rigs)."""
    from PIL import Image  # noqa: PLC0415
    if not data.startswith((b"II", b"MM")):
        raise RuntimeError(re.sub(r"<[^>]+>", " ", data.decode("utf-8", "replace"))[:200])
    im = Image.open(io.BytesIO(data))
    return np.asarray(im, dtype=np.float32)


def wcs(cov: str, box, when: str | None, w: int = W, h: int = H, get=_get) -> np.ndarray:
    lat0, lat1, lon0, lon1 = box
    q = (f"{GEOMET}?service=WCS&version=2.0.1&request=GetCoverage&coverageid={cov}&subsettingcrs=EPSG:4326"
         f"&outputcrs=EPSG:4326&subset=lat({lat0},{lat1})&subset=lon({lon0},{lon1})"
         f"&scalesize=lon({w}),lat({h})&format=image/tiff" + (f"&time={when}" if when else ""))
    return read_tiff(get(q))


def times_of(cov: str, get=_get) -> list[str]:
    x = get(f"{GEOMET}?service=WMS&version=1.3.0&request=GetCapabilities&layer={cov}", 60).decode("utf-8", "replace")
    m = re.search(r'<Dimension name="time"[^>]*>([^<]+)</Dimension>', x)
    if not m:
        return []
    v = m.group(1).strip()
    if "/" in v and "," not in v:
        a, b, step = v.split("/")
        t0 = datetime.fromisoformat(a.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(b.replace("Z", "+00:00"))
        mins = int(re.sub(r"\D", "", step)) * (60 if step.endswith("H") else 1)
        out, t = [], t0
        while t <= t1:
            out.append(t.strftime("%Y-%m-%dT%H:%M:%SZ"))
            t += timedelta(minutes=mins)
        return out
    return [s.strip() for s in v.split(",")]


# ------------------------------------------------------------------ values in the units shown
def to_shown(layer: str, v: float) -> float:
    if layer in ("temp",):
        return v * 9 / 5 + 32
    if layer == "dewdep":
        return v * 9 / 5
    if layer == "wind":
        return v * 2.23694   # m/s (GeoMet: the 250 mb jet peaks ~75, i.e. m/s) -> mph
    if layer == "jet":
        return v * 1.94384
    return v


# ------------------------------------------------------------------ colours
def smooth(g: np.ndarray, sigma: float, up: int = UPSCALE) -> np.ndarray:
    from scipy import ndimage  # noqa: PLC0415
    ok = np.isfinite(g) & (g > -1e20)
    v = np.where(ok, g, 0.0).astype(np.float32)
    w = ndimage.gaussian_filter(ok.astype(np.float32), sigma)
    sm = ndimage.gaussian_filter(v, sigma) / np.maximum(w, 1e-6)
    sm[w < 0.2] = np.nan
    out = ndimage.zoom(np.nan_to_num(sm, nan=-999), up, order=3)
    out[ndimage.zoom((w < 0.2).astype(np.float32), up, order=0) > 0.5] = np.nan
    return out


PAL5 = np.array([(200, 40, 40), (230, 140, 40), (220, 210, 60), (90, 190, 90), (40, 120, 220)], np.float32)


def _ramp(x: np.ndarray, pal: np.ndarray) -> np.ndarray:
    n = len(pal) - 1
    x = np.clip(x, 0, 1) * n
    i0 = np.floor(x).astype(np.int32).clip(0, n - 1)
    f = (x - i0)[..., None]
    return pal[i0] * (1 - f) + pal[i0 + 1] * f


def rgba(layer: str, g: np.ndarray, size_up: int = UPSCALE, spread: np.ndarray | None = None) -> np.ndarray:
    cfg = LAYERS.get(layer, {"smooth": 0.8 if layer in OM_MODELS else 3.0})
    g = smooth(g, cfg.get("smooth", 2.0), size_up)
    out = np.zeros(g.shape + (4,), np.uint8)
    ok = np.isfinite(g) & (g > -500)
    if layer in ("cloud", "longrange", "rdpscloud", "gdpscloud", "gfscloud", "nbmcloud"):
        v = np.clip(np.nan_to_num(g / 100.0), 0, 1)   # empty points (outside a model) are transparent
        out[..., 0:3] = (200 + 55 * v)[..., None].astype(np.uint8)
        out[..., 3] = np.where(ok, (v ** 0.8) * 235, 0).astype(np.uint8)
    elif layer == "agree":   # mean cloud, tinted orange where the models disagree (spread >= 30 %)
        v = np.clip(g / 100.0, 0, 1)
        s = np.clip((smooth(spread, 3.0, size_up) - 30) / 50.0, 0, 1) if spread is not None else np.zeros_like(v)
        s = np.nan_to_num(s)
        out[..., 0] = (200 + 55 * v).astype(np.uint8)
        out[..., 1] = (200 + 55 * v - 90 * s).clip(0, 255).astype(np.uint8)
        out[..., 2] = (200 + 55 * v - 170 * s).clip(0, 255).astype(np.uint8)
        out[..., 3] = np.where(ok, np.maximum(v ** 0.8, 0.55 * s) * 235, 0).astype(np.uint8)
    elif layer in ("seeing", "transp"):
        rgb = _ramp((np.nan_to_num(g, nan=1.0) - 1.0) / 4.0, PAL5)
        out[..., 0:3] = rgb.astype(np.uint8)
        out[..., 3] = np.where(ok & (g >= 0.5), 150, 0).astype(np.uint8)
    elif layer == "jet":
        kt = g * 1.94384
        v = np.clip((kt - 40) / 120.0, 0, 1)
        out[..., 0] = (60 + 195 * v).astype(np.uint8)
        out[..., 1] = (90 * (1 - v)).astype(np.uint8)
        out[..., 2] = (200 * (1 - v)).astype(np.uint8)
        out[..., 3] = np.where(ok & (kt > 40), 60 + 150 * v, 0).astype(np.uint8)
    elif layer == "smoke":   # vertically integrated smoke: light haze to dense
        v = np.clip(np.log10(np.maximum(g, 1e-6) / 5.0 + 1) / 2.0, 0, 1)
        out[..., 0] = (150 + 80 * v).astype(np.uint8)
        out[..., 1] = (120 - 40 * v).astype(np.uint8)
        out[..., 2] = (60 - 30 * v).clip(0, 255).astype(np.uint8)
        out[..., 3] = np.where(ok & (g > 2.0), 40 + 190 * v, 0).astype(np.uint8)
    elif layer == "temp":   # -10 F (purple) .. 90 F (red)
        f = g * 9 / 5 + 32
        pal = np.array([(120, 60, 200), (40, 100, 230), (40, 190, 200), (90, 200, 90), (230, 200, 60), (230, 80, 40)],
                       np.float32)
        out[..., 0:3] = _ramp((f + 10) / 100.0, pal).astype(np.uint8)
        out[..., 3] = np.where(ok, 140, 0).astype(np.uint8)
    elif layer == "dewdep":   # spread 0 F (wet: dew, fog) red .. 20 F+ (dry) blue
        f = g * 9 / 5
        pal = np.array([(220, 40, 40), (230, 150, 40), (220, 210, 60), (90, 190, 90), (40, 120, 220)], np.float32)
        out[..., 0:3] = _ramp(f / 20.0, pal).astype(np.uint8)
        out[..., 3] = np.where(ok, 140, 0).astype(np.uint8)
    elif layer == "wind":   # 0 mph calm blue .. 30 mph+ red
        mph = g * 2.23694
        pal = np.array([(40, 120, 220), (90, 190, 90), (220, 210, 60), (230, 140, 40), (200, 40, 40)], np.float32)
        out[..., 0:3] = _ramp(mph / 30.0, pal).astype(np.uint8)
        out[..., 3] = np.where(ok, 140, 0).astype(np.uint8)
    return out


def png(a: np.ndarray, colours: int = 0) -> bytes:
    """A picture as PNG (``colours``: a palette of that many, for flat pictures like the base map)."""
    from PIL import Image  # noqa: PLC0415
    im = Image.fromarray(a, "RGBA")
    if colours:
        im = im.quantize(colors=colours, method=Image.Quantize.FASTOCTREE)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def webp(a: np.ndarray) -> bytes:
    """A smooth field as lossless WebP (a 128-colour palette shows contour bands, lossy WebP blurs the
    cloud edges; lossless keeps every shade at about 70 % of a full-colour PNG)."""
    from PIL import Image  # noqa: PLC0415
    buf = io.BytesIO()
    Image.fromarray(a, "RGBA").save(buf, "WEBP", lossless=True, method=4)
    return buf.getvalue()


def up_for(g: np.ndarray) -> float:
    return OUT_W / g.shape[1]


# ------------------------------------------------------------------ Sun and Moon at the site
def sky_hours(lat: float, lon: float, start: datetime, hours: int) -> dict:
    """Hourly Sun and Moon altitude, the Moon's light, and the rise/set times (5-minute search) over ``hours``."""
    lon_e = lon - 360.0 if lon > 180 else lon

    def sun_alt(t):
        ra, dec = astro.sun_radec(t)
        return astro.altaz(astro.hour_angle(t, lon_e, ra), dec, lat)[0]

    def moon_alt(t):
        m = astro.moon(t)
        ra, dec = astro.topocentric(m["ra"], m["dec"], m["parallax_deg"], lat, lon_e, t)
        return astro.altaz(astro.hour_angle(t, lon_e, ra), dec, lat)[0], m

    rows, events = {}, []
    prev = None
    t = start.replace(minute=0, second=0, microsecond=0)
    end = t + timedelta(hours=hours)
    while t <= end:
        sa = sun_alt(t)
        ma, m = moon_alt(t)
        if t.minute == 0:
            dark = ("day" if sa > -0.83 else "civil" if sa > -6 else "nautical" if sa > -12 else
                    "astronomical" if sa > -18 else "night")
            rows[t.strftime("%Y-%m-%dT%H")] = {"sun_alt": round(sa, 1), "moon_alt": round(ma, 1),
                                                "moon_lit": round(m["illumination"] * 100), "dark": dark}
        if prev is not None:
            psa, pma = prev
            for name, a0, a1, lim in (("sunset", psa, sa, -0.83), ("moonset", pma, ma, 0.13),
                                      ("astronomical dusk", psa, sa, -18.0)):
                if a0 >= lim > a1:
                    events.append({"utc": t.strftime("%Y-%m-%dT%H:%MZ"), "what": name})
            for name, a0, a1, lim in (("sunrise", psa, sa, -0.83), ("moonrise", pma, ma, 0.13),
                                      ("astronomical dawn", psa, sa, -18.0)):
                if a0 < lim <= a1:
                    events.append({"utc": t.strftime("%Y-%m-%dT%H:%MZ"), "what": name})
        prev = (sa, ma)
        t += timedelta(minutes=5)
    m = astro.moon(start)
    return {"rows": rows, "events": events,
            "moon": {"lit_pct": round(m["illumination"] * 100), "waxing": bool(m["waxing"]),
                     "phase": _phase(m["illumination"], m["waxing"])}}


def _phase(lit: float, waxing: bool) -> str:
    if lit < 0.03:
        return "new Moon"
    if lit > 0.97:
        return "full Moon"
    if abs(lit - 0.5) < 0.07:
        return "first quarter" if waxing else "last quarter"
    return ("waxing " if waxing else "waning ") + ("crescent" if lit < 0.5 else "gibbous")


# ------------------------------------------------------------------ street / topo base
def _mx(lon, z):
    return (np.asarray(lon, dtype=float) + 180.0) / 360.0 * 256 * 2 ** z


def _my(lat, z):
    r = np.radians(np.clip(np.asarray(lat, dtype=float), -85.0, 85.0))
    return (1 - np.log(np.tan(r) + 1 / np.cos(r)) / math.pi) / 2 * 256 * 2 ** z


def street(tile_dir: Path, style: str, lat0: float, lat1: float, lon0: float, lon1: float, w: int, h: int,
           fetch=None) -> bytes:
    """The view (a lat/lon box) as a w x h PNG from the tiles, re-projected to lat/lon (at most 64 tiles a picture)."""
    from PIL import Image  # noqa: PLC0415
    if style not in TILES:
        raise ValueError("no such base")
    w, h = max(64, min(int(w), 1800)), max(64, min(int(h), 1200))
    lat0, lat1 = max(-85.0, min(lat0, lat1)), min(85.0, max(lat0, lat1))
    lon0, lon1 = max(-180.0, min(lon0, lon1)), min(180.0, max(lon0, lon1))
    if lat1 - lat0 < 1e-4 or lon1 - lon0 < 1e-4:
        raise ValueError("empty view")
    z = int(max(1, min(TILES[style][1], math.floor(math.log2(w * 360.0 / (256 * (lon1 - lon0)))))))
    while z > 1:
        nx = int(_mx(lon1, z) // 256) - int(_mx(lon0, z) // 256) + 1
        ny = int(_my(lat0, z) // 256) - int(_my(lat1, z) // 256) + 1
        if nx * ny <= 64:
            break
        z -= 1
    tx0, tx1 = int(_mx(lon0, z) // 256), int(_mx(lon1, z) // 256)
    ty0, ty1 = int(_my(lat1, z) // 256), int(_my(lat0, z) // 256)

    def tile(x: int, y: int):
        p = tile_dir / style / str(z) / str(x) / f"{y}.png"
        if not (p.exists() and time.time() - p.stat().st_mtime < TILE_DAYS * 86400):
            url = TILES[style][0].format(z=z, x=x, y=y)
            with _tile_lock:   # one at a time: light use, as the tile servers ask
                data = fetch(url) if fetch else urllib.request.urlopen(
                    urllib.request.Request(url, headers=TILE_UA), timeout=30).read()
            if not data.startswith(b"\x89PNG") and not data.startswith(b"\xff\xd8"):
                raise RuntimeError("not a map tile")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        return Image.open(p).convert("RGB")

    mosaic = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (40, 44, 52))
    n = 2 ** z
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            if 0 <= ty < n:
                try:
                    mosaic.paste(tile(tx % n, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
                except Exception:  # noqa: BLE001 - a missing tile stays blank
                    pass
    m = np.asarray(mosaic)
    lons = lon0 + (np.arange(w) + 0.5) / w * (lon1 - lon0)
    lats = lat1 - (np.arange(h) + 0.5) / h * (lat1 - lat0)
    xs = np.clip((_mx(lons, z) - tx0 * 256).astype(int), 0, m.shape[1] - 1)
    ys = np.clip((_my(lats, z) - ty0 * 256).astype(int), 0, m.shape[0] - 1)
    buf = io.BytesIO()
    Image.fromarray(m[ys[:, None], xs[None, :]]).save(buf, "PNG")
    return buf.getvalue()


def wide_times(ts: list[str], now: datetime) -> list[str]:
    """The North America frames: from the hour before now, hourly for a day, then every 3 hours to HOURS."""
    out = []
    for t in ts:
        v = datetime.fromisoformat(t.replace("Z", "+00:00"))
        ahead = (v - now).total_seconds() / 3600
        if ahead < -1 or ahead > HOURS:
            continue
        if ahead <= 24 or v.hour % 3 == 0:
            out.append(t)
    return out


# ------------------------------------------------------------------ the service
class ForecastMap:
    def __init__(self, state_dir: Path, site: Callable[[], tuple[float, float]], get=_get,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.dir = Path(state_dir) / "forecastmap"
        self.site_fn, self.get, self.clock = site, get, clock
        self.site: tuple[float, float] | None = None
        self.box: tuple[int, int, int, int] | None = None
        self.frames: dict[str, list[str]] = {}
        self.fetched: dict[str, str] = {}
        # running: a refresh is under way (the page follows it, so a fetch never looks like nothing happened); new: maps fetched by the last refresh (0 = no newer model run yet)
        self.state = {"updated": "", "error": "", "busy": "", "enabled": True, "running": False, "new": 0}
        self.wide: dict[str, list[str]] = {}          # layer -> North America frames on disk
        self.wide_want: dict[str, float] = {}         # layer -> when a viewer last asked (monotonic)
        self.wide_busy = ""
        self._wide_thread: threading.Thread | None = None
        self._wide_idle = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.settings_file = self.dir / "settings.json"
        try:
            self.state["enabled"] = bool(json.loads(self.settings_file.read_text()).get("enabled", True))
        except (OSError, ValueError):
            pass

    # ------------------------------------------------------------ where
    def _where(self) -> bool:
        try:
            lat, lon = self.site_fn()
        except Exception as exc:  # noqa: BLE001 - no mount/GPS yet: try again later
            self.state["error"] = f"the site is not known yet ({exc})"[:200]
            return False
        self.site = (float(lat), float(lon))
        self.box = box_around(*self.site)
        return True

    def site_xy(self) -> tuple[float, float]:
        lat0, lat1, lon0, lon1 = self.box
        lon = self.site[1] - 360.0 if self.site[1] > 180 else self.site[1]
        return (lon - lon0) / (lon1 - lon0) * W, (lat1 - self.site[0]) / (lat1 - lat0) * H

    def _path(self, layer: str, t: str, ext: str = ".npy") -> Path:
        return self.dir / layer / (t.replace(":", "") + ext)

    # ------------------------------------------------------------ fetching
    def _due(self, p: Path, t: str, now: datetime) -> bool:
        if not p.exists():
            return True
        valid = datetime.fromisoformat(t.replace("Z", "+00:00"))
        if valid < now:
            return False   # the past does not change
        age_h = (time.time() - p.stat().st_mtime) / 3600
        return age_h > (STALE_H["near"] if valid - now < timedelta(hours=24) else STALE_H["far"])

    def refresh(self) -> None:
        if not self.state["enabled"] or not self._where():
            return
        self.state.update(running=True)
        try:
            self._refresh()
        finally:
            self.state.update(running=False, busy="")

    def _refresh(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        now = self.clock()
        self._new = 0
        self._base()
        for layer, cfg in LAYERS.items():
            if self._stop.is_set():
                return
            try:
                hours = cfg.get("hours", HOURS)
                step = cfg.get("step_h", 1)
                ts = [t for t in times_of(cfg["cov"], self.get)
                      if now - timedelta(hours=1) <= datetime.fromisoformat(t.replace("Z", "+00:00")) <= now + timedelta(hours=hours)
                      and datetime.fromisoformat(t.replace("Z", "+00:00")).hour % step == 0]
            except Exception as exc:  # noqa: BLE001
                self.state["error"] = f"{layer}: {exc}"[:200]
                continue
            (self.dir / layer).mkdir(exist_ok=True)
            have = []
            k = cfg.get("size", 1)
            for t in ts:
                if self._stop.is_set():
                    return
                p = self._path(layer, t)
                if self._due(p, t, now):
                    with self._lock:
                        self.state["busy"] = f"{cfg['title']} {t[5:16]}"
                    try:
                        g = wcs(cfg["cov"], self.box, t, W // k, H // k, self.get)
                        np.save(p, g.astype(np.float16))
                        self._new += 1
                        if not cfg.get("hidden"):
                            p.with_suffix(".webp").write_bytes(webp(rgba(layer, g, up_for(g))))
                    except Exception as exc:  # noqa: BLE001
                        self.state["error"] = f"{layer} {t}: {exc}"[:200]
                        if not p.exists():
                            continue
                elif not cfg.get("hidden") and not p.with_suffix(".webp").exists():   # numbers kept, picture to draw
                    try:
                        p.with_suffix(".webp").write_bytes(webp(rgba(layer, np.load(p).astype(np.float32),
                                                                     up_for(np.load(p)))))
                    except Exception as exc:  # noqa: BLE001
                        self.state["error"] = f"{layer} {t} redraw: {exc}"[:200]
                have.append(t)
            with self._lock:
                self.frames[layer] = have
                self.fetched[layer] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        self._open_meteo(now)
        self._kp(now)
        self._agreement()
        self._satellite(now)
        self._prune()
        self._prune_tiles()
        with self._lock:
            self.state.update(updated=now.strftime("%Y-%m-%dT%H:%M:%SZ"), busy="", new=self._new)

    def _open_meteo(self, now: datetime) -> None:
        """GFS and NBM cloud for the next HOURS hours on a 1-degree grid over the box (several points per request)."""
        stamp = self.dir / "openmeteo.json"
        try:
            last = json.loads(stamp.read_text())
        except (OSError, ValueError):
            last = {}
        lat0, lat1, lon0, lon1 = self.box
        lats = np.arange(lat1, lat0 - 1e-6, -OM_STEP)   # north first: image rows
        lons = np.arange(lon0, lon1 + 1e-6, OM_STEP)
        pts = [(la, lo) for la in lats for lo in lons]
        for layer, (model, title) in OM_MODELS.items():
            (self.dir / layer).mkdir(exist_ok=True)
            if time.time() - float(last.get(layer, 0)) < OM_EVERY_H * 3600 and self.frames.get(layer):
                continue
            with self._lock:
                self.state["busy"] = title
            series: dict[str, np.ndarray] = {}
            # Open-Meteo refuses a whole request ("No data is available for this location") when one point
            # is outside a regional model (NBM: the United States). The points it covers are found once by halving
            # refused batches, kept in <layer>/covered.json, and only those are asked for afterwards.
            mask_f = self.dir / layer / "covered.json"
            try:
                mask = json.loads(mask_f.read_text())
                if mask.get("box") != list(self.box):
                    mask = None
            except (OSError, ValueError):
                mask = None
            idx = [j for j in range(len(pts)) if mask is None or j in set(mask["points"])]
            covered: list[int] = []

            def ask(js: list[int]) -> None:
                q = (f"{OPEN_METEO}?latitude={','.join(f'{pts[j][0]:g}' for j in js)}"
                     f"&longitude={','.join(f'{pts[j][1]:g}' for j in js)}&hourly=cloud_cover&models={model}"
                     f"&forecast_hours={HOURS}&timezone=GMT")
                try:
                    d = json.loads(self.get(q, 90))
                except Exception as exc:  # noqa: BLE001
                    if "400" in str(exc) and len(js) > 1:
                        ask(js[: len(js) // 2])
                        ask(js[len(js) // 2:])
                        return
                    if "400" in str(exc):
                        return   # this one point is outside the model
                    raise
                d = d if isinstance(d, list) else [d]
                for j, one in zip(js, d):
                    covered.append(j)
                    h = one.get("hourly") or {}
                    vals = h.get("cloud_cover") or h.get(f"cloud_cover_{model}") or []
                    for t, v in zip(h.get("time") or [], vals):
                        key = t[:13] + ":00:00Z"
                        g = series.setdefault(key, np.full((len(lats), len(lons)), np.nan, np.float32))
                        g[j // len(lons), j % len(lons)] = np.nan if v is None else float(v)
            try:
                for i in range(0, len(idx), 90):
                    ask(idx[i:i + 90])
            except Exception as exc:  # noqa: BLE001
                self.state["error"] = f"{title}: {exc}"[:200]
                continue
            if mask is None:
                mask_f.write_text(json.dumps({"box": list(self.box), "points": sorted(covered)}))
            have = []
            for t in sorted(series):
                g = series[t]
                if datetime.fromisoformat(t.replace("Z", "+00:00")) < now - timedelta(hours=1):
                    continue   # the same window as the GeoMet layers
                if not np.isfinite(g).any():
                    continue   # NBM: outside its (CONUS) area
                p = self._path(layer, t)
                np.save(p, g.astype(np.float16))
                p.with_suffix(".webp").write_bytes(webp(rgba(layer, g, up_for(g))))
                have.append(t)
            last[layer] = time.time()
            with self._lock:
                self.frames[layer] = have
                self.fetched[layer] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        stamp.write_text(json.dumps(last))

    def _kp(self, now: datetime) -> None:
        """NOAA SWPC's planetary Kp, observed and forecast (3-hour steps, about 3 days ahead)."""
        f = self.dir / "kp.json"
        if f.exists() and time.time() - f.stat().st_mtime < KP_EVERY_H * 3600:
            return
        try:
            rows = json.loads(self.get(KP_URL, 60))
            out = [{"utc": r["time_tag"][:19] + "Z", "kp": float(r["kp"]), "kind": r.get("observed", ""),
                    "scale": r.get("noaa_scale")} for r in rows if isinstance(r, dict) and r.get("kp") is not None]
            f.write_text(json.dumps(out))
            with self._lock:
                self.fetched["kp"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception as exc:  # noqa: BLE001
            self.state["error"] = f"Kp: {exc}"[:200]

    def kp(self) -> list[dict]:
        try:
            return json.loads((self.dir / "kp.json").read_text())
        except (OSError, ValueError):
            return []

    def _base(self) -> None:
        base = self.dir / "base.png"
        if base.exists():
            return
        try:
            g = wcs("HRDPS.CONTINENTAL_MGB", self.box, None, W, H, self.get)
        except Exception as exc:  # noqa: BLE001
            self.state["error"] = f"base map: {exc}"[:200]
            return
        from scipy import ndimage  # noqa: PLC0415
        land = np.clip(ndimage.zoom(ndimage.gaussian_filter(np.nan_to_num(g), 0.8), UPSCALE, order=3), 0, 1)
        a = np.zeros(land.shape + (4,), np.uint8)
        a[..., 0], a[..., 1], a[..., 2], a[..., 3] = 14 + 26 * land, 24 + 28 * land, 48 + 10 * land, 255
        base.write_bytes(png(a, 64))

    def _grid(self, layer: str, t: str, shape: tuple[int, int]) -> np.ndarray | None:
        try:
            g = np.load(self._path(layer, t)).astype(np.float32)
        except (OSError, ValueError):
            return None
        if g.shape != shape:
            from scipy import ndimage  # noqa: PLC0415
            g = ndimage.zoom(g, (shape[0] / g.shape[0], shape[1] / g.shape[1]), order=1)
        return g

    def _agreement(self) -> None:
        """The three Canadian models' cloud at each hour they share: mean, and spread (max - min) for the tint."""
        # GDPS is 3-hourly: an hour without GDPS uses the two others
        hours = sorted(set(self.frames.get("cloud", [])) & set(self.frames.get("rdpscloud", [])))
        (self.dir / "agree").mkdir(exist_ok=True)
        done = []
        shape = (H // 2, W // 2)
        for t in hours:
            p = self._path("agree", t, ".webp")
            src = [self._path(k, t) for k in AGREE if t in self.frames.get(k, [])]
            if p.exists() and all(s.exists() and s.stat().st_mtime <= p.stat().st_mtime for s in src):
                done.append(t)
                continue
            gs = [g for g in (self._grid(k, t, shape) for k in AGREE if t in self.frames.get(k, [])) if g is not None]
            if len(gs) < 2:
                continue
            st = np.stack(gs)
            mean, spread = np.nanmean(st, 0), np.nanmax(st, 0) - np.nanmin(st, 0)
            np.save(self._path("agree", t), np.stack([mean, spread]).astype(np.float16))
            p.write_bytes(webp(rgba("agree", mean, up_for(mean), spread)))
            done.append(t)
        with self._lock:
            self.frames["agree"] = done

    def _satellite(self, now: datetime) -> None:
        try:
            ts = [t for t in times_of(SAT, self.get)
                  if datetime.fromisoformat(t.replace("Z", "+00:00")) >= now - timedelta(hours=SAT_HOURS)]
        except Exception as exc:  # noqa: BLE001
            self.state["error"] = f"satellite: {exc}"[:200]
            return
        (self.dir / "sat").mkdir(exist_ok=True)
        lat0, lat1, lon0, lon1 = self.box
        have = []
        for t in ts:
            p = self._path("sat", t, ".png")
            if not p.exists():
                q = (f"{GEOMET}?service=WMS&version=1.3.0&request=GetMap&layers={SAT}&styles=&crs=EPSG:4326"
                     f"&bbox={lat0},{lon0},{lat1},{lon1}&width={W}&height={H}&format=image/png&transparent=true&time={t}")
                try:
                    p.write_bytes(self.get(q))
                except Exception as exc:  # noqa: BLE001
                    self.state["error"] = f"satellite {t}: {exc}"[:200]
                    continue
            have.append(t)
        with self._lock:
            self.frames["sat"] = have

    def _prune(self) -> None:
        cut = time.time() - 2 * 86400
        for d in self.dir.glob("*/"):
            for f in d.iterdir():
                try:
                    if f.is_file() and f.stat().st_mtime < cut:
                        f.unlink()
                except OSError:
                    pass

    # ------------------------------------------------------------ the page
    def info(self) -> dict:
        with self._lock:
            out = {"frames": {k: list(v) for k, v in self.frames.items() if not LAYERS.get(k, {}).get("hidden")},
                   "state": dict(self.state), "fetched": dict(self.fetched), "w": W, "h": H,
                   "layers": [{"key": k, "title": TITLES[k]} for k in ORDER],
                   "lp": (self.dir / "data" / "lp.png").exists(),
                   "models": [{"layer": k, "title": v["title"], "coverage": v["cov"], "fetched": self.fetched.get(k, ""),
                               "hours": len(self.frames.get(k, []))} for k, v in LAYERS.items()]
                   + [{"layer": k, "title": t, "coverage": f"Open-Meteo {m}", "fetched": self.fetched.get(k, ""),
                       "hours": len(self.frames.get(k, []))} for k, (m, t) in OM_MODELS.items()]
                   + [{"layer": "kp", "title": "Kp index (aurora)", "coverage": "NOAA SWPC planetary K forecast",
                       "fetched": self.fetched.get("kp", ""), "hours": len(self.kp())}]}
        if self.box:
            sx, sy = self.site_xy()
            out.update(box=list(self.box), site_xy=[round(sx, 1), round(sy, 1)])
        out.update(na_box=list(NA_BOX), wide_layers=list(WIDE_LAYERS), wide_busy=self.wide_busy,
                   wide={k: list(v) for k, v in self.wide.items()}, bases=["terrain", "plain", *TILES])
        return out

    def image(self, layer: str, t: str | None) -> Path | None:
        if layer in ("na_relief",):
            p = STATIC_FM / "na_relief.png"
        elif layer.startswith("na_") and layer[3:] in WIDE_LAYERS and t and re.fullmatch(r"[0-9T:\-Z]+", t):
            p = self.dir / "wide" / layer[3:] / (t.replace(":", "") + ".webp")
        elif layer in ("base",):
            p = self.dir / "base.png"
        elif layer in ("lp", "lpkey", "relief"):
            p = self.dir / "data" / f"{layer}.png"
        elif re.fullmatch(r"[a-z]+", layer or "") and t and re.fullmatch(r"[0-9T:\-Z]+", t):
            p = self._path(layer, t, ".webp")
            if not p.exists():
                p = self._path(layer, t, ".png")   # the satellite (as the WMS sends it)
        else:
            return None
        return p if p.exists() else None

    def region(self) -> Path | None:
        p = self.dir / "data" / "ne_region.json"
        return p if p.exists() else None

    def point(self, lat: float | None = None, lon: float | None = None) -> dict:
        """Every layer hour by hour at a point (the site by default), with the Sun and the Moon there."""
        if self.box is None and not self._where():
            return {"rows": [], "site": True}
        site = lat is None or lon is None
        lat = self.site[0] if site else float(lat)
        lon = self.site[1] if site else float(lon)
        lon_w = lon - 360.0 if lon > 180 else lon
        lat0, lat1, lon0, lon1 = self.box
        rows: dict[str, dict] = {}
        if lat0 <= lat <= lat1 and lon0 <= lon_w <= lon1:
            # the panel is the next HOURS hours: the 7-day outlook is the map's (its hours past 48 h would be empty
            # columns: e.g. 89 of them)
            for layer in [k for k in LAYERS if k not in ("gdpscloud", "longrange")] + list(OM_MODELS) + ["agree"]:
                for t in self.frames.get(layer, []):
                    try:
                        g = np.load(self._path(layer, t))
                    except (OSError, ValueError):
                        continue
                    if layer == "agree":
                        g = g[1]   # the spread
                    gy, gx = g.shape
                    x = min(gx - 1, max(0, int((lon_w - lon0) / (lon1 - lon0) * gx)))
                    y = min(gy - 1, max(0, int((lat1 - lat) / (lat1 - lat0) * gy)))
                    v = float(g[y, x])
                    if not math.isfinite(v) or v < -1e20:
                        continue
                    r = rows.setdefault(t[:13], {"utc": t[:13] + ":00Z"})
                    key = "spread" if layer == "agree" else layer
                    r[key] = round(to_shown(layer, v), 1 if layer in ("seeing", "transp") else 0)
        elif NA_BOX[0] <= lat <= NA_BOX[1] and NA_BOX[2] <= lon_w <= NA_BOX[3]:
            # outside the site's box: the North America grids that viewers have opened
            for layer in WIDE_LAYERS:
                for t in self.wide.get(layer, []):
                    try:
                        g = np.load(self.dir / "wide" / layer / (t.replace(":", "") + ".npy"))
                    except (OSError, ValueError):
                        continue
                    gy, gx = g.shape
                    x = min(gx - 1, max(0, int((lon_w - NA_BOX[2]) / (NA_BOX[3] - NA_BOX[2]) * gx)))
                    y = min(gy - 1, max(0, int((NA_BOX[1] - lat) / (NA_BOX[1] - NA_BOX[0]) * gy)))
                    v = float(g[y, x])
                    if not math.isfinite(v) or v < -1e20:
                        continue
                    r = rows.setdefault(t[:13], {"utc": t[:13] + ":00Z"})
                    r[layer] = round(to_shown(layer, v), 1 if layer in ("seeing", "transp") else 0)
        kp = self.kp()   # each Kp value holds for its 3-hour block
        for k, r in rows.items():
            t = datetime.fromisoformat(r["utc"].replace("Z", "+00:00"))
            for e in kp:
                t0 = datetime.fromisoformat(e["utc"].replace("Z", "+00:00"))
                if t0 <= t < t0 + timedelta(hours=3):
                    r["kp"] = e["kp"]
                    break
        start = self.clock()
        sky = sky_hours(lat, lon, start - timedelta(hours=1), HOURS + 2)
        for k, s in sky["rows"].items():
            if k in rows:
                rows[k].update(s)
        return {"rows": [rows[k] for k in sorted(rows)], "site": site, "events": sky["events"], "moon": sky["moon"],
                "where": None if site else [round(lat, 2), round(lon_w, 2)]}

    # ------------------------------------------------------------ North America (on demand)
    def want_wide(self, layer: str) -> dict:
        """A viewer opened the wide map on this layer: fetch its North America frames (in the background) if due."""
        if layer not in WIDE_LAYERS:
            return {"ok": False, "frames": []}
        self.wide_want[layer] = time.monotonic()
        if not self.wide.get(layer):
            self._wide_scan(layer)
        if self.state["enabled"] and (self._wide_thread is None or not self._wide_thread.is_alive()):
            self._wide_thread = threading.Thread(target=self._wide_loop, name="forecast-map-wide", daemon=True)
            self._wide_thread.start()
        alive = self._wide_thread is not None and self._wide_thread.is_alive()
        # busy while the fetch thread is on a pass (not while it sleeps between passes), so the page keeps following
        return {"ok": True, "frames": list(self.wide.get(layer, [])), "busy": self.wide_busy or ("starting" if alive and
                                                                                                  not self._wide_idle else "")}

    def _wide_scan(self, layer: str) -> None:
        d = self.dir / "wide" / layer
        now = self.clock() - timedelta(hours=1)
        ts = []
        for f in sorted(d.glob("*.webp")) if d.exists() else []:
            t = f.stem[:13] + ":" + f.stem[13:15] + ":" + f.stem[15:]   # 2026-12-08T070000Z -> 2026-12-08T07:00:00Z
            try:
                if datetime.fromisoformat(t.replace("Z", "+00:00")) >= now:
                    ts.append(t)
            except ValueError:
                continue
        self.wide[layer] = ts

    def _wide_loop(self) -> None:
        """Every wanted layer, then again while anyone still wants one (a fresh model run every few hours)."""
        while not self._stop.is_set():
            live = [k for k, at in self.wide_want.items() if time.monotonic() - at < WIDE_WANT_H * 3600]
            if not live:
                return
            for layer in live:
                try:
                    self._wide_fetch(layer)
                except Exception as exc:  # noqa: BLE001 - the wide map never stops the rig
                    self.state["error"] = f"North America {layer}: {exc}"[:200]
            self.wide_busy = ""
            self._wide_idle = True
            self._stop.wait(REFRESH_S)
            self._wide_idle = False

    def _wide_fetch(self, layer: str) -> None:
        cfg = LAYERS[layer]
        now = self.clock()
        d = self.dir / "wide" / layer
        d.mkdir(parents=True, exist_ok=True)
        have = []
        for t in wide_times(times_of(cfg["cov"], self.get), now):
            if self._stop.is_set():
                return
            p = d / (t.replace(":", "") + ".webp")
            valid = datetime.fromisoformat(t.replace("Z", "+00:00"))
            due = not p.exists() or (valid > now and (time.time() - p.stat().st_mtime) / 3600 > WIDE_STALE_H)
            if due:
                self.wide_busy = f"{cfg['title']} {t[5:16]}"
                try:
                    g = wcs(cfg["cov"], NA_BOX, t, NA_W, NA_H, self.get)
                    np.save(p.with_suffix(".npy"), g.astype(np.float16))
                    p.write_bytes(webp(rgba(layer, g, 2)))
                except Exception as exc:  # noqa: BLE001
                    self.state["error"] = f"North America {layer} {t}: {exc}"[:200]
                    if not p.exists():
                        continue
            have.append(t)
            with self._lock:
                self.wide[layer] = list(have)   # the page sees frames as they come
        cut = time.time() - 2 * 86400
        for f in d.iterdir():
            try:
                if f.stat().st_mtime < cut:
                    f.unlink()
            except OSError:
                pass

    def street(self, style: str, lat0: float, lat1: float, lon0: float, lon1: float, w: int, h: int) -> bytes:
        return street(self.dir / "tiles", style, lat0, lat1, lon0, lon1, w, h)

    def _prune_tiles(self) -> None:
        cut = time.time() - TILE_DAYS * 86400
        for f in (self.dir / "tiles").rglob("*.png") if (self.dir / "tiles").exists() else []:
            try:
                if f.stat().st_mtime < cut:
                    f.unlink()
            except OSError:
                pass

    # ------------------------------------------------------------ running
    def set_enabled(self, on: bool) -> dict:
        self.state["enabled"] = bool(on)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.settings_file.write_text(json.dumps({"enabled": bool(on)}))
        return self.info()

    def refresh_now(self) -> dict:
        """One refresh in the background now (the page's "fetch now"; also where the timed loop is not running)."""
        if self.state.get("running"):
            return {"ok": True, "busy": True, "already": True}   # the timed refresh is under way: the page follows it
        if not getattr(self, "_now_thread", None) or not self._now_thread.is_alive():
            self.state.update(running=True)   # at once, so the page's first look already sees it
            def go() -> None:
                try:
                    self.refresh()
                except Exception as exc:  # noqa: BLE001
                    self.state["error"] = str(exc)[:200]
            self._now_thread = threading.Thread(target=go, name="forecast-map-now", daemon=True)
            self._now_thread.start()
        return {"ok": True, "busy": True}

    def start(self) -> "ForecastMap":
        def loop() -> None:
            self._stop.wait(60)   # let the rig settle after start
            while not self._stop.is_set():
                try:
                    self.refresh()
                except Exception as exc:  # noqa: BLE001 - the map never stops the rig
                    self.state["error"] = str(exc)[:200]
                    log.warning("forecast map: %s", exc)
                self._stop.wait(REFRESH_S)
        threading.Thread(target=loop, name="forecast-map", daemon=True).start()
        return self

    def stop(self) -> None:
        self._stop.set()
