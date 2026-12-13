"""Sky survey pictures, rendered on the Pi from HiPS tiles: the sky map's real-sky layer and the Framing view.

HiPS is the IVOA standard for all-sky imagery (CDS, ESA and others publish surveys in it): the sky is cut into
HEALPix cells, each a 512 px JPEG tile, at "orders" 0, 1, 2, ... each with four times as many tiles (order 9 of
DSS colour is ~0.8 arcsec a pixel). AstroCave fetches only the tiles a view needs (by their number: nothing about
the site or the user is sent), keeps them on the Pi (so a field once seen, or a sky downloaded ahead, works
offline in the field) and reprojects them itself: the picture comes out in the sky map's own stereographic
projection, centred and turned exactly as the map, so it lies under the map's stars and labels without seams.

Several servers publish the same surveys; each survey lists its mirrors and the next is tried when one fails
(one provider's hosts can all time out for hours while another's copy answers).

HEALPix (Gorski et al. 2005) is public: the nested-scheme cell of a direction is computed here with numpy.
Tile pixel layout (checked against the Pleiades on DSS colour tiles): image column follows the cell's
second face coordinate, image row the first.
"""

from __future__ import annotations

import io
import logging
import math
import os
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import numpy as np
from acave_devices.errors import ConfigError, DeviceError
from PIL import Image

log = logging.getLogger(__name__)
USER_AGENT = "ACave/1 (open astro controller)"
TILE = 512
DOWN_S = 900.0    # a mirror that failed is skipped this long
ALIVE_S = 600.0   # a mirror that answered a check is trusted this long
SURVEYS: dict[str, dict] = {
    "dss": {"title": "DSS colour", "max_order": 9, "ext": "jpg",
            "credit": "Digitized Sky Survey - STScI/NASA, coloured and HiPS by CDS",
            "mirrors": ["https://skies.esac.esa.int/DSSColor", "https://alasky.cds.unistra.fr/DSS/DSSColor",
                        "https://alaskybis.cds.unistra.fr/DSS/DSSColor"]},
    "panstarrs": {"title": "Pan-STARRS colour", "max_order": 11, "ext": "jpg", "dec_min": -30.0,
                  "credit": "Pan-STARRS1 DR1 (STScI/MAST), HiPS by CDS",
                  "mirrors": ["https://alasky.cds.unistra.fr/Pan-STARRS/DR1/color-z-zg-g",
                              "https://alaskybis.cds.unistra.fr/Pan-STARRS/DR1/color-z-zg-g"]},
}


def _fetch(url: str, timeout: float = 6.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https survey URLs
        return r.read()


def _spread(v: np.ndarray, bits: int = 20) -> np.ndarray:
    """Interleave a number's ``bits`` low bits with zeros (HEALPix nested index from face x/y)."""
    v = v.astype(np.int64)
    out = np.zeros_like(v)
    for b in range(bits):
        out |= ((v >> b) & 1) << (2 * b)
    return out


def face_xy(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HEALPix base face (0-11) and continuous position on it (0..1, 0..1) of each direction."""
    z = np.sin(np.radians(dec_deg))
    tt = (np.radians(ra_deg) % (2 * np.pi)) / (np.pi / 2)
    face = np.zeros(z.shape, np.int64)
    cx = np.zeros(z.shape)
    cy = np.zeros(z.shape)
    eq = np.abs(z) <= 2 / 3
    jp, jm = 0.5 + tt - z * 0.75, 0.5 + tt + z * 0.75
    ifp, ifm = np.floor(jp).astype(np.int64), np.floor(jm).astype(np.int64)
    fe = np.where(ifp == ifm, (ifp % 4) | 4, np.where(ifp < ifm, ifp % 4, (ifm % 4) + 8))
    face[eq], cx[eq], cy[eq] = fe[eq], (jm - np.floor(jm))[eq], (1 - (jp - np.floor(jp)))[eq]
    ntt = np.minimum(3, np.floor(tt)).astype(np.int64)
    tp = tt - ntt
    tmp = np.sqrt(np.maximum(0.0, 3 * (1 - np.abs(z))))
    pjp, pjm = np.minimum(tp * tmp, 1 - 1e-12), np.minimum((1 - tp) * tmp, 1 - 1e-12)
    north, south = (~eq) & (z > 0), (~eq) & (z <= 0)
    face[north], cx[north], cy[north] = ntt[north], 1 - pjm[north], 1 - pjp[north]
    face[south], cx[south], cy[south] = ntt[south] + 8, pjp[south], pjm[south]
    return face, np.clip(cx, 0, 1 - 1e-12), np.clip(cy, 0, 1 - 1e-12)


def tile_of(order: int, ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(tile number, column, row) in that tile's image, for each direction, at ``order``."""
    n = 1 << order
    face, cx, cy = face_xy(ra_deg, dec_deg)
    tx, ty = np.floor(cx * n).astype(np.int64), np.floor(cy * n).astype(np.int64)
    npix = face * n * n + _spread(tx, order) + 2 * _spread(ty, order)
    u, v = cx * n - tx, cy * n - ty
    return npix, v * TILE, u * TILE


def flatten(img: np.ndarray, strength: float = 1.0, block: int = 24) -> np.ndarray:
    """A clean display: even out the photographic plates' patchy background (DSS was scanned plate by plate,
    each its own sky level and colour) to one dark neutral sky, then lift faint detail (asinh stretch).

    ``strength`` 0..1: how much of the patchwork is removed (1 = all of it at scales above ``block`` px, which can
    also dim large faint nebulae; 0.8 keeps a little)."""
    a = img.astype(np.float32)
    h, w = a.shape[:2]
    gy, gx = max(2, h // block), max(2, w // block)
    by, bx = h // gy, w // gx
    blocks = a[:gy * by, :gx * bx].reshape(gy, by, gx, bx, 3)
    bg = np.percentile(blocks, 30, axis=(1, 3))                  # the sky between the stars, per block
    bgi = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    bg_img = np.asarray(bgi, np.float32)
    sky = float(np.percentile(bg, 20))                           # one sky level for the whole view, grey
    out = a - strength * (bg_img - sky)
    out = np.clip(out - sky * 0.6, 0, None)                       # a dark sky, not a black hole
    s = 28.0                                                      # asinh: faint detail up, bright stars kept
    out = 255.0 * np.arcsinh(out / s) / math.asinh(255.0 / s)
    return np.clip(out, 0, 255).astype(np.uint8)


def lift(img: np.ndarray, soft: float = 70.0) -> np.ndarray:
    """Bring up faint detail without touching the bright parts or the sky's own patches (asinh on the excess
    over the darkest sky); background flattening greys out M42's core, this leaves it alone.
    One 256-entry table per colour (fast on the Pi)."""
    sample = img.reshape(-1, 3)[:: max(1, img.shape[0] * img.shape[1] // 20000)]
    floor = np.percentile(sample, 2, axis=0)
    v = np.arange(256, dtype=np.float32)
    out = np.empty_like(img)
    for ch in range(3):
        f = float(floor[ch])
        top = 255.0 - f
        lut = f + top * np.arcsinh(np.clip(v - f, 0, None) / soft) / np.arcsinh(top / soft)
        out[..., ch] = np.clip(lut, 0, 255).astype(np.uint8)[img[..., ch]]
    return out


class SurveyEngine:
    def __init__(self, cache_dir: Path, max_mb: float = 1500.0,
                 fetch: Callable[[str], bytes] = _fetch, clock: Callable[[], float] = time.monotonic) -> None:
        self.dir, self.max_bytes, self.fetch, self.clock = Path(cache_dir), max_mb * 1e6, fetch, clock
        self.probe_fetch: Callable[[str], bytes] = lambda url: fetch(url) if fetch is not _fetch else _fetch(url, 3.0)
        self._mem: OrderedDict[tuple, np.ndarray | None] = OrderedDict()
        self._lock = threading.Lock()
        self._down: dict[str, float] = {}   # mirror -> monotonic time until which it is skipped
        self._alive: dict[str, float] = {}  # survey -> monotonic time until which a mirror is known to answer
        self._probing: set[str] = set()
        self._views: OrderedDict[tuple, bytes] = OrderedDict()
        self.precache = {"state": "idle", "survey": "", "order": 0, "done": 0, "total": 0, "error": ""}
        self._trimmed = 0.0

    # --------------------------------------------------------------- tiles
    def _path(self, survey: str, order: int, npix: int) -> Path:
        return self.dir / survey / f"Norder{order}" / f"Dir{(npix // 10000) * 10000}" / f"Npix{npix}.jpg"

    def tile(self, survey: str, order: int, npix: int, online: bool = True) -> np.ndarray | None:
        """A tile as an RGB array (None: not covered by the survey, or not reachable now)."""
        key = (survey, order, int(npix))
        with self._lock:
            if key in self._mem:
                self._mem.move_to_end(key)
                return self._mem[key]
        p = self._path(survey, order, int(npix))
        data = None
        if p.exists():
            data = p.read_bytes()
            try:
                os.utime(p)   # last used: kept longest
            except OSError:
                pass
        elif online:
            data = self._download(survey, order, int(npix), p)
        arr = None
        if data:
            try:
                arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            except Exception:  # noqa: BLE001 - a damaged tile: fetched again next time
                p.unlink(missing_ok=True)
        with self._lock:
            self._mem[key] = arr
            while len(self._mem) > 96:
                self._mem.popitem(last=False)
        return arr

    def _download(self, survey: str, order: int, npix: int, dest: Path) -> bytes | None:
        s = SURVEYS[survey]
        rel = f"Norder{order}/Dir{(npix // 10000) * 10000}/Npix{npix}.{s['ext']}"
        for base in s["mirrors"]:
            if self._down.get(base, 0) > self.clock():
                continue
            try:
                data = self.fetch(f"{base}/{rel}")
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None          # outside the survey: every mirror agrees
                self._down[base] = self.clock() + DOWN_S
                continue
            except Exception as exc:  # noqa: BLE001 - this mirror is down: the next one
                if self._down.get(base, 0) <= self.clock():
                    log.info("survey %s: %s unreachable (%s): trying the next mirror", survey, base, exc)
                self._down[base] = self.clock() + DOWN_S
                continue
            if data[:2] != b"\xff\xd8":
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            # its own temporary name: the same tile can be fetched by two requests at once (with a shared .tmp,
            # one renames it away under the other, which fails the picture)
            tmp = dest.with_name(f"{dest.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                tmp.write_bytes(data)
                os.replace(tmp, dest)
            except OSError as exc:   # kept or not, the tile is here for this picture
                log.info("survey %s: tile not kept (%s)", survey, exc)
                tmp.unlink(missing_ok=True)
            if self.clock() - self._trimmed > 60:
                self._trimmed = self.clock()
                threading.Thread(target=self.trim, daemon=True).start()
            return data
        return None

    def reachable(self, survey: str) -> bool:
        return any(self._down.get(b, 0) <= self.clock() for b in SURVEYS[survey]["mirrors"])

    def alive(self, survey: str) -> bool:
        """Has a mirror of ``survey`` answered lately? Unknown counts as no, and a quick check starts in the
        background (with a mirror down, every view would wait out its timeouts before falling back)."""
        if self._alive.get(survey, 0) > self.clock():
            return True
        if survey not in self._probing:
            self._probing.add(survey)
            threading.Thread(target=self._probe, args=(survey,), name=f"survey-probe-{survey}", daemon=True).start()
        return False

    def _probe(self, survey: str) -> None:
        try:
            for base in SURVEYS[survey]["mirrors"]:
                if self._down.get(base, 0) > self.clock():
                    continue
                try:
                    self.probe_fetch(f"{base}/properties")
                except Exception:  # noqa: BLE001 - this mirror is down
                    self._down[base] = self.clock() + DOWN_S
                    continue
                self._alive[survey] = self.clock() + ALIVE_S
                return
        finally:
            self._probing.discard(survey)

    def trim(self) -> None:
        files = sorted(self.dir.rglob("Npix*.jpg"), key=lambda f: f.stat().st_mtime)
        total = sum(f.stat().st_size for f in files)
        while files and total > self.max_bytes:
            f = files.pop(0)
            if "Norder3" in f.parts or "Norder4" in f.parts:
                continue   # the downloaded whole sky stays
            total -= f.stat().st_size
            f.unlink(missing_ok=True)

    # --------------------------------------------------------------- views
    def pick(self, survey: str, dec_deg: float, half_deg: float) -> str:
        """auto: Pan-STARRS (smoother, deeper) where it covers the view and is reachable; DSS colour elsewhere."""
        if survey != "auto":
            if survey not in SURVEYS:
                raise ConfigError(f"survey must be auto or one of {', '.join(SURVEYS)}")
            return survey
        ps = SURVEYS["panstarrs"]
        if dec_deg - half_deg > ps["dec_min"] + 1 and half_deg < 8 and self.alive("panstarrs"):
            return "panstarrs"
        return "dss"

    def render(self, ra0: float, dec0: float, north_deg: float, east_deg: float, k: float, w: int, h: int,
               survey: str = "auto", flat: float = 0.0, online: bool = True, soft: float = 70.0) -> tuple[bytes, dict]:
        """A JPEG ``w`` x ``h`` of the sky around (ra0, dec0) (deg, J2000) in the stereographic projection
        ``screen offset = k tan(theta / 2)``, north and east pointing ``north_deg`` / ``east_deg`` clockwise from
        up (the sky map's own projection and orientation)."""
        if not (0 <= ra0 < 360 and -90 <= dec0 <= 90 and 1 <= k <= 1e7 and 16 <= w <= 2400 and 16 <= h <= 2400):
            raise ConfigError("bad survey view")
        half = math.degrees(2 * math.atan(math.hypot(w, h) / 2 / k))
        sv = self.pick(survey, dec0, half)
        key = (sv, round(ra0, 4), round(dec0, 4), round(north_deg, 1), round(east_deg, 1), round(k, 1), w, h,
               round(flat, 2), round(soft))
        with self._lock:
            if key in self._views:
                self._views.move_to_end(key)
                return self._views[key], {"survey": sv, "cached": True}
        # tile order: tile pixels about as fine as the output's (at the centre: 2/k rad a pixel)
        out_px = math.degrees(2 / k)
        tile_px = 58.6 / TILE
        order = max(3, min(SURVEYS[sv]["max_order"], math.ceil(math.log2(tile_px / out_px)) if out_px < tile_px else 3))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)   # single precision: ~0.01 arcsec, twice as fast
        sx, sy = xx + 0.5 - w / 2, yy + 0.5 - h / 2            # screen offsets, y down
        nx, ny = math.sin(math.radians(north_deg)), -math.cos(math.radians(north_deg))
        ex, ey = math.sin(math.radians(east_deg)), -math.cos(math.radians(east_deg))
        xn, xe = sx * nx + sy * ny, sx * ex + sy * ey
        r = np.hypot(xn, xe)
        th = 2 * np.arctan(r / k)
        b = np.arctan2(xe, xn)
        d0 = math.radians(dec0)
        sd = math.sin(d0) * np.cos(th) + math.cos(d0) * np.sin(th) * np.cos(b)
        dec = np.degrees(np.arcsin(np.clip(sd, -1, 1)))
        ra = (ra0 + np.degrees(np.arctan2(np.sin(b) * np.sin(th) * math.cos(d0), np.cos(th) - math.sin(d0) * sd))) % 360
        valid = th < math.radians(179)
        for _ in range(3):   # too many tiles for one view: a coarser order
            npix, col, row = tile_of(order, ra[valid], dec[valid])
            tiles = np.unique(npix)
            if len(tiles) <= 160 or order <= 3:
                break
            order -= 1
        out = np.zeros((h, w, 3), np.uint8)
        flat_out = out.reshape(-1, 3)
        idx = np.flatnonzero(valid.ravel())
        npix = npix.astype(np.int32)                    # < 12 * 4**11: fits, and sorts faster
        srt = np.argsort(npix, kind="stable")          # the pixels grouped by tile, once
        tiles, starts = np.unique(npix[srt], return_index=True)
        ends = np.append(starts[1:], len(srt))
        need = [int(t) for t in tiles if (sv, order, int(t)) not in self._mem]
        if len(need) > 1:   # fetched side by side (one at a time takes ~35 s for a new area)
            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(lambda t: self.tile(sv, order, t, online), need))
        missing = 0
        for t, a, z in zip(tiles, starts, ends, strict=True):
            arr = self.tile(sv, order, int(t), online)
            if arr is None:
                missing += 1
                continue
            m = srt[a:z]
            # nearest tile pixel: the order is chosen so tile pixels are at least as fine as the view's
            c = np.clip(col[m].astype(np.int32), 0, TILE - 1)
            rr = np.clip(row[m].astype(np.int32), 0, TILE - 1)
            flat_out[idx[m]] = arr[rr, c]
        if missing == len(tiles) and len(tiles):
            if survey == "auto" and sv != "dss":   # e.g. Pan-STARRS's only host is down: DSS colour instead
                return self.render(ra0, dec0, north_deg, east_deg, k, w, h, "dss", flat, online, soft)
            raise DeviceError(f"{SURVEYS[sv]['title']}: no tiles here (offline and not downloaded?)")
        if flat > 0:
            out = flatten(out, flat)
        elif soft > 0:
            out = lift(out, soft)
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "JPEG", quality=85)
        data = buf.getvalue()
        with self._lock:
            self._views[key] = data
            while len(self._views) > 24:
                self._views.popitem(last=False)
        return data, {"survey": sv, "order": order, "tiles": len(tiles), "missing": missing, "cached": False,
                      "credit": SURVEYS[sv]["credit"]}

    # ------------------------------------------------------- offline sky
    def download_sky(self, survey: str = "dss", order: int = 4) -> dict:
        """Fetch the whole sky at ``order`` (4: 3,072 tiles, ~100 MB of DSS colour) to work offline."""
        if survey not in SURVEYS or not 3 <= order <= 5:
            raise ConfigError("whole-sky download: a known survey, order 3-5")
        if self.precache["state"] == "running":
            raise DeviceError("a survey download is already running")
        total = 12 * 4 ** order
        self.precache = {"state": "running", "survey": survey, "order": order, "done": 0, "total": total, "error": ""}

        def run() -> None:
            try:
                for t in range(total):
                    if self.precache["state"] != "running":
                        return
                    if not self._path(survey, order, t).exists():
                        self._download(survey, order, t, self._path(survey, order, t))
                    self.precache["done"] = t + 1
                self.precache["state"] = "done"
            except Exception as exc:  # noqa: BLE001 - shown on the page
                self.precache.update(state="failed", error=str(exc))
        threading.Thread(target=run, name="survey-download", daemon=True).start()
        return self.status()

    def stop_download(self) -> dict:
        if self.precache["state"] == "running":
            self.precache["state"] = "stopped"
        return self.status()

    def status(self) -> dict:
        try:
            files = list(self.dir.rglob("Npix*.jpg"))
            mb = round(sum(f.stat().st_size for f in files) / 1e6, 1)
        except OSError:
            files, mb = [], 0.0
        return {"surveys": {k: {"title": v["title"], "reachable": self.reachable(k), "credit": v["credit"]}
                            for k, v in SURVEYS.items()},
                "tiles": len(files), "mb": mb, "max_mb": self.max_bytes / 1e6, "download": dict(self.precache)}
