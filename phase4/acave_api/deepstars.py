"""Deeper stars for the sky map, read from the plate solver's own star database (stage 2 of the fast map).

Every rig already has ASTAP's D50 database in /opt/astap (Gaia DR3, epoch 2025, BP magnitudes, about 180 million
stars in 1476 tiles). The map asks for the part of the sky it shows, down to the magnitude its zoom can show; this
reads only the tiles under that view and sends the stars as a compact binary list. Nothing is downloaded, nothing
new is stored.

The tile format (ASTAP's "1476" files): a 110-byte text header, then 5-byte records. A record whose first three
bytes are FF FF FF starts a group: byte 4 is the declination's high byte + 128, byte 5 the magnitude x10 + 16.
Every other record is a star: RA as 3 bytes (little-endian, 0..2^24-1 over 360 deg) and the declination's two low
bytes; dec = (low + high << 16) * 90 / (2^23 - 1).

The tiles: 36 rings of declination, 180/35 deg apart, centred from -90 to +90 (the first and last are caps); ring k
is split into RING_TILES[k-1] equal RA slices starting at RA 0. File d50_RRTT.1476 = ring RR, slice TT.
"""
from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

RING_TILES = (1, 3, 9, 15, 21, 27, 33, 38, 43, 48, 52, 56, 60, 63, 65, 67, 68, 69, 69, 68, 67, 65, 63, 60, 56, 52, 48,
              43, 38, 33, 27, 21, 15, 9, 3, 1)
RING_STEP = 180.0 / 35.0
HEADER = 110
DIRS = ("/opt/astap", "/usr/share/astap", "/usr/local/share/astap", "/opt/astap/data")
KEEP_MAG = 13.0        # a tile is kept in memory down to this magnitude (the map never asks for fainter)
BRIGHT_MAG = 10.0      # the whole sky down to this magnitude is kept in one small index (built once, in the background)
TILE_RADIUS = 10.0     # fainter than BRIGHT_MAG: only views this narrow (deg, radius) read tiles
CACHE_TILES = 48       # tiles kept decoded (about 1-3 MB each at magnitude 13)
MAX_STARS = 80000      # the most stars one answer carries (brightest first)


def ring_of(dec: float) -> int:
    return int(min(36, max(1, math.floor((dec + 90.0) / RING_STEP + 0.5) + 1)))


def ring_band(ring: int) -> tuple[float, float]:
    c = -90.0 + (ring - 1) * RING_STEP
    return max(-90.0, c - RING_STEP / 2), min(90.0, c + RING_STEP / 2)


def tiles_for(ra: float, dec: float, radius: float) -> list[tuple[int, int]]:
    """The tiles (ring, slice) that may hold stars within radius (deg) of ra, dec (deg)."""
    lo, hi = max(-90.0, dec - radius), min(90.0, dec + radius)
    out = []
    pole = 90.0 - abs(dec) <= radius                   # the circle reaches a pole: every RA
    for ring in range(ring_of(lo), ring_of(hi) + 1):
        n = RING_TILES[ring - 1]
        if n == 1 or pole or radius >= 60.0:
            out += [(ring, t) for t in range(1, n + 1)]
            continue
        b0, b1 = ring_band(ring)
        worst = max(abs(max(b0, lo)), abs(min(b1, hi)))   # the most poleward declination of the band inside the circle
        half = min(180.0, math.degrees(math.asin(min(1.0, math.sin(math.radians(radius))
                                                     / max(1e-6, math.cos(math.radians(worst)))))) + 360.0 / n / 2)
        w = 360.0 / n
        for t in range(1, n + 1):
            mid = (t - 0.5) * w
            if abs((mid - ra + 180.0) % 360.0 - 180.0) <= half:
                out.append((ring, t))
    return out


def decode(data: bytes, mag_max: float = 99.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One tile's bytes -> ra (deg), dec (deg), mag (float32 arrays), stars down to mag_max."""
    raw = np.frombuffer(data, dtype=np.uint8, offset=HEADER)
    raw = raw[: len(raw) - len(raw) % 5].reshape(-1, 5).astype(np.int64)
    head = (raw[:, 0] == 255) & (raw[:, 1] == 255) & (raw[:, 2] == 255)
    idx = np.where(head, np.arange(len(raw)), -1)
    idx = np.maximum.accumulate(idx)                       # each star's group header
    star = ~head & (idx >= 0)
    g = idx[star]
    dec9 = raw[g, 3] - 128
    mag = ((raw[g, 4] - 16) / 10.0).astype(np.float32)
    r = raw[star]
    ra = ((r[:, 0] | (r[:, 1] << 8) | (r[:, 2] << 16)) * (360.0 / (256 ** 3 - 1))).astype(np.float32)
    dec = ((r[:, 3] | (r[:, 4] << 8) | (dec9 << 16)) * (90.0 / (128 * 256 * 256 - 1))).astype(np.float32)
    keep = mag <= mag_max
    return ra[keep], dec[keep], mag[keep]


class DeepStars:
    def __init__(self, directory: str | Path | None = None, prefix: str = "d50", index: str | Path | None = None) -> None:
        self.prefix = prefix
        self.index_path = Path(index) if index else None
        self._bright: np.ndarray | None = None
        self._building = False
        self.pause = 0.04   # seconds after each tile while building the index
        self.dir = Path(directory) if directory else next(
            (Path(d) for d in DIRS if list(Path(d).glob(f"{prefix}_0101.1476"))), None)
        self._cache: OrderedDict[tuple[int, int], tuple] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.dir is not None and (self.dir / f"{self.prefix}_0101.1476").exists()

    def _tile(self, ring: int, t: int):
        key = (ring, t)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        p = self.dir / f"{self.prefix}_{ring:02d}{t:02d}.1476"
        try:
            got = decode(p.read_bytes(), KEEP_MAG)
        except OSError:
            got = (np.zeros(0, np.float32),) * 3
        with self._lock:
            self._cache[key] = got
            while len(self._cache) > CACHE_TILES:
                self._cache.popitem(last=False)
        return got

    # -- the bright index: every star down to BRIGHT_MAG, one float32 [ra, dec, mag] array, brightest first --------
    def bright(self) -> np.ndarray | None:
        """The index if it is ready; otherwise starts building it (once, in a background thread) and returns None."""
        if self._bright is not None:
            return self._bright
        if self.index_path and self.index_path.exists():
            try:
                self._bright = np.load(self.index_path)
                return self._bright
            except (OSError, ValueError):
                pass
        if not self._building and self.available:
            self._building = True
            threading.Thread(target=self._build, name="deepstars-index", daemon=True).start()
        return None

    def _build(self) -> None:
        """Reads all 912 MB once (about 80 s on a Pi 4; 65 MB of memory at most). Lowest CPU priority for this thread
        and a pause after every tile, so a rig that is imaging or recording (USB shared with the camera) hardly notices."""
        try:
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)   # Linux: this thread only
            except (AttributeError, OSError):
                pass
            parts = []
            for ring, n in enumerate(RING_TILES, start=1):
                for t in range(1, n + 1):
                    time.sleep(self.pause)
                    try:
                        a, d, m = decode((self.dir / f"{self.prefix}_{ring:02d}{t:02d}.1476").read_bytes(), BRIGHT_MAG)
                    except OSError:
                        continue
                    parts.append(np.stack([a, d, m], axis=1))
            rows = np.concatenate(parts) if parts else np.zeros((0, 3), np.float32)
            rows = rows[np.argsort(rows[:, 2], kind="stable")].astype(np.float32)
            if self.index_path:
                tmp = self.index_path.with_suffix(".tmp.npy")
                np.save(tmp, rows); tmp.replace(self.index_path)
            self._bright = rows
        finally:
            self._building = False

    def query(self, ra: float, dec: float, radius: float, mag_max: float, mag_min: float = 0.0) -> np.ndarray:
        """Stars within radius of (ra, dec), mag_min < mag <= mag_max, brightest first, as float32 [ra, dec, mag]
        rows (at most MAX_STARS). Down to BRIGHT_MAG from the index (empty while it is first built, unless the view
        is narrow); fainter only for narrow views (TILE_RADIUS), read from the tiles."""
        if not self.available:
            return np.zeros((0, 3), np.float32)
        mag_max = min(mag_max, KEEP_MAG)
        if radius > TILE_RADIUS:
            mag_max = min(mag_max, BRIGHT_MAG)
        idx = self.bright() if mag_max <= BRIGHT_MAG else None
        if idx is not None:
            a, d, m = idx[:, 0], idx[:, 1], idx[:, 2]
        else:
            if radius > TILE_RADIUS:
                return np.zeros((0, 3), np.float32)   # the index is still being built
            parts = [self._tile(r, t) for r, t in tiles_for(ra, dec, radius)]
            if not parts:
                return np.zeros((0, 3), np.float32)
            a = np.concatenate([p[0] for p in parts]); d = np.concatenate([p[1] for p in parts])
            m = np.concatenate([p[2] for p in parts])
        sel = (m <= mag_max) & (m > mag_min)
        a, d, m = a[sel], d[sel], m[sel]
        r0, d0 = math.radians(ra), math.radians(dec)
        ar, dr = np.radians(a.astype(np.float64)), np.radians(d.astype(np.float64))
        cosc = np.sin(d0) * np.sin(dr) + np.cos(d0) * np.cos(dr) * np.cos(ar - r0)
        near = cosc >= math.cos(math.radians(min(radius, 180.0)))
        out = np.stack([a[near], d[near], m[near]], axis=1).astype(np.float32)
        out = out[np.argsort(out[:, 2], kind="stable")][:MAX_STARS]
        return out
