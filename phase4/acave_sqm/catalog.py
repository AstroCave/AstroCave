"""ASTAP's star database (the .1476 files: d50, d80, ...) read directly, for photometry offline.

Format (decoded and checked against sigma Octantis and a mid-sky tile):

* 1476 tiles in 36 declination rings of 180/35 deg; ring k (1..36) is centred on Dec -90 + (k - 1) * 180/35 and
  spans half a ring each side (the two pole rings are caps). Ring k has n_k tiles splitting RA evenly from 0 h:
  file ``<db>_<kk><jj>.1476`` covers RA (jj-1)*360/n_k .. jj*360/n_k.
* a 110-byte text header ("GAIA DR3 ... Magnitude is BP"), then 5-byte records:
  - ``ff ff ff D M``: from here on the declination's high byte is D and the magnitude is (M - 16) / 10;
  - else ``r0 r1 r2 d0 d1``: RA = (r0 | r1<<8 | r2<<16) * 360 / 2^24 deg,
    Dec = (d0 | d1<<8 | D<<16) / 2^24 * 180 - 90 deg.
  Stars come brightest first within a tile.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

RING_COUNTS = [1, 3, 9, 15, 21, 27, 33, 38, 43, 48, 52, 56, 60, 63, 65, 67, 68, 69,
               69, 68, 67, 65, 63, 60, 56, 52, 48, 43, 38, 33, 27, 21, 15, 9, 3, 1]
RING_DEG = 180.0 / 35.0
HEADER = 110


def ring_of(dec: float) -> int:
    return int(min(36, max(1, round((dec + 90.0) / RING_DEG) + 1)))


def ring_dec(k: int) -> tuple[float, float]:
    c = -90.0 + (k - 1) * RING_DEG
    return max(-90.0, c - RING_DEG / 2), min(90.0, c + RING_DEG / 2)


def read_tile(path: Path, mag_max: float = 99.0) -> np.ndarray:
    """(n, 3) array of RA deg, Dec deg, BP magnitude, brightest first, down to ``mag_max``."""
    raw = path.read_bytes()[HEADER:]
    rec = np.frombuffer(raw[: len(raw) // 5 * 5], np.uint8).reshape(-1, 5).astype(np.int64)
    head = (rec[:, 0] == 255) & (rec[:, 1] == 255) & (rec[:, 2] == 255)
    idx = np.nonzero(head)[0]
    if idx.size == 0:
        return np.zeros((0, 3))
    # each record takes the dec-byte and magnitude of the last header record before it
    owner = np.searchsorted(idx, np.arange(len(rec)), side="right") - 1
    star = ~head & (owner >= 0)
    hi = rec[idx, 3][owner[star]]
    mag = (rec[idx, 4][owner[star]] - 16) / 10.0
    r = rec[star]
    ra = (r[:, 0] | r[:, 1] << 8 | r[:, 2] << 16) * (360.0 / 2 ** 24)
    dec = (r[:, 3] | r[:, 4] << 8 | hi << 16) / 2 ** 24 * 180.0 - 90.0
    out = np.stack([ra, dec, mag], 1)
    return out[mag <= mag_max]


def _sep(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


class AstapCatalog:
    def __init__(self, db_dir: str | Path, prefix: str | None = None) -> None:
        self.dir = Path(db_dir)
        if prefix is None:   # the database that is installed (d50, d80, d20, ...)
            found = sorted({p.name.split("_")[0] for p in self.dir.glob("*_????.1476")})
            if not found:
                raise FileNotFoundError(f"no ASTAP star database (*.1476) in {self.dir}")
            prefix = found[0]
        self.prefix = prefix

    def tiles(self, ra: float, dec: float, radius: float) -> list[Path]:
        out = []
        for k in range(1, 37):
            lo, hi = ring_dec(k)
            if hi < dec - radius or lo > dec + radius:
                continue
            n = RING_COUNTS[k - 1]
            if n == 1:
                out.append(self.dir / f"{self.prefix}_{k:02d}01.1476")
                continue
            near_pole = abs(dec) + radius >= 89.0
            cosd = max(math.cos(math.radians(min(89.0, max(abs(lo), abs(hi), abs(dec))))), 1e-3)
            dra = 180.0 if near_pole else min(180.0, radius / cosd)
            for j in range(1, n + 1):
                a0, a1 = (j - 1) * 360.0 / n, j * 360.0 / n
                mid, half = (a0 + a1) / 2, (a1 - a0) / 2
                if abs((ra - mid + 180.0) % 360.0 - 180.0) <= dra + half:
                    out.append(self.dir / f"{self.prefix}_{k:02d}{j:02d}.1476")
        return [p for p in out if p.exists()]

    def cone(self, ra: float, dec: float, radius: float, mag_max: float = 16.0) -> np.ndarray:
        """Stars within ``radius`` deg of (ra, dec), J2000-ish (Gaia DR3 at the database's epoch): RA, Dec, BP."""
        parts = [read_tile(p, mag_max) for p in self.tiles(ra, dec, radius)]
        if not parts:
            return np.zeros((0, 3))
        s = np.concatenate(parts)
        return s[_sep(s[:, 0], s[:, 1], ra, dec) <= radius]
