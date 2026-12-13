"""Download and load TESS full-frame-image cutouts (TESScut).

TESScut serves postage stamps cut from the TESS FFIs, so it covers every
pixel TESS observed, not just pre-selected targets. That is what makes a
blind search for *unknown* transients possible.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

# BTJD (TESS time) -> MJD
BTJD_TO_MJD = 2457000.0 - 2400000.5  # = 56999.5


def btjd_to_mjd(t):
    return np.asarray(t) + BTJD_TO_MJD


def mjd_to_btjd(t):
    return np.asarray(t) - BTJD_TO_MJD


@dataclass
class Cube:
    """A time series of images from one sector."""
    time: np.ndarray          # BTJD, shape (nt,)
    flux: np.ndarray          # e-/s, shape (nt, ny, nx)
    flux_err: np.ndarray      # e-/s, shape (nt, ny, nx)
    quality: np.ndarray       # int bitmask, shape (nt,)
    wcs: WCS
    sector: int = -1
    camera: int = -1
    ccd: int = -1
    path: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.flux.shape[1:]

    def pix_to_sky(self, x, y) -> SkyCoord:
        ra, dec = self.wcs.all_pix2world(x, y, 0)
        return SkyCoord(ra * u.deg, dec * u.deg)


def to_coord(ra, dec) -> SkyCoord:
    """Accept degrees or sexagesimal strings."""
    try:
        return SkyCoord(float(ra) * u.deg, float(dec) * u.deg)
    except (TypeError, ValueError):
        return SkyCoord(str(ra), str(dec), unit=(u.hourangle, u.deg))


def get_sectors(coord: SkyCoord):
    """Return a list of dicts {sector, camera, ccd} that observed this position."""
    from astroquery.mast import Tesscut
    tab = Tesscut.get_sectors(coordinates=coord)
    return [dict(sector=int(r["sector"]), camera=int(r["camera"]), ccd=int(r["ccd"]))
            for r in tab]


def _manifest_path(cache_dir):
    return os.path.join(cache_dir, "manifest.json")


def download_cutouts(coord: SkyCoord, size: int = 50, sectors=None,
                     cache_dir: str = "tess_cache", verbose: bool = True):
    """Download TESScut cutouts (one FITS per sector), reusing a local cache.

    Returns a list of local FITS paths.
    """
    from astroquery.mast import Tesscut
    os.makedirs(cache_dir, exist_ok=True)
    mpath = _manifest_path(cache_dir)
    manifest = {}
    if os.path.exists(mpath):
        with open(mpath) as fh:
            manifest = json.load(fh)

    if sectors is None:
        sectors = [s["sector"] for s in get_sectors(coord)]
    paths = []
    for s in sectors:
        key = f"{coord.ra.deg:.5f}_{coord.dec.deg:.5f}_{size}_{s}"
        if key in manifest and os.path.exists(manifest[key]):
            paths.append(manifest[key])
            continue
        if verbose:
            print(f"  downloading sector {s} cutout {size}x{size} px ...", flush=True)
        try:
            tab = Tesscut.download_cutouts(coordinates=coord, size=size, sector=int(s),
                                           path=cache_dir)
        except Exception as exc:  # network / not observed
            print(f"  ! sector {s}: download failed: {exc}")
            continue
        for p in tab["Local Path"]:
            manifest[key] = str(p)
            paths.append(str(p))
        with open(mpath, "w") as fh:
            json.dump(manifest, fh, indent=1)
    return paths


def load_cutout(path: str) -> Cube:
    """Read a TESScut / astrocut FITS file into a Cube."""
    with fits.open(path, memmap=False) as h:
        hdr0 = h[0].header
        d = h[1].data
        time = np.array(d["TIME"], dtype=float)
        flux = np.array(d["FLUX"], dtype=np.float32)
        err = np.array(d["FLUX_ERR"], dtype=np.float32)
        qual = np.array(d["QUALITY"], dtype=np.int64)
        # The aperture extension carries the cutout's celestial WCS.
        wcs = WCS(h[2].header) if len(h) > 2 else WCS(h[1].header)
        sector = int(hdr0.get("SECTOR", -1))
        camera = int(hdr0.get("CAMERA", -1))
        ccd = int(hdr0.get("CCD", -1))
    ok = np.isfinite(time)
    return Cube(time[ok], flux[ok], err[ok], qual[ok], wcs, sector, camera, ccd, path)
