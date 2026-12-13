"""Darks and bias that match a set of lights, shared by the mosaic hand-off (process_service.py).

The same rule as pi_stack.py: the same gain, offset and width, the sensor within 1.5 C, darks of the same exposure
(within 0.5 s). Each match is copied as a 16-bit FITS (as the camera wrote it: stack_night.py keeps trimmed frames
as float) into ``out_dir``, once.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits

KEYS = ("IMAGETYP", "EXPTIME", "GAIN", "OFFSET", "CCD-TEMP", "BAYERPAT", "XBAYROFF", "YBAYROFF", "ROWORDER",
        "DATE-OBS", "INSTRUME", "XBINNING", "YBINNING")


def wanted(light: Path) -> dict:
    h = fits.getheader(light)
    return {"GAIN": float(h["GAIN"]), "OFFSET": float(h["OFFSET"]), "TEMP": float(h.get("CCD-TEMP", -20)),
            "EXPTIME": float(h["EXPTIME"]), "W": int(h["NAXIS1"])}


def matching(autorun: Path, kind: str, want: dict, out_dir: Path) -> list[str]:
    """The matching ``kind`` ("Dark" or "Bias") frames under ``autorun``/<kind>/ as 16-bit copies in ``out_dir``."""
    out = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted((autorun / kind).rglob("*.fit")):
        h = fits.getheader(p)
        if float(h.get("GAIN", -1)) != want["GAIN"] or float(h.get("OFFSET", -1)) != want["OFFSET"]:
            continue
        if abs(float(h.get("CCD-TEMP", 99)) - want["TEMP"]) > 1.5 or int(h["NAXIS1"]) != want["W"]:
            continue
        if kind == "Dark" and abs(float(h["EXPTIME"]) - want["EXPTIME"]) > 0.5:
            continue
        dst = out_dir / (p.stem + ".fits")
        if not dst.exists():
            hdu = fits.PrimaryHDU(np.clip(np.rint(fits.getdata(p)), 0, 65535).astype(np.uint16))
            for k in KEYS:
                if k in h:
                    hdu.header[k] = h[k]
            hdu.writeto(dst, overwrite=True)
        out.append(str(dst))
    return out
