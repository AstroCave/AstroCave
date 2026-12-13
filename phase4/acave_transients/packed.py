"""Frames kept losslessly compressed (acave_api/squeeze.py), read like plain ones.

``x.fit.fz``  the standard FITS tiled-image compression: astropy reads it in place (its image is HDU 1)
``x.fit.zst`` zstd of the original bytes: unpacked once into a cache (~/ACave-dev/transients/unpacked), checked by
              zstd's own checksum and, when the folder's squeeze manifest is there, the capture SHA-256

``from .packed import fits`` stands in for ``from astropy.io import fits``: getheader/getdata find the image of a
packed frame (named by its packed or its original name); everything else is astropy's own.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from astropy.io import fits as _fits

PACKED = (".fz", ".zst")
EXTS = (".fit", ".fits", ".fts")
UNPACKED = Path.home() / "ACave-dev" / "transients" / "unpacked"


def original_name(name: str) -> str:
    """Light_x.fit.fz -> Light_x.fit (any other name is its own)."""
    for ext in PACKED:
        if name.endswith(ext) and name[: -len(ext)].lower().endswith(EXTS):
            return name[: -len(ext)]
    return name


def is_frame_name(name: str) -> bool:
    """A FITS frame, plain or packed (never a .part being copied)."""
    return original_name(name).lower().endswith(EXTS)


def locate(p) -> Path:
    """The file for ``p``: itself, or its packed form beside a missing original."""
    p = Path(p)
    if p.exists() or original_name(p.name) != p.name:
        return p
    for ext in PACKED:
        q = p.with_name(p.name + ext)
        if q.exists():
            return q
    return p


def plain(p) -> Path:
    """A plain FITS file for ``p`` (a .zst unpacked into the cache, once); a .fz or plain file as it is."""
    q = locate(p)
    if not str(q).endswith(".zst"):
        return q
    try:   # the rig's module, when it is beside this one: checks the manifest's capture SHA-256 too
        from acave_api import squeeze  # noqa: PLC0415
        return squeeze.plain_path(q)
    except ImportError:
        pass
    st = q.stat()
    key = hashlib.sha256(f"{q.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    dst = UNPACKED / f"{key}_{original_name(q.name)}"
    if dst.is_file():
        os.utime(dst)
        return dst
    UNPACKED.mkdir(parents=True, exist_ok=True)
    z = shutil.which("zstd")
    if not z:
        raise OSError(f"{q.name}: zstd is not installed")
    tmp = dst.with_name(dst.name + ".part")
    with open(tmp, "wb") as out:
        r = subprocess.run([z, "-q", "-dc", "--", str(q)], stdout=out, stderr=subprocess.PIPE)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise OSError(f"{q.name}: zstd: {r.stderr.decode(errors='replace').strip()[:200]}")
    os.replace(tmp, dst)
    return dst


class _PackedFits:
    """astropy.io.fits, with getheader/getdata that read packed frames."""

    def __getattr__(self, name):
        return getattr(_fits, name)

    @staticmethod
    def getheader(p, *args, **kw):
        q = plain(p)
        if str(q).endswith(".fz") and not args and "ext" not in kw:
            return _fits.getheader(q, 1, **kw)
        return _fits.getheader(q, *args, **kw)

    @staticmethod
    def getdata(p, *args, **kw):
        q = plain(p)
        if str(q).endswith(".fz") and not args and "ext" not in kw:
            return _fits.getdata(q, 1, **kw)
        return _fits.getdata(q, *args, **kw)


fits = _PackedFits()
